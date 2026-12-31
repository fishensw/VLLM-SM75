//! Universal zero-overhead-when-idle prefill stage profiler (`common::profiler`) shared
//! across Qwen4, Qwen3.8, and Muse-Glimmer runners (`v0.2.2-beta9`).
//!
//! Design invariants:
//! - Strictly rank-0 active (`is_rank0 == false` or `PrefillProfilerMode::Disabled` is a
//!   single-branch no-op with zero heap allocations and zero CUDA calls).
//! - Supports both coarse host `Instant` timing (`PrefillProfilerMode::HostInstant`, zero extra
//!   device sync) and pooled CUDA timing events (`PrefillProfilerMode::CudaEvents`, zero per-step
//!   `cudaEventCreate` after warmup).
//! - Stores `last_snapshot` for `ModelForward::take_prefill_stage_timings` AND publishes rank-0
//!   snapshots via `sm75_core::metrics::publish_prefill_stage_snapshot` so `EngineIsland` records
//!   them into `EngineMetrics` right after prefill steps with zero overhead on decode.

use sm75_core::metrics::{
    publish_prefill_stage_snapshot, PrefillFastPathFlags, PrefillStageKind, PrefillStageSnapshot,
    PREFILL_STAGE_COUNT,
};
use sm75_cuda::{CudaBackend, CudaEvent, CudaRuntime, CudaStream};
use std::sync::Arc;
use std::time::Instant;

/// Timing backend used by [`PrefillStageProfiler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillProfilerMode {
    /// Profiler disabled (non-rank0 workers or explicitly disabled; zero overhead).
    Disabled,
    /// Coarse host-clock `Instant` stage measurement (zero extra GPU sync).
    HostInstant,
    /// Pooled CUDA timing events (`cudaEventElapsedTime`) on the execution stream.
    CudaEvents,
}

/// Reusable per-runner prefill stage profiler producing [`PrefillStageSnapshot`].
pub struct PrefillStageProfiler {
    is_rank0: bool,
    mode: PrefillProfilerMode,
    active: bool,
    tokens: u64,
    max_vis: u64,
    fast_paths: PrefillFastPathFlags,
    step_start_instant: Option<Instant>,
    stage_start_instant: [Option<Instant>; PREFILL_STAGE_COUNT],
    stage_acc_ms: [f64; PREFILL_STAGE_COUNT],
    runtime: Option<Arc<CudaRuntime>>,
    step_start_ev: Option<CudaEvent>,
    active_ev_stage: Option<(PrefillStageKind, CudaEvent)>,
    pending_ev_spans: Vec<(PrefillStageKind, CudaEvent, CudaEvent)>,
    free_events: Vec<CudaEvent>,
    last_snapshot: Option<PrefillStageSnapshot>,
}

impl std::fmt::Debug for PrefillStageProfiler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefillStageProfiler")
            .field("is_rank0", &self.is_rank0)
            .field("mode", &self.mode)
            .field("active", &self.active)
            .field("tokens", &self.tokens)
            .field("max_vis", &self.max_vis)
            .field("pooled_events", &self.free_events.len())
            .finish()
    }
}

impl Default for PrefillStageProfiler {
    fn default() -> Self {
        Self::disabled()
    }
}

impl PrefillStageProfiler {
    /// Create a host-clock profiler (enabled on rank 0, zero-overhead disabled on follower ranks).
    pub fn new(is_rank0: bool) -> Self {
        Self {
            is_rank0,
            mode: if is_rank0 {
                PrefillProfilerMode::HostInstant
            } else {
                PrefillProfilerMode::Disabled
            },
            active: false,
            tokens: 0,
            max_vis: 0,
            fast_paths: PrefillFastPathFlags::default(),
            step_start_instant: None,
            stage_start_instant: [None; PREFILL_STAGE_COUNT],
            stage_acc_ms: [0.0; PREFILL_STAGE_COUNT],
            runtime: None,
            step_start_ev: None,
            active_ev_stage: None,
            pending_ev_spans: Vec::new(),
            free_events: Vec::new(),
            last_snapshot: None,
        }
    }

    /// Create a CUDA-event profiler on rank 0 when `runtime` uses `CudaBackend::RealCuda`,
    /// automatically falling back to `HostInstant` on `MockCpu` and `Disabled` on non-rank0.
    pub fn with_cuda_events(is_rank0: bool, runtime: Arc<CudaRuntime>) -> Self {
        if !is_rank0 {
            return Self::disabled();
        }
        let use_cuda = runtime.backend() == CudaBackend::RealCuda;
        Self {
            is_rank0: true,
            mode: if use_cuda {
                PrefillProfilerMode::CudaEvents
            } else {
                PrefillProfilerMode::HostInstant
            },
            active: false,
            tokens: 0,
            max_vis: 0,
            fast_paths: PrefillFastPathFlags::default(),
            step_start_instant: None,
            stage_start_instant: [None; PREFILL_STAGE_COUNT],
            stage_acc_ms: [0.0; PREFILL_STAGE_COUNT],
            runtime: use_cuda.then_some(runtime),
            step_start_ev: None,
            active_ev_stage: None,
            pending_ev_spans: Vec::with_capacity(if use_cuda { 128 } else { 0 }),
            free_events: Vec::with_capacity(if use_cuda { 256 } else { 0 }),
            last_snapshot: None,
        }
    }

    /// Create an explicitly disabled profiler (zero overhead).
    pub fn disabled() -> Self {
        Self::new(false)
    }

    #[inline]
    pub fn is_rank0(&self) -> bool {
        self.is_rank0
    }

    #[inline]
    pub fn mode(&self) -> PrefillProfilerMode {
        self.mode
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Begin recording a prefill step using host timing (`Instant`).
    #[inline]
    pub fn begin_step(&mut self, tokens: u64, max_vis: u64, fast_paths: PrefillFastPathFlags) {
        self.begin_step_on_stream(tokens, max_vis, fast_paths, None);
    }

    /// Begin recording a prefill step, optionally recording a CUDA start event on `stream`.
    pub fn begin_step_on_stream(
        &mut self,
        tokens: u64,
        max_vis: u64,
        fast_paths: PrefillFastPathFlags,
        stream: Option<&CudaStream>,
    ) {
        if !self.is_rank0 || self.mode == PrefillProfilerMode::Disabled || tokens == 0 {
            self.active = false;
            return;
        }
        self.recycle_in_flight_events();
        self.active = true;
        self.tokens = tokens;
        self.max_vis = max_vis;
        self.fast_paths = fast_paths;
        self.stage_start_instant = [None; PREFILL_STAGE_COUNT];
        self.stage_acc_ms = [0.0; PREFILL_STAGE_COUNT];
        self.step_start_instant = Some(Instant::now());

        if self.mode == PrefillProfilerMode::CudaEvents {
            if let Some(s) = stream {
                if let Some(ev) = self.acquire_event() {
                    if ev.record(s).is_ok() {
                        self.step_start_ev = Some(ev);
                    } else {
                        self.free_events.push(ev);
                    }
                }
            }
        }
    }

    /// Start a coarse host-timed stage span (zero-overhead no-op when inactive).
    #[inline]
    pub fn start_stage(&mut self, stage: PrefillStageKind) {
        if !self.active {
            return;
        }
        self.stage_start_instant[stage.index()] = Some(Instant::now());
    }

    /// End a coarse host-timed stage span and accumulate elapsed milliseconds.
    #[inline]
    pub fn end_stage(&mut self, stage: PrefillStageKind) {
        if !self.active {
            return;
        }
        let idx = stage.index();
        if let Some(t0) = self.stage_start_instant[idx].take() {
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if ms.is_finite() && ms > 0.0 {
                self.stage_acc_ms[idx] += ms;
            }
        }
    }

    /// Start a stage span on `stream` (uses pooled CUDA event in `CudaEvents` mode, else `Instant`).
    #[inline]
    pub fn start_stage_on_stream(&mut self, stage: PrefillStageKind, stream: Option<&CudaStream>) {
        if !self.active {
            return;
        }
        if self.mode == PrefillProfilerMode::CudaEvents {
            if let Some(s) = stream {
                if let Some(ev) = self.acquire_event() {
                    if ev.record(s).is_ok() {
                        if let Some((_, old)) = self.active_ev_stage.replace((stage, ev)) {
                            self.free_events.push(old);
                        }
                        return;
                    }
                    self.free_events.push(ev);
                }
            }
        }
        self.start_stage(stage);
    }

    /// End a stage span on `stream` (records paired CUDA end event in `CudaEvents` mode, else `Instant`).
    #[inline]
    pub fn end_stage_on_stream(&mut self, stage: PrefillStageKind, stream: Option<&CudaStream>) {
        if !self.active {
            return;
        }
        if self.mode == PrefillProfilerMode::CudaEvents {
            if let Some(s) = stream {
                if let Some((active_stage, start_ev)) = self.active_ev_stage.take() {
                    if let Some(end_ev) = self.acquire_event() {
                        if end_ev.record(s).is_ok() {
                            self.pending_ev_spans.push((active_stage, start_ev, end_ev));
                            return;
                        }
                        self.free_events.push(end_ev);
                    }
                    self.free_events.push(start_ev);
                    return;
                }
            }
        }
        self.end_stage(stage);
    }

    /// Directly add a pre-measured duration (in milliseconds) to `stage`.
    #[inline]
    pub fn add_stage_ms(&mut self, stage: PrefillStageKind, ms: f64) {
        if !self.active {
            return;
        }
        if ms.is_finite() && ms > 0.0 {
            self.stage_acc_ms[stage.index()] += ms;
        }
    }

    /// Execute closure `f`, attributing its host wall duration to `stage` when active.
    #[inline]
    pub fn record_stage<R, F: FnOnce() -> R>(&mut self, stage: PrefillStageKind, f: F) -> R {
        if !self.active {
            return f();
        }
        self.start_stage(stage);
        let out = f();
        self.end_stage(stage);
        out
    }

    /// Finalize the active prefill step (host timing), store `last_snapshot`, and publish rank-0
    /// telemetry to `sm75_core::metrics` for immediate consumption by `EngineIsland`.
    pub fn finish_step(&mut self) -> Option<PrefillStageSnapshot> {
        self.finish_step_with_publish(None, true)
    }

    /// Finalize the active prefill step with optional CUDA stream synchronization/event readout,
    /// storing `last_snapshot` and publishing rank-0 telemetry to `sm75_core::metrics`.
    pub fn finish_step_on_stream(&mut self, stream: Option<&CudaStream>) -> Option<PrefillStageSnapshot> {
        self.finish_step_with_publish(stream, true)
    }

    /// Finalize the active prefill step with explicit control over publishing to the shared
    /// `sm75_core::metrics` mailbox (pass `publish = false` in isolated unit tests).
    pub fn finish_step_with_publish(
        &mut self,
        stream: Option<&CudaStream>,
        publish: bool,
    ) -> Option<PrefillStageSnapshot> {
        if !self.active {
            return None;
        }
        self.active = false;

        // Close any still-open host stage spans cleanly without panicking.
        for stage in PrefillStageKind::ALL {
            let idx = stage.index();
            if let Some(t0) = self.stage_start_instant[idx].take() {
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                if ms.is_finite() && ms > 0.0 {
                    self.stage_acc_ms[idx] += ms;
                }
            }
        }

        let mut gpu_total_ms: Option<f64> = None;
        if self.mode == PrefillProfilerMode::CudaEvents {
            if let Some(s) = stream {
                if let Some((active_stage, start_ev)) = self.active_ev_stage.take() {
                    if let Some(end_ev) = self.acquire_event() {
                        if end_ev.record(s).is_ok() {
                            self.pending_ev_spans.push((active_stage, start_ev, end_ev));
                        } else {
                            self.free_events.push(end_ev);
                            self.free_events.push(start_ev);
                        }
                    } else {
                        self.free_events.push(start_ev);
                    }
                }
                if let Some(step_start_ev) = self.step_start_ev.take() {
                    if let Some(step_end_ev) = self.acquire_event() {
                        if step_end_ev.record(s).is_ok() && step_end_ev.synchronize().is_ok() {
                            if let Ok(ms) = step_end_ev.elapsed_ms_since(&step_start_ev) {
                                let ms64 = f64::from(ms);
                                if ms64.is_finite() && ms64 >= 0.0 {
                                    gpu_total_ms = Some(ms64);
                                }
                            }
                            let spans = std::mem::take(&mut self.pending_ev_spans);
                            for (stage, ev0, ev1) in spans {
                                if let Ok(ms) = ev1.elapsed_ms_since(&ev0) {
                                    let ms64 = f64::from(ms);
                                    if ms64.is_finite() && ms64 > 0.0 {
                                        self.stage_acc_ms[stage.index()] += ms64;
                                    }
                                }
                                self.free_events.push(ev0);
                                self.free_events.push(ev1);
                            }
                        }
                        self.free_events.push(step_end_ev);
                    }
                    self.free_events.push(step_start_ev);
                }
            }
            self.recycle_in_flight_events();
        }

        let host_total_ms = self
            .step_start_instant
            .take()
            .map(|t0| t0.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let stage_sum_ms: f64 = self.stage_acc_ms.iter().copied().sum();
        let total_ms = gpu_total_ms
            .filter(|v| *v > 0.0)
            .unwrap_or(host_total_ms)
            .max(stage_sum_ms);

        let snap = PrefillStageSnapshot {
            tokens: self.tokens,
            max_vis: self.max_vis,
            total_ms,
            stage_ms: self.stage_acc_ms,
            fast_paths: self.fast_paths,
        }
        .sanitized();

        self.last_snapshot = Some(snap.clone());
        if publish && self.is_rank0 {
            publish_prefill_stage_snapshot(snap.clone());
        }
        Some(snap)
    }

    /// Take the latest completed snapshot (direct target for `ModelForward::take_prefill_stage_timings`).
    #[inline]
    pub fn take_last_snapshot(&mut self) -> Option<PrefillStageSnapshot> {
        self.last_snapshot.take()
    }

    fn acquire_event(&mut self) -> Option<CudaEvent> {
        if let Some(ev) = self.free_events.pop() {
            return Some(ev);
        }
        self.runtime.as_ref()?.create_timing_event().ok()
    }

    fn recycle_in_flight_events(&mut self) {
        if let Some(ev) = self.step_start_ev.take() {
            self.free_events.push(ev);
        }
        if let Some((_, ev)) = self.active_ev_stage.take() {
            self.free_events.push(ev);
        }
        for (_, ev0, ev1) in self.pending_ev_spans.drain(..) {
            self.free_events.push(ev0);
            self.free_events.push(ev1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

    #[test]
    fn non_rank0_and_disabled_profiler_are_zero_overhead_noops() {
        let mut follower = PrefillStageProfiler::new(false);
        assert_eq!(follower.mode(), PrefillProfilerMode::Disabled);
        assert!(!follower.is_rank0());
        follower.begin_step(4096, 32768, PrefillFastPathFlags::default());
        assert!(!follower.is_active());
        follower.add_stage_ms(PrefillStageKind::Gdn, 12.5);
        assert!(follower.finish_step_with_publish(None, false).is_none());
        assert!(follower.take_last_snapshot().is_none());
    }

    #[test]
    fn rank0_host_profiler_accumulates_stages_and_emits_snapshot() {
        let mut prof = PrefillStageProfiler::new(true);
        assert_eq!(prof.mode(), PrefillProfilerMode::HostInstant);
        let fp = PrefillFastPathFlags {
            hc_fp16_fused: true,
            qsa_rev32k: true,
            split_index_qk: true,
            moe_gdn_strided: true,
            async_ag_i32: true,
            fp8_half_ring: false,
            sp4_l0_ple: true,
            ..Default::default()
        };
        prof.begin_step(2048, 16384, fp);
        assert!(prof.is_active());
        prof.add_stage_ms(PrefillStageKind::EmbedPle, 1.5);
        prof.add_stage_ms(PrefillStageKind::Hc, 3.0);
        prof.add_stage_ms(PrefillStageKind::Gdn, 25.0);
        prof.add_stage_ms(PrefillStageKind::QsaIndexer, 8.0);
        prof.add_stage_ms(PrefillStageKind::QsaAttn, 18.5);
        prof.add_stage_ms(PrefillStageKind::MoeOrMlp, 40.0);
        prof.add_stage_ms(PrefillStageKind::CommAr, 12.0);
        prof.add_stage_ms(PrefillStageKind::LmHead, 2.0);
        let res = prof.record_stage(PrefillStageKind::FullOrSwaAttn, || 42usize);
        assert_eq!(res, 42);

        let snap = prof
            .finish_step_with_publish(None, false)
            .expect("rank0 snapshot");
        assert!(!prof.is_active());
        assert_eq!(snap.tokens, 2048);
        assert_eq!(snap.max_vis, 16384);
        assert_eq!(snap.fast_paths, fp);
        assert!((snap.stage_ms[PrefillStageKind::Gdn.index()] - 25.0).abs() < 1e-6);
        assert!((snap.stage_ms[PrefillStageKind::MoeOrMlp.index()] - 40.0).abs() < 1e-6);
        assert!(snap.total_ms >= 110.0);
        assert_eq!(prof.take_last_snapshot(), Some(snap));
        assert!(prof.take_last_snapshot().is_none());
    }

    #[test]
    fn mock_cuda_runtime_gracefully_uses_host_mode() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut prof = PrefillStageProfiler::with_cuda_events(true, rt);
        assert_eq!(prof.mode(), PrefillProfilerMode::HostInstant);
        prof.begin_step_on_stream(512, 1024, PrefillFastPathFlags::default(), Some(&stream));
        prof.start_stage_on_stream(PrefillStageKind::FullOrSwaAttn, Some(&stream));
        prof.add_stage_ms(PrefillStageKind::FullOrSwaAttn, 5.0);
        prof.end_stage_on_stream(PrefillStageKind::FullOrSwaAttn, Some(&stream));
        let snap = prof.finish_step_with_publish(Some(&stream), false).unwrap();
        assert!(snap.stage_ms[PrefillStageKind::FullOrSwaAttn.index()] >= 5.0);
    }
}
