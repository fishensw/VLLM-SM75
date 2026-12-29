//! CUDA event layer profiler and prefill dispatch counters for Qwen4.
//! Enabled only when `--profile-layers` / `SM75_PROFILE_LAYERS=1` is set.

use sm75_core::Result;
use sm75_cuda::{CudaEvent, CudaRuntime, CudaStream};
use std::sync::Arc;

pub(super) const PROF_CATS: usize = 9;
pub(super) const PROF_EMBED_PLE: usize = 0;
pub(super) const PROF_HC: usize = 1;
pub(super) const PROF_GDN: usize = 2;
pub(super) const PROF_QSA_PROJ_IDX: usize = 3;
pub(super) const PROF_QSA_ATTN_DCP: usize = 4;
pub(super) const PROF_MOE_ROUTED: usize = 5;
pub(super) const PROF_MOE_SHARED: usize = 6;
pub(super) const PROF_COMM_AR: usize = 7;
pub(super) const PROF_LM_HEAD: usize = 8;

// Count successful BQ launches per sequence, completed paths per layer/microbatch.
#[derive(Debug, Default, PartialEq)]
pub(super) struct PrefillDispatch {
    pub(super) microbatch_tokens: Vec<usize>,
    pub(super) hc_sp: bool,
    pub(super) compact_sp4: bool,
    pub(super) push_sp4: bool,
    pub(super) overflow_reads: usize,
    pub(super) bq2_launches: usize,
    pub(super) bq4_launches: usize,
    pub(super) direct_completed: usize,
    pub(super) fa2_completed: usize,
    pub(super) legacy_qsa: usize,
    pub(super) nvfp4_2cta: usize,
    pub(super) nvfp4_bm128: usize,
    pub(super) fused_int8: usize,
    pub(super) unfused_moe: usize,
}

/// Zero-overhead-when-disabled CUDA Event layer profiler (`--profile-layers` / `SM75_PROFILE_LAYERS=1`).
pub(super) struct LayerProfiler {
    pub(super) dispatch: PrefillDispatch,
    pub(super) disable_graph: bool,
    pub(super) eager_decode_done: bool,
    pub(super) decode_step_counter: u64,
    pub(super) prefill_step_counter: u64,
    pub(super) events: Vec<CudaEvent>,
    pub(super) spans: Vec<(usize, usize, usize)>, // (start_ev_idx, end_ev_idx, category)
    pub(super) cursor: usize,
    pub(super) step_start_ev: CudaEvent,
    pub(super) step_end_ev: CudaEvent,
    pub(super) graph_start_ev: CudaEvent,
    pub(super) graph_end_ev: CudaEvent,
    pub(super) last_ple_ms: f64,
    pub(super) last_h2d_ms: f64,
}

impl LayerProfiler {
    pub(super) fn new(runtime: &Arc<CudaRuntime>, disable_graph: bool) -> Result<Self> {
        let initial_cap = 900usize;
        let mut events = Vec::with_capacity(initial_cap);
        for _ in 0..initial_cap {
            events.push(runtime.create_timing_event()?);
        }
        Ok(Self {
            dispatch: PrefillDispatch::default(),
            disable_graph,
            eager_decode_done: false,
            decode_step_counter: 0,
            prefill_step_counter: 0,
            events,
            spans: Vec::with_capacity(initial_cap / 2),
            cursor: 0,
            step_start_ev: runtime.create_timing_event()?,
            step_end_ev: runtime.create_timing_event()?,
            graph_start_ev: runtime.create_timing_event()?,
            graph_end_ev: runtime.create_timing_event()?,
            last_ple_ms: 0.0,
            last_h2d_ms: 0.0,
        })
    }

    #[inline]
    pub(super) fn reset_step(&mut self) {
        self.dispatch = PrefillDispatch::default();
        self.spans.clear();
        self.cursor = 0;
    }

    #[inline]
    pub(super) fn alloc_and_record(&mut self, runtime: &Arc<CudaRuntime>, stream: &CudaStream) -> Result<usize> {
        let idx = self.cursor;
        if idx >= self.events.len() {
            self.events.push(runtime.create_timing_event()?);
        }
        self.events[idx].record(stream)?;
        self.cursor = idx + 1;
        Ok(idx)
    }

    #[inline]
    pub(super) fn begin(&mut self, runtime: &Arc<CudaRuntime>, stream: &CudaStream) -> Result<usize> {
        self.alloc_and_record(runtime, stream)
    }

    #[inline]
    pub(super) fn end(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        start_idx: usize,
        cat: usize,
    ) -> Result<()> {
        let end_idx = self.alloc_and_record(runtime, stream)?;
        self.spans.push((start_idx, end_idx, cat));
        Ok(())
    }

    pub(super) fn summarize_and_log(
        &mut self,
        rank: usize,
        mode: &str,
        num_seqs: usize,
        total_tokens: usize,
        max_vis: i32,
        is_prefill: bool,
    ) -> Result<()> {
        let step_num = if is_prefill {
            self.prefill_step_counter += 1;
            self.prefill_step_counter
        } else {
            self.decode_step_counter += 1;
            self.decode_step_counter
        };
        if rank != 0 {
            return Ok(());
        }
        if is_prefill {
            tracing::info!(step = step_num, total_tokens, dispatch = ?self.dispatch, "Qwen4 prefill dispatch");
        }
        if !is_prefill && step_num > 1 && (step_num % 32) != 0 {
            return Ok(());
        }
        let total_ms = self
            .step_end_ev
            .elapsed_ms_since(&self.step_start_ev)
            .unwrap_or(0.0)
            .max(1e-6);
        let mut cat_ms = [0.0f64; PROF_CATS];
        for &(s_idx, e_idx, cat) in &self.spans {
            if cat < PROF_CATS {
                if let Ok(dt) = self.events[e_idx].elapsed_ms_since(&self.events[s_idx]) {
                    cat_ms[cat] += dt.max(0.0) as f64;
                }
            }
        }
        let tot = total_ms as f64;
        let pct = |v: f64| 100.0 * v / tot;
        tracing::info!(
            "[profile-layers] mode={} step={} seqs={} toks={} max_vis={} total={:.3}ms | \
             embed_ple={:.3}ms({:.1}%) hc={:.3}ms({:.1}%) gdn_proj_and_core={:.3}ms({:.1}%) \
             qsa_proj_and_indexer={:.3}ms({:.1}%) qsa_attn_and_dcp={:.3}ms({:.1}%) \
             moe_routed={:.3}ms({:.1}%) moe_shared={:.3}ms({:.1}%) comm_ar={:.3}ms({:.1}%) \
             lm_head_and_sample={:.3}ms({:.1}%)",
            mode,
            step_num,
            num_seqs,
            total_tokens,
            max_vis,
            tot,
            cat_ms[PROF_EMBED_PLE],
            pct(cat_ms[PROF_EMBED_PLE]),
            cat_ms[PROF_HC],
            pct(cat_ms[PROF_HC]),
            cat_ms[PROF_GDN],
            pct(cat_ms[PROF_GDN]),
            cat_ms[PROF_QSA_PROJ_IDX],
            pct(cat_ms[PROF_QSA_PROJ_IDX]),
            cat_ms[PROF_QSA_ATTN_DCP],
            pct(cat_ms[PROF_QSA_ATTN_DCP]),
            cat_ms[PROF_MOE_ROUTED],
            pct(cat_ms[PROF_MOE_ROUTED]),
            cat_ms[PROF_MOE_SHARED],
            pct(cat_ms[PROF_MOE_SHARED]),
            cat_ms[PROF_COMM_AR],
            pct(cat_ms[PROF_COMM_AR]),
            cat_ms[PROF_LM_HEAD],
            pct(cat_ms[PROF_LM_HEAD]),
        );
        Ok(())
    }

    pub(super) fn log_graph_replay(
        &mut self,
        rank: usize,
        num_seqs: usize,
        total_tokens: usize,
        max_vis: i32,
        finalize_ms: f64,
    ) {
        self.decode_step_counter += 1;
        let step_num = self.decode_step_counter;
        if rank != 0 || (step_num % 32) != 0 {
            return;
        }
        let graph_gpu_ms = self
            .graph_end_ev
            .elapsed_ms_since(&self.graph_start_ev)
            .unwrap_or(0.0) as f64;
        let host_ms = self.last_ple_ms + self.last_h2d_ms + finalize_ms;
        tracing::info!(
            "[profile-layers] mode=decode_graph step={} seqs={} toks={} max_vis={} total={:.3}ms | \
             ple_ms={:.3} h2d_ms={:.3} graph_gpu_ms={:.3} finalize_ms={:.3} host_ms={:.3} \
             (set SM75_PROFILE_DISABLE_GRAPH=1 for per-step eager category breakdown)",
            step_num,
            num_seqs,
            total_tokens,
            max_vis,
            graph_gpu_ms + host_ms,
            self.last_ple_ms,
            self.last_h2d_ms,
            graph_gpu_ms,
            finalize_ms,
            host_ms,
        );
    }
}

#[inline]
pub(super) fn prof_begin_opt(
    profiler: &mut Option<LayerProfiler>,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    active: bool,
) -> Result<usize> {
    if !active {
        return Ok(usize::MAX);
    }
    if let Some(ref mut p) = profiler {
        return p.begin(runtime, stream);
    }
    Ok(usize::MAX)
}

#[inline]
pub(super) fn prof_end_opt(
    profiler: &mut Option<LayerProfiler>,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    active: bool,
    start_idx: usize,
    cat: usize,
) -> Result<()> {
    if !active || start_idx == usize::MAX {
        return Ok(());
    }
    if let Some(ref mut p) = profiler {
        return p.end(runtime, stream, start_idx, cat);
    }
    Ok(())
}
