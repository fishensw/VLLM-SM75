use super::*;

/// Dedicated lossless FP16 Prefill P2P AllReduce state (Contract C-002 P0-1).
/// Strictly isolated from Decode CUDA Graph `P2pScratchBuffers` and strictly lossless FP16.
pub(super) struct Qwen4PrefillP2pState {
    pub(super) ar_buf: DeviceBuffer,
    pub(super) ar_scratch: DeviceBuffer,
    pub(super) peer_ptrs_host: Vec<*mut c_void>,
    pub(super) cap_elems: usize,
    pub(super) route: PrefillCollectiveRoute,
    /// True iff startup BAR1 `sm75_p2p_sm_uva_canary` passed on full-mesh switch P2P so
    /// lossless `p2p_push_reducescatter4_fp16` / `p2p_push_allgather4_fp16` can run for SP4-HC.
    pub(super) push_sp4_ok: bool,
    pub(super) push_sig: Option<DeviceBuffer>,
    pub(super) push_peer_sigs_host: Vec<*mut u32>,
    pub(super) push_step_seq: AtomicU32,
}

// A fast rank must not enqueue a device-side peer wait while another rank
// is still inside its first GDN output GEMM submission. Vote on host return,
// never on GPU completion. Preserve the original error on the failing rank.
pub(super) fn agree_first_sp4_mixer(sync: &TpSyncState, rank: usize, local: Result<()>) -> Result<()> {
    let ready = sync.barrier_all_ok(rank as u32, local.is_ok());
    local?;
    if !ready {
        return Err(Sm75Error::Internal(
            "SP4 first mixer submission failed on a peer before reduce-scatter".into(),
        ));
    }
    Ok(())
}

unsafe impl Send for Qwen4PrefillP2pState {}
unsafe impl Sync for Qwen4PrefillP2pState {}

/// Contract C-202: Active 100% lossless FP16+FP32 2-MB Prefill Full AllReduce backend
/// (`DirectP2pButterfly`, `HierP2pHostPinned`, or `HostPinnedAsyncCoarse`).
/// Strictly isolated to Prefill (`!in_cuda_graph && has_prefill`); Decode CUDA Graph untouched.
#[derive(Clone)]
pub(super) enum PrefillAr2MbBackend {
    DirectP2pButterfly(Arc<DirectP2pButterflyArState>),
    HierP2pHostPinned(Arc<HierPairP2pHostPinnedState>),
    HostPinnedAsyncCoarse(Arc<AsyncCoarseAr2MbWorker>),
}

/// Non-blocking completion ticket for a submitted Contract C-202 (or legacy fallback)
/// 2-MB Prefill Full AllReduce.
pub(super) enum PrefillAr2MbTicket {
    DirectP2pButterfly(DirectP2pButterflyTicket),
    HierP2pHostPinned(HierPairP2pTicket),
    HostPinnedAsyncCoarse(AsyncCoarseAr2MbTicket),
    LegacyHostPinned {
        epoch: u64,
        out_ptr: *mut c_void,
        num_elems: usize,
    },
    AlreadyDone,
}

impl PrefillAr2MbBackend {
    #[inline]
    pub(super) fn route(&self) -> PrefillArRoute {
        match self {
            Self::DirectP2pButterfly(_) => PrefillArRoute::DirectP2pButterfly,
            Self::HierP2pHostPinned(_) => PrefillArRoute::HierP2pHostPinned,
            Self::HostPinnedAsyncCoarse(_) => PrefillArRoute::HostPinnedAsyncCoarse,
        }
    }

    #[inline]
    pub(super) fn world_size(&self) -> usize {
        match self {
            Self::DirectP2pButterfly(st) => st.world_size(),
            Self::HierP2pHostPinned(st) => st.world_size(),
            Self::HostPinnedAsyncCoarse(st) => st.world_size(),
        }
    }

    #[inline]
    pub(super) fn cap_elems(&self) -> usize {
        match self {
            Self::DirectP2pButterfly(st) => st.cap_elems(),
            Self::HierP2pHostPinned(st) => st.cap_elems(),
            Self::HostPinnedAsyncCoarse(st) => st.cap_elems(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn submit_slot(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        stream: &CudaStream,
    ) -> Result<PrefillAr2MbTicket> {
        match self {
            Self::DirectP2pButterfly(st) => {
                if num_elems <= st.cap_elems() {
                    let tk =
                        st.begin_allreduce_slot(rank, in_ptr, out_ptr, num_elems, slot, stream)?;
                    Ok(PrefillAr2MbTicket::DirectP2pButterfly(tk))
                } else {
                    st.allreduce_fp16_slot(rank, in_ptr, out_ptr, num_elems, slot, stream)?;
                    Ok(PrefillAr2MbTicket::AlreadyDone)
                }
            }
            Self::HierP2pHostPinned(st) => {
                let tk =
                    st.submit_allreduce_fp16_slot(rank, in_ptr, out_ptr, num_elems, slot, stream)?;
                Ok(PrefillAr2MbTicket::HierP2pHostPinned(tk))
            }
            Self::HostPinnedAsyncCoarse(st) => {
                let tk = st.submit_allreduce_fp16(rank, in_ptr, out_ptr, num_elems, stream)?;
                Ok(PrefillAr2MbTicket::HostPinnedAsyncCoarse(tk))
            }
        }
    }

    pub(super) fn wait_ticket(
        &self,
        ticket: PrefillAr2MbTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        match (self, ticket) {
            (_, PrefillAr2MbTicket::AlreadyDone) => Ok(()),
            (Self::DirectP2pButterfly(st), PrefillAr2MbTicket::DirectP2pButterfly(tk)) => {
                st.wait_ticket(tk, consume_stream)
            }
            (Self::HierP2pHostPinned(st), PrefillAr2MbTicket::HierP2pHostPinned(tk)) => {
                st.wait_ticket(tk, consume_stream)
            }
            (Self::HostPinnedAsyncCoarse(st), PrefillAr2MbTicket::HostPinnedAsyncCoarse(tk)) => {
                st.wait_ticket(tk, consume_stream)
            }
            _ => Err(Sm75Error::Internal(
                "mismatched PrefillAr2MbTicket variant for active C-202 backend".into(),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn allreduce_fp16_slot(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        match self {
            Self::DirectP2pButterfly(st) => {
                st.allreduce_fp16_slot(rank, in_ptr, out_ptr, num_elems, slot, stream)
            }
            Self::HierP2pHostPinned(st) => {
                st.allreduce_fp16_slot(rank, in_ptr, out_ptr, num_elems, slot, stream)
            }
            Self::HostPinnedAsyncCoarse(st) => {
                st.allreduce_fp16(rank, in_ptr, out_ptr, num_elems, stream)
            }
        }
    }

    /// Contract C-402: Lossless bitwise-exact `i32` AllGather routed through the active C-202
    /// Prefill AR backend (`DirectP2pButterfly` / `HierP2pHostPinned` / `HostPinnedAsyncCoarse`),
    /// auto-tiled for arbitrary `shard_i32_elems` with ZERO NCCL fallback.
    pub(super) unsafe fn all_gather_i32(
        &self,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        match self {
            Self::DirectP2pButterfly(st) => {
                st.all_gather_i32(rank, in_shard_i32, out_full_i32, shard_i32_elems, compute_stream)
            }
            Self::HierP2pHostPinned(st) => {
                st.all_gather_i32(rank, in_shard_i32, out_full_i32, shard_i32_elems, compute_stream)
            }
            Self::HostPinnedAsyncCoarse(st) => {
                st.all_gather_i32(rank, in_shard_i32, out_full_i32, shard_i32_elems, compute_stream)
            }
        }
    }

    pub(super) unsafe fn allreduce_fp16(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        match self {
            Self::DirectP2pButterfly(st) => {
                st.allreduce_fp16(rank, in_ptr, out_ptr, num_elems, stream)
            }
            Self::HierP2pHostPinned(st) => {
                st.allreduce_fp16(rank, in_ptr, out_ptr, num_elems, stream)
            }
            Self::HostPinnedAsyncCoarse(st) => {
                st.allreduce_fp16(rank, in_ptr, out_ptr, num_elems, stream)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn submit_prefill_ar_2mb(
    c202_ar: Option<&PrefillAr2MbBackend>,
    hp_ar: Option<&Arc<HostPinnedAllReduceState>>,
    rank: usize,
    tp: usize,
    in_ptr: *const c_void,
    out_ptr: *mut c_void,
    elems: usize,
    slot: usize,
    stream: &CudaStream,
) -> Result<PrefillAr2MbTicket> {
    if let Some(c202) = c202_ar {
        if tp == c202.world_size() && elems <= c202.cap_elems() {
            return c202.submit_slot(rank, in_ptr, out_ptr, elems, slot, stream);
        }
    }
    if let Some(hp) = hp_ar {
        if elems <= hp.cap_elems() {
            let epoch = hp.begin_d2h(rank, in_ptr, elems, stream)?;
            return Ok(PrefillAr2MbTicket::LegacyHostPinned {
                epoch,
                out_ptr,
                num_elems: elems,
            });
        }
    }
    if let Some(c202) = c202_ar {
        if tp == c202.world_size() {
            c202.allreduce_fp16_slot(rank, in_ptr, out_ptr, elems, slot, stream)?;
            return Ok(PrefillAr2MbTicket::AlreadyDone);
        }
    }
    if let Some(hp) = hp_ar {
        hp.allreduce_fp16(rank, in_ptr, out_ptr, elems, stream)?;
        return Ok(PrefillAr2MbTicket::AlreadyDone);
    }
    Err(Sm75Error::Internal(
        "2-MB Full-Token AR Ping-Pong requires C-202 or legacy HostPinned AR state".into(),
    ))
}

pub(super) unsafe fn wait_prefill_ar_2mb(
    c202_ar: Option<&PrefillAr2MbBackend>,
    hp_ar: Option<&Arc<HostPinnedAllReduceState>>,
    rank: usize,
    ticket: PrefillAr2MbTicket,
    stream: &CudaStream,
) -> Result<()> {
    match ticket {
        PrefillAr2MbTicket::AlreadyDone => Ok(()),
        PrefillAr2MbTicket::LegacyHostPinned {
            epoch,
            out_ptr,
            num_elems,
        } => {
            let hp = hp_ar.ok_or_else(|| {
                Sm75Error::Internal("missing host_pinned_ar for legacy AR ticket".into())
            })?;
            hp.finish_reduce_and_h2d(rank, out_ptr, num_elems, epoch, stream)
        }
        other => {
            let c202 = c202_ar.ok_or_else(|| {
                Sm75Error::Internal("missing c202_prefill_ar for C-202 AR ticket".into())
            })?;
            c202.wait_ticket(other, stream)
        }
    }
}

/// Shared intra-process 2-rank DCP2 rendezvous + event + host-pinned staging registry for
/// double-buffered FP16 `local_o` + `float2` LSE A2A (`sm75_dcp2_a2a_lse_reduce_fp16_gated`).
pub(super) struct Dcp2Fp16PairGroup {
    pub(super) ready_epoch: [[AtomicU64; 2]; 2],
    pub(super) done_epoch: [[AtomicU64; 2]; 2],
    pub(super) ev_ready: [Mutex<[Option<Arc<CudaEvent>>; 2]>; 2],
    pub(super) ev_done: [Mutex<[Option<Arc<CudaEvent>>; 2]>; 2],
    pub(super) o_ptrs: [Mutex<[*mut c_void; 2]>; 2],
    pub(super) lse_ptrs: [Mutex<[*mut f32; 2]>; 2],
    // Host-pinned double-buffered `[slot 0..2][dcp_rank 0..2]` staging for PHB/NODE hosts
    // (`!switch_full_mesh`), avoiding slow ~0.8 GB/s remote BAR1 SM UVA reads!
    pub(super) host_o: Mutex<Option<[[PinnedBuffer; 2]; 2]>>,
    pub(super) host_lse: Mutex<Option<[[PinnedBuffer; 2]; 2]>>,
}

unsafe impl Send for Dcp2Fp16PairGroup {}
unsafe impl Sync for Dcp2Fp16PairGroup {}

pub(super) static DCP2_FP16_GROUP_REGISTRY: OnceLock<Mutex<HashMap<Vec<i32>, Arc<Dcp2Fp16PairGroup>>>> =
    OnceLock::new();

impl Dcp2Fp16PairGroup {
    pub(super) fn get_or_init(dcp_device_ids: &[i32]) -> Arc<Self> {
        let key = dcp_device_ids.to_vec();
        let reg = DCP2_FP16_GROUP_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = reg.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(guard.entry(key).or_insert_with(|| {
            Arc::new(Self {
                ready_epoch: std::array::from_fn(|_| [AtomicU64::new(0), AtomicU64::new(0)]),
                done_epoch: std::array::from_fn(|_| [AtomicU64::new(0), AtomicU64::new(0)]),
                ev_ready: std::array::from_fn(|_| Mutex::new([None, None])),
                ev_done: std::array::from_fn(|_| Mutex::new([None, None])),
                o_ptrs: std::array::from_fn(|_| {
                    Mutex::new([std::ptr::null_mut(), std::ptr::null_mut()])
                }),
                lse_ptrs: std::array::from_fn(|_| {
                    Mutex::new([std::ptr::null_mut(), std::ptr::null_mut()])
                }),
                host_o: Mutex::new(None),
                host_lse: Mutex::new(None),
            })
        }))
    }
}

/// Double-buffered lossless FP16 `local_o` + `float2` LSE stage for `sm75_dcp2_a2a_lse_reduce_fp16_gated`
/// (`2 * 512 * 8 * 256 * 2 = 4 MiB` + `64 KiB` per rank -> 2x less PCIe traffic than FP32 DCP2!).
/// - `use_host_pinned == true` (`!switch_full_mesh`): D2H -> shared pinned host RAM -> H2D into
///   local `o_bufs`/`lse_bufs` -> 100% local GPU reduce (~6 GB/s DMA vs ~0.8 GB/s PHB SM UVA).
/// - `use_host_pinned == false` (`switch_full_mesh`): direct BAR1 UVA cross-GPU event-fenced path.
pub(super) struct Dcp2Fp16Stage {
    pub(super) max_chunk_tokens: usize,
    pub(super) use_host_pinned: bool,
    pub(super) o_bufs: [DeviceBuffer; 2],
    pub(super) lse_bufs: [DeviceBuffer; 2],
    pub(super) ev_ready: [Arc<CudaEvent>; 2],
    pub(super) ev_done: [Arc<CudaEvent>; 2],
    pub(super) peer_o_ptrs: [[*mut c_void; 2]; 2],
    pub(super) peer_lse_ptrs: [[*mut f32; 2]; 2],
    pub(super) host_o_ptrs: [[*mut c_void; 2]; 2],
    pub(super) host_lse_ptrs: [[*mut c_void; 2]; 2],
    pub(super) peer_ev_ready: [Arc<CudaEvent>; 2],
    pub(super) peer_ev_done: [Arc<CudaEvent>; 2],
    pub(super) group: Arc<Dcp2Fp16PairGroup>,
    pub(super) epoch: AtomicU64,
}

unsafe impl Send for Dcp2Fp16Stage {}
unsafe impl Sync for Dcp2Fp16Stage {}

impl Dcp2Fp16Stage {
    pub(super) const CHUNK_TOKENS: usize = 6144;

    #[allow(clippy::too_many_arguments)]
    pub(super) fn allocate_and_register(
        runtime: &Arc<CudaRuntime>,
        dcp_rank: usize,
        dcp_device_ids: &[i32],
        total_dcp_heads: usize,
        use_host_pinned: bool,
        tp_sync: &TpSyncState,
        global_rank: usize,
    ) -> Result<Option<Self>> {
        if dcp_device_ids.len() != 2 || dcp_rank >= 2 {
            return Ok(None);
        }
        let o_bytes = Self::CHUNK_TOKENS * total_dcp_heads * 256 * 2;
        let lse_bytes = Self::CHUNK_TOKENS * total_dcp_heads * 2 * 4;
        let group = Dcp2Fp16PairGroup::get_or_init(dcp_device_ids);

        let init_res = (|| -> Result<(
            [DeviceBuffer; 2],
            [DeviceBuffer; 2],
            [Arc<CudaEvent>; 2],
            [Arc<CudaEvent>; 2],
            [[*mut c_void; 2]; 2],
            [[*mut c_void; 2]; 2],
        )> {
            let o0 = runtime.alloc_device(o_bytes)?;
            let o1 = runtime.alloc_device(o_bytes)?;
            let l0 = runtime.alloc_device(lse_bytes)?;
            let l1 = runtime.alloc_device(lse_bytes)?;
            let er0 = Arc::new(runtime.create_event()?);
            let er1 = Arc::new(runtime.create_event()?);
            let ed0 = Arc::new(runtime.create_event()?);
            let ed1 = Arc::new(runtime.create_event()?);

            let (host_o_ptrs, host_lse_ptrs) = if use_host_pinned {
                let alloc_2x2 = |bytes: usize| -> Result<[[PinnedBuffer; 2]; 2]> {
                    Ok([
                        [
                            PinnedBuffer::new(Arc::clone(runtime), bytes)?,
                            PinnedBuffer::new(Arc::clone(runtime), bytes)?,
                        ],
                        [
                            PinnedBuffer::new(Arc::clone(runtime), bytes)?,
                            PinnedBuffer::new(Arc::clone(runtime), bytes)?,
                        ],
                    ])
                };
                let ho_ptrs = {
                    let mut ho = group.host_o.lock().unwrap_or_else(|e| e.into_inner());
                    if ho.as_ref().map_or(true, |b| b[0][0].len() < o_bytes) {
                        *ho = Some(alloc_2x2(o_bytes)?);
                    }
                    let b = ho.as_mut().unwrap();
                    [
                        [b[0][0].as_mut_ptr(), b[0][1].as_mut_ptr()],
                        [b[1][0].as_mut_ptr(), b[1][1].as_mut_ptr()],
                    ]
                };
                let hl_ptrs = {
                    let mut hl = group.host_lse.lock().unwrap_or_else(|e| e.into_inner());
                    if hl.as_ref().map_or(true, |b| b[0][0].len() < lse_bytes) {
                        *hl = Some(alloc_2x2(lse_bytes)?);
                    }
                    let b = hl.as_mut().unwrap();
                    [
                        [b[0][0].as_mut_ptr(), b[0][1].as_mut_ptr()],
                        [b[1][0].as_mut_ptr(), b[1][1].as_mut_ptr()],
                    ]
                };
                (ho_ptrs, hl_ptrs)
            } else {
                ([[std::ptr::null_mut(); 2]; 2], [[std::ptr::null_mut(); 2]; 2])
            };

            {
                let mut g_o0 = group.o_ptrs[0].lock().unwrap_or_else(|e| e.into_inner());
                g_o0[dcp_rank] = o0.raw_mut_ptr();
                let mut g_o1 = group.o_ptrs[1].lock().unwrap_or_else(|e| e.into_inner());
                g_o1[dcp_rank] = o1.raw_mut_ptr();
                let mut g_l0 = group.lse_ptrs[0].lock().unwrap_or_else(|e| e.into_inner());
                g_l0[dcp_rank] = l0.raw_mut_ptr() as *mut f32;
                let mut g_l1 = group.lse_ptrs[1].lock().unwrap_or_else(|e| e.into_inner());
                g_l1[dcp_rank] = l1.raw_mut_ptr() as *mut f32;
                let mut g_er0 = group.ev_ready[0].lock().unwrap_or_else(|e| e.into_inner());
                g_er0[dcp_rank] = Some(Arc::clone(&er0));
                let mut g_er1 = group.ev_ready[1].lock().unwrap_or_else(|e| e.into_inner());
                g_er1[dcp_rank] = Some(Arc::clone(&er1));
                let mut g_ed0 = group.ev_done[0].lock().unwrap_or_else(|e| e.into_inner());
                g_ed0[dcp_rank] = Some(Arc::clone(&ed0));
                let mut g_ed1 = group.ev_done[1].lock().unwrap_or_else(|e| e.into_inner());
                g_ed1[dcp_rank] = Some(Arc::clone(&ed1));
            }
            Ok(([o0, o1], [l0, l1], [er0, er1], [ed0, ed1], host_o_ptrs, host_lse_ptrs))
        })();

        // Lockstep barrier across all ranks before reading peer pointers/events.
        if !tp_sync.barrier_all_ok(global_rank as u32, init_res.is_ok()) {
            let _ = init_res?;
            return Ok(None);
        }
        let (o_bufs, lse_bufs, ev_ready, ev_done, host_o_ptrs, host_lse_ptrs) = init_res?;

        let peer = 1 - dcp_rank;
        let peer_o0 = *group.o_ptrs[0].lock().unwrap_or_else(|e| e.into_inner());
        let peer_o1 = *group.o_ptrs[1].lock().unwrap_or_else(|e| e.into_inner());
        let peer_l0 = *group.lse_ptrs[0].lock().unwrap_or_else(|e| e.into_inner());
        let peer_l1 = *group.lse_ptrs[1].lock().unwrap_or_else(|e| e.into_inner());
        let peer_er0 = group.ev_ready[0]
            .lock()
            .unwrap_or_else(|e| e.into_inner())[peer]
            .clone();
        let peer_er1 = group.ev_ready[1]
            .lock()
            .unwrap_or_else(|e| e.into_inner())[peer]
            .clone();
        let peer_ed0 = group.ev_done[0]
            .lock()
            .unwrap_or_else(|e| e.into_inner())[peer]
            .clone();
        let peer_ed1 = group.ev_done[1]
            .lock()
            .unwrap_or_else(|e| e.into_inner())[peer]
            .clone();

        let (Some(per0), Some(per1), Some(ped0), Some(ped1)) =
            (peer_er0, peer_er1, peer_ed0, peer_ed1)
        else {
            return Ok(None);
        };
        if peer_o0.iter().any(|p| p.is_null())
            || peer_o1.iter().any(|p| p.is_null())
            || peer_l0.iter().any(|p| p.is_null())
            || peer_l1.iter().any(|p| p.is_null())
        {
            return Ok(None);
        }

        Ok(Some(Self {
            max_chunk_tokens: Self::CHUNK_TOKENS,
            use_host_pinned,
            o_bufs,
            lse_bufs,
            ev_ready,
            ev_done,
            peer_o_ptrs: [peer_o0, peer_o1],
            peer_lse_ptrs: [peer_l0, peer_l1],
            host_o_ptrs,
            host_lse_ptrs,
            peer_ev_ready: [per0, per1],
            peer_ev_done: [ped0, ped1],
            group,
            epoch: AtomicU64::new(0),
        }))
    }

    /// Execute lossless FP16 `local_o` + `float2` LSE DCP2 A2A + fused sigmoid gate:
    /// - `use_host_pinned == true`: double-buffered HostPinned DMA (~6 GB/s on PHB/NODE) with
    ///   100% local GPU pointers passed to `sm75_dcp2_a2a_lse_reduce_fp16_gated` (zero SM UVA!).
    /// - `use_host_pinned == false`: direct BAR1 UVA cross-GPU `cudaStreamWaitEvent` fast path.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn reduce_fp16_gated(
        &self,
        runtime: &CudaRuntime,
        aot: &Sm75AotLibrary,
        stream: &CudaStream,
        dcp_rank: usize,
        local_o_fp16: *const c_void,
        local_lse_f32_2: *const f32,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
        num_queries: usize,
        total_dcp_heads: usize,
    ) -> Result<()> {
        if num_queries == 0 {
            return Ok(());
        }
        let peer = 1 - dcp_rank;
        let q_h = total_dcp_heads / 2;
        let mut off = 0usize;

        if self.use_host_pinned {
            // 2-slot pipelined HostPinned DMA overlap (`CHUNK_TOKENS = 2048`):
            // - Prologue issues D2H(0) into `slot0` + `ev_ready[slot0]`.
            // - Each iteration waits `ev_ready[cur]`, rendezvous, issues H2D(peer, cur) +
            //   `ev_done[cur]`, queues D2H(next) into `next_slot = cur ^ 1` + `ev_ready[next]`
            //   BEFORE launching `reduce_kernel(cur)` so `ev_ready[next]` completes and overlaps
            //   CPU rendezvous directly with `reduce_kernel(cur)`!
            let mut cur_off = 0usize;
            let mut cur_ct = num_queries.min(self.max_chunk_tokens);
            let mut cur_ep = self.epoch.fetch_add(1, Ordering::Relaxed) + 1;
            let mut cur_slot = (cur_ep as usize) & 1;

            if cur_ep > 2 {
                let prev_ep = cur_ep - 2;
                fast_event_sync_event(&self.ev_done[cur_slot])?;
                self.group.done_epoch[cur_slot][dcp_rank].store(prev_ep, Ordering::Release);
                while self.group.done_epoch[cur_slot][peer].load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
            }
            {
                let o_bytes = cur_ct * total_dcp_heads * 256 * 2;
                let lse_bytes = cur_ct * total_dcp_heads * 2 * 4;
                let o_src = (local_o_fp16 as *const u8).add(cur_off * total_dcp_heads * 256 * 2)
                    as *const c_void;
                let lse_src =
                    local_lse_f32_2.add(cur_off * total_dcp_heads * 2) as *const c_void;
                let dst_ho = std::slice::from_raw_parts_mut(
                    self.host_o_ptrs[cur_slot][dcp_rank] as *mut u8,
                    o_bytes,
                );
                let dst_hl = std::slice::from_raw_parts_mut(
                    self.host_lse_ptrs[cur_slot][dcp_rank] as *mut u8,
                    lse_bytes,
                );
                runtime.memcpy_d2h_async(dst_ho, o_src, stream)?;
                runtime.memcpy_d2h_async(dst_hl, lse_src, stream)?;
                self.ev_ready[cur_slot].record(stream)?;
            }

            loop {
                let o_bytes = cur_ct * total_dcp_heads * 256 * 2;
                let lse_bytes = cur_ct * total_dcp_heads * 2 * 4;
                let o_src = (local_o_fp16 as *const u8).add(cur_off * total_dcp_heads * 256 * 2)
                    as *const c_void;
                let lse_src =
                    local_lse_f32_2.add(cur_off * total_dcp_heads * 2) as *const c_void;

                // 1. Wait for THIS rank's D2H(cur), then cross-rank rendezvous.
                fast_event_sync_event(&self.ev_ready[cur_slot])?;
                self.group.ready_epoch[cur_slot][dcp_rank].store(cur_ep, Ordering::Release);
                while self.group.ready_epoch[cur_slot][peer].load(Ordering::Acquire) < cur_ep {
                    std::hint::spin_loop();
                }

                // 2. H2D peer's `(o, lse)` into local GPU receive buffers + record `ev_done[cur]`
                //    immediately after H2D (before reduce kernel!).
                let src_peer_ho = std::slice::from_raw_parts(
                    self.host_o_ptrs[cur_slot][peer] as *const u8,
                    o_bytes,
                );
                let src_peer_hl = std::slice::from_raw_parts(
                    self.host_lse_ptrs[cur_slot][peer] as *const u8,
                    lse_bytes,
                );
                runtime.memcpy_h2d_async(
                    self.o_bufs[cur_slot].raw_mut_ptr(),
                    src_peer_ho,
                    stream,
                )?;
                runtime.memcpy_h2d_async(
                    self.lse_bufs[cur_slot].raw_mut_ptr(),
                    src_peer_hl,
                    stream,
                )?;
                self.ev_done[cur_slot].record(stream)?;

                // 3. Pipelined prefetch: issue D2H(next) into alternate slot `cur_slot ^ 1`
                //    BEFORE launching `reduce(cur)` so `ev_ready[next]` completes while
                //    `reduce(cur)` executes on GPU!
                let next_off = cur_off + cur_ct;
                let next_state = if next_off < num_queries {
                    let next_ct = (num_queries - next_off).min(self.max_chunk_tokens);
                    let next_ep = self.epoch.fetch_add(1, Ordering::Relaxed) + 1;
                    let next_slot = (next_ep as usize) & 1;
                    if next_ep > 2 {
                        let prev_ep = next_ep - 2;
                        fast_event_sync_event(&self.ev_done[next_slot])?;
                        self.group.done_epoch[next_slot][dcp_rank]
                            .store(prev_ep, Ordering::Release);
                        while self.group.done_epoch[next_slot][peer].load(Ordering::Acquire)
                            < prev_ep
                        {
                            std::hint::spin_loop();
                        }
                    }
                    let next_o_bytes = next_ct * total_dcp_heads * 256 * 2;
                    let next_lse_bytes = next_ct * total_dcp_heads * 2 * 4;
                    let next_o_src = (local_o_fp16 as *const u8)
                        .add(next_off * total_dcp_heads * 256 * 2)
                        as *const c_void;
                    let next_lse_src =
                        local_lse_f32_2.add(next_off * total_dcp_heads * 2) as *const c_void;
                    let dst_ho = std::slice::from_raw_parts_mut(
                        self.host_o_ptrs[next_slot][dcp_rank] as *mut u8,
                        next_o_bytes,
                    );
                    let dst_hl = std::slice::from_raw_parts_mut(
                        self.host_lse_ptrs[next_slot][dcp_rank] as *mut u8,
                        next_lse_bytes,
                    );
                    runtime.memcpy_d2h_async(dst_ho, next_o_src, stream)?;
                    runtime.memcpy_d2h_async(dst_hl, next_lse_src, stream)?;
                    self.ev_ready[next_slot].record(stream)?;
                    Some((next_off, next_ct, next_ep, next_slot))
                } else {
                    None
                };

                // 4. Launch fused FP16 + float2 LSE reduction for `cur` with 100% LOCAL GPU ptrs!
                let mut local_o_ptrs = [std::ptr::null_mut::<c_void>(); 2];
                let mut local_lse_ptrs = [std::ptr::null_mut::<f32>(); 2];
                local_o_ptrs[dcp_rank] = o_src as *mut c_void;
                local_o_ptrs[peer] = self.o_bufs[cur_slot].raw_mut_ptr();
                local_lse_ptrs[dcp_rank] = lse_src as *mut f32;
                local_lse_ptrs[peer] = self.lse_bufs[cur_slot].raw_mut_ptr() as *mut f32;

                let gate_chunk =
                    (gate_fp16 as *const u8).add(cur_off * q_h * 256 * 2) as *const c_void;
                let out_chunk =
                    (out_fp16 as *mut u8).add(cur_off * q_h * 256 * 2) as *mut c_void;
                aot.dcp2_a2a_lse_reduce_fp16_gated(
                    local_o_ptrs.as_ptr(),
                    local_lse_ptrs.as_ptr(),
                    gate_chunk,
                    out_chunk,
                    dcp_rank as i32,
                    cur_ct as i32,
                    total_dcp_heads as i32,
                    256,
                    0,
                    0,
                    stream.raw(),
                )?;

                if let Some((no, nc, ne, ns)) = next_state {
                    cur_off = no;
                    cur_ct = nc;
                    cur_ep = ne;
                    cur_slot = ns;
                } else {
                    break;
                }
            }
            return Ok(());
        }

        while off < num_queries {
            let ct = (num_queries - off).min(self.max_chunk_tokens);
            let ep = self.epoch.fetch_add(1, Ordering::Relaxed) + 1;
            let slot = (ep as usize) & 1;

            // Fence reuse of `slot` against peer's prior read (`ep - 2`) via GPU event.
            if ep > 2 {
                let prev_ep = ep - 2;
                while self.group.done_epoch[slot][peer].load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
                stream.wait_event(&self.peer_ev_done[slot])?;
            }

            let o_src = (local_o_fp16 as *const u8).add(off * total_dcp_heads * 256 * 2)
                as *const c_void;
            let lse_src = local_lse_f32_2.add(off * total_dcp_heads * 2) as *const c_void;
            runtime.memcpy_d2d_async(
                self.o_bufs[slot].raw_mut_ptr(),
                o_src,
                ct * total_dcp_heads * 256 * 2,
                stream,
            )?;
            runtime.memcpy_d2d_async(
                self.lse_bufs[slot].raw_mut_ptr(),
                lse_src,
                ct * total_dcp_heads * 2 * 4,
                stream,
            )?;
            self.ev_ready[slot].record(stream)?;
            self.group.ready_epoch[slot][dcp_rank].store(ep, Ordering::Release);
            while self.group.ready_epoch[slot][peer].load(Ordering::Acquire) < ep {
                std::hint::spin_loop();
            }
            stream.wait_event(&self.peer_ev_ready[slot])?;

            let gate_chunk = (gate_fp16 as *const u8).add(off * q_h * 256 * 2) as *const c_void;
            let out_chunk = (out_fp16 as *mut u8).add(off * q_h * 256 * 2) as *mut c_void;
            aot.dcp2_a2a_lse_reduce_fp16_gated(
                self.peer_o_ptrs[slot].as_ptr(),
                self.peer_lse_ptrs[slot].as_ptr(),
                gate_chunk,
                out_chunk,
                dcp_rank as i32,
                ct as i32,
                total_dcp_heads as i32,
                256,
                0,
                0,
                stream.raw(),
            )?;

            self.ev_done[slot].record(stream)?;
            self.group.done_epoch[slot][dcp_rank].store(ep, Ordering::Release);
            off += ct;
        }
        Ok(())
    }
}

