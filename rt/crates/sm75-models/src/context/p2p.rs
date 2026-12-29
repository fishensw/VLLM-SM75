//! P2P AllReduce scratch buffers and intra-PIX direct DCP workspace.

use super::tp_sync::{DcpPeerEntry, TpSyncState};
use super::{
    env_enable_p2p_dma, P2P_EPOCH_SLOTS, P2P_PER_TOK_ARENA_SLOT_ELEMS, P2P_PER_TOK_CAP_BIT,
    P2P_PER_TOK_MAX_TOKENS,
};
use sm75_aot_sys::{Sm75DType, Sm75DirectDcpArgs, Sm75P2pAllReduceArgs};
use sm75_core::{Result, Sm75Error};
use sm75_cuda::{CudaRuntime, DeviceBuffer};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Device staging buffers backing Direct UVA P2P AllReduce (zero NCCL inside decode graphs)
/// and eager prefill Copy-Engine DMA Hierarchical PIX+NODE AllGather / ReduceScatter.
pub struct P2pScratchBuffers {
    pub local_staging: DeviceBuffer,
    pub local_flags: DeviceBuffer,
    pub epoch: DeviceBuffer,
    pub peer_buf_ptrs: DeviceBuffer,
    pub peer_buf_ptrs_host: Vec<u64>,
    pub peer_flag_ptrs: DeviceBuffer,
    pub world_size: u32,
    pub rank: u32,
    pub pix_group_size: u32,
    pub max_elems: usize,
    pub peers_initialized: bool,
    /// True when intra-PIX DCP group UVA peers are initialized (decoupled from global TP `peers_initialized`, G03).
    pub dcp_peers_initialized: bool,
    // Dedicated 40 MiB/GPU double-buffered staging for eager prefill DMA collectives
    // (allocated on multi-GPU TP when `SM75_ENABLE_P2P_DMA` is `"auto"` or `"1"`;
    // 16B dummy with `prefill_slot_elems = 0` when explicitly disabled via `"0"` or TP==1).
    pub prefill_staging: DeviceBuffer,
    pub prefill_flags: DeviceBuffer,
    pub prefill_peer_buf_ptrs_host: Vec<u64>,
    pub prefill_peer_flag_ptrs: DeviceBuffer,
    pub prefill_slot_elems: usize,
    pub prefill_epoch: AtomicU64,
    pub prefill_peers_initialized: bool,
}

impl std::fmt::Debug for P2pScratchBuffers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("P2pScratchBuffers")
            .field("world_size", &self.world_size)
            .field("rank", &self.rank)
            .field("pix_group_size", &self.pix_group_size)
            .field("max_elems", &self.max_elems)
            .field("peers_initialized", &self.peers_initialized)
            .field("dcp_peers_initialized", &self.dcp_peers_initialized)
            .field("prefill_slot_elems", &self.prefill_slot_elems)
            .field("prefill_peers_initialized", &self.prefill_peers_initialized)
            .finish()
    }
}

impl P2pScratchBuffers {
    pub fn allocate(
        runtime: &Arc<CudaRuntime>,
        world_size: u32,
        rank: u32,
        pix_group_size: u32,
        max_elems: usize,
    ) -> Result<Self> {
        let ws = world_size.max(1) as usize;
        let elems = max_elems.max(256);
        // Align staging slot stride to 8 FP16 (16 B = 4 FP32) so every parity half and rank slot
        // stays 16B aligned for uint4 / float4 vectorization across all variable-size P2P calls.
        let stage_elems = (elems + 7) & !7usize;
        let enable_per_tok = stage_elems >= P2P_PER_TOK_ARENA_SLOT_ELEMS;
        let total_stage_elems = if enable_per_tok {
            stage_elems + P2P_PER_TOK_ARENA_SLOT_ELEMS
        } else {
            stage_elems
        };
        let local_staging = runtime.alloc_device(2 * ws * total_stage_elems * 2)?;
        // Legacy `epoch[0]` flags occupy `[0 .. 2*ws)`; per-token independent CTAs `0..64` plus
        // reserved slot `64` (`f32_scales` AllGather) occupy `[2*ws .. 132*ws)` (disjoint!).
        let flags_bytes = (2 + 2 * (P2P_PER_TOK_MAX_TOKENS + 1)) * ws * std::mem::size_of::<u32>();
        let prefill_flags_bytes = 2 * ws * std::mem::size_of::<u32>();
        let mut local_flags = runtime.alloc_device(flags_bytes)?;
        // `P2P_EPOCH_SLOTS` (67) * u64 (`[0]=legacy_epoch, [1]=stage_cap|per_tok_bit, [2..66]=per_tok_epochs, [66]=f32_scales_epoch`).
        let mut epoch = runtime.alloc_device(P2P_EPOCH_SLOTS * std::mem::size_of::<u64>())?;
        // CRITICAL: Zero `local_flags` and initialize `epoch` before any P2P kernel executes!
        local_flags.copy_from_host(&vec![0u8; flags_bytes])?;
        let mut epoch_init = [0u64; P2P_EPOCH_SLOTS];
        epoch_init[1] = if enable_per_tok {
            (stage_elems as u64) | P2P_PER_TOK_CAP_BIT
        } else {
            stage_elems as u64
        };
        epoch.copy_from_host(bytemuck::cast_slice(&epoch_init))?;
        let mut peer_buf_ptrs = runtime.alloc_device(ws * std::mem::size_of::<u64>())?;
        let mut peer_flag_ptrs = runtime.alloc_device(ws * std::mem::size_of::<u64>())?;
        let zero_ptrs = vec![0u64; ws];
        peer_buf_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;
        peer_flag_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;

        // Dedicated 40 MiB/GPU double-buffered prefill DMA staging follows `P2pDmaMode::from_env()`
        // (`auto` default & `1` allocate on multi-GPU TP; explicit `0`/`off`/`false` keeps 16B dummy).
        let (prefill_staging, prefill_slot_elems) = if ws > 1 && env_enable_p2p_dma() {
            let prefill_target_bytes = 40 * 1024 * 1024usize;
            let prefill_cap_slot = (prefill_target_bytes / (2 * ws * 2)) & !7usize;
            let slot_elems = if elems >= 65_536 {
                prefill_cap_slot.max(256)
            } else {
                stage_elems
            };
            (runtime.alloc_device(2 * ws * slot_elems * 2)?, slot_elems)
        } else {
            (runtime.alloc_device(16)?, 0usize)
        };
        let mut prefill_flags = runtime.alloc_device(prefill_flags_bytes)?;
        prefill_flags.copy_from_host(&vec![0u8; prefill_flags_bytes])?;
        let mut prefill_peer_flag_ptrs = runtime.alloc_device(ws * std::mem::size_of::<u64>())?;
        prefill_peer_flag_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;

        Ok(Self {
            local_staging,
            local_flags,
            epoch,
            peer_buf_ptrs,
            peer_buf_ptrs_host: zero_ptrs.clone(),
            peer_flag_ptrs,
            world_size: world_size.max(1),
            rank,
            pix_group_size: pix_group_size.max(1),
            max_elems: elems,
            peers_initialized: false,
            dcp_peers_initialized: false,
            prefill_staging,
            prefill_flags,
            prefill_peer_buf_ptrs_host: zero_ptrs,
            prefill_peer_flag_ptrs,
            prefill_slot_elems,
            prefill_epoch: AtomicU64::new(0),
            prefill_peers_initialized: false,
        })
    }

    /// Upload the full `[world_size]` UVA staging & flag pointer tables received from peers.
    pub fn set_peer_ptrs(&mut self, buf_addrs: &[u64], flag_addrs: &[u64]) -> Result<()> {
        let ws = self.world_size as usize;
        if buf_addrs.len() != ws || flag_addrs.len() != ws {
            return Err(Sm75Error::InvalidConfig(format!(
                "P2pScratchBuffers::set_peer_ptrs length mismatch: expected {ws}, got ({}, {})",
                buf_addrs.len(),
                flag_addrs.len()
            )));
        }
        self.peer_buf_ptrs
            .copy_from_host(bytemuck::cast_slice(buf_addrs))?;
        self.peer_buf_ptrs_host = buf_addrs.to_vec();
        self.peer_flag_ptrs
            .copy_from_host(bytemuck::cast_slice(flag_addrs))?;
        self.peers_initialized = buf_addrs.iter().all(|&a| a != 0)
            && flag_addrs.iter().all(|&a| a != 0);
        if self.peers_initialized {
            self.dcp_peers_initialized = true;
        }
        Ok(())
    }

    /// Store host UVA staging addresses and upload device flag pointers for eager prefill DMA P2P.
    pub fn set_prefill_peer_ptrs(&mut self, buf_addrs: &[u64], flag_addrs: &[u64]) -> Result<()> {
        let ws = self.world_size as usize;
        if buf_addrs.len() != ws || flag_addrs.len() != ws {
            return Err(Sm75Error::InvalidConfig(format!(
                "P2pScratchBuffers::set_prefill_peer_ptrs length mismatch: expected {ws}, got ({}, {})",
                buf_addrs.len(),
                flag_addrs.len()
            )));
        }
        self.prefill_peer_buf_ptrs_host = buf_addrs.to_vec();
        self.prefill_peer_flag_ptrs
            .copy_from_host(bytemuck::cast_slice(flag_addrs))?;
        self.prefill_peers_initialized = buf_addrs.iter().all(|&a| a != 0)
            && flag_addrs.iter().all(|&a| a != 0);
        Ok(())
    }

    /// Advance and return the monotonic host-tracked epoch (`>= 1`) for eager prefill DMA P2P
    /// (`parity = epoch & 1`). Strictly for eager prefill outside CUDA Graph capture.
    #[inline]
    pub fn next_prefill_epoch(&self) -> u64 {
        self.prefill_epoch.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Return the `[world_size]` host UVA staging pointers (`*mut c_void`) for v0.2.1.0
    /// 100% lossless FP16 P2P collectives (`p2p_ar_postnorm_res_prenorm_fp16`,
    /// `p2p_tp4_direct_rs_push4_fp16`, `p2p_hier_pix_node_ar_fp16`).
    pub fn peer_buf_host_void_ptrs(&self) -> Vec<*mut c_void> {
        self.peer_buf_ptrs_host
            .iter()
            .map(|&addr| addr as *mut c_void)
            .collect()
    }

    /// Construct `Sm75P2pAllReduceArgs` for a decode-graph-safe Direct UVA P2P AllReduce.
    pub fn build_args(
        &self,
        local_input: *const c_void,
        local_residual: *mut c_void,
        rmsnorm_weight: *const c_void,
        output: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        eps: f32,
    ) -> Sm75P2pAllReduceArgs {
        Sm75P2pAllReduceArgs {
            local_input,
            local_residual,
            rmsnorm_weight,
            output,
            peer_buf_ptrs: self.peer_buf_ptrs.as_ptr() as *const u64,
            peer_flag_ptrs: self.peer_flag_ptrs.as_ptr() as *const u64,
            local_staging: self.local_staging.raw_mut_ptr(),
            local_flags: self.local_flags.raw_mut_ptr() as *mut u32,
            epoch: self.epoch.raw_mut_ptr() as *mut u64,
            num_tokens,
            hidden_size,
            world_size: self.world_size as i32,
            rank: self.rank as i32,
            pix_group_size: self.pix_group_size as i32,
            eps,
        }
    }
}

/// Device staging buffers backing Direct UVA DCP2/4 Q-head P2P AllGather and FP32 LSE All-to-All Reduce
/// (100% CUDA Graph safe, zero NCCL).
pub struct DcpDirectWorkspace {
    pub dcp_size: usize,
    pub dcp_rank: usize,
    pub max_tokens: usize,
    pub heads_per_rank: usize,
    pub head_dim: usize,
    // LSE A2A Reduce buffers (`sm75_dcp_direct_a2a_lse_reduce`)
    pub received_output: DeviceBuffer, // FP32 [2, dcp_size, max_tokens, heads_per_rank, head_dim]
    pub received_lse: DeviceBuffer,    // FP32 [2, dcp_size, max_tokens, heads_per_rank]
    pub received_signal: DeviceBuffer, // U32  [2, dcp_size]
    pub lse_epoch: DeviceBuffer,       // I64  [1]
    pub peer_out_ptrs: DeviceBuffer,   // I64  [dcp_size]
    pub peer_lse_ptrs: DeviceBuffer,   // I64  [dcp_size]
    pub peer_sig_ptrs: DeviceBuffer,   // I64  [dcp_size]
    // DCP-group Q-head AllGather buffers (`sm75_p2p_allgather_fp16`)
    pub q_staging: DeviceBuffer,       // FP16 [2, dcp_size, max_tokens * heads_per_rank * head_dim]
    pub q_flags: DeviceBuffer,         // U32  [2, dcp_size]
    pub q_epoch: DeviceBuffer,         // U64  [2]: [counter, slot_cap_fp16]
    pub peer_q_buf_ptrs: DeviceBuffer, // U64  [dcp_size]
    pub peer_q_flag_ptrs: DeviceBuffer,// U64  [dcp_size]
    pub peers_initialized: bool,
}

impl std::fmt::Debug for DcpDirectWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DcpDirectWorkspace")
            .field("dcp_size", &self.dcp_size)
            .field("dcp_rank", &self.dcp_rank)
            .field("max_tokens", &self.max_tokens)
            .field("heads_per_rank", &self.heads_per_rank)
            .field("head_dim", &self.head_dim)
            .field("peers_initialized", &self.peers_initialized)
            .finish()
    }
}

impl DcpDirectWorkspace {
    pub fn allocate(
        runtime: &Arc<CudaRuntime>,
        dcp_size: usize,
        dcp_rank: usize,
        max_tokens: usize,
        heads_per_rank: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let ws = dcp_size.max(1);
        let mt = max_tokens.max(1);
        let hpr = heads_per_rank.max(1);
        let hd = head_dim.max(8);

        let recv_out_bytes = 2 * ws * mt * hpr * hd * std::mem::size_of::<f32>();
        let recv_lse_bytes = 2 * ws * mt * hpr * std::mem::size_of::<f32>();
        let sig_bytes = 2 * ws * std::mem::size_of::<u32>();
        let q_slot_elems = ((mt * hpr * hd) + 7) & !7usize;
        let q_stage_bytes = 2 * ws * q_slot_elems * 2;
        let ptr_bytes = ws * std::mem::size_of::<u64>();

        let received_output = runtime.alloc_device(recv_out_bytes)?;
        let received_lse = runtime.alloc_device(recv_lse_bytes)?;
        let mut received_signal = runtime.alloc_device(sig_bytes)?;
        let mut lse_epoch = runtime.alloc_device(std::mem::size_of::<i64>())?;
        let mut peer_out_ptrs = runtime.alloc_device(ptr_bytes)?;
        let mut peer_lse_ptrs = runtime.alloc_device(ptr_bytes)?;
        let mut peer_sig_ptrs = runtime.alloc_device(ptr_bytes)?;

        let q_staging = runtime.alloc_device(q_stage_bytes)?;
        let mut q_flags = runtime.alloc_device(sig_bytes)?;
        // 16 B (`[epoch_counter, q_slot_cap_fp16]`): fixed double-buffer stride for `sm75_p2p_allgather_fp16`!
        let mut q_epoch = runtime.alloc_device(2 * std::mem::size_of::<u64>())?;
        let mut peer_q_buf_ptrs = runtime.alloc_device(ptr_bytes)?;
        let mut peer_q_flag_ptrs = runtime.alloc_device(ptr_bytes)?;

        // CRITICAL: Zero signal/flag/epoch counters before any direct UVA spin-wait executes!
        let zero_sig = vec![0u8; sig_bytes];
        let zero_ptrs = vec![0u64; ws];
        received_signal.copy_from_host(&zero_sig)?;
        lse_epoch.copy_from_host(&0i64.to_le_bytes())?;
        peer_out_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;
        peer_lse_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;
        peer_sig_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;
        q_flags.copy_from_host(&zero_sig)?;
        let q_epoch_init = [0u64, q_slot_elems as u64];
        q_epoch.copy_from_host(bytemuck::cast_slice(&q_epoch_init))?;
        peer_q_buf_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;
        peer_q_flag_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;

        Ok(Self {
            dcp_size: ws,
            dcp_rank,
            max_tokens: mt,
            heads_per_rank: hpr,
            head_dim: hd,
            received_output,
            received_lse,
            received_signal,
            lse_epoch,
            peer_out_ptrs,
            peer_lse_ptrs,
            peer_sig_ptrs,
            q_staging,
            q_flags,
            q_epoch,
            peer_q_buf_ptrs,
            peer_q_flag_ptrs,
            peers_initialized: false,
        })
    }

    pub fn local_entry(&self) -> DcpPeerEntry {
        DcpPeerEntry {
            out_bufs: [self.received_output.device_addr() as usize, 0],
            lse_bufs: [self.received_lse.device_addr() as usize, 0],
            q_bufs: [
                self.q_staging.device_addr() as usize,
                self.q_flags.device_addr() as usize,
            ],
            flag_ptr: self.received_signal.device_addr() as usize,
        }
    }

    pub fn exchange_peers(&mut self, rank: u32, tp_sync: &TpSyncState) -> Result<bool> {
        let peers = tp_sync.exchange_dcp_peers(rank, self.dcp_size, self.local_entry());
        if peers.len() != self.dcp_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "DcpDirectWorkspace::exchange_peers expected {} peers, got {}",
                self.dcp_size,
                peers.len()
            )));
        }
        let out_ptrs: Vec<i64> = peers.iter().map(|p| p.out_bufs[0] as i64).collect();
        let lse_ptrs: Vec<i64> = peers.iter().map(|p| p.lse_bufs[0] as i64).collect();
        let sig_ptrs: Vec<i64> = peers.iter().map(|p| p.flag_ptr as i64).collect();
        let q_buf_ptrs: Vec<u64> = peers.iter().map(|p| p.q_bufs[0] as u64).collect();
        let q_flag_ptrs: Vec<u64> = peers.iter().map(|p| p.q_bufs[1] as u64).collect();

        self.peer_out_ptrs
            .copy_from_host(bytemuck::cast_slice(&out_ptrs))?;
        self.peer_lse_ptrs
            .copy_from_host(bytemuck::cast_slice(&lse_ptrs))?;
        self.peer_sig_ptrs
            .copy_from_host(bytemuck::cast_slice(&sig_ptrs))?;
        self.peer_q_buf_ptrs
            .copy_from_host(bytemuck::cast_slice(&q_buf_ptrs))?;
        self.peer_q_flag_ptrs
            .copy_from_host(bytemuck::cast_slice(&q_flag_ptrs))?;

        self.peers_initialized = out_ptrs.iter().all(|&p| p != 0)
            && lse_ptrs.iter().all(|&p| p != 0)
            && sig_ptrs.iter().all(|&p| p != 0)
            && q_buf_ptrs.iter().all(|&p| p != 0)
            && q_flag_ptrs.iter().all(|&p| p != 0);
        Ok(self.peers_initialized)
    }

    /// Build `Sm75DirectDcpArgs` for a chunk of `num_tokens <= self.max_tokens` FP32 partial outputs
    /// + log2 FP32 LSE (`is_lse_base_on_e = 0`).
    pub fn build_lse_reduce_args(
        &self,
        partial_output: *const f32,
        partial_lse: *const f32,
        combined_output: *mut f32,
        num_tokens: usize,
        total_heads: usize,
    ) -> Sm75DirectDcpArgs {
        Sm75DirectDcpArgs {
            partial_output,
            partial_lse: partial_lse as *const c_void,
            seq_lens: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            peer_output_ptrs: self.peer_out_ptrs.as_ptr() as *const i64,
            peer_lse_ptrs: self.peer_lse_ptrs.as_ptr() as *const i64,
            peer_signal_ptrs: self.peer_sig_ptrs.as_ptr() as *const i64,
            received_output: self.received_output.as_ptr() as *const f32,
            received_lse: self.received_lse.as_ptr() as *const f32,
            received_signal: self.received_signal.as_ptr() as *const u32,
            epoch: self.lse_epoch.raw_mut_ptr() as *mut i64,
            combined_output,
            num_tokens: num_tokens as i64,
            max_num_tokens: self.max_tokens as i64,
            num_seqs: 0,
            total_heads: total_heads as i64,
            head_dim: self.head_dim as i64,
            output_token_stride: (total_heads * self.head_dim) as i64,
            lse_token_stride: total_heads as i64,
            world_size: self.dcp_size as i32,
            rank: self.dcp_rank as i32,
            lse_dtype: Sm75DType::F32 as i32,
            is_lse_base_on_e: 0,
        }
    }
}

