# Third-party notices (v0.1.8)

The v0.1.8 SM75 Qwen4 acceleration stack adapts:

1. [weicj/vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive) (`0.3.x`, Apache-2.0 / MIT): Humming MoE SM75 priority and NVFP4 routed output scaling, FlashQLA GDN 16-column decode with warp tuning, QSA Indexer cuBLAS prefill, QSA WMMA grouped & paged prefill, Direct DCP2 FP32 LSE all-to-all merge, prefill-only HC-SP push all-gather, fused GDN input collectives, Triton SWA active-window split, and fused GDN fragment kernels.
2. [cookjohn/vllm-turing](https://github.com/cookjohn/vllm-turing) (`290fa9c`) & [lichangfeng-1/vllm-sm75-gpustack-backend](https://github.com/lichangfeng-1/vllm-sm75-gpustack-backend) (`vllm_sm75/gdn_tc`): Turing Tensor-Core GDN chunk prefill (`mma.sync m16n8k8 + ldmatrix`, `gdn_chunk.cu`), extended for `vLLM 0.35.0` with native FP32/FP16 `checkpoint_state` / `checkpoint_offsets` shared-prefix checkpoint export.

All six SM75 native CUDA extensions (`flash_qla_legacy_gdn.so`, `libgdn_chunk.so`, `qwen4_sm75_qsa_wmma.so`, `qwen4_sm75_qsa_paged.so`, `qwen4_sm75_dcp_direct_fp32.so`, `sm75_topk_softmax.so`) are compiled cleanly from source targeting `sm_75` during `docker build`. Retain `docker/vllm-main-sm75/notices/weicj-LICENSE` (Apache-2.0), `docker/vllm-main-sm75/notices/flashqla-LICENSE` (MIT), and the Ultra notices under `docker/v0.1.8/ultra/` when redistributing.
