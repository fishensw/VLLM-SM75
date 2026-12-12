"""Use the live engine limit for workbench benchmarks with automatic model length."""
from pathlib import Path
root = Path("/opt/sm75-workbench/console")
server = root / "server.mjs"
s = server.read_text()
def edit(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
edit("engine:'vLLM 0.30.0 / SM75'", "engine:'vLLM 0.35.0 / SM75 beta7'")
edit("context:resolvedWindow(p) ?? argValue(p.args,'--max-model-len')",
     "context:data.data?.[0]?.max_model_len ?? resolvedWindow(p) ?? argValue(p.args,'--max-model-len'),"
     "dcp:argValue(p.args,'--decode-context-parallel-size'),maxSeqs:argValue(p.args,'--max-num-seqs')")
edit("context = Number(p.args[ci + 1]);", "context = Number(resolvedWindow(p) ?? p.args[ci + 1]);")
edit("Number.isFinite(context) &&", "Number.isFinite(context) && context > 0 &&")
edit("    p.cacheRoot = store.settings().cacheRoot;", """    p.cacheRoot = p.id?.includes('-dflash2-nvfp4kv-')
      ? path.join(store.settings().cacheRoot, 'beta7-nvfp4kv')
      : store.settings().cacheRoot;""")
server.write_text(s)
ready = root / "engine-ready.mjs"
s = ready.read_text()
edit("p.env?.VLLM_SM75_FIT_CONTEXT_PER_SEQ === '1'",
     "(p.env?.VLLM_SM75_FIT_CONTEXT_PER_SEQ === '1' || p.id?.includes('-dflash2-nvfp4kv-'))")
ready.write_text(s)
c = root / "config.mjs"
s = c.read_text()
edit("  validateContextArgs(p.args);", """  validateContextArgs(p.args);
  if (p.id.includes('-dflash2-nvfp4kv-')) {
    const get = k => argValue(p.args, k);
    const draft = JSON.parse(get('--speculative-config') || '{}');
    if (get('--tensor-parallel-size') !== '4' || get('--decode-context-parallel-size') !== '2'
        || get('--prefill-context-parallel-size') !== '1' || get('--kv-cache-dtype') !== 'nvfp4'
        || get('--max-num-seqs') !== (p.id.endsWith('-agent') ? '2' : '1')
        || draft.kv_cache_dtype !== 'float16' || draft.num_speculative_tokens !== 7
        || draft.method !== 'dflash') throw Error('NVFP4 KV 要求 TP4、PCP1、DCP2 和 DFlash2-7 FP16 草稿');
  }""")
c.write_text(s)
