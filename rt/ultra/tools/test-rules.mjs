import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";

const consoleDir = process.argv[3] ? path.resolve(process.argv[3]) : "/opt/sm75-workbench/console";
const rulesMod = await import(pathToFileURL(path.join(consoleDir, "public/card-rules.mjs")).href);
const adapterMod = await import(pathToFileURL(path.join(consoleDir, "dual_engine_adapter.mjs")).href);
const {CARDS, LEGACY_IDS, identify, selectionOf, resolveCard, validateCard, recommend, conflict, ensureSm75Optimizations, formatSm75RtPreview, recommendedMaxImagesPerPrompt, recommendedVideoConfig} = rulesMod;
const {buildSm75RtLaunchPlan} = adapterMod;

const dir = process.argv[2] ?? fileURLToPath(new URL("../profiles/", import.meta.url));
const raw = fs.readdirSync(dir).filter(n => n.endsWith(".json")).map(n =>
  JSON.parse(fs.readFileSync(path.join(dir, n), "utf8")));
const expanded = raw.map(({defaultModel, defaultDraftModel, ...p}) => ({
  ...p, args: p.args.map(v => v.replaceAll("${MODEL}", defaultModel).replaceAll("${DRAFT_MODEL}", defaultDraftModel ?? "")),
}));
const get = (p, flag) => p.args.includes(flag) ? p.args[p.args.indexOf(flag)+1] : null;
const spec = p => JSON.parse(get(p, "--speculative-config"));
const [long, multi, q38Long, q38Multi] = CARDS.map(c => c.id);
const build = (id, changes) => resolveCard(expanded, id, changes);

assert.deepEqual(CARDS.map(p => p.id), ["qwen4-35b-a3b-long","qwen4-35b-a3b-multi","qwen38-27b-long","qwen38-27b-multi","muse-glimmer-1.5-30b-long","muse-glimmer-1.5-30b-multi"]);
assert.equal(raw.length, 16);
assert.equal(LEGACY_IDS.length, 14);
assert.deepEqual([...LEGACY_IDS, "muse-glimmer-1.5-30b-long", "muse-glimmer-1.5-30b-multi"].sort(), raw.map(p => p.id).sort());
for (const p of expanded) {
  const cardId = identify(p);
  const c = CARDS.find(c => c.id === cardId);
  assert.ok(c && identify(p.id) === cardId && identify(cardId) === cardId);
  assert.equal(c.scene, get(p, "--max-num-seqs") === "1" ? "long" : "multi");
  assert.strictEqual(validateCard(p), p);
  const s = selectionOf(p);
  for (const base of [raw, expanded]) {
    const copy = resolveCard(base, cardId, s);
    const canonicalCopy = resolveCard(base, cardId, selectionOf(copy));
    assert.deepEqual(canonicalCopy.args, copy.args, p.id + " canonical idempotency");
    const expectedEnv = c.model === "qwen4"
      ? {SM75_ENABLE_P2P_DMA: "auto", SM75_PREFILL_WS_MB: "auto", ...p.env}
      : {...p.env};
    if (copy.env.SM75_VISION !== undefined && expectedEnv.SM75_VISION === undefined) {
      assert.equal(copy.env.SM75_VISION, "ephemeral", p.id + " default SM75_VISION must be ephemeral");
      expectedEnv.SM75_VISION = "ephemeral";
    }
    if (copy.env.SM75_PLE_RAM_MODE !== undefined && expectedEnv.SM75_PLE_RAM_MODE === undefined) {
      assert.equal(copy.env.SM75_PLE_RAM_MODE, "auto", p.id + " default SM75_PLE_RAM_MODE must be auto");
      expectedEnv.SM75_PLE_RAM_MODE = "auto";
    }
    assert.deepEqual(copy.env, expectedEnv, p.id);
    assert.deepEqual(copy.binds, p.binds);
    assert.deepEqual(copy.power, p.power);
    assert.deepEqual(selectionOf(copy), s, p.id);
    assert.ok(!JSON.stringify(copy.args).includes("${"));
  }
}
const user = {...expanded[0], id: "personal-qwen4-35b-a3b-multi"};
assert.equal(identify(user), null);
assert.equal(identify({...expanded[0], kind:"personal"}), null);
assert.strictEqual(validateCard(user), user);
assert.equal(identify("qwen4-35b-a3b-fp8-tp4-mtp4-512k"), null);
for (const c of CARDS) {
  const v=build(c.id);
  assert.equal(v.format, c.defaults.weight);
  assert.equal(selectionOf(v).seqs, c.defaults.seqs);
  v.env.CUDA_VISIBLE_DEVICES="test";
  assert.notEqual(build(c.id).env.CUDA_VISIBLE_DEVICES, "test");
}
for (const card of CARDS) {
  for (const seqs of [1, 2, 3, 4, 8]) {
    const p = build(card.id, {seqs});
    const optimized = card.model === "qwen4" && seqs === 4;
    const expectedThreshold = seqs <= 1 ? 0 : (card.model === "qwen4" ? (seqs === 2 ? 2560 : 1920) : 2048);
    assert.equal(p.id, card.id);
    assert.equal(selectionOf(p).seqs, seqs);
    assert.equal(p.env.SM75_FOUR_WAY_PREFILL, optimized ? "1" : undefined);
    assert.equal(p.env.SM75_FP8_WINDOWS, optimized ? "1" : undefined);
    assert.equal(selectionOf(p).threshold, expectedThreshold);
    assert.equal(p.args.filter(x=>x==="--max-num-seqs").length, 1);
  }
  for(const method of ["none",...(card.model==="muse_glimmer"?[]:["mtp"]),...(card.model==="qwen38"?["dspark"]:[])]) {
    const p = build(card.id,{seqs:4,method});
    assert.equal(selectionOf(p).seqs,4);
    assert.equal(selectionOf(p).method,method);
    assert.equal(p.env.SM75_FOUR_WAY_PREFILL,undefined);
  }
}
assert.throws(()=>build(long,{seqs:5,batch:4}),/批预算/);
const prod = build(multi);
assert.equal(get(prod, "--max-model-len"), "-1");
assert.equal(prod.env.SM75_FIT_FP8_PER_SEQ, "1");
const prod256 = build(multi, {context: 262144});
const legacy = expanded.find(x=>x.id==="qwen4-35b-a3b-fp8-tp4-dflash2-256k");
assert.equal(prod256.engineRuntime, "sm75-rt");
assert.deepEqual(selectionOf(prod256), selectionOf(legacy));
const expectedProd256Env = {SM75_ENABLE_P2P_DMA: "auto", SM75_PREFILL_WS_MB: "auto", ...legacy.env};
if (prod256.env.SM75_VISION !== undefined && expectedProd256Env.SM75_VISION === undefined) {
  assert.equal(prod256.env.SM75_VISION, "ephemeral");
  expectedProd256Env.SM75_VISION = "ephemeral";
}
if (prod256.env.SM75_PLE_RAM_MODE !== undefined && expectedProd256Env.SM75_PLE_RAM_MODE === undefined) {
  assert.equal(prod256.env.SM75_PLE_RAM_MODE, "auto");
  expectedProd256Env.SM75_PLE_RAM_MODE = "auto";
}
assert.deepEqual(prod256.env, expectedProd256Env);
const four = build(multi, {weight:"nvfp4",seqs:4});
const two = build(multi, {weight:"nvfp4",seqs:2});
const fourNvKv = build(multi, {weight:"nvfp4",seqs:4,kv:"nvfp4"});
const twoNvKv = build(multi, {weight:"nvfp4",seqs:2,kv:"nvfp4"});
const shared = build(multi, {weight:"nvfp4",seqs:2,kv:"fp8"});
const fp8Fit = build(multi, {weight:"nvfp4",seqs:4,kv:"fp8"});
assert.deepEqual([four,two,fourNvKv,twoNvKv,shared,fp8Fit].map(p=>{
  const {seqs,kv,context,batch,threshold}=selectionOf(p);
  return [seqs,kv,context,batch,threshold,p.env.SM75_FIT_FP8_PER_SEQ];
}), [[4,"fp8",-1,5120,1920,"1"],[2,"fp8",-1,5120,2560,"1"],
     [4,"nvfp4",-1,5120,1920,undefined],[2,"nvfp4",-1,5120,2560,undefined],
     [2,"fp8",-1,5120,2560,"1"],[4,"fp8",-1,5120,1920,"1"]]);
// All Qwen4 & Qwen3.8 methods (dflash, mtp, none, dspark) default to FP8 KV and auto-max context (-1); NVFP4 KV stays optional
for (const method of ["dflash", "mtp", "none"]) {
  const q4Nv = build(multi, {weight: "nvfp4", method, seqs: 4});
  assert.equal(selectionOf(q4Nv).kv, "fp8");
  assert.equal(selectionOf(q4Nv).context, -1);
  assert.equal(q4Nv.env.SM75_FIT_FP8_PER_SEQ, "1");
  const q4NvOpt = build(multi, {weight: "nvfp4", method, kv: "nvfp4", seqs: 4});
  assert.equal(selectionOf(q4NvOpt).kv, "nvfp4");
  assert.equal(selectionOf(q4NvOpt).context, -1);
  const q4Fp8 = build(multi, {weight: "fp8", method, seqs: 4});
  assert.equal(selectionOf(q4Fp8).kv, "fp8");
  assert.equal(selectionOf(q4Fp8).context, -1);
  assert.equal(q4Fp8.env.SM75_FIT_FP8_PER_SEQ, "1");
}
for (const method of ["dflash", "mtp", "none", "dspark"]) {
  const q38Auto = build(q38Multi, {weight: "fp8", method});
  assert.equal(selectionOf(q38Auto).context, -1);
}
assert.equal(spec(four).model,spec(fp8Fit).model);
assert.equal(get(four,"--quantization"),null);
assert.equal(get(prod,"--quantization"),"fp8");
assert.equal(selectionOf(build(long,{weight:"fp8"})).context,-1);
for (const seqs of [1, 2, 4]) {
  const pick = build(seqs===1?long:multi,{weight:"nvfp4",kv:"nvfp4",seqs});
  assert.equal(get(pick,"--max-model-len"),"-1");
  assert.equal(get(pick,"--gpu-memory-utilization"),"0.91");
  assert.equal(get(pick,"--max-num-seqs"),String(seqs));
}
assert.equal(get(build(long,{weight:"fp8"}),"--decode-context-parallel-size"),"2");
assert.equal(get(build(long,{weight:"fp8"}),"--prefill-context-parallel-size"),"1");
assert.equal(selectionOf(build(long,{weight:"fp8"})).ep, 4);
assert.equal(build(q38Long).env.VLLM_SM75_PROFILE, "auto");
assert.equal(JSON.parse(get(build(q38Long), "--additional-config")).gdn_prefill_backend, "triton");
assert.equal(get(build(q38Long,{weight:"fp8",method:"dspark"}),"--max-model-len"),"-1");
assert.deepEqual(spec(build(q38Multi,{method:"mtp"})),{method:"qwen3_5_mtp",num_speculative_tokens:3});
assert.deepEqual(spec(build(multi,{method:"mtp"})),{method:"mtp",num_speculative_tokens:4});
assert.equal(spec(build(q38Long,{method:"dspark"})).draft_sample_method,"probabilistic");
assert.equal(spec(build(q38Long,{method:"dflash"})).draft_sample_method,"greedy");
assert.equal(recommend(multi,{weight:"nvfp4",method:"none"}).resolvedKV,"fp8");
assert.equal(recommend(multi,{weight:"nvfp4",method:"none",kv:"nvfp4"}).resolvedKV,"nvfp4");
assert.equal(recommend(multi,{weight:"nvfp4",method:"none",cache:"lmcache"}).resolvedKV,"fp8");
for (const c of CARDS) {
  const off=build(c.id,{method:"none",cache:"none"});
  assert.equal(get(off,"--speculative-config"),null);
  assert.equal(get(off,"--kv-offloading-size"),"0");
  assert.equal(get(off,"--kv-offloading-backend"),null);
  assert.equal(get(off,"--kv-cache-dtype"),"fp8");
  assert.equal(off.defaultDraftModel,undefined);
}
for (const weight of ["fp8", "nvfp4"]) {
  for (const method of ["none", "mtp", "dflash"]) {
    for (const kv of ["fp8", "nvfp4"]) {
      for (const cardId of [long, multi]) {
        const p = build(cardId, {weight, method, kv});
        const s = selectionOf(p);
        assert.equal(s.weight, weight);
        assert.equal(s.method, method);
        assert.equal(s.kv, kv);
        assert.strictEqual(validateCard(p), p);
      }
    }
  }
}
for (const draftTokens of [3, 5, 6, 7, 8]) {
  const d = build(long, {weight: "nvfp4", method: "dflash", kv: "nvfp4", draftTokens});
  assert.equal(selectionOf(d).draftTokens, draftTokens);
  assert.equal(selectionOf(d).kv, "nvfp4");
  const dFp8 = build(multi, {weight: "fp8", method: "dflash", kv: "nvfp4", draftTokens});
  assert.equal(selectionOf(dFp8).draftTokens, draftTokens);
  assert.equal(selectionOf(dFp8).kv, "nvfp4");
}
for (const draftTokens of [2, 4, 5]) {
  const m = build(multi, {weight: "nvfp4", method: "mtp", kv: "nvfp4", draftTokens});
  assert.equal(selectionOf(m).draftTokens, draftTokens);
  assert.equal(selectionOf(m).kv, "nvfp4");
}
for (const [id,sel] of [
  [long,{seqs:0}],[q38Long,{kv:"nvfp4"}],[q38Multi,{seqs:2.5}],
  [q38Multi,{weight:"fp8",method:"dspark",context:262144}],
  [multi,{seqs:-1}],[multi,{seqs:""}],[multi,{method:"dspark"}],
  [long,{draftTokens:0}],[long,{draftTokens:-2}],[long,{cache:"lmcache"}],
]) {
  assert.ok(conflict(id,sel));
  assert.throws(()=>build(id,sel));
}
for (const [key,val] of [["--tensor-parallel-size","2"],["--decode-context-parallel-size","1"],
   ["--prefill-context-parallel-size","2"],["--max-num-seqs","3"],["--gpu-memory-utilization","1.3"],
   ["--long-prefill-token-threshold","9999"],["--kv-offloading-size","0"]]) {
  const p=structuredClone(four);
  p.args[p.args.indexOf(key)+1]=val;
  assert.throws(()=>validateCard(p));
}
for (const stale of ["--max-num-seqs=2","--kv_cache_dtype=fp8","-tp=4","--speculative-config={}"]) {
  assert.throws(()=>validateCard({...four,args:[...four.args,stale]}), /重复/);
}
const custom = build(multi,{weight:"nvfp4",seqs:4,batch:5120,threshold:1920,context:131072,cpuGiB:12});
assert.equal(selectionOf(custom).batch,5120);
assert.equal(selectionOf(custom).cpuGiB,12);
assert.equal(get(custom,"--max-model-len"),"131072");
assert.throws(()=>validateCard({...four,lmcache:{enabled:true}}), /LMCache/);
assert.throws(()=>validateCard({...four,args:[...four.args,"--kv-transfer-config","{}"]}), /不能同时使用/);
const transfer=build(q38Long,{cache:"custom",transferConfig:{kv_connector:"CustomConnector"}});
assert.equal(get(transfer,"--kv-offloading-backend"),null);
assert.equal(selectionOf(transfer).cache,"custom");
assert.throws(()=>validateCard({...four,args:[prod.args[0],...four.args.slice(1)]}), /模型路径/);
assert.throws(()=>build(q38Long,{method:"dspark",draftModel:spec(build(q38Long)).model}), /草稿路径/);
assert.throws(()=>validateCard({...four,args:[...four.args,"--attention-config.indexer_kv_dtype=fp8"]}), /Indexer/);
assert.doesNotThrow(()=>validateCard({...four,args:[...four.args,"--attention-config",'{"indexer_kv_dtype":"auto"}']}));
assert.doesNotThrow(()=>build(q38Long,{method:"dspark",draftModel:"/weights/custom-draft"}));

// TP8 auto-adaptation tests (Qwen4 DCP=4/2, FP8/NVFP4, Qwen3.8 DCP=1, guardrails against EP8 & PIX)
const q4Tp8Fp8 = build(multi, {weight:"fp8", method:"dflash", tp:8});
assert.equal(get(q4Tp8Fp8, "--tensor-parallel-size"), "8");
assert.equal(get(q4Tp8Fp8, "--decode-context-parallel-size"), "4");
assert.equal(get(q4Tp8Fp8, "--max-num-batched-tokens"), "9216");
assert.equal(get(q4Tp8Fp8, "--long-prefill-token-threshold"), "2560");
assert.equal(get(q4Tp8Fp8, "--max-num-seqs"), "8");
assert.equal(q4Tp8Fp8.env.CUDA_VISIBLE_DEVICES, "0,1,2,3,4,5,6,7");
assert.equal(q4Tp8Fp8.env.NCCL_P2P_LEVEL, "SYS");
assert.equal(q4Tp8Fp8.env.NCCL_SOCKET_IFNAME, "=lo");
assert.equal(q4Tp8Fp8.env.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC, "1");
assert.equal(q4Tp8Fp8.power.gpus, "0,1,2,3,4,5,6,7");

const q4Tp8Nv = build(long, {weight:"nvfp4", method:"none", kv:"nvfp4", tp:8});
assert.equal(get(q4Tp8Nv, "--tensor-parallel-size"), "8");
assert.equal(get(q4Tp8Nv, "--decode-context-parallel-size"), "4");
assert.equal(get(q4Tp8Nv, "--max-num-batched-tokens"), "10240");
assert.equal(get(q4Tp8Nv, "--long-prefill-token-threshold"), "0");
assert.equal(get(q4Tp8Nv, "--kv-cache-dtype"), "nvfp4");
const q4Tp8Dcp2 = build(long, {weight:"nvfp4", method:"dflash", kv:"nvfp4", tp:8, dcp:2});
assert.equal(get(q4Tp8Dcp2, "--decode-context-parallel-size"), "2");

const q38Tp8 = build(q38Multi, {weight:"fp8", method:"dspark", tp:8});
assert.equal(get(q38Tp8, "--tensor-parallel-size"), "8");
assert.equal(get(q38Tp8, "--decode-context-parallel-size"), "4");
assert.equal(get(q38Tp8, "--max-num-batched-tokens"), "8192");
assert.equal(get(q38Tp8, "--long-prefill-token-threshold"), "2048");
assert.equal(get(q38Tp8, "--max-num-seqs"), "4");
assert.equal(get(q38Tp8, "--max-model-len"), "-1");

// TP4 + EP4 default ON tests (Qwen4 TP4 default ON, opt-out valid, Qwen3.8 rejected, Qwen4 TP8 EP=4/8 allowed)
const q4Tp4Default = build(multi, {weight:"nvfp4", method:"dflash", tp:4});
assert.equal(selectionOf(q4Tp4Default).ep, 4);
assert.ok(q4Tp4Default.args.includes("--enable-expert-parallel"));
assert.strictEqual(validateCard(q4Tp4Default), q4Tp4Default);
const q4Tp4EpOff = build(multi, {weight:"nvfp4", method:"dflash", tp:4, ep:false});
assert.equal(selectionOf(q4Tp4EpOff).ep, 1);
assert.ok(!q4Tp4EpOff.args.includes("--enable-expert-parallel"));
assert.strictEqual(validateCard(q4Tp4EpOff), q4Tp4EpOff);
assert.throws(()=>build(q38Multi, {tp:4, ep:4}), /MoE/);
assert.throws(()=>build(q38Multi, {tp:4, ep:true}), /MoE/);
for (const tp of [2, 4]) {
  const q38Dcp2 = build(q38Multi, {weight:"fp8", method:"none", tp, dcp:2});
  assert.equal(get(q38Dcp2, "--decode-context-parallel-size"), "2");
  assert.strictEqual(validateCard(q38Dcp2), q38Dcp2);
}

// v0.2.2 C-V022-MT1: Unified Qwen4 TP=8 EP=4/8 acceptance & Qwen3.8 TP=8 DCP=4 acceptance
const q4Tp8EpTrue = build(multi, {weight:"fp8", method:"dflash", tp:8, ep:true});
assert.equal(get(q4Tp8EpTrue, "--tensor-parallel-size"), "8");
assert.ok(q4Tp8EpTrue.args.includes("--enable-expert-parallel") || get(q4Tp8EpTrue, "--expert-parallel-size") === "8");
assert.strictEqual(validateCard(q4Tp8EpTrue), q4Tp8EpTrue);
const q4Tp8Ep4 = build(multi, {weight:"fp8", method:"dflash", tp:8, ep:4});
assert.equal(get(q4Tp8Ep4, "--tensor-parallel-size"), "8");
assert.strictEqual(validateCard(q4Tp8Ep4), q4Tp8Ep4);
const q4Tp8Ep8 = build(multi, {weight:"fp8", method:"dflash", tp:8, ep:8});
assert.equal(get(q4Tp8Ep8, "--tensor-parallel-size"), "8");
assert.strictEqual(validateCard(q4Tp8Ep8), q4Tp8Ep8);
assert.doesNotThrow(()=>validateCard({...q4Tp8Fp8, args:[...q4Tp8Fp8.args, "--enable-expert-parallel"]}));

const q38Tp8Dcp4 = build(q38Multi, {weight:"fp8", method:"dspark", tp:8, dcp:4});
assert.equal(get(q38Tp8Dcp4, "--tensor-parallel-size"), "8");
assert.equal(get(q38Tp8Dcp4, "--decode-context-parallel-size"), "4");
assert.strictEqual(validateCard(q38Tp8Dcp4), q38Tp8Dcp4);

// Reject invalid Qwen4 TP2+DCP2 and TP4+DCP4
assert.throws(()=>build(multi, {weight:"nvfp4", tp:2, dcp:2}));
assert.throws(()=>build(multi, {weight:"nvfp4", tp:4, dcp:4}));

// v0.2.2 C-V022-MT1: TP in {1,2,4,8} and DP in {1,2,4} with tp * dp <= 8 & full CUDA_VISIBLE_DEVICES slice
for (const [tp, dp] of [[1,1],[2,1],[4,1],[8,1],[1,2],[1,4],[2,2],[2,4],[4,2]]) {
  const card = build(multi, {weight:"fp8", method:"none", kv:"fp8", tp, dp});
  const world = tp * dp;
  const expectedGpus = Array.from({length: world}, (_, i) => String(i)).join(",");
  assert.equal(selectionOf(card).tp, tp);
  assert.equal(selectionOf(card).dp, dp);
  assert.equal(card.env.CUDA_VISIBLE_DEVICES, expectedGpus);
  if (card.power) assert.equal(card.power.gpus, expectedGpus);
  assert.strictEqual(validateCard(card), card);
}
for (const [tp, dp] of [[3,1],[6,1],[2,3],[4,4],[8,2],[1,8]]) {
  assert.ok(conflict(multi, {tp, dp}), `expected conflict for tp=${tp}, dp=${dp}`);
  assert.throws(()=>build(multi, {tp, dp}));
}

// v0.2.2 C-V022-MT1: Explicit threshold=0, dcp=1, cpuGiB=0 (cache="none") preserved WITHOUT cardEditor
const explicitZero = build(multi, {weight:"nvfp4", method:"none", seqs:4, threshold:0, dcp:1, cache:"none"});
delete explicitZero.cardEditor;
const zeroSel = selectionOf(explicitZero);
assert.equal(zeroSel.threshold, 0);
assert.equal(zeroSel.dcp, 1);
assert.equal(zeroSel.cpuGiB, 0);
assert.equal(zeroSel.cache, "none");
assert.equal(get(explicitZero, "--long-prefill-token-threshold"), "0");
assert.equal(get(explicitZero, "--decode-context-parallel-size"), "1");
assert.equal(get(explicitZero, "--kv-offloading-size"), "0");
const zeroRt = build(multi, zeroSel);
assert.equal(selectionOf(zeroRt).threshold, 0);
assert.equal(selectionOf(zeroRt).dcp, 1);
assert.equal(selectionOf(zeroRt).cpuGiB, 0);
assert.equal(selectionOf(zeroRt).cache, "none");
assert.strictEqual(validateCard(explicitZero), explicitZero);

// v0.2.2 C-V022-MT1: VRAM-tier auto-fit across 11GB / 16GB / 22GB / 24GB
const tierProfiles = [11264, 16384, 22528, 24576].map(totalMiB => {
  const p = build(multi, {weight:"fp8", method:"dflash", tp:4, totalMiB});
  assert.strictEqual(validateCard(p), p);
  const util = Number(get(p, "--gpu-memory-utilization"));
  const batch = Number(get(p, "--max-num-batched-tokens"));
  const cpuGiB = Number(get(p, "--kv-offloading-size"));
  assert.ok(util > 0 && util <= 1, `invalid util ${util} for ${totalMiB}MiB tier`);
  return {totalMiB, util, batch, cpuGiB};
});
assert.deepEqual(
  tierProfiles.map(x => [x.util, x.batch, x.cpuGiB]),
  [[0.86, 2560, 24], [0.91, 5120, 16], [0.93, 6400, 8], [0.93, 6400, 8]],
);
assert.equal(recommend(multi, {totalMiB: 11264}).vramTier, "11g");
assert.equal(recommend(multi, {totalMiB: 16384}).vramTier, "16g");
assert.equal(recommend(multi, {totalMiB: 22528}).vramTier, "24g");
assert.equal(recommend(multi, {totalMiB: 24576}).vramTier, "24g");

assert.throws(()=>validateCard({...q4Tp8Fp8, env:{...q4Tp8Fp8.env, NCCL_P2P_LEVEL:"PIX"}}), /PIX/);

// Global SM75 optimization injector for arbitrary / legacy / personal profiles
const bareQ4 = ensureSm75Optimizations({
  id: "personal-bare",
  personal: true,
  format: "nvfp4",
  args: ["/models/Qwen4-35B-A3B-NVFP4", "--dtype", "half", "--tensor-parallel-size", "4", "--max-num-seqs", "2"],
  env: {},
}, {upgradeDefaults: true});
assert.equal(bareQ4.env.VLLM_SM75_PROFILE, "auto");
assert.equal(bareQ4.env.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC, "1");
assert.equal(bareQ4.env.NCCL_P2P_LEVEL, "SYS");
assert.ok(bareQ4.args.includes("--enable-hc-sp"));
assert.ok(bareQ4.args.includes("--enable-expert-parallel"));
assert.equal(get(bareQ4, "--decode-context-parallel-size"), "2");
assert.equal(JSON.parse(get(bareQ4, "--additional-config")).gdn_prefill_backend, "triton");
assert.equal(get(bareQ4, "--prefix-cache-eviction"), "gds");
assert.ok(bareQ4.args.includes("--prefix-cache-leaf-last"));
assert.equal(get(bareQ4, "--kv-offloading-size"), "16");
assert.equal(get(bareQ4, "--max-num-batched-tokens"), "5120");
assert.equal(get(bareQ4, "--long-prefill-token-threshold"), "2560");
assert.equal(get(bareQ4, "--gpu-memory-utilization"), "0.91");

const staleStreamingQ4 = ensureSm75Optimizations({
  id: "personal-stale-5376",
  personal: true,
  format: "nvfp4",
  args: ["/models/Qwen4-35B-A3B-NVFP4", "--dtype", "half", "--tensor-parallel-size", "4",
         "--max-num-seqs", "4", "--max-num-batched-tokens", "5376", "--long-prefill-token-threshold", "1280"],
  env: {},
}, {upgradeDefaults: true});
assert.equal(get(staleStreamingQ4, "--max-num-batched-tokens"), "5120");
assert.equal(get(staleStreamingQ4, "--long-prefill-token-threshold"), "1920");

const legacyQ38 = ensureSm75Optimizations({
  id: "personal-q38",
  personal: true,
  format: "fp8",
  args: ["/models/Qwen3.8-27B-FP8", "--dtype", "half", "--tensor-parallel-size", "4", "--additional-config", '{"gdn_prefill_backend":"flashqla_legacy"}'],
  env: {},
}, {upgradeDefaults: true});
assert.equal(legacyQ38.env.VLLM_SM75_PROFILE, "auto");
assert.equal(JSON.parse(get(legacyQ38, "--additional-config")).gdn_prefill_backend, "triton");
assert.ok(!legacyQ38.args.includes("--enable-expert-parallel"));

// SM75-RT Ultra engine invariants: sm75-rt ONLY, denseQuant/lmHeadQuant defaults & overrides, vllm/unknown rejected, LMCache conflict
for (const c of CARDS) {
  const defCard = build(c.id);
  assert.equal(defCard.engineRuntime, "sm75-rt", c.id + " must default to sm75-rt");
  assert.equal(selectionOf(defCard).engineRuntime, "sm75-rt");
  assert.equal(selectionOf(defCard).denseQuant, "int8-group128");
  assert.equal(selectionOf(defCard).lmHeadQuant, "w8a16");
  const rtCard = build(c.id, {engineRuntime: "sm75-rt", denseQuant: "w8a16", lmHeadQuant: "fp16"});
  assert.equal(rtCard.engineRuntime, "sm75-rt");
  assert.equal(selectionOf(rtCard).denseQuant, "w8a16");
  assert.equal(selectionOf(rtCard).lmHeadQuant, "fp16");
  assert.strictEqual(validateCard(rtCard), rtCard);
}
assert.ok(conflict(long, {denseQuant: "bogus"}));
assert.ok(conflict(long, {lmHeadQuant: "bogus"}));
assert.ok(conflict(long, {engineRuntime: "vllm"}));
assert.throws(() => build(long, {engineRuntime: "vllm"}), /仅支持 sm75-rt/);
assert.ok(conflict(long, {engineRuntime: "sm75-rt", cache: "lmcache", method: "none", kv: "fp8"}));
assert.throws(() => build(long, {engineRuntime: "sm75-rt", cache: "lmcache", method: "none", kv: "fp8", lmcache: {cpuGiB: 8}}), /LMCache/);
assert.throws(() => validateCard({...build(multi, {engineRuntime: "sm75-rt"}), lmcache: {enabled: true}}), /LMCache/);
assert.ok(conflict(long, {engineRuntime: "unknown-rt"}));
assert.throws(() => build(long, {engineRuntime: "unknown-rt"}), /未知或不支持的推理引擎运行时/);

// Gate 1.5 QA-N P1: Muse-Glimmer allows DCP=1 only and rejects DCP=2
assert.equal(conflict("muse-glimmer-1.5-30b-long", {tp: 4, dcp: 1}), null);
assert.ok(conflict("muse-glimmer-1.5-30b-long", {tp: 4, dcp: 2}));
assert.throws(() => build("muse-glimmer-1.5-30b-long", {tp: 4, dcp: 2}), /DCP=1/);

// Storage & vision controls (V5 SSD cache, Disk-PLE/RAM-PLE, Chunk-12K / Muse-2048 lock, Unified Vision)
const ssdDir = "/var/cache/sm75-ssd";
const q4SsdOff = build(multi, {ssdCacheDir: ""});
assert.ok(!selectionOf(q4SsdOff).ssdCacheDir);
assert.equal(get(q4SsdOff, "--ssd-cache-dir"), null);
assert.equal(q4SsdOff.env.SM75_SSD_CACHE_DIR, undefined);

const q4SsdOn = build(multi, {ssdCacheDir: ssdDir, ssdCacheMaxGb: 256});
assert.equal(selectionOf(q4SsdOn).ssdCacheDir, ssdDir);
assert.equal(selectionOf(q4SsdOn).ssdCacheMaxGb, 256);
assert.strictEqual(validateCard(q4SsdOn), q4SsdOn);
assert.ok(conflict(multi, {ssdCacheDir: ssdDir, ssdCacheMaxGb: 0}));
assert.throws(() => build(multi, {ssdCacheDir: ssdDir, ssdCacheMaxGb: -1}));

for (const [mode, expectedPleEnv] of [["auto", "auto"], ["ram", "ram"], ["disk", "mmap"]]) {
  const pleCard = build(multi, {pleRamMode: mode});
  assert.equal(selectionOf(pleCard).pleRamMode, mode);
  assert.equal(pleCard.env.SM75_PLE_RAM_MODE, expectedPleEnv);
  assert.strictEqual(validateCard(pleCard), pleCard);
}
assert.ok(conflict(multi, {pleRamMode: "swap"}));
assert.throws(() => build(multi, {pleRamMode: "swap"}));

const q4ChunkAuto = build(multi, {prefillChunkMode: "auto"});
assert.equal(selectionOf(q4ChunkAuto).prefillChunkMode, "auto");
assert.strictEqual(validateCard(q4ChunkAuto), q4ChunkAuto);
const q4Chunk12k = build(multi, {prefillChunkMode: "12288"});
assert.equal(selectionOf(q4Chunk12k).prefillChunkMode, "12288");
assert.equal(get(q4Chunk12k, "--max-num-batched-tokens"), "12288");
assert.strictEqual(validateCard(q4Chunk12k), q4Chunk12k);
const q4Chunk5k = build(multi, {prefillChunkMode: "5120"});
assert.equal(selectionOf(q4Chunk5k).prefillChunkMode, "5120");
assert.equal(get(q4Chunk5k, "--max-num-batched-tokens"), "5120");
assert.ok(conflict(multi, {prefillChunkMode: "99999"}));
assert.throws(() => build(multi, {prefillChunkMode: "99999"}));

for (const museId of ["muse-glimmer-1.5-30b-long", "muse-glimmer-1.5-30b-multi"]) {
  const museCard = build(museId);
  assert.equal(get(museCard, "--max-num-batched-tokens"), "2048");
  assert.ok(!museCard.args.includes("--prefill-chunk-12k"));
  const badChunk = conflict(museId, {prefillChunkMode: "12288"});
  if (badChunk) {
    assert.throws(() => build(museId, {prefillChunkMode: "12288"}));
  } else {
    const clamped = build(museId, {prefillChunkMode: "12288"});
    assert.equal(get(clamped, "--max-num-batched-tokens"), "2048");
    assert.ok(!clamped.args.includes("--prefill-chunk-12k"));
  }
}

for (const cardId of [long, multi, "muse-glimmer-1.5-30b-long", "muse-glimmer-1.5-30b-multi"]) {
  const visDef = build(cardId);
  assert.equal(selectionOf(visDef).visionResidencyMode, "ephemeral");
  assert.equal(selectionOf(visDef).imageEmbedCacheMb, 2048);
}
for (const mode of ["ephemeral", "resident", "off"]) {
  const visCard = build(multi, {visionResidencyMode: mode, imageEmbedCacheMb: 4096});
  assert.equal(selectionOf(visCard).visionResidencyMode, mode);
  assert.equal(selectionOf(visCard).imageEmbedCacheMb, 4096);
  assert.strictEqual(validateCard(visCard), visCard);
}
assert.ok(conflict(multi, {visionResidencyMode: "lazy"}));
assert.throws(() => build(multi, {visionResidencyMode: "lazy"}));
assert.ok(conflict(multi, {imageEmbedCacheMb: -1}));
assert.throws(() => build(multi, {imageEmbedCacheMb: -1}));

const argvFlag = (argv, flag) => {
  const idx = argv.indexOf(flag);
  return idx >= 0 ? argv[idx + 1] : null;
};

// Option A hardware-aware image & video defaults (no OOM across 11g/16g/24g & TP/seqs).
assert.equal(recommendedMaxImagesPerPrompt("qwen4", {tp: 4, vramTier: "16g", seqs: 1}), 64);
assert.equal(recommendedMaxImagesPerPrompt("qwen4", {tp: 4, vramTier: "16g", seqs: 2}), 64);
assert.equal(recommendedMaxImagesPerPrompt("qwen4", {tp: 4, vramTier: "16g", seqs: 4}), 32);
assert.equal(recommendedMaxImagesPerPrompt("qwen38", {tp: 4, vramTier: "16g", seqs: 2}), 64);
assert.equal(recommendedMaxImagesPerPrompt("qwen38", {tp: 4, vramTier: "16g", seqs: 4}), 32);
assert.equal(recommendedMaxImagesPerPrompt("muse_glimmer", {tp: 4, vramTier: "16g", seqs: 1}), 32);
assert.equal(recommendedMaxImagesPerPrompt("muse_glimmer", {tp: 4, vramTier: "16g", seqs: 4}), 16);
assert.equal(recommendedMaxImagesPerPrompt("qwen4", {tp: 4, vramTier: "11g", seqs: 1}), 32);
assert.equal(recommendedMaxImagesPerPrompt("qwen38", {tp: 4, vramTier: "11g", seqs: 4}), 32);
assert.equal(recommendedMaxImagesPerPrompt("muse_glimmer", {tp: 4, vramTier: "11g", seqs: 1}), 16);
assert.equal(recommendedMaxImagesPerPrompt("qwen4", {tp: 8, vramTier: "24g", seqs: 1}), 128);
assert.equal(recommendedMaxImagesPerPrompt("qwen38", {tp: 8, vramTier: "24g", seqs: 4}), 128);
assert.equal(recommendedMaxImagesPerPrompt("muse_glimmer", {tp: 8, vramTier: "24g", seqs: 1}), 96);

assert.deepEqual(recommendedVideoConfig("qwen4", {tp: 4, vramTier: "16g", seqs: 1}), {maxVideos: 2, videoFps: 2, videoMaxFrames: 32});
assert.deepEqual(recommendedVideoConfig("qwen4", {tp: 4, vramTier: "16g", seqs: 4}), {maxVideos: 2, videoFps: 2, videoMaxFrames: 16});
assert.deepEqual(recommendedVideoConfig("qwen38", {tp: 4, vramTier: "16g", seqs: 2}), {maxVideos: 2, videoFps: 2, videoMaxFrames: 32});
assert.deepEqual(recommendedVideoConfig("qwen38", {tp: 4, vramTier: "16g", seqs: 4}), {maxVideos: 2, videoFps: 2, videoMaxFrames: 16});
assert.equal(recommendedVideoConfig("muse_glimmer", {tp: 4, vramTier: "16g", seqs: 1}).maxVideos, 0);
assert.equal(recommendedVideoConfig("muse_glimmer", {tp: 8, vramTier: "24g", seqs: 1}).maxVideos, 0);

const expectedCardMediaDefaults = {
  "qwen4-35b-a3b-long": {images: "64", videos: "2", fps: "2", frames: "32"},
  "qwen4-35b-a3b-multi": {images: "32", videos: "2", fps: "2", frames: "16"},
  "qwen38-27b-long": {images: "64", videos: "2", fps: "2", frames: "32"},
  "qwen38-27b-multi": {images: "64", videos: "2", fps: "2", frames: "32"},
  "muse-glimmer-1.5-30b-long": {images: "32", videos: "0", fps: null, frames: null},
  "muse-glimmer-1.5-30b-multi": {images: "16", videos: "0", fps: null, frames: null},
};
for (const c of CARDS) {
  const cardProf = build(c.id);
  const exp = expectedCardMediaDefaults[c.id];
  const preview = formatSm75RtPreview(cardProf);
  const plan = buildSm75RtLaunchPlan(cardProf, {bin: "/usr/local/bin/sm75-rt"});
  assert.equal(argvFlag(preview, "--max-images-per-prompt"), exp.images, `${c.id} preview --max-images-per-prompt`);
  assert.equal(argvFlag(plan.args, "--max-images-per-prompt"), exp.images, `${c.id} plan --max-images-per-prompt`);
  assert.equal(plan.metadata.maxImagesPerPrompt, Number(exp.images), `${c.id} metadata.maxImagesPerPrompt`);
  assert.equal(argvFlag(preview, "--max-videos-per-prompt"), exp.videos, `${c.id} preview --max-videos-per-prompt`);
  assert.equal(argvFlag(plan.args, "--max-videos-per-prompt"), exp.videos, `${c.id} plan --max-videos-per-prompt`);
  assert.equal(argvFlag(preview, "--video-fps"), exp.fps, `${c.id} preview --video-fps`);
  assert.equal(argvFlag(plan.args, "--video-fps"), exp.fps, `${c.id} plan --video-fps`);
  assert.equal(argvFlag(preview, "--video-max-frames"), exp.frames, `${c.id} preview --video-max-frames`);
  assert.equal(argvFlag(plan.args, "--video-max-frames"), exp.frames, `${c.id} plan --video-max-frames`);
  assert.equal(plan.metadata.maxVideosPerPrompt, Number(exp.videos), `${c.id} metadata.maxVideosPerPrompt`);
}

// Explicit custom multimodal limits round-trip + buildSm75RtLaunchPlan metadata/CLI flags.
for (const [img, vid, fps, frames] of [
  [1, 0, 0.25, 4],
  [16, 1, 1.5, 16],
  [64, 4, 4, 64],
  [128, 8, 8, 128],
]) {
  const mmCustom = build(multi, {
    maxImagesPerPrompt: img,
    maxVideosPerPrompt: vid,
    videoFps: fps,
    videoMaxFrames: frames,
  });
  const sel = selectionOf(mmCustom);
  assert.equal(sel.maxImagesPerPrompt, img);
  assert.equal(sel.maxVideosPerPrompt, vid);
  assert.equal(sel.videoFps, fps);
  assert.equal(sel.videoMaxFrames, frames);
  assert.strictEqual(validateCard(mmCustom), mmCustom);
  const mmRt = build(multi, sel);
  assert.deepEqual(
    [selectionOf(mmRt).maxImagesPerPrompt, selectionOf(mmRt).maxVideosPerPrompt, selectionOf(mmRt).videoFps, selectionOf(mmRt).videoMaxFrames],
    [img, vid, fps, frames],
  );
  const mmLim = JSON.parse(get(mmCustom, "--limit-mm-per-prompt"));
  assert.equal(mmLim.image, img);
  assert.equal(mmLim.video, vid);
  const prev = formatSm75RtPreview(mmCustom);
  const plan = buildSm75RtLaunchPlan(mmCustom, {bin: "/usr/local/bin/sm75-rt"});
  assert.equal(argvFlag(prev, "--max-images-per-prompt"), String(img));
  assert.equal(argvFlag(plan.args, "--max-images-per-prompt"), String(img));
  assert.equal(plan.metadata.maxImagesPerPrompt, img);
  assert.equal(plan.metadata.maxVideosPerPrompt, vid);
  assert.equal(plan.metadata.videoFps, fps);
  assert.equal(plan.metadata.videoMaxFrames, frames);
  if (vid > 0) {
    assert.equal(argvFlag(prev, "--max-videos-per-prompt"), String(vid));
    assert.equal(argvFlag(plan.args, "--max-videos-per-prompt"), String(vid));
    assert.equal(argvFlag(prev, "--video-fps"), String(fps));
    assert.equal(argvFlag(plan.args, "--video-fps"), String(fps));
    assert.equal(argvFlag(prev, "--video-max-frames"), String(frames));
    assert.equal(argvFlag(plan.args, "--video-max-frames"), String(frames));
  } else {
    assert.equal(argvFlag(prev, "--max-videos-per-prompt"), "0");
    assert.equal(argvFlag(plan.args, "--max-videos-per-prompt"), "0");
    assert.equal(argvFlag(prev, "--video-fps"), null);
    assert.equal(argvFlag(plan.args, "--video-fps"), null);
    assert.equal(argvFlag(prev, "--video-max-frames"), null);
    assert.equal(argvFlag(plan.args, "--video-max-frames"), null);
  }
}

// Bounds validation for custom multimodal image/video parameters.
for (const badSel of [
  {maxImagesPerPrompt: 0},
  {maxImagesPerPrompt: 129},
  {maxImagesPerPrompt: 1.5},
  {maxImagesPerPrompt: -1},
  {maxVideosPerPrompt: -1},
  {maxVideosPerPrompt: 9},
  {maxVideosPerPrompt: 2.5},
  {videoFps: 0.24},
  {videoFps: 8.1},
  {videoFps: 0},
  {videoFps: -1},
  {videoMaxFrames: 3},
  {videoMaxFrames: 129},
  {videoMaxFrames: 8.5},
]) {
  assert.ok(conflict(multi, badSel), `expected conflict for ${JSON.stringify(badSel)}`);
  assert.throws(() => build(multi, badSel), `expected build() throw for ${JSON.stringify(badSel)}`);
}

// Gate 1.5 QA-N regressions (4 P1 fixes)

// 1. Qwen4 TP8 (9216/10240) & 24G (6400/11520) default batches omitted under auto, upgraded to 12288 under '12288'.
for (const [cardId, sel, label] of [
  [multi, {weight: "fp8", method: "dflash", tp: 8}, "TP8 FP8 9216"],
  [long, {weight: "nvfp4", method: "none", kv: "nvfp4", tp: 8}, "TP8 NVFP4 10240"],
  [multi, {weight: "fp8", method: "dflash", tp: 4, totalMiB: 24576}, "24G TP4 FP8 6400"],
  [long, {weight: "nvfp4", method: "none", kv: "nvfp4", tp: 8, totalMiB: 24576}, "24G TP8 NVFP4 11520"],
]) {
  const autoProf = build(cardId, sel);
  assert.equal(argvFlag(formatSm75RtPreview(autoProf), "--max-num-batched-tokens"), null, `${label} must omit default batch under auto`);
  const chunk12kProf = structuredClone(autoProf);
  delete chunk12kProf.cardEditor;
  chunk12kProf.prefillChunkMode = "12288";
  assert.equal(argvFlag(formatSm75RtPreview(chunk12kProf), "--max-num-batched-tokens"), "12288", `${label} must upgrade to 12288 under prefillChunkMode=12288`);
}

// 2. cardEditor-stripped prefillChunkMode=12288 profile keeps prefillChunkMode without pinning manual.batch=12288.
const chunk12kBare = structuredClone(build(multi, {prefillChunkMode: "12288"}));
delete chunk12kBare.cardEditor;
assert.equal(selectionOf(chunk12kBare).prefillChunkMode, "12288");
assert.equal(argvFlag(formatSm75RtPreview(chunk12kBare), "--max-num-batched-tokens"), "12288");

// 3. --limit-mm-per-prompt '{"image":0}' enables --vision off while keeping Option A recommended image count; >128 clamps to 128.
const makeRuleMmProf = (imageCount, cardId = multi) => {
  const p = structuredClone(build(cardId));
  delete p.disableVision;
  delete p.visionResidencyMode;
  delete p.maxImagesPerPrompt;
  if (p.env) delete p.env.SM75_VISION;
  p.args = p.args.filter((tok, idx, arr) => {
    if (tok === "--max-images-per-prompt" || tok === "--max-videos-per-prompt" || tok === "--video-fps" || tok === "--video-max-frames" || tok === "--vision" || tok === "--limit-mm-per-prompt") return false;
    if (idx > 0 && (arr[idx - 1] === "--max-images-per-prompt" || arr[idx - 1] === "--max-videos-per-prompt" || arr[idx - 1] === "--video-fps" || arr[idx - 1] === "--video-max-frames" || arr[idx - 1] === "--vision" || arr[idx - 1] === "--limit-mm-per-prompt")) return false;
    return true;
  });
  p.args.push("--limit-mm-per-prompt", JSON.stringify({image: imageCount}));
  return p;
};
const mmZeroMultiPrev = formatSm75RtPreview(makeRuleMmProf(0, multi));
const mmZeroMultiPlan = buildSm75RtLaunchPlan(makeRuleMmProf(0, multi), {bin: "/usr/local/bin/sm75-rt"});
assert.equal(argvFlag(mmZeroMultiPrev, "--vision"), "off");
assert.equal(argvFlag(mmZeroMultiPlan.args, "--vision"), "off");
assert.equal(argvFlag(mmZeroMultiPrev, "--max-images-per-prompt"), "32");
assert.equal(argvFlag(mmZeroMultiPlan.args, "--max-images-per-prompt"), "32");
assert.equal(argvFlag(mmZeroMultiPrev, "--max-videos-per-prompt"), "0");
assert.equal(argvFlag(mmZeroMultiPlan.args, "--max-videos-per-prompt"), "0");
assert.equal(argvFlag(mmZeroMultiPrev, "--video-fps"), null);
assert.equal(argvFlag(mmZeroMultiPlan.args, "--video-fps"), null);
assert.equal(argvFlag(mmZeroMultiPrev, "--video-max-frames"), null);
assert.equal(argvFlag(mmZeroMultiPlan.args, "--video-max-frames"), null);
assert.equal(mmZeroMultiPlan.metadata.visionEnabled, false);
assert.equal(mmZeroMultiPlan.metadata.maxVideosPerPrompt, 0);
const mmZeroLongPrev = formatSm75RtPreview(makeRuleMmProf(0, long));
assert.equal(argvFlag(mmZeroLongPrev, "--vision"), "off");
assert.equal(argvFlag(mmZeroLongPrev, "--max-images-per-prompt"), "64");
assert.equal(argvFlag(mmZeroLongPrev, "--max-videos-per-prompt"), "0");
assert.equal(argvFlag(mmZeroLongPrev, "--video-fps"), null);
assert.equal(argvFlag(mmZeroLongPrev, "--video-max-frames"), null);
assert.equal(argvFlag(formatSm75RtPreview(makeRuleMmProf(256, multi)), "--max-images-per-prompt"), "128");

// 4. ensureSm75Optimizations(..., {upgradeDefaults: true}) upgrades legacy --limit-mm-per-prompt image: 8 / 16 to Option A default (64 for seqs=1, 32 for seqs=4).
for (const legacyImg of [8, 16]) {
  const up = ensureSm75Optimizations({
    id: `personal-mm-${legacyImg}`,
    personal: true,
    format: "nvfp4",
    args: ["/models/Qwen4-35B-A3B-NVFP4", "--dtype", "half", "--tensor-parallel-size", "4", "--limit-mm-per-prompt", JSON.stringify({image: legacyImg})],
    env: {},
  }, {upgradeDefaults: true});
  assert.equal(JSON.parse(get(up, "--limit-mm-per-prompt")).image, 64, `upgradeDefaults must raise legacy image:${legacyImg} (seqs=1) to 64`);
  const up4 = ensureSm75Optimizations({
    id: `personal-mm-4seq-${legacyImg}`,
    personal: true,
    format: "nvfp4",
    args: ["/models/Qwen4-35B-A3B-NVFP4", "--dtype", "half", "--tensor-parallel-size", "4", "--max-num-seqs", "4", "--limit-mm-per-prompt", JSON.stringify({image: legacyImg})],
    env: {},
  }, {upgradeDefaults: true});
  assert.equal(JSON.parse(get(up4, "--limit-mm-per-prompt")).image, 32, `upgradeDefaults must raise legacy image:${legacyImg} (seqs=4) to 32`);
}

// Contract C-405: Qwen4 auto Chunk-12K omits --max-num-batched-tokens and defaults to --kv-cache-dtype fp8,
// while --ssd-cache-dir /var/cache/sm75-ssd maps cleanly with zero forbidden clutter or LAN IP leaks.
const c405LanIpRe = new RegExp("\\b10\\.76\\.6\\.\\d+\\b");
const c405ClutterRe = new RegExp([
  "PAIR_SPLIT_KV", "zstd", "pinned_slots", "read_threads",
  "/mnt/" + "cache", "vllm-" + "7200", "t10-" + "oc",
  "Pure-" + "Rust", "纯 " + "Rust",
].join("|"), "i");
for (const cardId of [long, multi]) {
  for (const weight of ["fp8", "nvfp4"]) {
    const autoBase = build(cardId, {weight, prefillChunkMode: "auto"});
    assert.equal(selectionOf(autoBase).kv, "fp8", `${cardId}/${weight} must default to FP8 KV`);
    assert.equal(selectionOf(autoBase).prefillChunkMode, "auto");
    const autoPrev = formatSm75RtPreview(autoBase);
    const autoPlan = buildSm75RtLaunchPlan(autoBase, {bin: "/usr/local/bin/sm75-rt"});
    assert.equal(argvFlag(autoPrev, "--max-num-batched-tokens"), null, `${cardId}/${weight} preview auto Chunk-12K must omit --max-num-batched-tokens`);
    assert.equal(argvFlag(autoPlan.args, "--max-num-batched-tokens"), null, `${cardId}/${weight} plan auto Chunk-12K must omit --max-num-batched-tokens`);
    assert.equal(argvFlag(autoPrev, "--kv-cache-dtype"), "fp8", `${cardId}/${weight} preview must pass --kv-cache-dtype fp8 by default`);
    assert.equal(argvFlag(autoPlan.args, "--kv-cache-dtype"), "fp8", `${cardId}/${weight} plan must pass --kv-cache-dtype fp8 by default`);

    const nvOpt = build(cardId, {weight, kv: "nvfp4", prefillChunkMode: "auto"});
    assert.equal(argvFlag(formatSm75RtPreview(nvOpt), "--kv-cache-dtype"), "nvfp4");
    assert.equal(argvFlag(buildSm75RtLaunchPlan(nvOpt, {bin: "/usr/local/bin/sm75-rt"}).args, "--kv-cache-dtype"), "nvfp4");
    assert.equal(argvFlag(buildSm75RtLaunchPlan(nvOpt, {bin: "/usr/local/bin/sm75-rt"}).args, "--max-num-batched-tokens"), null);

    const ssdAuto = build(cardId, {weight, prefillChunkMode: "auto", ssdCacheDir: "/var/cache/sm75-ssd", ssdCacheMaxGb: 256});
    const ssdPrev = formatSm75RtPreview(ssdAuto);
    const ssdPlan = buildSm75RtLaunchPlan(ssdAuto, {bin: "/usr/local/bin/sm75-rt"});
    assert.equal(argvFlag(ssdPrev, "--max-num-batched-tokens"), null, `${cardId}/${weight}+SSD preview must omit --max-num-batched-tokens`);
    assert.equal(argvFlag(ssdPlan.args, "--max-num-batched-tokens"), null, `${cardId}/${weight}+SSD plan must omit --max-num-batched-tokens`);
    assert.equal(argvFlag(ssdPrev, "--kv-cache-dtype"), "fp8");
    assert.equal(argvFlag(ssdPlan.args, "--kv-cache-dtype"), "fp8");
    assert.equal(argvFlag(ssdPrev, "--ssd-cache-dir"), "/var/cache/sm75-ssd");
    assert.equal(argvFlag(ssdPlan.args, "--ssd-cache-dir"), "/var/cache/sm75-ssd");
    assert.equal(argvFlag(ssdPrev, "--ssd-cache-max-gb"), "256");
    assert.equal(argvFlag(ssdPlan.args, "--ssd-cache-max-gb"), "256");
    assert.equal(ssdPlan.env.SM75_SSD_CACHE_DIR, "/var/cache/sm75-ssd");
    for (const blob of [ssdPrev.join(" "), ssdPlan.args.join(" "), JSON.stringify(ssdPlan.env), JSON.stringify(ssdPlan.displayCommand)]) {
      assert.ok(!c405ClutterRe.test(blob), `${cardId}/${weight}+SSD leaked forbidden clutter: ${blob}`);
      assert.ok(!c405LanIpRe.test(blob), `${cardId}/${weight}+SSD leaked LAN IP: ${blob}`);
    }
  }
}

console.log("PASS: SM75-RT Ultra v0.2.1 6 cards, 16 legacy/builtin argv/env round trips, TP/DP matrix, explicit 0/1/0 preservation, Qwen4 TP8 EP4/8 + Qwen3.8 TP8 DCP4, VRAM tiers, sm75-rt only, dense/lm_head quant, global SM75 defaults, method switches, validation, cache conflicts, Option A image/video defaults & custom round-trips, --limit-mm-per-prompt image:0 -> --vision off, C-405 auto Chunk-12K/FP8 KV/SSD hygiene, and SSD V5 / PLE / Chunk-12K (Muse-2048 lock) / unified vision controls.");
