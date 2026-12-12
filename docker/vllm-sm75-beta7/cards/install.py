#!/usr/bin/env python3
"""Install the SM75 card editor on the exact beta7 console. Never edit saved data here."""
import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent


def replace(s, old, new):
    if s.count(old) != 1:
        raise RuntimeError(f"Unexpected upstream anchor {old[:96]!r} ({s.count(old)})")
    return s.replace(old, new)


def between(s, begin, end, body):
    i = s.index(begin)
    j = s.index(end, i + len(begin))
    return replace(s, s[i:j], body)


def write(path, s):
    path.write_bytes(s.encode("utf-8"))


def server(s):
    s = """import {migrateCards,cardId,canonical,chooseDefault,editSettings,bootEnv,getPin,getRuntime,isCard,isOld} from './card-store.mjs';
import {displayLaunchArgs,sanitizeVllm035Args} from './standalone.mjs';
""" + s
    s = replace(s, "const ledger = new JobLedger", """const cards=migrateCards({file:profilesPath,store,rows:profiles,normalize:unifiedProfile,
  requested:process.env.SM75_DEFAULT_PROFILE});
profiles=cards.profiles;
let bootProfile=null;
const ledger = new JobLedger""")
    s = replace(s, "  const p = profiles.find((p) => p.id === id);", """  const p = isOld(id) ? cards.alias(id) : profiles.find(p=>p.id===id);""")
    s = replace(s, '  return p;\n}\nconst docker', '  return canonical(p);\n}\nconst docker')
    s = replace(s, "p.id?.includes('-dflash2-nvfp4kv-')", "argValue(p.args,'--kv-cache-dtype') === 'nvfp4'")
    s = replace(s, 'const referencedRoles = profileModelRoles(profiles);',
                'const referencedRoles = profileModelRoles([...profiles,...cards.legacy]);')
    s = replace(s, 'for (const p of profiles) {\n    add(p.args[0]', 'for (const p of [...profiles,...cards.legacy]) {\n    add(p.args[0]')
    # The dashboard caches even empty NVML samples. A cold read is needed
    # when a child just released its context, including for same-card changes.
    s = replace(s,'async function hardware(p2p = false) {','async function hardware(p2p = false, fresh = false) {')
    s = replace(s, 'if (!p2p && hardwareSnapshot &&', 'if (!fresh && !p2p && hardwareSnapshot &&')
    s = replace(s, 'if (p2p) return read();', 'if (p2p || fresh) return read();')
    s = replace(s,'async function start(p) {','async function start(p,apply=false) {')
    s = replace(s,'  p = unifiedProfile(p);\n  if (locks.has', '  p = validateProfile(unifiedProfile(p));\n  if (locks.has')
    s = replace(s, '    if (st.running) return st;', '    if (st.running && !apply) return st;')
    s = replace(s, '    if (standalone?.engine && standalone.engine.id !== p.id) {', '''    if (standalone?.engine && (apply || standalone.engine.id !== p.id)) {
      if(standalone.engine.phase!=='ready')throw Error('模型正在切换，请稍后重试');''')
    s = replace(s,"      if (response?.ok && /^vllm:num_requests_", """      if(!response?.ok)throw Error('无法读取引擎负载，未停止当前模型');
      if (/^vllm:num_requests_""")
    s = replace(s,"    if (standalone)\n      return await switchModel(p, {\n        current: standalone.engine,", """    if (standalone) {
      const previous = standalone.engine?.profile;
      const launch = (target, current) => switchModel(target, {
        current, force:apply,""")
    s = replace(s,"        gpus: gpu,\n      });\n    const devices", """        gpus: async () => {
          try { return (await hardware(false,true)).gpus; } catch { return []; }
        },
        required: isCard(target.id) ? 4 : 1,
      });
      try { return await launch(p,standalone.engine); }
      catch(error) {
        if (!previous || shuttingDown || standalone.engine) throw error;
        try { await launch(previous,null); }
        catch(recovery) { throw Error('新旧模型启动均失败，请查看两次启动日志。'+recovery.message); }
        throw Error('切换失败，已恢复原运行参数。'+error.message);
      }
    }
    const devices""")
    s = replace(s,'  if (standalone) return standalone.stop(p);',"""  if (standalone) {
    if (locks.has('model-switch')) throw Error('模型切换中');
    return standalone.stop(p);
  }""")
    s = replace(s, '      u.pathname === "/app.js" ||', '''      u.pathname === "/card-ui.js" ||
      u.pathname === "/card-ui.css" ||
      u.pathname === "/card-rules.mjs" ||
      u.pathname === "/app.js" ||''')
    s = replace(s, '        "/app.js": "app.js",', '''        "/card-ui.js": "card-ui.js",
        "/card-ui.css": "card-ui.css",
        "/card-rules.mjs": "card-rules.mjs",
        "/app.js": "app.js",''')
    s = replace(s, ': f.endsWith(".js")', ': /\\.m?js$/.test(f)')
    s = replace(s,'        const p = profile(b.profile);',"""        const saved = profile(b.profile);
        const p = standalone?.engine?.id===saved.id ? standalone.engine.profile : saved;""")
    s = replace(s,'          ? store.saveSettings(b, profiles)',"""          ? editSettings(store,profiles,b,process.env,profile)""")
    s = replace(s,"    if (u.pathname === '/api/profiles/validate'", """    if (u.pathname === '/api/card-templates' && req.method==='GET') {
      // Use unmodified, expanded image templates. Local credentials and
      // operator-specific environment overrides never become catalog data.
      return json(res,cards.base);
    }
    if (u.pathname === '/api/profiles/validate'""")
    s = replace(s,"return json(res,{profile:id,launch:standalone?.engine?.launch", """return json(res,{...getRuntime(standalone?.engine,resolvedWindow),profile:id,launch:standalone?.engine?.launch""")
    s = s.replace('const prof = cur ? profiles.find((p) => p.id === cur) : null;',
                  'const prof = standalone?.engine?.profile || null;')
    s = replace(s,'    if (u.pathname === "/api/profiles") {\n      if (req.method === "POST") {\n        const p = validateProfile(unifiedProfile(b));',
        '''    if (u.pathname === "/api/profiles") {
      if (req.method === "POST") {
        const p = validateProfile(unifiedProfile(canonical(b)));''')
    s = replace(s,'if(old>=0&&(await status(profiles[old])).running)', 'if(old>=0&&(!standalone||!isCard(p.id))&&(await status(profiles[old])).running)')
    s = replace(s,'      const p = id ? profiles.find((p) => p.id === id) : null;',
        '''      const p = id && standalone?.engine?.id===cardId(id) ? standalone.engine.profile :
        (id ? profiles.find(p=>p.id===cardId(id)) : null);''')
    s = replace(s,'      if (action === "status") return json(res, await status(p));',"""      if (action === "status") return json(res, await status(p));
      if (action === 'default' && req.method==='POST') {
        if(locks.has('model-switch')||shuttingDown)throw Error('模型切换中');
        return json(res,chooseDefault(store,profiles,validateProfile(unifiedProfile(p)),process.env));
      }
      if (action === 'apply' && req.method==='POST') {
        if(!standalone || !isCard(p.id))throw Error('请选择内置卡片');
        return json(res,await start(p,true));
      }""")
    s = replace(s,"      if(action==='delete'&&req.method==='POST'){","""      if(action==='delete'&&req.method==='POST'){
        if(isOld(match[1]))throw Error('旧入口已整合，请从卡片管理对应模型');""")
    s = replace(s, 'return json(res, { points: telemetry.read(p.id) });','return json(res, { points: telemetry.read(match[1]) });')
    s = replace(s, 'args: ["serve", ...(lmcachePlan(p)?.engineArgs || p.args), "--port", String(p.port)],',
        'args: ["serve", ...displayLaunchArgs(sanitizeVllm035Args(lmcachePlan(p)?.engineArgs || p.args))],')
    s = replace(s, 'return json(res, standalone.logs(p, offset));',
        'return json(res, standalone.logs(isOld(match[1])?{...p,id:match[1]}:p, offset));')
    s = replace(s, '    const deleted=deletedBootProfile(profiles,store,boot,process.env);',"""    const pin = getPin(store,profiles,process.env,cards.alias);
    const deleted = !pin && (deletedBootProfile(profiles,store,boot,process.env) ||
      deletedBootProfile(profiles,store,{id:cardId(boot?.id||process.env.SM75_DEFAULT_PROFILE||'')},{}));""")
    s = replace(s, '    } else {\n    const targetId = boot?.id', """    } else if(pin) {
      bootProfile=validateProfile(unifiedProfile(pin));
      store.put('startup','environment',{state:'applied',profile:pin.id,time:Date.now()});
    } else {
    const targetId = boot?.id""")
    s = replace(s,'    let selected = boot || (targetId ? profiles.find(p => p.id === targetId)',
                '    let selected = boot || (targetId ? (isOld(targetId)?cards.alias(targetId):profiles.find(p=>p.id===targetId))')
    s = replace(s, '    if (process.env.MODEL && (!selected || selected.args[0] !== process.env.MODEL)) {',
                '''    const launchEnvironment = selected?bootEnv(cards.base,selected,process.env):process.env;
    if (launchEnvironment.MODEL && (!selected || selected.args[0] !== launchEnvironment.MODEL)) {''')
    s = replace(s, '    const imported = validateProfile(unifiedProfile(applyRuntimeEnvironment(selected, process.env)));',
        """    const imported = validateProfile(unifiedProfile(canonical(applyRuntimeEnvironment(selected, launchEnvironment))));
    bootProfile=imported;""")
    s = replace(s, '    if (old >= 0) profiles[old] = imported; else profiles.push(imported);\n    save();',
        """    // An explicit Docker or CLI launch is not a write to the operator's next choice.
    if(old<0 || !isCard(imported.id)){
      if(old>=0)profiles[old]=imported;else profiles.push(imported);
      save();
    }""")
    s = replace(s,'      await start(profile(settings.defaultProfile));','      await start(bootProfile || profile(settings.defaultProfile));')
    s = replace(s,'if ((await status(p)).running) running.push(p);',
                  'if ((await status(p)).running) running.push(standalone?.engine?.profile || p);')
    s = replace(s,'recommended: [...presets,...inferenceProfiles().map(p=>({id:p.id,name:p.name,modelProfile:true}))]',
                  'recommended: inferenceProfiles().map(p=>({id:p.id,name:p.name,modelProfile:true}))')
    s = replace(s,'        profile: p,\n        ip: uHost(req),',
                 '        profile: standalone?.engine?.id===p.id ? standalone.engine.profile : p,\n        ip: uHost(req),')
    return s


def patch_console(c):
    write(c/'server.mjs', server((c/'server.mjs').read_text('utf8')))
    s=(c/'config.mjs').read_text('utf8')
    s=between(s,"  if (p.id.includes('-dflash2-nvfp4kv-'))", "  validateLMCacheProfile(p);",
              "  validateCard(p);\n")
    write(c/'config.mjs',"import {validateCard} from './public/card-rules.mjs';\n"+s)
    s=(c/'engine-ready.mjs').read_text('utf8')
    s=between(s,"const fitKey =", "export function resolvedWindow", """const fitKey = p => JSON.stringify([p.id,p.port,p.args,p.env,p.lmcache]);
const isAuto = p => argValue(p.args,'--max-model-len') === '-1';
""")
    s=replace(s,"  if (isAuto(profile)) fitted.delete(fitKey(profile));","  fitted.clear();")
    write(c/'engine-ready.mjs',s)
    s=(c/'standalone.mjs').read_text('utf8')
    s=replace(s,'function sanitizeVllm035Args(rawArgs)', 'export function sanitizeVllm035Args(rawArgs)')
    s=replace(s,'...displayLaunchArgs(args)]}', '...displayLaunchArgs(launchArgs)]}')
    write(c/'standalone.mjs',s)
    s=(c/'switch-model.mjs').read_text('utf8')
    s=replace(s,'{current,stop,start,gpus,','{current,stop,start,gpus,force=false,required=1,')
    s=replace(s,'if(current?.id===target.id)', 'if(!force && current?.id===target.id)')
    s=replace(s,' for(let i=0;i<attempts;i++){',' let misses=0;\n for(let i=0;i<attempts;i++){')
    s=replace(s,"  const cards=await gpus();if(!cards.length)throw Error('无法读取 GPU 状态，未启动模型');",
              """  const cards=await gpus();
  if(!Array.isArray(cards) || cards.length<required ||
      cards.some(g=>!Number.isFinite(g.usedMiB)||g.usedMiB<0) ||
      (required>1 && new Set(cards.map(g=>g.index)).size<required)){
    if(++misses>=6 || i===attempts-1)throw Error('无法读取完整的 GPU 显存状态，未启动模型');
    await sleep(500);continue;
  }
  misses=0;""")
    write(c/'switch-model.mjs',s)
    s=(c/'inference-profiles.mjs').read_text('utf8')
    s=replace(s,"  const original=inferenceProfiles().find(p=>p.id===id);", """  let original=inferenceProfiles().find(p=>p.id===id);
  if(!original && /^[a-z0-9-]{1,48}$/.test(id)){
    const file=path.join(directory,'..','legacy-profiles',id+'.json');
    if(fs.existsSync(file))original=JSON.parse(fs.readFileSync(file,'utf8'));
  }""")
    write(c/'inference-profiles.mjs',s)
    s=(c/'model-launch.mjs').read_text('utf8')
    s=between(s, "    if(!match)throw Error(", "    const tp=Number(argValue(profile.args,", """    if(!match)throw Error('模型与所选卡片的模型系列不匹配');
    if(!['fp8','nvfp4'].includes(model.format))throw Error('请选择兼容的 FP8 或 NVFP4 权重');
    const profile=resolveCard(readTemplates(),preset,{weight:model.format});
    profile.args[0]=model.path;
    profile.cacheRoot=settings.cacheRoot;
""")
    write(c/'model-launch.mjs',"""import {readTemplates} from './card-store.mjs';
import {resolveCard} from './public/card-rules.mjs';
"""+s)
    shutil.copyfile(here/'card-rules.mjs', c/'public/card-rules.mjs')
    shutil.copyfile(here/'card-store.mjs', c/'card-store.mjs')


def patch_planner(planner):
    # Independent FP8 per-client fitting is opt-in. Do not turn on NVFP4
    # view validation or change the FP8 shared-pool deployment.
    s = planner.read_text('utf8')
    s = replace(s,'count = vllm_config.scheduler_config.max_num_seqs if sm75.active(vllm_config) else 1',
        '''import os
        fit_fp8 = (
            os.getenv("SM75_FIT_FP8_PER_SEQ") == "1"
            and vllm_config.cache_config.cache_dtype in ("fp8", "fp8_e4m3")
            and vllm_config.model_config.architecture in {
                "Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration"
            }
        )
        count = vllm_config.scheduler_config.max_num_seqs if sm75.active(vllm_config) or fit_fp8 else 1''')
    compile(s,str(planner),'exec')
    write(planner,s)


def install(c,engine,planner,skip_ui):
    patch_console(c)
    if not skip_ui:
        subprocess.run([sys.executable,str(here/'patch_ui.py'),str(c)], check=True)
    subprocess.run([sys.executable,str(here/'patch_entry.py'),str(engine/'runtime-entrypoint.py')], check=True)
    patch_planner(planner)
    origins=[engine,c.parent]
    for where in origins:
        p=where/'profiles'
        if len(list(p.glob("*.json")))!=14:
            raise ValueError("Expected the 14 beta7 templates at "+str(p))
        legacy=where/'legacy-profiles'
        legacy.mkdir()
        for src in p.glob('*.json'):
            src.rename(legacy/src.name)
    for src in (engine/'legacy-profiles').glob('*.json'):
        assert (c.parent/'legacy-profiles'/src.name).read_bytes()==src.read_bytes()
    subprocess.run(['node',str(here/'generate.mjs'),str(c),str(engine)],check=True)
    for name in ('server.mjs','standalone.mjs','engine-ready.mjs','card-store.mjs','config.mjs','public/card-rules.mjs','public/app.js'):
        subprocess.run(['node','--check',str(c/name)],check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--console',type=Path,default=Path('/opt/sm75-workbench/console'))
    parser.add_argument('--engine',type=Path,default=Path('/opt/vllm-sm75'))
    parser.add_argument('--planner',type=Path,default=Path('/usr/local/lib/python3.14/dist-packages/vllm/v1/core/kv_cache_planning.py'))
    parser.add_argument('--skip-ui',action='store_true')
    opts=parser.parse_args()
    install(opts.console,opts.engine,opts.planner,opts.skip_ui)
