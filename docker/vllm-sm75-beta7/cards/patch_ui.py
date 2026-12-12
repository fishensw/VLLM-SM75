#!/usr/bin/env python3
"""Install the four-card editor in a matching beta7 console tree."""
import shutil
import sys
from pathlib import Path


def patch_ui(console):
    public = Path(console) / "public"
    source = Path(__file__).resolve().parent
    app = public / "app.js"
    index = public / "index.html"
    css = public / "style.css"
    js = app.read_text(encoding="utf-8")
    html = index.read_text(encoding="utf-8")
    style = css.read_text(encoding="utf-8")

    def replace(text, old, new):
        if text.count(old) != 1:
            raise ValueError(f"Expected one anchor: {old!r}")
        return text.replace(old, new)

    if "import {mountCards}" not in js:
        js = "import {mountCards} from './card-ui.js';\n" + js
        js = replace(js, "  const contextEditor = bindContextEditor", """  const cardsUI = mountCards(document, {
    api, reload: load, notify: msg => { $('notice').textContent=msg; },
    canRestart: () => !abort,
    share: p => shareProfile(p, true),
    guard: async () => { if (!(await resolveDraft())) return false; closeEditor(); return true; },
    openPersonal: p => editProfile(p,true,true)
  });
  const contextEditor = bindContextEditor""")
        js = replace(js, '    await loadSettings(settings);', '''    await loadSettings(settings);
    if (!disposed && authState === "authenticated" && generation === authGeneration)
      await cardsUI.sync(profiles, templateData.personal, settings);''')
        js = replace(js, "    const launch = runtime.launch;", "    cardsUI.runtime(runtime);\n    const launch = runtime.launch;")
        js = replace(js, '      ...profiles.map((p) => {\n        const card = document.createElement("article");',
                     '      ...profiles.filter(p=>!cardsUI.isCard(p)).map((p) => {\n        const card = document.createElement("article");')
        js = replace(js, '    if (id !== current && !$("profileEditor").hidden',
                     '    if (id !== current && !cardsUI.discard()) return;\n    if (id !== current && !$("profileEditor").hidden')
        js = replace(js, '  const beforeUnload = (e) => {', '''  const beforeUnload = (e) => {
    if (cardsUI.dirty()) { e.preventDefault(); e.returnValue = ""; }''')
        js = replace(js, '  async function editProfile(p, copy = false, imported = false) {',
                     '  async function editProfile(p, copy = false, imported = false) {\n    if (!cardsUI.discard()) return;')
        js = replace(js, '      signal: AbortSignal.timeout(30000),\n    });\n    const d = await r.json();',
                     '      signal: AbortSignal.timeout(url.endsWith("/apply") ? 1800000 : 30000),\n    });\n    const d = await r.json();')
        js = js.replace("batch = 8192;", 'batch = Number(argValue("--max-num-batched-tokens")) || 4096;')
        js = js.replace('["batch", "--max-num-batched-tokens", "8192"]', '["batch", "--max-num-batched-tokens", "4096"]')
        js = js.replace('spec.method === "mtp" ? "MTP" : "普通推理"', '["mtp","qwen3_5_mtp"].includes(spec.method) ? "MTP" : "普通推理"')
        js = replace(js, '    $("comboAccel").value = spec.method || "none";',
                     '    $("comboAccel").value = spec.method === "qwen3_5_mtp" ? "mtp" : spec.method || "none";')
        js = replace(js, '      spec.method === "mtp" && tok >= 1 && tok <= 8 ? tok : 5,',
                     '      ["mtp","qwen3_5_mtp"].includes(spec.method) && tok >= 1 && tok <= 8 ? tok : /qwen3\\.8/i.test($("modelPath").value) ? 3 : 4,')
        js = js.replace('tok : spec.method === "dspark" ? 5 : 7,','tok : 7,')
        js = js.replace('selected === "dspark" ? "5" : "7";', '"7";')
        js = js.replace('(method === "dflash" ? 7 : 5)', '(external ? 7 : previous?.method === "qwen3_5_mtp" ? 3 : 4)')
        js = replace(js, '    put("--kv-cache-dtype", kvq);',
                     '    if(kvq) put("--kv-cache-dtype", kvq);')
        js = replace(js, '    $("comboKv").value = argValue("--kv-cache-dtype") || "fp8_e4m3";',
                     '''    const storedKv = argValue("--kv-cache-dtype") || "fp8_e4m3";
    if (![...$("comboKv").options].some(option=>option.value===storedKv))
      $("comboKv").add(new Option(storedKv,storedKv));
    $("comboKv").value = storedKv;''')
        js = replace(js, '      put("--speculative-config", JSON.stringify(spec));\n      put("--scheduler-cls", COMBO_SCHED);',
                     '''      if (accel === "mtp" && /qwen3\\.8/i.test(m.path)) spec.method = "qwen3_5_mtp";
      put("--speculative-config", JSON.stringify(spec));
      put("--scheduler-cls", COMBO_SCHED);''')
        js = replace(js, '    const clean = structuredClone(p);', '    const clean = structuredClone(p);\n    delete clean.cardEditor;')
    if 'id="scenarioCards"' not in html:
        html = replace(html, '<div id="profileList">','<div id="scenarioCards"></div>\n        <div id="profileList">')
        html = replace(html, '选择配置即可启动，编辑后可保存为个人模板。', '我的配置')
        html = html.replace('benchlocal-compact-labels-20261012', 'sm75-four-cards-v1')
    marker = '/* SM75 four-card editor */'
    style = style.split(marker)[0].rstrip() + '\n' + marker + '\n' + (source/'card-ui.css').read_text(encoding='utf-8')
    for f in ['card-ui.js','card-ui.css']:
        shutil.copyfile(source/f,public/f)
    for path,data in [(app,js),(index,html),(css,style)]:
        path.write_text(data,encoding="utf-8",newline="\n")


if __name__=="__main__":
    patch_ui(sys.argv[1])
