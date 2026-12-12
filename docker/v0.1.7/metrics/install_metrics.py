"""Install live rates and token reuse in the four-card Ultra workbench."""
from pathlib import Path
import argparse
import hashlib
import os
import subprocess

HERE = Path(__file__).resolve().parent
MARK = '/* sm75-live-metrics-v1 */'


def once(src, before, after):
    if src.count(before) != 1:
        raise ValueError(f"Unexpected source for {before[:66]!r}")
    return src.replace(before, after)


def block(src, left, right, replacement):
    start = src.index(left)
    end = src.index(right, start + len(left))
    return once(src, src[start:end], replacement)


def dashboard(src):
    src = block(src, '// Keep the head cards', 'function requestRates(', '')
    src = once(src, ",contract:'llm-speedtest-client-v1',scope:'api-server-stream'", '')
    src = once(src, 'globalThis.MonitorCore={', (HERE/'engine.js').read_text('utf8') +
               '\nglobalThis.MonitorCore={engineSnapshot,promptReuse,')
    src = once(src, 'request=requestRates(m);', 'request=engineSnapshot(history);')
    src = block(src, "set('cacheHit',num(divide(", 'const info=entries(',
                "set('cacheHit',num(promptReuse(d)?.percent??null,1));")
    src = once(src, '本地前缀命中', '输入缓存命中')
    src = src.replace('Prefill 请求速度','Prefill 速度').replace('Decode 请求速度','Decode 速度')
    src = once(src, "catch(e){lastError=true;", "catch(e){lastError=true;if(history.length)history.at(-1).gap=true;")
    return once(src, "'use strict';", "'use strict';\n" + MARK)


def summary(src):
    src = block(src, '// Gauge selection', 'export function liveSummary(', MARK+'\n')
    src = block(src, '  const fresh =', '  const hardwareFresh =',
                """  const request = metrics.engineSnapshot(rows, now, failed);
  const {fresh} = request;
""")
    src = once(src,'    cacheHit,\n    cacheSeconds: recent.length > 1 ? (last.t - base.t) / 1000 : 0,',
               """    cacheHit: request.cacheHit,
    cacheTokens: request.cacheTokens,
    cacheSeconds: request.cacheSeconds,
    gap: !!last?.gap,
    rateVersion: 1,""")
    return src


def manager(src):
    src = once(src, 'stream_options: { include_usage: true },',
               'stream_options: { include_usage: true, continuous_usage_stats: true }, '+MARK)
    # Request stats must not span a same-ID profile restart.
    src = once(src, '  const result = liveSummary(p ? telemetry.read(p.id) : [], hw, {',
               """  const started = standalone?.engine?.launch?.startedAt;
      const since = started ? Date.parse(started) : 0;
      const points = p ? telemetry.read(p.id) : [];
      const result = liveSummary(since ? points.filter(row=>row.t>=since) : points, hw, {""")
    return once(src,'return json(res, { ...result, profile: p?.name',
                'return json(res, { ...result, engineStartedAt: started || null, profile: p?.name')


def header(src):
    src = once(src, 'export function mountLiveSummary(', MARK+'\n'+
               (HERE/'client.js').read_text('utf8')+'\nexport function mountLiveSummary(')
    src = once(src,'{ profile = () => "", enabled = () => true }',
               '{ profile = () => "", enabled = () => true, inChat = () => false }')
    src = block(src,'    [\n      "prefill",','  ];\n  const compactRate', """    ["prefill", "P", "tok/s", "Prefill · 预填充"],
    ["decode", "D", "tok/s", "Decode · 生成"],
    ["kv", "KV", "%", "GPU KV 占用"],
    ["cacheHit", "命中", "%", "前缀缓存命中"],
""")
    src = once(src,'.item[data-metric=kv]{--label-width:2.5ch}',
               '.item[data-metric=kv]{--label-width:2.5ch}\\n    .item[data-metric=cacheHit]{--number-width:5ch}')
    src = once(src,'  function render(data = {}) {',"""  const rates = headerState();
  let snapshot = {}, engineStamp = null;
  function redraw() {
    const data = rates.view(snapshot, inChat());""")
    src = once(src,'      value.textContent = !Number.isFinite(data[key]) ? "—"',
               '''      value.textContent = key==="cacheHit" ? hitText(data.cacheHit)
        : !Number.isFinite(data[key]) ? "—"''')
    src = block(src,'      cell.title =\n', '      if ((key === "temperature"', """      cell.title = title;
      if (isRate && Number.isFinite(data[key]))
        cell.title += ' · '+Number(data[key].toFixed(1))+' tok/s';
      if (key==='cacheHit') {
        const count=data.cacheTokens;
        cell.title = data.chatSample ? '本次输入命中' : '近 60 秒输入命中';
        if(count) cell.title += ' · '+count.cached+' / '+count.total+' tokens';
      }
""")
    src = once(src,'  async function tick() {',"""  function render(data={}) {
    if (data.engineStartedAt && engineStamp!==data.engineStartedAt) {
      if (engineStamp!==null) rates.reset();
      engineStamp=data.engineStartedAt;
    }
    snapshot=rates.sample(data);
    redraw();
  }
  async function tick() {""")
    src = once(src,'    } else render();\n    if (!disposed', '    } else if (!active) render();\n    if (!disposed')
    src = once(src,'    controller?.abort();\n    render();\n    void tick();',
               '    controller?.abort();\n    if(!enabled())render();\n    void tick();')
    src = once(src,'  stop.refresh = refresh;',"""  stop.chat = (reading) => {
    if(disposed || !enabled())return;
    rates.update(reading);
    redraw();
  };
  stop.engine = (stamp) => {
    if (engineStamp!==null && stamp!==engineStamp) {
      rates.reset();
      snapshot={};
      redraw();
    }
    engineStamp=stamp;
  };
  stop.redraw = redraw;
  stop.refresh = refresh;""")
    return src

def conversation(src):
    src = once(src,'import { mountLiveSummary, metricLevel as gpuLevel } from "/live-summary.js";',
               'import { mountLiveSummary, metricLevel as gpuLevel, chatReading, chatCacheInfo, mergeUsage } from "/live-summary.js"; '+MARK)
    src = once(src,'  const stopLiveSummary = mountLiveSummary($("liveSummary"), {',
               '  const stopLiveSummary = mountLiveSummary($("liveSummary"), {\n    inChat: () => current === "chat",')
    src = once(src, '    current = id;\n    shell.dataset.page = id;', '    current = id;\n    stopLiveSummary.redraw();\n    shell.dataset.page = id;')
    src = once(src, '    const launch = runtime.launch;', '    const launch = runtime.launch;\n    stopLiveSummary.engine(launch?.startedAt ?? null);')
    src = once(src, '    $("chatStats").textContent = "就绪";',
               '    stopLiveSummary.chat(null);\n    $("chatStats").textContent = "就绪";')
    src = once(src, '    const requestOptions = chatRequestOptions();',
               '    const requestOptions = chatRequestOptions();\n    stopLiveSummary.chat(null);')
    src = block(src,'      if (usage) {\n        const n = usage.completion_tokens,','      } else {\n        items.push(\n          `已接收',
                """      if (usage) {
        const reading = chatReading(usage, start, first, now);
        const n = usage.completion_tokens ?? usage.output_tokens;
        items.push(
          `输入 ${usage.prompt_tokens ?? usage.input_tokens ?? "—"} / 输出 ${n ?? "—"} Token`,
          chatCacheInfo(reading)
        );
        if (Number.isFinite(reading.decode))
          items.push(`平均生成 ${reading.decode.toFixed(1)} tok/s`);
        if (requestProfile === active)
          stopLiveSummary.chat(phase === "请求失败" || phase === "已停止" ? null : reading);
""")
    src = once(src, '          if (d.usage) usage = d.usage;', '''          if (d.usage) usage = mergeUsage(usage, d.usage);''')
    src = once(src, '"生成 Token / 首个内容到结束的时间，包含思考 Token；不是引擎瞬时吞吐"', '"平均生成速度"')
    src = once(src, 'const leading = Math.max(160 * scale,', 'const leading = Math.max(316 * scale,')
    src = once(src, 'const required = leading + 96 * scale + $("liveSummary").getBoundingClientRect().width',
               '''const meters = $("liveSummary").shadowRoot?.querySelector(".bar") || $("liveSummary");
    const meterWidth = meters.getBoundingClientRect().width;
    const stacked = leading + meterWidth + controls + 4 * gap > header.clientWidth;
    header.dataset.stacked = String(stacked);
    const required = leading + 96 * scale + meterWidth''')
    src = once(src,'    const compact = required > header.clientWidth;',
               '    const compact = stacked || required > header.clientWidth;')
    src = once(src, 'await cardsUI.sync(profiles, templateData.personal, settings);',
               'await cardsUI.sync(profiles, templateData.personal, settings, catalog);')
    return src


def tabs(src):
    if hashlib.sha256(src.encode()).hexdigest() != 'b0d8b5bb11ba5a05e559896bd7b272c237ee58654fc662010148ea4b2b3bc3ea':
        raise ValueError('Unexpected DSH conversation module')
    return once(src, 'Math.max(1,Math.floor((row.clientWidth-48)/120))',
                MARK+'Math.max(row.closest("#workspaceToolbar") ? 2 : 1,Math.floor((row.clientWidth-48)/120))')


def style(src):
    return src.rstrip()+'\n'+MARK+'\n'+(HERE/'toolbar.css').read_text('utf8')


def install(console, stats, conversation_file, hot=False):
    files = {
        console/'public/live-summary.js': header,
        console/'public/app.js': conversation,
        console/'public/style.css': style,
        conversation_file: tabs,
        stats: dashboard,
    }
    if not hot:
        files.update({console/'live-summary.mjs':summary, console/'server.mjs':manager})
    updates={}
    for file, fn in files.items():
        text = file.read_text('utf8')
        if MARK not in text:
            text = fn(text)
            if MARK not in text:
                raise ValueError(file)
            updates[file] = text
        source = text.split('<script>',1)[1].split('</script>',1)[0] if file==stats else text
        if file.suffix != '.css':
            subprocess.run(['node','--check','--input-type=module'],input=source.encode(),check=True)
    for file, text in updates.items():
        temp = file.with_name(file.name+'.new-metrics')
        temp.write_bytes(text.encode())
        temp.chmod(file.stat().st_mode & 0o777)
        os.replace(temp, file)
    print('SM75 metrics files updated:', len(updates))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--console',type=Path,default=Path('/opt/sm75-workbench/console'))
    p.add_argument('--dashboard', type=Path)
    p.add_argument('--conversation',type=Path,default=Path('/opt/harness/node_modules/@deepseek-ai/dsh-client-ui-conversation/lib/client.js'))
    p.add_argument('--public-only',action='store_true')
    args=p.parse_args()
    stats=args.dashboard or args.console.parent/'vllm/entrypoints/serve/instrumentator/dashboard.html'
    install(args.console,stats,args.conversation,args.public_only)
