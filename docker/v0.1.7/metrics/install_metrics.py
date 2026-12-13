"""Install live peak rates, plain integer display and 1s sampling in Ultra."""
from pathlib import Path
import argparse
import hashlib
import os
import subprocess

HERE = Path(__file__).resolve().parent
MARK = '/* sm75-live-metrics-v2 */'

LINE_CHART_JS = """function lineChart(id,points,series,dual=false,rightIndex=-1){
  const{cv,ctx,w,h}=canvas(id);
  const maxima=series.map(s=>Math.max(1,...points.map(p=>s.get(p)||0)));
  if(dual&&rightIndex<0)rightIndex=Math.min(1,series.length-1);
  const leftAxisMax=(id==='resources'||id==='specTrend')?100:Math.max(1,...series.map((s,j)=>j===rightIndex?0:maxima[j]));
  const rightAxisMax=dual?Math.max(1,...series.map((s,j)=>j===rightIndex?maxima[j]:0)):leftAxisMax;
  const fmtAxis=id==='throughput'?v=>num(Math.round(v)):short;
  // Measure the rendered font: the shared appearance bridge may enlarge canvas text.
  const labelWidth=max=>Math.max(...Array.from({length:5},(_,i)=>ctx.measureText(fmtAxis(max*i/4)).width));
  const L=Math.max(48,Math.ceil(labelWidth(leftAxisMax)+12)),R=dual?Math.max(38,Math.ceil(labelWidth(rightAxisMax)+10)):16,T=12,B=28,pw=w-L-R,ph=h-T-B;
  ctx.textAlign='right';
  for(let i=0;i<=4;i++){
    const y=T+ph-i*ph/4;
    ctx.strokeStyle=colors.grid;ctx.beginPath();ctx.moveTo(L,y);ctx.lineTo(w-R,y);ctx.stroke();
    ctx.fillStyle=colors.text;ctx.fillText(fmtAxis(leftAxisMax*i/4),L-8,y+4);
    if(dual){ctx.textAlign='left';ctx.fillText(fmtAxis(rightAxisMax*i/4),w-R+6,y+4);ctx.textAlign='right';}
  }
  if(points.length<2){empty(ctx,w,h,'等待更多采样');return;}
  const hasAny=series.some(s=>points.some(p=>{const v=s.get(p);return v!==null&&Number.isFinite(v);}));
  if(!hasAny){empty(ctx,w,h,id==='throughput'?'当前范围暂无推理吞吐':'暂无样本');return;}
  const begin=points[0].t,end=points.at(-1).t,span=Math.max(1,end-begin);
  const x=p=>L+(p.t-begin)/span*pw;
  series.forEach((s,j)=>{
    const isRight=dual&&j===rightIndex;
    const axisMax=isRight?rightAxisMax:leftAxisMax;
    const yOf=v=>T+ph-v/axisMax*ph;
    ctx.strokeStyle=s.color;ctx.lineWidth=2;ctx.beginPath();let active=false;
    for(const p of points){
      const v=s.get(p);
      if(v===null||!Number.isFinite(v)){active=false;continue;}
      const y=yOf(v);
      if(active)ctx.lineTo(x(p),y);else ctx.moveTo(x(p),y);
      active=true;
    }
    ctx.stroke();
    ctx.fillStyle=s.color;
    for(let i=0;i<points.length;i++){
      const v=s.get(points[i]);
      if(v===null||!Number.isFinite(v))continue;
      const prevOk=i>0&&s.get(points[i-1])!==null&&Number.isFinite(s.get(points[i-1]));
      const nextOk=i+1<points.length&&s.get(points[i+1])!==null&&Number.isFinite(s.get(points[i+1]));
      if(id==='throughput'||j===0||(!prevOk&&!nextOk)){
        ctx.beginPath();ctx.arc(x(points[i]),yOf(v),id==='throughput'?3:2.5,0,Math.PI*2);ctx.fill();
      }
    }
  });
  ctx.fillStyle=colors.text;ctx.textAlign='center';
  for(let i=0;i<=4;i++){
    const t=begin+(end-begin)*i/4;
    ctx.textAlign=i===0?'left':i===4?'right':'center';
    ctx.fillText(new Date(t).toLocaleTimeString('en-GB'),L+pw*i/4,h-5);
  }
  tooltip(cv,px=>{
    const target=begin+Math.max(0,Math.min(1,(px-L)/pw))*span;
    const p=points.reduce((a,b)=>Math.abs(a.t-target)<Math.abs(b.t-target)?a:b);
    return new Date(p.t).toLocaleTimeString()+'\\n'+series.map(s=>s.label+' '+num(s.get(p),id==='throughput'?0:1)+' '+s.unit).join('\\n');
  });
}
"""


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
    src = once(src, "const PREFIX='vllm:', POLL=3000, HISTORY_MS=900000;",
               "const PREFIX='vllm:', POLL=1000, HISTORY_MS=900000;")
    src = src.replace('每 3 秒采样', '每 1 秒采样')
    src = block(src, 'function throughputTrend(points){', 'function throughputAverages(points){', '')
    src = once(src, 'globalThis.MonitorCore={', (HERE/'engine.js').read_text('utf8') +
               '\nglobalThis.MonitorCore={compactMetrics,engineSnapshot,promptReuse,')
    src = block(src, 'function lineChart(id,points,series,dual=false,rightIndex=-1){',
                'function distribution(', LINE_CHART_JS)
    src = once(src, 'request=requestRates(m);', 'request=engineSnapshot(history);')
    src = once(src, "set('prefillNow',paused||lastError?'—':num(request.prefill,1));set('decodeNow',paused||lastError?'—':num(request.decode,1));",
               "set('prefillNow',paused||lastError?'—':num(request.prefill,0));set('decodeNow',paused||lastError?'—':num(request.decode,0));")
    src = block(src, "set('cacheHit',num(divide(", 'const info=entries(',
                "set('cacheHit',num(promptReuse(d)?.percent??null,1));")
    src = once(src, '本地前缀命中', '输入缓存命中')
    src = src.replace('Prefill 请求速度', 'Prefill 峰值').replace('Decode 请求速度', 'Decode 峰值')
    src = once(src, "catch(e){lastError=true;", "catch(e){lastError=true;if(history.length)history.at(-1).gap=true;")
    src = once(src, "const $=id=>document.getElementById(id),set=(id,value)=>$(id).textContent=value;",
               "const $=id=>document.getElementById(id),set=(id,value)=>{const el=$(id);if(el)el.textContent=value;};")
    src = once(src, '<span id="status" class="status wait">连接中</span>',
               '<span id="status" class="status wait">连接中</span><span id="updated" class="note"></span>')
    src = once(src, 'fetch(globalThis.SM75_HISTORY_URL,{signal:AbortSignal.timeout(5000)})',
               'fetch(globalThis.SM75_HISTORY_URL,{signal:AbortSignal.timeout(12000)})')
    return once(src, "'use strict';", "'use strict';\n" + MARK)


def telemetry(src):
    src = once(
        src,
        "const m=metrics.parsePrometheus(text);if(metrics.sum(m,'num_requests_running')===null)throw Error('engine metrics unavailable');",
        "const raw=metrics.parsePrometheus(text);if(metrics.sum(raw,'num_requests_running')===null)throw Error('engine metrics unavailable');const m=metrics.compactMetrics?metrics.compactMetrics(raw):raw;",
    )
    src = once(
        src,
        "while(rows.length>181||rows.length&&rows[0].t<t-900000)rows.shift();",
        "while(rows.length&&rows[0].t<t-900000)rows.shift();"
        "if(rows.length>240){const kept=[];let lastOld=-Infinity;"
        "for(const r of rows){if(t-r.t<=90000||r.gap||r.prefill>0||r.decode>0||r.t-lastOld>=5000){kept.push(r);if(t-r.t>90000)lastOld=r.t;}}"
        "rows.length=0;rows.push(...kept.slice(-450));}",
    )
    return MARK + '\n' + src


def summary(src):
    src = block(src, '// Gauge selection', 'export function liveSummary(', MARK+'\n')
    src = block(src, '  const fresh =', '  const hardwareFresh =',
                """  const request = metrics.engineSnapshot(rows, now, failed);
  const {fresh} = request;
""")
    src = once(src, '    cacheHit,\n    cacheSeconds: recent.length > 1 ? (last.t - base.t) / 1000 : 0,',
               """    cacheHit: request.cacheHit,
    cacheTokens: request.cacheTokens,
    cacheSeconds: request.cacheSeconds,
    gap: !!last?.gap,
    rateVersion: 2,""")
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
    src = once(src, 'return json(res, { ...result, profile: p?.name',
               'return json(res, { ...result, engineStartedAt: started || null, profile: p?.name')
    src = once(
        src,
        """        const r = await fetch(endpoint(p) + "/metrics", {
          signal: AbortSignal.timeout(2500),
        });""",
        """        const r = await fetch(endpoint(p) + "/metrics", {
          signal: AbortSignal.timeout(1500),
        });""",
    )
    return once(
        src,
        """  } finally {
    collecting = false;
  }
}, 5000);""",
        """  } finally {
    collecting = false;
  }
}, 1000);""",
    )


def header(src):
    src = once(src, 'export function mountLiveSummary(', MARK+'\n'+
               (HERE/'client.js').read_text('utf8')+'\nexport function mountLiveSummary(')
    src = once(src, '{ profile = () => "", enabled = () => true }',
               '{ profile = () => "", enabled = () => true, inChat = () => false }')
    src = once(src, '.item[data-metric=prefill]{--label-width:1em;--number-width:calc(3ch + 1em);--unit-width:0px}',
               '.item[data-metric=prefill]{--label-width:1em;--number-width:minmax(4ch,auto);--unit-width:0px}')
    src = once(src, '.item[data-metric=decode]{--label-width:1em;--number-width:calc(3ch + 1em);--unit-width:2.5em}',
               '.item[data-metric=decode]{--label-width:1em;--number-width:minmax(3ch,auto);--unit-width:2.5em}')
    src = block(src, '    [\n      "prefill",', '  ];\n  const compactRate', """    ["prefill", "P", "tok/s", "Prefill · 预填充峰值"],
    ["decode", "D", "tok/s", "Decode · 生成峰值"],
    ["kv", "KV", "%", "GPU KV 占用"],
    ["cacheHit", "命中", "%", "前缀缓存命中"],
""")
    src = once(src, '.item[data-metric=kv]{--label-width:2.5ch}',
               '.item[data-metric=kv]{--label-width:2.5ch}\\n    .item[data-metric=cacheHit]{--number-width:5ch}')
    src = once(src, '  function render(data = {}) {', """  const rates = headerState();
  let snapshot = {}, engineStamp = null;
  function redraw() {
    const data = rates.view(snapshot, inChat());""")
    src = once(src, '"GPU / 缓存与请求速度 · 每 5 秒更新"', '"GPU / 缓存与峰值速度 · 每 1 秒更新"')
    src = once(
        src,
        """      value.textContent = !Number.isFinite(data[key]) ? "—"
        : isRate && Math.abs(data[key]) >= 999.5 ? compactRate(data[key])
        : isRate || key === "temperature" || key === "power" ? String(Math.round(data[key]))""",
        """      value.textContent = key==="cacheHit" ? hitText(data.cacheHit)
        : !Number.isFinite(data[key]) ? "—"
        : isRate || key === "temperature" || key === "power" ? String(Math.round(data[key]))""",
    )
    src = block(src, '      cell.title =\n', '      if ((key === "temperature"', """      cell.title = title;
      if (isRate && Number.isFinite(data[key]))
        cell.title += ' · '+Math.round(data[key])+' tok/s';
      if (key==='cacheHit') {
        const count=data.cacheTokens;
        cell.title = data.chatSample ? '本次输入命中' : '近 60 秒输入命中';
        if(count) cell.title += ' · '+count.cached+' / '+count.total+' tokens';
      }
""")
    src = once(src, '  async function tick() {', """  function render(data={}) {
    if (data.engineStartedAt && engineStamp!==data.engineStartedAt) {
      if (engineStamp!==null) rates.reset();
      engineStamp=data.engineStartedAt;
    }
    snapshot=rates.sample(data);
    redraw();
  }
  async function tick() {""")
    src = once(src, 'const timeout = setTimeout(() => request.abort(), 4000);',
               'const timeout = setTimeout(() => request.abort(), 2000);')
    src = once(src, '    } else render();\n    if (!disposed', '    } else if (!active) render();\n    if (!disposed')
    src = once(src, 'timer = setTimeout(tick, 5000);', 'timer = setTimeout(tick, 1000);')
    src = once(src, '    controller?.abort();\n    render();\n    void tick();',
               '    controller?.abort();\n    if(!enabled())render();\n    void tick();')
    src = once(src, '  stop.refresh = refresh;', """  stop.chat = (reading) => {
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
    src = once(src, 'import { mountLiveSummary, metricLevel as gpuLevel } from "/live-summary.js";',
               'import { mountLiveSummary, metricLevel as gpuLevel, chatReading, chatCacheInfo, mergeUsage } from "/live-summary.js"; '+MARK)
    src = once(src, '  const stopLiveSummary = mountLiveSummary($("liveSummary"), {',
               '  const stopLiveSummary = mountLiveSummary($("liveSummary"), {\n    inChat: () => current === "chat",')
    src = once(src, '    current = id;\n    shell.dataset.page = id;', '    current = id;\n    stopLiveSummary.redraw();\n    shell.dataset.page = id;')
    src = once(src, '    const launch = runtime.launch;', '    const launch = runtime.launch;\n    stopLiveSummary.engine(launch?.startedAt ?? null);')
    src = once(src, '    $("chatStats").textContent = "就绪";',
               '    stopLiveSummary.chat(null);\n    $("chatStats").textContent = "就绪";')
    src = once(src, '    const requestOptions = chatRequestOptions();',
               '    const requestOptions = chatRequestOptions();\n    stopLiveSummary.chat(null);')
    src = block(src, '      if (usage) {\n        const n = usage.completion_tokens,', '      } else {\n        items.push(\n          `已接收',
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
    src = once(src, '    const compact = required > header.clientWidth;',
               '    const compact = stacked || required > header.clientWidth;')
    src = once(src, 'await cardsUI.sync(profiles, templateData.personal, settings);',
               'await cardsUI.sync(profiles, templateData.personal, settings, catalog);')
    src = once(
        src,
        """    const rate = (v) =>
      Number.isFinite(v)
        ? v >= 1024
          ? (v / 1024).toFixed(2) + " MiB/s"
          : v.toFixed(0) + " KiB/s"
        : "—";""",
        """    const rate = (v) =>
      Number.isFinite(v)
        ? v >= 1048576
          ? (v / 1048576).toFixed(2) + " GiB/s"
          : v >= 1024
            ? (v / 1024).toFixed(2) + " MiB/s"
            : v.toFixed(0) + " KiB/s"
        : "—";""",
    )
    src = once(src, '        ["RX · 进入 GPU", rate(g.rxKBps)],\n        ["TX · 离开 GPU", rate(g.txKBps)],',
               '        ["RX 进 GPU", rate(g.rxKBps)],\n        ["TX 出 GPU", rate(g.txKBps)],')
    return src


def tabs(src):
    if hashlib.sha256(src.encode()).hexdigest() != 'b0d8b5bb11ba5a05e559896bd7b272c237ee58654fc662010148ea4b2b3bc3ea':
        raise ValueError('Unexpected DSH conversation module')
    return once(src, 'Math.max(1,Math.floor((row.clientWidth-48)/120))',
                MARK+'Math.max(row.closest("#workspaceToolbar") ? 2 : 1,Math.floor((row.clientWidth-48)/120))')


def style(src):
    card_css = HERE.parent / 'cards/card-ui.css'
    if card_css.is_file():
        marker = '/* SM75 four-card editor */'
        if src.count(marker) != 1:
            raise ValueError('Unexpected card stylesheet')
        src = src.split(marker, 1)[0] + marker + '\n' + card_css.read_text('utf8')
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
        files.update({
            console/'live-summary.mjs': summary,
            console/'telemetry.mjs': telemetry,
            console/'server.mjs': manager,
        })
    updates = {}
    for file, fn in files.items():
        text = file.read_text('utf8')
        if MARK not in text:
            text = fn(text)
            if MARK not in text:
                raise ValueError(file)
            updates[file] = text
        source = text.split('<script>', 1)[1].split('</script>', 1)[0] if file == stats else text
        if file.suffix != '.css':
            subprocess.run(['node', '--check', '--input-type=module'], input=source.encode(), check=True)
    for file, text in updates.items():
        temp = file.with_name(file.name+'.new-metrics')
        temp.write_bytes(text.encode())
        temp.chmod(file.stat().st_mode & 0o777)
        os.replace(temp, file)
    print('SM75 metrics files updated:', len(updates))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--console', type=Path, default=Path('/opt/sm75-workbench/console'))
    p.add_argument('--dashboard', type=Path)
    p.add_argument('--conversation', type=Path, default=Path('/opt/harness/node_modules/@deepseek-ai/dsh-client-ui-conversation/lib/client.js'))
    p.add_argument('--public-only', action='store_true')
    args = p.parse_args()
    stats = args.dashboard or args.console.parent/'vllm/entrypoints/serve/instrumentator/dashboard.html'
    install(args.console, stats, args.conversation, args.public_only)
