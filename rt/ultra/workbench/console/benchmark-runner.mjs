// Pure Node.js llm-speedtest runner targeting OpenAI-compatible /v1/chat/completions.
// ZERO Python / httpx / torch / vllm dependency.
import fs from "node:fs";
import http from "node:http";
import https from "node:https";
import path from "node:path";

function streamHttpPost(urlStr, headers, bodyStr, signal) {
  return new Promise((resolve, reject) => {
    const u = new URL(urlStr);
    const transport = u.protocol === "https:" ? https : http;
    const payload = Buffer.from(bodyStr, "utf8");
    const reqHeaders = { ...headers, "Content-Length": String(payload.length) };
    let settled = false;
    const onAbort = () => {
      const err = signal.reason instanceof Error
        ? signal.reason
        : Object.assign(new Error("timeout"), { name: "AbortError" });
      req.destroy(err);
      if (!settled) {
        settled = true;
        reject(err);
      }
    };
    const req = transport.request(
      {
        protocol: u.protocol,
        hostname: u.hostname,
        port: u.port || (u.protocol === "https:" ? 443 : 80),
        path: u.pathname + u.search,
        method: "POST",
        headers: reqHeaders,
        timeout: 0,
      },
      (res) => {
        if (settled) return;
        settled = true;
        res.on("close", () => {
          if (signal) signal.removeEventListener("abort", onAbort);
        });
        const status = res.statusCode || 0;
        resolve({
          ok: status >= 200 && status < 300,
          status,
          body: res,
          text: () =>
            new Promise((ok, fail) => {
              const chunks = [];
              res.on("data", (c) => chunks.push(c));
              res.on("end", () => ok(Buffer.concat(chunks).toString("utf8")));
              res.on("error", fail);
            }),
        });
      },
    );
    if (signal) {
      if (signal.aborted) {
        onAbort();
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });
    }
    req.on("error", (err) => {
      if (signal) signal.removeEventListener("abort", onAbort);
      if (!settled) {
        settled = true;
        reject(err);
      }
    });
    req.write(payload);
    req.end();
  });
}

const SEED_WORDS = [
  "system", "memory", "kernel", "cache", "tensor", "matrix", "stream", "buffer",
  "token", "router", "graph", "layer", "block", "queue", "batch", "clock",
  "power", "state", "delta", "scale", "index", "frame", "slice", "chunk",
  "alpha", "sigma", "omega", "prime", "value", "entry", "table", "model",
];

function buildPrompt(targetTokens, seed) {
  const words = [];
  let s = (Number(seed) >>> 0) || 1;
  const count = Math.max(8, Math.round(targetTokens));
  for (let i = 0; i < count; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    words.push(SEED_WORDS[s % SEED_WORDS.length]);
  }
  return `Summarize the technical sequence briefly and continue numbering from 1:\n${words.join(" ")}`;
}

async function runSingleRequest({ url, apiKey, model, promptLen, maxTokens, timeoutMs, thinking, seed }) {
  const startedNs = process.hrtime.bigint();
  const msSince = (baseNs) => Number(process.hrtime.bigint() - baseNs) / 1e6;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(new Error("timeout")), timeoutMs);

  let firstTokenMs = null;
  let completionTokens = 0;
  let promptTokens = promptLen;
  let streamedChars = 0;
  let finishReason = null;

  try {
    const res = await streamHttpPost(
      url,
      {
        "Content-Type": "application/json",
        ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
      },
      JSON.stringify({
        model,
        messages: [{ role: "user", content: buildPrompt(promptLen, seed) }],
        max_tokens: maxTokens,
        temperature: 0,
        stream: true,
        stream_options: { include_usage: true },
        chat_template_kwargs: { enable_thinking: Boolean(thinking) },
      }),
      controller.signal,
    );
    if (!res.ok) {
      const errText = await res.text().catch(() => "");
      return {
        success: false,
        prompt_length: promptLen,
        error: `HTTP ${res.status}: ${errText.slice(0, 300)}`,
      };
    }

    const decoder = new TextDecoder();
    let carry = "";
    for await (const chunk of res.body) {
      carry += decoder.decode(chunk, { stream: true });
      let idx;
      while ((idx = carry.indexOf("\n")) >= 0) {
        const line = carry.slice(0, idx).trim();
        carry = carry.slice(idx + 1);
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === "[DONE]") continue;
        let data;
        try {
          data = JSON.parse(payload);
        } catch {
          continue;
        }
        const delta = data?.choices?.[0]?.delta;
        const piece = `${delta?.content || ""}${delta?.reasoning_content || ""}`;
        if (piece.length > 0) {
          if (firstTokenMs === null) firstTokenMs = msSince(startedNs);
          streamedChars += piece.length;
        }
        if (data?.choices?.[0]?.finish_reason) {
          finishReason = data.choices[0].finish_reason;
        }
        if (data?.usage) {
          if (Number.isFinite(data.usage.prompt_tokens)) promptTokens = data.usage.prompt_tokens;
          if (Number.isFinite(data.usage.completion_tokens)) completionTokens = data.usage.completion_tokens;
        }
      }
    }

    const totalMs = msSince(startedNs);
    const ttftMs = firstTokenMs ?? totalMs;
    const decodeMs = Math.max(0.001, totalMs - ttftMs);
    if (!completionTokens && streamedChars > 0) {
      completionTokens = Math.max(1, Math.round(streamedChars / 4));
    }
    const prefillSpeed = ttftMs > 0 ? promptTokens / (ttftMs / 1000) : 0;
    const outputSpeed = completionTokens > 0 ? completionTokens / (decodeMs / 1000) : 0;
    return {
      success: true,
      prompt_length: promptLen,
      prompt_tokens: promptTokens,
      completion_tokens: completionTokens,
      ttft_ms: ttftMs,
      total_time_ms: totalMs,
      prefill_speed: prefillSpeed,
      output_speed: outputSpeed,
      finish_reason: finishReason || "stop",
    };
  } catch (err) {
    return {
      success: false,
      prompt_length: promptLen,
      error: String(err?.message || err),
    };
  } finally {
    clearTimeout(timer);
  }
}

async function main() {
  const cfgPath = process.argv[2] && fs.existsSync(process.argv[2]) && fs.statSync(process.argv[2]).isFile()
    ? process.argv[2]
    : process.argv[3];
  if (!cfgPath) {
    throw new Error("usage: node benchmark-runner.mjs [extensionDir] <config.json>");
  }
  const cfg = JSON.parse(fs.readFileSync(cfgPath, "utf8"));
  const apiKey = process.env.SM75_BENCH_KEY || "";
  const timeoutMs = (Number(cfg.timeout) || 300) * 1000;
  const rows = [];
  let warmup = null;

  if (cfg.warmup !== false) {
    warmup = await runSingleRequest({
      url: cfg.url,
      apiKey,
      model: cfg.model,
      promptLen: 32,
      maxTokens: 16,
      timeoutMs,
      thinking: Boolean(cfg.thinking),
      seed: Date.now(),
    });
    if (!warmup.success) {
      throw new Error(`预热失败: ${warmup.error}`);
    }
  }

  const total = cfg.lengths.length * cfg.repeats * cfg.concurrency;
  for (const length of cfg.lengths) {
    for (let repeat = 0; repeat < cfg.repeats; repeat++) {
      const groupStart = process.hrtime.bigint();
      const batch = await Promise.all(
        Array.from({ length: cfg.concurrency }, (_, i) =>
          runSingleRequest({
            url: cfg.url,
            apiKey,
            model: cfg.model,
            promptLen: length,
            maxTokens: cfg.output,
            timeoutMs,
            thinking: Boolean(cfg.thinking),
            seed: Date.now() + repeat * 1009 + i,
          }),
        ),
      );
      const elapsedSec = Number(process.hrtime.bigint() - groupStart) / 1e9;
      for (const row of batch) {
        rows.push({
          ...row,
          repeat: repeat + 1,
          group_seconds: elapsedSec,
          concurrency: cfg.concurrency,
        });
      }
      const outPath = `${cfgPath}.results.json`;
      const tmpPath = `${cfgPath}.results.tmp`;
      fs.writeFileSync(
        tmpPath,
        JSON.stringify({ rows, warmup, updated: Date.now() / 1000 }),
        { mode: 0o600 },
      );
      fs.renameSync(tmpPath, outPath);
      process.stdout.write(
        "SM75_PROGRESS " + JSON.stringify({ completed: rows.length, total }) + "\n",
      );
    }
  }

  if (rows.some((r) => !r.success)) {
    process.exitCode = 2;
  }
}

main().catch((err) => {
  console.error(err?.message || err);
  process.exit(1);
});
