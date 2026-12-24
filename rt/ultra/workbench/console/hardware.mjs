// Passive GPU telemetry via nvidia-smi (ZERO Python / pynvml / CUDA context creation).
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";

const exec = promisify(execFile);

const QUERY_FIELDS = [
  "index",
  "uuid",
  "name",
  "memory.used",
  "memory.total",
  "utilization.gpu",
  "temperature.gpu",
  "power.draw",
  "pstate",
  "pci.bus_id",
  "clocks.gr",
  "clocks.mem",
  "pcie.link.gen.current",
  "pcie.link.gen.max",
  "pcie.link.width.current",
  "pcie.link.width.max",
];

function numOrNull(raw) {
  const s = String(raw ?? "").trim();
  if (!s || /^(\[?n\/a\]?|not supported|unknown|-)$/i.test(s)) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function strOrNull(raw) {
  const s = String(raw ?? "").trim();
  if (!s || /^(\[?n\/a\]?|not supported|unknown)$/i.test(s)) return null;
  return s;
}

export async function readHardware({ p2p = false, execImpl = exec } = {}) {
  const nowSec = Date.now() / 1000;
  let stdout = "";
  try {
    const r = await execImpl(
      "nvidia-smi",
      [`--query-gpu=${QUERY_FIELDS.join(",")}`, "--format=csv,noheader,nounits"],
      { timeout: 3000, maxBuffer: 1024 * 1024 },
    );
    stdout = r.stdout || "";
  } catch {
    return {
      time: nowSec,
      gpus: [],
      p2p: [],
      topology: {},
      available: false,
      unavailableReason: "无法读取 GPU，请检查容器 GPU 挂载和 NVIDIA 驱动。",
    };
  }

  const gpus = stdout
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const cols = line.split(",").map((c) => c.trim());
      if (cols.length < QUERY_FIELDS.length) return null;
      return {
        index: numOrNull(cols[0]),
        uuid: strOrNull(cols[1]),
        name: strOrNull(cols[2]),
        usedMiB: numOrNull(cols[3]),
        totalMiB: numOrNull(cols[4]),
        util: numOrNull(cols[5]),
        temp: numOrNull(cols[6]),
        power: numOrNull(cols[7]),
        pstate: strOrNull(cols[8]),
        bdf: strOrNull(cols[9]),
        coreMHz: numOrNull(cols[10]),
        memoryMHz: numOrNull(cols[11]),
        pcieGen: numOrNull(cols[12]),
        pcieMaxGen: numOrNull(cols[13]),
        pcieWidth: numOrNull(cols[14]),
        pcieMaxWidth: numOrNull(cols[15]),
        rxKBps: null,
        txKBps: null,
      };
    })
    .filter((g) => g && g.index !== null);

  const result = {
    time: nowSec,
    gpus,
    available: gpus.length > 0,
    pcieSampling: "nvidia-smi passive sample (ZERO Python/CUDA context)",
  };

  if (p2p) {
    result.p2p = [];
    result.topology = {};
    for (const [name, flags] of [
      ["matrix", ["-m"]],
      ["read", ["-p2p", "r"]],
      ["write", ["-p2p", "w"]],
      ["pcie", ["-p2p", "p"]],
    ]) {
      const cmd = ["nvidia-smi", "topo", ...flags];
      try {
        const proc = await execImpl(cmd[0], cmd.slice(1), { timeout: 3000, maxBuffer: 512 * 1024 });
        result.topology[name] = {
          command: cmd.join(" "),
          output: proc.stdout || "",
          error: proc.stderr || "",
          exitCode: 0,
        };
      } catch (err) {
        result.topology[name] = {
          command: cmd.join(" "),
          output: err?.stdout || "",
          error: err?.stderr || String(err?.message || err),
          exitCode: Number.isInteger(err?.code) ? err.code : 1,
        };
      }
    }
    const topoOk = (kind) => result.topology[kind]?.output || "";
    const parseMatrix = (text) => {
      const map = new Map();
      const rows = text.split(/\r?\n/).filter((l) => {
        const t = l.trim();
        if (!/^GPU\d+\s/.test(t)) return false;
        const cols = t.split(/\s+/);
        return !cols.every((c) => /^GPU\d+$/i.test(c));
      });
      rows.forEach((line, i) => {
        const parts = line.trim().split(/\s+/).slice(1);
        parts.forEach((val, j) => {
          if (i !== j && /^OK$/i.test(val)) map.set(`${i}:${j}`, 0);
          else if (i !== j) map.set(`${i}:${j}`, val);
        });
      });
      return map;
    };
    const rMap = parseMatrix(topoOk("read"));
    const wMap = parseMatrix(topoOk("write"));
    for (let i = 0; i < gpus.length; i++) {
      for (let j = 0; j < gpus.length; j++) {
        if (i === j) continue;
        result.p2p.push({
          source: gpus[i].index,
          target: gpus[j].index,
          read: rMap.get(`${i}:${j}`) ?? null,
          write: wMap.get(`${i}:${j}`) ?? null,
        });
      }
    }
    result.p2pMeaning = "Driver capability status: 0=OK; not a measured bandwidth or proof of engine transport";
  }

  return result;
}

if (process.argv[1] && process.argv[1] === fileURLToPath(import.meta.url)) {
  const p2p = process.argv.includes("--p2p");
  const data = await readHardware({ p2p });
  process.stdout.write(JSON.stringify(data) + "\n");
}
