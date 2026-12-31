import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";

import { SCENARIOS, getScenarioById } from "./manifest.mjs";
import { parseSolutionSubmission } from "./service-helpers.mjs";

function ensureDir(dirPath) {
  return fs.mkdir(dirPath, { recursive: true });
}

async function writeFiles(baseDir, files) {
  for (const [relativePath, content] of Object.entries(files)) {
    const filePath = path.join(baseDir, relativePath);
    await ensureDir(path.dirname(filePath));
    await fs.writeFile(filePath, content, "utf8");
  }
}

const activeChildrenByScenario = new Map();
const activeControllersByScenario = new Map();

function registerScenarioController(scenarioId, controller) {
  const key = typeof scenarioId === "string" && scenarioId ? scenarioId : "__global__";
  let set = activeControllersByScenario.get(key);
  if (!set) {
    set = new Set();
    activeControllersByScenario.set(key, set);
  }
  set.add(controller);
}

function unregisterScenarioController(scenarioId, controller) {
  const key = typeof scenarioId === "string" && scenarioId ? scenarioId : "__global__";
  const set = activeControllersByScenario.get(key);
  if (!set) return;
  set.delete(controller);
  if (set.size === 0) activeControllersByScenario.delete(key);
}

function killChildTree(child, signal = "SIGKILL") {
  if (!child || child.exitCode !== null || child.signalCode !== null) {
    return false;
  }
  try {
    if (process.platform !== "win32" && child.pid) {
      process.kill(-child.pid, signal);
      return true;
    }
  } catch {}
  try {
    child.kill(signal);
    return true;
  } catch {
    return false;
  }
}

export function cancelScenario(scenarioId = null) {
  let killed = 0;
  let aborted = 0;
  const ctrlTargets = scenarioId
    ? [[scenarioId, activeControllersByScenario.get(scenarioId)]]
    : [...activeControllersByScenario.entries()];
  for (const [key, controllers] of ctrlTargets) {
    if (!controllers) continue;
    for (const controller of controllers) {
      if (!controller.signal.aborted) {
        controller.abort(Object.assign(new Error("Verification cancelled."), { name: "AbortError" }));
        aborted += 1;
      }
    }
    if (!scenarioId) {
      activeControllersByScenario.delete(key);
    }
  }
  const targets = scenarioId
    ? [[scenarioId, activeChildrenByScenario.get(scenarioId)]]
    : [...activeChildrenByScenario.entries()];
  for (const [key, entries] of targets) {
    if (!entries) continue;
    for (const entry of entries) {
      entry.cancelled = true;
      if (killChildTree(entry.child, "SIGKILL")) {
        killed += 1;
      }
    }
    if (!scenarioId) {
      activeChildrenByScenario.delete(key);
    }
  }
  return { ok: true, killed, aborted, scenarioId: scenarioId ?? null };
}

if (process.platform !== "win32") {
  process.on("SIGUSR2", () => {
    cancelScenario(null);
  });
}

export function runCommand(command, cwd, timeoutMs = 10000, options = {}) {
  const scenarioKey = typeof options?.scenarioId === "string" && options.scenarioId ? options.scenarioId : "__global__";
  const signal = options?.signal;
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      resolve({
        exitCode: -1,
        signal: "SIGKILL",
        cancelled: true,
        stdout: "",
        stderr: "Verification cancelled."
      });
      return;
    }

    const child = spawn(command[0], command.slice(1), {
      cwd,
      detached: process.platform !== "win32",
      env: {
        ...process.env,
        HOME: "/tmp/home",
        TMPDIR: "/tmp",
        GOCACHE: "/tmp/go-cache",
        GOMODCACHE: "/tmp/go-mod-cache",
        CGO_ENABLED: "1"
      }
    });

    const entry = { child, cancelled: false };
    let bucket = activeChildrenByScenario.get(scenarioKey);
    if (!bucket) {
      bucket = new Set();
      activeChildrenByScenario.set(scenarioKey, bucket);
    }
    bucket.add(entry);

    const cleanup = () => {
      clearTimeout(timer);
      if (signal) {
        signal.removeEventListener("abort", onAbort);
      }
      const set = activeChildrenByScenario.get(scenarioKey);
      if (set) {
        set.delete(entry);
        if (set.size === 0) {
          activeChildrenByScenario.delete(scenarioKey);
        }
      }
    };

    let stdout = "";
    let stderr = "";
    let timedOut = false;

    const onAbort = () => {
      entry.cancelled = true;
      killChildTree(child, "SIGKILL");
    };
    if (signal) {
      signal.addEventListener("abort", onAbort, { once: true });
    }

    const timer = setTimeout(() => {
      timedOut = true;
      killChildTree(child, "SIGKILL");
    }, timeoutMs);

    child.stdout.on("data", (chunk) => {
      stdout += chunk.toString();
    });

    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
    });

    child.on("error", (error) => {
      cleanup();
      reject(error);
    });

    child.on("close", (code, sig) => {
      cleanup();

      if (entry.cancelled) {
        resolve({
          exitCode: -1,
          signal: sig ?? "SIGKILL",
          cancelled: true,
          stdout,
          stderr: `${stderr}\nVerification cancelled.`
        });
        return;
      }

      if (timedOut) {
        resolve({
          exitCode: -1,
          signal: sig ?? "SIGKILL",
          stdout,
          stderr: `${stderr}\nTimed out after ${timeoutMs}ms.`
        });
        return;
      }

      resolve({
        exitCode: code ?? 0,
        signal: sig ?? null,
        stdout,
        stderr
      });
    });
  });
}

async function executeCandidate(tempRoot, scenario, variantName, candidate, options = {}) {
  const workDir = path.join(tempRoot, `${scenario.id}-${variantName}-${candidate.label.replace(/[^a-z0-9_-]+/gi, "_")}`);
  await ensureDir(workDir);
  await writeFiles(workDir, candidate.files);

  const checks = candidate.checks ?? scenario[variantName].checks;
  const checkResults = [];

  for (const check of checks) {
    if (options?.signal?.aborted) {
      checkResults.push({
        name: check.name,
        status: "failed",
        command: check.command.join(" "),
        exitCode: -1,
        stdout: "",
        stderr: "Verification cancelled.",
        error: "Verification cancelled."
      });
      return {
        label: candidate.label,
        status: "failed",
        cancelled: true,
        checks: checkResults,
        source: candidate.source ?? "generated"
      };
    }
    const result = await runCommand(check.command, workDir, check.timeoutMs, {
      scenarioId: scenario.id,
      signal: options?.signal
    });
    if (result.cancelled) {
      checkResults.push({
        name: check.name,
        status: "failed",
        command: check.command.join(" "),
        exitCode: result.exitCode,
        stdout: result.stdout,
        stderr: result.stderr,
        error: "Verification cancelled."
      });
      return {
        label: candidate.label,
        status: "failed",
        cancelled: true,
        checks: checkResults,
        source: candidate.source ?? "generated"
      };
    }

    try {
      await check.validate(result);
      checkResults.push({
        name: check.name,
        status: "passed",
        command: check.command.join(" "),
        exitCode: result.exitCode
      });
    } catch (error) {
      checkResults.push({
        name: check.name,
        status: "failed",
        command: check.command.join(" "),
        exitCode: result.exitCode,
        stdout: result.stdout,
        stderr: result.stderr,
        error: error instanceof Error ? error.message : String(error)
      });

      return {
        label: candidate.label,
        status: "failed",
        checks: checkResults,
        source: candidate.source ?? "generated"
      };
    }
  }

  return {
    label: candidate.label,
    status: "passed",
    checks: checkResults,
    source: candidate.source ?? "generated"
  };
}

export async function runCanonicalVariants({ scenarioIds, variant = "all" } = {}) {
  await Promise.all([ensureDir("/tmp/home"), ensureDir("/tmp/go-cache"), ensureDir("/tmp/go-mod-cache")]);

  const selectedScenarios =
    !scenarioIds || scenarioIds.length === 0
      ? SCENARIOS
      : scenarioIds.map((scenarioId) => {
          const scenario = getScenarioById(scenarioId);
          if (!scenario) {
            throw new Error(`Unknown scenario id: ${scenarioId}`);
          }
          return scenario;
        });

  if (!["all", "buggy", "fixed"].includes(variant)) {
    throw new Error(`Unsupported variant "${variant}". Use all, buggy, or fixed.`);
  }

  const tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), "bugfind-verify-"));
  const variantNames = variant === "all" ? ["buggy", "fixed"] : [variant];
  const results = [];

  try {
    for (const scenario of selectedScenarios) {
      const scenarioResult = {
        id: scenario.id,
        language: scenario.language,
        status: "passed",
        variants: []
      };

      for (const variantName of variantNames) {
        const candidate = {
          label: variantName,
          files: scenario[variantName].files,
          checks: scenario[variantName].checks,
          source: "canonical"
        };
        const variantResult = await executeCandidate(tempRoot, scenario, variantName, candidate);
        scenarioResult.variants.push({
          variant: variantName,
          status: variantResult.status,
          checks: variantResult.checks,
          label: variantResult.label,
          source: variantResult.source
        });

        if (variantResult.status === "failed") {
          scenarioResult.status = "failed";
        }
      }

      results.push(scenarioResult);
    }
  } finally {
    await fs.rm(tempRoot, { recursive: true, force: true });
  }

  return {
    status: results.some((result) => result.status === "failed") ? "failed" : "passed",
    scenarioCount: results.length,
    results
  };
}

export async function verifyAnswer(scenarioId, answer, options = {}) {
  await Promise.all([ensureDir("/tmp/home"), ensureDir("/tmp/go-cache"), ensureDir("/tmp/go-mod-cache")]);

  const scenario = getScenarioById(scenarioId);

  if (!scenario) {
    throw new Error(`Unknown scenario id: ${scenarioId}`);
  }

  const submission = parseSolutionSubmission(scenario, answer);

  if (submission.status !== "ok") {
    return {
      scenarioId,
      status: "fail",
      summary: submission.summary,
      candidatesTried: 0,
      results: []
    };
  }

  const { candidates } = submission;

  const tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), "bugfind-answer-"));
  const results = [];
  const controller = new AbortController();
  registerScenarioController(scenarioId, controller);
  const combinedSignal = options?.signal
    ? AbortSignal.any([options.signal, controller.signal])
    : controller.signal;

  try {
    for (const candidate of candidates) {
      if (combinedSignal.aborted) {
        return {
          scenarioId,
          status: "fail",
          cancelled: true,
          summary: "Sandbox verification cancelled.",
          candidatesTried: results.length,
          results
        };
      }
      const candidateResult = await executeCandidate(tempRoot, scenario, "fixed", candidate, {
        ...options,
        signal: combinedSignal
      });
      results.push(candidateResult);

      if (candidateResult.cancelled || combinedSignal.aborted) {
        return {
          scenarioId,
          status: "fail",
          cancelled: true,
          summary: "Sandbox verification cancelled.",
          candidatesTried: results.length,
          results
        };
      }

      if (candidateResult.status === "passed") {
        return {
          scenarioId,
          status: "pass",
          summary: `Sandbox verified a runnable fix via candidate "${candidateResult.label}".`,
          candidate: {
            label: candidateResult.label,
            source: candidateResult.source
          },
          candidatesTried: results.length,
          results
        };
      }
    }
  } finally {
    unregisterScenarioController(scenarioId, controller);
    await fs.rm(tempRoot, { recursive: true, force: true });
  }

  return {
    scenarioId,
    status: "fail",
    summary: "Sandbox executed derived candidate fixes, but none passed the canonical checks.",
    candidatesTried: results.length,
    results
  };
}
