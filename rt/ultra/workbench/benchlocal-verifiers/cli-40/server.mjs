import http from "node:http";

import { runScenario, verifyCanonical, verifyMultiRoundReplay, verifyOneShotSubmission } from "./core.mjs";
import { DEFAULT_PORT, VERIFIER_SERVICE_NAME } from "./manifest.mjs";

let workspaceQueue = Promise.resolve();
const activeScenarioControllers = new Map();

function registerCliScenario(scenarioId, controller) {
  const key = typeof scenarioId === "string" && scenarioId ? scenarioId : "__global__";
  let set = activeScenarioControllers.get(key);
  if (!set) {
    set = new Set();
    activeScenarioControllers.set(key, set);
  }
  set.add(controller);
}

function unregisterCliScenario(scenarioId, controller) {
  const key = typeof scenarioId === "string" && scenarioId ? scenarioId : "__global__";
  const set = activeScenarioControllers.get(key);
  if (!set) return;
  set.delete(controller);
  if (set.size === 0) activeScenarioControllers.delete(key);
}

function cancelActiveCliScenario(scenarioId = null) {
  let cancelled = 0;
  const targets = scenarioId
    ? [[scenarioId, activeScenarioControllers.get(scenarioId)]]
    : [...activeScenarioControllers.entries()];
  for (const [key, controllers] of targets) {
    if (!controllers) continue;
    for (const controller of controllers) {
      if (!controller.signal.aborted) {
        controller.abort(Object.assign(new Error("CLI-40 scenario cancelled."), { name: "AbortError" }));
        cancelled += 1;
      }
    }
    if (!scenarioId) {
      activeScenarioControllers.delete(key);
    }
  }
  return { ok: true, cancelled, scenarioId: scenarioId ?? null };
}

if (process.platform !== "win32") {
  process.on("SIGUSR2", () => {
    cancelActiveCliScenario(null);
  });
}

function sendJson(response, statusCode, payload) {
  response.writeHead(statusCode, {
    "Content-Type": "application/json; charset=utf-8"
  });
  response.end(JSON.stringify(payload));
}

async function withWorkspaceLock(operation) {
  const run = workspaceQueue.catch(() => {}).then(operation);
  workspaceQueue = run.catch(() => {});
  return await run;
}

function readJson(request) {
  return new Promise((resolve, reject) => {
    let body = "";

    request.on("data", (chunk) => {
      body += chunk.toString();
    });

    request.on("end", () => {
      if (!body) {
        resolve({});
        return;
      }

      try {
        resolve(JSON.parse(body));
      } catch (error) {
        reject(error);
      }
    });

    request.on("error", reject);
  });
}

const server = http.createServer(async (request, response) => {
  try {
    if (request.method === "GET" && request.url === "/health") {
      sendJson(response, 200, {
        ok: true,
        service: VERIFIER_SERVICE_NAME,
        port: DEFAULT_PORT
      });
      return;
    }

    if (request.method === "POST" && request.url === "/cancel") {
      const payload = await readJson(request);
      const scenarioId = typeof payload.scenarioId === "string" && payload.scenarioId.trim()
        ? payload.scenarioId.trim()
        : null;
      sendJson(response, 200, cancelActiveCliScenario(scenarioId));
      return;
    }

    if (request.method === "POST" && request.url === "/run-scenario") {
      const payload = await readJson(request);
      if (typeof payload.scenarioId !== "string" || !payload.model || typeof payload.model !== "object") {
        sendJson(response, 400, { error: "Expected JSON payload with scenarioId and model." });
        return;
      }

      const controller = new AbortController();
      registerCliScenario(payload.scenarioId, controller);
      try {
        const result = await withWorkspaceLock(() => {
          if (controller.signal.aborted) {
            throw controller.signal.reason || Object.assign(new Error("CLI-40 scenario cancelled."), { name: "AbortError" });
          }
          return runScenario({
            scenarioId: payload.scenarioId,
            runId: typeof payload.runId === "string" && payload.runId ? payload.runId : "adhoc",
            model: payload.model,
            generation: payload.generation && typeof payload.generation === "object" ? payload.generation : {},
            signal: controller.signal
          });
        });
        sendJson(response, 200, result);
      } finally {
        unregisterCliScenario(payload.scenarioId, controller);
      }
      return;
    }

    if (request.method === "POST" && request.url === "/verify-canonical") {
      const payload = await readJson(request);
      if (typeof payload.scenarioId !== "string") {
        sendJson(response, 400, { error: "Expected JSON payload with scenarioId." });
        return;
      }
      sendJson(response, 200, await withWorkspaceLock(() => verifyCanonical(payload.scenarioId)));
      return;
    }

    if (request.method === "POST" && request.url === "/verify-oneshot") {
      const payload = await readJson(request);
      if (typeof payload.scenarioId !== "string" || typeof payload.solution !== "string") {
        sendJson(response, 400, { error: "Expected JSON payload with scenarioId and solution." });
        return;
      }
      sendJson(response, 200, await withWorkspaceLock(() => verifyOneShotSubmission(payload.scenarioId, payload.solution)));
      return;
    }

    if (request.method === "POST" && request.url === "/verify-multiround") {
      const payload = await readJson(request);
      if (typeof payload.scenarioId !== "string" || !Array.isArray(payload.commands)) {
        sendJson(response, 400, { error: "Expected JSON payload with scenarioId and commands array." });
        return;
      }
      sendJson(response, 200, await withWorkspaceLock(() => verifyMultiRoundReplay(payload.scenarioId, payload.commands)));
      return;
    }

    sendJson(response, 404, { error: "Not found." });
  } catch (error) {
    sendJson(response, 500, {
      error: error instanceof Error ? error.message : "Unknown verifier error."
    });
  }
});

server.listen(DEFAULT_PORT, "127.0.0.1", () => {
  console.log(`CLI-40 verifier listening on http://0.0.0.0:${DEFAULT_PORT}`);
});
