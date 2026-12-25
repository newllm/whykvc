#!/usr/bin/env node
/*
 * whykvc headless smoke test — zero npm dependencies.
 *
 * Launches a local Chrome with the DevTools protocol, opens web/index.html via
 * file://, walks the hash routes below at three viewports, and asserts:
 *   - exactly one `section.view.active`
 *   - `body[data-view]` matches the route's first segment
 *   - no Runtime.exceptionThrown / Log error / console.error
 *   - no horizontal page overflow (scrollWidth <= innerWidth + 1)
 *
 * Requires Node 22+ (global fetch + WebSocket).
 *
 * Usage:
 *   node web/tools/smoke.mjs
 *   CHROME_PATH="/path/to/chrome" node web/tools/smoke.mjs
 */

import { checkStudy, checkAlgorithms } from "./study.mjs";
import { checkLearning } from "./learning.mjs";
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { pathToFileURL, fileURLToPath } from "node:url";

const PORT = 9333;
const HOST = "127.0.0.1";
const SETTLE_MS = 350;
const ROUTE_TIMEOUT_MS = 8000;
const PAGE_LOAD_TIMEOUT_MS = 20000;
const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const PAGE_URL = pathToFileURL(path.join(REPO_ROOT, "web", "index.html")).href;

const ROUTES = [
  "#think",
  "#kv",
  "#kv/3",
  "#kv/reflect",
  "#prefix/11",
  "#paged/2",
  "#lmcache",
  "#lmcache/6",
  "#lmcache/reflect",
  "#mooncake",
  "#mooncake/7",
  "#mooncake/reflect",
  "#hicache",
  "#hicache/3",
  "#hicache/5",
  "#hicache/reflect",
  "#kveval",
  "#kveval/5",
  "#kveval/9",
  "#kveval/reflect",
  "#gpu",
  "#gpu/6",
  "#npu",
  "#cuda",
  "#ecn",
  "#transformer",
  "#anatomy",
  "#train",
  "#engine",
  "#engine/4",
  "#engine/6",
  "#engine/10",
  "#vllm",
  "#vllm/4",
  "#vllm/reflect",
  "#sglang",
  "#sglang/4",
  "#sglang/reflect",
  "#llamacpp",
  "#llamacpp/4",
  "#llamacpp/reflect",
  "#net",
  "#nccl",
  "#opt",
  "#eval",
  "#eval/9",
  "#calc",
  "#calc?presetId=deepseek-v4.1-flash-1017",
  "#glossary",
  "#math",
  "#math/rope",
  "#feedback",
  ...JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "web/tools/chapters.json"), "utf8"))
    .filter(g => g.id === "professional").flatMap(g => g.chapters.map(ch => "#" + ch.view + "/3")),
];

const VIEWPORTS = [
  { name: "390x844", width: 390, height: 844 },
  { name: "1440x900", width: 1440, height: 900 },
  { name: "760x900", width: 760, height: 900 },
];

const CHROME_CANDIDATES = [
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/Applications/Chromium.app/Contents/MacOS/Chromium",
  "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
  path.join(os.homedir(), "Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
  "/usr/bin/google-chrome",
  "/usr/bin/google-chrome-stable",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
  "/snap/bin/chromium",
  "/opt/google/chrome/chrome",
  "/opt/google/chrome-beta/chrome",
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
];

const PATH_BINARIES = [
  "google-chrome",
  "google-chrome-stable",
  "chromium",
  "chromium-browser",
  "chrome",
];

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function log(message) {
  process.stdout.write(message + "\n");
}

function fail(message) {
  process.stderr.write(message + "\n");
}

function isExecutable(file) {
  try {
    if (!fs.statSync(file).isFile()) return false;
    if (process.platform !== "win32") fs.accessSync(file, fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

function which(bin) {
  const dirs = (process.env.PATH || "").split(path.delimiter);
  for (const dir of dirs) {
    if (!dir) continue;
    const candidate = path.join(dir, bin);
    if (isExecutable(candidate)) return candidate;
  }
  return null;
}

function findChrome() {
  const fromEnv = process.env.CHROME_PATH;
  if (fromEnv) {
    if (!isExecutable(fromEnv)) {
      throw new Error(
        `CHROME_PATH is set but is not an executable Chrome binary: ${fromEnv}`,
      );
    }
    return fromEnv;
  }
  for (const candidate of CHROME_CANDIDATES) {
    if (isExecutable(candidate)) return candidate;
  }
  for (const bin of PATH_BINARIES) {
    const found = which(bin);
    if (found) return found;
  }
  throw new Error(
    "Could not find Chrome. Set CHROME_PATH to a Chrome/Chromium executable, " +
      "or install one of: " + PATH_BINARIES.join(", "),
  );
}

function assertPortFree(port) {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.once("error", (error) => {
      if (error.code === "EADDRINUSE") {
        reject(
          new Error(
            `Port ${port} is already in use; the smoke test needs it for Chrome's ` +
              "DevTools endpoint. Stop the other process or free the port.",
          ),
        );
      } else {
        reject(error);
      }
    });
    server.once("listening", () => {
      server.close(() => resolve());
    });
    server.listen(port, HOST);
  });
}

function normalizeWsUrl(raw) {
  const url = new URL(raw);
  if (url.hostname === "localhost" || url.hostname === "::1" || url.hostname === "[::1]") {
    url.hostname = HOST;
  }
  return url.href;
}

async function fetchJson(url, timeoutMs = 1500) {
  const response = await fetch(url, { signal: AbortSignal.timeout(timeoutMs) });
  if (!response.ok) throw new Error(`HTTP ${response.status} from ${url}`);
  return response.json();
}

class CDP {
  constructor(socket) {
    this.socket = socket;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
    this.closed = false;

    socket.addEventListener("message", (event) => {
      let message;
      try {
        message = JSON.parse(String(event.data));
      } catch {
        return;
      }
      if (typeof message.id === "number") {
        const pending = this.pending.get(message.id);
        if (!pending) return;
        this.pending.delete(message.id);
        if (message.error) {
          pending.reject(
            new Error(`${pending.method}: ${message.error.message || JSON.stringify(message.error)}`),
          );
        } else {
          pending.resolve(message.result || {});
        }
        return;
      }
      if (typeof message.method !== "string") return;
      const listeners = this.listeners.get(message.method);
      if (!listeners) return;
      for (const listener of Array.from(listeners)) {
        try {
          listener(message.params || {});
        } catch (error) {
          fail(`  (CDP listener for ${message.method} threw: ${error.message})`);
        }
      }
    });

    const rejectAll = (reason) => {
      this.closed = true;
      for (const pending of this.pending.values()) {
        pending.reject(new Error(reason));
      }
      this.pending.clear();
    };
    socket.addEventListener("close", () => rejectAll("DevTools WebSocket closed"));
    socket.addEventListener("error", () => rejectAll("DevTools WebSocket error"));
  }

  on(method, listener) {
    if (!this.listeners.has(method)) this.listeners.set(method, new Set());
    const listeners = this.listeners.get(method);
    listeners.add(listener);
    return () => listeners.delete(listener);
  }

  send(method, params = {}) {
    if (this.closed) return Promise.reject(new Error(`Cannot send ${method}: CDP socket is closed`));
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, method });
      try {
        this.socket.send(JSON.stringify({ id, method, params }));
      } catch (error) {
        this.pending.delete(id);
        reject(error);
      }
    });
  }

  close() {
    try {
      this.socket.close();
    } catch {
      /* already closed */
    }
  }
}

async function connectCdp(wsUrl, timeoutMs = 10000) {
  const socket = new WebSocket(normalizeWsUrl(wsUrl));
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      socket.close();
      reject(new Error(`Timed out connecting to DevTools WebSocket: ${wsUrl}`));
    }, timeoutMs);
    socket.addEventListener(
      "open",
      () => {
        clearTimeout(timer);
        resolve();
      },
      { once: true },
    );
    socket.addEventListener(
      "error",
      () => {
        clearTimeout(timer);
        reject(new Error(`Failed to connect to DevTools WebSocket: ${wsUrl}`));
      },
      { once: true },
    );
  });
  return new CDP(socket);
}

function withTimeout(promise, timeoutMs, message) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(message)), timeoutMs);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

async function launchChrome(chromePath, userDataDir) {
  const args = [
    "--headless=new",
    "--no-sandbox",
    "--disable-gpu",
    "--disable-dev-shm-usage",
    "--remote-debugging-port=" + PORT,
    "--remote-debugging-address=" + HOST,
    "--user-data-dir=" + userDataDir,
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    "--disable-background-networking",
    "--disable-backgrounding-occluded-windows",
    "--disable-component-update",
    "--disable-sync",
    "--mute-audio",
    "--hide-crash-restore-bubble",
    "--window-size=" + VIEWPORTS[0].width + "," + VIEWPORTS[0].height,
    "about:blank",
  ];

  const child = spawn(chromePath, args, { stdio: ["ignore", "ignore", "pipe"] });
  const state = { child, stderr: "", exit: null, spawnError: null };

  state.done = new Promise((resolve) => {
    child.once("error", (error) => {
      state.spawnError = error;
      resolve(false);
    });
    child.once("exit", (code, signal) => {
      state.exit = { code, signal };
      resolve(true);
    });
  });

  child.stderr.setEncoding("utf8");
  child.stderr.on("data", (chunk) => {
    state.stderr = (state.stderr + chunk).slice(-24000);
  });

  return state;
}

function chromeDiagnostics(state) {
  const lines = [];
  if (state.exit) {
    lines.push(`Chrome exited (code=${state.exit.code}, signal=${state.exit.signal}).`);
  }
  if (state.spawnError) lines.push(`Chrome spawn error: ${state.spawnError.message}`);
  const tail = state.stderr.trim();
  if (tail) {
    lines.push("Chrome stderr (tail):", tail.split("\n").slice(-20).join("\n"));
  }
  return lines.join("\n");
}

async function waitForDevTools(state, deadline) {
  while (Date.now() < deadline) {
    if (state.spawnError) {
      throw new Error(`Failed to launch Chrome: ${state.spawnError.message}\n${chromeDiagnostics(state)}`);
    }
    if (state.exit) {
      throw new Error(`Chrome exited before DevTools was ready.\n${chromeDiagnostics(state)}`);
    }
    try {
      return await fetchJson(`http://${HOST}:${PORT}/json/version`);
    } catch {
      /* Chrome is still starting. */
    }
    await sleep(120);
  }
  throw new Error(
    `Timed out waiting for Chrome's DevTools endpoint at http://${HOST}:${PORT}/json/version.\n` +
      chromeDiagnostics(state),
  );
}

async function waitForPageTarget(state, deadline) {
  while (Date.now() < deadline) {
    if (state.exit) {
      throw new Error(`Chrome exited before a page target existed.\n${chromeDiagnostics(state)}`);
    }
    try {
      const targets = await fetchJson(`http://${HOST}:${PORT}/json/list`);
      const page = targets.find(
        (target) => target.type === "page" && target.webSocketDebuggerUrl,
      );
      if (page) return page;
    } catch {
      /* Retry until the deadline. */
    }
    await sleep(120);
  }
  throw new Error(
    `Timed out waiting for a Chrome page target.\n${chromeDiagnostics(state)}`,
  );
}

function formatException(details) {
  const description =
    details?.exception?.description ||
    details?.exception?.value ||
    details?.text ||
    "Unknown exception";
  const location = details?.url
    ? `${details.url}:${(details.lineNumber ?? 0) + 1}:${(details.columnNumber ?? 0) + 1}`
    : "";
  return { text: String(description), detail: location };
}

function formatConsoleArgs(params) {
  return (params.args || [])
    .map((arg) => {
      if (arg.type === "string") return arg.value;
      if (Object.prototype.hasOwnProperty.call(arg, "value")) return String(arg.value);
      return arg.description || `<${arg.type}>`;
    })
    .join(" ");
}

function createErrorCollector() {
  return {
    errors: [],
    reset() {
      this.errors = [];
    },
    push(entry) {
      this.errors.push(entry);
    },
  };
}

function dedupeErrors(errors) {
  const seen = new Set();
  return errors.filter((error) => {
    const key = `${error.source}|${error.text}|${error.detail}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function short(value, max = 300) {
  const text = String(value).replace(/\s+/g, " ").trim();
  return text.length > max ? text.slice(0, max - 1) + "…" : text;
}

function printErrors(errors) {
  const unique = dedupeErrors(errors);
  for (const error of unique.slice(0, 8)) {
    const where = error.detail ? ` (${short(error.detail, 160)})` : "";
    fail(`    [${error.source}] ${short(error.text, 500)}${where}`);
  }
  if (unique.length > 8) fail(`    … ${unique.length - 8} more console error(s)`);
}

async function evaluate(cdp, expression, timeoutMs = 15000) {
  const response = await withTimeout(
    cdp.send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
      userGesture: false,
    }),
    timeoutMs,
    `Runtime.evaluate timed out after ${timeoutMs}ms`,
  );
  if (response.exceptionDetails) {
    const exception = formatException(response.exceptionDetails);
    throw new Error(`Page evaluation failed: ${exception.text}${exception.detail ? ` (${exception.detail})` : ""}`);
  }
  return response.result?.value;
}

/** Evaluate after the page has finished navigating, retrying destroyed contexts. */
async function evaluateWhenReady(cdp, expression, timeoutMs = PAGE_LOAD_TIMEOUT_MS) {
  const deadline = Date.now() + timeoutMs;
  let lastError = null;
  while (Date.now() < deadline) {
    try {
      return await evaluate(cdp, expression, Math.max(1000, deadline - Date.now()));
    } catch (error) {
      lastError = error;
      await sleep(100);
    }
  }
  throw new Error(`Page did not become evaluable within ${timeoutMs}ms: ${lastError?.message || "unknown error"}`);
}

function waitForEvent(cdp, method, timeoutMs) {
  let cancel = () => {};
  const promise = new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      off();
      reject(new Error(`Timed out waiting for ${method} after ${timeoutMs}ms`));
    }, timeoutMs);
    const off = cdp.on(method, (params) => {
      clearTimeout(timer);
      off();
      resolve(params);
    });
    cancel = () => {
      clearTimeout(timer);
      off();
    };
  });
  return { promise, cancel };
}

async function enableDomains(cdp) {
  await Promise.all([
    cdp.send("Page.enable"),
    cdp.send("Runtime.enable"),
    cdp.send("Log.enable"),
  ]);
}

function installErrorListeners(cdp, collector) {
  cdp.on("Runtime.exceptionThrown", (params) => {
    const exception = formatException(params.exceptionDetails);
    collector.push({ source: "exception", text: exception.text, detail: exception.detail });
  });
  cdp.on("Log.entryAdded", (params) => {
    const entry = params.entry || {};
    if (entry.level !== "error") return;
    collector.push({
      source: "log:" + (entry.source || "unknown"),
      text: entry.text || "(empty log message)",
      detail: entry.url || "",
    });
  });
  cdp.on("Runtime.consoleAPICalled", (params) => {
    if (params.type !== "error") return;
    collector.push({
      source: "console.error",
      text: formatConsoleArgs(params),
      detail: (params.stackTrace?.callFrames || [])
        .slice(0, 1)
        .map((frame) => `${frame.url || ""}:${(frame.lineNumber ?? 0) + 1}`)
        .join(""),
    });
  });
}

async function loadPage(cdp, collector, viewport) {
  collector.reset();
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: viewport.width,
    height: viewport.height,
    deviceScaleFactor: 1,
    mobile: false,
    screenWidth: viewport.width,
    screenHeight: viewport.height,
  });
  const loaded = waitForEvent(cdp, "Page.loadEventFired", PAGE_LOAD_TIMEOUT_MS);
  try {
    const navigation = await cdp.send("Page.navigate", { url: PAGE_URL });
    if (navigation.errorText) {
      throw new Error(`Page.navigate failed: ${navigation.errorText}`);
    }
    await loaded.promise;
  } catch (error) {
    loaded.cancel();
    throw error;
  }

  return evaluateWhenReady(
    cdp,
    `(async () => {
      const deadline = performance.now() + ${PAGE_LOAD_TIMEOUT_MS - 2000};
      while (document.readyState !== "complete" || !document.body) {
        if (performance.now() > deadline) {
          return { ok: false, readyState: document.readyState };
        }
        await new Promise((resolve) => setTimeout(resolve, 25));
      }
      await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      await new Promise((resolve) => setTimeout(resolve, ${SETTLE_MS}));
      const active = document.querySelectorAll("section.view.active");
      return {
        ok: true,
        loadMs: performance.getEntriesByType("navigation")[0].loadEventEnd,
        view: document.body.dataset.view || null,
        hash: location.hash,
        activeCount: active.length,
        activeIds: Array.from(active).map((section) => section.id),
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
        readyState: document.readyState,
      };
    })()`,
  );
}

async function runRoute(cdp, route, viewport) {
  const expectedView = expectedViewFor(route);
  const expression = `(async () => {
    const start = performance.now();
    const targetHash = ${JSON.stringify(route)};
    const expectedView = ${JSON.stringify(expectedView)};
    if (location.hash !== targetHash) {
      location.hash = targetHash;
    }
    const deadline = performance.now() + ${ROUTE_TIMEOUT_MS - 1000};
    while ((document.body?.dataset.view || null) !== expectedView) {
      if (performance.now() > deadline) {
        const active = document.querySelectorAll("section.view.active");
        return {
          ok: false,
          reason: "view-timeout",
          expectedView,
          view: document.body?.dataset.view || null,
          hash: location.hash,
          activeCount: active.length,
          activeIds: Array.from(active).map((section) => section.id),
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
        };
      }
      await new Promise((resolve) => setTimeout(resolve, 25));
    }
    await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    if (targetHash.startsWith("#calc?") && !document.querySelector(".view.active #ds-results .ds-stats")) {
      throw new Error("Missing DeepSeek deployment estimate");
    }
    const renderMs = performance.now() - start;
    await new Promise((resolve) => setTimeout(resolve, ${SETTLE_MS}));
    const active = Array.from(document.querySelectorAll("section.view.active"));
    return {
      ok: true,
      renderMs,
      overflowing: [...document.querySelectorAll(".view.active, .view.active .doc-main, .view.active .kv-main, .view.active #calc, .topbar")]
        .filter(el => el.clientWidth && el.scrollWidth > el.clientWidth + 1)
        .map(el => el.className + "+" + (el.scrollWidth - el.clientWidth)),
      expectedView,
      view: document.body.dataset.view,
      hash: location.hash,
      activeCount: active.length,
      activeIds: active.map((section) => section.id),
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
      readyState: document.readyState,
    };
  })()`;

  return evaluate(cdp, expression, ROUTE_TIMEOUT_MS + 4000);
}

// Run in the page so the checks exercise the real controls and re-renders.
function checkCalcScenarios() {
  const root = document.getElementById("calc");
  const field = (key) => root.querySelector('[data-field="' + key + '"]');
  function change(key, value) {
    const input = field(key);
    input.value = value;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  }
  function snapshot() {
    const cards = root.querySelectorAll(".calc-scenarios .stat");
    return {
      cold: cards[0].innerText,
      warm: cards[1].innerText,
      memory: root.querySelector(".membars").innerText,
      decode: root.querySelector(".calc-decode").innerText,
    };
  }
  const assert = (pass, why) => { if (!pass) throw new Error("calc: " + why); };
  assert(root.querySelector("h1").innerText.includes("显存"), "missing title");
  if (innerWidth <= 980) {
    assert(root.querySelector(".calc-result").offsetTop >= root.querySelector(".calc-controls").offsetTop +
      root.querySelector(".calc-controls").offsetHeight, "controls and results must stack");
  }
  root.querySelector('[data-ctx="32768"]').click();
  change("turn", 512);
  change("hit", 100);
  const times = () => Array.from(root.querySelectorAll(".calc-scenarios .stat-value"), el => el.innerText);
  const full = snapshot();
  const fullTime = times()[1];
  assert(full.warm.includes("32,256") && full.warm.includes("512 tok"), "full history hit");
  change("hit", 50);
  const partial = snapshot();
  assert(partial.warm.includes("16,128") && partial.warm.includes("16,640 tok"), "partial history hit");
  change("hit", 0);
  const miss = snapshot();
  assert(miss.warm.includes("32,768 tok"), "miss must prefill all tokens");
  assert(times()[0] === times()[1], "miss must match cold start");
  assert(full.cold === partial.cold && full.cold === miss.cold, "hit changed cold start");
  assert(full.memory === miss.memory && full.decode === miss.decode, "hit changed KV or decode");
  change("hit", 100);
  root.querySelector("[data-next-turn]").click();
  assert(snapshot().warm.includes("32,768") && snapshot().memory !== full.memory, "next turn did not grow history");
  root.querySelector('[data-ctx="131072"]').click();
  const longer = snapshot();
  assert(longer.warm.includes("512 tok") && longer.decode !== full.decode, "context growth changed suffix or ignored KV");
  assert(times()[0].includes("卡") && times()[1].includes("即时"), "expected different TTFT grades");
  assert(times()[1] !== fullTime, "new queries must attend to longer history");
  assert(root.scrollWidth <= root.clientWidth + 1, "scenario overflow");
  change("turn", 8192);
  root.querySelector('[data-ctx="2048"]').click();
  assert(field("turn").value === "2048" && times()[0] === times()[1], "empty history must match cold start");
  root.querySelector('[data-ctx="2097152"]').click();
  assert(root.querySelector("[data-next-turn]").disabled, "next turn exceeds 2M");
  change("turn", 64);
  assert(snapshot().warm.includes("出字卡") && times()[1].includes("即时"), "decode bottleneck hidden by cache hit");
  root.querySelector('[data-ctx="32768"]').click();
  change("turn", 512);
  return true;
}

async function checkCodeReader(cdp, viewport, collector) {
  collector.reset();
  const problems = [];
  let state = null;
  try {
    state = await evaluate(
      cdp,
      `(async () => {
        const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
        const waitFor = async (fn, timeout = 7000) => {
          const deadline = performance.now() + timeout;
          while (!fn()) {
            if (performance.now() > deadline) return false;
            await sleep(30);
          }
          await sleep(150);
          return true;
        };
        const probe = async (hash, view, selector) => {
          location.hash = hash;
          const ready = await waitFor(() =>
            document.body.dataset.view === view &&
            !!document.querySelector("#view-" + view + ".stage-explore") &&
            !!document.querySelector(selector)
          );
          if (!ready) return { ok: false, reason: "did not reach " + hash };
          const btn = document.querySelector(selector);
          btn.click();
          await sleep(150);
          const modal = document.getElementById("code-reader");
          if (!modal || modal.hidden) return { ok: false, reason: "reader did not open for " + hash };
          if (modal.scrollWidth > modal.clientWidth + 1) return { ok: false, reason: "reader overflow" };
          const info = {
            lines: modal.querySelectorAll(".ln").length,
            title: document.getElementById("code-reader-title").textContent,
            focusInside: modal.contains(document.activeElement),
            modeVisible: !document.getElementById("code-reader-mode").hidden,
            highlighted: modal.querySelectorAll(".ln.hl").length,
          };
          document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
          await sleep(100);
          return { ok: true, info, closed: modal.hidden, focusBack: document.activeElement === btn };
        };
        const probeDoc = async () => {
          location.hash = "#kv/3";
          const ready = await waitFor(() =>
            document.body.dataset.view === "kv" &&
            !!document.querySelector('#view-kv .kv-sec[data-kv-sec="2"] .doc-foot-link')
          );
          if (!ready) return { ok: false, reason: "did not reach the doc link at #kv/3" };
          const link = document.querySelector('#view-kv .kv-sec[data-kv-sec="2"] .doc-foot-link');
          link.click();
          await sleep(180);
          const modal = document.getElementById("code-reader");
          const docBody = document.getElementById("code-reader-doc");
          const nav = document.getElementById("code-reader-nav");
          if (!modal || modal.hidden || docBody.hidden) {
            return { ok: false, reason: "markdown reader did not open" };
          }
          const info = {
            headings: docBody.querySelectorAll("h1,h2,h3,h4").length,
            target: docBody.querySelector(".md-target") ? docBody.querySelector(".md-target").id : "",
            navOptions: nav.options.length,
            navVisible: !nav.hidden,
            meta: document.getElementById("code-reader-meta").textContent,
            codeHidden: document.getElementById("code-reader-code").hidden,
          };
          if (nav.options.length > 2) {
            nav.value = nav.options[2].value;
            nav.dispatchEvent(new Event("change", { bubbles: true }));
            await sleep(100);
            const target = docBody.querySelector(".md-target");
            info.jump = !!target && target.id === nav.value;
          }
          document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
          await sleep(100);
          return { ok: true, info, closed: modal.hidden, focusBack: document.activeElement === link };
        };

        const doc = await probe("#gpu/6", "gpu", "#view-gpu .train-code-head .code-file-btn");
        const kv = await probe("#kv/3", "kv", "#view-kv .kv-sec-code .code-file-btn");
        const docReader = await probeDoc();
        // train 章的滑杆/下拉会整块重渲染 body：MutationObserver 必须把两个
        // 代码文件名按钮补回来，补回后仍能打开阅读框。
        location.hash = "#train/5";
        const trainReady = await waitFor(() =>
          document.body.dataset.view === "train" &&
          !!document.querySelector("#view-train.stage-explore .train-code-head .code-file-btn")
        );
        const train = { ready: trainReady, rerendered: false, before: 0, after: 0, open: false, title: "" };
        if (trainReady) {
          train.before = document.querySelectorAll("#view-train .train-code-head .code-file-btn").length;
          const field = document.querySelector('#view-train [data-field="preset"]');
          if (field && field.options.length > 1) {
            field.value = field.options[1].value;
            field.dispatchEvent(new Event("change", { bubbles: true }));
            train.rerendered = true;
            await waitFor(
              () => document.querySelectorAll("#view-train .train-code-head .code-file-btn").length === train.before,
              3000
            );
            train.after = document.querySelectorAll("#view-train .train-code-head .code-file-btn").length;
          }
          const btn = document.querySelector("#view-train .train-code-head .code-file-btn");
          if (btn) {
            btn.click();
            await sleep(150);
            const modal = document.getElementById("code-reader");
            train.open = !modal.hidden;
            train.title = document.getElementById("code-reader-title").textContent;
            document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
            await sleep(80);
          }
        }
        return { doc, kv, docReader, train };
      })()`,
      20000
    );
  } catch (error) {
    problems.push(`code reader interaction failed: ${error.message}`);
  }

  const errors = collector.errors;
  if (state) {
    const doc = state.doc || {};
    const kv = state.kv || {};
    if (!doc.ok) problems.push(`doc chapter: ${doc.reason || "probe failed"}`);
    else {
      if (!doc.closed) problems.push("doc chapter: Esc did not close the reader");
      if (!doc.focusBack) problems.push("doc chapter: focus did not return to the file button");
      if (!doc.info.focusInside) problems.push("doc chapter: focus did not move into the reader");
      if (doc.info.lines < 50) problems.push(`doc chapter: only ${doc.info.lines} code line(s) rendered`);
      if (!/gpu_sim\.py$/.test(doc.info.title)) problems.push(`doc chapter: unexpected title "${doc.info.title}"`);
      if (doc.info.modeVisible) problems.push("doc chapter: 只看本节 should be hidden without code ranges");
    }
    if (!kv.ok) problems.push(`kv chapter: ${kv.reason || "probe failed"}`);
    else {
      if (!kv.closed) problems.push("kv chapter: Esc did not close the reader");
      if (!kv.focusBack) problems.push("kv chapter: focus did not return to the file button");
      if (!kv.info.focusInside) problems.push("kv chapter: focus did not move into the reader");
      if (kv.info.lines < 100) problems.push(`kv chapter: only ${kv.info.lines} code line(s) rendered`);
      if (!/kv_cache\.py$/.test(kv.info.title)) problems.push(`kv chapter: unexpected title "${kv.info.title}"`);
      if (!kv.info.highlighted) problems.push("kv chapter: no code range highlighted");
      if (!kv.info.modeVisible) problems.push("kv chapter: 只看本节 should be available with code ranges");
    }
    const docReader = state.docReader || {};
    if (!docReader.ok) problems.push(`markdown reader: ${docReader.reason || "probe failed"}`);
    else {
      if (!docReader.closed) problems.push("markdown reader: Esc did not close the reader");
      if (!docReader.focusBack) problems.push("markdown reader: focus did not return to the 讲解 link");
      if (!docReader.info.codeHidden) problems.push("markdown reader: 代码正文 should be hidden");
      if (docReader.info.headings < 10) problems.push(`markdown reader: only ${docReader.info.headings} heading(s) rendered`);
      if (!docReader.info.target) problems.push("markdown reader: current section was not highlighted");
      if (!docReader.info.navVisible || docReader.info.navOptions < 10) {
        problems.push(`markdown reader: section select has ${docReader.info.navOptions} option(s)`);
      }
      if (!docReader.info.jump) problems.push("markdown reader: section select did not jump inside the dialog");
      if (!/^全文 \d+ 节$/.test(docReader.info.meta)) {
        problems.push(`markdown reader: meta should only be "全文 N 节", got "${docReader.info.meta}"`);
      }
    }
    const train = state.train || {};
    if (!train.ready) problems.push("train chapter: did not reach the code section in explore stage");
    else {
      if (train.before < 2) problems.push(`train chapter: expected 2 code file buttons, got ${train.before}`);
      if (train.rerendered && train.after !== train.before) {
        problems.push(`train chapter: code file buttons disappeared after re-render (${train.before} → ${train.after})`);
      }
      if (!train.open) problems.push("train chapter: file button did not open the reader after re-render");
      if (!/train_tiny\.py$/.test(train.title)) problems.push(`train chapter: unexpected title "${train.title}"`);
    }
  }
  if (errors.length) problems.push(`${errors.length} console error(s)`);

  return { ok: problems.length === 0, problems, errors, state };
}

async function runViewport(cdp, viewport, collector) {
  const results = [];
  const failures = [];

  try {
    const initial = await loadPage(cdp, collector, viewport);
    log("[" + viewport.name + "] initial load " + Math.round(initial.loadMs) + "ms");
    if (initial.loadMs > 3000) log("Performance warning: initial load exceeded 3000ms");
    const initialErrors = collector.errors;
    if (!initial?.ok) {
      throw new Error(
        `initial page load did not finish (readyState=${initial?.readyState || "unknown"})`,
      );
    }
    if (initialErrors.length) {
      failures.push({
        route: "(initial load)",
        viewport,
        errors: initialErrors,
      });
      fail(`FAIL · ${viewport.name} (initial load): ${initialErrors.length} console error(s)`);
      printErrors(initialErrors);
    }
  } catch (error) {
    fail(`FAIL · ${viewport.name} (initial load): ${error.message}`);
    collector.push({ source: "harness", text: error.message, detail: "" });
    return { results, failures: [{ route: "(initial load)", viewport, errors: collector.errors, error }] };
  }

  for (const route of ROUTES) {
    collector.reset();
    let state = null;
    try {
      state = await runRoute(cdp, route, viewport);
      if (route === "#calc" && state.ok) {
        await evaluate(cdp, `(${checkCalcScenarios.toString()})()`, 8000);
      }
    } catch (error) {
      failures.push({ route, viewport, errors: collector.errors, error });
      fail(`FAIL · ${viewport.name} ${route}: ${error.message}`);
      if (collector.errors.length) printErrors(collector.errors);
      if (cdp.closed) break;
      continue;
    }

    const errors = collector.errors;
    const problems = [];
    if (!state?.ok) {
      problems.push(
        `body[data-view] never became "${expectedViewFor(route)}" (got ${JSON.stringify(state?.view ?? null)}, hash=${state?.hash ?? "?"})`,
      );
    } else {
      if (state.activeCount !== 1) {
        problems.push(
          `expected exactly 1 section.view.active, got ${state.activeCount}` +
            (state.activeIds?.length ? ` (${state.activeIds.join(", ")})` : ""),
        );
      }
      if (state.view !== expectedViewFor(route)) {
        problems.push(
          `body[data-view]="${state.view}" does not match route "${expectedViewFor(route)}"`,
        );
      }
      if (state.readyState !== "complete") {
        problems.push(`document.readyState="${state.readyState}" (expected "complete")`);
      }
      if (state.overflowing.length) problems.push("container overflow " + state.overflowing.join(", "));
      const overflow = state.scrollWidth - state.innerWidth;
      if (overflow > 1) {
        problems.push(
          `horizontal overflow: documentElement.scrollWidth=${state.scrollWidth} > innerWidth=${state.innerWidth} + 1`,
        );
      }
    }
    if (errors.length) {
      problems.push(`${errors.length} console error(s)`);
    }

    results.push({ route, state, errors, problems });
    if (problems.length) {
      failures.push({ route, viewport, errors, state, problems });
      fail(`FAIL · ${viewport.name} ${route}: ${problems.join("; ")}`);
      if (errors.length) printErrors(errors);
    } else {
      const overflowPx = Math.max(0, state.scrollWidth - state.innerWidth);
      log(
        `[${viewport.name}] ${route.padEnd(14)} view=${String(state.view).padEnd(11)} ` +
          `active=${state.activeCount} render=${Math.round(state.renderMs)}ms errors=0 overflow=${overflowPx}px`,
      );
    }
  }

  const timings = results.filter(r => Number.isFinite(r.state?.renderMs))
    .sort((a, b) => a.state.renderMs - b.state.renderMs);
  if (timings.length) {
    const p95 = timings[Math.ceil(timings.length * .95) - 1].state.renderMs;
    const worst = timings.at(-1);
    log(`[${viewport.name}] render p95=${Math.round(p95)}ms slowest=${worst.route} ${Math.round(worst.state.renderMs)}ms`);
    if (worst.state.renderMs > 1000) log("Performance warning: route exceeded 1000ms");
  }

  if (!cdp.closed) {
    const reader = await checkCodeReader(cdp, viewport, collector);
    if (!reader.ok) {
      failures.push({ route: "(code reader)", viewport, errors: reader.errors, problems: reader.problems });
      fail(`FAIL · ${viewport.name} (code reader): ${reader.problems.join("; ")}`);
      if (reader.errors.length) printErrors(reader.errors);
    } else {
      log(
        `[${viewport.name}] (reader) code=${reader.state.kv.info.lines} lines / ` +
          `${reader.state.kv.info.highlighted} highlighted · doc=${reader.state.docReader.info.headings} headings · ` +
          `train=${reader.state.train.after || reader.state.train.before} buttons after re-render · Esc closed`,
      );
    }
  }

  return { results, failures };
}

function expectedViewFor(route) {
  return route.slice(1).split(/[/?]/)[0];
}

function validateRoutes() {
  const groups = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "web/tools/chapters.json"), "utf8"));
  const chapters = groups.flatMap(group => (group.chapters || []).map(ch => ch.view));
  const knownViews = new Set(["think", "calc", "glossary", "math", "feedback", ...chapters]);
  const covered = new Set(ROUTES.map(expectedViewFor));
  for (const view of knownViews) {
    if (!covered.has(view)) throw new Error("Missing smoke route for " + view);
  }
  for (const route of ROUTES) {
    const view = expectedViewFor(route);
    if (!knownViews.has(view)) {
      throw new Error(`ROUTES contains unknown view "${view}" in ${route}`);
    }
  }
}

async function closeBrowser(instance) {
  const { state, browserCdp, pageCdp } = instance;
  if (!state?.child || state.exit) return;

  for (const client of [browserCdp, pageCdp]) {
    if (!client || client.closed) continue;
    try {
      await withTimeout(client.send("Browser.close"), 2000, "Browser.close timed out");
      break;
    } catch {
      /* The browser may close the socket before replying; verify below. */
    }
  }

  const exited = await withTimeout(state.done, 5000, "Chrome did not exit within 5s").catch(
    () => false,
  );
  if (exited || state.exit) return;

  for (const signal of ["SIGTERM", "SIGKILL"]) {
    try {
      state.child.kill(signal);
    } catch {
      /* ignore */
    }
    if (await withTimeout(state.done, 1500, "Chrome did not exit").catch(() => false)) return;
  }
}

async function removeTempDir(dir) {
  if (!dir) return;
  for (let attempt = 0; attempt < 5; attempt += 1) {
    try {
      await fs.promises.rm(dir, { recursive: true, force: true, maxRetries: 2 });
      return;
    } catch {
      await sleep(150);
    }
  }
  fail(`warning: could not remove temporary Chrome profile: ${dir}`);
}

async function main() {
  if (typeof fetch !== "function" || typeof WebSocket !== "function") {
    throw new Error("This smoke test requires Node 22+ (global fetch and WebSocket).");
  }
  validateRoutes();
  if (!fs.existsSync(path.join(REPO_ROOT, "web", "index.html"))) {
    throw new Error(`web/index.html not found under ${REPO_ROOT}`);
  }

  const chromePath = findChrome();
  await assertPortFree(PORT);

  const userDataDir = await fs.promises.mkdtemp(path.join(os.tmpdir(), "whykvc-smoke-"));
  const instance = { state: null, browserCdp: null, pageCdp: null, userDataDir };

  log(`whykvc smoke · ${PAGE_URL}`);
  log(`chrome: ${chromePath}`);
  log(`viewports: ${VIEWPORTS.map((v) => v.name).join(", ")} · ${ROUTES.length} routes`);

  try {
    instance.state = await launchChrome(chromePath, userDataDir);
    const deadline = Date.now() + 30000;
    const version = await waitForDevTools(instance.state, deadline);
    if (!version.webSocketDebuggerUrl) {
      throw new Error("Chrome /json/version did not return a webSocketDebuggerUrl.");
    }
    instance.browserCdp = await connectCdp(version.webSocketDebuggerUrl);

    const target = await waitForPageTarget(instance.state, deadline);
    if (!target.webSocketDebuggerUrl) {
      throw new Error("Chrome /json/list did not return a page webSocketDebuggerUrl.");
    }
    instance.pageCdp = await connectCdp(target.webSocketDebuggerUrl);
    const cdp = instance.pageCdp;

    await enableDomains(cdp);
    const collector = createErrorCollector();
    installErrorListeners(cdp, collector);

    const cases = JSON.parse(execFileSync("python3", [path.join(REPO_ROOT, "web/tools/check_kveval.py")], { encoding: "utf8" }));
    for (const mode of ["normal", "reload", "quota", "blocked"]) {
      const initial = await loadPage(cdp, collector, VIEWPORTS[0]);
      if (!initial.ok) throw new Error("Learning page did not load");
      if (mode === "normal") log("Cold load " + Math.round(initial.loadMs) + "ms");
      await evaluate(cdp, `(${checkLearning})(${JSON.stringify(cases)}, "${mode}")`, 45000);
      if (mode === "reload") {
        await evaluate(cdp, "(" + checkStudy + ")()", 30000);
        log("PASS study · resume, search, review, notes, experiments, backup");
      }
      if (collector.errors.length) {
        printErrors(collector.errors);
        throw new Error("Learning checks logged errors");
      }
      log("PASS learning · " + mode);
    }
    await evaluate(cdp, 'localStorage.clear()');
    const allFailures = [];
    for (const viewport of VIEWPORTS) {
      const { results, failures } = await runViewport(cdp, viewport, collector);
      allFailures.push(...failures);
      collector.reset();
      const count = await evaluate(cdp, "(" + checkAlgorithms + ")()", 90000);
      if (collector.errors.length) {
        printErrors(collector.errors);
        throw new Error("Algorithm chapters logged errors");
      }
      log(`[${viewport.name}] PASS ${count} algorithm chapters · all stages and samples`);
      if (failures.length) {
        fail(`\n${viewport.name}: ${failures.length} failing route(s) of ${ROUTES.length}`);
      } else {
        log(`[${viewport.name}] PASS ${results.length}/${ROUTES.length} routes · 0 console errors · no horizontal overflow`);
      }
      if (cdp.closed) {
        allFailures.push({
          route: "(all remaining viewports)",
          viewport,
          errors: [],
          error: new Error("DevTools disconnected"),
        });
        break;
      }
    }

    if (allFailures.length) {
      fail("");
      fail(`FAIL · ${allFailures.length} failure(s)`);
      for (const failure of allFailures) {
        const label = `${failure.viewport?.name || "?"} ${failure.route}`;
        if (failure.problems) {
          fail(`  - ${label}: ${failure.problems.join("; ")}`);
        } else {
          fail(`  - ${label}: ${failure.error?.message || "failed"}`);
        }
      }
      process.exitCode = 1;
      return;
    }

    log("");
    log(
      `PASS · ${VIEWPORTS.length} viewports × ${ROUTES.length} routes · 0 console errors · no horizontal overflow`,
    );
  } finally {
    await closeBrowser(instance);
    instance.browserCdp?.close();
    instance.pageCdp?.close();
    await removeTempDir(userDataDir);
  }
}

main().catch((error) => {
  fail("");
  fail(`FAIL · ${error?.message || error}`);
  if (process.env.SMOKE_DEBUG) fail(error?.stack || String(error));
  process.exitCode = 1;
});
