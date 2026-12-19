/* Document chapter: LMCache — the KV cache management layer outside the
 * inference engine (MP architecture, tiered storage, cross-instance reuse,
 * PD transfer, CacheGen/CacheBlend and a break-even bandwidth ledger).
 *
 * Content lives in web/tools/lmcache.json; example/lmcache_sim.py is injected
 * by build.py as data.simCode + data.simOutput.
 *
 * Interactive (state local to this IIFE, listeners bound to the current host,
 * ids prefixed lmc-):
 *   1. KV reuse break-even calculator: prompt tokens x hit rate x prefill
 *      speed x tier bandwidth -> KV bytes, recompute vs transfer, TTFT,
 *      break-even bandwidth and a verdict. Changes recompute immediately;
 *      nothing autoplays and there are no timers.
 */
(function () {
  const LK = (window.LK = window.LK || {});
  const M = (LK.lmcache = LK.lmcache || {});

  // Mirrors example/lmcache_sim.py (量级).
  const KV_PER_TOKEN = 96 * 1024; // Qwen3-Coder-30B-A3B anchor, 96 KiB/token

  const state = {
    inited: false,
    prompt: 8192,
    hitPct: 70,
    prefill: 30000,
    tierId: "rdma200",
  };

  M.stop = function () {
    // No timers or intervals: the calculator only reacts to input events.
  };

  M.render = function (el, data, world) {
    M.stop();
    if (!el) return;
    data = data || {};
    el.innerHTML =
      '<p class="kicker">' + esc(data.kicker) + "</p>" +
      '<h1 class="page-title">' + esc(data.title) + "</h1>" +
      '<p class="page-lead">' + esc(data.lead) + "</p>" +
      whyHTML(data.why) +
      archHTML(data.arch) +
      reuseHTML(data.reuse) +
      tiersHTML(data.tiers) +
      transferHTML(data.transfer) +
      blendHTML(data.blend) +
      calcHTML(data.calc) +
      codeHTML(data.codeSection, data.simOutput) +
      checkHTML(data.check);

    mountCalc(el.querySelector("#lmc-calc"), data.calc);

    const codeEl = el.querySelector("#lmc-sim-code");
    if (codeEl && LK.codeview && data.simCode) LK.codeview.mount(codeEl, data.simCode.lines);
  };

  /* ------------------------------------------------------------- sections */

  function whyHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<div class="lmc-facts">' +
      arr(sec.facts).map((f) =>
        '<div class="lmc-fact"><span class="lmc-fact-name">' + esc(f.name) + "</span>" +
        '<b class="lmc-fact-value">' + esc(f.value) + "</b>" +
        "<p>" + esc(f.detail) + "</p></div>"
      ).join("") + "</div>" +
      sub(sec.kvTitle) +
      kvBars(sec.kvRows) +
      '<p class="note">' + esc(sec.kvNote) + "</p>" +
      sub("和前面章节的关系") +
      list(sec.relation) +
      '<p class="note">' + esc(sec.note) + "</p>";
  }

  function archHTML(sec) {
    sec = sec || {};
    const callout = sec.callout || {};
    return sectionHead(sec) +
      '<div class="lmc-callout lmc-callout-ok"><b>' + esc(callout.label) + "</b><p>" +
      esc(callout.text) + "</p></div>" +
      sub("它不是什么：别把 KV 管理层当推理引擎") +
      list(sec.notEngine) +
      sub(sec.pipelineTitle) +
      '<ol class="lmc-flow">' +
      arr(sec.pipeline).map((p, i) =>
        '<li class="lmc-flow-step"><div class="lmc-flow-head"><span class="lmc-flow-no">' +
        (i + 1) + '</span><b>' + esc(p.name) + "</b><code>" + esc(p.file) + "</code></div>" +
        "<p>" + esc(p.what) + "</p></li>"
      ).join("") + "</ol>" +
      sub(sec.erasTitle) +
      '<div class="lmc-eras">' +
      arr(sec.eras).map((e) =>
        '<div class="lmc-era"><div class="lmc-era-head"><b>' + esc(e.era) + "</b>" +
        '<span class="lmc-era-when">' + esc(e.when) + "</span></div>" +
        "<p>" + esc(e.what) + "</p>" +
        '<p class="lmc-era-note">' + esc(e.note) + "</p></div>"
      ).join("") + "</div>" +
      '<p class="note">' + esc(sec.mpWhy) + "</p>" +
      '<p class="note">' + esc(sec.flowNote) + "</p>" +
      sub(sec.benchTitle) +
      '<p class="note">' + esc(sec.benchSetup) + "</p>" +
      '<div class="table-wrap"><table class="tagtable lmc-bench-table"><thead><tr>' +
      "<th>指标</th><th>in-process 卸载</th><th>MP 模式</th></tr></thead><tbody>" +
      arr(sec.benchRows).map((r) =>
        "<tr><td><b>" + esc(r.metric) + "</b></td><td>" + esc(r.inproc) +
        '</td><td class="good">' + esc(r.mp) + "</td></tr>"
      ).join("") + "</tbody></table></div>" +
      '<p class="note">' + esc(sec.benchNote) + "</p>" +
      sub("和引擎/生态的集成") +
      list(sec.integrations) +
      '<p class="note">' + esc(sec.note) + "</p>";
  }

  function reuseHTML(sec) {
    sec = sec || {};
    const cmp = sec.comparison || {};
    return sectionHead(sec) +
      '<div class="table-wrap"><table class="tagtable lmc-compare-table"><thead><tr>' +
      arr(cmp.head).map((h) => "<th>" + esc(h) + "</th>").join("") +
      "</tr></thead><tbody>" +
      arr(cmp.rows).map((r) =>
        "<tr><td><b>" + esc(r.dim) + "</b></td><td>" + esc(r.apc) + "</td><td>" + esc(r.lmc) + "</td></tr>"
      ).join("") + "</tbody></table></div>" +
      sub("KV 的来源顺序：引擎先问谁") +
      '<ol class="lmc-order">' +
      arr(sec.sourceOrder).map((s, i) =>
        '<li><span class="lmc-order-no">' + (i + 1) + "</span><span>" + esc(s) + "</span></li>"
      ).join("") + "</ol>" +
      sub("哪些 workload 吃得到") +
      '<div class="lmc-cards">' +
      arr(sec.scenes).map((s) =>
        '<div class="lmc-card"><b>' + esc(s.name) + "</b><p>" + esc(s.detail) + "</p></div>"
      ).join("") + "</div>" +
      sub("别忽略的代价") +
      list(sec.caveats, "lmc-warn-list") +
      '<p class="note">' + esc(sec.note) + "</p>";
  }

  function tiersHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<div class="table-wrap"><table class="tagtable lmc-tier-table"><thead><tr>' +
      "<th>层</th><th>容量示例</th><th>有效带宽</th><th>96 KiB/token</th><th>32K 加载</th><th>成本量级</th>" +
      "</tr></thead><tbody>" +
      arr(sec.rows).map((r) =>
        "<tr><td><b>" + esc(r.name) + '</b><span class="lmc-sub">' + esc(r.medium) + "</span></td><td>" +
        esc(r.capacity) + "</td><td>" + esc(r.bw) + "</td><td>" + esc(r.perToken) + "</td><td>" +
        esc(r.load32k) + "</td><td>" + esc(r.cost) + "</td></tr>"
      ).join("") + "</tbody></table></div>" +
      '<p class="note">' + esc(sec.l1Note) + "</p>" +
      sub(sec.l2Title) +
      '<div class="lmc-chips">' + arr(sec.l2).map((x) => '<span class="lmc-chip">' + esc(x) + "</span>").join("") + "</div>" +
      '<p class="note">' + esc(sec.l2Note) + "</p>" +
      '<div class="lmc-cards lmc-cards-4">' +
      arr(sec.controllers).map((c) =>
        '<div class="lmc-card"><b>' + esc(c.name) + "</b><p>" + esc(c.what) + "</p></div>"
      ).join("") + "</div>" +
      sub(sec.capacityTitle) +
      '<div class="lmc-callout"><p>' + esc(sec.capacityNote) + "</p></div>" +
      '<p class="note">' + esc(sec.costNote) + "</p>" +
      '<p class="note">' + esc(sec.note) + "</p>";
  }

  function transferHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<ol class="lmc-steps">' +
      arr(sec.steps).map((s, i) =>
        '<li class="lmc-step"><span class="lmc-step-no">' + (i + 1) + "</span>" +
        '<div><b>' + esc(s.title) + "</b><p>" + esc(s.detail) + "</p></div></li>"
      ).join("") + "</ol>" +
      sub(sec.mathTitle) +
      '<div class="lmc-callout lmc-callout-ok"><p>' + esc(sec.mathNote) + "</p></div>" +
      '<div class="lmc-cards">' +
      '<div class="lmc-card"><b>NIXL：本请求的 KV 交接</b><p>' + esc(sec.nixl) + "</p></div>" +
      '<div class="lmc-card"><b>Layerwise：边传边算</b><p>' + esc(sec.layerwise) + "</p></div>" +
      "</div>" +
      '<div class="lmc-callout lmc-warn"><b>版本提示</b><p>' + esc(sec.warning) + "</p></div>" +
      '<p class="note">' + esc(sec.note) + "</p>";
  }

  function blendHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<div class="lmc-blends">' +
      arr(sec.items).map((it) =>
        '<div class="lmc-blend"><div class="lmc-blend-head"><b>' + esc(it.name) +
        '</b><span class="lmc-tag">' + esc(it.tag) + "</span></div>" +
        '<dl class="lmc-dl">' +
        "<dt>是什么</dt><dd>" + esc(it.what) + "</dd>" +
        "<dt>怎么做</dt><dd>" + esc(it.how) + "</dd>" +
        "<dt>论文数字</dt><dd>" + esc(it.numbers) + "</dd>" +
        "<dt>什么时候用</dt><dd>" + esc(it.when) + "</dd>" +
        "</dl></div>"
      ).join("") + "</div>" +
      sub("怎么选：先问重复在哪，再问带宽够不够") +
      list(sec.tradeoffs) +
      '<p class="note">' + esc(sec.note) + "</p>";
  }

  function calcHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      sub(sec.calcTitle) +
      '<div id="lmc-calc" class="lmc-calc-host"></div>' +
      '<p class="note">' + esc(sec.calcNote) + "</p>" +
      sub("读这张账") +
      list(sec.notes) +
      '<p class="note">' + esc(sec.note) + "</p>";
  }

  function codeHTML(sec, simOutput) {
    sec = sec || {};
    return sectionHead(sec) +
      '<pre class="train-run"><code>' + esc(sec.run) + "</code></pre>" +
      '<ul class="train-rules">' + arr(sec.notes).map((n) => "<li>" + esc(n) + "</li>").join("") + "</ul>" +
      '<div class="train-code-head"><span>' + esc(sec.file) + "</span><span>纯 Python · 可运行</span></div>" +
      '<div class="train-code" id="lmc-sim-code"></div>' +
      sub("示例输出") +
      '<pre class="train-run"><code>' + esc(simOutput) + "</code></pre>";
  }

  function checkHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      sub("自查清单") +
      '<ul class="train-rules train-checklist">' +
      arr(sec.checklist).map((c) => "<li>" + esc(c) + "</li>").join("") + "</ul>" +
      sub("自问自答") +
      arr(sec.questions).map((q) => details(q.q, q.a)).join("") +
      sub("参考与来源") +
      '<ul class="lmc-refs">' +
      arr(sec.refs).map((r) =>
        '<li><a href="' + esc(r.url) + '" target="_blank" rel="noopener">' + esc(r.label) + "</a>" +
        '<span>' + esc(r.note) + "</span></li>"
      ).join("") + "</ul>" +
      (sec.sourceNote ? '<p class="note">' + esc(sec.sourceNote) + "</p>" : "");
  }

  /* ----------------------------------------------------- reuse calculator */

  function initCalcState(sec) {
    const d = sec.defaults || {};
    if (!state.inited) {
      state.prompt = Number(d.prompt) || 8192;
      state.hitPct = Math.round((Number(d.hit) || 0.7) * 100);
      state.prefill = Number(d.prefill) || 30000;
      state.tierId = d.tier || "rdma200";
      state.inited = true;
    }
    state.prompt = Math.max(1024, Math.min(131072, Math.round(state.prompt / 1024) * 1024));
    state.hitPct = Math.max(0, Math.min(100, Math.round(state.hitPct)));
    const pOpts = arr(sec.prefillOptions);
    if (pOpts.length && !pOpts.some((o) => Number(o.value) === state.prefill)) {
      state.prefill = Number(pOpts[0].value);
    }
    const tOpts = arr(sec.tierOptions);
    if (tOpts.length && !tOpts.some((o) => o.id === state.tierId)) state.tierId = tOpts[0].id;
  }

  function mountCalc(host, sec) {
    if (!host) return;
    sec = sec || {};
    initCalcState(sec);
    const pOpts = arr(sec.prefillOptions);
    const tOpts = arr(sec.tierOptions);
    host.innerHTML =
      '<div class="lmc-controls">' +
      ctl("prompt tokens",
        '<input type="range" data-lmc="prompt" min="1024" max="131072" step="1024" value="' + state.prompt +
        '" aria-label="prompt tokens"><b data-lmc-val="prompt">' + fmtInt(state.prompt) + "</b>") +
      ctl("命中率（可复用 token 占比）",
        '<input type="range" data-lmc="hit" min="0" max="100" step="5" value="' + state.hitPct +
        '" aria-label="命中率"><b data-lmc-val="hit">' + state.hitPct + "%</b>") +
      ctl("prefill 速度（单请求有效）",
        '<select data-lmc="prefill" aria-label="prefill 速度">' +
        pOpts.map((o) => option(o.value, o.label, state.prefill)).join("") + "</select>") +
      ctl("命中 KV 经哪条路径加载",
        '<select data-lmc="tier" aria-label="命中 KV 层级">' +
        tOpts.map((o) => option(o.id, o.label, state.tierId)).join("") + "</select>") +
      "</div>" +
      '<div id="lmc-calc-body"></div>';

    host.querySelectorAll("[data-lmc]").forEach((inp) => {
      const evt = inp.tagName === "SELECT" ? "change" : "input";
      inp.addEventListener(evt, () => {
        const f = inp.dataset.lmc;
        if (f === "prompt") state.prompt = +inp.value;
        else if (f === "hit") state.hitPct = +inp.value;
        else if (f === "prefill") state.prefill = +inp.value;
        else if (f === "tier") state.tierId = inp.value;
        const lp = host.querySelector('[data-lmc-val="prompt"]');
        const lh = host.querySelector('[data-lmc-val="hit"]');
        if (lp) lp.textContent = fmtInt(state.prompt);
        if (lh) lh.textContent = state.hitPct + "%";
        updateCalc(host, sec);
      });
    });
    updateCalc(host, sec);
  }

  function calcResult(sec) {
    const tiers = arr(sec.tierOptions);
    const tier = tiers.filter((t) => t.id === state.tierId)[0] || tiers[0] || { label: "自定义", gbps: 25 };
    const hit = state.hitPct / 100;
    const prefill = state.prefill;
    const reuse = Math.round(state.prompt * hit);
    const kvBytes = reuse * KV_PER_TOKEN;
    const fullMs = (state.prompt / prefill) * 1000;
    const recMs = (reuse / prefill) * 1000;
    const xferMs = (kvBytes / (Number(tier.gbps) * 1e9)) * 1000;
    const missedMs = ((state.prompt - reuse) / prefill) * 1000;
    const ttftMs = missedMs + xferMs;
    const savingMs = recMs - xferMs;
    const breakEven = (KV_PER_TOKEN * prefill) / 1e9; // GB/s
    const ratio = Number(tier.gbps) / breakEven;
    let verdict = "划算";
    let tone = "ok";
    if (ratio < 0.95) {
      verdict = "不划算";
      tone = "bad";
    } else if (ratio <= 1.05) {
      verdict = "临界";
      tone = "warn";
    }
    return {
      tier, hit, prefill, reuse, kvBytes, fullMs, recMs, xferMs, missedMs,
      ttftMs, savingMs, breakEven, ratio, verdict, tone,
    };
  }

  function updateCalc(host, sec) {
    const body = host.querySelector("#lmc-calc-body");
    if (!body) return;
    const r = calcResult(sec);
    const maxBar = Math.max(r.recMs, r.xferMs, 1);
    const bar = (label, value, cls) =>
      '<div class="lmc-bar-row"><span>' + esc(label) + '</span><div class="lmc-bar-track"><i class="' +
      cls + '" style="width:' + Math.max(1, (value / maxBar) * 100).toFixed(1) + '%"></i></div><b>' +
      fmtMs(value) + "</b></div>";
    const ttftScale = Math.max(r.fullMs, r.ttftMs, 1);
    const savePct = r.fullMs > 0 ? (1 - r.ttftMs / r.fullMs) * 100 : 0;
    const tierWord = r.ratio > 1.05 ? "高于" : r.ratio < 0.95 ? "低于" : "接近";
    body.innerHTML =
      '<div class="compare">' +
      stat("复用 KV", fmtBytes(r.kvBytes), fmtInt(r.reuse) + " token × 96 KiB") +
      stat("重算时间（命中部分）", fmtMs(r.recMs), "若从零 prefill：" + r.prefill.toLocaleString("en-US") + " tok/s") +
      stat("传输时间", fmtMs(r.xferMs), r.tier.label + "（" + r.tier.gbps + " GB/s）") +
      stat("回本带宽", r.breakEven.toFixed(2) + " GB/s", "96 KiB/token × " + r.prefill.toLocaleString("en-US") + " tok/s") +
      stat("TTFT", fmtMs(r.ttftMs), "全重算 " + fmtMs(r.fullMs) + "（串行模型）") +
      stat(r.savingMs >= 0 ? "净省" : "多花", '<span class="lmc-tone ' + r.tone + '">' +
        (r.savingMs >= 0 ? "−" : "+") + fmtMs(Math.abs(r.savingMs)) + "</span>",
        r.savingMs >= 0 ? "TTFT 降低 " + savePct.toFixed(0) + "%" : "TTFT 变慢 " + Math.abs(savePct).toFixed(0) + "%") +
      "</div>" +
      '<div class="lmc-bars">' +
      bar("命中部分重算", r.recMs, "recompute") +
      bar("KV 传输", r.xferMs, "transfer") +
      "</div>" +
      '<div class="lmc-ttft" role="img" aria-label="TTFT 由未命中重算与命中传输组成">' +
      '<div class="lmc-ttft-track">' +
      '<i class="miss" style="width:' + Math.max(0, (r.missedMs / ttftScale) * 100).toFixed(1) + '%"></i>' +
      '<i class="hit" style="width:' + Math.max(0, (r.xferMs / ttftScale) * 100).toFixed(1) + '%"></i>' +
      "</div>" +
      '<div class="lmc-ttft-legend"><span><i class="miss"></i>未命中重算 ' + fmtMs(r.missedMs) +
      '</span><span><i class="hit"></i>命中传输 ' + fmtMs(r.xferMs) +
      "</span><b>TTFT " + fmtMs(r.ttftMs) + "</b></div></div>" +
      '<div class="lmc-callout lmc-verdict lmc-verdict-' + r.tone + '">' +
      '<b>结论：<span class="lmc-tone ' + r.tone + '">' + esc(r.verdict) + "</span></b>" +
      "<p>当前路径 " + r.tier.gbps + " GB/s " + tierWord + "回本带宽 " + r.breakEven.toFixed(2) +
      " GB/s（×" + r.ratio.toFixed(2) + "）；命中率 " + state.hitPct + "%、" + fmtInt(r.reuse) +
      " token 的 KV 若重算要 " + fmtMs(r.recMs) + "，从这条路径加载要 " + fmtMs(r.xferMs) +
      "。TTFT 从 " + fmtMs(r.fullMs) + " 变为 " + fmtMs(r.ttftMs) + "。</p></div>" +
      '<p class="note">' +
      (r.tone === "bad"
        ? "低于回本带宽：加载 KV 比重算还慢。换更快的路径、压缩（如 CacheGen 可用时）或直接重算；慢远端只适合做容量/备份，不适合做延迟路径。"
        : r.tone === "warn"
          ? "接近回本带宽：传输和重算差不多。真实系统里查表延迟、网络拥塞和并发会把谁推过线；要留余量并做 A/B。"
          : "高于回本带宽：传输比重算快。省下的时间随 prompt 长度和命中率线性增长；但高并发时重算的边际 GPU 成本会被 batch 摊薄，命中率上限仍由缓存容量决定。") +
      " 量级/示例；与 example/lmcache_sim.py 的账本同一套公式（命中率、prompt 长度、prefill 速度、层带宽）。</p>";
  }

  /* ------------------------------------------------------------- helpers */

  function sectionHead(sec) {
    return '<h2 class="sec-title">' + esc(sec.title) + "</h2>" +
      '<p class="page-lead">' + esc(sec.lead) + "</p>";
  }

  function sub(title) {
    return title ? '<h3 class="sec-sub">' + esc(title) + "</h3>" : "";
  }

  function list(items, extra) {
    return '<ul class="lmc-list' + (extra ? " " + extra : "") + '">' +
      arr(items).map((x) => "<li>" + esc(x) + "</li>").join("") + "</ul>";
  }

  function kvBars(rows) {
    rows = arr(rows);
    const nums = rows.map((r) => parseFloat(r.kv) || 0);
    const max = Math.max.apply(null, nums.concat([1]));
    return '<div class="lmc-kv-bars">' +
      rows.map((r, i) =>
        '<div class="lmc-bar-row"><span>' + esc(r.tokens) + '</span><div class="lmc-bar-track"><i class="kv" style="width:' +
        Math.max(2, (nums[i] / max) * 100).toFixed(1) + '%"></i></div><b>' + esc(r.kv) + "</b></div>"
      ).join("") + "</div>";
  }

  function ctl(label, input) {
    return '<label class="sim-field"><span>' + esc(label) + "</span>" + input + "</label>";
  }

  function option(value, label, current) {
    return '<option value="' + esc(value) + '"' +
      (String(value) === String(current) ? " selected" : "") + ">" + esc(label) + "</option>";
  }

  function stat(label, value, subText) {
    return '<div class="stat"><div class="stat-label">' + esc(label) + '</div><div class="stat-value">' +
      value + '</div><div class="stat-sub">' + esc(subText) + "</div></div>";
  }

  function details(q, a) {
    return '<details class="thinkbox"><summary>' + esc(q) + "</summary><p>" + esc(a) + "</p></details>";
  }

  function arr(x) {
    return Array.isArray(x) ? x : [];
  }

  function fmtInt(n) {
    return Number(n).toLocaleString("en-US");
  }

  function fmtMs(ms) {
    if (ms >= 1000) return (ms / 1000).toFixed(2) + " s";
    if (ms >= 10) return ms.toFixed(1) + " ms";
    return ms.toFixed(2) + " ms";
  }

  function fmtBytes(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(2) + " GB";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + " MB";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + " kB";
    return Math.round(n) + " B";
  }

  function esc(s) {
    if (s === null || s === undefined) return "";
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
})();
