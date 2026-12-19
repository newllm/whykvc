/* Document chapter: KV system evaluation — how host memory, PCIe (4/5/6),
 * 200G/400G networks and the P:D split move TTFT and output tokens/s, and when
 * LMCache / Mooncake stop paying off.
 *
 * Content lives in web/tools/kveval.json; example/kveval_sim.py is injected by
 * build.py as data.simCode + data.simOutput. The interactive (ids prefixed
 * kve-) reuses the same model as the Python sim:
 *   LMCache archetype: 8 colocated GPUs
 *   Mooncake archetype: P/D split inside 8 GPUs, best split by this model
 *   hits: LRU hitCurve (synthetic Zipf trace) interpolated over host memory GB
 * It recalculates on input; no timers, no auto-play.
 */
(function () {
  const LK = (window.LK = window.LK || {});
  const K = (LK.kveval = LK.kveval || {});
  const state = { hostGb: 200, pcieGbps: 25, prefillTokS: 8000, teGbps: 87, model: null, curve: [] };

  K.stop = function () {};

  K.render = function (el, data) {
    K.stop();
    if (!el) return;
    data = data || {};
    state.model = sanitizeModel(data.model);
    state.curve = arr(data.hitCurve).map((p) => ({
      gb: Number(p.gb) || 0, cap: Number(p.cap) || 0, hit: Number(p.hit) || 0,
    })).sort((a, b) => a.gb - b.gb);
    const d = (data.calc && data.calc.defaults) || {};
    state.hostGb = clamp(Number(d.hostGb) || 200, 0, 500);
    state.pcieGbps = Number(d.pcieGbps) || 25;
    state.prefillTokS = Number(d.prefillTokS) || 8000;
    state.teGbps = Number(d.teGbps) || 87;

    el.innerHTML =
      '<p class="kicker">' + esc(data.kicker) + "</p>" +
      '<h1 class="page-title">' + esc(data.title) + "</h1>" +
      '<p class="page-lead">' + esc(data.lead) + "</p>" +
      whyHTML(data.why) +
      metricsHTML(data.metrics) +
      workloadHTML(data.workload, state.curve) +
      capacityHTML(data.capacity, state.curve) +
      bandwidthHTML(data.bandwidth) +
      tokensHTML(data.tokens, state.model) +
      breakevenHTML(data.breakeven, state.model) +
      methodHTML(data.method) +
      calcHTML(data.calc) +
      codeHTML(data.codeSection, data.simOutput) +
      checkHTML(data.check);

    mountCalc(el.querySelector("#kve-calc"), data.calc);
    const codeEl = el.querySelector("#kve-sim-code");
    if (codeEl && LK.codeview && data.simCode) LK.codeview.mount(codeEl, data.simCode.lines);
  };

  /* -------------------------------------------------------------- sections */

  function whyHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<div class="kve-questions">' +
      arr(sec.questions).map((q, i) =>
        '<div class="kve-question"><span class="kve-no">Q' + (i + 1) + "</span><b>" + esc(q.q) +
        '</b><p>' + esc(q.a) + "</p></div>"
      ).join("") + "</div>" +
      subhead("四个变量") +
      table(["变量", "在哪里", "改变什么"], arr(sec.levers).map((x) => [bold(x.name), x.where, x.how]), "kve-lever-table") +
      subhead("评估原则") +
      list(sec.principles, "kve-list") +
      subhead("和前面章节的关系") +
      list(sec.relation, "kve-list") +
      note(sec.note);
  }

  function metricsHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      table(["指标", "定义 / 口径"], arr(sec.defs).map((x) => [bold(x.name), x.def]), "kve-def-table") +
      callout("TTFT 分解", sec.formula) +
      subhead("报告时至少带上这些") +
      table(["要报的量", "为什么"], arr(sec.report).map((x) => [bold(x.item), x.why]), "kve-report-table") +
      note(sec.note);
  }

  function workloadHTML(sec, curve) {
    sec = sec || {};
    const syn = sec.synthetic || {};
    return sectionHead(sec) +
      '<div class="kve-cards">' +
      arr(sec.kinds).map((k) =>
        '<div class="kve-card"><b>' + esc(k.name) + '</b><p class="kve-pattern">' + esc(k.pattern) +
        '</p><p>' + esc(k.impact) + "</p></div>"
      ).join("") + "</div>" +
      subhead("真实 trace 与合成 trace") +
      table(["trace", "形状", "用途", "注意"], arr(sec.traces).map((t) => [bold(t.name), t.shape, t.use, t.caution]), "kve-trace-table") +
      subhead("本章合成 trace 与命中曲线") +
      note(syn.lead) +
      list(syn.params, "kve-list") +
      hitTable(curve, "kve-hit-table") +
      note(syn.note) +
      subhead("控制变量") +
      list(sec.controls, "kve-list") +
      note(sec.note);
  }

  function hitTable(curve, cls) {
    return '<div class="table-wrap"><table class="tagtable ' + cls + '"><thead><tr>' +
      "<th>host memory</th><th>可放 prompt 数</th><th>容量占比</th><th>命中率</th>" +
      "</tr></thead><tbody>" +
      arr(curve).map((p) =>
        "<tr><td><b>" + fmtInt(p.gb) + " GB</b></td><td>" + fmtInt(p.cap) + "</td><td>" +
        (p.cap / state.model.prompts * 100).toFixed(1) + "%</td><td>" + (p.hit * 100).toFixed(1) + "%</td></tr>"
      ).join("") + "</tbody></table></div>";
  }

  function capacityHTML(sec, curve) {
    sec = sec || {};
    return sectionHead(sec) +
      '<ul class="kve-formula-list">' + arr(sec.math).map((x) => "<li>" + esc(x) + "</li>").join("") + "</ul>" +
      hitTable(curve, "kve-hit-table") +
      subhead("容量账说明了什么") +
      list(sec.findings, "kve-list") +
      note(sec.note);
  }

  function bandwidthHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      subhead("链路与有效带宽（量级）") +
      table(["链路", "带宽", "在 KV 路径里的角色"], arr(sec.links).map((x) => [bold(x.link), x.bw, x.role]), "kve-link-table") +
      subhead("三条数据路径") +
      '<div class="kve-cards">' +
      arr(sec.paths).map((p) =>
        '<div class="kve-card"><b>' + esc(p.name) + '</b><p class="kve-path">' + esc(p.path) + "</p><p>" + esc(p.note) + "</p></div>"
      ).join("") + "</div>" +
      subhead(sec.loadTitle || "加载 vs 重算") +
      table(
        ["prompt", "KV", "load@25", "load@50", "load@100", "prefill@8K", "prefill@30K", "prefill@60K"],
        arr(sec.loadRows).map((r) => [bold(r.prompt), r.kv, r.load25, r.load50, r.load100, r.prefill8, r.prefill30, r.prefill60]),
        "kve-load-table"
      ) +
      note(sec.loadNote) +
      subhead(sec.breakevenTitle || "回本带宽") +
      table(["prefill 速度", "回本带宽"], arr(sec.breakevenRows).map((r) => [bold(r.prefill), r.bw]), "kve-be-table") +
      note(sec.breakevenNote) +
      subhead(sec.budgetTitle || "网络带宽预算") +
      table(["prompt", "QPS", "所需带宽", "最小链路（线速下限）"], arr(sec.budgetRows).map((r) => [bold(r.prompt), r.qps, r.need, r.link]), "kve-budget-table") +
      note(sec.budgetNote) +
      subhead("怎么选 200G/400G、PCIe 5/6") +
      list(sec.decisions, "kve-list") +
      note(sec.note);
  }

  function tokensHTML(sec, model) {
    sec = sec || {};
    return sectionHead(sec) +
      subhead("四个上限") +
      table(["上限", "公式", "含义"], arr(sec.caps).map((c) => [bold(c.name), c.formula, c.meaning]), "kve-caps-table") +
      note(sec.capsNote) +
      subhead("host memory → TTFT 与 tokens/s（base 链路，模型）") +
      table(
        ["host", "hit", "LM TTFT", "LM tok/s", "LM 瓶颈", "MC TTFT", "MC tok/s", "MC P:D", "MC 瓶颈"],
        arr(sec.sweepRows).map((r) => [bold(r.host + " GB"), r.hit, r.lm_ttft, r.lm_tok, r.lm_bn, r.mc_ttft, r.mc_tok, r.mc_pd, r.mc_bn]),
        "kve-sweep-table"
      ) +
      note("TTFT 单位 ms；tokens/s 为输出 token 聚合上限；瓶颈 prefill/decode 为模型标签。base：prefill " + fmtInt(model.prefillTokS) + " tok/s/GPU、decode " + fmtInt(model.decodeTokS) + " tok/s/GPU、PCIe " + model.pcieGbps + " GB/s、TE " + model.teGbps + " GB/s、H=0...500 GB。") +
      subhead("瓶颈怎么移动") +
      list(sec.findings, "kve-list") +
      note(sec.note);
  }

  function breakevenHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      callout("单请求与系统门槛", sec.rule) +
      table(["prefill 速度", "回本带宽", "含义"], arr(sec.rows).map((r) => [bold(r.prefill), r.bw, r.meaning]), "kve-be2-table") +
      subhead("不再有成本收益的典型情况") +
      '<div class="kve-conditions">' +
      arr(sec.conditions).map((c, i) =>
        '<div class="kve-condition"><span class="kve-no">' + String(i + 1).padStart(2, "0") + "</span><b>" + esc(c.name) +
        "</b><p>" + esc(c.detail) + "</p></div>"
      ).join("") + "</div>" +
      subhead("TCO 怎么算") +
      list(sec.tco, "kve-list") +
      subhead("决策清单") +
      '<ol class="kve-checklist">' + arr(sec.checklist).map((x) => "<li>" + esc(x) + "</li>").join("") + "</ol>" +
      note(sec.note);
  }

  function methodHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      subhead("实验步骤") +
      '<ol class="kve-steps">' + arr(sec.steps).map((x) => "<li>" + esc(x) + "</li>").join("") + "</ol>" +
      subhead("工具与命令（2026-12 官方文档口径）") +
      '<div class="kve-tools">' +
      arr(sec.tools).map((t) =>
        '<div class="kve-tool"><b>' + esc(t.name) + "</b><p>" + esc(t.what) + '</p><p class="kve-tool-note">' + esc(t.note) + "</p></div>"
      ).join("") + "</div>" +
      subhead("变量矩阵：一次只改一个") +
      table(["变量", "取值", "看什么"], arr(sec.matrix).map((m) => [bold(m.variable), m.values, m.why]), "kve-matrix-table") +
      subhead("报告模板") +
      '<ul class="kve-report">' + arr(sec.report).map((x) => "<li>" + esc(x) + "</li>").join("") + "</ul>" +
      subhead("LMCache vs Mooncake：评估侧重点") +
      table(
        ["系统", "定位", "host memory 范围", "网络路径", "重点改什么", "重点看什么", "主要风险"],
        arr(sec.systems).map((s) => [bold(s.system), s.role, s.memory, s.network, s.vary, s.watch, s.risk]),
        "kve-systems-table"
      ) +
      subhead("常见坑") +
      list(sec.pitfalls, "kve-list") +
      note(sec.note);
  }

  function calcHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) + '<div id="kve-calc" class="kve-calc-host"></div>' + note(sec.note);
  }

  function codeHTML(sec, simOutput) {
    sec = sec || {};
    return sectionHead(sec) +
      '<pre class="train-run"><code>' + esc(sec.run) + "</code></pre>" +
      '<ul class="train-rules">' + arr(sec.notes).map((n) => "<li>" + esc(n) + "</li>").join("") + "</ul>" +
      '<div class="train-code-head"><span>' + esc(sec.file) + "</span><span>纯 Python · 可运行</span></div>" +
      '<div class="train-code" id="kve-sim-code"></div>' +
      '<h3 class="sec-sub">示例输出</h3>' +
      '<pre class="train-run"><code>' + esc(simOutput || "") + "</code></pre>" +
      note(sec.note);
  }

  function checkHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<ul class="train-rules train-checklist">' + arr(sec.checklist).map((c) => "<li>" + esc(c) + "</li>").join("") + "</ul>" +
      arr(sec.questions).map((q) => details(q.q, q.a)).join("") +
      refsHTML(sec);
  }

  function refsHTML(sec) {
    const refs = arr(sec.refs);
    if (!refs.length) return "";
    return '<h3 class="sec-sub">来源</h3><ol class="kve-refs">' +
      refs.map((r) =>
        '<li><a href="' + esc(r.url) + '" target="_blank" rel="noopener noreferrer">' + esc(r.label) +
        '</a><span class="kve-ref-url">' + esc(r.url) + "</span><p>" + esc(r.note) + "</p></li>"
      ).join("") + "</ol>" + (sec.refsNote ? note(sec.refsNote) : "");
  }

  /* ----------------------------------------------------------- model + UI */

  function sanitizeModel(m) {
    m = m || {};
    const pos = (v, f) => (isFinite(Number(v)) && Number(v) > 0 ? Number(v) : f);
    return {
      kvKiB: pos(m.kvKiB, 96),
      promptTok: pos(m.promptTok, 8590),
      outputTok: pos(m.outputTok, 182),
      prefillTokS: pos(m.prefillTokS, 8000),
      decodeTokS: pos(m.decodeTokS, 2400),
      pcieGbps: pos(m.pcieGbps, 25),
      teGbps: pos(m.teGbps, 87),
      totalGpus: Math.max(2, Math.round(pos(m.totalGpus, 8))),
      prompts: Math.max(1, Math.round(pos(m.prompts, 500))),
    };
  }

  function hitAt(gb) {
    // Hit rate is a function of how many prompts fit (capacity), not of GB
    // linearly: once capacity reaches the whole working set (422.2 GB here,
    // cap=500) the curve is flat. Interpolate over `cap`, and clamp to the
    // full-working-set endpoint when cap >= prompts.
    const curve = state.curve;
    if (!curve.length) return 0;
    const cap = capAt(gb, state.model);
    if (cap >= state.model.prompts) return curve[curve.length - 1].hit;
    if (cap <= 0) return curve[0].hit;
    for (let i = 0; i < curve.length - 1; i++) {
      const a = curve[i], b = curve[i + 1];
      if (cap <= b.cap) {
        const span = b.cap - a.cap;
        if (span <= 0) return b.hit;
        const t = (cap - a.cap) / span;
        return a.hit + t * (b.hit - a.hit);
      }
    }
    return curve[curve.length - 1].hit;
  }

  function capAt(gb, model) {
    return Math.min(Math.floor((gb * 1e9) / (model.promptTok * model.kvKiB * 1024)), model.prompts);
  }

  function minCap(caps) {
    let key = "prefill", val = Infinity;
    for (const k of Object.keys(caps)) {
      if (caps[k] < val) { key = k; val = caps[k]; }
    }
    return { key, val };
  }

  function lmCalc(hit, prefill, pcie, model) {
    // LMCache archetype: 8 colocated GPUs share prefill and decode time, so a
    // request consumes prefill_s + decode_s of GPU time. Host->GPU loading is
    // a separate PCIe cap (optimistic: it may overlap with compute).
    const promptBytes = model.promptTok * model.kvKiB * 1024;
    const missS = (model.promptTok * (1 - hit)) / prefill;
    const loadS = (hit * promptBytes) / (pcie * 1e9);
    const decodeS = model.outputTok / model.decodeTokS;
    const sharedCap = model.totalGpus / (missS + decodeS);
    const hostCap = hit > 0 ? (model.totalGpus * pcie * 1e9) / (hit * promptBytes) : Infinity;
    const reqS = Math.min(sharedCap, hostCap);
    const bottleneck = hostCap < sharedCap ? "host-load" : (missS >= decodeS ? "prefill" : "decode");
    return {
      ttftMs: (missS + loadS) * 1000,
      missMs: missS * 1000,
      loadMs: loadS * 1000,
      xferMs: 0,
      reqS,
      tokS: reqS * model.outputTok,
      bottleneck,
      p: model.totalGpus,
      d: 0,
    };
  }

  function mcCalc(hit, prefill, pcie, te, model) {
    const promptBytes = model.promptTok * model.kvKiB * 1024;
    const missS = (model.promptTok * (1 - hit)) / prefill;
    const loadS = (hit * promptBytes) / (pcie * 1e9);
    const xferS = promptBytes / (te * 1e9);
    let best = null;
    for (let p = 1; p < model.totalGpus; p++) {
      const d = model.totalGpus - p;
      const caps = {
        prefill: hit < 1 ? (p * prefill) / (model.promptTok * (1 - hit)) : Infinity,
        decode: (d * model.decodeTokS) / model.outputTok,
        "host-load": hit > 0 ? (p * pcie * 1e9) / (hit * promptBytes) : Infinity,
        "pd-transfer": (te * 1e9) / promptBytes,
      };
      const m = minCap(caps);
      const nonTe = Math.min(caps.prefill, caps.decode, caps["host-load"]);
      if (!best || m.val > best.reqS + 1e-9 || (Math.abs(m.val - best.reqS) <= 1e-9 && nonTe > best.nonTe + 1e-9)) {
        best = { reqS: m.val, bottleneck: m.key, p, d, nonTe };
      }
    }
    return {
      ttftMs: (missS + loadS + xferS) * 1000,
      missMs: missS * 1000,
      loadMs: loadS * 1000,
      xferMs: xferS * 1000,
      reqS: best.reqS,
      tokS: best.reqS * model.outputTok,
      bottleneck: best.bottleneck,
      p: best.p,
      d: best.d,
    };
  }

  const BN_LABEL = {
    prefill: "预填充",
    decode: "解码",
    "host-load": "host→GPU",
    "pd-transfer": "P→D 网络",
  };

  function mountCalc(host, calcSec) {
    if (!host) return;
    calcSec = calcSec || {};
    const model = state.model;
    const pcieOpts = arr(calcSec.pcieOptions);
    const pfOpts = arr(calcSec.prefillOptions);
    const teOpts = arr(calcSec.teOptions);
    if (!pcieOpts.some((o) => Number(o.gbps) === state.pcieGbps)) state.pcieGbps = Number(pcieOpts[0] && pcieOpts[0].gbps) || 25;
    if (!pfOpts.some((o) => Number(o.value) === state.prefillTokS)) state.prefillTokS = Number(pfOpts[0] && pfOpts[0].value) || 8000;
    if (!teOpts.some((o) => Number(o.gbps) === state.teGbps)) state.teGbps = Number(teOpts[0] && teOpts[0].gbps) || 87;

    host.innerHTML =
      '<div class="kve-controls">' +
      '<label class="kve-field kve-field-wide"><span>host memory（L1 / Store DRAM）</span>' +
      '<span class="kve-range"><input type="range" data-kve="hostGb" min="0" max="500" step="4" value="' + state.hostGb +
      '" aria-label="host memory GB"><b data-kve="hostval">' + state.hostGb + " GB</b></span></label>" +
      '<label class="kve-field"><span>PCIe / GPU（host→GPU）</span><select data-kve="pcieGbps" aria-label="PCIe 代际">' +
      pcieOpts.map((o) => option(o.gbps, o.label, state.pcieGbps)).join("") + "</select></label>" +
      '<label class="kve-field"><span>prefill 速度</span><select data-kve="prefillTokS" aria-label="prefill 速度">' +
      pfOpts.map((o) => option(o.value, o.label, state.prefillTokS)).join("") + "</select></label>" +
      '<label class="kve-field"><span>Mooncake TE / 网络</span><select data-kve="teGbps" aria-label="Transfer Engine 带宽">' +
      teOpts.map((o) => option(o.gbps, o.label, state.teGbps)).join("") + "</select></label>" +
      "</div>" +
      '<div class="kve-presets">' +
      arr(calcSec.presets).map((p) => '<button type="button" class="kve-preset" data-kve-preset="' + p.gb + '">' + esc(p.label) + "</button>").join("") +
      "</div>" +
      '<div id="kve-calc-out" aria-live="polite"></div>';

    const onInput = (e) => {
      const t = e.target;
      if (!t || !t.dataset || !t.dataset.kve) return;
      const key = t.dataset.kve;
      if (key === "hostGb") state.hostGb = Number(t.value);
      else if (key === "pcieGbps") state.pcieGbps = Number(t.value);
      else if (key === "prefillTokS") state.prefillTokS = Number(t.value);
      else if (key === "teGbps") state.teGbps = Number(t.value);
      else return;
      const hv = host.querySelector('[data-kve="hostval"]');
      if (hv) hv.textContent = state.hostGb + " GB";
      updateCalc(host);
    };
    host.addEventListener("input", onInput);
    host.addEventListener("change", onInput);
    host.querySelectorAll("[data-kve-preset]").forEach((b) =>
      b.addEventListener("click", () => {
        state.hostGb = Number(b.dataset.kvePreset);
        const r = host.querySelector('[data-kve="hostGb"]');
        if (r) r.value = state.hostGb;
        const hv = host.querySelector('[data-kve="hostval"]');
        if (hv) hv.textContent = state.hostGb + " GB";
        updateCalc(host);
      })
    );
    updateCalc(host);
  }

  function updateCalc(host) {
    const out = host.querySelector("#kve-calc-out");
    if (!out) return;
    const model = state.model;
    const hit = hitAt(state.hostGb);
    const cap = capAt(state.hostGb, model);
    const lm = lmCalc(hit, state.prefillTokS, state.pcieGbps, model);
    const mc = mcCalc(hit, state.prefillTokS, state.pcieGbps, state.teGbps, model);
    const breakEven = (model.kvKiB * 1024 * state.prefillTokS) / 1e9;
    const promptBytes = model.promptTok * model.kvKiB * 1024;
    const loadMsAtPcie = (hit * promptBytes) / (state.pcieGbps * 1e9) * 1000;
    const xferMsAtTe = promptBytes / (state.teGbps * 1e9) * 1000;

    const card = (title, r, note) =>
      '<div class="kve-result-card kve-result-' + (title.indexOf("LMCache") === 0 ? "lm" : "mc") + '">' +
      "<h4>" + esc(title) + "</h4>" +
      '<div class="kve-big"><span>TTFT</span><b>' + r.ttftMs.toFixed(1) + " ms</b></div>" +
      '<div class="kve-breakdown">' +
      "<span>未命中 prefill " + r.missMs.toFixed(1) + " ms</span>" +
      "<span>命中加载 " + r.loadMs.toFixed(1) + " ms</span>" +
      (r.xferMs > 0 ? "<span>P→D 交接 " + r.xferMs.toFixed(1) + " ms</span>" : "") +
      "</div>" +
      '<div class="kve-result-grid">' +
      '<div><span>req/s</span><b>' + r.reqS.toFixed(2) + "</b></div>" +
      '<div><span>输出 tokens/s</span><b>' + Math.round(r.tokS).toLocaleString("en-US") + "</b></div>" +
      '<div><span>瓶颈</span><b>' + esc(BN_LABEL[r.bottleneck] || r.bottleneck) + "</b></div>" +
      (r.xferMs > 0 ? '<div><span>最优 P:D</span><b>' + r.p + ":" + r.d + "</b></div>" : "") +
      "</div>" +
      (note ? '<p class="kve-result-note">' + esc(note) + "</p>" : "") +
      "</div>";

    const rows = state.curve.map((p) => {
      const l = lmCalc(p.hit, state.prefillTokS, state.pcieGbps, model);
      const m = mcCalc(p.hit, state.prefillTokS, state.pcieGbps, state.teGbps, model);
      const on = Math.abs(p.gb - state.hostGb) < 0.5 ? ' class="on"' : "";
      return "<tr" + on + "><td><b>" + p.gb + " GB</b></td><td>" + (p.hit * 100).toFixed(1) + "%</td><td>" +
        l.ttftMs.toFixed(1) + "</td><td>" + m.ttftMs.toFixed(1) + "</td><td>" +
        Math.round(l.tokS).toLocaleString("en-US") + "</td><td>" +
        Math.round(m.tokS).toLocaleString("en-US") + "</td></tr>";
    }).join("");

    out.innerHTML =
      '<div class="compare kve-compare">' +
      stat("命中率", (hit * 100).toFixed(1) + "%", "工作集 " + model.prompts + " × " + (promptBytes / 1e9).toFixed(3) + " GB = " + (model.prompts * promptBytes / 1e9).toFixed(1) + " GB") +
      stat("可放 prompt", cap + " / " + model.prompts, "容量占比 " + (cap / model.prompts * 100).toFixed(1) + "%（H=" + state.hostGb + " GB）") +
      stat("回本带宽", breakEven.toFixed(2) + " GB/s", "96 KiB/token × " + fmtInt(state.prefillTokS) + " tok/s") +
      stat("命中加载 / P→D", loadMsAtPcie.toFixed(1) + " / " + xferMsAtTe.toFixed(1) + " ms", "PCIe " + state.pcieGbps + " GB/s · TE " + state.teGbps + " GB/s") +
      "</div>" +
      '<div class="kve-results">' +
      card("LMCache · 同置 8 卡（共享 GPU）", lm, "8 卡共享 prefill/decode 时间；PCIe/NVLink 加载，无 P→D 交接。远端 L2/PD 的网络预算另算。") +
      card("Mooncake · 8 卡自动 P:D", mc, "P→D 必传整段 prompt KV；P:D 由模型按当前命中率/链路选，真实调度器会不同。") +
      "</div>" +
      '<h3 class="sec-sub">host memory 扫描（当前 PCIe / prefill / TE）</h3>' +
      '<div class="table-wrap"><table class="tagtable kve-sweep"><thead><tr>' +
      "<th>host</th><th>命中率</th><th>LM TTFT (ms)</th><th>MC TTFT (ms)</th><th>LM tok/s</th><th>MC tok/s</th>" +
      "</tr></thead><tbody>" + rows + "</tbody></table></div>" +
      '<p class="note kve-verdict">当前 H=' + state.hostGb + " GB、命中率 " + (hit * 100).toFixed(1) + "%；回本带宽 " +
      breakEven.toFixed(2) + " GB/s；PCIe=" + state.pcieGbps + " GB/s、" + (state.pcieGbps >= breakEven ? "高于" : "低于") +
      "回本带宽；TE=" + state.teGbps + " GB/s。LMCache TTFT " + lm.ttftMs.toFixed(1) + " ms、瓶颈 " +
      (BN_LABEL[lm.bottleneck] || lm.bottleneck) + "；Mooncake TTFT " + mc.ttftMs.toFixed(1) + " ms、瓶颈 " +
      (BN_LABEL[mc.bottleneck] || mc.bottleneck) + "。这是合成 trace + 8 GPU 的教学模型，不是 benchmark；真实系统用目标 trace/硬件实测。</p>";
  }

  /* ------------------------------------------------------------- helpers */

  function sectionHead(sec) {
    sec = sec || {};
    return '<h2 class="sec-title">' + esc(sec.title) + "</h2>" +
      '<p class="page-lead">' + esc(sec.lead) + "</p>";
  }

  function subhead(text) {
    return text ? '<h3 class="sec-sub">' + esc(text) + "</h3>" : "";
  }

  function note(text) {
    return text ? '<p class="note">' + esc(text) + "</p>" : "";
  }

  function callout(title, text) {
    if (!title && !text) return "";
    return '<div class="kve-callout"><b>' + esc(title || "") + "</b><p>" + esc(text || "") + "</p></div>";
  }

  function list(items, cls) {
    return '<ul class="' + (cls || "kve-list") + '">' +
      arr(items).map((x) => "<li>" + esc(x) + "</li>").join("") + "</ul>";
  }

  function bold(text) {
    return { html: "<b>" + esc(text) + "</b>" };
  }

  function table(headers, rows, cls) {
    return '<div class="table-wrap"><table class="tagtable ' + (cls || "") + '"><thead><tr>' +
      arr(headers).map((h) => "<th>" + esc(h) + "</th>").join("") +
      "</tr></thead><tbody>" +
      arr(rows).map((row) =>
        "<tr>" + arr(row).map((cell) => {
          const html = cell && typeof cell === "object" && cell.html !== undefined ? cell.html : esc(cell);
          return "<td>" + html + "</td>";
        }).join("") + "</tr>"
      ).join("") +
      "</tbody></table></div>";
  }

  function details(q, a) {
    return '<details class="thinkbox"><summary>' + esc(q) + "</summary><p>" + esc(a) + "</p></details>";
  }

  function option(value, label, current) {
    return '<option value="' + esc(value) + '"' +
      (String(value) === String(current) ? " selected" : "") + ">" + esc(label) + "</option>";
  }

  function stat(label, value, sub) {
    return '<div class="stat"><div class="stat-label">' + esc(label) + '</div><div class="stat-value">' +
      value + '</div><div class="stat-sub">' + esc(sub) + "</div></div>";
  }

  function arr(x) {
    return Array.isArray(x) ? x : [];
  }

  function clamp(n, lo, hi) {
    return Math.max(lo, Math.min(hi, n));
  }

  function fmtInt(n) {
    return Math.round(Number(n) || 0).toLocaleString("en-US");
  }

  function esc(s) {
    if (s === null || s === undefined) return "";
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
})();
