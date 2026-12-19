/* Document chapter: Mooncake — KVCache-centric serving, FAST'25 paper vs
 * 2026 infrastructure, Transfer Engine, Mooncake Store, Conductor, PD ratio.
 *
 * Content lives in web/tools/mooncake.json; example/mooncake_sim.py is injected
 * by build.py as data.simCode + data.simOutput.
 *
 * One interactive (ids deliberately prefixed mc-):
 *   calc — P/D ratio x cache-hit calculator: KV bytes, prefill GPU seconds,
 *   cache load / P→D transfer, serialized TTFT, throughput caps, P:D balance,
 *   break-even bandwidth and a hit-rate sweep. It recalculates on input; no
 *   timers, no auto-play, so stop() is a no-op.
 */
(function () {
  const LK = (window.LK = window.LK || {});
  const M = (LK.mooncake = LK.mooncake || {});
  const state = { calc: null };
  const HIT_SWEEP = [0, 0.3, 0.5, 0.7, 0.9, 0.95];

  M.stop = function () {};

  M.render = function (el, data) {
    M.stop();
    if (!el) return;
    data = data || {};
    el.innerHTML =
      '<p class="kicker">' + esc(data.kicker) + "</p>" +
      '<h1 class="page-title">' + esc(data.title) + "</h1>" +
      '<p class="page-lead">' + esc(data.lead) + "</p>" +
      whyHTML(data.why) +
      archHTML(data.arch) +
      storeHTML(data.store) +
      transferHTML(data.transfer) +
      scheduleHTML(data.schedule) +
      reuseHTML(data.reuse) +
      calcHTML(data.calc) +
      codeHTML(data.codeSection, data.simOutput) +
      checkHTML(data.check);

    mountCalc(el.querySelector("#mc-calc"), data.calc);
    const codeEl = el.querySelector("#mc-sim-code");
    if (codeEl && LK.codeview && data.simCode) LK.codeview.mount(codeEl, data.simCode.lines);
  };

  /* ------------------------------------------------------------- sections */

  function whyHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<div class="mc-signals">' +
      arr(sec.signals).map((s) =>
        '<div class="mc-signal"><div class="mc-signal-value">' + esc(s.value) +
        '</div><div class="mc-signal-label">' + esc(s.label) +
        '</div><p class="mc-signal-detail">' + esc(s.detail) + "</p></div>"
      ).join("") + "</div>" +
      subhead("四个直觉") +
      list(sec.thesis, "mc-idea") +
      subhead("先把词说清楚") +
      table(["词", "含义"], arr(sec.terms).map((t) => [bold(t.term), t.meaning]), "mc-terms-table") +
      subhead("和前面章节的关系") +
      list(sec.relation, "mc-list") +
      note(sec.note);
  }

  function archHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<div class="mc-panel"><h3 class="sec-sub">' + esc(sec.paperTitle) + "</h3>" +
      list(sec.paper, "mc-idea") + "</div>" +
      '<div class="mc-panel"><h3 class="sec-sub">' + esc(sec.arxivTitle) + "</h3>" +
      list(sec.arxiv, "mc-idea") + "</div>" +
      '<div class="mc-panel mc-panel-now"><h3 class="sec-sub">' + esc(sec.nowTitle) + "</h3>" +
      list(sec.now, "mc-idea") + "</div>" +
      subhead("一张表看清演进") +
      table(["维度", "FAST'25 论文", "arXiv v5 技术报告", "2026 文档"], arr(sec.evolution).map((r) => [bold(r.dim), r.fast, r.arxiv, r.now]), "mc-evo-table") +
      note(sec.note);
  }

  function storeHTML(sec) {
    sec = sec || {};
    const cap = sec.capacity || {};
    const more = sec.storeMore || {};
    return sectionHead(sec) +
      '<div class="mc-cards mc-roles">' +
      arr(sec.roles).map((r) =>
        '<div class="mc-card"><div class="mc-card-head"><b>' + esc(r.name) + '</b><span class="mc-tag">' +
        esc(r.tag) + "</span></div><p>" + esc(r.detail) + "</p></div>"
      ).join("") + "</div>" +
      subhead("对象怎么读写") +
      list(sec.flow, "mc-idea") +
      subhead("存储层级：DRAM / SSD / 远端") +
      '<div class="mc-cards">' +
      arr(sec.tiers).map((t) =>
        '<div class="mc-card"><div class="mc-card-head"><b>' + esc(t.name) + '</b><span class="mc-tag">' +
        esc(t.tag) + "</span></div><p>" + esc(t.detail) + "</p></div>"
      ).join("") + "</div>" +
      subhead("副本、淘汰、lease 与 pin") +
      table(["机制", "作用"], arr(sec.policies).map((p) => [bold(p.name), p.what]), "mc-policy-table") +
      subhead("容量换算") +
      note(cap.lead) +
      table(["KV 池", "能装多少 token", "≈ 128k 上下文"], arr(cap.rows).map((r) => [bold(r.pool), r.tokens, r.contexts]), "mc-cap-table") +
      note(cap.note) +
      callout(more.title, more.text) +
      note(sec.note);
  }

  function transferHTML(sec) {
    sec = sec || {};
    const bw = sec.bandwidth || {};
    return sectionHead(sec) +
      '<div class="mc-cards">' +
      arr(sec.abstractions).map((a) =>
        '<div class="mc-card"><div class="mc-card-head"><b>' + esc(a.name) +
        '</b><span class="mc-tag">数据面抽象</span></div><p>' + esc(a.detail) + "</p></div>"
      ).join("") + "</div>" +
      '<p class="mc-para">' + esc(sec.transports) + "</p>" +
      subhead("多 NIC 聚合与拓扑感知") +
      list(sec.topology, "mc-idea") +
      subhead("带宽数字与测试口径") +
      table(["配置", "名义线速", "实测", "实测 / 名义", "相对 TCP"], arr(bw.rows).map((r) => [
        bold(r.config), r.nominal, r.measured, r.efficiency, r.vsTcp
      ]), "mc-band-table") +
      note(bw.workload) +
      note(bw.note) +
      subhead("TE 在 Mooncake 里搬什么") +
      list(sec.carries, "mc-idea") +
      note(sec.note);
  }

  function scheduleHTML(sec) {
    sec = sec || {};
    const paper = sec.paper || {};
    const now = sec.now || {};
    return sectionHead(sec) +
      list(sec.pd, "mc-idea") +
      '<div class="mc-panel"><h3 class="sec-sub">' + esc(paper.title) + "</h3>" +
      list(paper.points, "mc-idea") +
      '<h3 class="sec-sub">' + esc(paper.earlyTitle) + "</h3>" +
      list(paper.early, "mc-idea") +
      '<div class="mc-results">' +
      arr(paper.results).map((r) =>
        '<div class="mc-result"><div class="mc-result-value">' + esc(r.value) +
        '</div><div class="mc-result-label">' + esc(r.label) +
        '</div><p class="mc-result-note">' + esc(r.note) + "</p></div>"
      ).join("") + "</div>" +
      note(paper.caveat) +
      "</div>" +
      '<div class="mc-panel mc-panel-now"><h3 class="sec-sub">' + esc(now.title) + "</h3>" +
      list(now.points, "mc-idea") +
      note(now.note) +
      "</div>" +
      subhead("P:D 配比：命中率改变答案") +
      list(sec.ratio, "mc-idea") +
      note(sec.note);
  }

  function reuseHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<div class="mc-signals">' +
      arr(sec.ledger).map((s) =>
        '<div class="mc-signal"><div class="mc-signal-value">' + esc(s.value) +
        '</div><div class="mc-signal-label">' + esc(s.label) +
        '</div><p class="mc-signal-detail">' + esc(s.note) + "</p></div>"
      ).join("") + "</div>" +
      subhead("命中率 → TTFT / 吞吐（默认假设）") +
      table(sec.hitColumns, arr(sec.hitRows).map((row) => arr(row).map((cell, i) => (i === 0 ? bold(cell) : cell))), "mc-hit-table") +
      subhead("四个结论") +
      list(sec.takeaways, "mc-idea") +
      note(sec.note);
  }

  function calcHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<div id="mc-calc" class="mc-calc-host"></div>' +
      note(sec.note);
  }

  function codeHTML(sec, simOutput) {
    sec = sec || {};
    return sectionHead(sec) +
      '<pre class="train-run"><code>' + esc(sec.run) + "</code></pre>" +
      '<ul class="train-rules">' + arr(sec.notes).map((n) => "<li>" + esc(n) + "</li>").join("") + "</ul>" +
      '<div class="train-code-head"><span>' + esc(sec.file) + "</span><span>纯 Python · 可运行</span></div>" +
      '<div class="train-code" id="mc-sim-code"></div>' +
      '<h3 class="sec-sub">示例输出</h3>' +
      '<pre class="train-run"><code>' + esc(simOutput || "") + "</code></pre>" +
      note(sec.note);
  }

  function checkHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<ul class="train-rules train-checklist">' +
      arr(sec.checklist).map((c) => "<li>" + esc(c) + "</li>").join("") + "</ul>" +
      arr(sec.questions).map((q) => details(q.q, q.a)).join("") +
      refsHTML(sec);
  }

  function refsHTML(sec) {
    const refs = arr(sec.refs);
    if (!refs.length) return "";
    return '<h3 class="sec-sub">来源</h3><ol class="mc-refs">' +
      refs.map((r) =>
        '<li><a href="' + esc(r.url) + '" target="_blank" rel="noopener noreferrer">' + esc(r.label) +
        '</a><span class="mc-ref-url">' + esc(r.url) + "</span><p>" + esc(r.note) + "</p></li>"
      ).join("") +
      "</ol>" + (sec.refsNote ? note(sec.refsNote) : "");
  }

  /* -------------------------------------------------------- P/D calculator */

  function sanitize(c) {
    c = c || {};
    const pos = (v, fallback) => {
      const n = Number(v);
      return isFinite(n) && n > 0 ? n : fallback;
    };
    return {
      prompt: Math.max(1, Math.round(pos(c.prompt, 8590))),
      output: Math.max(1, Math.round(pos(c.output, 182))),
      kvKiB: pos(c.kvKiB, 96),
      prefillTokS: pos(c.prefillTokS, 8000),
      decodeTokS: pos(c.decodeTokS, 2400),
      linkGBps: pos(c.linkGBps, 87),
      pGpus: Math.max(1, Math.round(pos(c.pGpus, 10))),
      dGpus: Math.max(1, Math.round(pos(c.dGpus, 10))),
      hit: Math.max(0, Math.min(0.95, Number(c.hit) || 0)),
    };
  }

  function compute(c) {
    const kvBytes = c.kvKiB * 1024;
    const fullKv = c.prompt * kvBytes;
    const outputKv = c.output * kvBytes;
    const uncached = c.prompt * (1 - c.hit);
    const prefillS = uncached / c.prefillTokS;
    const loadS = (c.hit * fullKv) / (c.linkGBps * 1e9);
    const pdS = fullKv / (c.linkGBps * 1e9);
    const ttftS = prefillS + loadS + pdS;
    const decodeS = c.output / c.decodeTokS;
    const ratio = decodeS > 0 ? prefillS / decodeS : 0;
    const pCap = prefillS > 0 ? c.pGpus / prefillS : Infinity;
    const dCap = decodeS > 0 ? c.dGpus / decodeS : Infinity;
    const cap = Math.min(pCap, dCap);
    return {
      fullKv, outputKv, uncached, prefillS, loadS, pdS, ttftS, decodeS,
      ratio, pCap, dCap, cap,
      bound: pCap <= dCap ? "prefill" : "decode",
      breakeven: (kvBytes * c.prefillTokS) / 1e9,
    };
  }

  function defaultsOf(calcSec) {
    const d = (calcSec && calcSec.defaults) || {};
    return sanitize({
      prompt: d.prompt, output: d.output, kvKiB: d.kvKiB,
      prefillTokS: d.prefillTokS, decodeTokS: d.decodeTokS,
      linkGBps: d.linkGBps, pGpus: d.pGpus, dGpus: d.dGpus,
      hit: typeof d.hit === "number" ? d.hit : 0.5,
    });
  }

  function ensureCalc(calcSec) {
    if (!state.calc) state.calc = defaultsOf(calcSec);
    return state.calc;
  }

  function mountCalc(host, calcSec) {
    if (!host) return;
    calcSec = calcSec || {};
    const c = ensureCalc(calcSec);
    const linkOpts = arr(calcSec.linkOptions).length
      ? arr(calcSec.linkOptions)
      : [{ value: 87, label: "87 GB/s · 4×200 Gbps RoCE（官方 benchmark）" }];
    if (!linkOpts.some((o) => Number(o.value) === Number(c.linkGBps))) c.linkGBps = Number(linkOpts[0].value);
    const hitPct = Math.round(c.hit * 100);
    host.innerHTML =
      '<div class="mc-controls">' +
      field("prompt tokens", '<input type="number" inputmode="numeric" data-mc="prompt" min="1" max="200000" step="1" value="' + esc(c.prompt) + '">') +
      field("output tokens", '<input type="number" inputmode="numeric" data-mc="output" min="1" max="100000" step="1" value="' + esc(c.output) + '">') +
      field("KV KiB/token", '<input type="number" inputmode="decimal" data-mc="kvKiB" min="1" max="4096" step="1" value="' + esc(c.kvKiB) + '">') +
      field("prefill tok/s/GPU", '<input type="number" inputmode="numeric" data-mc="prefillTokS" min="1" step="100" value="' + esc(c.prefillTokS) + '">') +
      field("decode tok/s/GPU", '<input type="number" inputmode="numeric" data-mc="decodeTokS" min="1" step="100" value="' + esc(c.decodeTokS) + '">') +
      field("链路带宽", '<select data-mc="linkGBps">' +
        linkOpts.map((o) => option(o.value, o.label, c.linkGBps)).join("") + "</select>") +
      field("prefill GPU 数", '<input type="number" inputmode="numeric" data-mc="pGpus" min="1" max="512" step="1" value="' + esc(c.pGpus) + '">') +
      field("decode GPU 数", '<input type="number" inputmode="numeric" data-mc="dGpus" min="1" max="512" step="1" value="' + esc(c.dGpus) + '">') +
      field("前缀命中率 h", '<span class="mc-range"><input type="range" data-mc="hit" min="0" max="95" step="1" value="' + hitPct + '" aria-label="前缀命中率"><b data-mc-hitval>' + hitPct + "%</b></span>") +
      "</div>" +
      '<div id="mc-calc-out"></div>';

    const onInput = (e) => {
      const t = e.target;
      if (!t || !t.dataset || !t.dataset.mc) return;
      const key = t.dataset.mc;
      if (key === "hit") c.hit = Math.max(0, Math.min(0.95, Number(t.value) / 100));
      else if (key === "linkGBps") c.linkGBps = Number(t.value);
      else c[key] = Number(t.value);
      const hv = host.querySelector("[data-mc-hitval]");
      if (hv) hv.textContent = Math.round(c.hit * 100) + "%";
      updateCalc(host, c);
    };
    host.addEventListener("input", onInput);
    host.addEventListener("change", onInput);
    updateCalc(host, c);
  }

  function updateCalc(host, c) {
    const out = host.querySelector("#mc-calc-out");
    if (!out) return;
    const cfg = sanitize(c);
    const r = compute(cfg);
    const maxCap = Math.max(r.pCap, r.dCap);
    const pct = (v) => (isFinite(maxCap) && maxCap > 0 ? Math.max(1, (v / maxCap) * 100) : 50);
    const rows = HIT_SWEEP.map((h) => {
      const rowCfg = Object.assign({}, cfg, { hit: h });
      const x = compute(rowCfg);
      return { h, prefillS: x.prefillS, ratio: x.ratio, cap: x.cap, bound: x.bound };
    });
    out.innerHTML =
      '<div class="compare mc-compare">' +
      stat("单请求 KV", fmtGB(r.fullKv), "prompt " + fmtInt(cfg.prompt) + " × " + fmtNum(cfg.kvKiB) + " KiB；输出 KV " + fmtMB(r.outputKv)) +
      stat("未命中 prefill", fmtInt(r.uncached) + " tokens", r.prefillS.toFixed(3) + " GPU 秒 · " + fmtInt(cfg.prefillTokS) + " tok/s/GPU") +
      stat("缓存 KV 加载", fmtMs(r.loadS), "h × prompt KV / 链路 " + fmtNum(cfg.linkGBps) + " GB/s") +
      stat("P→D 传输", fmtMs(r.pdS), "整段 prompt KV / 链路带宽") +
      stat("TTFT 估算", fmtTTFT(r.ttftS), "prefill + 加载 + 传输（串行；可被重叠）") +
      stat("吞吐上限", '<span class="mc-tone ' + r.bound + '">' + fmtRate(r.cap) + "</span>",
        cfg.pGpus + "P+" + cfg.dGpus + "D；先撞上 " + (r.bound === "prefill" ? "prefill" : "decode") + " 池") +
      stat("P:D 平衡比", fmtRatio(r.ratio), "同请求率下需要的 P:D；>1 表示 prefill 更重") +
      stat("回本带宽", r.breakeven.toFixed(3) + " GB/s", "低于它，搬 KV 比重算慢（不含排队/控制开销）") +
      "</div>" +
      '<div class="mc-bars">' +
      bar("prefill 容量", r.pCap, pct(r.pCap), "prefill") +
      bar("decode 容量", r.dCap, pct(r.dCap), "decode") +
      "</div>" +
      '<p class="note mc-verdict">当前 ' + cfg.pGpus + "P+" + cfg.dGpus + "D：prefill 容量 " + fmtRate(r.pCap) +
      "、decode 容量 " + fmtRate(r.dCap) + "；瓶颈是 " + (r.bound === "prefill" ? "prefill 池" : "decode 池") +
      "。实心条按两条容量中较大值归一化，短的那条是瓶颈。</p>" +
      '<h3 class="sec-sub">命中率扫描（其余参数保持不变）</h3>' +
      '<div class="table-wrap"><table class="tagtable mc-sweep"><thead><tr>' +
      "<th>命中率</th><th>prefill GPU 秒</th><th>P:D 平衡比</th><th>吞吐上限</th><th>瓶颈</th>" +
      "</tr></thead><tbody>" +
      rows.map((row) => {
        const on = Math.abs(row.h - cfg.hit) < 0.005 ? ' class="on"' : "";
        return "<tr" + on + "><td><b>" + Math.round(row.h * 100) + "%</b></td><td>" +
          fmtSec(row.prefillS) + "</td><td>" + fmtRatio(row.ratio) + "</td><td>" +
          fmtRate(row.cap) + "</td><td>" + (row.bound === "prefill" ? "prefill" : "decode") + "</td></tr>";
      }).join("") +
      "</tbody></table></div>";
  }

  function bar(label, value, pct, cls) {
    return '<div class="mc-bar-row"><span>' + esc(label) + '</span><div class="mc-bar-track"><i class="mc-bar-fill ' +
      cls + '" style="width:' + pct.toFixed(1) + '%"></i></div><b>' + fmtRate(value) + "</b></div>";
  }

  /* ------------------------------------------------------------- helpers */

  function sectionHead(sec) {
    sec = sec || {};
    return '<h2 class="sec-title">' + esc(sec.title) + "</h2>" +
      '<p class="page-lead">' + esc(sec.lead) + "</p>";
  }

  function subhead(text) {
    return '<h3 class="sec-sub">' + esc(text) + "</h3>";
  }

  function note(text) {
    return text ? '<p class="note">' + esc(text) + "</p>" : "";
  }

  function callout(title, text) {
    if (!title && !text) return "";
    return '<div class="mc-callout"><b>' + esc(title || "") + "</b><p>" + esc(text || "") + "</p></div>";
  }

  function list(items, cls) {
    return '<ul class="' + (cls || "mc-list") + '">' +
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

  function field(label, input) {
    return '<label class="sim-field"><span>' + esc(label) + "</span>" + input + "</label>";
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

  function fmtInt(n) {
    return Math.round(Number(n) || 0).toLocaleString("en-US");
  }

  function fmtNum(n) {
    return String(Number(n));
  }

  function fmtGB(n) {
    return (n / 1e9).toFixed(3) + " GB";
  }

  function fmtMB(n) {
    return (n / 1e6).toFixed(1) + " MB";
  }

  function fmtMs(s) {
    return (s * 1000).toFixed(2) + " ms";
  }

  function fmtSec(s) {
    return s.toFixed(3) + " s";
  }

  function fmtTTFT(s) {
    return s < 1 ? (s * 1000).toFixed(0) + " ms" : s.toFixed(3) + " s";
  }

  function fmtRate(x) {
    return isFinite(x) ? x.toFixed(1) + " req/s" : "∞";
  }

  function fmtRatio(x) {
    return isFinite(x) ? x.toFixed(2) + " : 1" : "∞";
  }

  function esc(s) {
    if (s === null || s === undefined) return "";
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
})();
