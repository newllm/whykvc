/* Document chapter: LLM evaluation — benchmarks, pass@k, harnesses and cost.
 * Content lives in web/tools/eval.json; example/eval_sim.py is injected.
 * One interactive: pass@k / Wilson CI lab. */
(function () {
  const LK = (window.LK = window.LK || {});
  const E = (LK.eval = LK.eval || {});
  const esc = (s) => String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const arr = (x) => (Array.isArray(x) ? x : []);

  const head = (sec) =>
    '<h2 class="sec-title">' + esc(sec.title) + "</h2>" +
    (sec.lead ? '<p class="lead">' + esc(sec.lead) + "</p>" : "");

  const note = (sec) => (sec.note ? '<p class="note">' + esc(sec.note) + "</p>" : "");

  function list(items) {
    return '<ul class="train-rules">' + arr(items).map((x) => "<li>" + esc(x) + "</li>").join("") + "</ul>";
  }

  function whyHTML(sec) {
    sec = sec || {};
    return head(sec) +
      '<div class="tf-grid">' +
      arr(sec.cards).map((c, i) =>
        '<div class="tf-card"><div class="tf-card-head"><span class="tf-no">0' + (i + 1) + "</span><b>" +
        esc(c.name) + '</b><span class="tf-tag">' + esc(c.tag) + "</span></div><p>" + esc(c.does) + "</p></div>"
      ).join("") +
      "</div>" + note(sec);
  }

  function mapHTML(sec) {
    sec = sec || {};
    return head(sec) +
      '<div class="table-wrap"><table class="tagtable"><thead><tr>' +
      "<th>层级</th><th>代表</th><th>测什么</th><th>成本</th><th>什么时候跑</th>" +
      "</tr></thead><tbody>" +
      arr(sec.rows).map((r) =>
        "<tr><td><b>" + esc(r.layer) + "</b></td><td>" + esc(r.benchmarks) + "</td><td>" +
        esc(r.measures) + "</td><td>" + esc(r.cost) + "</td><td>" + esc(r.when) + "</td></tr>"
      ).join("") +
      "</tbody></table></div>" + note(sec);
  }

  function factsHTML(sec) {
    const facts = arr(sec.facts);
    if (!facts.length) return "";
    return '<div class="tf-grid tf-grid-3">' +
      facts.map((f) => '<div class="tf-card"><b>' + esc(f.k) + "</b><p>" + esc(f.v) + "</p></div>").join("") +
      "</div>";
  }

  function bigcodeHTML(sec) {
    sec = sec || {};
    return head(sec) + factsHTML(sec) + list(sec.points) +
      '<h3 class="sec-sub">常见坑</h3>' + list(sec.pitfalls) +
      '<h3 class="sec-sub">最小命令</h3><pre class="train-run"><code>' + esc(sec.run || "") + "</code></pre>" +
      note(sec);
  }

  function swebenchHTML(sec) {
    sec = sec || {};
    return head(sec) + factsHTML(sec) +
      '<div class="table-wrap"><table class="tagtable"><thead><tr><th>子集</th><th>题目</th><th>怎么用</th></tr></thead><tbody>' +
      arr(sec.rows).map((r) =>
        "<tr><td><b>" + esc(r.name) + "</b></td><td>" + esc(r.what) + "</td><td>" + esc(r.note) + "</td></tr>"
      ).join("") +
      "</tbody></table></div>" +
      list(sec.points) +
      '<div class="tf-conclusion"><b>同一模型的 Verified vs Live</b><p>' + esc(sec.gap || "") + "</p></div>" +
      '<h3 class="sec-sub">最小命令</h3><pre class="train-run"><code>' + esc(sec.run || "") + "</code></pre>" +
      note(sec);
  }

  function classevalHTML(sec) {
    sec = sec || {};
    return head(sec) + factsHTML(sec) +
      '<h3 class="sec-sub">三种生成策略</h3><div class="tf-grid">' +
      arr(sec.strategies).map((s) =>
        '<div class="tf-card"><b>' + esc(s.name) + "</b><p>" + esc(s.what) + "</p></div>"
      ).join("") +
      "</div>" + list(sec.points) + note(sec);
  }

  function metricsHTML(sec) {
    sec = sec || {};
    return head(sec) +
      '<div class="tf-conclusion"><b>pass@k 无偏估计</b><p>' + esc(sec.formula || "") + "</p></div>" +
      list(sec.points) +
      '<h3 class="sec-sub">题目数 vs 95% Wilson 半宽（p=0.5）</h3>' +
      '<div class="table-wrap"><table class="tagtable"><thead><tr><th>题目数 n</th><th>95% 半宽</th></tr></thead><tbody>' +
      arr(sec.ciRows).map((r) => "<tr><td>" + esc(r.n) + "</td><td>" + esc(r.half) + "</td></tr>").join("") +
      "</tbody></table></div>" +
      '<h3 class="sec-sub">pass@k 实验台</h3>' +
      '<div class="tf-lab" id="eval-lab">' +
      '<div class="tf-lab-row"><label for="eval-n">n 个样本</label>' +
      '<input type="range" id="eval-n" min="1" max="50" step="1" value="10"><b id="eval-n-val">10</b></div>' +
      '<div class="tf-lab-row"><label for="eval-c">c 个通过</label>' +
      '<input type="range" id="eval-c" min="0" max="10" step="1" value="5"><b id="eval-c-val">5</b></div>' +
      '<div class="tf-lab-row"><label for="eval-k">k（机会数）</label>' +
      '<input type="range" id="eval-k" min="1" max="10" step="1" value="1"><b id="eval-k-val">1</b></div>' +
      '<div class="tf-lab-grid" id="eval-lab-out"></div>' +
      '<p class="note">' + esc(sec.labNote || "") + "</p>" +
      "</div>" + note(sec);
  }

  function harnessHTML(sec) {
    sec = sec || {};
    return head(sec) +
      '<div class="table-wrap"><table class="tagtable"><thead><tr><th>benchmark</th><th>harness</th><th>需要什么</th></tr></thead><tbody>' +
      arr(sec.rows).map((r) =>
        "<tr><td><b>" + esc(r.benchmark) + "</b></td><td>" + esc(r.harness) + "</td><td>" + esc(r.needs) + "</td></tr>"
      ).join("") +
      "</tbody></table></div>" +
      arr(sec.cmds).map((c) =>
        '<h3 class="sec-sub">' + esc(c.label) + '</h3><pre class="train-run"><code>' + esc(c.code) + "</code></pre>"
      ).join("") +
      list(sec.notes);
  }

  function planHTML(sec) {
    sec = sec || {};
    return head(sec) +
      '<h3 class="sec-sub">官方自报（只作参考）</h3>' +
      '<div class="table-wrap"><table class="tagtable"><thead><tr><th>指标</th><th>官方自报</th><th>说明</th></tr></thead><tbody>' +
      arr(sec.vendorRows).map((r) =>
        "<tr><td><b>" + esc(r.metric) + "</b></td><td>" + esc(r.score) + "</td><td>" + esc(r.note) + "</td></tr>"
      ).join("") +
      "</tbody></table></div>" +
      '<h3 class="sec-sub">分层评测：便宜 → 贵</h3>' +
      '<div class="table-wrap"><table class="tagtable"><thead><tr><th>层</th><th>时间</th><th>跑什么</th></tr></thead><tbody>' +
      arr(sec.tiers).map((r) =>
        "<tr><td><b>" + esc(r.tier) + "</b></td><td>" + esc(r.time) + "</td><td>" + esc(r.what) + "</td></tr>"
      ).join("") +
      "</tbody></table></div>" + list(sec.notes);
  }

  function costHTML(sec) {
    sec = sec || {};
    return head(sec) +
      '<div class="table-wrap"><table class="tagtable"><thead><tr><th>benchmark</th><th>题数</th><th>tokens</th><th>小时</th><th>备注</th></tr></thead><tbody>' +
      arr(sec.rows).map((r) =>
        "<tr><td><b>" + esc(r.benchmark) + "</b></td><td>" + esc(r.tasks) + "</td><td>" + esc(r.tokens) +
        "</td><td>" + esc(r.hours) + "</td><td>" + esc(r.note) + "</td></tr>"
      ).join("") +
      "</tbody></table></div>" + note(sec);
  }

  function codeHTML(sec, simOutput) {
    sec = sec || {};
    return head(sec) +
      '<pre class="train-run"><code>' + esc(sec.run || "") + "</code></pre>" +
      list(sec.notes) +
      '<div class="train-code-head"><span>' + esc(sec.file || "") + "</span><span>纯 Python · 可运行</span></div>" +
      '<div class="train-code" id="eval-sim-code"></div>' +
      '<h3 class="sec-sub">示例输出</h3><pre class="train-run"><code>' + esc(simOutput || "") + "</code></pre>";
  }

  function checkHTML(sec) {
    sec = sec || {};
    return head(sec) +
      '<ul class="train-rules train-checklist">' + arr(sec.checklist).map((c) => "<li>" + esc(c) + "</li>").join("") + "</ul>" +
      arr(sec.questions).map((q) =>
        '<details class="thinkbox"><summary>' + esc(q.q) + "</summary><p>" + esc(q.a) + "</p></details>"
      ).join("");
  }

  /* pass@k / Wilson lab */
  function comb(n, k) {
    if (k < 0 || k > n) return 0;
    k = Math.min(k, n - k);
    let r = 1;
    for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
    return r;
  }
  function passAtK(n, c, k) {
    if (k > n) return null;
    if (n - c < k) return 1;
    return 1 - comb(n - c, k) / comb(n, k);
  }
  function wilson(p, n) {
    const z = 1.959963984540054;
    const denom = 1 + (z * z) / n;
    const center = (p + (z * z) / (2 * n)) / denom;
    const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
    return { lo: center - half, hi: center + half, half: half };
  }
  function mountLab(root) {
    const nEl = root.querySelector("#eval-n");
    const cEl = root.querySelector("#eval-c");
    const kEl = root.querySelector("#eval-k");
    if (!nEl || !cEl || !kEl) return;
    const nVal = root.querySelector("#eval-n-val");
    const cVal = root.querySelector("#eval-c-val");
    const kVal = root.querySelector("#eval-k-val");
    const out = root.querySelector("#eval-lab-out");
    const draw = () => {
      const n = +nEl.value;
      const cMax = n;
      cEl.max = String(cMax);
      const c = Math.min(+cEl.value, cMax);
      cEl.value = String(c);
      const kMax = Math.min(10, n);
      kEl.max = String(kMax);
      const k = Math.min(+kEl.value, kMax);
      kEl.value = String(k);
      if (nVal) nVal.textContent = String(n);
      if (cVal) cVal.textContent = String(c);
      if (kVal) kVal.textContent = String(k);
      const p = c / n;
      const pk = passAtK(n, c, k);
      const ci = wilson(p, n);
      out.innerHTML =
        '<div><span>pass@1 = c/n</span><b>' + (p * 100).toFixed(1) + "%</b></div>" +
        '<div><span>pass@k（k=' + k + "）</span><b>" + (pk === null ? "n < k" : (pk * 100).toFixed(1) + "%") + "</b></div>" +
        '<div><span>95% Wilson 半宽</span><b>±' + (ci.half * 100).toFixed(1) + "pp</b></div>";
    };
    [nEl, cEl, kEl].forEach((el) => el.addEventListener("input", draw));
    draw();
  }

  E.render = function (el, data) {
    if (!el) return;
    data = data || {};
    el.innerHTML =
      '<p class="kicker">' + esc(data.kicker) + "</p>" +
      '<h1 class="page-title">' + esc(data.title) + "</h1>" +
      '<p class="page-lead">' + esc(data.lead) + "</p>" +
      whyHTML(data.why) + mapHTML(data.map) + bigcodeHTML(data.bigcode) +
      swebenchHTML(data.swebench) + classevalHTML(data.classeval) +
      metricsHTML(data.metrics) + harnessHTML(data.harness) +
      planHTML(data.plan) + costHTML(data.cost) +
      codeHTML(data.codeSection, data.simOutput) + checkHTML(data.check);

    mountLab(el);
    const codeEl = el.querySelector("#eval-sim-code");
    if (codeEl && LK.codeview && data.simCode) LK.codeview.mount(codeEl, data.simCode.lines);
  };
})();
