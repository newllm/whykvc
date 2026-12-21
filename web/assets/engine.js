/* Shared renderer for the comparison chapter and three independent engine labs. */
(function () {
  const { LK } = window;
  const { esc, option, codeHTML } = LK.ui;
  const arr = (x) => (Array.isArray(x) ? x : []);

  function sectionHead(sec) {
    sec = sec || {};
    return '<h2 class="sec-title">' + esc(sec.title) + "</h2>" +
      (sec.lead ? '<p class="lead">' + esc(sec.lead) + "</p>" : "");
  }

  function cardGrid(items, mk) {
    return '<div class="net-cards">' + arr(items).map(mk).join("") + "</div>";
  }

  function whyHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      cardGrid(sec.cards, (c, i) =>
        '<div class="net-card"><span class="train-no">0' + (i + 1) + "</span><b>" + esc(c.name) +
        "</b><p>" + esc(c.does) + '</p><span class="net-when">' + esc(c.tag) + "</span></div>"
      ) +
      (sec.note ? '<p class="note">' + esc(sec.note) + "</p>" : "");
  }

  function lifecycleHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<div class="table-wrap"><table class="tagtable"><thead><tr>' +
      "<th>阶段</th><th>引擎在做什么</th><th>谁来干</th><th>失败模式</th></tr></thead><tbody>" +
      arr(sec.rows).map((r) =>
        "<tr><td><b>" + esc(r.stage) + "</b></td><td>" + esc(r.what) + "</td><td>" +
        esc(r.owner) + "</td><td>" + esc(r.fail) + "</td></tr>"
      ).join("") +
      "</tbody></table></div>" + (sec.note ? '<p class="note">' + esc(sec.note) + "</p>" : "");
  }

  function cmdHTML(cmd) {
    return cmd ? '<pre class="train-run"><code>' + esc(cmd) + "</code></pre>" : "";
  }

  function pointsHTML(sec, extraTable) {
    sec = sec || {};
    return sectionHead(sec) +
      '<div class="table-wrap"><table class="tagtable"><thead><tr>' +
      "<th>机制</th><th>做什么</th></tr></thead><tbody>" +
      arr(sec.points).map((p) =>
        "<tr><td><b>" + esc(p.name) + "</b></td><td>" + esc(p.detail) + "</td></tr>"
      ).join("") +
      "</tbody></table></div>" + cmdHTML(sec.cmd) + (extraTable || "") +
      (sec.note ? '<p class="note">' + esc(sec.note) + "</p>" : "");
  }

  function vllmHTML(sec) {
    sec = sec || {};
    const table =
      '<h3 class="sec-sub">启动日志 / 指标怎么读</h3>' +
      '<div class="table-wrap"><table class="tagtable"><thead><tr>' +
      "<th>日志 / 指标</th><th>含义</th><th>用法</th></tr></thead><tbody>" +
      arr(sec.table).map((r) =>
        "<tr><td><code>" + esc(r.metric) + "</code></td><td>" + esc(r.meaning) + "</td><td>" +
        esc(r.use) + "</td></tr>"
      ).join("") +
      "</tbody></table></div>";
    return pointsHTML(sec, table);
  }

  function llamacppHTML(sec) {
    sec = sec || {};
    const table =
      '<h3 class="sec-sub">常见参数</h3>' +
      '<div class="table-wrap"><table class="tagtable"><thead><tr>' +
      "<th>参数</th><th>作用</th></tr></thead><tbody>" +
      arr(sec.flags).map((r) =>
        "<tr><td><code>" + esc(r.flag) + "</code></td><td>" + esc(r.does) + "</td></tr>"
      ).join("") +
      "</tbody></table></div>";
    return pointsHTML(sec, table);
  }

  function compareHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      LK.ui.table(["维度", "vLLM", "SGLang", "llama.cpp"],
        sec.rows.map(r => [r.dim, r.vllm, r.sglang, r.llamacpp]), "engine-compare") +
      '<p class="note">' + esc(sec.note) + "</p>";
  }

  function kvHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<div class="table-wrap"><table class="tagtable"><thead><tr>' +
      "<th>上下文/请求</th><th>每请求 KV</th><th>84 GB 卡能驻留</th><th>+128 GB host 能驻留</th>" +
      "<th>从 host 搬回（64 GB/s）</th></tr></thead><tbody>" +
      arr(sec.rows).map((r) =>
        "<tr><td><b>" + esc(r.ctx) + "</b></td><td>" + esc(r.kv) + "</td><td>" + esc(r.gpu) +
        "</td><td>" + esc(r.host) + "</td><td>" + esc(r.reload) + "</td></tr>"
      ).join("") +
      "</tbody></table></div>" +
      '<ul class="train-rules">' + arr(sec.notes).map((n) => "<li>" + esc(n) + "</li>").join("") + "</ul>";
  }

  function batchingHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<div class="table-wrap"><table class="tagtable"><thead><tr>' +
      "<th>模式</th><th>步数</th><th>耗时</th><th>生成 token</th><th>吞吐（tok/s）</th></tr></thead><tbody>" +
      arr(sec.rows).map((r) =>
        "<tr><td><b>" + esc(r.mode) + "</b></td><td>" + esc(r.steps) + "</td><td>" + esc(r.time) +
        "</td><td>" + esc(r.tokens) + "</td><td>" + esc(r.tps) + "</td></tr>"
      ).join("") +
      "</tbody></table></div>" + (sec.note ? '<p class="note">' + esc(sec.note) + "</p>" : "");
  }

  function chooseHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      cardGrid(sec.items, (it, i) =>
        '<div class="net-card"><span class="train-no">0' + (i + 1) + "</span><b>" + esc(it.scene) +
        '</b><p><strong>' + esc(it.choice) + "</strong></p><p>" + esc(it.why) + "</p></div>"
      ) +
      (sec.conclusion ? '<p class="note">' + esc(sec.conclusion) + "</p>" : "");
  }

  function checkHTML(sec) {
    sec = sec || {};
    return sectionHead(sec) +
      '<ul class="train-rules train-checklist">' +
      arr(sec.checklist).map((c) => "<li>" + esc(c) + "</li>").join("") + "</ul>" +
      arr(sec.questions).map((q) =>
        '<details class="thinkbox"><summary>' + esc(q.q) + "</summary><p>" + esc(q.a) + "</p></details>"
      ).join("");
  }

  const runtimes = { vllm: vllmHTML, sglang: pointsHTML, llamacpp: llamacppHTML };
  const hicacheLink = '<p><a href="#hicache/5">做实验 · 从 Mooncake 取回 KV 和直接重算，哪个更快？</a></p>';

  function overview(data) {
    const gateways = Object.keys(runtimes).map(key =>
      sectionHead(data[key]) + '<p><a href="#' + key + '/think">进入 ' + esc(LK.chapters.labels[key]) +
      ' 独立章节 →</a>　<a href="#' + key + '/4">直接做实验</a></p>' +
      (key === "sglang" ? hicacheLink : "")
    );
    return lifecycleHTML(data.lifecycle) + gateways.join("") + compareHTML(data.compare) +
      kvHTML(data.kv) + batchingHTML(data.batching) + chooseHTML(data.choose);
  }

  function lab(key, data) {
    const { headers, samples } = data.calc;
    const controls = headers.slice(0, 2).map((label, i) =>
      '<label>' + esc(label) + ' <select>' + [...new Set(samples.map(row => row[i]))].sort((a, b) => a - b)
        .map(value => option(value, value, samples[0][i])).join("") + '</select></label>'
    );
    return runtimes[key](data.runtime) + pointsHTML(data.mechanism) +
      (key === "sglang" ? hicacheLink : "") + sectionHead(data.calc) +
      '<div class="topic-experiment engine-lab"><div class="study-actions">' + controls.join("") +
      '</div><output aria-live="polite"></output></div><p class="note">' + esc(data.calc.note) + '</p>';
  }

  function bindLab(el, calc) {
    const fields = [...el.querySelectorAll(".engine-lab select")];
    const result = el.querySelector(".engine-lab output");
    const update = () => {
      const row = calc.samples.find(r => fields.every((field, i) => field.value === r[i]));
      result.innerHTML = row.slice(2).map((value, i) =>
        "<span>" + esc(calc.headers[i + 2]) + " " + esc(value) + "</span>"
      ).join(" ");
    };
    fields.forEach(field => field.addEventListener("change", update));
    update();
  }

  function render(el, key, data) {
    el.innerHTML =
      '<p class="kicker">' + esc(data.kicker) + "</p>" +
      '<h1 class="page-title">' + esc(data.title) + "</h1>" +
      '<p class="page-lead">' + esc(data.lead) + "</p>" +
      whyHTML(data.why) + (key === "engine" ? overview(data) : lab(key, data)) +
      sectionHead(data.codeSection) + codeHTML(data.codeSection, data.simOutput, key + "-sim-code") +
      checkHTML(data.check) +
      '<p>官方资料　' + data.check.refs.map(r => '<a target="_blank" rel="noopener noreferrer" href="' +
        esc(r.url) + '">' + esc(r.label) + ' ↗</a>').join("、") + '</p>';
    LK.codeview.mount(el.querySelector(".train-code"), data.simCode.lines);
    if (data.calc) bindLab(el, data.calc);
  }

  for (const key of ["engine", ...Object.keys(runtimes)]) {
    LK[key] = { render: (el, data) => render(el, key, data) };
  }
})();
