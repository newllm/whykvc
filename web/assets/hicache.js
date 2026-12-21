/* All timing samples come from example/hicache_sim.py via build.py. */
(function () {
  const { LK } = window;
  const { esc, table, details, codeHTML, option } = LK.ui;
  const fmt = n => n.toLocaleString("en-US");
  const ms = n => n.toFixed(1) + " ms";

  function section(s) {
    return '<h2 class="sec-title">' + esc(s.title) + "</h2>" +
      (s.text ? '<p class="topic-text">' + esc(s.text) + "</p>" : "") +
      (s.rows ? table(s.headers, s.rows) : "") +
      (s.flags ? '<pre class="train-run"><code>' + esc(s.flags) + "</code></pre>" : "") +
      (s.question ? details(s.question, s.answer) : "");
  }

  function experiment(s) {
    const names = [...new Set(s.samples.map(r => r.name))];
    const rates = [...new Set(s.samples.map(r => r.rate))];
    return '<div class="topic-experiment hc-lab">' +
      '<div class="study-actions"><label>缓存分布 <select data-hc="profile">' +
      names.map(n => option(n, n, "L3 Mooncake")).join("") + "</select></label>" +
      '<label>L3 有效带宽 <select data-hc="rate">' +
      rates.map(n => option(n, n + " GB/s", 10)).join("") + "</select></label></div>" +
      '<div class="hc-result"></div><output aria-live="polite"></output></div>' +
      '<p class="topic-text">' + esc(s.formula) + '</p><p class="note">' + esc(s.note) + "</p>";
  }

  function bind(root, samples) {
    const profile = root.querySelector('[data-hc="profile"]');
    const rate = root.querySelector('[data-hc="rate"]');
    const result = root.querySelector(".hc-result");
    const summary = root.querySelector(".hc-lab output");
    function update() {
      const r = samples.find(row => row.name === profile.value && row.rate === +rate.value);
      const parts = [...r.prefix, r.tokens];
      const total = parts.reduce((a, b) => a + b);
      const labels = ["L1 显存", "L2 主存", "L3 存储", "待计算"];
      const delta = r.local - r.total;
      result.innerHTML = '<div class="hc-strip" aria-hidden="true">' +
        parts.map(n => '<i style="width:' + (n / total * 100) + '%"></i>').join("") +
        '</div><div class="hc-key">' + parts.map((n, i) =>
          '<span>' + labels[i] + ' <b>' + fmt(n) + ' tok</b></span>').join("") + '</div>' +
        table(["首字前的工作", "按所选分布", "跳过 L3"], [
          ["远端 → 主存", ms(r.fetch), ms(0)],
          ["主存 → GPU", ms(r.restore), ms(r.localRestore)],
          ["剩余 prefill", ms(r.prefill), ms(r.localPrefill)],
          ["合计", ms(r.total), ms(r.local)]
        ]);
      summary.textContent = "首字约 " + ms(r.total) + "。" + (!r.prefix[2]
        ? "本次不读 L3，改变远端带宽不会影响结果。"
        : delta > 0 ? "取回远端前缀节省 " + ms(delta) + "。"
          : "保留本地命中、重算其余部分可节省 " + ms(-delta) + "。");
    }
    profile.addEventListener("change", update);
    rate.addEventListener("change", update);
    update();
  }

  LK.hicache = {
    render(root, d) {
      root.innerHTML = '<p class="kicker">' + esc(d.kicker) + '</p><h1 class="page-title">' +
        esc(d.title) + '</h1><p class="page-lead">' + esc(d.lead) + '</p>' +
        section(d.why) + section(d.tiers) + section(d.store) +
        '<p class="note">' + esc(d.store.note) + ' <a href="#mooncake/3">回看 Mooncake Store</a></p>' +
        section(d.policy) + section(d.calc) + experiment(d.calc) + section(d.diagnose) +
        section(d.codeSection) + codeHTML(d.codeSection, d.simOutput, "sim-hicache") +
        section(d.check) + '<p>资料来源　' + d.check.refs.map(ref =>
          '<a target="_blank" rel="noopener noreferrer" href="' + esc(ref.url) + '">' + esc(ref.label) +
          ' ↗</a>').join("、") + '</p><p><a href="#engine/6">对照三款推理引擎</a> · ' +
        '<a href="#kveval/7">继续推算回本带宽</a></p>';
      LK.codeview.mount(root.querySelector(".train-code"), d.simCode.lines);
      bind(root, d.calc.samples);
    }
  };
})();
