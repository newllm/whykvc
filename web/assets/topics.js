/* Elective chapters use the same stage, navigation, reader and export code as
   the main curriculum. All nine experiment points come from the Python run. */
(function () {
  const { LK, LK_DATA: data } = window;
  const { esc, option, codeHTML } = LK.ui;
  const topics = data.chapterGroups.find(g => g.id === "professional").chapters;
  function directory(p, open = false) {
    const complete = ch => !!p.lessons?.[ch.view]?.summary;
    const count = topics.filter(complete).length;
    return '<details class="topic-directory"' + (open ? ' open' : '') + '><summary>专业专题 · ' + count + ' / ' + topics.length +
      ' 章</summary><p>按问题选读，每章约 25 分钟。每个实验可在本机用 Python 复算。</p><div class="topic-list">' +
      topics.map(ch => '<a href="#' + ch.view + '/think"><strong>' + esc(ch.title) + (complete(ch) ? " ✓" : "") +
        '</strong><small>' + esc(ch.goal) + '</small></a>').join("") + '</div></details>';
  }
  function render(root, d) {
    const exp = d.experiment;
    const heading = part => '<h2 class="sec-title">' + esc(part.title) + '</h2>';
    const text = part => heading(part) + '<p class="topic-text">' + esc(part.text) + '</p>';
    const controls = exp.axes.map((label, i) => '<label>' + esc(label) + ' <select data-axis="' + i + '">' +
      [...new Set(exp.samples.map(row => row[i]))].map(n => option(n, n, exp.samples[0][i])).join("") + '</select></label>');
    const terms = data.glossary.advancedGroups.find(g => g.chapter === d.view).terms;
    root.innerHTML = '<p class="kicker">专业专题 · 教学仿真</p><h1 class="page-title">' + esc(d.title) +
      '</h1><p class="page-lead">' + esc(d.lead) + '</p>' + text(d.problem) + text(d.mechanism) + text(exp) +
      '<div class="topic-experiment"><p>先固定一个变量，再预测另一个变量改变后的方向。</p>' +
      '<div class="study-actions">' + controls.join("") + '</div><output aria-live="polite"></output></div>' +
      text(d.boundary) + heading(d.codeSection) + codeHTML(d.codeSection, d.simOutput, "sim-" + d.view) +
      heading(d.check) + '<dl class="topic-terms">' + terms.map(t => '<dt>' + esc(t.term) +
        '</dt><dd>' + esc(t.desc) + '</dd>').join("") + '</dl><p>延伸阅读　' +
      d.check.refs.map(r => '<a target="_blank" rel="noopener noreferrer" href="' + esc(r.url) + '">' +
        esc(r.label) + ' ↗</a>').join("、") + '</p><button class="btn ghost" data-study="专题">浏览其他专题</button>';
    LK.codeview.mount(root.querySelector(".train-code"), d.simCode.lines);
    const fields = [...root.querySelectorAll("[data-axis]")];
    const update = () => {
      const row = exp.samples.find(sample => fields.every((field, i) => field.value === sample[i]));
      const diff = Number(row[2]) - Number(exp.samples[0][2]);
      root.querySelector("output").textContent = exp.metric + "　" + row[2] +
        "　相对基准 " + (diff > 0 ? "+" : "") + Number(diff.toPrecision(6));
    };
    fields.forEach(field => field.addEventListener("change", update));
    update();
  }
  for (const { view } of topics) LK[view] = { render };
  LK.topics = { directory };
})();
