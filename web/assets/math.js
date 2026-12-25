/* Offline reference. Section IDs resolve through the same catalog as study notes. */
(function () {
  const { LK, LK_DATA: data } = window;
  const { esc } = LK.ui;
  const groups = data.math;
  const entries = new Map(groups.flatMap(g => g.items.map(item => [item.id, item])));
  const normalize = s => s.toLowerCase().replace(/[\s_·/‑–-]/g, "");

  // Descending logits stay sorted at every positive temperature.
  function distribution(temperature, topP) {
    const weights = [2, 1, 0].map(z => Math.exp((z - 2) / temperature));
    const sum = weights.reduce((a, b) => a + b);
    let kept = 0;
    return weights.map(w => {
      if (kept >= topP * sum) return 0;
      kept += w;
      return w;
    }).map((w, i) => ({ raw: weights[i] / sum, prob: w / kept }));
  }

  function demo(view) {
    const temp = view.querySelector("#math-temp");
    const p = view.querySelector("#math-p");
    function update() {
      temp.nextElementSibling.value = (+temp.value).toFixed(1);
      p.nextElementSibling.value = (+p.value).toFixed(2);
      const rows = distribution(+temp.value, +p.value);
      const percent = x => (100 * x).toFixed(1) + "%";
      view.querySelector("#math-dist").innerHTML = '<b>候选词 · 截取前 → 最终概率</b>' +
        rows.map(({ raw, prob }, i) => '<div class="math-bar"><span>' + ["下雨", "下雪", "刮风"][i] +
          '</span><span>' + percent(raw) + '</span>→<span class="math-track"><i style="width:' +
          percent(prob) + '"></i></span><b>' + (prob ? percent(prob) : "移除") + '</b></div>').join("");
    }
    temp.oninput = p.oninput = update;
    update();
  }

  function article(item, saved) {
    const section = LK.library.byId.get(item.section);
    const paper = item.paper ? '<a href="https://arxiv.org/abs/' + item.paper +
      '" target="_blank" rel="noopener">原论文 ↗</a>' : "";
    const lesson = saved[item.view];
    const stage = lesson?.summary ? "reflect" : lesson?.exploreMax || "think";
    const action = lesson?.summary ? "✓ 已完成" : lesson ? "继续学习" : "学习本章";
    return '<div class="math-row"><details id="math-' + item.id + '"><summary><strong>' + esc(item.title) +
      '</strong><span class="math-question">' + esc(item.question) + '</span></summary>' +
      '<div class="math-answer"><p class="math-rule">' + esc(item.rule) + '</p><p><b>算例　</b>' +
      esc(item.example) + '</p><div class="math-links"><a href="' + section.href + '">相关章节 · ' +
      esc(LK.chapters.labels[section.view]) + ' →</a>' + paper +
      '<a href="#math/' + item.id + '">条目链接</a></div></div></details>' +
      '<a class="btn ghost math-learn" href="#' + item.view + '/' + stage + '" aria-label="' + action + ' ' +
      esc(item.title) + '">' + action + ' →</a></div>';
  }

  function render(view, id) {
    const input = view.querySelector("#math-q");
    const list = view.querySelector("#math-list");
    const count = view.querySelector("#math-count");
    const panel = view.querySelector("#math-demo");
    const progress = LK.progress.load();
    const saved = progress.lessons || {};
    const chapters = data.algorithmChapters;
    const done = chapters.filter(c => saved[c.view]?.summary);
    const last = LK.library.byId.get(progress.last?.id);
    const resume = chapters.find(c => c.view === last?.view && !saved[c.view]?.summary);
    const next = resume || chapters.find(c => !saved[c.view]?.summary) || chapters[0];
    const start = view.querySelector("#math-start");
    start.href = resume ? last.href : "#" + next.view + "/" + (saved[next.view]?.exploreMax || "think");
    start.textContent = (done.length || resume ? "继续学习 · " : "开始学习 · ") + next.title;
    view.querySelector("#math-progress").textContent = "已完成 " + done.length + " / " + chapters.length + " 章";
    demo(view);
    function filter() {
      const q = normalize(input.value);
      let total = 0;
      panel.hidden = !!q;
      list.innerHTML = groups.map((g, i) => {
        const items = g.items.filter(x => !q || normalize([g.title, x.title, x.question, x.rule, x.example].join(" ")).includes(q));
        if (!items.length) return "";
        total += items.length;
        return '<section><h2 class="sec-title" id="math-group-' + i + '">' + esc(g.title) +
          '</h2>' + items.map(item => article(item, saved)).join("") + '</section>';
      }).join("") || '<p class="page-lead">没有匹配的条目。换个关键词，或清空搜索查看全部。</p>';
      count.textContent = q ? total + " / " + entries.size + " 条" : groups.length + " 组 · " + total + " 条";
      view.scrollTop = 0;
    }
    input.oninput = () => {
      if (location.hash.startsWith("#math/")) history.replaceState(null, "", "#math");
      filter();
    };
    input.onkeydown = e => {
      if (e.key === "Escape") {
        e.preventDefault();
        input.value = "";
        input.oninput();
      }
    };
    input.value = "";
    filter();
    if (id) {
      const row = document.getElementById("math-" + id);
      row.open = true;
      // Allow the section rail to measure its sticky header first.
      requestAnimationFrame(() => {
        if (!row.isConnected || !view.classList.contains("active")) return;
        row.scrollIntoView({ block: "start" });
        row.querySelector("summary").focus({ preventScroll: true });
      });
    }
  }

  function renderLesson(root, d) {
    const { principle, worked, experiment: exp, codeSection, boundary } = d.sections;
    const related = LK.library.byId.get(d.related);
    const heading = sec => '<h2 class="sec-title">' + esc(sec.title) + '</h2>';
    const body = text => '<p class="topic-text">' + esc(text) + '</p>';
    root.innerHTML = '<p class="kicker"><a href="#math">数学与算法</a> · ' +
      '<a href="#math/' + d.item + '">回到速查条目</a></p><h1 class="page-title">' + esc(d.title) + '</h1>' +
      heading(principle) + body(principle.question) + '<p class="math-rule topic-text">' + esc(principle.text) + '</p>' +
      heading(worked) + body(worked.text) + heading(exp) + body(exp.text) +
      '<div class="math-lab"><p>先估算，再选一档输入。比较结果与第一档的差值。</p>' +
      '<label>' + esc(exp.axis) + ' <select>' + exp.samples.map(([x], i) => LK.ui.option(i, x, 0)).join("") +
      '</select></label><output aria-live="polite"></output>' +
      '<details><summary>核对全部六档结果</summary>' + LK.ui.table([exp.axis, exp.metric], exp.samples) + '</details></div>' +
      heading(codeSection) + LK.ui.codeHTML(codeSection, d.simOutput, "sim-" + d.view) +
      heading(boundary) + LK.ui.details("判断一下，“" + boundary.claim + "”", (boundary.correct ? "成立。" : "不成立。") + boundary.text) +
      '<p class="topic-text"><a href="' + related.href + '">相关章节 · ' + esc(LK.chapters.labels[related.view]) +
      ' · ' + esc(related.title) + ' →</a>' + (d.paper ? '　<a href="https://arxiv.org/abs/' + d.paper +
      '" target="_blank" rel="noopener">原论文 ↗</a>' : "") + '</p>';
    LK.codeview.mount(root.querySelector(".train-code"), d.simCode.lines);
    const control = root.querySelector(".math-lab select");
    const update = () => {
      const y = exp.samples[control.selectedIndex][1];
      const delta = Number((y - exp.samples[0][1]).toPrecision(7));
      root.querySelector(".math-lab output").textContent = exp.metric + "　" + y +
        "　相对第一档 " + (delta > 0 ? "+" : "") + delta;
    };
    control.onchange = update;
    update();
  }

  for (const { view } of data.algorithmChapters) LK[view] = { render: renderLesson };
  LK.math = { render, distribution, has: id => entries.has(id) };
})();
