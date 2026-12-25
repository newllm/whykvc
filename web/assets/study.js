/* Local study tools share a single accessible dialog and normal deep links. */
(function () {
  const { LK, LK_DATA: data } = window;
  const { library: lib, progress, experiments, backup, markdown } = LK;
  const { entries, labels } = LK.chapters;
  const { esc, option } = LK.ui;
  const dialog = document.getElementById("study");
  const content = document.getElementById("study-content");
  const nav = document.getElementById("study-tabs");
  const tabs = ["进度", "复习", "笔记"];
  const more = { 学习: ["搜索", "路线", "专题", "案例"], 工具: ["公式", "实验", "实验室"], 管理: ["设置与备份"] };
  const main = () => document.querySelector(".view.active.stage-explore :is(.kv-main,.doc-main)");
  let active, current, pending, timer, reader;
  const defaults = { focus: false, size: 14, width: 1000 };
  function applyReader() {
    document.body.classList.toggle("study-focus", !!current && reader.focus);
    document.body.style.setProperty("--study-size", reader.size + "px");
    document.body.style.setProperty("--study-width", reader.width + "px");
    document.body.classList.toggle("study-custom", reader.size !== defaults.size || reader.width !== defaults.width);
  }
  function record(id, top) {
    const p = progress.load();
    if (p.last?.id === id && p.last.top === top) return;
    p.last = { id, top };
    progress.save(p);
  }
  function track(hash) {
    const section = lib.byHash.get(hash);
    if (current !== section) {
      clearTimeout(timer);
      current = section;
      applyReader();
    }
    if (!section) return;
    const box = main();
    if (!box) return;
    if (pending?.id === section.id) {
      box.scrollTop = pending.top;
      pending = null;
    }
    record(section.id, Math.max(0, box.scrollTop));
  }
  function resumeHTML(p) {
    const sec = lib.byId.get(p.last?.id);
    return sec ? '<p class="study-resume"><a data-resume href="' + sec.href + '">继续学习　' +
      esc(labels[sec.view]) + ' · ' + esc(sec.title) + ' →</a></p>' : "";
  }
  function status(p, view, wrong) {
    const l = p.lessons?.[view];
    if (wrong.some(r => r.view === view)) return "待复习";
    if (l?.summary) return "已完成";
    return p.views.includes(view) ? "进行中" : "未开始";
  }
  const scores = p => ["pre", "post"].map(k => (k === "pre" ? "前测 " : "后测 ") +
    (p[k] ? p[k].score + "/" + data.think.quiz.length : "未提交")).join("　");
  const star = (p, id) => '<button class="btn ghost" data-star="' + esc(id) + '" aria-pressed="' +
    !!p.stars?.includes(id) + '">' + (p.stars?.includes(id) ? "★ 取消收藏" : "☆ 收藏") + '</button>';
  function dashboard(p) {
    const wrong = lib.mistakes(p);
    const finished = entries.filter(c => p.lessons?.[c.view]?.summary).length;
    return resumeHTML(p) + '<div class="study-actions"><b>' + scores(p) + '</b><button class="btn ghost" data-tab="复习">' +
      wrong.length + ' 道错题 →</button><button class="btn ghost" data-download="report">导出学习报告</button></div>' +
      '<h3>已完成 ' + finished + ' / ' + entries.length + ' 章</h3>' +
      '<p><a href="#math">数学与算法 · 已完成 ' + LK.chapters.algorithms.filter(c => p.lessons?.[c.view]?.summary).length +
        ' / ' + LK.chapters.algorithms.length + ' 章 →</a></p>' +
      entries.map(({ view }) => {
        const l = p.lessons?.[view];
        const count = p.steps.filter(s => s.startsWith(view + ":")).length;
        const total = lib.sections.filter(s => s.view === view).length;
        return '<div class="study-row"><span>' + status(p, view, wrong) + '</span>' + lib.chapterLink(view) +
          ' <small>已读 ' + count + '/' + total + (l?.quizSubmitted ? '　测验 ' + l.quizScore + '/3' : '') +
          '</small>' + star(p, view) + '</div>';
      }).join("");
  }
  function synthesis() {
    return '<h3>跨章练习</h3><p>先选一个排查方向，再对照解释和补读小节。练习不计分。</p>' +
      data.synthesis.map((q, i) => '<article><strong>' + esc(q.q) + '</strong><div class="study-actions">' +
        q.options.map((o, k) => '<button class="btn ghost" data-synthesis="' + i + '" data-choice="' + k +
          '">' + esc(o) + '</button>').join("") + '</div><div role="status"></div></article>').join("");
  }
  function explain(button) {
    const q = data.synthesis[button.dataset.synthesis];
    const root = button.closest("article");
    for (const b of root.querySelectorAll("button")) b.setAttribute("aria-pressed", b === button);
    root.querySelector('[role="status"]').innerHTML = (+button.dataset.choice === q.answer ? "选对了。" : "再想想。") +
      esc(q.why) + '<p>补读　' + q.links.map(link => '<a href="' + link + '">' +
      esc(lib.byHash.get(link).title) + '</a>').join('、') + '</p>';
  }
  function review(p) {
    const wrong = lib.mistakes(p);
    if (!wrong.length) return '<p>已提交的测验中没有错题。这里会汇总前测、后测和各章快问快答。</p>';
    const groups = LK.chapters.all.map(c => ({ ...c, rows: wrong.filter(r => r.view === c.view) }))
      .filter(c => c.rows.length).sort((a, b) => b.rows.length - a.rows.length);
    return '<p>先复习「' + esc(groups[0].title) + '」。按各章答错的题数排序，只统计各项测验最近一次提交。</p>' +
      groups.map(c => '<h3>' + esc(c.title) + ' · ' + c.rows.length + ' 题</h3>' +
        c.rows.map(({ q, chosen, source, href }) => '<details><summary>' + source + ' · ' + esc(q.tag || q.section) +
          '</summary><p>' + esc(q.q) + '</p><p>你的选择　' + esc(q.options[chosen]) + '</p><p>正确选项　' +
          esc(q.options[q.answer]) + '</p><p>' + esc(q.why) + '</p><a href="' + href + '">回到对应内容 →</a></details>').join("")).join("");
  }
  function results(q) {
    const rows = lib.search(q);
    return '<p>' + (q.trim() ? rows.length + ' 条结果' : '输入关键词，查找章节、正文、术语、数学与算法、公式与示例代码。') +
      '</p>' + rows.map(r => '<article><a href="' + r.href + '">' + esc(r.label || labels[r.view]) + ' · ' + esc(r.title) +
        '</a><p>' + esc(r.excerpt) + '</p></article>').join("");
  }
  function notebook(p) {
    const items = p.notebook || {};
    const sec = current || lib.byId.get(p.last?.id);
    return (sec ? '<div class="study-actions"><a href="' + sec.href + '">' + esc(labels[sec.view] + ' · ' + sec.title) +
      '</a>' + star(p, sec.id) + '</div><label>小节笔记<textarea id="section-note" rows="5" data-id="' +
      esc(sec.id) + '">' + esc(items[sec.id]) + '</textarea></label><span role="status" id="note-state">输入时自动保存</span>' :
      '<p>进入任意探索小节后，在这里记录笔记。</p>') +
      '<h3>我的收藏</h3>' + (p.stars || []).map(id => {
        const s = lib.byId.get(id);
        const f = lib.formulas.find(formula => formula.equation === id);
        const link = s ? '<a href="' + s.href + '">' + esc(labels[s.view] + ' · ' + s.title) + '</a>' :
          f ? '<a href="' + f.href + '">' + esc(f.equation) + '</a>' : lib.chapterLink(id);
        return '<div class="study-row">' + link + star(p, id) + '</div>';
      }).join("") + '<button class="btn ghost" data-tab="实验">收藏的实验（' + (p.savedConfigs || []).length + '）</button>' +
      '<h3>阅读笔记</h3><button class="btn ghost" data-download="notes">导出 Markdown</button><div id="notes-list">' + notesList(p) + '</div>';
  }
  function notesList(p) {
    return lib.sections.filter(s => p.notebook?.[s.id]).map(s => '<article><a href="' + s.href +
      '">' + esc(labels[s.view] + ' · ' + s.title) + '</a><p>' + esc(p.notebook[s.id]) + '</p></article>').join("");
  }
  function formulas(p) {
    return lib.formulas.map(f => '<article><div class="study-actions"><a href="' + f.href + '">' + esc(f.title) +
      '</a>' + star(p, f.equation) + '</div><code>' + esc(f.equation) + '</code><p>' + esc(f.derivation) + '</p></article>').join("");
  }
  function settings() {
    const select = (name, label, values) => '<label>' + label + ' <select data-reader="' + name + '">' +
      values.map(n => option(n, n + ' px', reader[name])).join("") + '</select></label>';
    return '<h3>探索阅读</h3><div class="study-actions"><label><input type="checkbox" data-reader="focus"' +
      (reader.focus ? ' checked' : '') + '> 专注模式，隐藏章节导航</label>' + select("size", "正文字号", [14, 16, 18, 20]) +
      select("width", "正文宽度", [720, 860, 1000]) + '</div><p>再次打开「我的学习」可恢复导航。</p>' +
      '<h3>备份与恢复</h3><p>JSON 包含个人答题和笔记，仅在本机处理。导入将替换当前学习记录，自动保留替换前的一份副本。题目变化时重置对应测验。</p>' +
      '<div class="study-actions"><button class="btn ghost" data-download="backup">导出 JSON</button>' +
      '<button class="btn ghost" data-download="report">导出学习报告</button>' +
      (backup.previous() ? '<button class="btn ghost" id="undo-import">恢复导入前记录</button>' : '') +
      '</div><label>选择备份文件 <input type="file" id="study-import" accept=".json,application/json"></label>' +
      '<p role="status" id="import-status"></p>';
  }
  function report(p, notesOnly) {
    const lines = [notesOnly ? "# 阅读笔记" : "# whykvc 学习报告"];
    const algorithmSteps = p.steps.filter(s => s.startsWith("algo-")).length;
    if (!notesOnly) lines.push(scores(p), "课程已读小节 " + (p.steps.length - algorithmSteps) + " / " + data.courseStats.steps,
      "数学与算法已读小节 " + algorithmSteps);
    for (const { view, title } of LK.chapters.all) {
      if (view.startsWith("algo-") && !p.views.includes(view) && !p.lessons?.[view]) continue;
      const l = p.lessons?.[view] || {};
      const notes = lib.sections.filter(s => s.view === view && p.notebook?.[s.id]);
      if (notesOnly && !notes.length) continue;
      lines.push("## " + title);
      if (!notesOnly) {
        lines.push((l.summary ? "已完成" : "未完成") + " · 测验 " + (l.quizSubmitted ? l.quizScore + "/3" : "未提交"));
        for (const [name, text] of [["总结", l.summaryText], ["开放思考", l.openText]]) if (text) lines.push(name + "　" + text);
        data.lessons[view].reflect.forEach((q, i) => {
          const text = l.reflectText?.[q.id || i];
          if (text) lines.push(q.q, text);
        });
      }
      for (const sec of notes) lines.push("### " + sec.title, p.notebook[sec.id]);
    }
    if (!notesOnly) {
      if (p.lab) {
        for (const [slot, config] of Object.entries(p.lab)) {
          lines.push(LK.lab.report(config, slot === "current" ? "当前" : slot));
        }
      }
      lines.push("## 错题回看");
      for (const { source, q, chosen } of lib.mistakes(p)) lines.push(source + " · " + q.q, "选择 " + q.options[chosen] +
        "，答案 " + q.options[q.answer] + "。" + q.why);
      lines.push("## 实验记录", experiments.assumption, ...LK.cases.report(p));
      for (const [name, e] of Object.entries(p.experiments || {})) lines.push("### " + name, experiments.summary(e));
      for (const e of p.savedConfigs || []) lines.push("### 收藏实验", experiments.summary(e));
    }
    return lines.join("\n\n") + "\n";
  }

  function render(tab, term) {
    active = tab;
    const p = progress.load();
    const pages = { 进度: dashboard, 复习: p => review(p) + synthesis(), 搜索: () =>
      '<label>全站搜索<input type="search" id="study-query" placeholder="试试 KV、pass@k 或 cached_attention"></label>' +
      '<div id="study-results">' + (term ? lib.termHTML(term) : results("")) + '</div>',
      笔记: notebook, 公式: formulas, 实验: experiments.render, 路线: LK.paths.render, 专题: p => LK.topics.directory(p, true), 案例: LK.cases.render, 实验室: LK.lab.render, 设置与备份: settings };
    nav.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.dataset.tab === tab));
    nav.querySelector("select").value = tabs.includes(tab) ? "" : tab;
    content.innerHTML = pages[tab](p);
    content.scrollTop = 0;
    if (!dialog.open) dialog.showModal();
    if (tab === "搜索" && !term) content.querySelector("input").focus();
  }
  function saveOrRemove(button, p) {
    const { star: id, save, remove } = button.dataset;
    if (id) {
      const list = p.stars ||= [];
      if (list.includes(id)) list.splice(list.indexOf(id), 1);
      else list.push(id);
    } else if (save) {
      const rent = content.querySelector("#rent");
      if (!rent.reportValidity()) return;
      experiments.save(p, save, rent.valueAsNumber);
    } else if (remove !== undefined) p.savedConfigs.splice(+remove, 1);
    progress.save(p);
    const scroll = content.scrollTop;
    render(active);
    content.querySelectorAll("button").forEach(b => {
      if (id && b.dataset.star === id || save && b.dataset.save === save) b.focus({ preventScroll: true });
    });
    content.scrollTop = scroll;
  }
  async function restore(file) {
    const message = content.querySelector("#import-status");
    try {
      const raw = file ? await file.text() : backup.previous();
      backup.parse(raw);
      if (!message.isConnected || !dialog.open || !confirm("替换本机学习记录并刷新页面？将保留当前记录的副本。")) return;
      backup.restore(raw);
      // The outgoing reader must not overwrite the imported reading position.
      clearTimeout(timer);
      current = null;
      history.replaceState(null, "", "#think");
      location.reload();
    } catch (err) {
      message.textContent = err instanceof SyntaxError ? "JSON 格式错误，未导入。" : err.message;
    }
  }
  function start() {
    const saved = progress.load();
    reader = saved.reader || { ...defaults };
    if (lib.byId.get(saved.last?.id)?.href === location.hash) pending = saved.last;
    applyReader();
    nav.innerHTML = tabs.map(t => '<button class="btn ghost" data-tab="' + t + '">' + t + '</button>').join("");
    nav.insertAdjacentHTML("beforeend", '<select aria-label="更多学习工具"><option value="" disabled>更多</option>' +
      Object.entries(more).map(([label, items]) => '<optgroup label="' + label + '">' +
        items.map(t => option(t, t, "")).join("") + '</optgroup>').join("") + '</select>');
    nav.querySelector("select").onchange = e => render(e.target.value);
    document.getElementById("study-open").onclick = () => render(current ? "笔记" : "进度");
    document.getElementById("study-close").onclick = () => dialog.close();
    document.addEventListener("scroll", e => {
      if (!current || e.target !== main()) return;
      clearTimeout(timer);
      const { id } = current;
      const top = Math.max(0, e.target.scrollTop);
      timer = setTimeout(() => record(id, top), 100);
    }, true);
    window.addEventListener("pagehide", () => { if (current) track(current.href); });
    document.addEventListener("click", e => {
      const node = e.target.closest("button,a");
      if (!node) return;
      if (node.hasAttribute("data-resume") && node.hash !== location.hash) pending = progress.load().last;
      if (node.dataset.term !== undefined) return render("搜索", lib.terms[node.dataset.term]);
      if (node.dataset.study) return render(node.dataset.study);
      if (!dialog.contains(node)) return;
      if (node.matches('a[href^="#"]')) return dialog.close();
      const d = node.dataset;
      if (d.lab) return LK.lab.action(content, d.lab);
      if (d.synthesis !== undefined) return explain(node);
      if (d.tab) return render(d.tab);
      if (node.id === "undo-import") return restore();
      if (d.download === "backup") return markdown.downloadMarkdown("whykvc-backup.json", backup.snapshot());
      if (d.download) return markdown.downloadMarkdown("whykvc-" + d.download + ".md", report(progress.load(), d.download === "notes"));
      if (d.star || d.save || d.remove !== undefined) saveOrRemove(node, progress.load());
    });
    content.addEventListener("input", e => {
      const el = e.target;
      if (el.closest("[data-case]")) return LK.cases.edit(el.closest("[data-case]"));
      if (el.id === "study-query") content.querySelector("#study-results").innerHTML = results(el.value);
      if (el.id === "section-note") {
        const p = progress.load();
        p.notebook ||= {};
        if (el.value) p.notebook[el.dataset.id] = el.value;
        else delete p.notebook[el.dataset.id];
        progress.save(p);
        content.querySelector("#notes-list").innerHTML = notesList(p);
        content.querySelector("#note-state").textContent = progress.temporary() ? "仅在本页保留" : "已保存到本机";
      }
    });
    content.addEventListener("change", e => {
      const el = e.target;
      if (el.id === "lab-import" && el.files.length) LK.lab.action(content, null, el.files[0]);
      if (el.dataset.labField) LK.lab.update(content);
      if (el.id === "study-import" && el.files.length) restore(el.files[0]);
      if (el.dataset.reader) {
        reader[el.dataset.reader] = el.type === "checkbox" ? el.checked : +el.value;
        progress.save({ ...progress.load(), reader });
        applyReader();
      }
    });
    content.addEventListener("click", e => { if (e.target.id === "share-link") e.target.select(); });
  }
  LK.study = { start, resumeHTML, track, report };
})();
