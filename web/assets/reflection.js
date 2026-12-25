(function () {
  const LK = window.LK = window.LK || {};
  const W = LK.workshop;
  const { lesson: lessonOf, saveLesson, notes: noteStore } = LK.progress;
  const CHAPTER_LABELS = LK.chapters.labels;
  const { exportChapterMarkdown } = LK.markdown;
  const { load: loadNotes, save: saveNotes } = noteStore;
  const esc = (s) =>
    String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  /* ============================================================== reflect */

  const attrState = { assign: {}, submitted: false };
  W.renderReflect = function (el, data) {
    const attr = data.attribution;
    const notes = loadNotes();
    const total = attr.cards.length;
    const assigned = Object.keys(attrState.assign).length;

    const bucketCols = attr.buckets
      .map((b) => {
        const items = attr.cards.filter((c) => attrState.assign[c.id] === b.id);
        return (
          '<div class="bucket" data-bucket="' + b.id + '">' +
          '<div class="bucket-head"><b>' + esc(b.label) + "</b><span>" + esc(b.desc) + "</span></div>" +
          '<div class="bucket-items">' +
          (items.length
            ? items.map((c) => '<span class="chip small">' + esc(c.label || c.title) + "</span>").join("")
            : '<span class="empty">把卡片分到这里</span>') +
          "</div></div>"
        );
      })
      .join("");

    const poolHTML = attrState.submitted ? "" : (attr.cards
      .map((c) => {
        const cur = attrState.assign[c.id];
        return (
          '<div class="acard" data-id="' + c.id + '">' +
          '<span class="alabel">' + esc(c.label || c.title) + "</span>" +
          '<span class="abtns">' +
          attr.buckets
            .map(
              (b) =>
                '<button class="abtn' + (cur === b.id ? " on" : "") +
                (attrState.submitted ? (c.bucket === b.id ? " ok" : cur === b.id ? " bad" : "") : "") +
                '" data-b="' + b.id + '">' + esc(b.label) + "</button>"
            )
            .join("") +
          "</span></div>"
        );
      })
      .join(""));

    const submitBtn = attrState.submitted
      ? ""
      : '<button class="btn primary" id="attr-submit" ' +
        (assigned < total ? "disabled" : "") + ">提交判断</button>";

    el.innerHTML =
      '<p class="kicker">归因 · LLM / GPU / 引擎</p>' +
      '<h1 class="page-title">这张卡片，是谁的工作？</h1>' +
      '<p class="page-lead">把 12 张卡片分到三层。分层不是绝对的；关键是说清「谁定义规则、谁执行、谁决定策略」。' +
      "分完点提交，会逐条给出理由。</p>" +
      '<div class="attr-progress" id="attr-progress"></div>' +
      '<div class="buckets">' + bucketCols + "</div>" +
      (poolHTML ? '<div class="cardpool">' + poolHTML + "</div>" : "") +
      '<div class="attr-actions">' + submitBtn +
      '<button class="btn ghost" id="attr-reset">重新归类</button>' +
      '<span class="tool-note" id="attr-score"></span></div>' +
      (attrState.submitted ? '<div class="attr-result">' + renderAttrResult(attr) + "</div>" : "") +
      "<h2 class='sec-title'>写下你的总结</h2>" +
      '<p class="page-lead">先写，再对照。写不完整没关系，能说出「一次 / 多次 / 三层」各一句就够了。</p>' +
      '<div class="rprompts">' +
      data.reflect.prompts
        .map(
          (p, i) =>
            '<div class="rprompt"><label for="r-' + p.id + '">' + (i + 1) + ". " + esc(p.q) + "</label>" +
            '<textarea id="r-' + p.id + '" data-id="' + p.id + '" rows="3">' +
            esc(notes[p.id] || "") + "</textarea></div>"
        )
        .join("") +
      "</div>" +
      '<div class="attr-actions"><button class="btn" id="notes-save">保存</button>' +
      '<button class="btn ghost" id="notes-copy">复制我的总结</button>' +
      '<button class="btn ghost" id="notes-ref">对照参考</button>' +
      '<span class="tool-note" id="notes-status"></span></div>' +
      '<div id="notes-refbox" hidden>' + renderReference(data.reflect) + "</div>";

    updateAttrUI(el, attr);

    // attribution handlers
    el.querySelectorAll(".acard").forEach((card) =>
      card.querySelectorAll(".abtn").forEach((btn) =>
        btn.addEventListener("click", () => {
          if (attrState.submitted) return;
          attrState.assign[card.dataset.id] = btn.dataset.b;
          W.renderReflect(el, data);
        })
      )
    );
    const submit = el.querySelector("#attr-submit");
    if (submit) {
      submit.addEventListener("click", () => {
        attrState.submitted = true;
        W.renderReflect(el, data);
      });
    }
    const reset = el.querySelector("#attr-reset");
    if (reset) {
      reset.addEventListener("click", () => {
        attrState.assign = {};
        attrState.submitted = false;
        W.renderReflect(el, data);
      });
    }

    // notes handlers
    el.querySelectorAll(".rprompt textarea").forEach((ta) =>
      ta.addEventListener("input", () => {
        const all = loadNotes();
        all[ta.dataset.id] = ta.value;
        saveNotes(all);
      })
    );
    el.querySelector("#notes-save").addEventListener("click", () => {
      const status = el.querySelector("#notes-status");
      status.textContent = noteStore.temporary() ? "仅保留在当前页面" : "已保存到本地";
    });
    el.querySelector("#notes-copy").addEventListener("click", () => {
      const text = data.reflect.prompts
        .map((p, i) => i + 1 + ". " + p.q + "\n" + (loadNotes()[p.id] || "（还没写）"))
        .join("\n\n");
      copyText(text, el.querySelector("#notes-status"));
    });
    el.querySelector("#notes-ref").addEventListener("click", () => {
      const box = el.querySelector("#notes-refbox");
      box.hidden = !box.hidden;
    });
  };

  function updateAttrUI(el, attr) {
    const total = attr.cards.length;
    const assigned = Object.keys(attrState.assign).length;
    const progress = el.querySelector("#attr-progress");
    if (progress) {
      progress.innerHTML = "已归类 <b>" + assigned + "</b> / " + total +
        (attrState.submitted ? " · 已提交" : "");
    }
    const score = el.querySelector("#attr-score");
    if (score && attrState.submitted) {
      const right = attr.cards.filter((c) => attrState.assign[c.id] === c.bucket).length;
      score.textContent =
        right === total
          ? "命中 " + right + " / " + total + "。看下面的理由，确认边界情况。"
          : "命中 " + right + " / " + total + "。看下面的理由，重点看错的那几张。";
    }
  }

  function renderAttrResult(attr) {
    return attr.cards
      .map((c) => {
        const chosen = attrState.assign[c.id];
        const ok = chosen === c.bucket;
        const label = attr.buckets.find((b) => b.id === c.bucket).label;
        return (
          '<div class="aresult ' + (ok ? "ok" : "bad") + '">' +
          "<b>" + esc(c.label || c.title) + "</b> → " + esc(label) +
          (ok ? "" : "（你选了 " + esc(attr.buckets.find((b) => b.id === chosen).label) + "）") +
          '<div class="awhy">' + esc(c.why) + "</div></div>"
        );
      })
      .join("") +
      '<p class="note boundary">' + esc(attr.afterword) + "</p>";
  }

  function renderReference(reflect) {
    return (
      '<div class="reference">' +
      reflect.reference
        .map(
          (r) =>
            '<div class="refblock"><b>' + esc(r.title) + "</b><ul>" +
            r.points.map((p) => "<li>" + esc(p) + "</li>").join("") +
            "</ul></div>"
        )
        .join("") +
      '<p class="takeaway">' + esc(reflect.takeaway) + "</p></div>"
    );
  }

  function copyText(text, statusEl) {
    const done = () => (statusEl.textContent = "已复制");
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
    } else {
      fallbackCopy(text, done);
    }
  }

  function fallbackCopy(text, done) {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      done();
    } catch (e) {
      /* ignore */
    }
    document.body.removeChild(ta);
  }

  const stageAnswers = {};
  function promptHint(q) {
    return q.summary && q.detail ? '<details class="thinkbox"><summary>' + esc(q.summary) +
      '</summary><p>' + esc(q.detail) + '</p></details>' : "";
  }

  W.renderStageThink = function (el, chapter, questions, onChange, onExplore) {
    const saved = lessonOf(chapter).thinkAnswers || {};
    stageAnswers[chapter] = Object.assign({}, saved);
    const n = questions.length;
    const answered = Object.keys(stageAnswers[chapter]).length;

    const cards = questions
      .map((q, i) => {
        const choice = stageAnswers[chapter][q.id || i];
        const done = choice !== undefined;
        const opts = q.options
          .map((opt, k) => {
            let cls = "qopt";
            if (done) {
              if (k === q.answer) cls += " correct";
              else if (choice === k) cls += " wrong";
            }
            return (
              '<button class="' + cls + '" data-stage-q="' + (q.id || i) + '" data-i="' + k + '"' +
              (done ? " disabled" : "") + ">" + String.fromCharCode(65 + k) + ". " + esc(opt) + "</button>"
            );
          })
          .join("");
        return (
          '<article class="qcard' + (done ? " answered" : "") + '">' +
          '<div class="qhead"><span class="qtag">猜猜看</span><span class="qnum">Q' + (i + 1) + "</span></div>" +
          '<p class="qtext">' + esc(q.q) + "</p>" + promptHint(q) +
          '<div class="qopts">' + opts + "</div>" +
          (done ? '<div class="qwhy"><b>' + (choice === q.answer ? "✓" : "✗") + "</b> " + esc(q.why) + "</div>" : "") +
          "</article>"
        );
      })
      .join("");

    const algorithm = chapter.startsWith("algo-");
    const thinkTitle = algorithm ? "先预测，再动手验证" : chapter === "net" ? "先猜，再去看网络" : chapter === "train" ? "先猜，再算这笔账" : "先猜，再进代码";
    el.innerHTML =
      '<div class="doc-kicker">' + esc(CHAPTER_LABELS[chapter]) + " · 🤔 猜猜看</div>" +
      LK.library.guide(chapter) +
      '<h2>' + thinkTitle + "</h2>" +
      '<p class="hint">不用查资料，凭直觉猜；选完才出现解释。猜错也没关系，探索阶段会用代码和数字替你验证。</p>' +
      '<div class="qprogress"><span>已想 ' + answered + " / " + n + "</span><span>" +
      (answered === n ? "猜完了，去看看证据" : "随时可以进探索，猜错更有意思") + "</span></div>" +
      '<div class="quiz">' + cards + "</div>" +
      '<div class="reuse-actions"><button class="btn primary" id="stage-explore">' +
      "进入 🔍 探索阅读 →</button></div>";

    el.querySelectorAll("[data-stage-q]").forEach((b) =>
      b.addEventListener("click", () => {
        const qid = b.dataset.stageQ;
        if (stageAnswers[chapter][qid] !== undefined) return;
        stageAnswers[chapter][qid] = +b.dataset.i;
        const answers = Object.assign({}, stageAnswers[chapter]);
        const all = Object.keys(answers).length === n;
        saveLesson(chapter, { thinkAnswers: answers, think: all });
        W.renderStageThink(el, chapter, questions, onChange, onExplore);
        if (onChange) onChange();
      })
    );
    const go = el.querySelector("#stage-explore");
    if (go) go.addEventListener("click", onExplore);
  };

  W.renderStageReview = function (el, chapter, prompts, attribution, summary, onChange) {
    const p = lessonOf(chapter);
    const saved = p.reflectText || {};
    const promptList = prompts || [];
    const filled = promptList.filter((q, i) => (saved[q.id || i] || "").trim()).length;
    const attr = attribution || [];
    const complete = !!p.summary;
    const content = ((window.LK_DATA && LK_DATA.lessons) || {})[chapter] || {};
    const quiz = LK.progress.questions(chapter, p);
    const answers = p.quizAnswers || {};
    const submitted = !!p.quizSubmitted;
    const score = p.quizScore || 0;
    const answered = quiz.filter((q, i) => answers[i] !== undefined).length;
    // 所有回答都是可选：完成本章不校验归因/反思/总结/测验，鼓励但不强迫。
    const rerender = () => W.renderStageReview(el, chapter, prompts, attribution, summary, onChange);
    const letter = (k) => String.fromCharCode(65 + k);
    const thinkQs = content.think || [];
    const thinkAns = p.thinkAnswers || {};
    const thinkAnswered = thinkQs.filter((q, i) => thinkAns[q.id || i] !== undefined).length;
    const thinkRight = thinkQs.filter((q, i) => thinkAns[q.id || i] === q.answer).length;
    const guessHTML = thinkQs.length
      ? '<h3 class="sec-title">🔁 前后对照：你当时的猜测</h3>' +
        '<p class="hint">先回想当时的直觉，再展开正确答案；猜错的那题，就是本章最值得复盘的线索。</p>' +
        '<div class="guess-list">' +
        thinkQs.map((q, i) => {
          const chosen = thinkAns[q.id || i];
          const done = chosen !== undefined;
          const right = done && chosen === q.answer;
          return '<div class="guess-row' + (done ? (right ? " right" : " wrong") : " skipped") + '">' +
            '<div class="guess-q"><b>Q' + (i + 1) + '</b> ' + esc(q.q) + "</div>" +
            '<div class="guess-a">' +
            (done
              ? "你当时选：" + letter(chosen) + ". " + esc(q.options[chosen] || "") +
                (right ? ' <span class="guess-mark ok">✓ 猜对了</span>' : ' <span class="guess-mark bad">✗ 猜错了</span>')
              : "当时没选；现在对照答案也来得及") +
            "</div>" +
            '<details class="guess-answer"><summary>看正确答案与解释</summary>' +
            "<p><b>正确：" + letter(q.answer) + ". " + esc(q.options[q.answer] || "") + "</b></p>" +
            "<p>" + esc(q.why || "") + "</p></details>" +
            "</div>";
        }).join("") +
        "</div>"
      : "";
    const openQ = content.open || "";
    const openHTML = openQ
      ? '<h3 class="sec-title">🧠 开放思考（没有标准答案）</h3>' +
        '<div class="rprompt"><label for="stage-open">' + esc(openQ) + "</label>" +
        '<textarea id="stage-open" rows="3">' + esc(p.openText || "") + "</textarea>" +
        '<p class="hint">不判分，也没有参考；写的是你自己的工程判断。</p></div>'
      : "";

    const quizHTML = quiz.length
      ? '<h3 class="sec-title">⚡ 快问快答（后测对照） · ' + quiz.length + " 题</h3>" +
        '<p class="hint">' +
        (thinkAnswered
          ? "猜猜看答了 " + thinkAnswered + " / " + thinkQs.length + "（对 " + thinkRight + "）；"
          : "猜猜看跳过了；") +
        "这里换个问法再验一次；不做也不影响完成，提交后才有得分和解释。</p>" +
        '<div class="quiz">' +
        quiz.map((q, i) => {
          const chosen = answers[i];
          const done = submitted;
          const opts = q.options.map((opt, k) => {
            let cls = "qopt";
            if (chosen === k) cls += " chosen";
            if (done) {
              if (k === q.answer) cls += " correct";
              else if (chosen === k) cls += " wrong";
            }
            return '<button class="' + cls + '" data-cq="' + i + '" data-ci="' + k + '"' +
              (done ? " disabled" : "") + ">" + String.fromCharCode(65 + k) + ". " + esc(opt) + "</button>";
          }).join("");
          return '<article class="qcard' + (done ? " answered" : "") + '">' +
            '<div class="qhead"><span class="qtag">章节测验</span><span class="qnum">Q' + (i + 1) + "</span></div>" +
            '<p class="qtext">' + esc(q.q) + "</p>" + promptHint(q) +
            '<div class="qopts">' + opts + "</div>" +
            (done ? '<div class="qwhy"><b>' + (chosen === q.answer ? "✓" : "✗") + "</b> " + esc(q.why || "") + "</div>" : "") +
            "</article>";
        }).join("") +
        "</div>" +
        '<div class="test-actions">' +
        (submitted
          ? '<span class="tool-note">得分 ' + score + " / " + quiz.length + '</span><button class="btn ghost" id="chapter-quiz-reset">换题重做</button>'
          : '<button class="btn primary" id="chapter-quiz-submit" ' + (answered < quiz.length ? "disabled" : "") +
            ">提交章节测验（" + answered + " / " + quiz.length + "）</button>" +
            '<span class="tool-note">提交后显示得分与解释</span>') +
        "</div>"
      : "";

    el.innerHTML =
      '<div class="doc-kicker">' + esc(CHAPTER_LABELS[chapter]) + " · 💬 我问你答</div>" +
      '<h2>我问你答：把这一章讲给未来的自己听</h2>' +
      '<p class="hint">没有标准答案，写不写、写几条都行；想留下痕迹就写两句，不想写直接点下面的按钮。归因、总结和章节测验都是可选加餐，参考默认折叠。</p>' +
      (complete
        ? ""
        : '<div class="reuse-actions"><button class="btn ghost" id="stage-review-skip">不想写，直接完成本章 →</button></div>') +
      '<div class="qprogress"><span>写下的回答 ' + filled + " / " + promptList.length + '</span><span>全部可选 · 可导出</span></div>' +
      guessHTML +
      '<h3 class="sec-title">⚠️ 易错红线（避坑复盘）</h3>' +
      '<p class="hint">这些是初学者最容易混淆的边界；先自己想 3 秒，再展开参考。</p>' +
      promptList.map(
        (q, i) =>
          '<div class="rprompt"><label for="ref-' + (q.id || i) + '">' + (i + 1) + ". " + esc(q.q) + "</label>" +
          '<textarea id="ref-' + (q.id || i) + '" data-ref="' + (q.id || i) + '" rows="3">' + esc(saved[q.id || i] || "") + "</textarea>" +
          '<details class="thinkbox"><summary>对照参考</summary><p>' + esc(q.ref) + "</p></details></div>"
      ).join("") +
      '<h3 class="sec-title">🧩 归因（可选）：这一步是谁的工作？</h3>' +
      (chapter.startsWith("algo-") ? '<p class="hint">回到关联章节「' +
        esc(CHAPTER_LABELS[LK_DATA[chapter].related.split(":")[0]]) + '」的应用场景，区分各层的职责。</p>' : "") +
      '<div id="stage-attr"></div>' +
      '<h3 class="sec-title">📝 一句话总结（可选）：带走核心结论</h3>' +
      '<div class="rprompt"><label for="stage-summary">我的总结</label>' +
      '<textarea id="stage-summary" rows="3">' + esc(p.summaryText || "") + "</textarea></div>" +
      quizHTML +
      openHTML +
      '<h3 class="sec-title">📚 参考总结</h3>' +
      '<details class="summarycard"><summary>先自己回答，再展开参考（概要 + 详细）</summary>' +
      "<p><b>概要：</b>" + esc(summary.brief) + "</p>" +
      "<p><b>详细：</b>" + esc(summary.detail) + "</p></details>" +
      '<div class="reuse-actions"><button class="btn primary" id="stage-review-done">' +
      (complete ? "重新标记完成" : "完成本章 →") + "</button>" +
      '<button class="btn ghost" id="stage-export-md">导出 Markdown</button>' +
      '<button class="btn ghost" id="stage-next-chapter">下一章 →</button>' +
      (complete
        ? '<span class="tool-note">完成于 ' + new Date(p.summaryAt).toLocaleString() + "</span>"
        : '<span class="tool-note" id="stage-gate-note">所有回答均可选。可随时补写或导出 Markdown。</span>') +
      "</div>";

    const refreshGate = () => {
      const lesson = lessonOf(chapter);
      const savedNow = lesson.reflectText || {};
      const filledNow = promptList.filter((q, i) => (savedNow[q.id || i] || "").trim()).length;
      const progress = el.querySelector(".qprogress span");
      if (progress) progress.textContent = "写下的回答 " + filledNow + " / " + promptList.length;
    };

    el.querySelectorAll("[data-ref]").forEach((ta) =>
      ta.addEventListener("input", () => {
        const prev = lessonOf(chapter);
        const all = Object.assign({}, prev.reflectText || {});
        all[ta.dataset.ref] = ta.value;
        saveLesson(chapter, { reflectText: all });
        refreshGate();
      })
    );
    W.renderStageAttribution(el.querySelector("#stage-attr"), chapter, attr, () => {
      rerender();
      if (onChange) onChange();
    });
    const ta = el.querySelector("#stage-summary");
    ta.addEventListener("input", () => {
      saveLesson(chapter, { summaryText: ta.value });
      refreshGate();
    });
    const openTa = el.querySelector("#stage-open");
    if (openTa) {
      openTa.addEventListener("input", () => {
        saveLesson(chapter, { openText: openTa.value });
      });
    }
    el.querySelectorAll("[data-cq]").forEach((b) =>
      b.addEventListener("click", () => {
        if (submitted) return;
        const next = Object.assign({}, lessonOf(chapter).quizAnswers || {});
        next[b.dataset.cq] = +b.dataset.ci;
        saveLesson(chapter, { quizAnswers: next });
        if (onChange) onChange();
        rerender();
      })
    );
    const quizSubmit = el.querySelector("#chapter-quiz-submit");
    if (quizSubmit) {
      quizSubmit.addEventListener("click", () => {
        const finalAnswers = lessonOf(chapter).quizAnswers || {};
        const got = quiz.filter((q, i) => finalAnswers[i] === q.answer).length;
        saveLesson(chapter, { quizSubmitted: true, quizScore: got });
        if (onChange) onChange();
        rerender();
      });
    }
    const quizReset = el.querySelector("#chapter-quiz-reset");
    if (quizReset) {
      quizReset.addEventListener("click", () => {
        saveLesson(chapter, { quizAnswers: {}, quizSubmitted: false, quizScore: null, quizRound: (p.quizRound || 0) + 1 });
        if (onChange) onChange();
        rerender();
      });
    }
    const markComplete = () => {
      saveLesson(chapter, {
        reflect: true,
        summary: true,
        summaryText: ta.value,
        summaryAt: Date.now(),
      });
      if (onChange) onChange();
      rerender();
    };
    el.querySelector("#stage-review-done").addEventListener("click", markComplete);
    const skipReview = el.querySelector("#stage-review-skip");
    if (skipReview) skipReview.addEventListener("click", markComplete);
    el.querySelector("#stage-export-md").addEventListener("click", () => {
      saveLesson(chapter, { summaryText: ta.value });
      exportChapterMarkdown(chapter);
    });
    if (chapter === LK.chapters.algorithms.at(-1).view) el.querySelector("#stage-next-chapter").textContent = "返回算法目录";
    el.querySelector("#stage-next-chapter").addEventListener("click", () => {
      if (LK.nextChapter) LK.nextChapter(chapter);
    });
  };

  W.renderStageAttribution = function (el, chapter, cards, onChange) {
    if (!el) return;
    if (!cards || !cards.length) {
      el.innerHTML = "";
      return;
    }
    const lesson = lessonOf(chapter);
    const assigned = lesson.attribution || {};
    const submitted = !!lesson.attributionSubmitted;
    const buckets = [
      ["model", "LLM"],
      ["gpu", "GPU"],
      ["engine", "引擎"],
    ];
    const right = submitted
      ? cards.filter((c) => assigned[c.id] === c.bucket).length
      : 0;

    el.innerHTML =
      '<p class="hint">把下面 3 张卡分到「LLM / GPU / 引擎」；提交后逐条看理由。</p>' +
      cards
        .map((c) => {
          const cur = assigned[c.id];
          const btns = buckets
            .map(([id, label]) => {
              let cls = "abtn" + (cur === id ? " on" : "");
              if (submitted) {
                if (c.bucket === id) cls += " ok";
                else if (cur === id) cls += " bad";
              }
              return (
                '<button class="' + cls + '" data-attr="' + c.id + '" data-b="' + id + '"' +
                (submitted ? " disabled" : "") + ">" + label + "</button>"
              );
            })
            .join("");
          const why = submitted
            ? '<div class="awhy">' + (assigned[c.id] === c.bucket ? "✓ " : "✗ ") + esc(c.why) + "</div>"
            : "";
          return (
            '<div class="acard"' + (submitted ? ' style="align-items:flex-start"' : "") + ">" +
            '<span class="alabel">' + esc(c.label || c.title) + "</span>" +
            '<span class="abtns">' + btns + "</span>" + why + "</div>"
          );
        })
        .join("") +
      '<div class="attr-actions">' +
      (submitted
        ? '<button class="btn ghost" id="attr-reset">重新归类</button>' +
          '<span class="tool-note">命中 ' + right + " / " + cards.length + "</span>"
        : '<button class="btn primary" id="attr-submit" ' +
          (Object.keys(assigned).length < cards.length ? "disabled" : "") + ">提交判断</button>") +
      "</div>";

    el.querySelectorAll("[data-attr]").forEach((b) =>
      b.addEventListener("click", () => {
        if (submitted) return;
        const next = Object.assign({}, lessonOf(chapter).attribution || {});
        next[b.dataset.attr] = b.dataset.b;
        saveLesson(chapter, { attribution: next, attributionSubmitted: false });
        if (onChange) onChange();
      })
    );
    const submit = el.querySelector("#attr-submit");
    if (submit) {
      submit.addEventListener("click", () => {
        saveLesson(chapter, { attributionSubmitted: true });
        if (onChange) onChange();
      });
    }
    const reset = el.querySelector("#attr-reset");
    if (reset) {
      reset.addEventListener("click", () => {
        saveLesson(chapter, { attribution: {}, attributionSubmitted: false });
        if (onChange) onChange();
      });
    }
  };
})();
