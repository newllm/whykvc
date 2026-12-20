// Serialized by smoke.mjs and run inside its disposable Chrome profile.
export async function checkLearning(cases, mode) {
  const check = (ok, message) => {
    if (!ok) throw new Error(mode + ": " + message);
  };
  const find = (selector) => document.querySelector("section.view.active " + selector);
  const click = (selector) => {
    const button = find(selector);
    check(button && !button.disabled, location.hash + " missing/disabled " + selector);
    button.click();
  };
  const go = async (route) => {
    if (location.hash === "#" + route) return;
    const changed = new Promise(resolve => window.addEventListener("hashchange", resolve, { once: true }));
    location.hash = route;
    await changed;
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    check(document.body.dataset.view === route.split("/")[0], "route " + route);
  };
  const theme = document.getElementById("theme-toggle");
  const progress = window.LK.progress;
  const data = window.LK_DATA;
  const warning = document.getElementById("storage-warning");
  const contrast = (el) => {
    const rgb = s => s.match(/[\d.]+/g).map(Number);
    const luminance = color => color.slice(0, 3).reduce((sum, v, i) => {
      const c = v / 255;
      return sum + [0.2126, 0.7152, 0.0722][i] * (c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4);
    }, 0);
    let bg = [255, 255, 255];
    const layers = [];
    for (let p = el; p; p = p.parentElement) layers.unshift(rgb(getComputedStyle(p).backgroundColor));
    for (const layer of layers) {
      const a = layer[3] ?? 1;
      bg = bg.map((v, i) => v * (1 - a) + layer[i] * a);
    }
    const a = luminance(rgb(getComputedStyle(el).color)), b = luminance(bg);
    const ratio = (Math.max(a, b) + .05) / (Math.min(a, b) + .05);
    check(ratio >= 4.5, el.className + " contrast " + ratio.toFixed(2));
  };
  const test = (kind, questions) => {
    for (const q of questions) click(`[data-q="${q.id}"][data-i="${q.answer}"]`);
    check(!find(".qwhy") && !find(".qopt.correct") && !find(".qopt.wrong"), "premature reveal");
    if (kind === "pre") {
      for (const expected of ["dark", "light"]) {
        if (document.documentElement.dataset.theme !== expected) theme.click();
        check(document.documentElement.dataset.theme === expected, "theme toggle");
        check(theme.getAttribute("aria-pressed") === String(expected === "light"), "theme aria");
        for (const el of [find(".qtext"), find(".qopt"), find("#pre-submit"), warning]) contrast(el);
      }
    }
    click("#" + kind + "-submit");
    check(progress.load()[kind]?.score === questions.length && find("#" + kind + "-reset"), kind + " score");
  };

  if (mode === "reload") {
    check(document.documentElement.dataset.theme === "light", "theme persistence");
    check(progress.load().pre?.score === data.think.quiz.length && progress.load().post?.score === data.think.postTest.questions.length, "scores after reload");
    check(progress.lesson("kv").summaryText === "学习验证", "summary after reload");
    return;
  }
  if (mode !== "normal") {
    const method = mode === "quota" ? "setItem" : "getItem";
    Storage.prototype[method] = () => { throw new DOMException("simulated " + mode); };
  }

  await go("think");
  const entries = data.chapterGroups.flatMap(group => group.chapters);
  const order = entries.map(entry => entry.view);
  const nav = [...new Set([...document.querySelectorAll("#tabs [role=menuitem]")].map(b => b.dataset.view))];
  const roadmap = [...find(".roadmap-more").querySelectorAll(".rm-node")].map(a => a.hash.split("/")[0].slice(1));
  check(nav.join() === order.join() && roadmap.join() === order.join(), "navigation order");
  if (find("#pre-reset")) click("#pre-reset");
  test("pre", data.think.quiz);
  check(warning.hidden === (mode === "normal"), "storage warning");
  let totalSteps = 0;
  for (const ch of mode === "normal" ? order : ["kv"]) {
    await go(ch + "/think");
    click("#stage-explore");
    check(document.querySelector(".view.active.stage-explore"), ch + " skip prediction");
    const main = find(".doc-main") || find(".kv-main");
    const sections = main.querySelectorAll(".kv-sec, h2.sec-title").length;
    const expected = entries.find(entry => entry.view === ch).sections || data[ch].steps;
    check(sections === expected.length, ch + " expected " + expected.length + " sections, rendered " + sections);
    totalSteps += sections;
    check(main.scrollWidth <= main.clientWidth + 1, ch + " explore overflow");
    await go(ch + "/reflect");
    click("#stage-review-done");
    check(progress.lesson(ch).summary, ch + " optional completion");
    if (find("#chapter-quiz-reset")) click("#chapter-quiz-reset");
    const quiz = data.lessons[ch].quiz;
    quiz.forEach((q, i) => click(`[data-cq="${i}"][data-ci="${q.answer}"]`));
    click("#chapter-quiz-submit");
    check(progress.lesson(ch).quizScore === quiz.length, ch + " score");
    click("#chapter-quiz-reset");
    check(!progress.lesson(ch).quizSubmitted && !Object.keys(progress.lesson(ch).quizAnswers).length, ch + " redo");
    if (ch === "kv") {
      const field = find("#stage-summary");
      field.value = "学习验证";
      field.dispatchEvent(new Event("input", { bubbles: true }));
      let download;
      const capture = event => {
        const link = event.target.closest("a[download]");
        if (!link) return;
        event.preventDefault();
        download = link;
      };
      document.addEventListener("click", capture, true);
      try {
        click("#stage-export-md");
        check(download?.download === "whykvc-kv.md", "Markdown filename");
        const text = await (await fetch(download.href)).text();
        check(text.includes("学习验证") && text.includes("## 本章内容"), "Markdown content");
      } finally {
        document.removeEventListener("click", capture, true);
      }
    }
  }
  await go("feedback");
  if (find("#post-reset")) click("#post-reset");
  test("post", data.think.postTest.questions);
  check(progress.lesson("kv").summaryText === "学习验证", "summary after navigation");
  if (mode !== "normal") return;

  const rows = [...find(".completion").nextElementSibling.nextElementSibling.querySelectorAll("tbody tr")];
  check(rows.map(row => row.cells[0].textContent).join() === entries.map(ch => ch.title).join(), "feedback order");
  check(find(".completion b").textContent.endsWith(" / " + totalSteps), "feedback step count");
  await go("kveval/9");
  for (const sample of cases) {
    for (const key of ["hostGb", "prefillTokS", "pcieGbps", "teGbps"]) {
      const input = find(`[data-kve="${key}"]`);
      input.value = sample[key];
      check(input.value === String(sample[key]), "unavailable " + key);
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new Event("change", { bubbles: true }));
    }
    for (const kind of ["lm", "mc"]) {
      const expected = sample[kind];
      const card = find(".kve-result-" + kind);
      const grid = [...card.querySelectorAll(".kve-result-grid b")].map(el => el.textContent);
      const label = kind + " " + sample.hostGb + " GB, prefill " + sample.prefillTokS;
      check(Math.abs(parseFloat(card.querySelector(".kve-big b").textContent) - expected.ttft_ms) <= .050001, label + " TTFT");
      check(Math.abs(Number(grid[0]) - expected.req_s) <= .005001, label + " req/s");
      check(Number(grid[1].replaceAll(",", "")) === Math.round(expected.output_tok_s), label + " tok/s");
      if (kind === "mc") check(grid[3] === expected.p + ":" + expected.d, label + " P:D");
    }
  }
}
