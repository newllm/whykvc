// Runs in smoke's temporary browser profile, after the full learning loop.
export async function checkStudy() {
  const { progress, library, backup, calc, study } = window.LK;
  const $ = s => document.querySelector(s);
  const check = (ok, msg) => { if (!ok) throw new Error("Study: " + msg); };
  const click = s => { check($(s), "missing " + s); $(s).click(); };
  const settle = async () => new Promise(resolve => setTimeout(resolve, 160));
  const go = async hash => { location.hash = hash; await settle(); };
  const tab = name => {
    const b = $('#study-tabs [data-tab="' + name + '"]');
    if (b) b.click();
    else change($("#study-tabs select"), name);
  };
  const change = (el, value) => {
    el.value = value;
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  };
  const checkFit = () => {
    const box = $("#study-content");
    check(box.clientWidth && box.scrollWidth <= box.clientWidth + 1, "dialog overflow " + box.scrollWidth);
  };
  const menus = [...document.querySelectorAll("#tabs [data-nav-trigger]")];
  check(menus.length === 2 && $(".topbar").offsetHeight < 65, "compact header");
  const key = key => document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true }));
  menus[0].click();
  const rect = $("#menu-course").getBoundingClientRect();
  check(rect.left >= 0 && rect.right <= innerWidth && rect.height > 0 && rect.bottom <= innerHeight, "course menu bounds");
  const items = $("#menu-course").querySelectorAll("[role=menuitem]");
  key("End");
  check(document.activeElement === items[items.length - 1], "menu end");
  key("ArrowDown");
  check(document.activeElement === items[0], "menu wrap");
  key("Escape");
  check($("#menu-course").hidden && document.activeElement === menus[0], "menu escape");
  menus[1].click();
  click('#menu-tools [data-view="calc"]');
  await settle();
  check($("#menu-tools").hidden && document.body.dataset.view === "calc", "calculator entry");
  await go("#eval/reflect");
  click(".view.active #stage-next-chapter");
  check(location.hash === "#feedback", "core ends at feedback");
  const mathTab = '#tabs > [data-view="math"]';
  click(mathTab);
  await settle();
  check(location.hash === "#math" && $(mathTab).getAttribute("aria-current") === "true", "math menu");
  check($(mathTab).getBoundingClientRect().right <= $("#study-open").getBoundingClientRect().left, "math overlap");
  const groups = window.LK_DATA.math;
  check(document.querySelectorAll("#math-list details").length === groups.flatMap(g => g.items).length, "math coverage");
  click("#toc-math .stepnav-toggle");
  click("#toc-math .tool-sec");
  check($("#toc-math .stepnav-toggle").getAttribute("aria-expanded") === "false", "math mobile rail");
  change($("#math-p"), 0.6);
  check($("#math-dist").textContent.includes("100.0%"), "nucleus truncation");
  change($("#math-temp"), 2);
  check(!$("#math-dist").textContent.includes("100.0%"), "temperature");
  change($("#math-q"), "top p");
  await settle();
  check($("#math-top-p") && !$("#math-dot") && $("#toc-math .tool-sec"), "math filter");
  change($("#math-q"), "no-such-math-entry");
  await settle();
  check(!$("#math-list details") && $("#toc-math").hidden, "empty math");
  $("#math-q").focus();
  key("Escape");
  await settle();
  check($("#math-dot") && !$("#toc-math").hidden, "math reset");
  await go("#math/rope");
  check($("#math-rope").open && $("#math-rope").getBoundingClientRect().top >= $("#math-q").getBoundingClientRect().bottom, "math deep link");
  click("#math-rope a[href^='#anatomy/']");
  await settle();
  check($("#view-anatomy.active.stage-explore"), "math to chapter");
  const glossaryTab = '#tabs > [data-view="glossary"]';
  click(glossaryTab);
  await settle();
  check(location.hash === "#glossary" && $(glossaryTab).getAttribute("aria-current") === "true" &&
    !$('#menu-tools [data-view="glossary"]'), "standalone glossary");
  check($(glossaryTab).getBoundingClientRect().right <= $("#study-open").getBoundingClientRect().left, "glossary overlap");
  const core = document.querySelectorAll(".view.active .gloss-term").length;
  check(core === window.LK_DATA.glossary.groups.reduce((n, g) => n + g.terms.length, 0), "core glossary");
  click("#gloss-scope");
  check(document.querySelectorAll(".view.active .gloss-term").length === window.LK_DATA.courseStats.terms, "extended glossary");
  click("#gloss-scope");
  change($("#gloss-q"), "RadixAttention");
  check($("#gloss-sglang .gloss-term:not([hidden])"), "engine glossary search");
  change($("#gloss-q"), "");
  click("#gloss-sglang .gloss-go");
  await settle();
  check($("#view-sglang.active.stage-explore") && !$(glossaryTab).classList.contains("active"), "glossary to SGLang");
  await go("#kv/4");
  const box = $(".view.active .kv-main");
  box.scrollTop += 132;
  await settle();
  const y = box.scrollTop;
  click("#study-open");
  check($("#study").open, "open");
  change($("#section-note"), "<b>核对笔记</b>");
  click("#study-content [data-star]");
  check($("#section-note").value.includes("核对笔记") && !$("#notes-list b"), "escaped notes persisted");
  check(progress.load().stars.length === 1, "favorite");
  click("#study-content [data-star]");
  check(!progress.load().stars.length, "unfavorite");
  for (const button of document.querySelectorAll("#study-tabs button")) {
    button.click();
    checkFit();
  }
  for (const opt of document.querySelectorAll("#study-tabs optgroup option")) {
    tab(opt.value);
    checkFit();
  }
  tab("设置与备份");
  click('[data-reader="focus"]');
  change($('[data-reader="size"]'), 18);
  change($('[data-reader="width"]'), 720);
  check(getComputedStyle($("#tabs")).display === "none" && box.clientHeight > 100, "focus");
  check(getComputedStyle(box.querySelector(".kv-page p")).fontSize === "18px", "font size");
  click('[data-reader="focus"]');
  change($('[data-reader="size"]'), 14);
  change($('[data-reader="width"]'), 1000);
  click("#study-close");
  box.scrollTop = y;
  await settle();
  await go("#think");
  click(".view.active [data-resume]");
  await settle();
  check(Math.abs(box.scrollTop - y) < 2, "resume " + y + " != " + box.scrollTop);
  await go("#gpu/2");
  click(".view.active .study-term");
  check($("#study-results a"), "glossary link");
  for (const query of ["cached_attention", "pass@k", "KV 大小", "GPU", "显存"]) {
    change($("#study-query"), query);
    check($("#study-results a"), "search " + query);
    checkFit();
  }
  change($("#study-query"), "RoPE");
  check($('#study-results a[href="#math/rope"]'), "math in site search");
  tab("实验室");
  document.querySelectorAll("#lab-fields details").forEach(el => el.open = true);
  const field = name => $('[data-lab-field="' + name + '"]');
  checkFit();
  click('[data-lab="saveA"]');
  change(field("tp"), 8);
  check($("#lab-output [role=alert]") && $('[data-lab="json"]').disabled, "reject invalid parallelism");
  change(field("tp"), 2);
  change(field("mode"), "Mooncake PD");
  click('[data-lab="saveB"]');
  check($("#lab-output table tr").cells.length === 4, "compare lab");
  checkFit();
  const savedLab = progress.load().lab;
  check(savedLab.A.tp === 1 && savedLab.B.tp === 2, "independent slots");
  const file = new File([JSON.stringify({ format: "whykvc-lab-1", config: savedLab.A })], "lab.json");
  await window.LK.lab.action($("#study-content"), null, file);
  check(field("tp").value === "1", "lab restored");
  tab("案例");
  const scenarios = document.querySelectorAll("[data-case]");
  check(scenarios.length === 12, "case count");
  for (const scenario of scenarios) {
    scenario.open = true;
    const control = scenario.querySelector("select");
    change(control, control.options[1].value);
    checkFit();
    check(!scenario.innerText.includes("NaN"), "case result");
  }
  change($("[data-case] textarea"), "案例假设");
  tab("复习");
  click("[data-synthesis]");
  check($("#study-content article [role=status] a"), "synthesis links");
  tab("路线");
  check($("#study-content").querySelectorAll("details").length >= 7, "paths");
  click("#study-close");
  const prior = progress.load();
  const q = window.LK_DATA.think.quiz[0];
  prior.pre.answers[q.id] = (q.answer + 1) % q.options.length;
  progress.save(prior);
  click("#study-open");
  tab("复习");
  check($("#study-content details")?.textContent.includes(q.why), "missed pretest");
  click("#study-close");
  await go("#calc?presetId=qwen30b&quant=q4&kv=q8&gpu=a100&ctx=8192&batch=2&hostGb=32&notes=private");
  check(calc.config().batch === 2 && calc.config().ctx === 8192 && !location.hash.includes("private"), "share sanitization");
  change($('.view.active [data-field="turn"]'), 256);
  change($('.view.active [data-field="hit"]'), 75);
  click(".view.active [data-next-turn]");
  click('[data-study="实验"]');
  const first = $("#share-link").value;
  check(!first.includes("file:") && !first.includes("private"), "no local file paths or unknown parameters");
  click('[data-save="A"]');
  click('[data-save="star"]');
  click("#study-close");
  change($('.view.active [data-field="batch"]'), 4);
  click('[data-study="实验"]');
  click('[data-save="B"]');
  check($("#share-link").value !== first && $("#study-content table") && !$("#share-link").value.includes("笔记"), "compare");
  checkFit();
  const p = progress.load();
  check(calc.compare(p.experiments.B).cost < calc.compare(p.experiments.A).cost, "batch amortization");
  const report = study.report(p, false);
  check(["核对笔记", "学习验证", "案例假设", "实验记录", "a100", q.why].every(v => report.includes(v)), "report");
  const saved = backup.snapshot();
  progress.save({ ...p, notebook: {} });
  backup.restore(saved);
  check(!Object.keys(backup.parse(backup.previous()).progress.notebook).length && progress.load().notebook[p.last.id] === undefined,
    "restore after switching chapters");
  check(Object.values(progress.load().notebook).includes("<b>核对笔记</b>"), "imported note");
  backup.restore(backup.previous());
  check(!Object.keys(progress.load().notebook).length, "undo");
  click("#study-close");
  await go(first);
  check(calc.config().batch === 2 && calc.config().turn === 256 && calc.config().hit === 75 &&
    calc.config().ctx === 8448, "share replay");
  const ds = window.LK.deepseek;
  const set = (key, value) => change($('[data-ds="' + key + '"]'), value);
  change($('.view.active [data-field="preset"]'), ds.id);
  check($("#ds-results").textContent.includes("每卡余量") && $("#ds-links").hidden, "replica estimate");
  set("cards", 4);
  check($("#ds-results").textContent.includes("每卡缺口"), "GPU deficit");
  set("gpu", "b200");
  set("mode", "pd");
  set("qps", 2000);
  check($("#ds-guide").textContent.includes("链路不足"), "PD overload");
  set("ports", 4);
  check($("#ds-guide").textContent.includes("平均带宽可覆盖"), "PD link aggregation");
  set("mode", "ep");
  set("prompt", 1048575);
  check($("#ds-invalid").textContent && !$("#ds-results .stat"), "context validation");
  set("prompt", 65536);
  await settle();
  const links = [...document.querySelectorAll("#toc-calc .tool-sec")];
  check(links.length === 5 && links.every(el => document.getElementById(el.dataset.target)), "updated section navigation");
  check($("#ds-guide").textContent.includes("All-to-All") && !$("#ds-invalid").textContent, "EP estimate");
  click('.view.active [data-study="实验"]');
  click('[data-save="A"]');
  const shared = $("#share-link").value;
  check(backup.parse(backup.snapshot()).progress.experiments.A.config.mode === "ep", "EP backup");
  checkFit();
  click("#study-close");
  change($('.view.active [data-field="preset"]'), "qwen30b");
  check(!$("#ds-guide") && calc.config().presetId === "qwen30b", "return to Qwen");
  await go(shared);
  check(calc.config().mode === "ep" && calc.config().prompt === 65536 && calc.config().ports === 4, "EP replay");
  check(library.sections.filter(s => !s.view.startsWith("algo-")).length === window.LK_DATA.courseStats.steps, "section catalog");
}

// Walk the independent track without the per-route settling delay of the main reader.
export async function checkAlgorithms() {
  const { LK, LK_DATA: data } = window;
  const assert = (pass, message) => { if (!pass) throw Error(location.hash + " " + message); };
  const go = async route => {
    if (location.hash === route) return;
    const change = new Promise(resolve => window.addEventListener("hashchange", resolve, { once: true }));
    location.hash = route;
    assert(location.hash === route, "navigation to " + route);
    await change;
  };
  await go("#math");
  const links = [...document.querySelectorAll("#math-list .math-learn")];
  assert(links.length === data.algorithmChapters.length, "missing lessons");
  for (const [i, { view, sections, title }] of data.algorithmChapters.entries()) {
    // Three history updates per chapter. Keep the walk below Chrome's navigation rate limit.
    await new Promise(resolve => setTimeout(resolve, 180));
    assert(links[i].hash.startsWith("#" + view + "/"), "wrong start link");
    await go("#" + view + "/think");
    const active = document.querySelector(".view.active");
    const find = selector => active.querySelector(selector);
    const fits = () => find(".doc-main").scrollWidth <= find(".doc-main").clientWidth + 1;
    assert(active.id === "view-" + view && document.querySelector("#tabs > [data-view=math].active"), "active tab");
    assert(find(".doc-kicker").textContent.includes(title) && fits(), "think layout");
    assert(active.querySelectorAll(".qcard").length === 3 && !find(".qwhy"), "prediction");
    find("#stage-explore").click();
    assert(active.querySelectorAll("h2.sec-title").length === sections.length && find(".page-title").textContent === title, "sections");
    const select = find(".math-lab select");
    for (const [j, [, value]] of data[view].sections.experiment.samples.entries()) {
      select.selectedIndex = j;
      select.dispatchEvent(new Event("change"));
      assert(find(".math-lab output").textContent.includes("　" + value + "　"), "experiment " + j);
    }
    find(".math-lab details").open = true;
    assert(find(".train-code [data-line]") && find(".code-file-btn") && fits(), "code or overflow");
    find('[data-nav-stage="reflect"]').click();
    assert(find(".summarycard") && !find(".summarycard").open && !find(".quiz .qwhy") && fits(), "review");
    if (i === 0) {
      const questions = LK.progress.questions(view, LK.progress.lesson(view));
      questions.forEach((q, idx) => find('[data-cq="' + idx + '"][data-ci="' + q.answer + '"]').click());
      find("#chapter-quiz-submit").click();
      assert(LK.progress.lesson(view).quizScore === 3, "quiz scoring");
      find("#chapter-quiz-reset").click();
      find("#stage-review-done").click();
      assert(LK.backup.parse(LK.backup.snapshot()).progress.lessons[view].summary, "backup");
      find("#stage-next-chapter").click();
      assert(document.body.dataset.view === data.algorithmChapters[1].view, "next lesson");
    }
    if (i === links.length - 1) {
      find("#stage-next-chapter").click();
      assert(location.hash === "#math" && document.querySelector("#math-progress").textContent.includes("1 / "), "return to directory");
    }
  }
  return links.length;
}
