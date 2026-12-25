/* Portable, local-only learner data. Import is validated before any write. */
(function () {
  const { LK, LK_DATA: data } = window;
  const { progress, library, calc } = LK;
  const undoKey = "whykvc.beforeImport.v1";
  const check = ok => { if (!ok) throw new Error("备份结构或数据无效，请检查文件与课程版本。"); };
  const record = x => !!x && typeof x === "object" && !Array.isArray(x);
  const string = x => typeof x === "string";
  const nonnegative = x => Number.isFinite(x) && x >= 0;
  function map(value, predicate) {
    check(record(value) && Object.entries(value).every(([k, v]) => predicate(v, k)));
  }
  function answers(value, qs, complete, indexed = false) {
    check(record(value));
    const keys = qs.map((q, i) => String(indexed ? i : q.id ?? i));
    map(value, (n, key) => Number.isInteger(n) && qs[keys.indexOf(key)]?.options[n] !== undefined);
    if (complete) check(Object.keys(value).length === qs.length);
    return qs.filter((q, i) => value[keys[i]] === q.answer).length;
  }
  function validateExperiment(e) {
    check(record(e) && record(e.config) && nonnegative(e.price) && e.price <= 1e6);
    const expected = calc.normalize(e.config);
    // Generic presets saved before per-turn controls have neither field.
    if ("turn" in expected && !("turn" in e.config) && !("hit" in e.config)) {
      e.config.turn = expected.turn;
      e.config.hit = expected.hit;
    }
    check(Object.entries(expected).every(([k, v]) => e.config[k] === v));
    e.config = expected;
    return true;
  }
  function parse(text) {
    const raw = JSON.parse(text, (k, v) => {
      check(!["__proto__", "prototype", "constructor"].includes(k));
      return v;
    });
    check(raw?.format === "whykvc-1" && record(raw.progress));
    const input = raw.progress;
    check(input.version === 2 && Array.isArray(input.views) && input.views.every(string) &&
      Array.isArray(input.steps) && input.steps.every(string) && string(input.gpu));
    check(new Set(input.steps).size === input.steps.length && new Set(input.views).size === input.views.length);
    check(input.views.every(view => library.catalog.has(view) || ["think", "feedback", "calc", "glossary", "math"].includes(view)));
    check(input.steps.every(step => {
      const [view, index, extra] = step.split(":");
      return extra === undefined && (library.byHash.has("#" + view + "/" + index) ||
        (index === undefined && data.kv.steps.some(s => s.id === view)));
    }));
    map(input.bankVersions, string);
    map(raw.notes, string);
    if ("lessons" in input) map(input.lessons, (l, ch) => record(l) && library.catalog.has(ch));
    for (const key of ["pre", "post"]) {
      const test = input[key];
      if (test !== null) {
        check(record(test) && nonnegative(test.at) && record(test.answers));
        if (input.bankVersions[key] === data.bankVersions[key]) {
          answers(test.answers, key === "pre" ? data.think.quiz : data.think.postTest.questions, true);
        }
      }
    }
    for (const key of Object.keys(data.bankVersions)) {
      // Backups made before the algorithm track have no question revisions for these lessons.
      if (key.startsWith("algo-") && !input.lessons?.[key.split(".")[0]]) continue;
      check(string(input.bankVersions[key]));
    }
    const p = progress.migrate(input);
    raw.progress = p;
    for (const key of ["pre", "post"]) {
      if (p[key]) p[key].score = answers(p[key].answers, key === "pre" ? data.think.quiz : data.think.postTest.questions, true);
    }
    for (const [ch, l] of Object.entries(p.lessons || {})) {
      const lesson = data.lessons[ch];
      for (const key of ["think", "summary", "reflect", "quizSubmitted", "attributionSubmitted"]) {
        if (key in l) check(typeof l[key] === "boolean");
      }
      for (const key of ["openText", "summaryText"]) if (key in l) check(string(l[key]));
      if (l.summaryAt != null) check(nonnegative(l.summaryAt));
      if ("exploreMax" in l) check(Number.isSafeInteger(l.exploreMax) && l.exploreMax >= 0);
      if ("reflectText" in l) map(l.reflectText, string);
      if ("attribution" in l) map(l.attribution, v => ["model", "gpu", "engine"].includes(v));
      answers(l.thinkAnswers ?? {}, lesson.think, l.think);
      if ("quizRound" in l) check(Number.isSafeInteger(l.quizRound) && l.quizRound >= 0);
      const score = answers(l.quizAnswers ?? {}, progress.questions(ch, l), l.quizSubmitted, true);
      l.quizScore = l.quizSubmitted ? score : null;
    }
    if ("last" in p) check(record(p.last) && library.byId.has(p.last.id) && nonnegative(p.last.top));
    if ("notebook" in p) map(p.notebook, (v, k) => string(v) && library.byId.has(k));
    if ("lab" in p) {
      check(record(p.lab) && p.lab.current);
      map(p.lab, (c, key) => ["current", "A", "B"].includes(key) && !LK.labModel.constraints(c));
    }
    if ("cases" in p) map(p.cases, LK.cases.validate);
    if ("stars" in p) {
      check(Array.isArray(p.stars) && p.stars.every(id => library.catalog.has(id) || library.byId.has(id) ||
        library.formulas.some(f => id === f.equation)));
    }
    if ("experiments" in p) map(p.experiments, (e, k) => ["A", "B"].includes(k) && validateExperiment(e));
    if ("savedConfigs" in p) check(Array.isArray(p.savedConfigs) && p.savedConfigs.every(validateExperiment));
    if ("reader" in p) check(record(p.reader) && typeof p.reader.focus === "boolean" &&
      [14, 16, 18, 20].includes(p.reader.size) && [720, 860, 1000].includes(p.reader.width));
    return raw;
  }

  const snapshot = () => JSON.stringify({ format: "whykvc-1", progress: progress.load(), notes: progress.notes.load() });
  function previous() {
    try { return localStorage.getItem(undoKey); } catch { return null; }
  }
  function restore(text) {
    const next = parse(text);
    const before = snapshot();
    if (progress.temporary() || progress.notes.temporary()) throw new Error("当前存储受限，请先导出备份。");
    // The previous snapshot is kept even after a successful restore. Both keys
    // are written synchronously so a quota failure can roll back the first.
    try {
      localStorage.setItem(undoKey, before);
      const key = "whykvc.progress.v1";
      const old = localStorage.getItem(key);
      localStorage.setItem(key, JSON.stringify(next.progress));
      try {
        localStorage.setItem("whykvc.reflect.v1", JSON.stringify(next.notes));
      } catch (error) {
        if (old === null) localStorage.removeItem(key);
        else localStorage.setItem(key, old);
        throw error;
      }
    } catch {
      throw new Error("无法保存完整备份，未导入。请检查浏览器存储空间。");
    }
  }
  LK.backup = { snapshot, parse, previous, restore };
})();
