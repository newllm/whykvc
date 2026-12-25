(function () {
  const LK = window.LK = window.LK || {};
  const PROGRESS_KEY = "whykvc.progress.v1";
  const ROADMAP = window.LK_DATA?.chapterGroups || [];
  const entries = ROADMAP.flatMap(group => group.chapters);
  const ALL_CHAPTERS = entries.map(ch => ch.view);
  const algorithms = window.LK_DATA.algorithmChapters;
  const all = entries.concat(algorithms);
  const CHAPTER_LABELS = Object.fromEntries(all.map(ch => [ch.view, ch.title]));
  LK.chapters = { entries, algorithms, all, order: ALL_CHAPTERS, labels: CHAPTER_LABELS };

  // 按键保留最后一次快照。写入失败后不能再读回磁盘里的旧进度。
  const snapshots = new Map();
  const volatileKeys = new Set();

  function useMemory(key) {
    volatileKeys.add(key);
    const warning = document.getElementById("storage-warning");
    if (warning) warning.hidden = false;
  }

  function readRecord(key) {
    if (!volatileKeys.has(key)) {
      try {
        const raw = localStorage.getItem(key);
        const value = JSON.parse(raw || "{}");
        if (!value || typeof value !== "object" || Array.isArray(value)) throw new TypeError(key);
        snapshots.set(key, raw || "{}");
        return value;
      } catch {
        useMemory(key);
      }
    }
    return JSON.parse(snapshots.get(key) || "{}");
  }

  function writeRecord(key, value) {
    const raw = JSON.stringify(value);
    snapshots.set(key, raw);
    if (volatileKeys.has(key)) return;
    try {
      localStorage.setItem(key, raw);
    } catch {
      useMemory(key);
    }
  }

  // Keep the storage key stable. Revisions cover the question, options and answer.
  const schema = 2;
  const versions = window.LK_DATA?.bankVersions || {};
  function migrate(raw) {
    const p = { pre: null, post: null, gpu: "rtx4090", views: [], steps: [], ...raw };
    const prior = p.bankVersions || {};
    const changed = key => prior[key] !== undefined && prior[key] !== versions[key];
    if (!Array.isArray(p.steps)) p.steps = [];
    if (!Array.isArray(p.views)) p.views = [];
    for (const kind of ["pre", "post"]) {
      const qs = kind === "pre" ? LK_DATA.think.quiz : LK_DATA.think.postTest.questions;
      if (p[kind] && (changed(kind) || qs.some(q => !Number.isInteger(p[kind].answers?.[q.id]) ||
        q.options[p[kind].answers[q.id]] === undefined))) p[kind] = null;
    }
    for (const ch of Object.keys(p.lessons || {})) {
      const l = p.lessons?.[ch];
      if (!l) continue;
      if (changed(ch + ".quiz")) Object.assign(l, { quizAnswers: {}, quizScore: null, quizSubmitted: false, quizRound: 0 });
      if (changed(ch + ".think")) Object.assign(l, { thinkAnswers: {}, think: false });
    }
    p.version = schema;
    p.bankVersions = versions;
    return p;
  }

  function loadProgress() {
    const raw = readRecord(PROGRESS_KEY);
    if (raw.version > schema) {
      // Never replace a record produced by a newer reader.
      useMemory(PROGRESS_KEY);
      snapshots.delete(PROGRESS_KEY);
      return migrate({});
    }
    const next = migrate(raw);
    if (raw.version !== schema || JSON.stringify(raw.bankVersions) !== JSON.stringify(versions)) saveProgress(next);
    return next;
  }
  function saveProgress(p) {
    writeRecord(PROGRESS_KEY, { ...p, version: schema, bankVersions: versions });
  }
  LK.progress = {
    load: loadProgress,
    migrate,
    temporary: () => volatileKeys.has(PROGRESS_KEY),
    save: saveProgress,
    recordView(view) {
      const p = loadProgress();
      if (!p.views.includes(view)) {
        p.views.push(view);
        saveProgress(p);
      }
    },
    recordStep(id) {
      const p = loadProgress();
      if (!p.steps.includes(id)) {
        p.steps.push(id);
        saveProgress(p);
      }
    },
  };

  function lessonOf(chapter) {
    const p = loadProgress();
    const base = {
      think: false,
      thinkAnswers: {},
      exploreMax: 0,
      reflect: false,
      reflectText: {},
      summary: false,
      summaryText: "",
      summaryAt: null,
      quizAnswers: {},
      quizScore: null,
      quizSubmitted: false,
    };
    return Object.assign(base, ((p.lessons || {})[chapter]) || {});
  }

  function saveLesson(chapter, patch) {
    const p = loadProgress();
    p.lessons = p.lessons || {};
    p.lessons[chapter] = Object.assign(lessonOf(chapter), patch);
    saveProgress(p);
  }

  LK.progress.questions = (chapter, saved) => {
    const lesson = LK_DATA.lessons[chapter];
    const pool = lesson.quiz.concat(lesson.extraQuiz);
    return lesson.quiz.map((_, i) => {
      const index = ((saved.quizRound || 0) + i) % pool.length;
      return { ...pool[index], reviewStep: lesson.quizSteps[index] };
    });
  };
  LK.progress.lesson = lessonOf;
  LK.progress.saveLesson = saveLesson;

  LK.progress.notes = {
    load: () => readRecord("whykvc.reflect.v1"),
    save: notes => writeRecord("whykvc.reflect.v1", notes),
    temporary: () => volatileKeys.has("whykvc.reflect.v1"),
  };
})();
