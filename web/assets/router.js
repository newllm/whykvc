window.LK.createRouter = function ({ state, VIEWS, ALL_CHAPTERS, STAGE_NAMES, chapterStepIndex, stageOf, setChapterStep, setView }) {
  function updateHash() {
    const view = VIEWS.includes(state.view) ? state.view : "think";
    let hash = "#" + view;
    if (ALL_CHAPTERS.includes(view)) {
      const ch = view;
      const stage = stageOf(ch);
      hash = stage === "explore" ? "#" + ch + "/" + (chapterStepIndex(ch) + 1) : "#" + ch + "/" + stage;
    }
    if (view === "calc" && location.hash.startsWith("#calc?")) hash = window.LK.calc.hash();
    window.LK.study.track(hash);
    if (location.hash !== hash) history.replaceState(null, "", hash);
  }

  function route() {
    const hash = location.hash.replace(/^#/, "");
    for (const ch of ALL_CHAPTERS) {
      if (hash === ch || hash.startsWith(ch + "/")) {
        const rest = hash.slice(ch.length + 1);
        const stage = rest === "summary" ? "reflect" : rest;
        if (STAGE_NAMES.includes(stage)) {
          state.stages[ch] = stage;
        } else if (/^\d+$/.test(rest)) {
          state.stages[ch] = "explore";
          setChapterStep(ch, +rest - 1);
        }
        setView(ch);
        updateHash();
        return;
      }
    }
    if (hash === "reuse") {
      state.stages.prefix = "explore";
      setChapterStep("prefix", 10);
      setView("prefix");
      updateHash();
      return;
    }
    if (hash === "reflect") {
      state.stages.kv = "reflect";
      setView("kv");
      updateHash();
      return;
    }
    if (hash.startsWith("math/")) {
      const id = hash.slice(5);
      if (window.LK.math.has(id)) {
        setView("math", id);
        window.LK.study.track("#" + hash);
      } else {
        setView("math");
        updateHash();
      }
      return;
    }
    if (hash.startsWith("calc?")) {
      window.LK.calc.restore(hash.slice(5));
      setView("calc");
      updateHash();
      return;
    }
    const view = VIEWS.includes(hash) ? hash : "think";
    setView(view);
    updateHash();
  }

  return { route, updateHash };
};
