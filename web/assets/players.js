window.LK.createPlayers = function ({ LK, TR, MAX_GEN }) {
  const kvFlowStops = {};

  function stopKvFlowViz(ch) {
    const arr = kvFlowStops[ch];
    if (!arr) return;
    arr.forEach((fn) => fn());
    kvFlowStops[ch] = [];
  }

  function registerKvVizStop(ch, fn) {
    if (!kvFlowStops[ch]) kvFlowStops[ch] = [];
    kvFlowStops[ch].push(fn);
  }

  function mountKvFlowViz(ch, i, slot, step) {
    if (!slot || !step.viz || step.viz === "none") return;

    if (ch === "kv") {
      let genStep = MAX_GEN;
      let playing = false;
      let timer = null;
      let ctx = null;
      const rerender = () => LK.viz.render(slot, step, ctx);
      const stop = () => {
        if (timer) { clearInterval(timer); timer = null; }
        if (playing) { playing = false; if (slot.isConnected) rerender(); }
      };
      ctx = {
        trace: TR,
        get genStep() { return genStep; },
        get playing() { return playing; },
        setGenStep(v) {
          genStep = Math.max(0, Math.min(MAX_GEN, v));
          rerender();
        },
        togglePlay() {
          if (playing) { stop(); return; }
          if (genStep >= MAX_GEN) genStep = 0;
          playing = true;
          rerender();
          timer = setInterval(() => {
            if (genStep >= MAX_GEN) { stop(); return; }
            genStep += 1;
            rerender();
          }, 420);
        },
      };
      registerKvVizStop(ch, stop);
      rerender();
      return;
    }

    if (ch === "prefix") {
      if (step.viz === "reuse") {
        LK.workshop.renderReuse(slot, LK_TRACES.kv.reuse, { compact: true });
        return;
      }
      const local = {
        scenario: step.scenario || "shared",
        snap: 0,
      };
      if (!LK_TRACES.prefix.scenarios[local.scenario]) local.scenario = "shared";
      let playing = false;
      let timer = null;
      let ctx = null;
      const data = () => LK_TRACES.prefix.scenarios[local.scenario];
      const rerender = () => LK.vizPrefix.render(slot, step, ctx);
      const stop = () => {
        if (timer) { clearInterval(timer); timer = null; }
        if (playing) { playing = false; if (slot.isConnected) rerender(); }
      };
      ctx = {
        trace: LK_TRACES.prefix,
        state: local,
        get playing() { return playing; },
        setScenario(sc) {
          local.scenario = LK_TRACES.prefix.scenarios[sc] ? sc : "shared";
          local.snap = 0;
          stop();
          rerender();
        },
        setSnap(snap) {
          local.snap = Math.max(0, Math.min(data().snapshots.length - 1, snap));
          stop();
          rerender();
        },
        togglePlay() {
          if (playing) { stop(); return; }
          if (local.snap >= data().snapshots.length - 1) local.snap = 0;
          playing = true;
          rerender();
          timer = setInterval(() => {
            if (local.snap >= data().snapshots.length - 1) { stop(); return; }
            local.snap += 1;
            rerender();
          }, 420);
        },
      };
      registerKvVizStop(ch, stop);
      rerender();
      return;
    }

    const local = { snap: 0, sel: "seq-b", block: null };
    let playing = false;
    let timer = null;
    let ctx = null;
    const snaps = () => LK_TRACES.paged.snapshots;
    const rerender = () => LK.vizPaged.render(slot, step, ctx);
    const stop = () => {
      if (timer) { clearInterval(timer); timer = null; }
      if (playing) { playing = false; if (slot.isConnected) rerender(); }
    };
    ctx = {
      trace: LK_TRACES.paged,
      state: local,
      get playing() { return playing; },
      setSnap(snap) {
        local.snap = Math.max(0, Math.min(snaps().length - 1, snap));
        stop();
        rerender();
      },
      setSel(sel) {
        local.sel = sel;
        stop();
        rerender();
      },
      setBlock(block) {
        local.block = block;
        stop();
        rerender();
      },
      togglePlay() {
        if (playing) { stop(); return; }
        local.snap = 0;
        playing = true;
        rerender();
        timer = setInterval(() => {
          if (local.snap >= snaps().length - 1) { stop(); return; }
          local.snap += 1;
          rerender();
        }, 420);
      },
    };
    registerKvVizStop(ch, stop);
    rerender();
  }

  return { mountKvFlowViz, stopKvFlowViz };
};
