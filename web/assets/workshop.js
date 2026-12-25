/* Thinking-first views: prediction quiz, multi-ask simulator, attribution +
 * reflection. These views ask the reader to commit to a guess/answer before
 * revealing evidence. */
(function () {
  const LK = (window.LK = window.LK || {});
  const W = (LK.workshop = LK.workshop || {});
  const fmt = (n) => Number(n).toLocaleString("en-US");
  const esc = (s) =>
    String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  const go = (view, step, stage) =>
    document.dispatchEvent(new CustomEvent("lk:navigate", { detail: { view, step, stage } }));

  // KV 体积统一按十进制 GB 展示（与 GPU 标称 24GB/80GB 对齐）。
  const kvGb = (tokens, kib) => ((tokens * kib * 1024) / 1e9).toFixed(2);

  const ROADMAP = window.LK_DATA.chapterGroups.filter(group => group.id !== "professional");
  const { order: ALL_CHAPTERS, labels: CHAPTER_LABELS } = LK.chapters;
  const LEARNING_VIEWS = ["think", ...ALL_CHAPTERS];
  const { load: loadProgress, save: saveProgress } = LK.progress;
  let draftPre = {};
  let draftPost = {};

  const calcP = (n) => {
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return String(n);
  };
  const gb = (n) => (n >= 100 ? n.toFixed(0) : n.toFixed(1)) + " GB";

  function row(k, v) {
    return '<div class="lrow"><span>' + esc(k) + "</span><code>" + esc(v) + "</code></div>";
  }

  function csspec(k, v) {
    return '<div class="spec"><span>' + esc(k) + "</span><b>" + esc(v) + "</b></div>";
  }

  /* ------------------------------------------------- learning context */

  function contextCard(context, presets, p) {
    const preset = presets.find((x) => x.id === context.modelId) || presets[0];
    const m = preset.math;
    const gpu = context.gpus.find((g) => g.id === p.gpu) || context.gpus[0];
    const ctx = context.kvContext || 32768;
    const { kvBytes, totalBytes, decodeTok: decodeMax } = LK.model.estimate(preset, gpu, ctx);
    const need = totalBytes / LK.model.GB;
    const spare = gpu.vram - need;
    const tone = gpu.unified ? "bad" : spare >= 2 ? "ok" : spare >= 0 ? "warn" : "bad";
    const flops = LK.model.prefill(preset, 10000);
    const prefillMin = gpu.bf16 ? flops / (gpu.bf16 * 1e12) : 0;
    const fitText =
      tone === "ok"
        ? "显存宽裕，可以开更长上下文"
        : tone === "warn"
        ? "能跑，但只剩约 " + spare.toFixed(1) + " GB，上下文和并发都要克制"
        : "放不下 / 会大量 offload，需要更小量化或更大显存";
    return (
      '<div class="learnctx">' +
      '<div class="ctx-title"><span>本次学习设定</span><b>' + esc(preset.name) + "</b></div>" +
      '<p class="note">' + esc(context.note) + "</p>" +
      '<div class="ctx-chips"><span>认识 GPU（GPU / NPU / 国产算力）</span><span>① KV cache 章</span>' +
      "<span>② Prefix 章（含多次提问）</span><span>③ PagedAttention 章</span>" +
      "<span>④ LMCache 章</span><span>⑤ Mooncake 章</span><span>⑥ SGLang HiCache 章</span><span>⑦ KV 系统评估章</span>" +
      "<span>推理网络（NCCL / 无损）</span><span>认识 LLM（结构 / 训练 / 推理引擎）</span>" +
      "<span>LLM 优化（FlashAttention / 量化 / 投机）</span><span>LLM 评测（benchmark / pass@k）</span></div>" +
      '<div class="ctx-grid">' +
      '<div class="ctx-model"><h4>LLM 信息</h4>' +
      row("总参数 / 激活", calcP(m.total) + " / " + calcP(m.active)) +
      row("层数 / hidden", preset.layers + " 层 / " + preset.hidden) +
      row("Q / KV 头", preset.q_heads + " / " + preset.kv_heads + "（head_dim " + preset.head_dim + "）") +
      row("FFN / Expert", preset.experts
        ? preset.experts + " expert（top-" + preset.top_k + "，宽 " + preset.expert_inter + "）"
        : "FFN " + preset.ffn) +
      row("词表 / 上下文", preset.vocab + " / " + preset.max_pos) +
      row("KV / token", (m.kv_bytes / 1024).toFixed(0) + " KiB") +
      row("权重 Q4 / BF16", gb(m.weights_q4_gb) + " / " + gb(m.weights_bf16_gb)) +
      "</div>" +
      '<div class="ctx-gpu"><h4>GPU 硬件（点击切换）</h4>' +
      '<div class="gpu-row">' +
      context.gpus
        .map(
          (g) =>
            '<button class="gpu' + (g.id === gpu.id ? " on" : "") + '" data-gpu="' + g.id + '">' +
            esc(g.name) + "</button>"
        )
        .join("") +
      "</div>" +
      '<div class="gpu-specs">' +
      csspec("显存", gpu.unified ? gpu.vram + " GB（统一内存）" : gpu.vram + " GB") +
      csspec("带宽", gpu.bandwidth + " GB/s") +
      csspec("BF16 算力", gpu.bf16 + " TFLOPS") +
      csspec("PCIe", gpu.pcie ? "≈" + gpu.pcie + " GB/s" : "—") +
      "</div>" +
      '<p class="fit ' + tone + '">' + esc(preset.name) + " Q4 " + gb(m.weights_q4_gb) +
      " + " + (ctx / 1024).toFixed(0) + "K KV " + (kvBytes / 1e9).toFixed(2) +
      " GB + 运行时 ≈ " + need.toFixed(1) + " GB → " + esc(fitText) + "</p>" +
      '<p class="note">decode 理论上限 ≈ <b>' + Math.round(decodeMax) + " tok/s</b>" +
      "（每步读激活权重 + 全部 KV）；10K prefill 计算下限 ≈ <b>" + prefillMin.toFixed(1) +
      " s</b>。实际通常再差 2–3 倍。</p>" +
      '<p class="note">' + esc(gpu.note) + "</p>" +
      "</div></div></div>"
    );
  }

  /* --------------------------------------------------------- test cards */

  function testCards(qs, answers, submitted) {
    return qs
      .map((q, i) => {
        const chosen = answers[q.id];
        const opts = q.options
          .map((opt, k) => {
            let cls = "qopt";
            if (chosen === k) cls += " chosen";
            if (submitted) {
              if (k === q.answer) cls += " correct";
              else if (chosen === k) cls += " wrong";
            }
            return (
              '<button class="' + cls + '" data-q="' + q.id + '" data-i="' + k + '"' +
              (submitted ? " disabled" : "") + ">" +
              String.fromCharCode(65 + k) + ". " + esc(opt) + "</button>"
            );
          })
          .join("");
        const why = submitted
          ? '<div class="qwhy"><b>' + (chosen === q.answer ? "✓" : "✗") + "</b> " + esc(q.why) + "</div>"
          : "";
        const summary = q.summary
          ? '<p class="qsummary">' + esc(q.summary) + "</p>"
          : "";
        const detail = q.detail
          ? '<details class="qdetail"><summary>背景 / 怎么想</summary><p>' + esc(q.detail) + "</p></details>"
          : "";
        return (
          '<article class="qcard' + (submitted ? " answered" : "") + '">' +
          '<div class="qhead"><span class="qtag">' + esc(q.tag) + "</span>" +
          '<span class="qnum">Q' + (i + 1) + "</span></div>" +
          '<p class="qtext">' + esc(q.q) + "</p>" + summary + detail +
          '<div class="qopts">' + opts + "</div>" + why + "</article>"
        );
      })
      .join("");
  }

  function scoreOf(qs, answers) {
    return qs.filter((q) => answers[q.id] === q.answer).length;
  }

  function bindTest(el, qs, kind, rerender) {
    const p = loadProgress();
    if (p[kind]) {
      const reset = el.querySelector("#" + kind + "-reset");
      if (reset) {
        reset.addEventListener("click", () => {
          const pp = loadProgress();
          pp[kind] = null;
          saveProgress(pp);
          if (kind === "pre") draftPre = {};
          else draftPost = {};
          rerender();
        });
      }
      return;
    }
    el.querySelectorAll("[data-q]").forEach((b) =>
      b.addEventListener("click", () => {
        const draft = kind === "pre" ? draftPre : draftPost;
        draft[b.dataset.q] = +b.dataset.i;
        rerender();
      })
    );
    const submit = el.querySelector("#" + kind + "-submit");
    if (submit) {
      submit.addEventListener("click", () => {
        const draft = kind === "pre" ? draftPre : draftPost;
        if (Object.keys(draft).length < qs.length) return;
        const pp = loadProgress();
        pp[kind] = { answers: Object.assign({}, draft), score: scoreOf(qs, draft), at: Date.now() };
        saveProgress(pp);
        rerender();
      });
    }
  }

  /* ------------------------------------------------------- pre-test view */

  // 收束定位：先给一条 3 小时的 KV 核心路径，其余章节明确标成进阶选修。
  const CORE_PATH = [
    { view: "anatomy", label: "LLM 结构", time: "40 分钟", href: "#anatomy/think" },
    { view: "kv", label: "单请求 KV cache", time: "45 分钟", href: "#kv/think" },
    { view: "prefix", label: "Prefix cache", time: "45 分钟", href: "#prefix/think" },
    { view: "paged", label: "PagedAttention", time: "40 分钟", href: "#paged/think" },
    { view: "calc", label: "显存计算器", time: "15 分钟", href: "#calc" },
  ];

  function roadmapHTML() {
    const lessons = loadProgress().lessons || {};
    const done = view => !!lessons[view]?.summary;
    const chapterLink = (c) => {
      const ok = done(c.view);
      return '<a class="rm-node' + (ok ? " done" : "") + '" href="#' + esc(c.view) +
        '/think" aria-label="' + esc(c.label || c.title) + (ok ? "（已完成）" : "") + '">' +
        '<span class="rm-node-top"><b>' + esc(c.label || c.title) + "</b>" +
        (ok ? '<span class="rm-check" aria-hidden="true">✓</span>' : "") + "</span>" +
        '<small>' + esc(c.note) + "</small></a>";
    };
    const phases = ROADMAP.map((p, index) => {
      const total = p.chapters.length;
      const ok = p.chapters.filter((c) => done(c.view)).length;
      return '<div class="rm-phase">' +
        '<div class="rm-phase-head"><span class="rm-no">' + String(index + 1).padStart(2, "0") + "</span><b>" + esc(p.title) +
        '</b><span class="rm-progress">' + ok + " / " + total + "</span></div>" +
        '<div class="rm-nodes">' + p.chapters.map(chapterLink).join("") + "</div>" +
        (p.tools ? '<div class="rm-tools"><span>工具</span>' + p.tools.map((t) =>
          '<a class="rm-tool" href="#' + esc(t.view) + '">' + esc(t.label) + "</a>"
        ).join("") + "</div>" : "") +
        "</div>";
    }).join("");

    const electives = ROADMAP.flatMap(g => g.chapters.map(c => c.view)).filter(view => !CORE_PATH.some(c => c.view === view)).length;
    const core = CORE_PATH.map((c, i) => {
      const ok = c.view !== "calc" && done(c.view);
      return (i ? '<span class="rm-core-arrow" aria-hidden="true">→</span>' : "") +
        '<a class="rm-core-step' + (ok ? " done" : "") + '" href="' + esc(c.href) + '">' +
        '<span class="n">' + String(i + 1).padStart(2, "0") + "</span>" +
        "<b>" + esc(c.label || c.title) + "</b><small>" + esc(c.time) + (ok ? " · ✓" : "") + "</small></a>";
    }).join("");

    return '<section class="roadmap" aria-labelledby="roadmap-title">' +
      '<div class="roadmap-head"><div><p class="kicker">学习路线图</p>' +
      '<h2 id="roadmap-title">先走 KV 核心路径，再按需选学</h2></div>' +
      '<span class="roadmap-meta">核心 5 站 · 约 3 小时 · 进阶 ' + electives + ' 章</span></div>' +
      '<div class="rm-core">' +
      '<div class="rm-core-head"><div><p class="kicker">KV 核心路径</p>' +
      "<h3>从 LLM 结构到显存账本</h3></div><span>约 3 小时 · 5 站</span></div>" +
      '<div class="rm-core-steps">' + core + "</div>" +
      '<p class="rm-core-note">只学 KV 就走这条；GPU / NPU / CUDA / 训练 / 推理引擎 / 网络 / 优化 / 评测 / LMCache / Mooncake / HiCache / KV 系统评估是进阶选修，按工作场景挑。</p>' +
      "</div>" +
      '<details class="roadmap-more">' +
      '<summary><b>完整地图 · 进阶选修</b><span>带 ✓ 的是已完成章节；也可以直接点任意章节跳转。</span></summary>' +
      '<div class="rm-route">' +
      '<a class="rm-endpoint rm-start" href="#think"><span class="rm-dot">00</span><span><b>🤔 猜猜看 · 前测</b><small>先猜，再学</small></span></a>' +
      phases +
      '<a class="rm-endpoint rm-finish" href="#feedback"><span class="rm-dot">' + String(ROADMAP.length + 1).padStart(2, "0") + '</span><span><b>学习反馈</b><small>后测 / 对照</small></span></a>' +
      "</div></details></section>";
  }

  W.renderThink = function (el, data) {
    const p = loadProgress();
    // 题目数量变化（例如 6 → 10）时，旧基线不再可比：作废旧分数。
    if (p.pre && Object.keys(p.pre.answers || {}).length !== data.quiz.length) {
      p.pre = null;
      saveProgress(p);
    }
    const submitted = !!p.pre;
    const answers = submitted ? p.pre.answers : draftPre;
    const n = data.quiz.length;
    const chosen = Object.keys(draftPre).length;

    const status = submitted
      ? "<span>已提交 · " + p.pre.score + " / " + n + "</span>"
      : "<span>已选 " + chosen + " / " + n + "</span>";
    const scoreBox = submitted
      ? '<div class="scorebox"><b>' + p.pre.score + " / " + n + "</b><span>" +
        (p.pre.score === n ? "全对。带着「为什么」去读，而不是找答案" : "记住选错的那几题；读完回来做后测") +
        "</span></div>"
      : "";
    const actions = submitted
      ? '<div class="test-actions"><button class="btn ghost" id="pre-reset">重做前测</button></div>'
      : '<div class="test-actions"><button class="btn primary" id="pre-submit" ' +
        (chosen < n ? "disabled" : "") + ">提交前测（" + chosen + " / " + n + "）</button>" +
        '<span class="tool-note">提交后才显示对错和解释；分数只用来和后测对照</span></div>';

    el.innerHTML =
      contextCard(data.context, data.presets, p) +
      LK.study.resumeHTML(p) +
      roadmapHTML() +
      LK.topics.directory(p) +
      '<div class="qprogress"><span>前测 · 凭直觉选，不查资料</span>' + status + "</div>" +
      '<div class="quiz">' + testCards(data.quiz, answers, submitted) + "</div>" +
      scoreBox + actions;

    bindTest(el, data.quiz, "pre", () => W.renderThink(el, data));
    el.querySelectorAll("[data-gpu]").forEach((b) =>
      b.addEventListener("click", () => {
        const pp = loadProgress();
        pp.gpu = b.dataset.gpu;
        saveProgress(pp);
        W.renderThink(el, data);
      })
    );
  };

  /* ================================================================ reuse */

  const reuseState = { mode: "turn", turns: 3, requests: 3 };

  W.renderReuse = function (el, reuse, opts = {}) {
    const compact = !!opts.compact;
    const head = compact
      ? '<div class="viz-head"><h3>多次提问 · 多轮 vs 多请求</h3>' +
        '<span class="sub">切换场景，看 prefill 与 KV 占用的变化</span></div>'
      : '<p class="kicker">一次提问 / 多次提问</p>' +
        '<h1 class="page-title">KV cache 到底在哪一步起作用？</h1>' +
        '<p class="page-lead">同一次提问（一次 prefill + 多步 decode）、同一会话的多次提问（多轮）、' +
        "多个请求的多次提问（共享前缀）——三种场景复用同一个缓存，但省的东西不一样。" +
        "先操作，再回答下面的问题。</p>";
    el.innerHTML =
      head +
      '<div class="mode-tabs">' +
      '<button data-mode="turn" class="' + (reuseState.mode === "turn" ? "on" : "") + '">同一会话 · 多轮</button>' +
      '<button data-mode="request" class="' + (reuseState.mode === "request" ? "on" : "") + '">多个请求 · 共享前缀</button>' +
      "</div>" +
      '<div id="reuse-body"></div>';

    el.querySelectorAll("[data-mode]").forEach((b) =>
      b.addEventListener("click", () => {
        reuseState.mode = b.dataset.mode;
        W.renderReuse(el, reuse, opts);
      })
    );
    const body = el.querySelector("#reuse-body");
    if (reuseState.mode === "turn") renderTurn(body, reuse, el, opts);
    else renderRequests(body, reuse, el, opts);
  };

  function stat(label, value, sub) {
    return (
      '<div class="stat"><div class="stat-label">' + label + "</div>" +
      '<div class="stat-value">' + value + "</div>" +
      (sub ? '<div class="stat-sub">' + sub + "</div>" : "") +
      "</div>"
    );
  }

  function bars(rows) {
    const max = Math.max(1, ...rows.map((r) => r.value));
    return (
      '<div class="bars">' +
      rows
        .map(
          (r) =>
            '<div class="barrow ' + (r.cls || "") + '">' +
            '<span class="barlabel">' + r.label + "</span>" +
            '<div class="bar"><i style="width:' + Math.max(2, (r.value / max) * 100) + '%"></i></div>' +
            '<span class="barvalue">' + fmt(r.value) + "</span>" +
            "</div>"
        )
        .join("") +
      "</div>"
    );
  }

  function renderTurn(body, reuse, root, opts) {
    const n = reuseState.turns;
    const turns = reuse.turns.slice(0, n);
    const nc = turns.reduce((a, t) => a + t.prefill_nocache, 0);
    const c = turns.reduce((a, t) => a + t.prefill_cache, 0);
    const saved = nc - c;
    const pct = nc ? Math.round((saved / nc) * 100) : 0;
    const last = turns[turns.length - 1];

    body.innerHTML =
      '<div class="reuse-toolbar"><div class="controls">' +
      '<button class="btn" data-act="add" ' + (n >= 5 ? "disabled" : "") + ">再问一次 +1</button>" +
      '<button class="btn ghost" data-act="reset">重置</button>' +
      '<span class="tool-note">第 ' + n + " 轮 · 每次提问新增 50 token，回答 100 token</span>" +
      "</div></div>" +
      '<div class="compare">' +
      stat("不缓存 · 累计 prefill", fmt(nc) + " tok", "每轮重算整段历史") +
      stat("有缓存 · 累计 prefill", fmt(c) + " tok", "第 1 轮 " + (reuse.system + reuse.user) +
        " tok，之后每轮 " + reuse.user + " tok") +
      stat("省下的 prefill", pct + "%", fmt(saved) + " tok 没有重算") +
      "</div>" +
      bars([
        { label: "不缓存", value: nc, cls: "warn" },
        { label: "缓存历史 K/V", value: c, cls: "good" },
      ]) +
      '<div class="convo">' +
      '<div class="bubble sys"><span>system</span>' + fmt(reuse.system) + " tok</div>" +
      turns
        .map(
          (t) =>
            '<div class="bubble user"><span>第 ' + t.i + " 问</span>" + fmt(reuse.user) + " tok</div>" +
            '<div class="bubble ai"><span>回答</span>' + fmt(reuse.answer) + " tok · 本轮 prefill " +
            (t.i === 1 ? reuse.system + reuse.user : reuse.user) + " tok</div>"
        )
        .join("") +
      "</div>" +
      '<p class="note">当前缓存里的历史：<b>' + fmt(last.kv_tokens) + " tok</b> ≈ " +
      kvGb(last.kv_tokens, reuse.token_kib) + " GB（96 KiB/token）。" +
      "无论用不用 cache，这些历史 K/V 都要留在显存里 —— <b>多轮对话省的是重复计算，不省显存</b>。</p>" +
      thinkBox(
        "多轮对话里，缓存越攒越多，为什么还是划算？它省的到底是什么？",
        "省的是每一轮把历史重新 prefill 的计算。显存不省，反而随对话增长；" +
          "所以引擎还要做上下文压缩/淘汰——那是引擎的策略，不是 LLM 的数学。"
      ) +
      '<div class="reuse-actions"><button class="btn primary" data-go="request">换个场景：多个请求共享前缀 →</button></div>';

    bindReuseControls(body, reuse, root, opts, {
      add: () => { reuseState.turns = Math.min(5, n + 1); W.renderReuse(root, reuse, opts); },
      reset: () => { reuseState.turns = 1; W.renderReuse(root, reuse, opts); },
    });
  }

  function renderRequests(body, reuse, root, opts) {
    const n = reuseState.requests;
    const reqs = reuse.requests.slice(0, n);
    const ncPrefill = reqs.reduce((a, r) => a + r.prefill_nocache, 0);
    const cPrefill = reqs.reduce((a, r) => a + r.prefill_cache, 0);
    const ncKv = n * (reuse.system + reuse.question);
    const cKv = reuse.system + n * reuse.question;
    const prefillPct = Math.round(((ncPrefill - cPrefill) / ncPrefill) * 100);
    const kvPct = Math.round(((ncKv - cKv) / ncKv) * 100);

    body.innerHTML =
      '<div class="reuse-toolbar"><div class="controls">' +
      '<button class="btn" data-act="add" ' + (n >= 5 ? "disabled" : "") + ">新增请求 +1</button>" +
      '<button class="btn ghost" data-act="reset">重置</button>' +
      '<span class="tool-note">' + n + " 个请求 · system " + reuse.system +
      " tok 完全相同 · 每个问题 " + reuse.question + " tok</span></div></div>" +
      '<div class="compare">' +
      stat("累计 prefill · 不共享", fmt(ncPrefill) + " tok", "每个请求都重新算 system") +
      stat("累计 prefill · 共享前缀", fmt(cPrefill) + " tok", "system 只算一次，之后只算新问题") +
      stat("KV 占用 · 不共享", fmt(ncKv) + " tok", "≈ " + kvGb(ncKv, reuse.token_kib) + " GB") +
      stat("KV 占用 · 共享", fmt(cKv) + " tok", "≈ " + kvGb(cKv, reuse.token_kib) + " GB") +
      "</div>" +
      '<div class="sharedblocks">' +
      '<div class="block shared"><b>共享前缀块</b><span>' + fmt(reuse.system) + " tok · 引用计数 " + n + "</span></div>" +
      reqs
        .map(
          (r) =>
            '<div class="block private"><b>请求 ' + r.i + " 私有</b><span>" +
            fmt(reuse.question) + " tok</span></div>"
        )
        .join("") +
      "</div>" +
      bars([
        { label: "prefill 不共享", value: ncPrefill, cls: "warn" },
        { label: "prefill 共享", value: cPrefill, cls: "good" },
        { label: "KV 不共享", value: ncKv, cls: "warn" },
        { label: "KV 共享", value: cKv, cls: "good" },
      ]) +
      '<p class="note">省下 <b>' + prefillPct + "%</b> 的 prefill、<b>" + kvPct + "%</b> 的 KV 显存。" +
      "显存能省，是因为同一段前缀的块被 <b>引用计数共享</b>，只存一份；计算能省，是因为哈希命中了这段前缀。" +
      "当前共享前缀让 KV 从 " + fmt(ncKv) + " tok 降到 " + fmt(cKv) + " tok（system 只存一份，问题各自私有）。</p>" +
      thinkBox(
        "如果 3 个请求的 system prompt 前 190 token 一样、后 10 token 不同，还能共享多少？",
        "只能共享完全相同的那 190 token（按块粒度，可能更少）。前缀缓存匹配的是 token 前缀链，" +
          "从第一个不同的 token 开始，后面的 K/V 都不能复用——这是 common prefix 的定义，也是引擎按块做 hash 的原因。"
      ) +
      '<div class="reuse-actions"><button class="btn primary" data-go="turn">回到多轮对话 →</button></div>';

    bindReuseControls(body, reuse, root, opts, {
      add: () => { reuseState.requests = Math.min(5, n + 1); W.renderReuse(root, reuse, opts); },
      reset: () => { reuseState.requests = 1; W.renderReuse(root, reuse, opts); },
    });
  }

  function bindReuseControls(body, reuse, root, opts, fns) {
    body.querySelectorAll('[data-act="add"]').forEach((b) => b.addEventListener("click", fns.add));
    body.querySelectorAll('[data-act="reset"]').forEach((b) => b.addEventListener("click", fns.reset));
    body.querySelectorAll("[data-go]").forEach((b) =>
      b.addEventListener("click", () => {
        reuseState.mode = b.dataset.go;
        W.renderReuse(root, reuse, opts);
      })
    );
  }

  function thinkBox(q, a) {
    return (
      '<details class="thinkbox"><summary>想一想：' + esc(q) + "</summary>" +
      '<p>' + esc(a) + "</p></details>"
    );
  }

  /* ============================================================ feedback */

  W.renderFeedback = function (el, data) {
    const p = loadProgress();
    let pre = p.pre;
    let post = p.post;
    const qs = data.postTest.questions;
    const n = qs.length;
    // 题目数量变化时，旧前/后测分数作废，避免用旧分母展示。
    if (p.pre && Object.keys(p.pre.answers || {}).length !== data.preQuiz.length) {
      p.pre = null;
      pre = null;
      saveProgress(p);
    }
    if (p.post && Object.keys(p.post.answers || {}).length !== qs.length) {
      p.post = null;
      post = null;
      saveProgress(p);
    }
    const head =
      '<p class="kicker">学习反馈</p>' +
      '<h1 class="page-title">学完再答一遍</h1>' +
      '<p class="page-lead">' + esc(data.postTest.note) + "</p>";

    if (!post) {
      const count = Object.keys(draftPost).length;
      const preLine = pre
        ? '<p class="note">你的前测：<b>' + pre.score + " / " + n + "</b>。做完下面的后测，就能看到前后对照。</p>"
        : '<p class="note">还没做前测；后测只能单独看分数，无法对照。建议下次先做前测。</p>';
      el.innerHTML = head + preLine +
        '<div class="qprogress"><span>后测 · 已选 ' + count + " / " + n + "</span><span>不计时，凭理解选</span></div>" +
        '<div class="quiz">' + testCards(qs, draftPost, false) + "</div>" +
        '<div class="test-actions"><button class="btn primary" id="post-submit" ' +
        (count < n ? "disabled" : "") + ">提交后测（" + count + " / " + n + "）</button>" +
        '<span class="tool-note">提交后生成学习反馈</span></div>';
      bindTest(el, qs, "post", () => W.renderFeedback(el, data));
      return;
    }

    const delta = pre ? post.score - pre.score : null;
    const rows = data.preQuiz
      .map((preQ) => {
        const postQ = qs.find((q) => q.tag === preQ.tag) || qs[0];
        const preOk = pre ? pre.answers[preQ.id] === preQ.answer : null;
        const postOk = post.answers[postQ.id] === postQ.answer;
        let status = "维持";
        let cls = "ok";
        if (preOk === null) { status = "仅后测"; cls = ""; }
        else if (!preOk && postOk) { status = "提升"; cls = "good"; }
        else if (preOk && !postOk) { status = "退步"; cls = "bad"; }
        else if (!preOk && !postOk) { status = "仍需复习"; cls = "bad"; }
        return (
          "<tr><td>" + esc(preQ.tag) + "</td>" +
          "<td>" + (preOk === null ? "—" : preOk ? "✓" : "✗") + "</td>" +
          "<td>" + (postOk ? "✓" : "✗") + "</td>" +
          '<td class="' + cls + '">' + status + "</td></tr>"
        );
      })
      .join("");

    const wrong = qs.filter((q) => post.answers[q.id] !== q.answer);
    const suggestions = wrong
      .map((q) => {
        const sg = q.suggest || {};
        return (
          '<button class="btn" data-go="' + esc(sg.view || "kv") + '" data-step="' +
          (sg.step || 1) + '" data-stage="' + esc(sg.stage || "") + '">去复习：' +
          esc(q.tag) + " →</button>"
        );
      })
      .join("");
    const visitedViews = p.views.filter((v) => LEARNING_VIEWS.includes(v)).length;
    const totalSteps = data.totalSteps;
    const doneSteps = p.steps.filter(s => !s.startsWith("algo-")).length;
    const when = (t) => (t ? new Date(t).toLocaleString() : "—");
    const lessonsContent = (window.LK_DATA && LK_DATA.lessons) || {};
    const chapterQuizRows = ALL_CHAPTERS.filter((ch) => (lessonsContent[ch] && (lessonsContent[ch].quiz || []).length))
      .map((ch) => {
        const qs = lessonsContent[ch].quiz;
        const l = (p.lessons || {})[ch] || {};
        const done = !!l.quizSubmitted;
        const sc = done ? (l.quizScore || 0) : null;
        return "<tr><td>" + esc(CHAPTER_LABELS[ch]) + "</td><td>" +
          (done ? sc + " / " + qs.length : "未做") + "</td><td>" +
          (done ? (sc === qs.length ? "全对" : "可回看") : "—") + "</td></tr>";
      })
      .join("");

    el.innerHTML = head +
      '<div class="compare">' +
      stat("前测", pre ? pre.score + " / " + n : "未做", pre ? when(pre.at) : "没有基线") +
      stat("后测", post.score + " / " + n, when(post.at)) +
      stat("变化", delta === null ? "—" : (delta >= 0 ? "+" : "") + delta,
        delta === null ? "无法比较" : delta > 0 ? "有提升" : delta === 0 ? "持平" : "退步，建议回看") +
      "</div>" +
      '<h3 class="sec-title">按概念对照</h3>' +
      '<div class="table-wrap"><table class="tagtable"><thead><tr>' +
      "<th>概念</th><th>前测</th><th>后测</th><th>状态</th></tr></thead><tbody>" +
      rows + "</tbody></table></div>" +
      '<h3 class="sec-title">学习完成度</h3>' +
      '<div class="completion">' +
      "<div><b>" + doneSteps + " / " + totalSteps + "</b><span>探索过的步骤</span></div>" +
      "<div><b>" + visitedViews + " / " + LEARNING_VIEWS.length + "</b><span>访问过的学习视图</span></div>" +
      "</div>" +
      (chapterQuizRows
        ? '<h3 class="sec-title">章节测验</h3>' +
          '<div class="table-wrap"><table class="tagtable"><thead><tr>' +
          "<th>章节</th><th>得分</th><th>状态</th></tr></thead><tbody>" + chapterQuizRows + "</tbody></table></div>"
        : "") +
      '<h3 class="sec-title">建议回看</h3>' +
      (suggestions
        ? '<div class="suggestions">' + suggestions + "</div>"
        : '<p class="note">后测全对，没有必须回看的概念。可以回到各章「总结」把理解写下来。</p>') +
      '<div class="summarycard"><b>概要</b><p>' +
      esc((data.summary && data.summary.brief) || data.takeaway || "") + "</p>" +
      (data.summary && data.summary.detail
        ? '<details><summary>详细描述</summary><p>' + esc(data.summary.detail) + "</p></details>"
        : "") +
      "</div>" +
      '<div class="test-actions"><button class="btn ghost" id="post-reset">重做后测</button>' +
      '<button class="btn ghost" data-go="think">回到前测 →</button></div>';

    bindTest(el, qs, "post", () => W.renderFeedback(el, data));
    el.querySelectorAll("[data-go]").forEach((b) =>
      b.addEventListener("click", () => {
        const step = b.dataset.step ? +b.dataset.step - 1 : undefined;
        go(b.dataset.go, step, b.dataset.stage || undefined);
      })
    );
  };

})();
