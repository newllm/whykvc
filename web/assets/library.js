/* Search only teaching material. Test answers stay outside the index. */
(function () {
  const { LK, LK_DATA: data } = window;
  const { esc } = LK.ui;
  const { all: entries, labels } = LK.chapters;
  const catalog = new Map(entries.map(ch => [ch.view, ch]));
  const sections = entries.flatMap(({ view, sections }) => {
    const d = data[view];
    return (sections || d.steps).map((item, index) => {
      const part = sections ? (d.sections?.[item] || d[item]) : item;
      const key = sections ? item : item.id;
      const title = part.title || { gpuLoad: "权重加载", kernels: "计算内核", runtime: "运行时状态" }[key] || key;
      return { view, key, id: view + ":" + key, title, part, href: "#" + view + "/" + (index + 1) };
    });
  });
  const byId = new Map(sections.map(sec => [sec.id, sec]));
  const byHash = new Map(sections.map(sec => [sec.href, sec]));
  const chapterLink = view => '<a href="#' + view + '/think">' + esc(labels[view]) + '</a>';
  function guide(view) {
    const ch = catalog.get(view);
    if (view.startsWith("algo-")) {
      return '<div class="study-guide"><a href="#math">数学与算法</a> · ' + esc(ch.group) +
        '<p>' + esc(ch.goal) + '</p><a href="#' + view + '/1">直接阅读原理与算例 →</a></div>';
    }
    const next = entries.filter(c => c.requires.includes(view)).map(c => c.view);
    const d = data[view];
    const code = ch.sections ? ch.sections.indexOf("codeSection") + 1 : { kv: 6, prefix: 6, paged: 7 }[view];
    const source = view === "kv" ? (window.LK_TRACES.kv.source === "analytic" ? "公式推算" : "PyTorch 实际运行") :
      view === "prefix" ? "示例实际运行" : "教学仿真";
    return '<div class="study-guide"><b>' + ch.level + ' · 约 ' + ch.minutes + ' 分钟</b>　' + esc(ch.goal) +
      '<div>前置阅读　' + (ch.requires.map(chapterLink).join('、') || '可直接开始') +
      (next.length ? '　→　延伸阅读　' + next.map(chapterLink).join('、') : '') + '</div>' +
      '<div>' + source + ' · <a href="#' + view + '/' + code + '">核对源码 ' +
      esc(d.codeFile || d.simCode.file) + '</a>　时间与吞吐估算不代表硬件实测。</div></div>';
  }

  const terms = data.glossary.groups.concat(data.glossary.advancedGroups).flatMap(g => g.terms.map(t => ({ ...t, view: g.chapter })));
  function termHTML(t) {
    return '<strong>' + esc(t.term) + '</strong> ' + esc(t.en) + '<p>' + esc(t.desc) +
      '</p><a href="#' + t.view + '/1">去读「' + esc(labels[t.view]) + '」</a>';
  }
  // Mark the first occurrence of each term in prose, leaving code and controls alone.
  function annotate(root, view) {
    const ids = new Map();
    for (const [i, t] of terms.entries()) if (t.view === view || !ids.has(t.term)) ids.set(t.term, i);
    const names = [...ids.keys()].sort((a, b) => b.length - a.length)
      .map(s => s.replace(/[.*+?^$(){}|[\]\\]/g, "\\$&"));
    const pattern = new RegExp("(?<![a-zA-Z0-9_])(" + names.join("|") + ")(?![a-zA-Z0-9_])", "g");
    const seen = new Set();
    for (const p of root.querySelectorAll("p, li")) {
      if (p.closest("button, a, pre, code, .quiz, .kv-sec-viz, .thinkbox")) continue;
      for (const node of Array.from(p.childNodes)) {
        if (node.nodeType !== Node.TEXT_NODE) continue;
        const out = [];
        let start = 0;
        for (const m of node.data.matchAll(pattern)) {
          if (seen.has(m[0])) continue;
          seen.add(m[0]);
          const button = document.createElement("button");
          button.className = "study-term";
          button.dataset.term = ids.get(m[0]);
          button.textContent = m[0];
          button.setAttribute("aria-haspopup", "dialog");
          out.push(node.data.slice(start, m.index), button);
          start = m.index + m[0].length;
        }
        if (out.length) node.replaceWith(...out, node.data.slice(start));
      }
    }
  }

  const formulas = [
    ["anatomy", 3, "KV 大小", "K = 2 × L × Hkv × d × b × n", "每层每个 token 存 K、V 两个向量，每向量有 Hkv 个头，每头 d 个元素。乘层数 L、每元素 b 字节和 n 个 token 得到字节数。适用于等宽全注意力层，未计块对齐、共享或压缩元数据。"],
    ["transformer", 2, "注意力计算量", "F ≈ 4 × L × Hq × d × n²", "完整 QKᵀ 和 AV 各含 n² 个长度 d 的点积，每次乘加按 2 FLOP 计，再乘查询头数 Hq 与层数 L。未扣因果遮罩，也未计投影、softmax。"],
    ["gpu", 3, "Decode 吞吐上限", "R ≤ B × W / (A + B × K)", "同批 B 个请求一次迭代各产一个 token，共读 A 字节激活权重，每请求读 K 字节历史缓存。总字节除以带宽 W（B/s）得到秒数，再用 B 除以秒数。假设权重共享、访问 HBM 且带宽饱和，忽略计算与调度。"],
    ["nccl", 3, "Ring 每卡发送量", "V = 2 × (N − 1) × S / N", "N 卡各持 S 字节待规约数据。每轮发一个 S/N 字节的分片，规约散发、全收集各 N−1 轮。只计每卡发送的有效载荷，适用于均分的环。"],
    ["kveval", 7, "复用回本带宽", "W > D / (T − t)", "加载 D 字节耗时 D/W 秒，另有固定开销 t 秒。令总用时小于重算的 T 秒并移项，得到所需有效带宽（B/s）。假设串行执行且 T 大于 t，否则没有有限的回本带宽。"],
    ["mooncake", 7, "P/D 卡数配比", "P/D ≈ (n / rₚ) / (m / r𝒹)", "输入 n、输出 m 个 token，分别除以每卡 prefill 和 decode 吞吐（token/s），得到每请求两阶段卡秒数。相同请求速率下资源需求之比即配比。稳态估算，未计传输、缓存和排队。"],
  ].map(([view, step, title, equation, derivation]) => ({ view, title, equation, derivation, href: "#" + view + "/" + step }));

  function flatten(value) {
    if (value == null) return "";
    return typeof value === "object" ? Object.values(value).map(flatten).join(" ") : String(value);
  }
  function content(sec) {
    const { part, key, view } = sec;
    const d = data[view];
    const extra = [];
    if (sec.href.endsWith("/1")) extra.push(d.lead);
    if (part.codeRanges) {
      const body = document.createElement("template");
      body.innerHTML = part.bodyHTML;
      extra.push(part.hint, part.sectionTitle, body.content.textContent,
        ...part.codeRanges.map(r => d.lines.slice(r.start - 1, r.end)));
    } else {
      extra.push(part);
      if (key === "codeSection") extra.push(d.simCode, d.simOutput);
      if (key === "scriptSection") extra.push(d.code);
      if (view === "anatomy") extra.push(d[key], {
        composition: d.presets, package: d.files, pipeline: d.timeline, gpuFunctionMap: d.gpuFunctions,
      }[key]);
      if (view === "kveval" && key === "calc") extra.push(d.model, d.hitCurve);
    }
    return flatten(extra).replace(/\s+/g, " ");
  }
  let index;
  function search(query) {
    const q = query.trim().toLowerCase();
    if (!q) return [];
    if (!index) index = [
      ...data.math.flatMap(group => group.items.map(item => ({
        title: item.title, label: "数学与算法", href: "#math/" + item.id,
        text: flatten([group.title, item.question, item.rule, item.example]),
      }))),
      ...formulas.map(f => ({ ...f, text: f.equation + " " + f.derivation })),
      ...terms.map(t => ({ title: t.term, view: t.view, href: "#" + t.view + "/1", text: flatten([t.en, t.aliases, t.desc]) })),
      ...data.algorithmChapters.map(c => ({ title: c.title, view: c.view, href: "#" + c.view + "/think",
        label: "算法章节", text: c.goal })),
      ...sections.map(s => ({ ...s, text: content(s) })),
    ];
    return index.map(row => {
      const pos = row.text.toLowerCase().indexOf(q);
      const rank = row.title.toLowerCase().includes(q) ? 3 : pos >= 0 ? 2 : (row.label || labels[row.view]).toLowerCase().includes(q) ? 1 : 0;
      return { ...row, rank, excerpt: row.text.slice(Math.max(0, pos - 30), Math.max(0, pos) + 90) };
    }).filter(r => r.rank).sort((a, b) => b.rank - a.rank);
  }

  function mistakes(p) {
    const rows = [];
    for (const kind of ["pre", "post"]) {
      if (!p[kind]) continue;
      const post = data.think.postTest.questions;
      (kind === "pre" ? data.think.quiz : post).forEach(q => {
        const chosen = p[kind].answers[q.id];
        const { view, step, stage } = post.find(test => test.tag === q.tag).suggest;
        if (chosen !== q.answer) rows.push({ q, chosen, view, source: kind === "pre" ? "前测" : "后测",
          href: "#" + view + "/" + (step || (stage ? "reflect" : 1)) });
      });
    }
    for (const { view } of entries) {
      const result = p.lessons?.[view];
      if (!result?.quizSubmitted) continue;
      LK.progress.questions(view, result).forEach((q, i) => {
        const chosen = result.quizAnswers[i];
        if (chosen === q.answer) return;
        rows.push({ q, chosen, view, source: "章节测验", href: "#" + view + "/" + q.reviewStep });
      });
    }
    return rows;
  }
  LK.library = { sections, byId, byHash, catalog, chapterLink, guide, terms, termHTML, annotate, formulas, search, mistakes };
})();
