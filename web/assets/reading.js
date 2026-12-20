window.LK.createReading = function ({ D, esc }) {
  function pad2(n) {
    return String(n).padStart(2, "0");
  }

  function kvFlowSectionHTML(ch, step, i, cfg) {
    const ranges = step.codeRanges || [];
    const guessRefs = ((D.lessons[ch] || {}).think || [])
      .map((q, qi) => ({ q, qi }))
      .filter(({ q }) => q.step === i)
      .map(({ qi }) => '<a class="guess-ref" href="#' + ch + '/think">💡 对应猜猜看 Q' + (qi + 1) + "</a>")
      .join("");
    const guessBlock = guessRefs ? '<div class="guess-refs">' + guessRefs + "</div>" : "";
    const rangeLabel = ranges.length
      ? "本节代码 " + ranges.slice().sort((a, b) => a.start - b.start)
        .map((r) => r.start + "–" + r.end).join(" · ") + " 行"
      : "";
    const code = ranges.length
      ? '<div class="kv-sec-code"><div class="pane-head">' +
        '<button type="button" class="file code-file-btn" data-code-open="' + i +
        '" title="打开代码阅读框：' + esc(cfg.codeFile) + '">' + esc(cfg.codeFile) +
        '<em aria-hidden="true">⤢</em></button>' +
        '<span class="pane-meta">' + rangeLabel + '</span></div>' +
        '<div class="code-scroll" data-kv-code="' + i + '"></div></div>'
      : "";
    const think = step.think
      ? '<details class="thinkbox step-think"><summary>猜猜看：' + esc(step.think.q) +
        "</summary><p>" + esc(step.think.a) + "</p></details>"
      : "";
    const viz = step.viz && step.viz !== "none"
      ? '<div class="kv-sec-viz" data-kv-viz="' + i + '"></div>'
      : "";
    return '<section class="kv-sec" data-kv-sec="' + i + '" id="' + ch + '-sec-' + i + '">' +
      '<div class="sec-pos">' + pad2(i + 1) + " / " + pad2(cfg.n) + "</div>" +
      "<h2>" + esc(step.title) + "</h2>" +
      guessBlock +
      '<p class="hint">' + esc(step.hint) + "</p>" +
      think +
      code +
      '<div class="doc-body">' + step.bodyHTML + "</div>" +
      '<div class="doc-foot">讲解：<a href="../' + esc(cfg.docFile) +
      '" target="_blank" rel="noopener" class="doc-foot-link" data-doc-open="' + i +
      '" title="打开文档阅读框">' + esc(cfg.docFile) + '</a> · 代码：<a href="../' + esc(cfg.codeFile) +
      '" target="_blank" rel="noopener" class="code-foot-link" data-code-open="' + i +
      '" title="打开代码阅读框">' + esc(cfg.codeFile) + "</a></div>" +
      viz +
      "</section>";
  }

  return { kvFlowSectionHTML };
};
