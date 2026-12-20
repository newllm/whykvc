/* #glossary: chapter-grouped proper nouns / abbreviations with a live filter.
 * Content comes from web/tools/glossary.json (validated at build time against
 * each chapter's own sources); this module only renders + filters it. */
(function () {
  const LK = (window.LK = window.LK || {});
  const G = (LK.glossary = LK.glossary || {});
  const esc = (s) =>
    String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  // Search is punctuation/space-insensitive: Q/K/V == QKV == qkv.
  const norm = (s) =>
    String(s || "")
      .toLowerCase()
      .replace(/[\s\u3000，。！？、；：,.!?;:'"“”‘’（）()\[\]【】\/·_+→-]/g, "");

  const state = { raw: "", q: "" };

  function termHTML(term) {
    const hay = norm([term.term, term.en, term.desc, (term.aliases || []).join(" ")].join(" "));
    const en = term.en ? '<span class="gloss-en">' + esc(term.en) + "</span>" : "";
    return (
      '<article class="gloss-term" data-s="' + esc(hay) + '">' +
      "<h3><code>" + esc(term.term) + "</code>" + en + "</h3>" +
      '<p class="gloss-desc">' + esc(term.desc) + "</p>" +
      "</article>"
    );
  }

  function groupHTML(group, index, total) {
    const terms = group.terms || [];
    return (
      '<section class="gloss-group" id="gloss-' + esc(group.id) + '" data-chapter="' +
      esc(group.chapter) + '" aria-labelledby="gloss-' + esc(group.id) + '-title">' +
      '<div class="sec-pos">' + String(index + 1).padStart(2, "0") + " / " +
      String(total).padStart(2, "0") + '<span class="gloss-count" data-count>' +
      terms.length + " 个术语</span></div>" +
      '<div class="gloss-head-row">' +
      '<h2 class="sec-title" id="gloss-' + esc(group.id) + '-title">' + esc(group.title) + "</h2>" +
      (group.chapter
        ? '<button class="btn ghost gloss-go" type="button" data-go="' + esc(group.chapter) +
          '">去读这一章 →</button>'
        : "") +
      "</div>" +
      (group.intro ? '<p class="gloss-intro">' + esc(group.intro) + "</p>" : "") +
      '<div class="gloss-list">' + terms.map(termHTML).join("") + "</div>" +
      '<p class="gloss-empty" hidden>本章没有匹配的术语。</p>' +
      "</section>"
    );
  }

  function applyFilter(host) {
    const q = state.q;
    let shown = 0;
    const all = host.querySelectorAll(".gloss-term");
    all.forEach((term) => {
      const hit = !q || (term.dataset.s || "").includes(q);
      term.hidden = !hit;
      if (hit) shown++;
    });
    host.querySelectorAll(".gloss-group").forEach((section) => {
      const terms = section.querySelectorAll(".gloss-term");
      let n = 0;
      terms.forEach((term) => {
        if (!term.hidden) n++;
      });
      const count = section.querySelector("[data-count]");
      if (count) count.textContent = q ? n + " / " + terms.length + " 个术语" : terms.length + " 个术语";
      const empty = section.querySelector(".gloss-empty");
      if (empty) empty.hidden = n > 0;
    });
    const total = host.querySelector("#gloss-total");
    if (total) {
      total.textContent = q
        ? "匹配 " + shown + " / " + all.length + " 个术语"
        : host.querySelectorAll(".gloss-group").length + " 章 · " + all.length + " 个术语";
    }
  }

  function bind(host) {
    if (host.dataset.glossBound === "1") return;
    host.dataset.glossBound = "1";
    host.addEventListener("input", (e) => {
      if (!e.target || e.target.id !== "gloss-q") return;
      state.raw = e.target.value;
      state.q = norm(state.raw);
      applyFilter(host);
    });
    host.addEventListener("keydown", (e) => {
      if (e.key !== "Escape" || !e.target || e.target.id !== "gloss-q") return;
      e.target.value = "";
      state.raw = "";
      state.q = "";
      applyFilter(host);
    });
    host.addEventListener("click", (e) => {
      const go = e.target.closest && e.target.closest("[data-go]");
      if (!go) return;
      document.dispatchEvent(
        new CustomEvent("lk:navigate", {
          detail: { view: go.dataset.go, stage: "explore" },
        })
      );
    });
  }

  G.render = function (host, data) {
    if (!host) return;
    const groups = state.all ? data.groups.concat(data.advancedGroups) : data.groups;
    if (!groups.length) {
      host.innerHTML = '<p class="note">名词表数据缺失：先运行 python3 web/tools/build.py。</p>';
      return;
    }
    const head =
      '<div class="gloss-head">' +
      '<button type="button" class="btn ghost" id="gloss-scope" aria-pressed="' + !!state.all + '">' +
      (state.all ? "仅看主线" : "包含专业专题") + '</button>' +
      (state.all ? '<h1 class="page-title">全部章节名词表</h1>' :
      (data.kicker ? '<p class="kicker">' + esc(data.kicker) + "</p>" : "") +
      '<h1 class="page-title">' + esc(data.title || "名词表") + "</h1>" +
      (data.lead ? '<p class="page-lead">' + esc(data.lead) + "</p>" : "") +
      (data.note ? '<p class="note gloss-note">' + esc(data.note) + "</p>" : "")) +
      "</div>" +
      '<div class="gloss-toolbar">' +
      '<label class="gloss-search"><span>搜索</span>' +
      '<input id="gloss-q" type="search" autocomplete="off" spellcheck="false" ' +
      'placeholder="PFC、KV/token、RoCE、昇腾…" aria-label="搜索术语、缩写或解释"></label>' +
      '<span class="gloss-total" id="gloss-total" aria-live="polite"></span>' +
      "</div>";

    host.innerHTML =
      head +
      groups.map((group, i) => groupHTML(group, i, groups.length)).join("");

    host.querySelector("#gloss-scope").onclick = () => {
      state.all = !state.all;
      G.render(host, data);
      host.querySelector("#gloss-scope").focus();
    };
    const input = host.querySelector("#gloss-q");
    if (input) input.value = state.raw;
    bind(host);
    applyFilter(host);
  };
})();
