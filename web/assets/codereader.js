/* Code reader modal: the explore stage shows snippets inline, and clicking
 * the file name opens the whole file here. Zero dependencies; classic script
 * so file:// keeps working. */
(function () {
  const LK = (window.LK = window.LK || {});

  let root = null;
  let panel = null;
  let titleEl = null;
  let metaEl = null;
  let codeEl = null;
  let docEl = null;
  let navSel = null;
  let footLabel = null;
  let modeBtn = null;
  let rawLink = null;
  let closeBtn = null;
  let hintEl = null;
  let view = null;
  let ranges = [];
  let docSections = [];
  let mode = "code";
  let onlySection = false;
  let lastFocus = null;
  let open = false;
  let bound = false;

  function ensure() {
    if (root) return true;
    root = document.getElementById("code-reader");
    if (!root) return false;
    panel = root.querySelector(".code-reader-panel");
    titleEl = document.getElementById("code-reader-title");
    metaEl = document.getElementById("code-reader-meta");
    codeEl = document.getElementById("code-reader-code");
    docEl = document.getElementById("code-reader-doc");
    navSel = document.getElementById("code-reader-nav");
    footLabel = document.getElementById("code-reader-foot-label");
    modeBtn = document.getElementById("code-reader-mode");
    rawLink = document.getElementById("code-reader-raw");
    closeBtn = document.getElementById("code-reader-close");
    hintEl = document.getElementById("code-reader-hint");
    if (!panel || !codeEl || !docEl || !modeBtn || !closeBtn) return false;
    if (!bound) {
      bound = true;
      root.addEventListener("click", (e) => {
        if (e.target.closest && e.target.closest("[data-code-close]")) close();
      });
      modeBtn.addEventListener("click", toggleMode);
      if (navSel) {
        navSel.addEventListener("change", () => {
          if (mode !== "doc") return;
          scrollToDocSection(navSel.value);
          const sec = docSections.filter((s) => s.id === navSel.value)[0];
          if (hintEl) hintEl.textContent = sec ? "已跳到：" + sec.title : "";
        });
      }
      // 文档里的目录链接是 #anchor：在框内跳转，不要改页面路由。
      docEl.addEventListener("click", (e) => {
        if (mode !== "doc") return;
        const a = e.target.closest && e.target.closest("a[href]");
        if (!a) return;
        const href = a.getAttribute("href") || "";
        if (href.charAt(0) !== "#") return;
        e.preventDefault();
        scrollToDocSection(decodeURIComponent(href.slice(1)));
      });
      document.addEventListener("keydown", onKeydown, true);
    }
    return true;
  }

  function focusables() {
    return Array.from(
      panel.querySelectorAll(
        'button:not([hidden]), [href]:not([hidden]), [tabindex]:not([tabindex="-1"])'
      )
    ).filter((node) => node.offsetParent !== null || node === document.activeElement);
  }

  function onKeydown(e) {
    if (!open) return;
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      close();
      return;
    }
    if (e.key !== "Tab") return;
    const items = focusables();
    if (!items.length) {
      e.preventDefault();
      panel.focus();
      return;
    }
    const first = items[0];
    const last = items[items.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  }

  function metaText(lines) {
    let text = "全文 " + lines.length + " 行";
    if (ranges.length) {
      text += " · 本节 " + ranges.map((r) => r.start + "–" + r.end).join(" / ") + " 行";
    }
    return text;
  }


  function scrollToDocSection(id) {
    if (!docEl || !id) return;
    const target = Array.from(docEl.querySelectorAll("[id]")).filter((n) => n.id === id)[0];
    if (!target) return;
    const top =
      docEl.scrollTop + target.getBoundingClientRect().top - docEl.getBoundingClientRect().top - 12;
    docEl.scrollTop = Math.max(0, top);
    docEl.querySelectorAll(".md-target").forEach((n) => n.classList.remove("md-target"));
    target.classList.add("md-target");
    if (navSel && navSel.value !== id) navSel.value = id;
  }

  function fillDocNav(sections) {
    if (!navSel) return;
    navSel.innerHTML = "";
    navSel.hidden = !sections.length;
    sections.forEach((sec) => {
      const option = document.createElement("option");
      option.value = sec.id;
      option.textContent =
        "　".repeat(Math.max(0, (sec.level || 2) - 2)) +
        ((sec.level || 2) > 2 ? "· " : "") +
        sec.title;
      navSel.appendChild(option);
    });
  }

  // Keep the page behind the dialog out of the tab order / accessibility tree.
  function setBackgroundLocked(locked) {
    ["#main", ".topbar", ".timeline"].forEach((sel) => {
      const node = document.querySelector(sel);
      if (!node) return;
      if (locked) {
        node.setAttribute("inert", "");
        node.setAttribute("aria-hidden", "true");
      } else {
        node.removeAttribute("inert");
        node.removeAttribute("aria-hidden");
      }
    });
  }

  function toggleMode() {
    if (mode !== "code" || !view || !ranges.length) return;
    onlySection = !onlySection;
    if (onlySection) view.showOnly(ranges);
    else view.showAll();
    modeBtn.textContent = onlySection ? "显示全文" : "只看本节";
    modeBtn.setAttribute("aria-pressed", String(onlySection));
    if (hintEl) {
      hintEl.textContent = onlySection
        ? "只看本节 · 点「显示全文」回到整份文件"
        : "";
    }
    view.scrollToLine(ranges[0].start);
  }

  function close(opts) {
    if (!root || !open) return;
    open = false;
    root.hidden = true;
    document.body.classList.remove("code-reader-open");
    setBackgroundLocked(false);
    if (codeEl) {
      codeEl.innerHTML = "";
      codeEl.hidden = false;
    }
    if (docEl) {
      docEl.innerHTML = "";
      docEl.hidden = true;
    }
    if (navSel) {
      navSel.innerHTML = "";
      navSel.hidden = true;
    }
    docSections = [];
    mode = "code";
    view = null;
    const restore = !opts || opts.restoreFocus !== false;
    if (restore && lastFocus && lastFocus.isConnected && typeof lastFocus.focus === "function") {
      lastFocus.focus();
    }
    lastFocus = null;
  }

  function openReader(opts) {
    if (!ensure()) return;
    const isDoc = typeof opts.html === "string" && opts.html.trim() !== "";
    const lines = Array.isArray(opts.lines) ? opts.lines : [];
    if (!isDoc && !lines.length) return;
    const file = opts.file || (isDoc ? "文档" : "代码");
    mode = isDoc ? "doc" : "code";
    docSections = isDoc ? (opts.sections || []).slice() : [];
    ranges = isDoc
      ? []
      : (opts.ranges || [])
        .filter((r) => r && r.start && r.end)
        .slice()
        .sort((a, b) => a.start - b.start);
    onlySection = false;
    lastFocus = opts.trigger || document.activeElement;

    titleEl.textContent = file;
    if (hintEl) hintEl.textContent = "";

    if (isDoc) {
      const anchor = opts.anchor || "";
      const current = docSections.filter((s) => s.id === anchor)[0];
      if (metaEl) metaEl.textContent = "全文 " + docSections.length + " 节";
      if (footLabel) footLabel.textContent = "文档阅读框 · 点目录跳转小节 · Esc 或点击遮罩关闭";
      fillDocNav(docSections);
      if (navSel) {
        navSel.hidden = !docSections.length;
        if (anchor) navSel.value = anchor;
      }
      codeEl.hidden = true;
      codeEl.innerHTML = "";
      docEl.hidden = false;
      docEl.innerHTML = opts.html;
      modeBtn.hidden = true;
      modeBtn.setAttribute("aria-pressed", "false");
      if (hintEl && current) hintEl.textContent = "已定位到当前小节";
    } else {
      if (metaEl) metaEl.textContent = metaText(lines);
      if (footLabel) footLabel.textContent = "代码阅读框 · Esc 或点击遮罩关闭";
      if (navSel) {
        navSel.innerHTML = "";
        navSel.hidden = true;
      }
      docEl.hidden = true;
      docEl.innerHTML = "";
      codeEl.hidden = false;
      modeBtn.hidden = !ranges.length;
      modeBtn.textContent = "只看本节";
      modeBtn.setAttribute("aria-pressed", "false");
    }

    if (rawLink) {
      if (opts.raw) {
        rawLink.href = opts.raw;
        rawLink.hidden = false;
      } else {
        rawLink.hidden = true;
      }
    }

    root.hidden = false;
    document.body.classList.add("code-reader-open");
    setBackgroundLocked(true);
    open = true;

    if (isDoc) {
      if (opts.anchor) scrollToDocSection(opts.anchor);
      else docEl.scrollTop = 0;
    } else {
      view = LK.codeview.mount(codeEl, lines);
      if (ranges.length) {
        view.highlight(ranges);
        view.scrollToLine(ranges[0].start);
      } else {
        codeEl.scrollTop = 0;
      }
    }
    // Start focus inside the dialog so Tab / Shift+Tab are trapped here.
    // The close button is the first stop and Esc works from anywhere.
    if (closeBtn) closeBtn.focus({ preventScroll: true });
  }

  LK.codereader = {
    open: openReader,
    close,
    isOpen() {
      return open;
    },
  };
})();
