window.LK.createMenus = function ({ ALL_CHAPTERS, chapterStepIndex }) {
  const directTabs = document.querySelectorAll("#tabs > [data-view]");
  const navGroups = Array.from(document.querySelectorAll("#tabs [data-nav-group]")).map((root) => {
    const trigger = root.querySelector("[data-nav-trigger]");
    const label = root.querySelector("[data-nav-label]");
    return {
      trigger,
      menu: root.querySelector(".nav-menu"),
      label,
      base: label.textContent,
    };
  });

  function closeNavMenus(except) {
    navGroups.forEach((g) => {
      if (g === except || g.menu.hidden) return;
      g.menu.hidden = true;
      g.trigger.setAttribute("aria-expanded", "false");
    });
  }

  function resetMenuPos(g) {
    g.menu.style.position = "";
    g.menu.style.left = "";
    g.menu.style.right = "";
    g.menu.style.top = "";
    g.menu.style.width = "";
  }

  function placeNavMenu(g) {
    resetMenuPos(g);
    if (window.innerWidth <= 980) {
      // Fixed + full width on mobile: an absolutely positioned menu that
      // starts off-screen widens the layout viewport before it is clamped.
      const r = g.trigger.getBoundingClientRect();
      g.menu.style.position = "fixed";
      g.menu.style.left = "12px";
      g.menu.style.right = "12px";
      g.menu.style.top = Math.round(r.bottom + 6) + "px";
      g.menu.style.width = "auto";
      return;
    }
    const rect = g.menu.getBoundingClientRect();
    const overflow = rect.right - (window.innerWidth - 12);
    if (overflow > 0) g.menu.style.left = -Math.min(overflow, rect.left - 12) + "px";
  }

  function openNavMenu(g) {
    closeNavMenus(g);
    g.menu.hidden = false;
    g.trigger.setAttribute("aria-expanded", "true");
    placeNavMenu(g);
    const first = g.menu.querySelector('[aria-current="true"]') || g.menu.querySelector('[role="menuitem"]');
    if (first) first.focus();
  }

  function toggleNavMenu(g) {
    if (g.menu.hidden) {
      openNavMenu(g);
    } else {
      g.menu.hidden = true;
      g.trigger.setAttribute("aria-expanded", "false");
    }
  }

  function syncNavGroups(view) {
    directTabs.forEach(tab => {
      const active = tab.dataset.view === view || (tab.dataset.view === "math" && view.startsWith("algo-"));
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-current", String(active));
    });
    let stepNo = null;
    if (ALL_CHAPTERS.includes(view)) {
      stepNo = chapterStepIndex(view) + 1;
    }
    navGroups.forEach((g) => {
      const items = Array.from(g.menu.querySelectorAll("[data-view]"));
      const sameView = items.filter((b) => b.dataset.view === view);
      const stepped = sameView.filter((b) => b.dataset.step);
      const plain = sameView.filter((b) => !b.dataset.step);
      const active =
        stepped.filter((b) => +b.dataset.step === stepNo)[0] ||
        (stepped.length ? null : plain[0] || sameView[0] || null);
      items.forEach((b) => {
        b.classList.toggle("active", b === active);
        b.setAttribute("aria-current", b === active ? "true" : "false");
      });
      const isCourse = g.menu.id === "menu-course" && ALL_CHAPTERS.includes(view) && !view.startsWith("algo-");
      const short = isCourse && (!active || active.dataset.short === "总览")
        ? window.LK.chapters.labels[view] : active?.dataset.short;
      g.trigger.classList.toggle("active", !!short);
      g.label.textContent = g.base;
      if (short) {
        const context = document.createElement("span");
        context.className = "nav-context";
        context.textContent = " · " + short;
        g.label.append(context);
      }
    });
  }

  function bindMenus() {
    navGroups.forEach((g) => {
      g.trigger.addEventListener("click", () => toggleNavMenu(g));
      g.trigger.addEventListener("keydown", (e) => {
        if (e.key === "ArrowDown") {
          e.preventDefault();
          openNavMenu(g);
        } else if (e.key === "Escape" && !g.menu.hidden) {
          e.preventDefault();
          closeNavMenus();
        }
      });
      g.menu.addEventListener("click", (e) => {
        if (!e.target.closest('[role=menuitem]')) return;
        closeNavMenus();
        g.trigger.focus();
      });
      g.menu.addEventListener("keydown", (e) => {
        const items = Array.from(g.menu.querySelectorAll('[role="menuitem"]'));
        const i = items.indexOf(document.activeElement);
        if (e.key === "Escape") {
          e.preventDefault();
          closeNavMenus();
          g.trigger.focus();
        } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
          e.preventDefault();
          if (!items.length) return;
          const step = e.key === "ArrowDown" ? 1 : -1;
          items[(i + step + items.length) % items.length].focus();
        } else if (e.key === "Home" || e.key === "End") {
          e.preventDefault();
          items[e.key === "Home" ? 0 : items.length - 1].focus();
        } else if (e.key === "Tab") {
          closeNavMenus();
          g.trigger.focus();
        }
      });
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest || !e.target.closest("#tabs .nav-group")) closeNavMenus();
    });
    document.addEventListener("scroll", (e) => {
      if (e.target.closest && e.target.closest(".nav-menu")) return;
      closeNavMenus();
    }, true);
    window.addEventListener("resize", () => closeNavMenus());
  }

  return { bindMenus, closeNavMenus, syncNavGroups };
};
