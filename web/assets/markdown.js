(function () {
  const LK = window.LK = window.LK || {};
  const lessonOf = LK.progress.lesson;
  const CHAPTER_LABELS = LK.chapters.labels;
  /* ======================================= chapter quiz / markdown export */

  function inlineMd(node) {
    if (!node) return "";
    if (node.nodeType === 3) return String(node.nodeValue).replace(/\s+/g, " ");
    if (node.nodeType !== 1) return "";
    const tag = node.tagName.toLowerCase();
    const inner = () => Array.from(node.childNodes).map(inlineMd).join("");
    if (tag === "strong" || tag === "b") return "**" + inner().trim() + "**";
    if (tag === "em" || tag === "i") return "*" + inner().trim() + "*";
    if (tag === "code") return "`" + node.textContent + "`";
    if (tag === "a") return "[" + inner().trim() + "](" + (node.getAttribute("href") || "") + ")";
    if (tag === "br") return "  \n";
    if (tag === "img") return "![" + (node.getAttribute("alt") || "") + "](" + (node.getAttribute("src") || "") + ")";
    return inner();
  }

  function blockMd(node, out) {
    if (!node) return;
    if (node.nodeType === 3) {
      const t = String(node.nodeValue).replace(/\s+/g, " ").trim();
      if (t) out.push(t);
      return;
    }
    if (node.nodeType !== 1) return;
    const tag = node.tagName.toLowerCase();
    if (["script", "style", "svg", "button", "select", "input"].includes(tag)) return;
    if (tag === "h1" || tag === "h2" || tag === "h3" || tag === "h4") {
      out.push("\n" + "#".repeat(+tag[1]) + " " + inlineMd(node).trim() + "\n");
      return;
    }
    if (tag === "p") {
      const t = inlineMd(node).trim();
      if (t) out.push(t + "\n");
      return;
    }
    if (tag === "ul" || tag === "ol") {
      out.push("");
      Array.from(node.children).forEach((li, i) => {
        if (li.tagName && li.tagName.toLowerCase() === "li") {
          out.push((tag === "ol" ? i + 1 + ". " : "- ") + inlineMd(li).trim());
        }
      });
      out.push("");
      return;
    }
    if (tag === "pre") {
      out.push("\n```\n" + node.textContent.replace(/\n+$/, "") + "\n```\n");
      return;
    }
    if (tag === "table") {
      const rows = Array.from(node.querySelectorAll("tr"));
      if (!rows.length) return;
      out.push("");
      rows.forEach((tr, ri) => {
        const cells = Array.from(tr.children).map((td) => inlineMd(td).trim().replace(/\|/g, "\\|"));
        out.push("| " + cells.join(" | ") + " |");
        if (ri === 0) out.push("| " + cells.map(() => "---").join(" | ") + " |");
      });
      out.push("");
      return;
    }
    if (tag === "blockquote") {
      const tmp = [];
      Array.from(node.childNodes).forEach((c) => blockMd(c, tmp));
      out.push(tmp.join("\n").split("\n").map((l) => (l ? "> " + l : ">")).join("\n"));
      return;
    }
    if (tag === "hr") {
      out.push("\n---\n");
      return;
    }
    if (tag === "details") {
      const sum = node.querySelector("summary");
      if (sum) out.push("\n**" + inlineMd(sum).trim() + "**\n");
      Array.from(node.childNodes).forEach((c) => { if (c !== sum) blockMd(c, out); });
      return;
    }
    Array.from(node.childNodes).forEach((c) => blockMd(c, out));
  }

  function htmlToMarkdown(html) {
    const box = document.createElement("div");
    box.innerHTML = html;
    const out = [];
    Array.from(box.childNodes).forEach((c) => blockMd(c, out));
    return out.join("\n").replace(/\n{3,}/g, "\n\n").trim();
  }

  function pruneExport(root) {
    root.querySelectorAll(
      "button,select,input,svg,script,style,.train-code,.train-run,.code-scroll,.sim-controls,.viz,.reuse-actions,.test-actions,.qopts,.stage-nav,.stepnav,.mode-tabs,.exprange"
    ).forEach((n) => n.remove());
  }

  function chapterContentMarkdown(chapter) {
    const data = window.LK_DATA && LK_DATA[chapter];
    if (!data) return "";
    if (chapter.startsWith("algo-")) {
      const s = data.sections;
      return [s.principle.question, s.principle.text, s.worked.text, s.experiment.text,
        s.experiment.axis + " → " + s.experiment.metric, "```text", data.simOutput, "```",
        s.codeSection.run, "```python", ...data.simCode.lines, "```", s.boundary.text,
        data.paper ? "[原论文](https://arxiv.org/abs/" + data.paper + ")" : ""].join("\n");
    }
    if (data.steps) {
      return data.steps
        .map((s, i) => "### " + (i + 1) + ". " + s.title + "\n\n" + (s.hint ? "> " + s.hint + "\n\n" : "") + htmlToMarkdown(s.bodyHTML) + "\n")
        .join("\n");
    }
    const mod = window.LK && LK[chapter];
    if (mod && typeof mod.render === "function") {
      const holder = document.createElement("div");
      try {
        mod.render(holder, data, {
          presets: LK_DATA.anatomy.presets,
          gpus: LK_DATA.anatomy.context.gpus,
        });
        pruneExport(holder);
        return htmlToMarkdown(holder.innerHTML);
      } catch (e) {
        return "（本章内容导出失败，请在交互页查看完整教程。）";
      }
    }
    return "";
  }

  function downloadMarkdown(filename, text) {
    try {
      const blob = new Blob([text], { type: filename.endsWith(".json") ? "application/json" : "text/markdown;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e) {
      /* file:// 或浏览器限制 */
    }
  }

  function exportChapterMarkdown(chapter) {
    const content = ((window.LK_DATA && LK_DATA.lessons) || {})[chapter] || {};
    const p = lessonOf(chapter);
    const label = CHAPTER_LABELS[chapter] || chapter;
    const parts = [
      "# " + label,
      "",
      "> 来自 whykvc 交互式学习页 · " + new Date().toLocaleString(),
      "",
      "## 参考总结",
      "",
      (content.summary && content.summary.brief) || "",
      "",
      (content.summary && content.summary.detail) || "",
      "",
      "## 我的总结",
      "",
      (p.summaryText || "").trim() || "（还没写）",
      "",
      "## 我问你答",
      "",
    ];
    (content.reflect || []).forEach((q) => {
      parts.push("- **" + q.q + "**");
      parts.push("  " + ((p.reflectText || {})[q.id] || "（未填写）"));
    });
    (content.attribution || []).forEach((c) => {
      parts.push("- " + c.label + " → " + ((p.attribution || {})[c.id] || "未归类"));
    });
    if (content.open) {
      parts.push("", "## 开放思考", "", content.open, "",
        (p.openText || "").trim() || "（未填写）");
    }
    parts.push("");
    const quiz = LK.progress.questions(chapter, p);
    if (quiz.length) {
      parts.push("## 章节测验", "");
      quiz.forEach((q, i) => {
        const chosen = (p.quizAnswers || {})[i];
        parts.push(i + 1 + ". " + q.q);
        q.options.forEach((o, k) => parts.push("   - " + String.fromCharCode(65 + k) + ". " + o));
        if (p.quizSubmitted) {
          parts.push(
            "   - 你的答案：" + (chosen === undefined ? "未选" : String.fromCharCode(65 + chosen)) +
            "；正确：" + String.fromCharCode(65 + q.answer) +
            "；" + (chosen === q.answer ? "✓" : "✗") + " " + (q.why || "")
          );
        }
        parts.push("");
      });
      if (p.quizSubmitted) parts.push("得分：" + (p.quizScore || 0) + " / " + quiz.length, "");
    }
    parts.push("## 本章内容", "", chapterContentMarkdown(chapter), "");
    downloadMarkdown("whykvc-" + chapter + ".md", parts.join("\n"));
  }



  LK.markdown = { exportChapterMarkdown, downloadMarkdown };
})();
