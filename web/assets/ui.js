/* Shared controls for the KV simulation chapters. */
(function () {
  function esc(s) {
    if (s === null || s === undefined) return "";
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function arr(x) {
    return Array.isArray(x) ? x : [];
  }

  function table(headers, rows, cls) {
    return '<div class="table-wrap"><table class="tagtable ' + (cls || "") + '"><thead><tr>' +
      arr(headers).map((h) => "<th>" + esc(h) + "</th>").join("") +
      "</tr></thead><tbody>" +
      arr(rows).map((row) =>
        "<tr>" + arr(row).map((cell) => {
          const html = cell && typeof cell === "object" && cell.html !== undefined ? cell.html : esc(cell);
          return "<td>" + html + "</td>";
        }).join("") + "</tr>"
      ).join("") +
      "</tbody></table></div>";
  }

  function stat(label, value, sub) {
    return '<div class="stat"><div class="stat-label">' + esc(label) + '</div><div class="stat-value">' +
      value + '</div><div class="stat-sub">' + esc(sub) + "</div></div>";
  }

  function details(q, a) {
    return '<details class="thinkbox"><summary>' + esc(q) + "</summary><p>" + esc(a) + "</p></details>";
  }

  function option(value, label, current) {
    return '<option value="' + esc(value) + '"' +
      (String(value) === String(current) ? " selected" : "") + ">" + esc(label) + "</option>";
  }

  function codeHTML(sec, simOutput, id) {
    sec = sec || {};
    return '<pre class="train-run"><code>' + esc(sec.run) + "</code></pre>" +
      '<ul class="train-rules">' + arr(sec.notes).map((n) => "<li>" + esc(n) + "</li>").join("") + "</ul>" +
      '<div class="train-code-head"><span>' + esc(sec.file) + "</span><span>纯 Python · 可运行</span></div>" +
      '<div class="train-code" id="' + esc(id) + '"></div>' +
      '<h3 class="sec-sub">示例输出</h3>' +
      '<pre class="train-run"><code>' + esc(simOutput || "") + "</code></pre>";
  }

  function slider(binding, label, min, max, step, value) {
    return '<input type="range" ' + binding + ' aria-label="' + esc(label) + '" min="' + min +
      '" max="' + max + '" step="' + step + '" value="' + Number(value) + '">';
  }

  window.LK.ui = { esc, table, stat, details, option, codeHTML, slider };
})();
