(function () {
  const { LK } = window;
  const { esc } = LK.ui;
  const { calc } = LK;
  function configLabel(config) {
    const c = calc.normalize(config);
    if (c.presetId === LK.deepseek.id) return LK.deepseek.label(c);
    return [c.presetId, c.gpu, c.quant, "KV " + c.kv, c.ctx + " tok × " + c.batch,
      "新增 " + c.turn + " tok", "历史命中 " + c.hit + "%", "主存 " + c.hostGb + " GB"].join(" · ");
  }
  function metrics(e) {
    const r = calc.compare(e);
    return [
      ["每卡显存 GB", r.totalBytes / 1e9],
      ["每机跨机发送 GB/s", r.required ?? null],
      ["一次性加载 prefill 下限 s", r.fits && r.prefillSec ? r.prefillSec : null],
      ["多轮续聊 prefill 下限 ms", r.fits && r.chat ? r.chat.sec * 1000 : null],
      ["整批 decode 上限 tok/s", r.throughput || null],
      ["每百万输出 token 元", r.cost],
    ];
  }
  const fmt = n => n === null ? "—" : n.toFixed(2);
  function summary(e) {
    return configLabel(e.config) + " · " + e.price + " 元/卡时\n\n" +
      (calc.compare(e).fits ? "" : "显存不足。") + metrics(e).map(([name, n]) => name + " " + fmt(n)).join("，");
  }
  const assumption = "DeepSeek 比较每卡显存与模型通信发送量，独立副本按 0 计，速度和成本需按实际部署测量。其余模型按单请求估算首字等待，续聊假设命中前缀已在 GPU 上。整批共享一次权重读取，每个请求独占 KV。成本按卡时单价 × 10⁶ ÷ 3600 ÷ 整批 decode 吞吐计算，忽略排队、主存租金、预填充和空闲时间。显存不足或算力未知的指标显示 —。";
  function render(p) {
    const { A, B } = p.experiments || {};
    const saved = p.savedConfigs || [];
    const here = document.body.dataset.view === "calc";
    const share = calc.hash();
    const link = location.protocol === "file:" ? share : location.origin + location.pathname + share;
    const star = saved.findIndex(e => calc.hash(e.config) === share);
    const invalid = here && document.getElementById("ds-invalid")?.textContent;
    const controls = invalid ? '<p>请先修正计算器参数，再分享或保存实验。</p>' : here ? '<p>' + esc(configLabel(calc.config())) + '</p>' +
      '<label>分享参数<input readonly id="share-link" value="' + esc(link) + '"></label>' +
      '<p>' + (location.protocol === "file:" ? '离线使用时，把这段参数接在对方的 index.html 后。' : '复制链接即可还原参数。') +
      '仅包含计算器参数。</p><label>单价（元/卡时，示例值可改） <input type="number" id="rent" min="0" max="1000000" step="any" required value="' +
      (A?.price ?? 10) + '"></label><div class="study-actions">' +
      ['A', 'B'].map(k => '<button class="btn ghost" data-save="' + k + '">保存为 ' + k + '</button>').join("") +
      '<button class="btn ghost" data-save="star">' + (star < 0 ? '☆ 收藏实验' : '★ 取消收藏') + '</button></div>' :
      '<a href="#calc">打开显存计算器，调整参数后保存实验 →</a>';
    const slots = ["A", "B"].map(k => {
      const e = p.experiments?.[k];
      return '<p><strong>' + k + '　</strong>' + (e ?
        '<a href="' + esc(calc.hash(e.config)) + '">' + esc(configLabel(e.config)) + '</a> · ' + e.price + ' 元/卡时' +
        (calc.compare(e).fits ? "" : " · 显存不足") : "待保存") + '</p>';
    }).join("");
    const a = A && metrics(A), b = B && metrics(B);
    const comparison = a || b ? '<div class="study-metrics">' + LK.ui.table(["指标", "A", "B", "B − A"],
      (a || b).map(([name], i) => {
        const x = a?.[i][1] ?? null, y = b?.[i][1] ?? null;
        return [name, fmt(x), fmt(y), x === null || y === null ? "—" : fmt(y - x)];
      })) + '</div><p>' + assumption + '</p>' : "";
    return controls + '<h3>实验对比</h3>' + slots + comparison +
      (saved.length ? '<h3>收藏的实验</h3>' + saved.map((e, i) => '<p><a href="' + esc(calc.hash(e.config)) +
        '">' + esc(configLabel(e.config)) + '</a> <button class="btn ghost" data-remove="' + i + '">取消收藏</button></p>').join("") : "");
  }
  function save(p, key, price) {
    const item = { config: calc.config(), price };
    if (key === "star") {
      const list = p.savedConfigs ||= [];
      const i = list.findIndex(e => calc.hash(e.config) === calc.hash());
      if (i < 0) list.push(item);
      else list.splice(i, 1);
    } else {
      p.experiments ||= {};
      p.experiments[key] = item;
    }
  }
  LK.experiments = { render, save, summary, assumption };
})();
