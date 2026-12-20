(function () {
  const { LK } = window;
  const M = LK.labModel;
  const { esc, option, table } = LK.ui;
  const groups = [
    ["模型与精度", ["model", "weights", "kv", "device"]],
    ["并行与部署", ["tp", "pp", "ep", "dp", "mode", "p", "fabric", "net"]],
    ["业务负载", ["input", "output", "batch", "qps", "spread", "multiple"]],
    ["缓存策略", ["block", "prefix", "reuse", "pool", "reserve", "ram", "ssd", "remote"]],
    ["成本假设", ["rent", "storage", "hours"]],
  ];
  const fmt = v => v === null ? "—" : Number(v.toFixed(4)).toLocaleString("zh-CN", { maximumFractionDigits: 4 });
  const metrics = [
    ["卡数", r => r.cards], ["每卡显存 GB", r => r.total / 1e9],
    ["每副本并发上限", r => r.maxBatch], ["预期命中率 %", r => r.cache.hit * 100],
    ["首字延迟 ms", r => r.fits ? r.ttft * 1000 : null], ["TPOT ms", r => r.fits ? r.tpot * 1000 : null],
    ["服务上限 请求/s", r => r.capacity], ["输出 tok/s", r => r.throughput],
    ["卡时", (r, c) => r.cards * c.hours], ["租用总额 元", r => r.tco], ["每百万输出 token 元", r => r.cost],
  ];
  const assumptions = [
    "教学估算，输入按短、长两档加权，容量按全批最长请求保守计算。权重按裸位宽，忽略量化元数据和低精度算子差异。MoE 假设批内激活权重共享。",
    "总卡数 = TP × PP × EP × DP。TP 均分计算与 KV，PP 串行分层，EP 只分专家权重，其余复制。每卡激活预留两份 BF16 隐藏状态，预填充分块上限 2048。运行时固定 1.5 GiB。",
    "使用标称 BF16 算力的 50% 和显存带宽的 70%。卡间通信按每层两次 ring 规约、专家派发回收、流水线阶段交接累加，每轮启动 3 μs。NVLink 假设 300 GB/s，RoCE 线速取 85%，PCIe 取 80%。",
    "普通同置和 PD 仅复用显存。LMCache 同置与 Mooncake PD 分别代表两种分层接入示例。每组前缀等概率，按完整块从显存、主存、SSD、远端依次放置，满后淘汰；仅重复请求可命中。SSD 假设 6 GB/s，每次只从命中层读取。缓存工作集独立于活跃请求。未使用的已租容量仍计费。",
    "首字 = 加载 + 剩余 prefill + PD 搬运 + 一步 decode。每步取计算与访存较慢者再加通信。同置按每请求两阶段总耗时分配副本，PD 取两阶段较低请求率，再受共享网络和 PCIe 限制。忽略排队、流水线重叠和缓存写入。",
    "估算 TCO = 运行小时 ×（全部卡时租金 + 存储月租 ÷ 720）。仅计所选租用资源，不含运维等其他成本。百万 token 成本按目标请求率与服务上限的较小值折算。",
  ];
  function input(c, key) {
    const [label, , min, max, step] = M.fields[key];
    const attr = ' data-lab-field="' + key + '"';
    const control = Array.isArray(min) ? '<select' + attr + '>' + min.map(n =>
      option(n, [...M.devices, ...M.models].find(x => x.id === n)?.name || n, c[key])).join("") + '</select>' :
      '<input type="number" required' + attr + ' min="' + min + '" max="' + max + '" step="' + (step || 1) + '" value="' + c[key] + '">';
    return '<label>' + label + (key === 'p' && !M.isPD(c) ? control.replace('<select', '<select disabled') : control) + '</label>';
  }
  function render(p) {
    const c = p.lab?.current || M.defaults;
    return '<h3>端到端推理实验室</h3><p>先选模型与负载，再观察哪个环节限制了吞吐。算力、价格和链路效率均为教学假设。</p>' +
      '<div id="lab-fields">' + groups.map(([name, keys], i) => '<details' + (i === 0 ? ' open' : '') +
        '><summary>' + name + '</summary><div class="lab-grid">' + keys.map(k => input(c, k)).join("") + '</div></details>').join("") +
      '</div><div id="lab-output" aria-live="polite">' + output(c, p.lab || {}) + '</div>' +
      '<details><summary>模型假设与局限</summary>' + assumptions.map(a => '<p>' + a + '</p>').join("") + '</details>' +
      '<div class="study-actions"><button class="btn ghost" data-lab="json">导出方案 JSON</button>' +
      '<button class="btn ghost" data-lab="md">导出实验报告</button><button class="btn ghost" data-lab="default">恢复默认输入</button></div>' +
      '<label>导入为当前方案<input id="lab-import" type="file" accept=".json,application/json"></label><p id="lab-message" role="status"></p>';
  }
  function suggestions(c, r) {
    const changes = [
      { batch: Math.max(1, Math.floor(c.batch / 2)) }, { batch: Math.min(512, c.batch * 2) },
      { kv: "INT8" }, { weights: "INT4" }, { tp: c.tp * 2 }, { dp: c.dp * 2 },
      { net: 800 }, { ram: c.ram * 2 }, { p: c.p + 1 }, { p: c.p - 1 },
    ];
    const list = [];
    for (const patch of changes) {
      const key = Object.keys(patch)[0];
      const next = { ...c, ...patch };
      if (next[key] === c[key] || M.constraints(next)) continue;
      const alt = M.simulate(next);
      if (!alt.fits || (r.fits && alt.capacity <= r.capacity && alt.cost >= r.cost)) continue;
      list.push({ key, next, alt });
    }
    return list.sort((a, b) => b.alt.capacity - a.alt.capacity).slice(0, 3).map(({ key, next, alt }) =>
      '<p>' + M.fields[key][0] + ' ' + c[key] + ' → ' + next[key] + '　请求/s ' + fmt(r.capacity) + ' → ' +
      fmt(alt.capacity) + '　元/百万 token ' + fmt(r.cost) + ' → ' + fmt(alt.cost) + '</p>').join("") ||
      '<p>单项调整未找到更优的可行配置。可缩短输入、改变并行组合后再次比较。</p>';
  }
  function output(c, saved) {
    const error = M.constraints(c);
    if (error) return '<p role="alert">' + esc(error) + '</p>';
    const r = M.simulate(c);
    const m = M.models.find(x => x.id === c.model), g = M.devices.find(x => x.id === c.device);
    const columns = [["当前", c], ["A", saved.A], ["B", saved.B]].filter(([, v]) => v).map(([name, v]) => [name, v, M.simulate(v)]);
    return '<p>' + (m.experts ? "MoE" : "Dense") + '　总量 / 激活 ' + fmt(m.math.total / 1e9) + 'B / ' +
      fmt(m.math.active / 1e9) + 'B　' + m.layers + ' 层 · ' + m.kv_heads + ' KV 头</p><p>' + esc(g.name) + ' × ' + r.cards +
      '　每卡 ' + g.vram + ' GB · ' + g.bf16 + ' TFLOP/s · ' + g.bandwidth + ' GB/s</p>' +
      '<div class="study-guide">主要限制　<strong>' + r.limit + '</strong>　' +
      (!r.fits ? '显存不足，当前组合无法运行。' : r.capacity < c.qps ? '请求超过服务上限，延迟未计排队。' : '估算可满足目标请求率。') + '</div>' +
      '<div class="study-actions">' + ["A", "B"].map(k => '<button class="btn ghost" data-lab="save' + k + '">保存 ' + k + '</button>' +
        (saved[k] ? '<button class="btn ghost" data-lab="load' + k + '">载入 ' + k + '</button>' : '')).join("") + '</div>' +
      table(["指标", ...columns.map(a => a[0])], metrics.map(([label, get]) => [label, ...columns.map(([, cfg, result]) => fmt(get(result, cfg)))])) +
      '<h3>每卡显存分项 · GB</h3><p>' + ["权重", "活跃 KV", "缓存预留", "激活", "运行时"].map((label, i) =>
        label + ' ' + fmt([r.weights, r.kvBytes, r.reserved, r.activations, r.runtime][i] / 1e9)).join('　') + '</p>' +
      '<p>前缀 ' + r.cache.prefix + ' token　' + r.cache.rows.map(t => t.name + ' ' + t.count + ' 份').join('　') +
      '　放不下 ' + r.cache.remaining + ' 份</p><h3>每次只调整一项</h3>' + suggestions(c, r);
  }
  function report(c, slot = "当前") {
    const r = M.simulate(c);
    return ["## 推理实验室 · " + slot + "方案 · 教学估算", ...Object.entries(M.fields).map(([k, [label]]) => label + "　" + c[k]),
      "### 结果", "主要限制　" + r.limit, ...metrics.map(([label, fn]) => label + "　" + fmt(fn(r, c))), ...assumptions].join("\n\n");
  }
  function update(root) {
    const controls = [...root.querySelectorAll("[data-lab-field]")];
    const c = Object.fromEntries(controls.map(el => {
      const key = el.dataset.labField;
      return [key, typeof M.defaults[key] === "number" ? Number(el.value) : el.value];
    }));
    root.querySelector('[data-lab-field="p"]').disabled = !M.isPD(c);
    const p = LK.progress.load();
    const error = controls.some(el => !el.validity.valid) ? "请在允许范围内填写参数。" : M.constraints(c);
    if (!error) {
      p.lab ||= {};
      p.lab.current = c;
      LK.progress.save(p);
    }
    root.querySelector("#lab-output").innerHTML = error ? '<p role="alert">' + esc(error) + '</p>' : output(c, p.lab);
    for (const button of root.querySelectorAll('[data-lab="json"],[data-lab="md"]')) button.disabled = !!error;
  }
  async function action(root, key, file) {
    const msg = root.querySelector("#lab-message");
    try {
      let imported;
      if (file) {
        const raw = JSON.parse(await file.text());
        if (raw?.format !== "whykvc-lab-1" || M.constraints(raw.config)) throw new Error("配置无效，请检查文件。");
        if (!msg.isConnected) return;
        imported = raw.config;
      }
      const p = LK.progress.load();
      const lab = p.lab ||= { current: { ...M.defaults } };
      if (key === "json") return LK.markdown.downloadMarkdown("whykvc-lab.json", JSON.stringify({ format: "whykvc-lab-1", config: lab.current }, null, 2));
      if (key === "md") return LK.markdown.downloadMarkdown("whykvc-lab.md", report(lab.current));
      if (key?.startsWith("save")) lab[key.slice(-1)] = lab.current;
      else lab.current = imported || (key === "default" ? { ...M.defaults } : lab[key.slice(-1)]);
      LK.progress.save(p);
      const scroll = root.scrollTop;
      const opened = [...root.querySelectorAll("details")].map(el => el.open);
      root.innerHTML = render(p);
      root.querySelectorAll("details").forEach((el, i) => el.open = opened[i]);
      root.querySelector('[data-lab-field="p"]').disabled = !M.isPD(lab.current);
      root.scrollTop = scroll;
      root.querySelector("#lab-message").textContent = file ? "已载入配置。" : "";
    } catch (e) {
      msg.textContent = e instanceof SyntaxError ? "JSON 格式错误。" : e.message;
    }
  }
  LK.lab = { render, report, update, action };
})();
