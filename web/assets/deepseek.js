/* V4.1 Flash uses shared compressed latents and a bounded local window.
   It cannot use the dense/GQA calculator's KV or decoding formulas. */
(function () {
  const { LK, LK_DATA: { deepseek: spec } } = window;
  const { esc, table, option } = LK.ui;
  const { GB } = LK.model;
  const { id, name, gpus } = spec;
  const modes = { replicas: "独立副本", pd: "P/D 分离", ep: "跨机专家并行" };
  const formats = { tp: "TP · 每卡复制 KV", dp: "DP Attention · 按请求分配" };
  const placements = { gpu: "Engram 放显存", cpu: "Engram 表放主存" };
  const choices = {
    mode: Object.keys(modes), gpu: gpus.map(g => g.id), cards: [8, 4],
    nodes: [2, 1, 4, 8], layout: Object.keys(formats), engram: Object.keys(placements),
    speed: [400, 200, 800], ports: [1, 2, 4, 8], scratch: [4096, 0, 2048, 8192],
  };
  const limits = {
    prompt: [32768, 1, spec.maxContext - 1], output: [2048, 1, spec.maxContext - 1],
    batch: [8, 1, 4096], reserve: [12, 0, 180], efficiency: [80, 1, 100],
    qps: [50, 1, 100000], tokenRate: [10000, 1, 10000000],
  };
  function normalize(input) {
    const c = { presetId: id };
    for (const [key, options] of Object.entries(choices)) {
      c[key] = options.find(v => String(v) === String(input[key])) ?? options[0];
    }
    for (const [key, [fallback, min, max]] of Object.entries(limits)) {
      const n = Number(input[key]);
      c[key] = /^\d+$/.test(input[key]) && Number.isInteger(n) && n >= min && n <= max ? n : fallback;
    }
    if (c.mode !== "replicas" && c.nodes < 2) c.nodes = 2;
    c.output = Math.min(c.output, spec.maxContext - c.prompt);
    return c;
  }
  function cache(n) {
    const slots = spec.sourceRatios.reduce((sum, ratio) => sum + Math.floor(n / ratio), 0);
    const global = slots * (spec.latentBytes + spec.indexBytes);
    const local = spec.layers * Math.min(n, spec.window) * spec.windowBytes;
    return { global, local, bytes: global + local };
  }
  const engram = spec.engramRows.reduce((sum, n) => sum + n, 0) * spec.engramWidth;
  // Three expert matrices. Only shard the FP4 payload across nodes in EP mode.
  const routed = spec.layers * spec.experts * 3 * spec.hidden * spec.expertWidth / 2;
  function estimate(c) {
    const gpu = gpus.find(g => g.id === c.gpu);
    const context = c.prompt + c.output;
    const hostBytes = c.engram === "cpu" ? engram : 0;
    const ep = c.mode === "ep", pd = c.mode === "pd";
    const weightsBytes = (spec.checkpointGB * GB - hostBytes - (ep ? routed * (1 - 1 / c.nodes) : 0)) / c.cards;
    const perRequest = cache(context);
    const requests = c.layout === "dp" ? Math.ceil(c.batch / c.cards) : c.batch;
    const kvBytes = perRequest.bytes * requests;
    const scratchBytes = c.scratch * context * 2;
    const fixed = weightsBytes + c.reserve * GB + scratchBytes;
    const totalBytes = fixed + kvBytes;
    const capacity = Math.max(0, Math.floor((gpu.gb * GB - fixed) / perRequest.bytes)) * (c.layout === "dp" ? c.cards : 1);
    const fits = totalBytes <= gpu.gb * GB;
    const available = c.speed / 8 * c.ports * c.efficiency / 100;
    const handoff = cache(c.prompt).bytes;
    // PD uses one logical cache copy per request, with balanced P/D node counts.
    // EP counts the node's outbound dispatch and return messages at steady state.
    const required = pd ? handoff * c.qps / (c.nodes / 2) / GB :
      ep ? 2 * spec.layers * spec.topK * spec.hidden * 2 * (1 - 1 / c.nodes) * c.tokenRate / GB : 0;
    return { gpu, context, hostBytes, weightsBytes, kvBytes, requests, perRequest, scratchBytes,
      totalBytes, capacity, fits, available, required, handoff, cost: null, throughput: null, prefillSec: null };
  }
  const fmt = n => n.toLocaleString("zh-CN", { maximumFractionDigits: 2 });
  const gb = n => fmt(n / GB) + " GB";
  const label = c => [name, modes[c.mode], c.nodes + " 机 × " + c.cards + " " + c.gpu.toUpperCase(),
    placements[c.engram], formats[c.layout], c.prompt + " + " + c.output + " tok × " + c.batch,
    "预留 " + c.reserve + " GB", "索引批量 " + c.scratch,
    ...(c.mode === "replicas" ? [] : [c.ports + " × " + c.speed + "G，有效率 " + c.efficiency + "%",
      c.mode === "pd" ? c.qps + " 请求/s" : c.tokenRate + " token/s/机"])].join(" · ");
  function network(c, r) {
    if (c.mode === "replicas") return '<p>每机装一份完整模型，卡间通信留在 NVSwitch 域内。网关按会话粘性分流，避免多轮对话丢失前缀命中。' +
      '独立副本之间无需每步交换专家或 KV，按 API、权重分发和共享存储流量选网。增加节点不会降低单卡权重。</p>' +
      '<p>长输入拖慢解码时，切换到「P/D 分离」估算 KV 交接。专家权重挤占显存时，切换到「跨机专家并行」估算每层通信。' +
      '两种模式都可比较 200G、400G、800G 端口，结合已有 InfiniBand 或 RoCEv2 网络实测有效率。</p>';
    const pd = c.mode === "pd";
    const ports = Math.ceil(r.required / (r.available / c.ports));
    const rate = pd ? '按 ' + c.nodes / 2 + 'P + ' + c.nodes / 2 + 'D 均衡分流。每请求交接一份输入 KV 约 ' +
      fmt(r.handoff / 1e6) + ' MB，独占链路的传输下限约 ' + fmt(r.handoff / (r.available * GB) * 1000) +
      ' ms。按全局 QPS 分摊到每个发送节点。若引擎重复发送 TP 副本，需按实测倍数放大。' :
      '按节点平均发送量估算，每个 token 经 ' + spec.layers + ' 层、每层 ' + spec.topK + ' 个专家，派发与回收各一次，' +
      '隐藏向量 ' + spec.hidden + ' 维、每元素 2 B，远端比例约 ' + fmt((1 - 1 / c.nodes) * 100) +
      '%。按均匀路由、无合并估算。实际需测热点、合并与小消息时延。';
    return '<p>' + rate + '</p><div class="ds-verdict ' + (r.required > r.available ? "bad" : "") + '">' +
      '单机单向需求 <b>' + fmt(r.required) + ' GB/s</b> · 折算可用 <b>' + fmt(r.available) + ' GB/s</b> · ' +
      (r.required > r.available ? '链路不足' : '平均带宽可覆盖') + '。按当前效率至少需要 ' + ports + ' 个 ' + c.speed + 'G 端口。</div>' +
      table(["每口线速", c.ports + " 口有效 GB/s", "带宽余量 GB/s"], [200, 400, 800].map(speed => {
        const width = speed * c.ports / 8 * c.efficiency / 100;
        return [speed + "G", fmt(width), fmt(width - r.required)];
      })) +
      '<p>已有 InfiniBand 集群可先复用并测试 GPU 直连 RDMA。复用以太网时优先检查网卡与交换机的 RoCEv2 能力，联调 ECN、拥塞控制与优先级，核对丢包、重传和 PFC 暂停。' +
      '多口线速相加要求独立 PCIe 路径、GPU/NIC 亲和性和足够的交换机上行。先测单对 GPU，再测所有节点并发，预留突发余量。</p>';
  }
  function results(c, r) {
    const margin = r.gpu.gb * GB - r.totalBytes;
    const layout = c.layout === "tp" ? "TP 组内复制" : "均匀分配，向上取整";
    const hint = r.fits ? "预算内，仍需校验最忙卡峰值" : r.weightsBytes > r.gpu.gb * GB ?
      "仅权重就超限，增加每机卡数、卸载 Engram 或更换 GPU" :
      "预算不足，尝试缩短上下文、减少并发或调整 Engram 放置";
    return '<div class="ds-verdict ' + (r.fits ? "" : "bad") + '"><strong>' + (r.fits ? "每卡余量 " : "每卡缺口 ") +
      gb(Math.abs(margin)) + '</strong><p>' + hint + '。</p>' +
      (c.mode === "replicas" ? "" : "<p>每机发送需求 " + fmt(r.required) + " GB/s，" +
        (r.required > r.available ? "链路不足" : "平均带宽可覆盖") + "。详见网络预算。</p>") + '</div>' +
      '<div class="ds-stats">' + LK.ui.stat("预计每卡占用", gb(r.totalBytes), r.gpu.name + " · " + r.gpu.gb + " GB") +
      LK.ui.stat("每机并发容量上限", fmt(r.capacity), "仅按显存，未计调度和延迟") + '</div>' +
      table(["每卡分项", "占用", "假设"], [
        ["权重", gb(r.weightsBytes), "按卡均分，原生混合精度"],
        ["活跃 KV", gb(r.kvBytes), r.requests + " 份，" + layout],
        ["索引工作区", gb(r.scratchBytes), c.scratch ? "批量 × 总长度 × 2 B" : "计入其他预留"],
        ["其他预留", c.reserve + " GB", "图、激活、碎片及额外缓冲"],
      ]) + '<p>每请求 ' + fmt(r.context) + ' token，含全局缓存 ' + fmt(r.perRequest.global / 1e6) + ' MB 和滑窗 ' +
      fmt(r.perRequest.local / 1e6) + ' MB。共 ' + c.nodes + ' 机、' + c.nodes * c.cards + ' 卡。' +
      (r.hostBytes ? '每机需额外主存至少 ' + gb(r.hostBytes) + ' 存表，另留量化尺度、锁页缓冲和系统空间。' : 'Engram 驻留 GPU。') + '</p>';
  }
  function guidance(c, r) {
    const advice = c.mode === "pd" ? "优先验证 SGLang 分离式部署，先以一台预填充、一台解码起测。检查两端缓存布局、传输插件和路由器版本。HiCache 放在预填充端。分别压测首字延迟和逐字延迟，再调整 P:D。" :
      c.mode === "ep" ? "跨机 EP 要求引擎支持对应专家组和通信后端。先在 SGLang 或 vLLM 的同版镜像上验证单机 EP，再压测跨机 All-to-All 的 P99 和路由倾斜。" :
      "先用 vLLM 的 1017 配方验证单机，再复制节点接入网关。长会话场景可用相同请求轨迹对照 SGLang 的前缀缓存与 HiCache。";
    return '<h2 class="sec-title">2 · GPU 与节点选型</h2>' +
      '<p>从单机 NVLink / NVSwitch 域开始，先让一个副本满足延迟目标。按当前配置对比各卡标称显存，表中余量为每卡估算。</p>' +
      table(["GPU", "显存 GB", "余量 GB", "建议验证"], gpus.map(g =>
        [g.name, g.gb, fmt(g.gb - r.totalBytes / GB), g.note])) +
      '<h2 class="sec-title">3 · 引擎与多机拓扑</h2><p>' + advice + '</p>' +
      '<p>固定 deepseek-ai/' + name + ' 和引擎镜像版本。启动日志应确认混合 FP4/FP8 权重、压缩注意力、Engram 放置及 KV 格式。' +
      'H100 80 GB 可从 8 卡、Engram 卸载、4096 批量 token 起测。4 卡和跨节点组合仅作容量推演，需另验算子与并行支持。</p>' +
      '<h2 class="sec-title">4 · 网络预算</h2>' + network(c, r) +
      '<p>验收时依次测单机、双机和目标规模。固定输入输出分布与并发，对照正确性、每卡峰值、P95 首字延迟、P99 逐字间隔和达标请求率。' +
      '没有实测的方案不推算吞吐和成本。<a href="#net/5">学习 PD 传输</a> · <a href="#nccl/6">拓扑</a> · <a href="#ecn/8">拥塞排查</a></p>' +
      '<h2 class="sec-title">5 · 计算口径与出处</h2>' +
      '<p>按约 ' + spec.checkpointGB + ' GB 的检查点估算，稠密权重 FP8、路由专家 FP4。文件大小只作为起点，运行时重排、张量复制或精度回退会改变峰值。' +
      '卸载按两张 FP8 表的行数 × 256 B 扣减。跨机 EP 只将路由专家的三块 FP4 矩阵（约 ' + gb(routed) + '）跨节点均分，其他部分保留每机一份。</p>' +
      '<p>全局 KV 由第 2、8、14、20 层共享源生成（从零计）。每请求按 (3 × ⌊N/2⌋ + N) × (288 + 68) B 估算，平均 890 B/token。' +
      '另加 40 × min(N, 128) × 528 B 滑窗。按输入与输出总长度 N 计算，不另乘 K/V 两份。未计前缀共享、视觉额外 token 或草稿模型缓存。' +
      '索引工作区按 vLLM 配方中的一种实现估算，其他实现可设为 0 并填实测预留。</p><p class="ds-refs">' +
      spec.refs.map(([title, url]) => '<a target="_blank" rel="noopener noreferrer" href="' + esc(url) + '">' + esc(title) + ' ↗</a>').join("　") + '</p>';
  }
  function render(el, c, presets, onChange) {
    function select(key, title, labels = {}) {
      return '<label class="calc-field"><span>' + title + '</span><select data-ds="' + key + '">' +
        choices[key].map(v => option(v, labels[v] ?? v, c[key])).join("") + '</select></label>';
    }
    function field(key, title) {
      const [, min, max] = limits[key];
      return '<label class="calc-field"><span>' + title + '</span><input required type="number" data-ds="' +
        key + '" min="' + min + '" max="' + max + '" value="' + c[key] + '"></label>';
    }
    el.innerHTML = '<p class="kicker">显存计算器 · 多机部署</p><h1 class="page-title">' + name + '</h1>' +
      '<p class="page-lead">每卡能放下多少活跃请求？把模型装入一台机器后，再比较副本、P/D 分离和跨机 EP 的网络代价。</p>' +
      '<button class="btn ghost" data-study="实验">分享参数 · 保存实验</button>' +
      '<h2 class="sec-title">1 · 模型与每卡显存</h2><div class="calc-layout ds-layout"><div class="calc-controls">' +
      '<label class="calc-field"><span>LLM</span><select data-field="preset">' +
      presets.concat(spec).map(p => option(p.id, p.name, id)).join("") + '</select></label>' +
      select("mode", "部署方式", modes) + select("gpu", "GPU", Object.fromEntries(gpus.map(g => [g.id, g.name + " · " + g.gb + " GB"]))) +
      '<div class="ds-pair">' + select("nodes", "节点数") + select("cards", "每机卡数") + '</div>' +
      select("engram", "权重放置", placements) + select("layout", "注意力布局", formats) +
      '<div class="ds-pair">' + field("prompt", "输入 token") + field("output", "输出 token") + '</div>' +
      '<div class="ds-pair">' + field("batch", "每机并发") + field("reserve", "其他预留 GB/卡") + '</div>' +
      select("scratch", "索引工作区 · 批量 token", { 0: "0 · 已计入预留" }) +
      '<div id="ds-links"><div class="ds-pair">' + select("speed", "每口 Gb/s") + select("ports", "每机端口") + '</div>' +
      field("efficiency", "端到端有效率 %") + field("qps", "全局目标请求/s") + field("tokenRate", "每机目标处理 token/s") +
      '</div><p id="ds-invalid" role="alert"></p></div><div id="ds-results" class="calc-result" aria-live="polite"></div></div>' +
      '<div id="ds-guide"></div>';
    const control = key => el.querySelector('[data-ds="' + key + '"]');
    const controls = [...el.querySelectorAll("[data-ds]")];
    const share = el.querySelector("[data-study]");
    const invalid = el.querySelector("#ds-invalid");
    const summary = el.querySelector("#ds-results"), guide = el.querySelector("#ds-guide");
    const refresh = () => {
      const mode = control("mode").value;
      const single = control("nodes").querySelector('[value="1"]');
      single.disabled = mode !== "replicas";
      if (single.disabled && control("nodes").value === "1") control("nodes").value = "2";
      el.querySelector("#ds-links").hidden = mode === "replicas";
      for (const key of ["speed", "ports", "efficiency", "qps", "tokenRate"]) {
        const node = control(key);
        node.disabled = mode === "replicas" || (key === "qps" && mode !== "pd") || (key === "tokenRate" && mode !== "ep");
        node.closest("label").hidden = node.disabled;
      }
      const bad = controls.find(node => !node.disabled && !node.validity.valid);
      const tooLong = +control("prompt").value + +control("output").value > spec.maxContext;
      invalid.textContent = bad ? "请按范围填写「" + bad.closest("label").querySelector("span").textContent +
        "」(" + bad.min + "–" + bad.max + "，整数)。" : tooLong ? "输入与输出合计不能超过 1,048,576 token。" : "";
      share.disabled = !!invalid.textContent;
      if (share.disabled) {
        summary.textContent = "请修正参数后查看估算。";
        guide.innerHTML = "";
        return;
      }
      const next = normalize(Object.fromEntries(controls.map(node => [node.dataset.ds, node.value])));
      const r = estimate(next);
      summary.innerHTML = results(next, r);
      guide.innerHTML = guidance(next, r);
      onChange(next);
    };
    el.querySelector('[data-field="preset"]').onchange = e => onChange({ presetId: e.target.value });
    for (const node of controls) node.addEventListener(node.tagName === "SELECT" ? "change" : "input", refresh);
    refresh();
  }
  LK.deepseek = { id, name, normalize, estimate, cache, label, render };
})();
