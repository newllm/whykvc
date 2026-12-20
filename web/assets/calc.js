/* P4: VRAM / prefill / decode calculator for the anatomy presets. */
(function () {
  const LK = (window.LK = window.LK || {});
  const C = (LK.calc = LK.calc || {});
  const esc = (s) =>
    String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const fmt = (n) => Number(n).toLocaleString("en-US");

  const QUANTS = {
    q4: { label: "Q4_K_M（4.85 bit）", short: "Q4_K_M", bits: 4.85 },
    q5: { label: "Q5_K_M（5.5 bit）", short: "Q5_K_M", bits: 5.5 },
    q8: { label: "Q8_0（8.5 bit）", short: "Q8_0", bits: 8.5 },
    fp8: { label: "FP8（8 bit）", short: "FP8", bits: 8 },
    bf16: { label: "BF16（16 bit）", short: "BF16", bits: 16 },
  };
  const KVDTYPES = {
    fp16: { label: "fp16 / bf16（2 B）", short: "fp16/bf16", scale: 1 },
    q8: { label: "q8_0（1 B）", short: "q8_0", scale: 0.5 },
    q4: { label: "q4_0（0.5 B）", short: "q4_0", scale: 0.25 },
  };

  // 上下文滑杆走对数刻度：2^11 (2K) → 2^21 (2M)，每一格等比放大，
  // 低频段（8K / 32K）不会全部挤在滑杆最左端；快捷值直接给到 262,144 / 2M。
  const CTX_MIN = 2048;
  const CTX_MAX = 2097152;
  const CTX_POS = 1000;
  // 常用上下文（含锚点 LLM 原生的 262,144）一键到达。
  const CTX_CHIPS = [2048, 8192, 32768, 131072, 262144, 524288, 1048576, 2097152];

  let state = {
    presetId: "qwen30b",
    // 权重/KV 精度首次渲染按模型推荐值初始化（anatomy.json presets[].recommend），
    // 用户手动改后保持；切换 preset 时重新套用新模型的推荐值。
    quant: null,
    kv: null,
    ctx: 32768,
    batch: 1,
    gpu: "rtx4090",
    // host memory 当 KV 二级层时的预留（GB）；0 = 关闭。
    hostGb: 128,
  };

  // 模型官方发布精度：Qwen3-Coder 有官方 FP8 仓库，Qwen2.5-Coder 官方只发 BF16；
  // KV cache 官方默认 bf16/fp16（都是 2 B），对应 KVDTYPES.fp16。
  function recommendation(preset) {
    const r = preset.recommend || {};
    return {
      quant: QUANTS[r.quant] ? r.quant : "q4",
      kv: KVDTYPES[r.kv] ? r.kv : "fp16",
    };
  }
  function applyRecommendation(preset) {
    const rec = recommendation(preset);
    state.quant = rec.quant;
    state.kv = rec.kv;
  }

  function ctxFromPos(pos) {
    const e = 11 + (10 * pos) / CTX_POS; // 2^11 = 2,048 → 2^21 = 2,097,152
    return Math.round(Math.pow(2, e) / 1024) * 1024;
  }
  function posFromCtx(ctx) {
    const e = Math.log2(Math.max(CTX_MIN, Math.min(CTX_MAX, ctx)));
    return Math.round(((e - 11) / 10) * CTX_POS);
  }
  function ctxChipLabel(n) {
    if (n >= 1048576) return n / 1048576 + "M";
    if (n >= 1024) return n / 1024 + "K";
    return String(n);
  }
  function fmtFlops(flops) {
    if (flops >= 1e18) return (flops / 1e18).toFixed(2) + " EF";
    if (flops >= 1e15) return (flops / 1e15).toFixed(2) + " PF";
    return (flops / 1e12).toFixed(1) + " TF";
  }
  function fmtDur(sec) {
    if (sec < 1) return sec.toFixed(2) + " s";
    if (sec < 60) return sec.toFixed(1) + " s";
    if (sec < 3600) return (sec / 60).toFixed(1) + " 分";
    return (sec / 3600).toFixed(1) + " 小时";
  }
  function fmtRate(tps) {
    if (!tps) return "—";
    return tps >= 1000 ? (tps / 1000).toFixed(1) + "K tok/s" : Math.round(tps) + " tok/s";
  }

  // 内部一律用 byte；展示时容量用十进制 GB（与 GPU 的 24GB/80GB 标称一致），
  // 不再把 GB 数值贴上 GiB 标签。KiB/MiB 只用于二进制缓存/块大小的说明。
  const { GB, estimate, transfer, prefill } = LK.model;
  function fmtMem(bytes) {
    return bytes >= GB ? (bytes / GB).toFixed(2) + " GB" : (bytes / 1e6).toFixed(0) + " MB";
  }

  const defaults = { ...state };
  C.config = () => ({ ...state });
  C.hash = (config = state) => "#calc?" + new URLSearchParams(config);
  C.normalize = function (input) {
    if (input.presetId === LK.deepseek.id) return LK.deepseek.normalize(input);
    const data = window.LK_DATA.anatomy;
    const preset = data.presets.find(p => p.id === input.presetId) || data.presets.find(p => p.id === defaults.presetId);
    const rec = recommendation(preset);
    const number = (name, min, max, step) => {
      const value = Number(input[name]);
      return /^\d+$/.test(input[name]) && value >= min && value <= max && value % step === 0 ? value : defaults[name];
    };
    return {
      presetId: preset.id,
      quant: Object.hasOwn(QUANTS, input.quant) ? input.quant : rec.quant,
      kv: Object.hasOwn(KVDTYPES, input.kv) ? input.kv : rec.kv,
      ctx: number("ctx", CTX_MIN, CTX_MAX, 1024),
      batch: number("batch", 1, 8, 1),
      gpu: data.context.gpus.some(g => g.id === input.gpu) ? input.gpu : defaults.gpu,
      hostGb: number("hostGb", 0, 512, 32),
    };
  };
  C.restore = query => { state = C.normalize(Object.fromEntries(new URLSearchParams(query))); };
  C.compare = function ({ config, price }) {
    const data = window.LK_DATA.anatomy;
    const c = C.normalize(config);
    if (c.presetId === LK.deepseek.id) return LK.deepseek.estimate(c);
    const preset = data.presets.find(p => p.id === c.presetId);
    const gpu = data.context.gpus.find(g => g.id === c.gpu);
    const r = estimate(preset, gpu, c.ctx, c.batch, QUANTS[c.quant].bits, KVDTYPES[c.kv].scale);
    const fits = r.totalBytes <= r.usableBytes;
    const throughput = fits ? r.decodeTok * c.batch : 0;
    const cost = throughput ? price * 1e6 / (3600 * throughput) : null;
    return { ...r, fits, throughput, cost };
  };

  C.render = function (el, data) {
    if (state.presetId === LK.deepseek.id) {
      LK.deepseek.render(el, state, data.presets, next => {
        state = C.normalize(next);
        if (location.hash.startsWith("#calc?")) history.replaceState(null, "", C.hash());
        if (state.presetId !== LK.deepseek.id) C.render(el, data);
      });
      return;
    }
    const preset = data.presets.find((p) => p.id === state.presetId) || data.presets[0];
    const m = preset.math;
    const gpu = data.context.gpus.find((g) => g.id === state.gpu) || data.context.gpus[0];
    if (!QUANTS[state.quant] || !KVDTYPES[state.kv]) applyRecommendation(preset);
    const rec = recommendation(preset);
    const q = QUANTS[state.quant];
    const kv = KVDTYPES[state.kv];

    const { weightsBytes, activeWeightBytes, kvBytesPerToken, perReqKvBytes, kvBytes,
      runtimeBytes, totalBytes, usableBytes, prefillFlops, prefillSec, decodeTok } =
      estimate(preset, gpu, state.ctx, state.batch, q.bits, kv.scale);
    const prefillFlopsAt = n => prefill(preset, n);
    const prefillSecAt = (n) => (gpu.bf16 ? prefillFlopsAt(n) / (gpu.bf16 * 1e12) : 0);
    // 解 prefill 公式：在这张卡上 TTFT 下限 ≤ sec 的最大上下文 n。
    const maxCtxForSec = (sec) => {
      const a = 4 * preset.layers * preset.q_heads * preset.head_dim;
      const b = 2 * m.active;
      const F = gpu.bf16 * 1e12;
      if (!F || !sec) return 0;
      const n = (-b + Math.sqrt(b * b + 4 * a * sec * F)) / (2 * a);
      return Math.min(CTX_MAX, Math.max(CTX_MIN, Math.floor(n)));
    };
    // host memory 当 KV 二级层：GPU 只留活跃请求的 KV，其余驻留在 host。
    const gpuKvBudgetBytes = usableBytes - weightsBytes - runtimeBytes;
    const fitsWeights = gpuKvBudgetBytes > 0;
    const gpuSeqs = fitsWeights ? Math.floor(gpuKvBudgetBytes / perReqKvBytes) : 0;
    const hostBytes = state.hostGb * GB;
    const hostSeqs = fitsWeights ? Math.floor((gpuKvBudgetBytes + hostBytes) / perReqKvBytes) : 0;
    // 当前并发（batch）里超出 GPU KV 预算的部分，就是需要 offload 到 host memory 的 KV。
    const overBudgetBytes = Math.max(0, totalBytes - usableBytes);
    const hostNeedBytes = fitsWeights ? overBudgetBytes : 0;
    const offloadOn = state.hostGb > 0;
    const hostShort = fitsWeights && hostNeedBytes > hostBytes;
    const hostCovers = fitsWeights && overBudgetBytes > 0 && overBudgetBytes <= hostBytes;
    const tone = totalBytes > usableBytes ? (hostCovers ? "warn" : "bad") : totalBytes > usableBytes - 2 * GB ? "warn" : "ok";
    // 「能不能跑」必须区分 host offload 开没开、还差多少。
    const fitTitle = "这条配置能跑吗 · host offload " + (offloadOn ? "开（" + state.hostGb + " GB）" : "关");
    const fitLabel = !fitsWeights
      ? "放不下"
      : overBudgetBytes === 0
        ? (totalBytes > usableBytes - 2 * GB ? "紧张" : "宽裕")
        : hostCovers
          ? "能跑（KV 放 host）"
          : "放不下";
    const fitSub = !fitsWeights
      ? "权重 + 运行时超出 GPU 预算（" + fmtMem(usableBytes) + " − " + fmtMem(weightsBytes) + " − " +
        fmtMem(runtimeBytes) + "）；host memory offload 只搬 KV，帮不上"
      : overBudgetBytes === 0
        ? "可用预算 ≈ " + fmtMem(usableBytes) + "（" +
          (gpu.unified ? "统一内存按 67% 估算" : "显存（十进制 GB）") + "）；KV 全放 GPU，无需 offload 到 host"
        : "需 offload " + fmtMem(overBudgetBytes) + " KV 到 host；" +
          (hostCovers
            ? "已预留 " + state.hostGb + " GB（pinned），够；活跃 decode 仍受 GPU KV 预算限制"
            : offloadOn
              ? "已预留 " + state.hostGb + " GB，还差 " + fmtMem(overBudgetBytes - hostBytes) + " → 调大 Host memory"
              : "host offload 未开启（预留 0 GB）→ 把 Host memory 调到 ≥ " + fmtMem(overBudgetBytes) + " 才能装下");
    const pcieBw = gpu.pcie || 0; // GB/s；统一内存设备为 0
    const swapSec = pcieBw ? transfer(perReqKvBytes, pcieBw) : 0;
    // 搬回一次 vs 重新 prefill（同上下文）：offload 的收益就是省掉这段重算。
    const swapVsPrefill = pcieBw && prefillSec && swapSec ? prefillSec / swapSec : 0;
    const gpuDecodeOne = gpu.bandwidth ? (gpu.bandwidth * 1e9) / (activeWeightBytes + perReqKvBytes) : 0;
    const hostDecodeOne = pcieBw ? (pcieBw * 1e9) / (activeWeightBytes + perReqKvBytes) : 0;
    // 体验阈值：单请求 prefill（TTFT）与 decode（流式输出）的判定。
    const prefillTps = prefillSec > 0 ? state.ctx / prefillSec : 0;
    const singleDecodeTps = gpuDecodeOne;
    const ttftLabel = prefillSec <= 1 ? "即时" : prefillSec <= 3 ? "可用" : prefillSec <= 5 ? "偏慢" : "卡";
    const ttftTone = prefillSec <= 3 ? "ok" : prefillSec <= 5 ? "warn" : "bad";
    const decLabel =
      singleDecodeTps >= 50 ? "很跟手" : singleDecodeTps >= 30 ? "舒服" : singleDecodeTps >= 20 ? "流畅" :
      singleDecodeTps >= 10 ? "偏慢" : "卡";
    const decTone = singleDecodeTps >= 20 ? "ok" : singleDecodeTps >= 10 ? "warn" : "bad";
    const expTone = ttftTone === "bad" || decTone === "bad" ? "bad" : ttftTone === "warn" || decTone === "warn" ? "warn" : "ok";
    const expLabel =
      expTone === "bad" ? "卡" : expTone === "warn" ? "偏慢" : prefillSec <= 1 && singleDecodeTps >= 30 ? "流畅" : "可用";
    // 优化建议（按当前配置实时算）。
    const attnShare = prefillFlops
      ? (4 * preset.layers * preset.q_heads * preset.head_dim * state.ctx * state.ctx) / prefillFlops
      : 0;
    const maxCtx3 = maxCtxForSec(3);
    const maxCtx1 = maxCtxForSec(1);
    const halfTtft = prefillSecAt(Math.max(1, Math.round(state.ctx / 2)));
    const quarterTtft = prefillSecAt(Math.max(1, Math.round(state.ctx / 4)));
    const prefixKeep = 0.1;
    const prefixRemain = Math.max(1, Math.round(state.ctx * prefixKeep));
    const prefixPrefill = prefillSecAt(prefixRemain);
    const prefixReload = pcieBw ? (perReqKvBytes * (1 - prefixKeep)) / (pcieBw * 1e9) : 0;
    const prefixTotal = prefixPrefill + prefixReload;
    const cardsFor3 = prefillSec > 0 ? Math.ceil(prefillSec / 3) : 0;
    const cardsFor1 = prefillSec > 0 ? Math.ceil(prefillSec / 1) : 0;
    const kvNext =
      state.kv === "fp16" ? { label: "q8_0", scale: 0.5 } : state.kv === "q8" ? { label: "q4_0", scale: 0.25 } : null;
    const kvNextPerReq = kvNext ? perReqKvBytes * kvNext.scale : 0;
    const kvNextDecode = kvNext && gpu.bandwidth ? (gpu.bandwidth * 1e9) / (activeWeightBytes + kvNextPerReq) : 0;
    const kvNextSeqs = kvNext && fitsWeights ? Math.floor(gpuKvBudgetBytes / kvNextPerReq) : 0;
    const kvTokText =
      kvBytesPerToken >= 1024 * 1024
        ? fmtMem(kvBytesPerToken)
        : (kvBytesPerToken / 1024).toFixed(0) + " KiB";
    const stat = (label, value, sub, cls) =>
      '<div class="stat"><div class="stat-label">' + label + '</div><div class="stat-value' +
      (cls ? " " + cls : "") + '">' + value + '</div><div class="stat-sub">' + sub + "</div></div>";
    // 并发滑杆下的提示：当前并发需要 offload 多少 KV 到 host memory。
    const hostNeedHint = !fitsWeights
      ? "GPU 连权重 + 运行时都放不下（" + fmtMem(usableBytes) + " − " + fmtMem(weightsBytes) + " − " +
        fmtMem(runtimeBytes) + "），host memory offload 只搬 KV，帮不上。"
      : hostNeedBytes > 0
        ? "并发 " + state.batch + " 个：GPU KV 预算够 " + gpuSeqs + " 个，其余需 offload 到 host ≈ " +
          fmtMem(hostNeedBytes) +
          (!offloadOn
            ? "（host offload 未开启，预留 0 GB）"
            : hostShort
              ? "（已预留 " + state.hostGb + " GB，还差 " + fmtMem(hostNeedBytes - hostBytes) + "）"
              : "（已预留 " + state.hostGb + " GB，够）")
        : "并发 " + state.batch + " 个：GPU KV 预算够用，无需 offload 到 host。";
    // Host memory 滑杆下的提示：当前配置要 offload 多少、预留够不够。
    const hostHint = !fitsWeights
      ? "GPU 连权重 + 运行时都放不下，host memory offload 只搬 KV，帮不上。"
      : overBudgetBytes === 0
        ? "当前配置 KV 全放 GPU，无需 offload 到 host；vLLM：--kv-offloading-size &lt;GiB&gt; + --kv-offloading-backend native（0 = 关闭）。"
        : "需 offload 到 host 的 KV ≈ " + fmtMem(overBudgetBytes) + "；已预留 " + state.hostGb + " GB（pinned）→ " +
          (hostCovers
            ? "够"
            : offloadOn
              ? "还差 " + fmtMem(overBudgetBytes - hostBytes) + "，调大 Host memory"
              : "未开启，把 Host memory 调到 ≥ " + fmtMem(overBudgetBytes)) +
          "。vLLM：--kv-offloading-size &lt;GiB&gt; + --kv-offloading-backend native。";

    const bar = (label, bytes, cls) =>
      '<div class="memrow ' + cls + '"><span>' + label + "</span>" +
      '<div class="membar"><i style="width:' + Math.max(1, (bytes / totalBytes) * 100) + '%"></i></div>' +
      "<b>" + fmtMem(bytes) + "</b></div>";

    if (location.hash.startsWith("#calc?")) history.replaceState(null, "", C.hash());
    el.innerHTML =
      '<p class="kicker">P4 · 显存与速度估算</p>' +
      '<h1 class="page-title">这套 LLM 跑在这张卡上，要多少显存？</h1>' +
      '<p class="page-lead">参数、量化、上下文、并发、KV 精度、host memory——几个输入决定同一组数字。' +
      "公式和「本次学习设定」一致：权重看参数量，KV 看上下文 × 层数 × KV 头，速度看带宽和算力。</p>" +
      '<button class="btn ghost" data-study="实验">分享参数 · 保存实验 · 对比成本</button>' +
      '　<a href="#calc?presetId=' + LK.deepseek.id + '">' + LK.deepseek.name + ' 多机选型 →</a>' +
      '<h2 class="sec-title">1 · 输入：LLM / 精度 / 上下文 / 并发 / GPU / host memory</h2>' +
      '<div class="calc-layout"><div class="calc-controls">' +
      '<label class="calc-field"><span>LLM</span><select data-field="preset">' +
      data.presets.concat(LK.deepseek)
        .map(
          (p) =>
            '<option value="' + p.id + '"' + (p.id === preset.id ? " selected" : "") + ">" +
            esc(p.name) + "</option>"
        )
        .join("") +
      "</select></label>" +
      '<label class="calc-field"><span>权重精度</span><select data-field="quant">' +
      Object.entries(QUANTS)
        .map(
          ([id, v]) =>
            '<option value="' + id + '"' + (id === state.quant ? " selected" : "") + ">" + v.label +
            (id === rec.quant ? "（模型推荐）" : "") + "</option>"
        )
        .join("") +
      "</select></label>" +
      '<label class="calc-field"><span>KV 精度</span><select data-field="kv">' +
      Object.entries(KVDTYPES)
        .map(
          ([id, v]) =>
            '<option value="' + id + '"' + (id === state.kv ? " selected" : "") + ">" + v.label +
            (id === rec.kv ? "（模型推荐）" : "") + "</option>"
        )
        .join("") +
      "</select></label>" +
      '<p class="calc-hint">已按 ' + esc(preset.name) + " 官方发布精度预置（" + QUANTS[rec.quant].short +
      " 权重 + " + KVDTYPES[rec.kv].short + " KV）；换模型自动重设，可手动改。</p>" +
      '<label class="calc-field"><span>上下文 <b>' + fmt(state.ctx) + " tok</b></span>" +
      '<input type="range" data-field="ctx" min="0" max="' + CTX_POS + '" step="1" value="' +
      posFromCtx(state.ctx) + '"></label>' +
      '<div class="ctx-row">' +
      CTX_CHIPS.map(
        (n) =>
          '<button type="button" class="gpu' + (n === state.ctx ? " on" : "") + '" data-ctx="' + n +
          '" title="' + fmt(n) + ' tok" aria-pressed="' + (n === state.ctx) + '">' +
          ctxChipLabel(n) + "</button>"
      ).join("") +
      "</div>" +
      '<p class="calc-hint">原生上下文 ' + fmt(preset.max_pos) + " tok" +
      (ctxChipLabel(preset.max_pos) === fmt(preset.max_pos) ? "" : "（" + ctxChipLabel(preset.max_pos) + "）") +
      "；上限 2M = " + fmt(CTX_MAX) + " tok，超出部分是模拟超长上下文。</p>" +
      '<label class="calc-field"><span>并发请求 <b>' + state.batch + "</b></span>" +
      '<input type="range" data-field="batch" min="1" max="8" step="1" value="' + state.batch + '"></label>' +
      '<p class="calc-hint' + (hostShort ? " alert" : "") + '">' + hostNeedHint + "</p>" +
      '<div class="calc-field"><span>GPU</span><div class="gpu-row">' +
      data.context.gpus
        .map(
          (g) =>
            '<button class="gpu' + (g.id === gpu.id ? " on" : "") + '" data-gpu="' + g.id + '">' +
            esc(g.name) + "</button>"
        )
        .join("") +
      "</div></div>" +
      '<div class="gpu-specs">' +
      '<div class="spec"><span>显存</span><b>' + gpu.vram + " GB" + (gpu.unified ? "（统一）" : "") + "</b></div>" +
      '<div class="spec"><span>带宽</span><b>' + gpu.bandwidth + " GB/s</b></div>" +
      '<div class="spec"><span>BF16 算力</span><b>' + gpu.bf16 + " TFLOPS</b></div>" +
      '<div class="spec"><span>decode 理论</span><b>' + Math.round(decodeTok) + " tok/s</b></div>" +
      "</div>" +
      '<label class="calc-field"><span>Host memory（KV 二级层）<b>' + state.hostGb + " GB</b></span>" +
      '<input type="range" data-field="host" min="0" max="512" step="32" value="' + state.hostGb + '"></label>' +
      '<p class="calc-hint' + (fitsWeights && hostShort ? " alert" : "") + '">' + hostHint + "</p>" +
      "</div>" +
      '<div class="calc-result">' +
      '<h2 class="sec-title">2 · 显存账本：权重 + KV + 运行时</h2>' +
      '<div class="compare">' +
      '<div class="stat"><div class="stat-label">总占用</div><div class="stat-value">' +
      fmtMem(totalBytes) + '</div><div class="stat-sub">权重 ' + fmtMem(weightsBytes) + " + KV " +
      fmtMem(kvBytes) + " + 运行时 " + fmtMem(runtimeBytes) + "</div></div>" +
      '<div class="stat"><div class="stat-label">' + fitTitle + '</div><div class="stat-value ' + tone +
      '">' + fitLabel + '</div><div class="stat-sub">' + fitSub + "</div></div>" +
      "</div>" +
      '<div class="membars">' + bar("权重", weightsBytes, "w") + bar("KV cache", kvBytes, "k") +
      bar("运行时", runtimeBytes, "r") + "</div>" +
      '<h2 class="sec-title">3 · 速度上限：prefill 与 decode</h2>' +
      '<div class="compare calc-est">' +
      '<div class="stat"><div class="stat-label">prefill 计算量（n=' + fmt(state.ctx) + '）</div><div class="stat-value">' +
      fmtFlops(prefillFlops) + '</div><div class="stat-sub">attention 项随 n² 增长：n 翻倍，prefill 计算量接近 4 倍；TF / PF / EF 按 1000 进位</div></div>' +
      '<div class="stat"><div class="stat-label">prefill 时间下限</div><div class="stat-value">' +
      fmtDur(prefillSec) + '</div><div class="stat-sub">假设打满 ' + gpu.bf16 +
      " TFLOPS；实际差 2–3 倍</div></div>" +
      '<div class="stat"><div class="stat-label">decode 带宽上限（并发 ' + state.batch + ' 个）</div><div class="stat-value">' +
      Math.round(decodeTok) + ' tok/s</div><div class="stat-sub">每步读激活权重 + 全部 KV</div></div>' +
      "</div>" +
      '<h3 class="sec-sub">体验阈值（单请求）：prefill → 首 token，decode → 流式输出</h3>' +
      '<div class="compare">' +
      stat("prefill 吞吐（n=" + fmt(state.ctx) + "）", fmtRate(prefillTps),
        "TTFT 下限 " + fmtDur(prefillSec) + " → " + ttftLabel + "（≤ 1 s 即时 / ≤ 3 s 可用 / 3–5 s 偏慢 / > 5 s 卡）", ttftTone) +
      stat("decode 速率（单请求）", fmtRate(singleDecodeTps),
        "HBM 理论上限 → " + decLabel + "（≥ 50 很跟手 / ≥ 30 舒服 / ≥ 20 流畅 / ≥ 10 偏慢 / < 10 卡）", decTone) +
      stat("体验结论", expLabel,
        "TTFT " + fmtDur(prefillSec) + " + decode " + fmtRate(singleDecodeTps) +
        "；TTFT 不含排队 / 网络，decode 实测常比带宽上限低 30–50%" +
        (fitsWeights ? "" : "；当前配置连权重都放不下，仅为理论估算"), expTone) +
      "</div>" +
      '<p class="note">人阅读约 4–8 tok/s：decode 20 tok/s 已是 3–5 倍阅读速度。prefill 看 TTFT，prompt 越长越慢——长上下文要靠 prefix cache / 更多算力把 TTFT 压回 1–3 s。</p>' +
      '<h3 class="sec-sub">怎么优化（按当前配置）</h3>' +
      '<ul class="train-rules">' +
      "<li><b>先看瓶颈</b>：prefill 里 attention 项占 <b>" + Math.round(attnShare * 100) +
      "%</b>（n² 主导），单请求 decode 理论 <b>" + fmtRate(singleDecodeTps) + "</b>（" + decLabel + "）" +
      (fitsWeights ? "" : "；当前权重 + 运行时已超出 GPU 预算，先换更大卡或降权重精度（下面按硬件理论值估算）") + "。</li>" +
      "<li><b>prefix cache（最大收益）</b>：命中 90% 前缀（剩 " + fmt(prefixRemain) + " 新 token）→ prefill " +
      fmtDur(prefixPrefill) + (pcieBw ? "；命中 KV 在 host 再 + " + fmtDur(prefixReload) + " 搬回" : "") +
      " → TTFT ≈ <b>" + fmtDur(prefixTotal) +
      "</b>（vLLM --enable-prefix-caching 默认开 + --kv-offloading-size &lt;GiB&gt; 让命中 KV 驻留 host）。</li>" +
      "<li><b>缩短 n</b>：这张卡上 TTFT ≤ 3 s 的最大 n ≈ <b>" + fmt(maxCtx3) + "</b> tok（≤ 1 s ≈ " +
      fmt(maxCtx1) + "）；当前 " + fmt(state.ctx) + " → 1/2 时 " + fmtDur(halfTtft) + "、1/4 时 " +
      fmtDur(quarterTtft) + "（attention 随 n²）。</li>" +
      "<li><b>加算力</b>：" +
      (prefillSec > 3
        ? "按线性扩卡（TP / CP 或 PD 分离的 prefill 机群）：4 卡 → " + fmtDur(prefillSec / 4) + "、16 卡 → " +
          fmtDur(prefillSec / 16) + "；要让 " + fmt(state.ctx) + " 全量 prefill ≤ 3 s 约需 <b>" + fmt(cardsFor3) +
          "</b> 卡（≤ 1 s 约 " + fmt(cardsFor1) + " 卡）。"
        : "单卡已能 TTFT ≤ 3 s（" + fmtDur(prefillSec) + "），不需要为 prefill 加卡。") + "</li>" +
      "<li><b>降低 attention 开销</b>：FlashAttention 不物化 n×n；支持 FP8 attention 的 kernel；换 sliding window / MLA / 稀疏或线性注意力的 LLM。</li>" +
      "<li><b>decode 侧</b>：" +
      (kvNext
        ? "当前 " + fmtRate(singleDecodeTps) + "（" + decLabel + "）；想更快把 KV 换成 <b>" + kvNext.label + "</b> → 每请求 KV " +
          fmtMem(kvNextPerReq) + "（" + (state.kv === "fp16" ? "减半" : "再减半") + "），单请求 decode 理论 <b>" +
          fmtRate(kvNextDecode) + "</b>、GPU 可驻留并发 " + kvNextSeqs + " 个（精度换速度）。"
        : "KV 已是 q4_0（最小），再快只能靠更高带宽的卡或缩上下文；host memory offload 只扩驻留并发，不提高 decode。") + "</li>" +
      "<li><b>host memory offload</b>：只扩驻留并发，不降 TTFT（命中前缀省掉重算靠的是 prefix cache）；从 host 搬回 1 个请求约 " +
      (pcieBw ? fmtDur(swapSec) : "—") + "。</li>" +
      "</ul>" +
      '<h2 class="sec-title">4 · 显存不够时：host memory 当 KV 的二级层</h2>' +
      '<p class="note">GPU 只留活跃请求的 KV；其余请求或已完成前缀的 KV 可以放到 host memory，需要时再异步搬回。' +
      "vLLM 里对应 <code>--kv-offloading-size &lt;GiB&gt;</code>（默认关闭）+ <code>--kv-offloading-backend native</code>：" +
      "native 后端用 pinned host memory 扩展 prefix cache，默认只 offload prompt 块；被抢占的请求也可以整体换出（<code>store_trigger=on_preemption</code>）。</p>" +
      '<div class="compare">' +
      stat("每请求 KV（n=" + fmt(state.ctx) + "）", fmtMem(perReqKvBytes), "= 上下文 × KV/token（" + kvTokText + "）") +
      stat("GPU 余给 KV 的预算", fitsWeights ? fmtMem(gpuKvBudgetBytes) : "放不下权重", "可用预算 " + fmtMem(usableBytes) + " − 权重 " + fmtMem(weightsBytes) + " − 运行时 " + fmtMem(runtimeBytes)) +
      stat("全放 GPU 能驻留", fitsWeights ? gpuSeqs + " 个" : "—", fitsWeights ? "当前并发 " + state.batch + " 个；超出时只能排队或换出" : "权重 + 运行时已超出 GPU 预算，host 只存 KV，帮不上") +
      stat("加 host memory 后能驻留", fitsWeights ? hostSeqs + " 个" : "—", fitsWeights ? (state.hostGb ? "host 预留 " + state.hostGb + " GB（pinned memory，占真实 RAM）" : "host memory = 0（关闭）") : "先换卡或降权重精度") +
      stat("当前并发 " + state.batch + " 个需 offload 到 host", fitsWeights ? (hostNeedBytes > 0 ? fmtMem(hostNeedBytes) : "0 GB") : "—",
        fitsWeights
          ? hostNeedBytes > 0
            ? "GPU 预算 " + fmtMem(gpuKvBudgetBytes) + " 之外的 KV 放 host（pinned）；" +
              (offloadOn
                ? "已预留 " + state.hostGb + " GB" + (hostShort ? "，还差 " + fmtMem(hostNeedBytes - hostBytes) : "，够")
                : "host offload 未开启（预留 0 GB）→ 把 Host memory 调到 ≥ " + fmtMem(hostNeedBytes))
            : "GPU 预算 " + fmtMem(gpuKvBudgetBytes) + " 已覆盖当前 " + state.batch + " 个请求，无需 offload"
          : "权重 + 运行时超出 GPU 预算，host offload 只搬 KV，帮不上",
        fitsWeights ? (hostShort ? "bad" : "ok") : "") +
      "</div>" +
      '<div class="compare calc-est">' +
      stat("host → GPU 搬回 1 个请求（TTFT）", pcieBw ? fmtDur(swapSec) : "—",
        pcieBw
          ? "命中 offload 前缀才会付这一次；" + fmtMem(perReqKvBytes) + " ÷ " + pcieBw + " GB/s（PCIe 理想值）"
          : "统一内存没有独立 PCIe 这一层") +
      stat("对比重新 prefill（同上下文）", swapVsPrefill ? "省 " + Math.round(swapVsPrefill) + "×" : "—",
        swapVsPrefill
          ? "重新 prefill 下限 " + fmtDur(prefillSec) + " → 搬回 " + fmtDur(swapSec) + "；实际 prefill 再差 2–3 倍"
          : "统一内存没有 PCIe 搬回这一层") +
      stat("若每步都从 host 读 KV：decode 上限", pcieBw ? Math.round(hostDecodeOne) + " tok/s" : "—", pcieBw ? "对比 HBM 同配置 ≈ " + Math.round(gpuDecodeOne) + " tok/s（差 " + (gpuDecodeOne / hostDecodeOne).toFixed(0) + "×）" : "KV 本来就在 host 内存") +
      "</div>" +
      '<p class="note">带宽是硬门槛：decode 每一步都要读全部历史 KV，PCIe 5.0 x16 理论 64 GB/s，和 HBM 的 1–3 TB/s 差 15–30 倍。' +
      "host memory 扩展的是<b>驻留并发</b>（能放进多少请求），不是<b>活跃 decode 吞吐</b>——同一时刻在 GPU 上跑的请求数仍由 GPU 的 KV 预算决定；" +
      "要让所有并发全速 decode，只能加卡、降 KV 精度或缩上下文。</p>" +
      '<h2 class="sec-title">5 · 公式与口径</h2>' +
      '<p class="note">同一套公式：<code>权重 = 参数量 × 每参数字节</code>，' +
      "<code>KV = 上下文 × 层数 × KV 头 × head_dim × 2 × 字节</code>，" +
      "<code>decode ≈ 带宽 / (激活权重 + KV)</code>。并发请求各自占一份 KV；prefix cache 共享前缀时才会计数复用。" +
      "上下文上限 2M（" + fmt(CTX_MAX) + " tok），超过模型原生上下文的部分只用于估算 KV 增长。" +
      "权重 / KV 精度默认按模型官方发布精度（Qwen3-Coder-30B-A3B 提供官方 FP8 仓库，Qwen2.5-Coder 官方发布 BF16，KV 为 fp16/bf16 的 2 B 口径），" +
      "切换模型时自动套用，也可手动改回其他量化。</p>" +
      "</div></div>";

    el.querySelectorAll("[data-field]").forEach((inp) => {
      inp.addEventListener("change", () => {
        const field = inp.dataset.field;
        if (field === "preset" && inp.value === LK.deepseek.id) {
          state = LK.deepseek.normalize({});
          history.replaceState(null, "", C.hash());
        } else if (field === "ctx") {
          state.ctx = ctxFromPos(+inp.value);
        } else {
          const key = field === "preset" ? "presetId" : field === "host" ? "hostGb" : field;
          state[key] = inp.tagName === "SELECT" ? inp.value : +inp.value;
          if (field === "preset") {
            const next = data.presets.find((p) => p.id === state.presetId) || data.presets[0];
            applyRecommendation(next);
          }
        }
        C.render(el, data);
      });
    });
    el.querySelectorAll("[data-ctx]").forEach((b) =>
      b.addEventListener("click", () => {
        state.ctx = +b.dataset.ctx;
        C.render(el, data);
      })
    );
    el.querySelectorAll("[data-gpu]").forEach((b) =>
      b.addEventListener("click", () => {
        state.gpu = b.dataset.gpu;
        C.render(el, data);
      })
    );
  };
})();
