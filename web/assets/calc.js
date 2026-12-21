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

  const TURN_CHIPS = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768];

  let state = {
    presetId: "qwen30b",
    // 权重/KV 精度首次渲染按模型推荐值初始化（anatomy.json presets[].recommend），
    // 用户手动改后保持；切换 preset 时重新套用新模型的推荐值。
    quant: null,
    kv: null,
    ctx: 32768,
    turn: 512,
    hit: 100,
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
    if (flops < 1e11) return (flops / 1e9).toFixed(1) + " GF";
    return (flops / 1e12).toFixed(1) + " TF";
  }
  function fmtDur(sec) {
    if (sec < 0.001) return "&lt;1 ms";
    if (sec < 0.1) return Math.round(sec * 1000) + " ms";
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

  function continuation(preset, gpu, { ctx, turn, hit }) {
    const historyTokens = ctx - turn;
    const cached = Math.floor(historyTokens * hit / 100);
    const flops = prefill(preset, ctx, cached);
    return { historyTokens, cached, tokens: ctx - cached, flops, sec: flops / (gpu.bf16 * 1e12) };
  }

  const defaults = { ...state };
  C.config = () => ({ ...state });
  C.hash = (config = state) => "#calc?" + new URLSearchParams(C.normalize(config));
  C.normalize = function (input) {
    if (input.presetId === LK.deepseek.id) return LK.deepseek.normalize(input);
    const data = window.LK_DATA.anatomy;
    const preset = data.presets.find(p => p.id === input.presetId) || data.presets.find(p => p.id === defaults.presetId);
    const rec = recommendation(preset);
    const number = (name, min, max, step) => {
      const value = Number(input[name]);
      return /^\d+$/.test(input[name]) && value >= min && value <= max && value % step === 0 ? value : defaults[name];
    };
    // A shared link may include rounds smaller than the context slider's 1K step.
    const ctx = number("ctx", CTX_MIN, CTX_MAX, TURN_CHIPS[0]);
    const turn = number("turn", TURN_CHIPS[0], ctx, TURN_CHIPS[0]);
    return {
      presetId: preset.id,
      quant: Object.hasOwn(QUANTS, input.quant) ? input.quant : rec.quant,
      kv: Object.hasOwn(KVDTYPES, input.kv) ? input.kv : rec.kv,
      ctx,
      turn: TURN_CHIPS.includes(turn) ? turn : defaults.turn,
      hit: number("hit", 0, 100, 1),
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
    return { ...r, chat: continuation(preset, gpu, c), fits, throughput, cost };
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
    const turnOptions = TURN_CHIPS.filter(n => n <= state.ctx);
    state.turn = Math.min(state.turn, turnOptions[turnOptions.length - 1]);
    const cold = { tokens: state.ctx, flops: prefillFlops, sec: prefillSec };
    const chat = continuation(preset, gpu, state);
    const { historyTokens, cached } = chat;
    const prefillFlopsAt = n => prefill(preset, n);
    const prefillSecAt = (n) => (gpu.bf16 ? prefillFlopsAt(n) / (gpu.bf16 * 1e12) : 0);
    // 解 prefill 公式：在这张卡上 TTFT 下限 ≤ sec 的最大上下文 n。
    const maxCtxForSec = (sec) => {
      const a = 4 * preset.layers * preset.q_heads * preset.head_dim;
      const b = 2 * m.active;
      const F = gpu.bf16 * 1e12;
      if (!F || !sec) return 0;
      const n = (-b + Math.sqrt(b * b + 4 * a * sec * F)) / (2 * a);
      return Math.min(CTX_MAX, Math.floor(n));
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
    // 同一总长下，两种输入方式的单请求 decode 读量相同。
    const singleDecodeTps = gpuDecodeOne;
    const decLabel =
      singleDecodeTps >= 50 ? "很跟手" : singleDecodeTps >= 30 ? "舒服" : singleDecodeTps >= 20 ? "流畅" :
      singleDecodeTps >= 10 ? "偏慢" : "卡";
    const decTone = singleDecodeTps >= 20 ? "ok" : singleDecodeTps >= 10 ? "warn" : "bad";
    const attnShare = prefillFlops
      ? (4 * preset.layers * preset.q_heads * preset.head_dim * state.ctx * state.ctx) / prefillFlops
      : 0;
    const maxCtx3 = maxCtxForSec(3);
    const maxCtx1 = maxCtxForSec(1);
    const halfTtft = prefillSecAt(Math.max(1, Math.round(state.ctx / 2)));
    const quarterTtft = prefillSecAt(Math.max(1, Math.round(state.ctx / 4)));
    const prefixBytes = cached * kvBytesPerToken;
    const prefixReload = pcieBw ? transfer(prefixBytes, pcieBw) : 0;
    const cardsFor3 = prefillSec > 0 ? Math.ceil(prefillSec / 3) : 0;
    const cardsFor1 = prefillSec > 0 ? Math.ceil(prefillSec / 1) : 0;
    const kvNext =
      state.kv === "fp16" ? { label: "q8_0", scale: 0.5 } : state.kv === "q8" ? { label: "q4_0", scale: 0.25 } : null;
    const kvNextPerReq = kvNext ? perReqKvBytes * kvNext.scale / kv.scale : 0;
    const kvNextDecode = kvNext && gpu.bandwidth ? (gpu.bandwidth * 1e9) / (activeWeightBytes + kvNextPerReq) : 0;
    const kvNextSeqs = kvNext && fitsWeights ? Math.floor(gpuKvBudgetBytes / kvNextPerReq) : 0;
    const kvTokText =
      kvBytesPerToken >= 1024 * 1024
        ? fmtMem(kvBytesPerToken)
        : (kvBytesPerToken / 1024).toFixed(0) + " KiB";
    const stat = (label, value, sub, cls) =>
      '<div class="stat"><div class="stat-label">' + label + '</div><div class="stat-value' +
      (cls ? " " + cls : "") + '">' + value + '</div><div class="stat-sub">' + sub + "</div></div>";
    function scenario(title, estimate, detail) {
      const { tokens, sec, flops } = estimate;
      const label = sec <= 1 ? "即时" : sec <= 3 ? "可用" : sec <= 5 ? "偏慢" : "卡";
      const tone = sec <= 3 ? "ok" : sec <= 5 ? "warn" : "bad";
      const experience = tone === "bad" && decTone === "bad" ? "首字和出字都卡" :
        tone === "bad" ? "首字卡" : decTone === "bad" ? "出字卡" :
        tone === "warn" || decTone === "warn" ? "偏慢" :
        sec <= 1 && singleDecodeTps >= 30 ? "流畅" : "可用";
      return stat(title + " · 首字等待", fmtDur(sec) + " · " + label,
        detail + "<br>本轮 prefill " + fmt(tokens) + " tok · " + fmtFlops(flops) +
        " · " + fmtRate(tokens / sec) + "<br><b>" + (gpuSeqs ? "整体体感" : "理论体感") +
        " · " + experience + "</b>", tone);
    }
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
      '<p class="page-lead">同样长的上下文，一次贴入整篇文档和聊了很多轮，等到第一个字要多久？' +
      "试着拉长上下文，再看首字等待和后续出字速度分别怎么变。</p>" +
      '<button class="btn ghost" data-study="实验">分享参数 · 保存实验 · 对比成本</button>' +
      '　<a href="#calc?presetId=' + LK.deepseek.id + '">' + LK.deepseek.name + ' 多机选型 →</a>' +
      '<h2 class="sec-title">1 · 输入：模型、上下文与硬件</h2>' +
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
      '<label class="calc-field"><span>总上下文 <b>' + fmt(state.ctx) + " tok</b></span>" +
      '<input type="range" data-field="ctx" min="0" max="' + CTX_POS + '" step="1" value="' +
      posFromCtx(state.ctx) + '" aria-valuetext="' + fmt(state.ctx) + ' tok"></label>' +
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
      '<fieldset class="calc-chat"><legend>多轮续聊 · Prefix cache</legend>' +
      '<label class="calc-field"><span>本轮新增</span><select data-field="turn">' +
      turnOptions.map(n => '<option value="' + n + '"' + (n === state.turn ? " selected" : "") + ">" +
          fmt(n) + " tok</option>").join("") +
      '</select></label>' +
      '<label class="calc-field"><span>历史前缀命中比例 <b>' + state.hit + '%</b></span>' +
      '<input type="range" data-field="hit" min="0" max="100" value="' + state.hit + '"></label>' +
      '<p>历史 ' + fmt(historyTokens) + ' tok，复用开头 ' + fmt(cached) + ' tok。本轮需处理 <b>' +
      fmt(chat.tokens) + ' tok</b>，含未命中的历史和新增内容。</p>' +
      '<button type="button" class="btn" data-next-turn' +
      (state.ctx + state.turn > CTX_MAX ? ' disabled>再加一轮将超过 2M' :
        '>再加一轮（+' + fmt(state.turn) + ' tok）') + '</button>' +
      '<p aria-live="polite">首字等待 · 一次性 ' + fmtDur(cold.sec) + ' / 续聊 ' + fmtDur(chat.sec) +
      '<br>两者出字上限均为 ' + fmtRate(singleDecodeTps) +
      (gpuSeqs ? '' : '<br>单请求显存不足，仅供理论对比。') + '</p></fieldset>' +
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
      '<h2 class="sec-title">3 · 首字与出字：同样 ' + fmt(state.ctx) + ' tok，哪里会卡？</h2>' +
      '<div class="compare calc-scenarios">' +
      scenario("一次性加载", cold, "首次输入全部内容，没有可复用的 KV。") +
      scenario("多轮续聊", chat, "复用 " + fmt(cached) + " tok，重算历史 " +
        fmt(historyTokens - cached) + " tok，新增 " + fmt(state.turn) + " tok。") +
      "</div>" +
      '<div class="compare calc-decode">' +
      stat("两种场景 · 单请求出字上限", fmtRate(singleDecodeTps) + " · " + decLabel,
        "每步都要读激活权重和完整的 " + fmtMem(perReqKvBytes) + " KV。上下文越长，出字越慢。", decTone) +
      (state.batch > 1
        ? stat("并发 " + state.batch + " 个 · 每请求出字上限", fmtRate(decodeTok),
          "每步读一次激活权重和 " + state.batch + " 份 KV，按全部请求同时在 GPU 上生成估算。")
        : "") +
      "</div>" +
      '<p class="note">' +
      (gpuSeqs === 0 ? "<strong>单请求无法完整驻留 GPU，以上体感仅供理论对比。</strong> " :
        gpuSeqs < state.batch ? "<strong>当前并发无法全部驻留 GPU，实际速度受调度影响。</strong> " : "") +
      (cached ? "多轮续聊省去约 " + fmtDur(cold.sec - chat.sec) + " 的重复计算。新 token 仍要读取历史 KV，续聊也会随上下文变长而变慢。" :
        historyTokens ? "历史前缀未命中，本轮需要重新处理全部历史，首字等待与一次性加载相同。" :
          "本轮新增量等于总长，暂无历史可复用。点「再加一轮」观察变化。") +
      "</p>" +
      '<p class="note">首字等待（TTFT）只估算单请求 prefill，假设命中 KV 已在 GPU 上，算力达到 ' +
      gpu.bf16 + ' TFLOPS，不含排队、网络和调度。≤1 s 即时，≤3 s 可用，≤5 s 偏慢，超过 5 s 卡。' +
      '出字速度（decode）按带宽上限分档，≥50 很跟手，≥30 舒服，≥20 流畅，≥10 偏慢，低于 10 tok/s 卡。</p>' +
      '<h3 class="sec-sub">怎么优化（按当前配置）</h3>' +
      '<ul class="train-rules">' +
      "<li><b>多轮续聊</b> " +
      "保持历史开头一致，并尽量让前缀 KV 留在 GPU 上。" +
      (cached && pcieBw ? "若命中部分全部在 host，串行搬回 " + fmtMem(prefixBytes) + " 还需 " +
        fmtDur(prefixReload) + "，首字等待合计约 " + fmtDur(chat.sec + prefixReload) + "。" +
        (prefixBytes > hostBytes ? "当前 host 预留不足以存下这段前缀。" : "") : "") + "</li>" +
      "<li><b>一次性加载</b> attention 占计算量的 " + Math.round(attnShare * 100) + "%。" +
      "这张卡上 TTFT ≤ 3 s 的最大 n ≈ <b>" + fmt(maxCtx3) + "</b> tok（≤ 1 s ≈ " +
      fmt(maxCtx1) + "）；当前 " + fmt(state.ctx) + " → 1/2 时 " + fmtDur(halfTtft) + "、1/4 时 " +
      fmtDur(quarterTtft) + "（attention 随 n²）。</li>" +
      "<li><b>一次性加载 · 增加算力</b> " +
      (prefillSec > 3
        ? "按线性扩卡（TP / CP 或 PD 分离的 prefill 机群）：4 卡 → " + fmtDur(prefillSec / 4) + "、16 卡 → " +
          fmtDur(prefillSec / 16) + "；要让 " + fmt(state.ctx) + " 全量 prefill ≤ 3 s 约需 <b>" + fmt(cardsFor3) +
          "</b> 卡（≤ 1 s 约 " + fmt(cardsFor1) + " 卡）。"
        : "单卡全量 prefill 理论耗时 " + fmtDur(prefillSec) + "，在 3 s 以内。") + "</li>" +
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
      "<code>decode ≈ 带宽 / (激活权重 + KV)</code>。每个并发请求单独计算 KV，未模拟跨请求共享。</p>" +
      '<p class="note">总长 N 包含本轮新增和历史。命中比例指历史开头能连续复用的 token 占历史的比例，' +
      "忽略块对齐。点「再加一轮」把当前内容计入历史，再追加相同数量的新 token，不另计回复长度。" +
      "本轮需处理 U = N − 命中长度，按矩形注意力估算 " +
      "<code>prefill FLOPs ≈ 2 × 激活参数 × U + 4 × 层数 × 查询头数 × head_dim × U × N</code>。" +
      "一次性加载时 U = N。</p>" +
      '<p class="note">' +
      "上下文上限 2M（" + fmt(CTX_MAX) + " tok），超过模型原生上下文的部分只用于估算 KV 增长。" +
      "权重 / KV 精度默认按模型官方发布精度（Qwen3-Coder-30B-A3B 提供官方 FP8 仓库，Qwen2.5-Coder 官方发布 BF16，KV 为 fp16/bf16 的 2 B 口径），" +
      "切换模型时自动套用，也可手动改回其他量化。</p>" +
      "</div></div>";

    function update(selector) {
      C.render(el, data);
      el.querySelector(selector).focus({ preventScroll: true });
    }
    el.querySelector("[data-next-turn]").addEventListener("click", () => {
      state.ctx += state.turn;
      update("[data-next-turn]");
    });
    el.querySelectorAll("[data-field]").forEach((inp) => {
      inp.addEventListener("change", () => {
        const field = inp.dataset.field;
        if (field === "preset" && inp.value === LK.deepseek.id) {
          state = LK.deepseek.normalize({});
          history.replaceState(null, "", C.hash());
        } else if (field === "ctx") {
          state.ctx = ctxFromPos(+inp.value);
        } else if (field === "turn") {
          state.turn = +inp.value;
        } else {
          const key = field === "preset" ? "presetId" : field === "host" ? "hostGb" : field;
          state[key] = inp.tagName === "SELECT" ? inp.value : +inp.value;
          if (field === "preset") {
            const next = data.presets.find((p) => p.id === state.presetId) || data.presets[0];
            applyRecommendation(next);
          }
        }
        update('[data-field="' + field + '"]');
      });
    });
    el.querySelectorAll("[data-ctx]").forEach((b) =>
      b.addEventListener("click", () => {
        state.ctx = +b.dataset.ctx;
        update('[data-ctx="' + state.ctx + '"]');
      })
    );
    el.querySelectorAll("[data-gpu]").forEach((b) =>
      b.addEventListener("click", () => {
        state.gpu = b.dataset.gpu;
        update('[data-gpu="' + state.gpu + '"]');
      })
    );
  };
})();
