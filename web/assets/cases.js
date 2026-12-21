/* Controlled teaching experiments. Each result uses explicit, editable assumptions. */
(function () {
  const { LK, LK_DATA: data } = window;
  const { esc, option } = LK.ui;
  const { hitCurve, model } = data.kveval;
  const cases = [
    {
      name: "显存充足却推理慢", link: "#cuda/5", myth: "剩余显存越多，decode 就越快。",
      controls: [["批大小", 1, 2, 4, 8, 16], ["带宽 GB/s", 800, 400, 1600], ["算力 TFLOP/s", 100, 5, 20]],
      rule: "每步读取 16 GB 共享权重，每请求再读 1 GB KV，做 32 GFLOP。按计算与访存完全重叠，取两者较大时间。假设 80 GB 显存。",
      run(b, w, f) {
        const mem = (16 + b) / w, compute = b * .032 / f;
        return [b / Math.max(mem, compute), "tok/s", mem > compute ? "访存较慢，试着提高带宽或摊薄权重读取。" : "计算较慢，继续加带宽帮助有限。"];
      },
    },
    {
      name: "已经缓存 KV 仍然 OOM", link: "#paged/3", myth: "只要模型权重放得下，上下文就能任意加长。",
      controls: [["并发", 8, 1, 2, 4, 16], ["上下文 token", 32768, 8192, 65536], ["显存 GB", 24, 48, 80]],
      rule: "固定权重与运行时合计 18 GB，每请求每 token 存 96 KiB。各请求不共享，余量 = 显存 − 18 GB − 所有 KV。",
      run(b, n, v) {
        const free = v - 18 - b * n * model.kvKiB * 1024 / 1e9;
        return [free, "GB 余量", free < 0 ? "缓存超出预算。尝试降低并发或上下文。" : "容量允许，仍需验证带宽和分配碎片。"];
      },
    },
    {
      name: "GPU 忙但吞吐低", link: "#engine/8", myth: "忙碌时间长就代表有效计算多。",
      controls: [["计算效率 %", 40, 20, 80], ["通信 ms", 12, 2, 24], ["调度空隙 ms", 1, 0, 8]],
      rule: "每批生成 16 个 token，理想计算需 4 ms。按计算时间除以效率，再串行加入通信与调度。这里把通信也算作忙碌时间。",
      run(e, c, idle) {
        const t = 400 / e, step = t + c + idle;
        return [16000 / step, "tok/s", "忙碌占比 " + Math.round(100 * (t + c) / step) + "%。最长阶段是" +
          (idle > Math.max(t, c) ? "调度等待" : t >= c ? "计算" : "通信") + "。"];
      },
    },
    {
      name: "高命中却没有降低首字延迟", link: "#lmcache/7", myth: "命中率高时总该优先加载。",
      controls: [["命中率 %", 90, 0, 50, 100], ["加载 GB/s", 2, 1, 8, 25], ["重算 ms", 500, 200, 1000]],
      rule: "完整命中加载 1 GB，未命中重算。首字延迟取两者按请求占比加权的均值，再加固定 20 ms。",
      run(h, w, t) {
        return [20 + (1000 / w) * h / 100 + t * (100 - h) / 100, "ms", 1000 / w >= t ?
          "加载至少和重算一样慢。提高带宽或跳过复用。" : "加载有收益。检查命中占比与固定开销。"];
      },
    },
    {
      name: "400G 为什么没比 200G 快一倍", link: "#kveval/5", myth: "网卡速率翻倍，端到端带宽也会翻倍。",
      controls: [["单链路 Gb/s", 200, 400, 800], ["PCIe GB/s", 25, 50, 100], ["并行链路", 1, 2, 4]],
      rule: "各链路共用同一 PCIe 路径。先用 Gb/s ÷ 8 转成 GB/s，再乘链路数，和 PCIe 取较小值。忽略协议开销。",
      run(rate, bus, links) {
        const net = rate * links / 8;
        return [Math.min(net, bus), "GB/s", bus <= net ? "PCIe 已满。再增加链路也不会提速。" : "网络受限。增加链路或提高线速。"];
      },
    },
    {
      name: "主存扩容的边际收益", link: "#kveval/4", myth: "增加主存总能降低总成本。",
      controls: [["主存 GB", 128, ...hitCurve.map(r => r.gb).filter(g => g !== 128)], ["每 GB 每小时元", .05, .01, .2], ["请求/小时", 10000, 1000, 50000]],
      rule: "沿用 KV 系统评估的合成 LRU trace。按命中加载、未命中重算计算卡秒，以每卡时 10 元折算，加主存小时租金。只比较 prefill 和缓存。",
      run(gb, price, count) {
        const hit = hitCurve.find(r => r.gb === gb).hit;
        const time = hit * model.promptBytesGb / model.pcieGbps + (1 - hit) * model.promptTok / model.prefillTokS;
        return [gb * price + count * time * 10 / 3600, "元/小时", "命中 " + (hit * 100).toFixed(1) +
          "%。工作集约 " + model.workingSetGb.toFixed(1) + " GB，对照相邻两档租金与节省的卡秒。"];
      },
    },
    {
      name: "PD 分离后吞吐下降", link: "#mooncake/7", myth: "P/D 分离天然提升吞吐。",
      controls: [["8 卡中 P 卡数", 4, 1, 2, 3, 5, 6, 7], ["KV 带宽 GB/s", 2, 5, 10, 25], ["输出 token", 182, 512, 1024]],
      rule: "同置按 8 卡除以每请求两阶段卡秒。分离时取 P、D 和传输三条流水线的最小请求率。沿用 Mooncake 章的输入、算力和 KV 字节，无命中。",
      run(p, w, out) {
        const pt = model.promptTok / model.prefillTokS, dt = out / model.decodeTokS;
        const limits = [p / pt, (8 - p) / dt, w / model.promptBytesGb];
        const cap = Math.min(...limits);
        return [cap, "请求/s", ["Prefill", "Decode", "传输"][limits.indexOf(cap)] + " 受限。同置估算 " + (8 / (pt + dt)).toFixed(2) + " 请求/s。"];
      },
    },
    {
      name: "权重量化后加速有限", link: "#opt/5", myth: "权重缩小四倍就能提速四倍。",
      controls: [["权重 bit", 16, 8, 4], ["KV 读取 GB", 24, 2, 8, 48], ["低精度算子额外 ms", 6, 0, 12]],
      rule: "每步读 80 亿个权重和给定的 KV，带宽 1000 GB/s。低于 16 bit 时再串行加入假设的反量化与算子开销。",
      run(bits, kv, extra) {
        const weight = 8 * bits / 8;
        return [weight + kv + (bits < 16 ? extra : 0), "ms/步", kv >= weight ? "KV 读取已占主要流量。试着缩短上下文。" : "比较权重节省的毫秒数和额外开销。"];
      },
    },
    {
      name: "张量并行比单卡慢", link: "#nccl/3", myth: "增加 TP 卡数总会降低单步时间。",
      controls: [["TP 卡数", 1, 2, 4, 8], ["链路 GB/s", 25, 10, 100], ["每轮启动 μs", 10, 3, 20]],
      rule: "单卡 8 ms 计算均分，每步串行 64 次 ring all-reduce，每次消息 2 MB。每次有 2(N−1) 轮，每轮发 2/N MB 并支付一次启动开销。",
      run(n, w, us) {
        const comm = 64 * 2 * (n - 1) * (us / 1000 + 2 / n / w);
        return [8 / n + comm, "ms/步", "通信占 " + comm.toFixed(2) + " ms。" + (comm > 8 - 8 / n ? "已超过节省的计算时间。" : "与单卡基准对照。")];
      },
    },
    {
      name: "长请求拖慢短请求", link: "#engine/8", myth: "切块只改变显存占用。",
      controls: [["长输入 token", 8192, 2048, 32768], ["每块 token", 8192, 512, 1024, 2048], ["预填充 tok/s", 8000, 4000, 16000]],
      rule: "短请求在长输入开始时到达。调度器允许每块结束时插队，每块支付 1 ms 切换开销。观察短请求开始服务前的等待。",
      run(n, chunk, rate) {
        return [1 + 1000 * Math.min(n, chunk) / rate, "ms 等待", "需 " + Math.ceil(n / chunk) + " 块。减小块能提早调度，也增加总切换次数。"];
      },
    },
    {
      name: "扩卡不线性", link: "#gpu/3", myth: "所有工作都能均分到更多卡。",
      controls: [["卡数", 4, 1, 2, 8, 16], ["串行占比 %", 10, 0, 5, 25], ["并行部分效率 %", 80, 50, 100]],
      rule: "按 Amdahl 模型把单卡用时归一为 1。串行比例 s 保持不变，多卡并行部分用时为 (1−s)/(卡数 × 效率)。单卡效率固定为 100%。",
      run(n, s, e) {
        const speed = 1 / (s / 100 + (1 - s / 100) / (n * (n === 1 ? 1 : e / 100)));
        return [speed, "倍", "实际加速比除以卡数为 " + (speed / n * 100).toFixed(1) + "%。分别消除串行部分和效率损失做对照。"];
      },
    },
    {
      name: "平均延迟正常但 P99 很差", link: "#kveval/2", myth: "平均值足以描述排队体验。",
      controls: [["每百个慢请求数", 2, 0, 1, 5, 10], ["额外排队 ms", 800, 50, 200, 1500]],
      rule: "构造 100 个请求，正常服务时间 50 ms，慢请求额外排队。按从小到大第 99 项定义 P99。",
      run(slow, wait) {
        return [50 + (slow >= 2 ? wait : 0), "ms P99", "平均 " + (50 + slow * wait / 100).toFixed(1) + " ms。把慢请求数从 1 改为 2，观察分位数跳变。"];
      },
    },
  ];
  function result(c, values) {
    const [n, unit, diagnosis] = c.run(...values);
    return n.toFixed(2) + " " + unit + "。" + diagnosis;
  }
  function output(c, values) {
    const base = c.controls.map(row => row[1]);
    const delta = c.run(...values)[0] - c.run(...base)[0];
    return '<p>基准　' + esc(result(c, base)) + '</p><p>调整后　' + esc(result(c, values)) +
      '</p><strong>变化量　' + (delta > 0 ? "+" : "") + delta.toFixed(2) + " " + esc(c.run(...values)[1]) + '</strong>';
  }
  function validate(v, key) {
    const c = cases[key];
    return /^\d+$/.test(key) && !!c && typeof v?.guess === "string" && typeof v.note === "string" &&
      Array.isArray(v.values) && v.values.length === c.controls.length &&
      c.controls.every((row, i) => row.slice(1).includes(v.values[i]));
  }
  function render(p) {
    return '<p>每个案例先写假设，再改一个参数，比较指标后记录结论。这里使用教学仿真，所有输入和记录保存在本机。</p>' +
      cases.map((c, i) => {
        const v = p.cases?.[i] || { values: c.controls.map(r => r[1]) };
        const fields = c.controls.map(([title, ...choices], j) => '<label>' + esc(title) + ' <select>' +
          choices.map(x => option(x, x, v.values[j])).join("") + '</select></label>').join("");
        return '<details data-case="' + i + '"><summary>' + esc(c.name) + '</summary><p>检验这句话是否成立　' +
          esc(c.myth) + '</p><label>我的假设<textarea rows="2">' + esc(v.guess) + '</textarea></label>' +
          '<div class="study-actions">' + fields + '</div><p>' + esc(c.rule) + '</p>' +
          '<div class="study-guide" aria-live="polite">' + output(c, v.values) + '</div>' +
          '<a href="' + c.link + '">回到课程验证 →</a><label>瓶颈、证据和改进<textarea rows="2">' +
          esc(v.note) + '</textarea></label></details>';
      }).join("");
  }
  function edit(root) {
    const key = root.dataset.case, c = cases[key];
    const [guess, note] = root.querySelectorAll("textarea");
    const values = Array.from(root.querySelectorAll("select"), el => Number(el.value));
    const p = LK.progress.load();
    p.cases ||= {};
    p.cases[key] = { values, guess: guess.value, note: note.value };
    LK.progress.save(p);
    root.querySelector(".study-guide").innerHTML = output(c, values);
  }
  function report(p) {
    return Object.entries(p.cases || {}).flatMap(([key, v]) => {
      const c = cases[key];
      return ["### " + c.name, v.guess, c.controls.map(([label], i) => label + " " + v.values[i]).join("，"),
        result(c, v.values), v.note];
    });
  }
  LK.cases = { cases, validate, render, edit, report };
})();
