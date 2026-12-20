/* Capacity and service-time estimate. Bytes and seconds inside the model. */
(function () {
  const { LK, LK_DATA: data } = window;
  const { GB, transfer, prefill } = LK.model;
  const models = data.anatomy.presets.filter(p => p.id !== "tiny");
  const devices = [
    ...data.anatomy.context.gpus.filter(g => g.pcie > 0),
    { id: "npu", name: "教学 NPU（假设值）", vram: 64, bf16: 250, bandwidth: 1600, pcie: 32 },
  ];
  const bits = { BF16: 16, FP16: 16, FP8: 8, INT8: 8, INT4: 4 };
  const fields = {
    model: ["模型", "qwen30b", models.map(p => p.id)],
    device: ["设备", "a100", devices.map(g => g.id)],
    weights: ["权重", "FP8", Object.keys(bits)],
    kv: ["KV", "BF16", Object.keys(bits)],
    tp: ["TP", 1, [1, 2, 4, 8]], pp: ["PP", 1, [1, 2, 4, 8]],
    ep: ["EP", 1, [1, 2, 4, 8]], dp: ["DP 副本数", 2, [1, 2, 4, 8, 16]],
    mode: ["部署", "LMCache 同置", ["同置", "PD 分离", "LMCache 同置", "Mooncake PD"]],
    p: ["其中 P 副本数", 1, [1, 2, 3, 4, 6, 8, 12]],
    input: ["输入 token", 8192, 1, 262144], output: ["输出 token", 512, 1, 65536],
    batch: ["每个 D 副本并发", 8, 1, 512], qps: ["目标请求/s", 3, .01, 100000, .01],
    spread: ["长请求比例 %", 0, 0, 100], multiple: ["长请求输入倍数", 2, [2, 4, 8]],
    block: ["Paged 块大小", 16, [1, 8, 16, 32, 64]], prefix: ["可复用前缀 %", 50, 0, 100],
    reuse: ["重复请求 %", 80, 0, 100], pool: ["不同前缀数", 500, 1, 100000],
    reserve: ["每副本显存缓存 GB", 4, 0, 1024],
    ram: ["主存 GB", 128, 0, 65536], ssd: ["SSD GB", 256, 0, 65536],
    remote: ["远端 GB", 0, 0, 65536],
    fabric: ["卡间互联", "NVLink", ["NVLink", "PCIe", "RoCE"]],
    net: ["RoCE Gb/s", 400, [200, 400, 800]],
    rent: ["元/卡时", 10, 0, 100000, .01], storage: ["存储元/GB·月", 1, 0, 10000, .01],
    hours: ["运行小时", 720, 1, 87600],
  };
  const defaults = Object.fromEntries(Object.entries(fields).map(([k, v]) => [k, v[1]]));
  const isPD = c => c.mode.includes("PD");
  function validate(c) {
    if (!c || typeof c !== "object" || Object.keys(c).length !== Object.keys(fields).length) return false;
    return Object.entries(fields).every(([key, [, , min, max, step]]) => Array.isArray(min) ? min.includes(c[key]) :
      Number.isFinite(c[key]) && c[key] >= min && c[key] <= max && (step || Number.isInteger(c[key])));
  }
  function constraints(c) {
    if (!validate(c)) return "参数缺失或超出允许范围。";
    const m = models.find(p => p.id === c.model);
    if (m.kv_heads % c.tp || m.q_heads % c.tp) return "此模型要求 TP 整除查询和 KV 头数。";
    if (m.layers % c.pp) return "PP 必须整除层数。";
    if (!m.experts && c.ep !== 1) return "Dense 模型请设 EP = 1。";
    if (m.experts % c.ep) return "EP 必须整除专家数。";
    if (isPD(c) && c.dp <= c.p) return "PD 分离需要至少一个 P 和一个 D 副本。";
    if (c.input * (c.spread ? c.multiple : 1) + c.output > m.max_pos) return "最长请求超出模型上下文，请调低输入或输出。";
    return "";
  }
  function tierPlan(c, tokenBytes, bus, net) {
    // Independent uniformly distributed prefixes. Earlier tiers hold disjoint
    // hot entries, and evict excess entries to the next tier.
    const prefix = Math.floor(c.input * c.prefix / 100 / c.block) * c.block;
    const bytes = prefix * tokenBytes;
    const tiered = c.mode.includes("LMCache") || c.mode.includes("Mooncake");
    const tiers = [["显存", c.reserve, Infinity], ["主存", tiered ? c.ram : 0, bus],
      ["SSD", tiered ? c.ssd : 0, Math.min(bus, 6)], ["远端", tiered ? c.remote : 0, Math.min(bus, net)]];
    let remaining = bytes ? c.pool : 0, hit = 0, load = 0, remoteBytes = 0, hostBytes = 0;
    const rows = tiers.map(([name, gb, rate]) => {
      const count = remaining ? Math.min(remaining, Math.floor(gb * GB / bytes)) : 0;
      remaining -= count;
      const share = c.reuse / 100 * count / c.pool;
      hit += share;
      load += share * transfer(bytes, rate);
      if (name === "远端") remoteBytes += share * bytes;
      if (name !== "显存") hostBytes += share * bytes;
      return { name, count, share };
    });
    return { prefix, hit, load, remoteBytes, hostBytes, rows, remaining };
  }
  function simulate(c) {
    const error = constraints(c);
    if (error) throw new Error(error);
    const m = models.find(p => p.id === c.model);
    const g = devices.find(d => d.id === c.device);
    const group = c.tp * c.pp;
    const cards = group * c.ep * c.dp;
    const pd = isPD(c);
    const d = pd ? c.dp - c.p : c.dp, p = pd ? c.p : c.dp;
    const w = bits[c.weights] / 8, kv = m.math.kv_bytes * bits[c.kv] / 16;
    const net = c.net / 8 * .85, bus = g.pcie * .8;
    const link = { NVLink: 300, PCIe: bus, RoCE: Math.min(net, bus) }[c.fabric];
    const cache = tierPlan(c, kv, bus, net);
    const experts = m.experts ? m.math.ffn * m.layers : 0;
    const weights = (m.math.total - experts + experts / c.ep) * w / group;
    const runtime = LK.model.runtimeBytes;
    const activations = 2 * Math.min(c.input * (c.spread ? c.multiple : 1), 2048) * m.hidden * 2 / c.tp;
    const reserved = c.reserve * GB / group;
    const perRequest = Math.ceil((c.input * (c.spread ? c.multiple : 1) + c.output) / c.block) * c.block * kv / group;
    const available = g.vram * GB - weights - activations - runtime - reserved;
    const maxBatch = Math.max(0, Math.floor(available / perRequest));
    const total = g.vram * GB - available + c.batch * perRequest;
    const fits = maxBatch >= c.batch;
    const mix = c.spread / 100;
    const n = c.input * (1 + mix * (c.multiple - 1));
    const flops = prefill(m, c.input) * (1 - mix) + prefill(m, c.input * c.multiple) * mix -
      cache.hit * prefill(m, cache.prefix);
    // Conservative single microbatch, serialized pipeline stages. EP shards
    // expert capacity, with no claimed speedup from routing.
    const compute = g.bf16 * 1e12 * .5 * c.tp;
    const bandwidth = g.bandwidth * .7 * c.tp;
    function communication(tokens) {
      const message = tokens * m.hidden * 2;
      const tpTraffic = 2 * m.layers * 2 * (c.tp - 1) / c.tp;
      const epTraffic = 2 * m.layers * m.top_k * (c.ep - 1) / c.ep;
      return transfer(message * (tpTraffic + epTraffic + c.pp - 1), link) +
        (4 * m.layers * (c.tp - 1) + 2 * m.layers * (c.ep > 1 ? 1 : 0) + c.pp - 1) * 3e-6;
    }
    const pre = flops / compute;
    const preComm = communication(n - cache.hit * cache.prefix);
    const preTime = pre + preComm + cache.load;
    const moved = pd ? n * kv : 0;
    const pdTime = transfer(moved, Math.min(net, bus));
    const history = n + (c.output - 1) / 2;
    const read = transfer(m.math.active * w + history * kv * c.batch, bandwidth);
    const math = c.batch * (2 * m.math.active + 4 * m.layers * m.q_heads * m.head_dim * history) / compute;
    const decodeComm = communication(c.batch);
    const tpot = Math.max(read, math) + decodeComm;
    const dec = tpot * c.output / c.batch;
    const service = pd ? Math.min(p / preTime, d / dec) : d / (preTime + dec);
    const sharedNet = (moved + cache.remoteBytes) / (net * GB);
    const sharedBus = (moved + cache.hostBytes) / (bus * GB);
    const capacity = fits ? Math.min(service, 1 / sharedNet, 1 / sharedBus) : 0;
    const throughput = Math.min(capacity, c.qps) * c.output;
    const tco = (cards * c.rent + (c.ram + c.ssd + c.remote) * c.storage / 720) * c.hours;
    const costs = { "算力": pre / p + math * c.output / (c.batch * d),
      "显存带宽": read * c.output / (c.batch * d), "卡间通信": preComm / p + decodeComm * c.output / (c.batch * d),
      "缓存加载": cache.load / p, "网络": sharedNet, "PCIe": sharedBus };
    const limit = !fits ? "显存容量" : Object.keys(costs).sort((a, b) => costs[b] - costs[a])[0];
    return { cards, weights, activations, runtime, reserved, kvBytes: c.batch * perRequest, total, maxBatch, fits,
      cache, tpot, ttft: preTime + pdTime + tpot, capacity, throughput, tco, limit,
      cost: throughput ? tco * 1e6 / (c.hours * 3600 * throughput) : null };
  }
  LK.labModel = { models, devices, fields, defaults, constraints, validate, simulate, isPD };
})();
