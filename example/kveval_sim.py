#!/usr/bin/env python3
"""KV system evaluation ledger: host memory, PCIe/network, TTFT and tokens/s.

This is a *teaching model* (量级/教学模型), not a benchmark. It answers:
1. If host DRAM is used as a KV cache pool, how does capacity change the
   hit rate, and how do TTFT and output tokens/s move?
2. How much do PCIe (4.0/5.0/6.0 x16) and the RDMA network (200G/400G,
   multi-NIC Transfer Engine) matter on top of that capacity?
3. When does enabling LMCache / Mooncake stop paying off?

Model (all assumed, order-of-magnitude; fixed across both archetypes):
- anchor model: Qwen3-Coder-30B-A3B, KV = 96 KiB/token = 98,304 B
- prompt = 8,590 tokens, output = 182 tokens (arXiv 2407.00079 v5 average)
- synthetic workload: 500 distinct prompts, Zipf s=0.8, 20,000 requests,
  2,000 warm-up requests, LRU, seed 42; a prompt-level hit avoids the whole
  prefill (all prompts have the same length, so prompt-level ~ token-level)
- 8 GPUs; prefill 8,000 tok/s/GPU; decode 2,400 tok/s/GPU
- PCIe per GPU 25 GB/s (PCIe 4.0 x16); Transfer Engine aggregate 87 GB/s
  (4x200GbE RoCE, official README); alternatives in the sensitivity tables
- LMCache archetype: 8 colocated GPUs sharing prefill and decode time,
  no P->D transfer; req/s = min(8/(prefill_s + decode_s), host-load cap)
- Mooncake archetype: P/D split inside those 8 GPUs, best split picked by
  the model (P=1..7), P->D transfer of the full prompt KV over TE. This
  "auto P:D" is a model upper bound: a real scheduler usually keeps a
  static P:D split or rebalances coarsely, not per hit rate.
- TTFT is a serialized estimate: (1-hit)*prefill + hit*load + P->D transfer;
  queueing, lookup, tokenizer, CPU copies and overlap are NOT modeled
- tokens/s is output tokens/s = requests/s * 182; it is an upper bound

Run: python3 example/kveval_sim.py
Pure standard library; deterministic; assertions at the end.
"""

from __future__ import annotations

import math
import random
from collections import OrderedDict

# --------------------------------------------------------------------------- #
# Anchors and default assumptions
# --------------------------------------------------------------------------- #

KV_BYTES = 96 * 1024                 # 98,304 B per token
PROMPT_TOK = 8590
OUTPUT_TOK = 182
PROMPT_BYTES = PROMPT_TOK * KV_BYTES  # 0.844 GB
PROMPTS = 500
ZIPF_S = 0.8
REQUESTS = 20000
WARMUP = 2000
SEED = 42

GPUS = 8
PREFILL_TOK_S = 8000
DECODE_TOK_S = 2400
PCIE_GBPS = 25.0
TE_GBPS = 87.0
HOST_GBS = (0, 32, 64, 128, 200, 300, 400, 500)

# Link options (nominal/effective; GB/s, decimal)
PCIE_OPTIONS = ((25.0, "PCIe 4.0 x16"), (50.0, "PCIe 5.0 x16"), (100.0, "PCIe 6.0 x16"))
TE_OPTIONS = (
    (25.0, "1x200GbE 线速"),
    (50.0, "1x400GbE 线速"),
    (87.0, "4x200GbE RoCE 实测"),
    (190.0, "8x400GbE RoCE 实测"),
)


# --------------------------------------------------------------------------- #
# Synthetic trace + LRU hit curve
# --------------------------------------------------------------------------- #

def build_trace() -> list[int]:
    rng = random.Random(SEED)
    weights = [1.0 / ((i + 1) ** ZIPF_S) for i in range(PROMPTS)]
    return rng.choices(range(PROMPTS), weights=weights, k=REQUESTS)


def capacity_prompts(host_gb: float) -> int:
    """How many whole prompts fit in host_gb (decimal GB)."""
    return min(int(host_gb * 1e9 / PROMPT_BYTES), PROMPTS)


def hit_rate(trace: list[int], host_gb: float) -> float:
    """Steady-state LRU hit rate (warm-up requests excluded)."""
    cap = capacity_prompts(host_gb)
    cache: OrderedDict[int, None] = OrderedDict()
    hits = 0
    total = 0
    for t, pid in enumerate(trace):
        if pid in cache:
            cache.move_to_end(pid)
            if t >= WARMUP:
                hits += 1
        else:
            cache[pid] = None
            if len(cache) > cap:
                cache.popitem(last=False)
        if t >= WARMUP:
            total += 1
    return hits / total


# --------------------------------------------------------------------------- #
# Capacity / latency / throughput model
# --------------------------------------------------------------------------- #

def break_even_gbps(prefill_tok_s: float) -> float:
    """Bandwidth at which loading KV takes as long as recomputing it."""
    return KV_BYTES * prefill_tok_s / 1e9


def lm_metrics(hit: float, prefill: float = PREFILL_TOK_S, pcie: float = PCIE_GBPS) -> dict:
    """LMCache archetype: 8 colocated GPUs sharing prefill and decode time.

    A request consumes prefill_s + decode_s GPU-seconds; host->GPU loading
    goes over PCIe and is treated as a separate cap (optimistic: it may
    overlap with compute, but it can also contend with other PCIe traffic).
    """
    miss_prefill_s = PROMPT_TOK * (1.0 - hit) / prefill
    load_s = hit * PROMPT_BYTES / (pcie * 1e9)
    decode_s = OUTPUT_TOK / DECODE_TOK_S
    shared_gpu_cap = GPUS / (miss_prefill_s + decode_s)
    host_load_cap = GPUS * pcie * 1e9 / (hit * PROMPT_BYTES) if hit > 0 else math.inf
    req_s = min(shared_gpu_cap, host_load_cap)
    if host_load_cap < shared_gpu_cap:
        bottleneck = "host-load"
    else:
        bottleneck = "prefill" if miss_prefill_s >= decode_s else "decode"
    return {
        "hit": hit,
        "miss_prefill_ms": miss_prefill_s * 1000,
        "load_ms": load_s * 1000,
        "xfer_ms": 0.0,
        "ttft_ms": (miss_prefill_s + load_s) * 1000,
        "req_s": req_s,
        "output_tok_s": req_s * OUTPUT_TOK,
        "bottleneck": bottleneck,
        "p": GPUS,
        "d": 0,
        "p_share": None,
    }


def mc_metrics(hit: float, prefill: float = PREFILL_TOK_S, pcie: float = PCIE_GBPS,
               te: float = TE_GBPS) -> dict:
    """Mooncake archetype: P/D split inside 8 GPUs, best split by this model."""
    miss_prefill_s = PROMPT_TOK * (1.0 - hit) / prefill
    load_s = hit * PROMPT_BYTES / (pcie * 1e9)
    xfer_s = PROMPT_BYTES / (te * 1e9)
    best = None
    for p in range(1, GPUS):
        d = GPUS - p
        caps = {
            "prefill": p * prefill / (PROMPT_TOK * (1.0 - hit)) if hit < 1 else math.inf,
            "decode": d * DECODE_TOK_S / OUTPUT_TOK,
            "host-load": p * pcie * 1e9 / (hit * PROMPT_BYTES) if hit > 0 else math.inf,
            "pd-transfer": te * 1e9 / PROMPT_BYTES,
        }
        req_s = min(caps.values())
        non_te = min(caps["prefill"], caps["decode"], caps["host-load"])
        # Tie-break: when the network (or another shared cap) is the binding
        # limit for several splits, pick the split with the most non-network
        # headroom so the P:D ratio stays meaningful.
        better = (
            best is None
            or req_s > best["req_s"] + 1e-9
            or (abs(req_s - best["req_s"]) <= 1e-9 and non_te > best["non_te"] + 1e-9)
        )
        if better:
            best = {
                "p": p,
                "d": d,
                "req_s": req_s,
                "bottleneck": min(caps, key=caps.get),
                "non_te": non_te,
            }
    assert best is not None
    return {
        "hit": hit,
        "miss_prefill_ms": miss_prefill_s * 1000,
        "load_ms": load_s * 1000,
        "xfer_ms": xfer_s * 1000,
        "ttft_ms": (miss_prefill_s + load_s + xfer_s) * 1000,
        "req_s": best["req_s"],
        "output_tok_s": best["req_s"] * OUTPUT_TOK,
        "bottleneck": best["bottleneck"],
        "p": best["p"],
        "d": best["d"],
        "p_share": best["p"] / GPUS,
    }


def mc_fixed_metrics(hit: float, p: int, d: int, prefill: float = PREFILL_TOK_S,
                     pcie: float = PCIE_GBPS, te: float = TE_GBPS) -> dict:
    """Mooncake with a fixed P:D split (for the fixed-4:4 comparison)."""
    caps = {
        "prefill": p * prefill / (PROMPT_TOK * (1.0 - hit)) if hit < 1 else math.inf,
        "decode": d * DECODE_TOK_S / OUTPUT_TOK,
        "host-load": p * pcie * 1e9 / (hit * PROMPT_BYTES) if hit > 0 else math.inf,
        "pd-transfer": te * 1e9 / PROMPT_BYTES,
    }
    req_s = min(caps.values())
    return {"req_s": req_s, "output_tok_s": req_s * OUTPUT_TOK,
            "bottleneck": min(caps, key=caps.get), "p": p, "d": d}


def network_need_gbps(qps: float, prompt_tokens: int = PROMPT_TOK) -> float:
    """P->D (or remote-cache) bytes/s for every request's full prompt KV."""
    return qps * prompt_tokens * KV_BYTES / 1e9


def min_link_gbps(need: float) -> str:
    """Smallest listed link that covers need without headroom (line rate)."""
    for gbps, label in (
        (25.0, "1x200G"),
        (50.0, "1x400G"),
        (87.0, "4x200G TE"),
        (190.0, "8x400G TE"),
    ):
        if need <= gbps:
            return label
    return ">8x400G (more NICs/nodes)"


# --------------------------------------------------------------------------- #
# Reporting helpers
# --------------------------------------------------------------------------- #

def fmt_ttft(ms: float) -> str:
    return f"{ms:7.1f}"


def fmt_req(req: float) -> str:
    return f"{req:6.2f}"


def fmt_tok(tok: float) -> str:
    return f"{tok:7.0f}"


def fmt_gbps(x: float) -> str:
    return f"{x:5.1f}"


def main() -> None:
    print("KV system evaluation ledger (量级/教学模型，非 benchmark)")
    print("锚点: Qwen3-Coder-30B-A3B, KV=96 KiB/token; prompt=8,590 / output=182 tokens; "
          f"{GPUS} GPU; prefill={PREFILL_TOK_S}/s/GPU, decode={DECODE_TOK_S}/s/GPU")
    print(f"默认链路: PCIe={PCIE_GBPS:.0f} GB/s/GPU (PCIe 4.0 x16), "
          f"Transfer Engine={TE_GBPS:.0f} GB/s (4x200GbE RoCE 实测); "
          "host DRAM 通道 ~400 GB/s 仅作容量侧注记")
    print(f"合成 trace: {PROMPTS} 个 prompt × {PROMPT_TOK} token, Zipf s={ZIPF_S}, "
          f"{REQUESTS} 请求 (前 {WARMUP} 预热), LRU, seed={SEED}")
    print(f"工作集 = {PROMPTS} × {PROMPT_BYTES / 1e9:.3f} GB = "
          f"{PROMPTS * PROMPT_BYTES / 1e9:.1f} GB; 单个 prompt KV = "
          f"{PROMPT_BYTES / 1e9:.3f} GB")

    trace = build_trace()

    # ---- 1. capacity -> hit rate ---------------------------------------- #
    print("\n[1] host memory 容量 → 可缓存 prompt 数 → 命中率（合成 trace，LRU）")
    print(f"{'host GB':>8}{'cap prompts':>13}{'容量占比':>9}{'命中率':>8}")
    hits: dict[int, float] = {}
    caps: dict[int, int] = {}
    for host in HOST_GBS:
        hits[host] = hit_rate(trace, host)
        caps[host] = capacity_prompts(host)
        print(f"{host:>8}{caps[host]:>13}{caps[host] / PROMPTS * 100:>8.1f}%{hits[host] * 100:>7.1f}%")
    print("说明: 容量占比 = 能放下的 prompt 数 / 500；命中率是该缓存下的稳态请求命中率。"
          f"H=400 GB 时容量占比 {caps[400] / PROMPTS * 100:.1f}%、命中率 {hits[400] * 100:.1f}%；"
          f"H=500 GB 时容量占比 100%、命中率 {hits[500] * 100:.1f}%（少量冷 prompt 仍错过）。")
    print("      H=400→500 多花 100 GB 只把命中率从 "
          f"{hits[400] * 100:.1f}% 提到 {hits[500] * 100:.1f}%：容量边际收益递减；命中率还受工作集/策略/预热影响。")

    # ---- 2. host-memory sweep ------------------------------------------- #
    print("\n[2] host memory 扫表（base: prefill 8,000 tok/s/GPU, decode 2,400, "
          "PCIe 25 GB/s/GPU, TE 87 GB/s；LMCache 同置=共享 GPU；Mooncake=自动 P:D 模型上界）")
    print(f"{'host GB':>7}{'hit':>7} | {'LM TTFT':>8}{'LM req/s':>10}{'LM tok/s':>10}{'LM 瓶颈':>10} | "
          f"{'MC TTFT':>8}{'MC req/s':>10}{'MC tok/s':>10}{'MC P:D':>7}{'MC 瓶颈':>13}")
    lm_rows: dict[int, dict] = {}
    mc_rows: dict[int, dict] = {}
    for host in HOST_GBS:
        lm = lm_metrics(hits[host])
        mc = mc_metrics(hits[host])
        lm_rows[host] = lm
        mc_rows[host] = mc
        print(f"{host:>7}{hits[host] * 100:>6.1f}% | {fmt_ttft(lm['ttft_ms'])}{fmt_req(lm['req_s']):>10}"
              f"{fmt_tok(lm['output_tok_s']):>10}{lm['bottleneck']:>10} | "
              f"{fmt_ttft(mc['ttft_ms'])}{fmt_req(mc['req_s']):>10}{fmt_tok(mc['output_tok_s']):>10}"
              f"{str(mc['p']) + ':' + str(mc['d']):>7}{mc['bottleneck']:>13}")
    print("TTFT 是串行估算（未命中 prefill + 命中 host→GPU 加载 + Mooncake 的 P→D 交接），"
          "不含排队/查表/重叠；tokens/s 是输出 token 聚合上限。")
    print("口径: LMCache 同置 8 卡共享 GPU，req/s = min(8/(prefill_s+decode_s), host-load 上限)，"
          "prefill 与 decode 时间相加（保守）；Mooncake 的自动 P:D 是模型上界——假设可按命中率瞬时重分 P/D、"
          "无迁移/预热/排队成本；真实调度器通常部署期固定 P:D 或粗粒度切换，实际值更低。")

    # ---- 3. bandwidth sensitivity --------------------------------------- #
    print("\n[3a] prefill 速度敏感性 @ host=200 GB（PCIe 25, TE 87）")
    print(f"{'prefill':>8} | {'LM TTFT':>8}{'LM req/s':>10}{'LM tok/s':>10}{'LM 瓶颈':>10} | "
          f"{'MC TTFT':>8}{'MC req/s':>10}{'MC tok/s':>10}{'MC P:D':>7}{'MC 瓶颈':>13}")
    for pf in (8000, 30000, 60000):
        lm = lm_metrics(hits[200], prefill=pf)
        mc = mc_metrics(hits[200], prefill=pf)
        print(f"{pf:>8} | {fmt_ttft(lm['ttft_ms'])}{fmt_req(lm['req_s']):>10}{fmt_tok(lm['output_tok_s']):>10}"
              f"{lm['bottleneck']:>10} | {fmt_ttft(mc['ttft_ms'])}{fmt_req(mc['req_s']):>10}"
              f"{fmt_tok(mc['output_tok_s']):>10}{str(mc['p']) + ':' + str(mc['d']):>7}{mc['bottleneck']:>13}")

    print("\n[3b] PCIe 代际敏感性 @ host=400 GB（每 GPU 有效带宽；TE 87）")
    print(f"{'PCIe':>20} | {'LM TTFT':>8}{'LM req/s':>10}{'LM tok/s':>10}{'LM 瓶颈':>10} | "
          f"{'MC TTFT':>8}{'MC req/s':>10}{'MC tok/s':>10}{'MC P:D':>7}{'MC 瓶颈':>13}")
    for pcie, label in PCIE_OPTIONS:
        lm = lm_metrics(hits[400], pcie=pcie)
        mc = mc_metrics(hits[400], pcie=pcie)
        print(f"{label + ' ' + fmt_gbps(pcie):>20} | {fmt_ttft(lm['ttft_ms'])}{fmt_req(lm['req_s']):>10}"
              f"{fmt_tok(lm['output_tok_s']):>10}{lm['bottleneck']:>10} | {fmt_ttft(mc['ttft_ms'])}"
              f"{fmt_req(mc['req_s']):>10}{fmt_tok(mc['output_tok_s']):>10}"
              f"{str(mc['p']) + ':' + str(mc['d']):>7}{mc['bottleneck']:>13}")

    print("\n[3c] 网络/Transfer Engine 敏感性 @ host=400 GB（Mooncake；PCIe 25；LM 同置无网络交接）")
    print(f"{'TE':>26} | {'MC TTFT':>8}{'MC req/s':>10}{'MC tok/s':>10}{'MC P:D':>7}{'MC 瓶颈':>13}")
    for te, label in TE_OPTIONS:
        mc = mc_metrics(hits[400], te=te)
        print(f"{label + ' ' + fmt_gbps(te):>26} | {fmt_ttft(mc['ttft_ms'])}{fmt_req(mc['req_s']):>10}"
              f"{fmt_tok(mc['output_tok_s']):>10}{str(mc['p']) + ':' + str(mc['d']):>7}{mc['bottleneck']:>13}")

    print("\n[3d] 固定 4P+4D vs 模型自动选 P:D（base 链路；host=200/400）")
    for host in (200, 400):
        auto = mc_rows[host]
        fixed = mc_fixed_metrics(hits[host], 4, 4)
        print(f"host={host:3d} GB hit={hits[host] * 100:4.1f}%: 固定 4:4 → {fmt_req(fixed['req_s'])} req/s, "
              f"{fmt_tok(fixed['output_tok_s'])} tok/s ({fixed['bottleneck']}); "
              f"自动 {auto['p']}:{auto['d']} → {fmt_req(auto['req_s'])} req/s, "
              f"{fmt_tok(auto['output_tok_s'])} tok/s ({auto['bottleneck']})")

    # ---- 4. break-even, link times, network budget ---------------------- #
    print("\n[4a] 单请求回本带宽 = KV/token × prefill 速度")
    for pf in (8000, 30000, 60000):
        print(f"prefill {pf:>5} tok/s/GPU → 回本带宽 {break_even_gbps(pf):.2f} GB/s")
    links = (
        (1.0, "慢速远端/对象存储 1 GB/s"),
        (7.0, "本地 NVMe 7 GB/s"),
        (25.0, "1x200GbE 线速 / PCIe 4.0 x16 25 GB/s"),
        (50.0, "1x400GbE 线速 / PCIe 5.0 x16 50 GB/s"),
        (87.0, "4x200GbE TE 87 GB/s"),
        (100.0, "PCIe 6.0 x16 100 GB/s"),
        (190.0, "8x400GbE TE 190 GB/s"),
    )
    print(f"{'link/路径':<44}{'BW':>7}{'8K prefill':>12}{'60K prefill':>13}")
    for gbps, label in links:
        print(f"{label:<44}{fmt_gbps(gbps):>7}{'合适' if gbps >= break_even_gbps(8000) else '不划算':>12}"
              f"{'合适' if gbps >= break_even_gbps(60000) else '不划算':>13}")
    print("说明: 高于回本带宽只是『单次加载比重算快』的必要条件；系统是否有收益还要看命中率、"
          "GPU/网络/内存成本与 SLO。")

    print("\n[4b] prompt 越长，KV 字节与加载时间越大（1024 进制 token → 十进制 GB）")
    print(f"{'prompt':>7}{'KV GB':>9}{'load@25':>10}{'load@50':>10}{'load@100':>11}"
          f"{'prefill@8K':>11}{'prefill@30K':>12}{'prefill@60K':>12}")
    for pt in (8192, 32768, 131072):
        kv = pt * KV_BYTES
        vals = [kv / (g * 1e9) * 1000 for g in (25.0, 50.0, 100.0)]
        pfs = [pt / pf * 1000 for pf in (8000, 30000, 60000)]
        print(f"{pt:>7}{kv / 1e9:>8.2f} GB" + "".join(f"{v:>10.1f}" for v in vals)
              + "".join(f"{v:>11.1f}" for v in pfs))
    print("  (表头 load@X 与 prefill@Y 的单位均为 ms；prompt=32K/128K 的 KV 账见 LMCache 章：3.22/12.88 GB)")

    print("\n[4c] 网络带宽预算：每请求都要把 prompt KV 从 P 送到 D（或从远端 L2 读回），"
          "按 QPS × KV 字节/请求估算（25/50 为线速，87/190 为 TE 实测；未计冗余与其他流量）")
    print(f"{'prompt':>7}{'qps':>6}{'need GB/s':>11}{'最小链路(线速/实测)':>20}  备注")
    for pt in (8192, 32768):
        for qps in (10, 50, 100):
            need = network_need_gbps(qps, pt)
            print(f"{pt:>7}{qps:>6}{need:>11.1f}{min_link_gbps(need):>18}  "
                  f"{'超出 8x400G TE 实测 190 GB/s' if need > 190 else ''}")
    print("  建议: 先按 QPS×KV 字节估 B_need，再留 1.5–2× 余量，覆盖拥塞、重传、ECN/PFC 调参后的有效吞吐、NCCL/EP 等其他流量与峰值；"
          "200G(25 GB/s) 是低/中 QPS 的起点，400G(50 GB/s) 或多 NIC 用于高 QPS/长上下文。")

    # ---- 5. assertions --------------------------------------------------- #
    print("\n[5] 断言")
    for a, b in zip(HOST_GBS, HOST_GBS[1:]):
        assert hits[b] >= hits[a] - 1e-12, "命中率应随 host memory 单调不降"
        assert caps[b] >= caps[a], "容量应随 host memory 单调不降"
    assert hits[0] == 0.0 and caps[0] == 0
    assert hits[400] > 0.95 and hits[500] > hits[400]
    assert capacity_prompts(400) == 473 and PROMPTS * PROMPT_BYTES / 1e9 == 422.21568
    assert abs(PROMPT_BYTES / 1e9 - 0.84443136) < 1e-9
    print(f"  [ok] 工作集 {PROMPTS * PROMPT_BYTES / 1e9:.1f} GB；H=400 容纳 {caps[400]} 个 prompt；"
          f"命中率 {hits[400] * 100:.1f}%")
    for host in (0, 32, 64, 128, 200, 300, 400):
        assert lm_rows[host]["ttft_ms"] > lm_rows[HOST_GBS[HOST_GBS.index(host) + 1]]["ttft_ms"], \
            "host memory 增加应降低 LMCache TTFT（在本模型假设内）"
        assert mc_rows[host]["ttft_ms"] > mc_rows[HOST_GBS[HOST_GBS.index(host) + 1]]["ttft_ms"], \
            "host memory 增加应降低 Mooncake TTFT（在本模型假设内）"
    for host in (0, 32, 64, 128, 200, 300):
        assert lm_rows[HOST_GBS[HOST_GBS.index(host) + 1]]["output_tok_s"] >= lm_rows[host]["output_tok_s"] - 1e-9
        assert mc_rows[HOST_GBS[HOST_GBS.index(host) + 1]]["output_tok_s"] >= mc_rows[host]["output_tok_s"] - 1e-9
    print("  [ok] host memory ↑ → 命中率 ↑、TTFT ↓、tokens/s 不降（本模型内）")
    assert lm_rows[0]["bottleneck"] == "prefill" and lm_rows[400]["bottleneck"] == "decode"
    assert mc_rows[0]["p"] == 7 and mc_rows[400]["p"] == 3, "P:D 应随命中率提高向 D 倾斜"
    print(f"  [ok] 瓶颈从 prefill 移到 decode；Mooncake 自动 P:D 从 "
          f"{mc_rows[0]['p']}:{mc_rows[0]['d']} → {mc_rows[400]['p']}:{mc_rows[400]['d']}")
    fixed200 = mc_fixed_metrics(hits[200], 4, 4)
    assert fixed200["req_s"] < mc_rows[200]["req_s"], "固定 4:4 应不如按命中率自动重配 P:D"
    fixed400 = mc_fixed_metrics(hits[400], 4, 4)
    assert fixed400["req_s"] < mc_rows[400]["req_s"]
    print("  [ok] 固定 4P+4D 不如自动重配 P:D")
    assert break_even_gbps(8000) < 1.0 and 5.8 < break_even_gbps(60000) < 6.0
    assert mc_metrics(hits[400], te=25.0)["bottleneck"] == "pd-transfer"
    assert abs(mc_metrics(hits[400], te=25.0)["req_s"] - 25e9 / PROMPT_BYTES) < 1e-9
    assert mc_metrics(hits[400], te=87.0)["bottleneck"] != "pd-transfer"
    print("  [ok] 回本带宽 8K≈0.79 GB/s、60K≈5.90 GB/s；TE 25 GB/s 时 P→D 传输成为吞吐瓶颈")
    assert lm_metrics(hits[400], pcie=25.0)["ttft_ms"] > lm_metrics(hits[400], pcie=50.0)["ttft_ms"] \
        > lm_metrics(hits[400], pcie=100.0)["ttft_ms"]
    assert abs(lm_metrics(hits[400], pcie=25.0)["output_tok_s"] - lm_metrics(hits[400], pcie=50.0)["output_tok_s"]) < 1e-6
    print("  [ok] PCIe 25→50→100 GB/s 降低 TTFT；但 H=400 时输出 tokens/s 已由共享 GPU 的 decode 侧限制，"
          "PCIe 6.0 主要改善 TTFT/余量而不是再抬高 tokens/s")
    assert network_need_gbps(10, 8192) < 25.0 < network_need_gbps(100, 8192)
    assert network_need_gbps(50, 32768) > 87.0
    print("  [ok] 网络预算：8K(8,192)@50qps≈40.3 GB/s、32K@50qps≈161.1 GB/s（线速/实测下限）")

    print("\nOK: host memory / PCIe / network / TTFT / tokens/s / break-even 的账本自洽。")
    print("注意: 这是合成 trace + 固定假设的教学模型；真实评估请用目标 trace 与目标硬件实测"
          "（vLLM/SGLang bench、LMCache bench、Mooncake Store/TE 指标），并报告命中率、P50/P99、"
          "SLO 达标率与成本。")


if __name__ == "__main__":
    main()
