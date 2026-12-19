#!/usr/bin/env python3
"""Mooncake 账本：KVCache-centric 的 KV 字节、命中率、P:D 配比与 Store 容量。

Run:
    python3 example/mooncake_sim.py

纯标准库、确定性、无 GPU / 无 torch。数字是量级/示例，不是生产 benchmark：

- 锚点 LLM 是 Qwen3-Coder-30B-A3B：48 层、4 个 KV heads、head_dim 128、BF16。
- Kimi 负载取 arXiv 2407.00079 v5（2026-10-08）§4.2 的 trace 统计：平均输入
  8,590 tokens / 平均输出 182 tokens；块大小 512 tokens，命中率取自 v5 Table 1
  （LRU）。FAST'25 camera-ready 的 Table 2 是另一组 workload 统计
  （12,035/343、8,596/182、15,325/149），本章算账统一用 arXiv v5 的 8,590/182。
- 单卡 prefill 8,000 tok/s、decode 2,400 tok/s 是教学假设，用来把 token 账
  换算成 GPU 秒；不是任何 GPU 的实测值。
- 链路 87 GB/s 来自官方 README（4×200 Gbps RoCE、40 GB 数据、TCP 的 2.4×）；
  190 GB/s 来自 8×400 Gbps RoCE；10 GB/s 是保守/拥塞场景的对照。
- 容量一律用十进制 GB / TB（1 GB = 10^9 B），不出现误标的 GiB。
"""

from __future__ import annotations

MODEL = "Qwen3-Coder-30B-A3B"
NUM_LAYERS = 48
KV_HEADS = 4
HEAD_DIM = 128
ELEM_BYTES = 2  # BF16

PROMPT_TOKENS = 8590   # arXiv 2407.00079 v5 §4.2 trace 平均输入
OUTPUT_TOKENS = 182    # arXiv 2407.00079 v5 §4.2 trace 平均输出
PREFILL_TOK_PER_S = 8000   # 每 GPU，教学假设（量级）
DECODE_TOK_PER_S = 2400    # 每 GPU，教学假设（量级）
LINK_GBPS = 87.0           # 官方 README：4×200 Gbps RoCE 实测
LINK_8X400_GBPS = 190.0    # 官方 README：8×400 Gbps RoCE 实测
LINK_SLOW_GBPS = 10.0      # 保守/拥塞对照（量级）
P_GPUS = 10
D_GPUS = 10
BLOCK_TOKENS = 512         # trace 的 hash block 大小（arXiv v5 §4.1）

# arXiv 2407.00079 v5 Table 1（LRU）：global pool 的块数与命中率。
# 50,000 块之后基本持平；v5 正文说 Inf 也是 0.55。
KIMI_CACHE_TABLE = (
    (1_000, 0.34),
    (10_000, 0.46),
    (50_000, 0.55),
    (100_000, 0.55),
)
HIT_RATES = (0.0, 0.30, 0.50, 0.70, 0.90, 0.95)


def kv_bytes_per_token() -> int:
    """K 和 V 各一份：2 (K/V) × layers × kv_heads × head_dim × dtype bytes。"""
    return 2 * NUM_LAYERS * KV_HEADS * HEAD_DIM * ELEM_BYTES


def f_int(n: float) -> str:
    return f"{int(round(n)):,}"


def f_gb(n: float) -> str:
    return f"{n / 1e9:.3f} GB"


def f_mb(n: float) -> str:
    return f"{n / 1e6:.1f} MB"


def f_tb(n: float) -> str:
    return f"{n / 1e12:.2f} TB"


def f_ms(seconds: float) -> str:
    return f"{seconds * 1000:.2f} ms"


def f_ttft(seconds: float) -> str:
    return f"{seconds * 1000:.0f} ms"


def hit_ledger(hit: float, kv: int = kv_bytes_per_token()) -> dict:
    """一个请求在命中率 hit 下的 prefill / 加载 / 传输 / 串行 TTFT 账本。"""
    prompt_kv = PROMPT_TOKENS * kv
    uncached = PROMPT_TOKENS * (1 - hit)
    prefill_s = uncached / PREFILL_TOK_PER_S
    cached_load_s = (hit * prompt_kv) / (LINK_GBPS * 1e9)
    pd_transfer_s = prompt_kv / (LINK_GBPS * 1e9)
    return {
        "hit": hit,
        "uncached": uncached,
        "prefill_s": prefill_s,
        "cached_load_s": cached_load_s,
        "pd_transfer_s": pd_transfer_s,
        "ttft_s": prefill_s + cached_load_s + pd_transfer_s,
    }


def decode_gpu_seconds() -> float:
    return OUTPUT_TOKENS / DECODE_TOK_PER_S


def balance_row(hit: float) -> dict:
    """P:D 平衡比 = 同请求率下 prefill 与 decode 各自需要的 GPU 数之比。"""
    prefill_s = hit_ledger(hit)["prefill_s"]
    decode_s = decode_gpu_seconds()
    p_cap = P_GPUS / prefill_s if prefill_s > 0 else float("inf")
    d_cap = D_GPUS / decode_s
    cap = min(p_cap, d_cap)
    return {
        "hit": hit,
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "ratio": prefill_s / decode_s,
        "p_cap": p_cap,
        "d_cap": d_cap,
        "cap": cap,
        "bound": "prefill" if p_cap <= d_cap else "decode",
    }


def crossover_hit() -> float:
    """10P+10D 下 P:D 利用恰好持平的命中率（同请求率、同配比）。"""
    # (1-h)·prompt/prefill_rate = output/decode_rate  (P == D == 10)
    return 1 - (decode_gpu_seconds() * PREFILL_TOK_PER_S) / PROMPT_TOKENS


def main() -> None:
    kv = kv_bytes_per_token()
    prompt_kv = PROMPT_TOKENS * kv
    output_kv = OUTPUT_TOKENS * kv
    lines: list[str] = []
    add = lines.append

    add("=" * 78)
    add("Mooncake 账本（量级/示例假设；不是生产 benchmark）")
    add("=" * 78)
    add(f"锚点 LLM：{MODEL}（{NUM_LAYERS} 层 × {KV_HEADS} KV heads × {HEAD_DIM} head_dim × BF16）")
    add(f"KV/token：{kv // 1024} KiB（{f_int(kv)} B）")
    add(f"负载（arXiv 2407.00079 v5 §4.2 trace）：平均输入 {f_int(PROMPT_TOKENS)} tokens、输出 {f_int(OUTPUT_TOKENS)} tokens")
    add(f"单请求输入 KV：{f_gb(prompt_kv)}（{f_mb(prompt_kv)}）；输出 KV：{f_mb(output_kv)}；合计 {f_gb(prompt_kv + output_kv)}")
    add("假设：prefill 8,000 tok/s/GPU、decode 2,400 tok/s/GPU、链路 87 GB/s、10P+10D（量级）")
    add("")

    # 1. 命中率 → 重算 vs 缓存加载 vs 串行 TTFT --------------------------------
    add("== 1. 命中率 → prefill 重算、缓存加载与串行 TTFT（KV 池命中前缀） ==")
    add(f"{'hit':>5}  {'uncached':>9}  {'prefill GPU s':>13}  {'cached KV':>10}  {'load':>9}  {'TTFT':>9}")
    for h in HIT_RATES:
        r = hit_ledger(h)
        add(
            f"{h:>5.0%}  {f_int(r['uncached']):>9}  {r['prefill_s']:>12.3f}s  "
            f"{f_mb(h * prompt_kv):>10}  {f_ms(r['cached_load_s']):>9}  {f_ttft(r['ttft_s']):>9}"
        )
    add("说明：TTFT 是串行估算 = 未命中 prefill + 命中 KV 加载 + 整段 prompt KV 传到 decode；")
    add("      layer-wise prefill 可以把传输与计算重叠，真实 TTFT 通常更小。")
    add("      输出 KV 随 decode 逐 token 产生，不进入这里的首 token 传输。")
    add("")

    # 2. P:D 平衡与 10P+10D 吞吐 ------------------------------------------------
    add("== 2. P:D 平衡：同请求率下需要的 P:D 配比，以及 10P+10D 的吞吐上限 ==")
    add(f"{'hit':>5}  {'prefill s':>10}  {'decode s':>9}  {'P:D':>7}  {'P cap':>9}  {'D cap':>9}  {'cap':>9}  bound")
    for h in HIT_RATES:
        b = balance_row(h)
        add(
            f"{h:>5.0%}  {b['prefill_s']:>9.3f}s  {b['decode_s']:>8.3f}s  "
            f"{b['ratio']:>6.2f}:1  {b['p_cap']:>8.1f}  {b['d_cap']:>8.1f}  {b['cap']:>8.1f}  {b['bound']}"
        )
    cross = crossover_hit()
    add(f"10P+10D 的 P:D 利用在命中率约 {cross:.1%} 时持平；低于它 prefill-bound，高于它 decode-bound。")
    add("P:D 配比随命中率变化：命中率越高，prefill 需求越低，配比越向 decode 倾斜。")
    add("")

    # 3. KV 传输 vs 重算，以及 Transfer Engine 的带宽口径 ------------------------
    add("== 3. KV 传输时间 vs 重算时间（整段 prompt KV 从 prefill 到 decode） ==")
    recompute_0 = PROMPT_TOKENS / PREFILL_TOK_PER_S
    recompute_50 = hit_ledger(0.5)["prefill_s"]
    add(f"整段 prompt KV = {f_gb(prompt_kv)}；重算整段（命中率 0%）= {recompute_0:.3f} s；命中 50% 时未命中部分 = {recompute_50:.3f} s")
    for label, bw in (
        ("87 GB/s（4×200 Gbps RoCE，官方 benchmark）", LINK_GBPS),
        ("190 GB/s（8×400 Gbps RoCE，官方 benchmark）", LINK_8X400_GBPS),
        ("10 GB/s（保守/拥塞，量级）", LINK_SLOW_GBPS),
    ):
        t = prompt_kv / (bw * 1e9)
        add(f"  {label:<44} 传整段 {f_ms(t):>9}；vs 重算 0% 命中 {recompute_0 / t:>6.1f}×")
    breakeven = kv / (1 / PREFILL_TOK_PER_S)  # 搬 1 token KV 的时间 = 重算 1 token 的时间
    add(f"回本带宽（每 token，忽略排队/控制开销）：{breakeven / 1e9:.3f} GB/s；高于它，搬 KV 比重算快。")
    add("Transfer Engine 官方口径：40 GB 数据在 87 GB/s 下约 0.46 s、在 190 GB/s 下约 0.21 s（量级换算）；")
    add(f"把它换算到锚点模型：整段 {f_gb(prompt_kv)} 的 KV 约 {f_ms(prompt_kv / (LINK_GBPS * 1e9))} @87 GB/s、"
        f"{f_ms(prompt_kv / (LINK_8X400_GBPS * 1e9))} @190 GB/s。")
    add("")

    # 4. Store 容量与 Kimi 前缀命中率 --------------------------------------------
    add("== 4. Store 容量与 trace 前缀命中率（arXiv v5 Table 1 块数 × 512 tokens/块；按 96 KiB/token 换算） ==")
    tokens_per_tb = 1e12 / kv
    context_128k = 128_000 * kv
    add(f"1 TB KV ≈ {tokens_per_tb / 1e6:.2f}M tokens ≈ {int(1e12 / context_128k)} 个 128k 上下文；"
        f"一个 128k 上下文 = {f_gb(context_128k)}")
    add(f"10 TB KV ≈ {10 * tokens_per_tb / 1e6:.1f}M tokens ≈ {int(10 * 1e12 / context_128k)} 个 128k 上下文")
    add(f"100 TB KV ≈ {100 * tokens_per_tb / 1e9:.2f}B tokens ≈ {int(100 * 1e12 / context_128k):,} 个 128k 上下文")
    add(f"1 TB KV 若全部本来要重算，相当于 {f_int(tokens_per_tb / PREFILL_TOK_PER_S)} GPU 秒（prefill 8,000 tok/s）")
    add(f"{'blocks':>8}  {'tokens':>11}  {'KV @96 KiB/token':>17}  {'LRU hit':>8}")
    for blocks, hit in KIMI_CACHE_TABLE:
        toks = blocks * BLOCK_TOKENS
        size = toks * kv
        add(f"{f_int(blocks):>8}  {f_int(toks):>11}  {f_tb(size) if size >= 1e12 else f_gb(size):>17}  {hit:>7.0%}")
    add("     ∞ 块（不设上限）也是 55%：50,000 块之后基本持平。")
    add("说明：命中率来自 arXiv 2407.00079 v5 Table 1（单全局池、LRU）；trace 是 LLaMA2-70B 级 dummy 模型，")
    add("      这里只是把 trace 的块数按锚点模型 96 KiB/token 换成容量直觉，不是论文原始 KV 字节数。")
    add("")

    # 5. 断言：账本自洽，改数字时先看这里 ----------------------------------------
    add("== 5. 断言 ==")
    checks = [
        ("KV/token = 96 KiB", kv == 96 * 1024),
        ("prompt KV ≈ 0.844 GB", abs(prompt_kv / 1e9 - 0.844) < 0.001),
        ("命中率越高，prefill GPU 秒越少",
         all(hit_ledger(a)["prefill_s"] > hit_ledger(b)["prefill_s"]
             for a, b in zip(HIT_RATES, HIT_RATES[1:]))),
        ("87 GB/s 搬整段 KV 远快于重算（0% 命中）", prompt_kv / (LINK_GBPS * 1e9) < recompute_0 / 10),
        ("10 GB/s 搬整段 KV 仍快于重算（50% 命中）", prompt_kv / (LINK_SLOW_GBPS * 1e9) < recompute_50),
        ("回本带宽约 0.79 GB/s", abs(breakeven / 1e9 - 0.786) < 0.001),
        ("P:D 平衡比随命中率单调下降",
         all(balance_row(a)["ratio"] > balance_row(b)["ratio"]
             for a, b in zip(HIT_RATES, HIT_RATES[1:]))),
        ("低命中 prefill-bound", balance_row(0.0)["bound"] == "prefill"),
        ("95% 命中 decode-bound", balance_row(0.95)["bound"] == "decode"),
        ("10P+10D 交叉点约 92.9%", abs(cross - 0.9294) < 0.001),
        ("1,000 块命中率 34% / 50,000 块 55%（之后持平）",
         KIMI_CACHE_TABLE[0][1] == 0.34 and KIMI_CACHE_TABLE[2][1] == 0.55
         and KIMI_CACHE_TABLE[3][1] == 0.55),
        ("50,000 块 ≈ 2.52 TB 且命中率 55%", abs(50_000 * BLOCK_TOKENS * kv / 1e12 - 2.517) < 0.01),
        ("1 TB ≈ 10.17M tokens", abs(tokens_per_tb / 1e6 - 10.17) < 0.01),
        ("10 TB ≈ 795 个 128k 上下文", abs(10 * 1e12 / context_128k - 795) < 1),
        ("100 TB ≈ 7,947 个 128k 上下文", abs(100 * 1e12 / context_128k - 7947) < 1),
    ]
    for label, ok in checks:
        add(f"  [{'ok' if ok else 'FAIL'}] {label}")
        assert ok, label
    add("")
    add("OK: Mooncake 账本自洽；FAST'25 / arXiv v5 与 2026 实现分开看，所有数字都是量级。")

    out = "\n".join(lines)
    assert "GiB" not in out, "sim stdout 不得出现 GiB"
    assert "GB" in out, "sim stdout 需要十进制 GB"
    print(out)


if __name__ == "__main__":
    main()
