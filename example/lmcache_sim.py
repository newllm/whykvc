#!/usr/bin/env python3
"""LMCache ledger: KV bytes, tier bandwidth vs prefill recompute, reusable-hit
savings, hit rate -> TTFT, and storage capacity/cost.

Run:
    python3 example/lmcache_sim.py

Pure standard library: no GPU, no network, no torch. Every number is order of
magnitude (量级/示例) and is computed below, then checked by the assertions at
the end. Capacity is shown in decimal GB; KV per token is shown in KiB.

Anchor: Qwen3-Coder-30B-A3B — 96 KiB KV per token, 3.35B active params,
400 TFLOP/s effective prefill on an H100-class GPU (990 TFLOP/s BF16 peak,
so ~40% MFU; 量级). Prefill cost per token = 2 × active params = 6.7 GFLOP.

L1 -> GPU path: the MP docs say STORE/RETRIEVE move KV over CUDA IPC
(PCIe/NVLink), NOT at DRAM channel speed. The ~400 GB/s 8-channel host DRAM
ceiling is only a reference; the tier table charges L1 -> GPU at PCIe 4.0 x16
(~25 GB/s) and PCIe 5.0 x16 (~50 GB/s). Capacity is decimal GB; KV per token
is KiB.
"""

from __future__ import annotations

KIB = 1024
KV_PER_TOKEN = 96 * KIB                    # 98,304 B, Qwen3-Coder-30B-A3B anchor
ACTIVE_PARAMS = 3.35e9
ACTIVE_FLOPS_PER_TOKEN = 2 * ACTIVE_PARAMS  # 6.7 GFLOP/token (量级, 忽略非 matmul)
PREFILL_TFLOPS = 400.0                     # effective, H100-class (量级)
PREFILL_TOK_S = PREFILL_TFLOPS * 1e12 / ACTIVE_FLOPS_PER_TOKEN

PROMPTS = (4096, 16384, 32768, 65536, 131072)
HIT = 0.70
RDMA_GBPS = 25.0                           # 200GbE line rate (量级)
L1_GB = 400.0                              # host DRAM pool, capacity only (量级)
L1_DRAM_GBPS = 400.0                       # 8-channel DRAM read ceiling, NOT the L1->GPU path
NVME_GB = 1000.0                           # 1 TB local NVMe
SLOW_REMOTE_GBPS = 1.0                     # congested/object-store-ish link (量级)

# Load paths back to the GPU (name, bandwidth GB/s; 量级).
# L1 -> GPU goes over CUDA IPC (PCIe/NVLink), so it is charged at PCIe speed;
# the 400 GB/s DRAM ceiling is printed as a note only.
TIERS = (
    ("L1→GPU PCIe 4.0 x16", 25.0),
    ("L1→GPU PCIe 5.0 x16", 50.0),
    ("L2 本地 NVMe", 7.0),
    ("L2 远端 100GbE", 12.5),
    ("L2 远端 200GbE", 25.0),
    ("L2 远端 400GbE", 50.0),
    ("NVLink (GPU 间)", 900.0),
)

# 7B dense reference for the break-even-bandwidth contrast (量级)
DENSE7B_KV_PER_TOKEN = 56 * KIB
DENSE7B_FLOPS_PER_TOKEN = 14e9
DENSE7B_TOK_S = PREFILL_TFLOPS * 1e12 / DENSE7B_FLOPS_PER_TOKEN

KIB_PER_GB = 1e9 / KIB


# --------------------------------------------------------------------------- #
# ledger helpers
# --------------------------------------------------------------------------- #

def kv_bytes(tokens: float, per_token: int = KV_PER_TOKEN) -> float:
    return tokens * per_token


def gb(num_bytes: float) -> float:
    return num_bytes / 1e9


def recompute_ms(tokens: float, tok_s: float = PREFILL_TOK_S) -> float:
    return tokens / tok_s * 1e3


def transfer_ms(tokens: float, gbps: float, per_token: int = KV_PER_TOKEN) -> float:
    return kv_bytes(tokens, per_token) / (gbps * 1e9) * 1e3


def break_even_gbps(tok_s: float = PREFILL_TOK_S, per_token: int = KV_PER_TOKEN) -> float:
    """Bandwidth at which loading KV takes the same time as recomputing it."""
    return per_token * tok_s / 1e9


def reuse_row(prompt: int, hit: float = HIT, gbps: float = RDMA_GBPS) -> dict:
    """Serial reuse: hit tokens are loaded from L2 instead of recomputed."""
    reuse = prompt * hit
    rec = recompute_ms(reuse)
    xfer = transfer_ms(reuse, gbps)
    return {
        "prompt": prompt,
        "reuse": reuse,
        "kv_gb": gb(kv_bytes(reuse)),
        "recompute_ms": rec,
        "transfer_ms": xfer,
        "saving_ms": rec - xfer,
    }


def ttft_ms(prompt: int, hit: float, gbps: float, tok_s: float = PREFILL_TOK_S) -> float:
    """Serial TTFT: recompute the missing tokens + load the hit tokens."""
    reuse = prompt * hit
    return recompute_ms(prompt - reuse, tok_s) + transfer_ms(reuse, gbps)


def capacity_rows(capacity_gb: float, ctx: int = 32768) -> tuple[float, float]:
    tokens = capacity_gb * 1e9 / KV_PER_TOKEN
    return tokens, tokens / ctx


# --------------------------------------------------------------------------- #
# precomputed cases
# --------------------------------------------------------------------------- #

KV_ROWS = [{"tokens": n, "gb": gb(kv_bytes(n))} for n in PROMPTS]
L1_TOKENS, L1_CTX32K = capacity_rows(L1_GB)
NVME_TOKENS, NVME_CTX32K = capacity_rows(NVME_GB)
FULL_32K_GB = gb(kv_bytes(32768))
FULL_32K_RECOMPUTE_MS = recompute_ms(32768)
TIER_ROWS = [
    {
        "name": name,
        "gbps": bw,
        "per_token_us": KV_PER_TOKEN / (bw * 1e9) * 1e6,
        "load32k_ms": transfer_ms(32768, bw),
    }
    for name, bw in TIERS
]
BE_GBPS = break_even_gbps()
BE_GBPS_30K = break_even_gbps(30000.0)
DENSE7B_BE = break_even_gbps(DENSE7B_TOK_S, DENSE7B_KV_PER_TOKEN)
SLOW_LOAD_32K_MS = transfer_ms(32768, SLOW_REMOTE_GBPS)
REUSE_ROWS = [reuse_row(n) for n in PROMPTS]
HITS = (0.0, 0.25, 0.50, 0.75, 1.0)
HIT_ROWS = [
    {
        "hit": h,
        "reuse": 32768 * h,
        "kv_gb": gb(kv_bytes(32768 * h)),
        "saving_ms": recompute_ms(32768 * h),
        "transfer_ms": transfer_ms(32768 * h, RDMA_GBPS),
        "ttft_ms": ttft_ms(32768, h, RDMA_GBPS),
    }
    for h in HITS
]
TTFT_AT_70 = ttft_ms(32768, HIT, RDMA_GBPS)
CAP_16K_TB = 10000 * kv_bytes(16384) / 1e12
CAP_16K_L1_PCT = L1_GB * 1e9 / (10000 * kv_bytes(16384)) * 100
CAP_16K_1TB_PCT = NVME_GB * 1e9 / (10000 * kv_bytes(16384)) * 100
CAP_16K_8TB_PCT = 8000 * 1e9 / (10000 * kv_bytes(16384)) * 100
HOLDS_16K_L1 = L1_GB * 1e9 / kv_bytes(16384)
HOLDS_16K_1TB = NVME_GB * 1e9 / kv_bytes(16384)
HUNRED_M_TOKENS = 1e8
HUNRED_M_TB = kv_bytes(HUNRED_M_TOKENS) / 1e12
HUNRED_M_TRANSFER_S = kv_bytes(HUNRED_M_TOKENS) / (RDMA_GBPS * 1e9)
HUNRED_M_GPU_S = HUNRED_M_TOKENS / PREFILL_TOK_S


def build_output() -> list[str]:
    out: list[str] = []
    out.append(
        "LMCache KV ledger (量级/示例；锚点 Qwen3-Coder-30B-A3B: 96 KiB/token, "
        f"3.35B 激活参数, {PREFILL_TFLOPS:.0f} TFLOP/s 有效 prefill → "
        f"{PREFILL_TOK_S / 1e3:.1f}K tok/s)"
    )

    # ---- 1. KV bytes ---------------------------------------------------- #
    out.append("\n[1] KV 账本：96 KiB/token 在长上下文里意味着什么")
    out.append(f"  {'prompt':>7} {'KV':>10}")
    for r in KV_ROWS:
        out.append(f"  {fmt_tokens(r['tokens']):>7} {r['gb']:>8.2f} GB")
    out.append(
        f"  400 GB L1 ≈ {L1_TOKENS / 1e6:.2f}M tokens ≈ {L1_CTX32K:.0f} 个 32K 上下文；"
        f"1 TB NVMe ≈ {NVME_TOKENS / 1e6:.2f}M tokens ≈ {NVME_CTX32K:.0f} 个 32K 上下文。"
    )

    # ---- 2. load path time vs recompute --------------------------------- #
    out.append("\n[2] 加载路径：把 32K 上下文的 KV 搬回 GPU vs 重算")
    out.append(f"  {'path':<22}{'BW GB/s':>9}{'us/token':>10}{'32K load':>12}")
    for r in TIER_ROWS:
        out.append(
            f"  {r['name']:<22}{r['gbps']:>9.1f}{r['per_token_us']:>10.2f}"
            f"{r['load32k_ms']:>10.1f} ms"
        )
    out.append(f"  {'重算 (prefill)':<22}{'—':>9}{'—':>10}{FULL_32K_RECOMPUTE_MS:>10.1f} ms")
    out.append(
        f"  32K KV = {FULL_32K_GB:.2f} GB；重算按 {PREFILL_TFLOPS:.0f} TFLOP/s、"
        f"6.7 GFLOP/token 估。"
    )
    out.append(
        f"  注：L1 主机 DRAM 读上限 ~{L1_DRAM_GBPS:.0f} GB/s 只是内存通道上限，不是加载路径；"
        "MP 的 STORE/RETRIEVE 走 CUDA IPC（PCIe/NVLink），"
        "所以 L1→GPU 按 PCIe 4.0 x16 ~25 GB/s / PCIe 5.0 x16 ~50 GB/s 记（量级）。"
    )

    # ---- 3. break-even bandwidth ---------------------------------------- #
    out.append("\n[3] 回本带宽：加载 KV 的时间 = 重算的时间")
    out.append(
        f"  break-even BW = KV/token × prefill tok/s = 96 KiB × {PREFILL_TOK_S / 1e3:.1f}K "
        f"= {BE_GBPS:.2f} GB/s"
    )
    out.append(
        f"  prefill 15K/30K/60K tok/s → {break_even_gbps(15000.0):.2f}/"
        f"{BE_GBPS_30K:.2f}/{BE_GBPS:.2f} GB/s；高于它传 KV 更快，低于它重算更快。"
    )
    out.append(
        f"  7B dense（56 KiB/token, 14 GFLOP/token）在同 {PREFILL_TFLOPS:.0f} TFLOP/s 下 ≈ "
        f"{DENSE7B_BE:.2f} GB/s——KV 小的模型更依赖便宜的带宽。"
    )
    out.append(
        f"  慢速远端 {SLOW_REMOTE_GBPS:.0f} GB/s：加载 32K 要 {SLOW_LOAD_32K_MS / 1e3:.2f} s，"
        f"重算只要 {FULL_32K_RECOMPUTE_MS / 1e3:.2f} s → 不划算。"
    )

    # ---- 4. reuse savings 4K-128K --------------------------------------- #
    out.append(
        f"\n[4] 复用收益：命中率 {HIT * 100:.0f}%、200GbE RDMA {RDMA_GBPS:.0f} GB/s（串行，未计重叠）"
    )
    out.append(
        f"  {'prompt':>7}{'reuse KV':>11}{'重算 ms':>10}{'传输 ms':>10}{'净省 ms':>10}"
    )
    for r in REUSE_ROWS:
        out.append(
            f"  {fmt_tokens(r['prompt']):>7}{r['kv_gb']:>8.2f} GB{r['recompute_ms']:>10.1f}"
            f"{r['transfer_ms']:>10.1f}{r['saving_ms']:>10.1f}"
        )

    # ---- 5. hit rate -> TTFT -------------------------------------------- #
    out.append(
        "\n[5] 命中率 → TTFT（32K prompt；TTFT = 未命中重算 + 命中传输，串行）"
    )
    out.append(
        f"  {'hit':>5}{'reuse tok':>11}{'KV GB':>9}{'省重算 ms':>11}{'传输 ms':>10}{'TTFT ms':>10}"
    )
    for r in HIT_ROWS:
        out.append(
            f"  {r['hit'] * 100:>4.0f}%{r['reuse']:>10.0f}{r['kv_gb']:>9.2f}"
            f"{r['saving_ms']:>11.1f}{r['transfer_ms']:>10.1f}{r['ttft_ms']:>10.1f}"
        )
    out.append(
        f"  → 命中率 70% 时 TTFT ≈ {TTFT_AT_70:.1f} ms，全重算 {FULL_32K_RECOMPUTE_MS:.1f} ms，"
        f"低约 {(1 - TTFT_AT_70 / FULL_32K_RECOMPUTE_MS) * 100:.0f}%。"
    )

    # ---- 6. capacity and cost ------------------------------------------- #
    out.append("\n[6] 容量与成本：存得下 vs 值得存")
    out.append(
        f"  1 万条 16K 上下文（不重复）= {CAP_16K_TB:.1f} TB KV；400 GB L1 放得下 "
        f"{CAP_16K_L1_PCT:.1f}%（约 {HOLDS_16K_L1:.0f} 条），1 TB NVMe 放 "
        f"{CAP_16K_1TB_PCT:.1f}%（约 {HOLDS_16K_1TB:.0f} 条），8 TB NVMe 放 {CAP_16K_8TB_PCT:.1f}%。"
    )
    out.append(
        f"  1 亿 token 的 KV = {HUNRED_M_TB:.2f} TB；按 {RDMA_GBPS:.0f} GB/s 搬运 "
        f"{HUNRED_M_TRANSFER_S:.0f} s，重算要 {HUNRED_M_GPU_S:.0f} GPU·s（约 "
        f"{HUNRED_M_GPU_S / 60:.0f} GPU·min）。"
    )
    out.append(
        "  成本量级（2026，示意）：主机 DRAM 几美元/GB，NVMe 约 0.05–0.1 美元/GB，"
        "对象存储约 0.02 美元/GB·月；HBM 最贵也最稀缺。"
    )
    out.append(
        "  缓存不是越多越好：L1 占的是主机内存，L2 占的是盘/网络，命中率不够时它们都是成本。"
    )

    out.append("\n[7] 一句话")
    out.append(
        "  复用省的是 prefill，成本是查表 + 搬运 + 存储；回本带宽（约 6 GB/s 量级）"
        "是判断一层存储值不值得读的第一道门槛。"
    )

    out.append(
        "\nOK: KV bytes, tier load time, break-even bandwidth, reuse savings, "
        "hit-rate TTFT and capacity/cost are self-consistent."
    )
    return out


def fmt_tokens(n: int) -> str:
    if n % 1024 == 0:
        return f"{n // 1024}K"
    return str(n)


# --------------------------------------------------------------------------- #

def check() -> None:
    # 1. KV bytes: 96 KiB/token anchor
    assert KV_PER_TOKEN == 98304
    assert abs(KV_ROWS[0]["gb"] - 0.4027) < 0.01
    assert abs(KV_ROWS[2]["gb"] - 3.22) < 0.01
    assert abs(KV_ROWS[-1]["gb"] - 12.88) < 0.01
    assert abs(kv_bytes(32768) - 3_221_225_472) < 1
    assert L1_TOKENS > 4.0e6 and L1_TOKENS < 4.1e6
    assert 120 < L1_CTX32K < 128
    assert abs(L1_GB / gb(kv_bytes(L1_TOKENS)) - 1) < 1e-9

    # 2. load paths: 32K load = bytes / bandwidth; every listed path beats recompute.
    #    L1 -> GPU is charged at PCIe speed (CUDA IPC), never at the 400 GB/s DRAM ceiling.
    for r in TIER_ROWS:
        assert abs(r["load32k_ms"] - FULL_32K_GB / r["gbps"] * 1e3) < 0.11
        assert r["load32k_ms"] < FULL_32K_RECOMPUTE_MS
    by_bw = sorted(TIER_ROWS, key=lambda r: r["gbps"])
    for lo, hi in zip(by_bw, by_bw[1:]):
        assert hi["gbps"] >= lo["gbps"]
        assert hi["load32k_ms"] <= lo["load32k_ms"]
    assert abs(TIER_ROWS[0]["load32k_ms"] - 128.8) < 0.2   # L1->GPU PCIe 4.0 x16
    assert abs(TIER_ROWS[1]["load32k_ms"] - 64.4) < 0.2    # L1->GPU PCIe 5.0 x16
    assert abs(TIER_ROWS[2]["load32k_ms"] - 460.2) < 0.2   # NVMe 7 GB/s
    assert abs(TIER_ROWS[-1]["load32k_ms"] - 3.58) < 0.2   # NVLink
    assert abs(FULL_32K_RECOMPUTE_MS - 548.9) < 1.0
    # 7 GB/s NVMe is just under the 32K recompute time; 25 GB/s paths are well under
    assert TIER_ROWS[2]["load32k_ms"] < FULL_32K_RECOMPUTE_MS
    assert TIER_ROWS[0]["load32k_ms"] < FULL_32K_RECOMPUTE_MS / 3
    # the DRAM ceiling is a capacity-side reference, not the L1->GPU path
    assert L1_DRAM_GBPS == 400.0 and L1_DRAM_GBPS > TIER_ROWS[0]["gbps"] * 10
    assert abs(TIER_ROWS[0]["per_token_us"] - 3.93) < 0.05

    # 3. break-even bandwidth: independent of prompt length and hit rate
    assert abs(BE_GBPS - 5.868) < 0.02
    assert abs(BE_GBPS - KV_PER_TOKEN * PREFILL_TOK_S / 1e9) < 1e-9
    assert abs(BE_GBPS_30K - 2.95) < 0.02
    assert BE_GBPS_30K < BE_GBPS
    assert abs(DENSE7B_BE - 1.64) < 0.02
    assert DENSE7B_BE < BE_GBPS
    assert SLOW_REMOTE_GBPS < BE_GBPS and SLOW_LOAD_32K_MS > FULL_32K_RECOMPUTE_MS
    assert break_even_gbps(PREFILL_TOK_S * 2) == BE_GBPS * 2

    # 4. reuse savings grow with prompt length; RDMA (25 GB/s) always beats recompute
    for lo, hi in zip(REUSE_ROWS, REUSE_ROWS[1:]):
        assert hi["kv_gb"] > lo["kv_gb"]
        assert hi["recompute_ms"] > lo["recompute_ms"]
        assert hi["transfer_ms"] > lo["transfer_ms"]
        assert hi["saving_ms"] > lo["saving_ms"]
    assert all(r["saving_ms"] > 0 for r in REUSE_ROWS)
    assert abs(REUSE_ROWS[2]["saving_ms"] - 294.0) < 2.0
    assert abs(REUSE_ROWS[-1]["saving_ms"] - 1176.0) < 5.0

    # 5. hit rate -> TTFT: monotonic, ends at full transfer, h=0 is full recompute
    assert abs(HIT_ROWS[0]["ttft_ms"] - FULL_32K_RECOMPUTE_MS) < 1e-6
    assert abs(HIT_ROWS[-1]["ttft_ms"] - transfer_ms(32768, RDMA_GBPS)) < 1e-6
    for lo, hi in zip(HIT_ROWS, HIT_ROWS[1:]):
        assert hi["ttft_ms"] < lo["ttft_ms"]
    assert abs(TTFT_AT_70 - 254.9) < 2.0
    assert TTFT_AT_70 < FULL_32K_RECOMPUTE_MS * 0.5
    # TTFT = full recompute - recompute saved + transfer
    for r in HIT_ROWS:
        assert abs(r["ttft_ms"] - (FULL_32K_RECOMPUTE_MS - r["saving_ms"] + r["transfer_ms"])) < 1e-6

    # 6. capacity/cost: 10k x 16K = 16.1 TB; tiers hold only a fraction
    assert abs(CAP_16K_TB - 16.1) < 0.1
    assert abs(HOLDS_16K_L1 - 248.4) < 1.0
    assert abs(HOLDS_16K_1TB - 621.0) < 1.0
    assert 2.4 < CAP_16K_L1_PCT < 2.6
    assert 6.1 < CAP_16K_1TB_PCT < 6.3
    assert 49.0 < CAP_16K_8TB_PCT < 50.5
    assert abs(HUNRED_M_TB - 9.83) < 0.01
    assert abs(HUNRED_M_TRANSFER_S - 393.2) < 1.0
    assert abs(HUNRED_M_GPU_S - 1675.0) < 5.0

    # 7. unit discipline: decimal GB, KiB per token, never GiB
    text = "\n".join(build_output())
    assert "GiB" not in text, "sim output must not contain GiB"
    assert "GB" in text and "KiB" in text
    assert "96 KiB" in text and "3.22 GB" in text and "5.87 GB/s" in text


def main() -> None:
    check()
    print("\n".join(build_output()))


if __name__ == "__main__":
    main()
