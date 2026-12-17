"""LLM 评测账本（纯标准库，输出确定性）。

回答三个问题：
1. pass@k 怎么估：n 个样本里 c 个通过，给 k 次机会的通过概率。
2. 成绩的颗粒度：95% Wilson 置信区间随题目数怎么变。
3. 评测成本：函数级 / 库级 / 类级 / 仓库级各要多少 token 和小时。

这不是 benchmark 结果，而是量级账本；所有假设都写在输出里。
"""

from __future__ import annotations

import math

Z = 1.959963984540054  # 95% 双侧正态分位


def pass_at_k(n: int, c: int, k: int) -> float | None:
    """pass@k 的标准无偏估计；n < k 时不可估。"""
    if k > n:
        return None
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def wilson(p: float, n: int) -> tuple[float, float, float]:
    """95% Wilson 区间；返回 (lo, hi, 半宽)。"""
    z = Z
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half, half


def main() -> None:
    print("== 1. pass@k：n 个样本、c 个通过 ==")
    print(f"{'n':>4}{'c':>4}{'pass@1':>9}{'pass@5':>9}{'pass@10':>9}")
    for n, c in ((1, 1), (5, 1), (10, 1), (10, 2), (10, 5), (20, 5)):
        vals = []
        for k in (1, 5, 10):
            v = pass_at_k(n, c, k)
            vals.append("—" if v is None else f"{v * 100:.1f}%")
        print(f"{n:>4}{c:>4}{vals[0]:>9}{vals[1]:>9}{vals[2]:>9}")
    assert pass_at_k(10, 5, 1) == 0.5
    assert abs(pass_at_k(10, 5, 5) - 0.996) < 1e-3
    assert pass_at_k(10, 5, 10) == 1.0
    assert pass_at_k(5, 1, 10) is None, "n < k 时不能估 pass@k"
    assert pass_at_k(10, 5, 1) <= pass_at_k(10, 5, 5) <= pass_at_k(10, 5, 10)
    print("同一题、同一批样本：k 越大，pass@k 越高；pass@1 才是单次能力。")

    print("\n== 2. 95% Wilson 置信区间（观测通过率 p=0.5） ==")
    print(f"{'n':>6}{'half-width':>14}")
    for n in (100, 164, 300, 500, 1000, 1140, 1865, 2294):
        _, _, half = wilson(0.5, n)
        print(f"{n:>6}{half * 100:>12.1f}pp")
    assert abs(wilson(0.5, 100)[2] * 100 - 9.6) < 0.1
    assert abs(wilson(0.5, 500)[2] * 100 - 4.4) < 0.1
    assert abs(wilson(0.5, 1140)[2] * 100 - 2.9) < 0.1
    print("100 题：±10pp 量级；500 题：±4.4pp；100 题上的 1–2pp 差异不可当结论。")

    print("\n== 3. 一个案例：同一模型的 Verified vs Live ==")
    verified, live = 51.6, 20.7
    print(f"Qwen3-Coder-30B-A3B（厂商自报，OpenHands 100/500 turns）")
    print(f"SWE-bench Verified {verified:.1f}% · SWE-bench Live {live:.1f}% · gap {verified - live:.1f}pp")
    print("scaffold、轮数、数据新鲜度/污染、分布都不同；不能只看一个数。")
    assert abs((verified - live) - 30.9) < 1e-9

    print("\n== 4. 评测成本（量级，非 benchmark） ==")
    # (benchmark, tasks, n_samples, tokens/case, aggregate tok/s)
    rows = [
        ("HumanEval+", 164, 1, 800, 1000),
        ("MBPP+", 378, 1, 800, 1000),
        ("ClassEval", 100, 1, 1500, 1000),
        ("BigCodeBench Full", 1140, 1, 1200, 1000),
        ("BigCodeBench Hard", 148, 1, 1200, 1000),
        ("SWE-bench Lite", 300, 1, 40000, 400),
        ("SWE-bench Verified", 500, 1, 40000, 400),
    ]
    print(f"{'benchmark':22}{'tasks':>6}{'n':>3}{'tok/case':>9}{'tokens':>9}{'hours':>7}")
    for name, tasks, ns, tok, rate in rows:
        total = tasks * ns * tok
        hours = total / rate / 3600
        print(f"{name:22}{tasks:>6}{ns:>3}{tok:>9}{total / 1e6:>8.2f}M{hours:>7.2f}")
    assert abs(1140 * 1200 / 1e6 - 1.368) < 0.01
    assert abs(500 * 40000 / 400 / 3600 - 13.89) < 0.05
    print("假设：函数/类/库级聚合 1000 tok/s；SWE-bench 32K 上下文聚合 400 tok/s；token/case 为量级。")
    print("SWE-bench 还要 Docker/CPU：建议 120 GB 空闲磁盘、16 GB RAM、8 CPU；不等于 GPU 时间。")

    print("\n结论：先跑便宜的函数/类级，再上库级，最后用 SWE-bench 与私有题收口；")
    print("报分数时同时报样本数、置信区间、harness/scaffold 与成本。")
    print("OK: LLM 评测账本自洽。")


if __name__ == "__main__":
    main()
