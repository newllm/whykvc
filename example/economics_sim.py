"""推理成本分析 · 教学仿真
单卡租金 12 元/小时，附加固定费用 3 元/小时。每小时有效输出 = 满载 tok/s × 有效利用率 × 3600。用 15 元除以有效输出再乘一百万。
这里的利用率按有效产出占满载产出的比例定义。若比较方案时质量门槛不同，单位成本不可直接比较。所有金额为课堂假设。
"""

import math


def estimate(rate, utilization):
    tokens = rate * utilization / 100 * 3600
    return 15 * 1_000_000 / tokens


if __name__ == "__main__":
    print("满载 tok/s | 有效利用率 % | 元/百万 token")
    for rate in (500, 1000, 2000):
        for utilization in (25, 50, 90):
            result = estimate(rate, utilization)
            assert math.isfinite(result) and result >= 0
            print(f"{rate} | {utilization} | {result:.6g}")
