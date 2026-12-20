"""LLM 推理性能建模 · 教学仿真
每秒到达固定 QPS，所有请求均完成。假设已有逐请求联合统计，达标请求率 = QPS × (1 − 任一目标违约的请求比例)。
不要把两个边际达标率直接相乘，同一个请求可能同时违反两个目标。单 token 请求没有后续间隔，需单列统计。用相同负载分布比较方案。
"""

import math


def estimate(qps, missed_pct):
    return qps * (1 - missed_pct / 100)


if __name__ == "__main__":
    print("到达 QPS | 联合违约率 % | 达标请求/s")
    for qps in (10, 30, 50):
        for missed_pct in (5, 20, 40):
            result = estimate(qps, missed_pct)
            assert math.isfinite(result) and result >= 0
            print(f"{qps} | {missed_pct} | {result:.6g}")
