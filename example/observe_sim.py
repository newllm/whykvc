"""AI 可观测性 · 教学仿真
窗口内共 100 个请求，其余请求均耗时 50 ms。慢请求再增加固定排队时间。按升序取第 99 项，直接从原始样本求 P99。
只有 100 个样本，单个观测就可能改变分位数。对齐采样窗口与时钟后再比较各层，采样分析也有开销。
"""

import math


def estimate(wait_ms, slow_count):
    samples = [50] * (100 - slow_count) + [50 + wait_ms] * slow_count
    return sorted(samples)[98]


if __name__ == "__main__":
    print("附加等待 ms | 慢请求数 | P99 ms")
    for wait_ms in (100, 400, 900):
        for slow_count in (2, 5, 1):
            result = estimate(wait_ms, slow_count)
            assert math.isfinite(result) and result >= 0
            print(f"{wait_ms} | {slow_count} | {result:.6g}")
