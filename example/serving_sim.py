"""模型服务化 · 教学仿真
每副本满载 10 请求/s。按目标利用率预留余量，副本数 = 向上取整(到达率 ÷ (10 × 目标利用率))。
假设副本等速、负载可均分，不含冷启动。真实扩缩容需单独测量启动时间并检验突发期间的排队长度。
"""

import math


def estimate(qps, target):
    return math.ceil(qps / (10 * target / 100))


if __name__ == "__main__":
    print("到达请求/s | 目标利用率 % | 最低副本数")
    for qps in (12, 36, 80):
        for target in (40, 60, 80):
            result = estimate(qps, target)
            assert math.isfinite(result) and result >= 0
            print(f"{qps} | {target} | {result:.6g}")
