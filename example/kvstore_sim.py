"""分布式 KV 存储 · 教学仿真
同一工作集全部命中。命中本地耗时 1 ms，远端固定开销 2 ms，再搬运 0.5 GB。按本地比例加权，得到平均加载时间。
平均值未计入目录争用与重试。加入淘汰并发后，还要统计无效命中数。命中但加载比重算慢时可改走重算。
"""

import math


def estimate(local_pct, remote_gb_per_s):
    local = local_pct / 100
    return local + (1 - local) * (2 + 500 / remote_gb_per_s)


if __name__ == "__main__":
    print("本地比例 % | 远端带宽 GB/s | 平均加载 ms")
    for local_pct in (10, 50, 90):
        for remote_gb_per_s in (5, 25, 50):
            result = estimate(local_pct, remote_gb_per_s)
            assert math.isfinite(result) and result >= 0
            print(f"{local_pct} | {remote_gb_per_s} | {result:.6g}")
