"""RDMA 与 RoCE · 教学仿真
每个请求 64 KiB，链路上限 50 GB/s。单轮在途字节 = 深度 × 65536，除以 RTT 秒并转成 GB/s，再与链路上限取小值。
把一次完成看成一个 RTT，忽略协议和重试。逐步增大队列深度，若带宽已平而尾延迟上升，应检查拥塞和完成事件处理。
"""

import math


def estimate(depth, rtt_us):
    in_flight = depth * 64 * 1024
    return min(50, in_flight / (rtt_us * 1e-6) / 1e9)


if __name__ == "__main__":
    print("队列深度 | RTT μs | 有效吞吐 GB/s")
    for depth in (1, 8, 32):
        for rtt_us in (8, 16, 32):
            result = estimate(depth, rtt_us)
            assert math.isfinite(result) and result >= 0
            print(f"{depth} | {rtt_us} | {result:.6g}")
