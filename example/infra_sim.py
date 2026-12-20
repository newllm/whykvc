"""AI 算力基础设施 · 教学仿真
假设一段大块 DMA 传输。时间 ms = 数据 GB ÷ 瓶颈带宽 GB/s × 1000。链路串接、流水传输时由最慢一段限制稳态速率。
不含首包启动、页锁定和并发争用。两段必须先完整落地再转发时应将时间相加。测量时交换线程绑定并复用同一缓冲区。
"""

import math


def estimate(size_gb, bandwidth):
    return size_gb / bandwidth * 1000


if __name__ == "__main__":
    print("数据 GB | 瓶颈带宽 GB/s | 传输时间 ms")
    for size_gb in (1, 4, 8):
        for bandwidth in (16, 32, 64):
            result = estimate(size_gb, bandwidth)
            assert math.isfinite(result) and result >= 0
            print(f"{size_gb} | {bandwidth} | {result:.6g}")
