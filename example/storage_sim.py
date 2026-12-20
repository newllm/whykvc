"""AI 存储路径 · 教学仿真
假设按大块流水读入，PCIe 端固定上限 25 GB/s。稳态传输时间 = 权重 GB ÷ min(存储有效 GB/s, 25)。用两段各自耗时相加估计完全串行的对照。
忽略预热、反序列化和首次分配。先用相同块大小测试原始读取，再测试模型完整启动。启用直通前需核对软硬件支持。
"""

import math


def estimate(size_gb, storage_rate):
    return size_gb / min(storage_rate, 25)


if __name__ == "__main__":
    print("权重 GB | 存储有效 GB/s | 流水时间 s")
    for size_gb in (16, 32, 64):
        for storage_rate in (5, 10, 50):
            result = estimate(size_gb, storage_rate)
            assert math.isfinite(result) and result >= 0
            print(f"{size_gb} | {storage_rate} | {result:.6g}")
