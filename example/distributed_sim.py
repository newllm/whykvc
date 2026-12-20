"""分布式训练 · 教学仿真
每参数按权重 2 B、梯度 2 B、主权重 4 B、两个矩估计共 8 B 计算。全分片的每卡静态 GB = 十亿参数数 × 16 ÷ 数据并行度。
没有计入激活和 AllGather 暂存。实际要核对优化器实现、参数精度和分片粒度。恢复测试还应比较下一步的损失与步数。
"""

import math


def estimate(billions, workers):
    bytes_per_param = 2 + 2 + 4 + 8
    return billions * bytes_per_param / workers


if __name__ == "__main__":
    print("参数量 B | 数据并行度 | 静态占用 GB/卡")
    for billions in (1, 7, 32):
        for workers in (2, 4, 8):
            result = estimate(billions, workers)
            assert math.isfinite(result) and result >= 0
            print(f"{billions} | {workers} | {result:.6g}")
