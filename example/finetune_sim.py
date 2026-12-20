"""模型微调 · 教学仿真
一个 d×d 的线性层，两个因子分别为 d×r 与 r×d。可训练参数 = 2dr。忽略偏置和缩放系数，r 为秩。
参数数量不等于训练峰值显存。改变秩后要比较验证集质量，训练长序列还需单独估算激活。不要把低秩与低位宽混为一谈。
"""

import math


def estimate(width, rank):
    return width * rank + rank * width


if __name__ == "__main__":
    print("层宽 d | 秩 r | 可训练参数个数")
    for width in (1024, 2048, 4096):
        for rank in (4, 8, 16):
            result = estimate(width, rank)
            assert math.isfinite(result) and result >= 0
            print(f"{width} | {rank} | {result:.6g}")
