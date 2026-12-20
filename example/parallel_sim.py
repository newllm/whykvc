"""LLM 并行计算 · 教学仿真
等时流水线处理 m 个微批，p 个阶段。第一批走 p 拍，其余每批一拍，总拍数 m+p−1，单阶段有效比例为 m/(m+p−1)。
只算前向且阶段等时。增加微批可缓解气泡，但也可能降低单个矩阵的计算效率。验证时查看各阶段时间线。
"""

import math


def estimate(stages, batches):
    return 100 * batches / (batches + stages - 1)


if __name__ == "__main__":
    print("阶段数 | 微批数 | 单阶段利用率 %")
    for stages in (2, 4, 8):
        for batches in (1, 4, 16):
            result = estimate(stages, batches)
            assert math.isfinite(result) and result >= 0
            print(f"{stages} | {batches} | {result:.6g}")
