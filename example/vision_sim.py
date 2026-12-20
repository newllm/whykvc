"""多模态推理 · 教学仿真
输入为方形图片，边长可整除 16。每个 16×16 patch 保留一个视觉 token，单图数量为 (边长/16)²，再乘图数。每增加一个位置，KV 随模型的每 token 字节数增长。
实际架构可能合并相邻特征、动态裁剪或使用交叉注意力。先检查处理器的真实输出形状，不能把此例直接套到所有模型。
"""

import math


def estimate(side_px, images):
    return (side_px // 16) ** 2 * images


if __name__ == "__main__":
    print("像素边长 | 图片数 | 视觉 token 数")
    for side_px in (224, 448, 896):
        for images in (1, 2, 4):
            result = estimate(side_px, images)
            assert math.isfinite(result) and result >= 0
            print(f"{side_px} | {images} | {result:.6g}")
