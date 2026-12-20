"""强化学习与后训练 · 教学仿真
固定 64 条提示，每条采样 G 份候选，每份平均生成 L 个 token。单轮输出量为 64 × G × L。用输出量除以实测生成吞吐可估算采样耗时。
只统计生成 token，未计打分、同步和更新。候选奖励没有差异时组内比较缺乏信号。训练奖励提高仍应在独立任务上复核。
"""

import math


def estimate(group, length):
    return 64 * group * length


if __name__ == "__main__":
    print("组大小 G | 候选长度 L | 单轮输出 token")
    for group in (2, 4, 8):
        for length in (128, 512, 1024):
            result = estimate(group, length)
            assert math.isfinite(result) and result >= 0
            print(f"{group} | {length} | {result:.6g}")
