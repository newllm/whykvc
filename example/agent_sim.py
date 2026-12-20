"""Agent 和长上下文 · 教学仿真
初始 1024 token，每轮新增 128 个动作与用户 token，再加入定长工具结果。KV 占用按每 token 96 KiB 估算，换算成十进制 GB。
假设所有历史保留且不超过位置上限，未计并行分支。若工具输出有敏感信息，先过滤再入上下文。比较摘要策略时核对任务成功率。
"""

import math


def estimate(rounds, tool_tokens):
    tokens = 1024 + rounds * (128 + tool_tokens)
    return tokens * 96 * 1024 / 1e9


if __name__ == "__main__":
    print("轮数 | 工具返回 token | KV 容量 GB")
    for rounds in (2, 5, 10):
        for tool_tokens in (256, 1024, 4096):
            result = estimate(rounds, tool_tokens)
            assert math.isfinite(result) and result >= 0
            print(f"{rounds} | {tool_tokens} | {result:.6g}")
