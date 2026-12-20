"""MoE 路由与专家负载 · 教学仿真
四个等速专家，Top-1 路由。假设最忙专家拿到给定比例的 token，其余均分。处理时间 = 最忙专家的 token 数 ÷ 每秒 20000 个 token。
仅计算热点服务时间，允许排队，忽略通信与容量溢出。实际还需看路由分布、跨卡字节和丢弃策略，不能从参数总量直接推出延迟。
"""

import math


def estimate(tokens, share):
    return tokens * share / 100 / 20000 * 1000


if __name__ == "__main__":
    print("token 数 | 热点份额 % | 热点耗时 ms")
    for tokens in (400, 800, 1600):
        for share in (25, 50, 75):
            result = estimate(tokens, share)
            assert math.isfinite(result) and result >= 0
            print(f"{tokens} | {share} | {result:.6g}")
