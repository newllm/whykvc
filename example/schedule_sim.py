"""推理调度 · 教学仿真
首个分块期间不抢占，短请求刚好在开始时到达。等待 ms = 块内 token ÷ 预填充速率 × 1000 + 1 ms 调度开销。
只估一次等待，假设该块结束立即服务短请求。块切得过细会付出更多启动开销。记录首字和逐 token 间隔的分位数。
"""

import math


def estimate(chunk, rate):
    return chunk / rate * 1000 + 1


if __name__ == "__main__":
    print("分块 token | 速率 tok/s | 等待 ms")
    for chunk in (128, 512, 2048):
        for rate in (4000, 8000, 16000):
            result = estimate(chunk, rate)
            assert math.isfinite(result) and result >= 0
            print(f"{chunk} | {rate} | {result:.6g}")
