"""RAG 与 KV 复用 · 教学仿真
假设每篇文档长度相同，前 k 篇完全相同且顺序不变，之后立即分叉。仅复用完整 16-token 块，可复用量 = 向下取整(k × 每篇长度 ÷ 16) × 16。
不计固定系统提示。只在同一授权边界和模型版本内比较，禁止为追求命中率跳过访问控制。还应评估检索质量和引用正确性。
"""

import math


def estimate(docs, tokens):
    return docs * tokens // 16 * 16


if __name__ == "__main__":
    print("相同文档数 | 每篇 token | 可复用 token")
    for docs in (1, 3, 5):
        for tokens in (100, 256, 500):
            result = estimate(docs, tokens)
            assert math.isfinite(result) and result >= 0
            print(f"{docs} | {tokens} | {result:.6g}")
