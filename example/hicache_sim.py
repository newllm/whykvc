"""SGLang HiCache 教学账本。比较串行取回整段前缀与保留本地命中后重算。"""

CONTEXT = 32768
NEW = 512
PAGE = 64
KV_BYTES = 96 * 1024
PREFILL_TPS = 8000  # 在本例上下文长度下假定的有效速率，包含读取历史的代价
PCIE_GBPS = 32
RATES = (0.25, 1, 10, 25)
HISTORY = CONTEXT - NEW
# 按从近到远的顺序列出各层额外贡献的连续前缀，重叠副本不重复计数。
PROFILES = {
    "未命中": (0, 0, 0),
    "L1 显存": (HISTORY, 0, 0),
    "L2 主存": (0, HISTORY, 0),
    "L3 Mooncake": (0, 0, HISTORY),
    "分层命中": (8192, 8192, HISTORY - 16384),
    "部分命中": (8192, 4096, 4096),
}


def estimate(prefix, bandwidth):
    """返回毫秒数。假设 L3 经主存中转，忽略排队、查表、写回和传输重叠。"""
    l1, l2, l3 = prefix
    assert all(n >= 0 and n % PAGE == 0 for n in prefix)
    assert sum(prefix) <= HISTORY and bandwidth > 0
    compute = CONTEXT - sum(prefix)
    fetch = l3 * KV_BYTES / (bandwidth * 1e9)
    restore = (l2 + l3) * KV_BYTES / (PCIE_GBPS * 1e9)
    prefill = compute / PREFILL_TPS
    local_restore = l2 * KV_BYTES / (PCIE_GBPS * 1e9)
    local_prefill = (compute + l3) / PREFILL_TPS
    return dict(tokens=compute, fetch=fetch * 1000, restore=restore * 1000,
                prefill=prefill * 1000, total=(fetch + restore + prefill) * 1000,
                localRestore=local_restore * 1000, localPrefill=local_prefill * 1000,
                local=(local_restore + local_prefill) * 1000)


def samples():
    for name, prefix in PROFILES.items():
        for rate in RATES:
            yield dict(name=name, prefix=prefix, rate=rate, **estimate(prefix, rate))


if __name__ == "__main__":
    print("来源 | L3 GB/s | 计算 tok | L3→L2 ms | L2→L1 ms | prefill ms | 合计 ms | 跳过 L3 ms")
    for row in samples():
        print("{name} | {rate} | {tokens} | {fetch:.1f} | {restore:.1f} | "
              "{prefill:.1f} | {total:.1f} | {local:.1f}".format(**row))
