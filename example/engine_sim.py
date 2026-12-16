"""推理引擎的量级账本（纯标准库，输出确定性）。

1. 静态 batch vs 连续批处理：槽位空转与吞吐
2. 连续 KV 预留 vs paged 块：显存利用率
3. KV 放 GPU vs host memory：驻留并发、搬回耗时与带宽上限
"""

KV_BYTES = 96 * 1024          # Qwen3-Coder-30B-A3B 的 fp16 KV：96 KiB/token
BLOCK = 64                    # paged 块大小（token）
SLOTS = 4                     # decode 槽位（同时解码的请求数）
STEP_MS = 50                  # 一个 decode step 的时间（整批一起算）
LENS = [20, 4, 20, 4, 20, 4, 20, 4]   # 8 个请求各自的 decode 步数

CTXS = [37, 90, 130, 300, 520, 900]   # 6 个请求的实际上下文长度
MAX_LEN = 1024                        # 连续预留时的单请求上限

GPU_GB, WEIGHTS_GB, RUNTIME_GB = 84.0, 30.53, 1.61
CTX_LONG = 262144
HOST_GB = 128.0
PCIE_GBPS = 64.0              # PCIe 5.0 x16 理论带宽
HBM_GBPS = 1568.0             # RTX 6000D 的显存带宽
ACTIVE_GB = 3.35              # 激活参数 3.35B × FP8（1 B）


def static_ticks(lens, slots):
    """固定 batch：每批等最长的请求结束，再开下一批。"""
    return sum(max(lens[i:i + slots]) for i in range(0, len(lens), slots))


def continuous_ticks(lens, slots):
    """连续批处理：每一步都尝试用排队的请求填满空出来的槽位。"""
    waiting = list(lens)
    running = []
    ticks = 0
    while waiting or running:
        while waiting and len(running) < slots:
            running.append(waiting.pop(0))
        ticks += 1
        running = [x - 1 for x in running if x > 1]
    return ticks


def mb(tokens):
    return tokens * KV_BYTES / 1e6


def main():
    print("== 1. 静态 batch vs 连续批处理（4 槽，step=50 ms，8 个请求） ==")
    st = static_ticks(LENS, SLOTS)
    ct = continuous_ticks(LENS, SLOTS)
    tokens = sum(LENS)
    st_s, ct_s = st * STEP_MS / 1000, ct * STEP_MS / 1000
    st_tok, ct_tok = tokens / st_s, tokens / ct_s
    print(f"静态 batch：{st} 步 = {st_s:.2f} s，{tokens} tokens → {st_tok:.1f} tok/s")
    print(f"连续批处理：{ct} 步 = {ct_s:.2f} s，{tokens} tokens → {ct_tok:.1f} tok/s"
          f"（+{ct_tok / st_tok * 100 - 100:.0f}%）")
    print("短请求只有 4 步，却要等同批最长的 20 步；连续批处理在它完成后立刻补新请求。")
    assert ct < st

    print("\n== 2. 连续预留 vs paged 块（block=64 tokens，6 个请求） ==")
    used = sum(CTXS)
    paged = sum((n + BLOCK - 1) // BLOCK * BLOCK for n in CTXS)
    contig = len(CTXS) * MAX_LEN
    print(f"实际 token：{used}")
    print(f"paged 分配：{paged} tokens = {mb(paged):.0f} MB，内部碎片 {100 * (paged - used) / paged:.1f}%")
    print(f"连续预留：{contig} tokens = {mb(contig):.0f} MB，未使用 {100 * (contig - used) / contig:.1f}%")
    assert paged < contig

    print("\n== 3. KV 放 GPU vs host memory（84 GB 卡，FP8 权重 30.5 GB，96 KiB/token） ==")
    kv_req = CTX_LONG * KV_BYTES / 1e9
    gpu_kv = GPU_GB - WEIGHTS_GB - RUNTIME_GB
    gpu_n = int(gpu_kv // kv_req)
    host_n = int((gpu_kv + HOST_GB) // kv_req)
    sync_s = kv_req / PCIE_GBPS
    host_tok = PCIE_GBPS / (kv_req + ACTIVE_GB)
    gpu_tok = HBM_GBPS / (kv_req + ACTIVE_GB)
    q8_req = kv_req / 2
    q8_n = int(gpu_kv // q8_req)
    print(f"每请求 KV：{CTX_LONG:,} tok × 96 KiB = {kv_req:.1f} GB；GPU 余给 KV：{gpu_kv:.1f} GB")
    print(f"全放 GPU：{gpu_n} 个并发；加 {HOST_GB:.0f} GB host memory：{host_n} 个驻留"
          f"（活跃 decode 仍只有 {gpu_n} 个）")
    print(f"从 host 搬回 1 个请求：{kv_req:.1f} GB ÷ {PCIE_GBPS:.0f} GB/s = {sync_s:.2f} s")
    print(f"每步从 host 读 KV：{host_tok:.1f} tok/s；从 HBM 读：{gpu_tok:.1f} tok/s")
    print(f"KV 量化 q8_0：每请求 {q8_req:.1f} GB → GPU 并发 {q8_n} 个")
    assert gpu_n == 2 and host_n == 6 and abs(sync_s - 0.40) < 0.02 and q8_n == 4
    print("\n结论：paged 省碎片、连续批处理省空转、KV 量化省字节；"
          "host memory 只扩驻留容量，不扩活跃 decode 带宽。")
    print("OK: 推理引擎账本自洽。")


if __name__ == "__main__":
    main()
