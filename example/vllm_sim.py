"""Estimate physical KV blocks after staggered prompt arrivals with warm APC."""

BLOCK = 16
PROMPT = 4096
KV_BYTES = 96 * 1024


def blocks(requests, prefix):
    # Each prompt has a different tail. Only complete common blocks are reusable.
    per_request = (PROMPT + BLOCK - 1) // BLOCK
    shared = prefix // BLOCK
    saved = (requests - 1) * shared
    return shared, requests * per_request - saved, saved * BLOCK * KV_BYTES


def main():
    print("在场请求数 | 公共前缀 (tok) | 公共整块 | 实占物理块 | 节省 KV (GB)")
    for requests in (4, 1, 8):
        for prefix in (2047, 2048, 0):
            shared, used, saved = blocks(requests, prefix)
            print(f"{requests} | {prefix} | {shared} | {used} | {saved / 1e9:.6f}")


if __name__ == "__main__":
    main()
