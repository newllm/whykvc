"""Budget equally split llama-server slots with unified KV disabled."""

KV_BYTES = 96 * 1024
INPUT = 7000
OUTPUT = 1500


def budget(context, slots):
    per_slot = context // slots
    return per_slot, per_slot - INPUT - OUTPUT, context * KV_BYTES


def main():
    print("总上下文 -c | 槽位 -np | 每槽 (tok) | 每槽余量 (tok) | 总 KV (GB)")
    for context in (32768, 16384, 65536):
        for slots in (2, 4, 1):
            capacity, margin, size = budget(context, slots)
            print(f"{context} | {slots} | {capacity} | {margin:+d} | {size / 1e9:.3f}")


if __name__ == "__main__":
    main()
