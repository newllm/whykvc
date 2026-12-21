"""Match a second request against the available path in a radix tree."""

PAGE = 16
PROMPT = 8192


def match(common, resident):
    # Only pages both present on the target and identical from the root count.
    hits = min(common, resident) // PAGE * PAGE
    return hits, PROMPT - hits


def main():
    print("相同开头 (tok) | 本地可用前缀 (tok) | 命中 (tok) | 仍需 prefill (tok)")
    for common in (7936, 63, 0):
        for resident in (8192, 4096, 0):
            hits, remaining = match(common, resident)
            print(f"{common} | {resident} | {hits} | {remaining}")


if __name__ == "__main__":
    main()
