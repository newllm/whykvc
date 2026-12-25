"""Cross-chapter assumptions, question revisions and published lesson counts."""
import hashlib
import json
import re
import sys
from pathlib import Path

import chapters

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "example"))
import hicache_sim
import mooncake_sim as moon
import kveval_sim as evaluation


def check_math(groups, sections):
    """Keep article links stable and reject missing explanations or broken reading targets."""
    assert groups and len({g["title"] for g in groups}) == len(groups), "math groups"
    seen = set()
    for group in groups:
        assert group["title"].strip() and group["items"], "empty math group"
        for item in group["items"]:
            key = item["id"]
            assert re.fullmatch(r"[a-z][a-z0-9-]*", key) and key not in seen, key
            seen.add(key)
            for field in ("title", "question", "rule", "example"):
                assert item[field].strip(), f"math {key}: {field}"
            assert item["section"] in sections, f"math {key}: {item['section']}"
            if "paper" in item:
                assert re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}", item["paper"]), key
    print(f"math      : {len(groups)} groups, {len(seen)} entries")


def check_anchors(data):
    preset = next(p for p in data["anatomy"]["presets"] if p["id"] == "qwen30b")
    defaults = data["mooncake"]["calc"]["defaults"]
    model = data["kveval"]["model"]
    for src, dst, a, b in [
        ("promptTok", "prompt", moon.PROMPT_TOKENS, evaluation.PROMPT_TOK),
        ("outputTok", "output", moon.OUTPUT_TOKENS, evaluation.OUTPUT_TOK),
        ("kvKiB", "kvKiB", moon.kv_bytes_per_token() / 1024, evaluation.KV_BYTES / 1024),
        ("prefillTokS", "prefillTokS", moon.PREFILL_TOK_PER_S, evaluation.PREFILL_TOK_S),
        ("decodeTokS", "decodeTokS", moon.DECODE_TOK_PER_S, evaluation.DECODE_TOK_S),
        ("teGbps", "linkGBps", moon.LINK_GBPS, evaluation.TE_GBPS),
    ]:
        assert model[src] == defaults[dst] == a == b, (
            f"kveval.json model.{src}={model[src]}, mooncake.json calc.defaults.{dst}={defaults[dst]}, "
            f"mooncake_sim.py={a}, kveval_sim.py={b}")
    assert preset["math"]["kv_bytes"] == model["kvKiB"] * 1024, "anatomy.json qwen30b KV bytes != kveval.json kvKiB"
    for key, expected in [("promptBytesGb", evaluation.PROMPT_BYTES / 1e9),
                          ("workingSetGb", evaluation.PROMPT_BYTES * evaluation.PROMPTS / 1e9)]:
        assert model[key] == expected, f"kveval.json model.{key}: expected decimal GB {expected}"


def hicache(data):
    spec = data["hicache"]
    samples = list(hicache_sim.samples())
    assert hicache_sim.KV_BYTES == data["kveval"]["model"]["kvKiB"] * 1024
    assert hicache_sim.PREFILL_TPS == data["kveval"]["model"]["prefillTokS"]
    assert len(samples) == len(spec["simOutput"].splitlines()) - 1 == 24
    assert all(sum(r["prefix"]) + r["tokens"] == hicache_sim.CONTEXT for r in samples)
    assert all(r["total"] == r["local"] for r in samples if not r["prefix"][2])
    spec["calc"]["samples"] = samples


def bank_versions(data):
    def fingerprint(qs):
        content = [[q.get("id"), q["q"], q["options"], q["answer"]] for q in qs]
        return hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()[:16]

    versions = {"pre": fingerprint(data["think"]["quiz"]), "post": fingerprint(data["think"]["postTest"]["questions"])}
    for ch, lesson in data["lessons"].items():
        for name in ("think", "quiz"):
            pool = lesson[name] + (lesson["extraQuiz"] if name == "quiz" else [])
            versions[f"{ch}.{name}"] = fingerprint(pool)
    return versions


def topic(key, spec):
    experiment = spec["experiment"]
    header, *rows = [line.split(" | ") for line in spec["simOutput"].splitlines()]
    assert header == [*experiment["axes"], experiment["metric"]], key
    assert len(rows) == 9 and all(len(row) == 3 for row in rows), key
    xs = list(dict.fromkeys(row[0] for row in rows))
    ys = list(dict.fromkeys(row[1] for row in rows))
    assert len(xs) == len(ys) == 3 and [(x, y) for x in xs for y in ys] == [tuple(row[:2]) for row in rows], key
    assert all(0 <= float(row[2]) < float("inf") for row in rows), key
    assert "GiB" not in spec["simOutput"], key
    lesson = spec["lesson"]
    quiz = lesson["quiz"][1]
    assert quiz["options"][quiz["answer"]] == rows[4][2], f"{key}: quiz and sim disagree"
    for i, row in enumerate([rows[6], rows[2]], 1):
        q = lesson["think"][i]
        change = float(row[2]) - float(rows[0][2])
        assert change and q["options"][q["answer"]] == ("增大" if change > 0 else "减小"), key
        assert f"{rows[0][2]} → {row[2]}" in q["why"], key
    assert spec["check"]["refs"] and all(r["url"].startswith("https://") for r in spec["check"]["refs"]), key
    assert all(q["summary"] and q["detail"] for q in lesson["think"] + lesson["quiz"] + lesson["extraQuiz"]), key
    assert len(lesson["reflect"]) >= 2 and len(lesson["attribution"]) == 3 and lesson["open"], key
    experiment["samples"] = rows


def counts(data):
    return dict(chapters=len(chapters.ORDER), groups=len(chapters.GROUPS),
                steps=sum(len(ch.get("sections") or data[ch["view"]]["steps"]) for ch in chapters.CHAPTERS),
                terms=sum(len(g["terms"]) for k in ("groups", "advancedGroups") for g in data["glossary"][k]))


def check_docs(stats, glossary):
    expected = "共 {chapters} 章 · {steps} 个探索小节 · {terms} 个术语".format(**stats)
    core_terms = sum(len(g["terms"]) for g in glossary["groups"])
    for path in ["README.md", "web/README.md", "web/DESIGN.md"]:
        text = (ROOT / path).read_text(encoding="utf-8")
        assert "<!-- course-stats --> " + expected in text, f"{path}: update course-stats to {expected}"
        for match in re.finditer(r"(\d+) 章 (\d+) 词", text):
            assert tuple(map(int, match.groups())) in [(len(chapters.CORE), core_terms), (stats["chapters"], stats["terms"])], f"{path}: {match[0]} != {expected}"
    print(expected)
