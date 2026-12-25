#!/usr/bin/env python3
"""Build web/data/data.js for the interactive reader.

Sources of truth:
  example/kv_cache.py          -> code lines + AST symbol ranges
  example/KV_CACHE_READING.md  -> explanation cards + full doc HTML (reader)
  README.md                    -> overview text
  web/tools/steps.json         -> chapter step list (symbol refs, viz names)
  web/tools/collect_traces.py  -> state snapshots (web/data/traces.js)

Run:  python3 web/tools/build.py
"""

from __future__ import annotations

import ast
import copy
import hashlib
import html
import json
import math
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "example"
WEB = ROOT / "web"
DATA = WEB / "data"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validation  # noqa: E402
import math_lessons  # noqa: E402
import chapters  # noqa: E402
import collect_traces  # noqa: E402


# --------------------------------------------------------------------------- #
# GitHub-style heading anchors (same rule the repo already links with)
# --------------------------------------------------------------------------- #

def gh_slug(text: str) -> str:
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = text.lower()
    text = re.sub(r"[^\w\u4e00-\u9fff\- ]", "", text)
    return text.strip().replace(" ", "-")


def first_h1(path: Path) -> str:
    """Return the markdown H1 text (used as the document reader title)."""
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.startswith("# "):
            return line[2:].strip()
    return ""


def parse_sections(path: Path) -> tuple[list[dict], list[str]]:
    """Split a markdown file into ``##`` / ``###`` sections.

    Returns (sections, intro_lines); intro_lines is everything before the
    first heading (the H1 title excluded).
    """
    lines = path.read_text(encoding="utf-8").split("\n")
    sections: list[dict] = []
    intro: list[str] = []
    current: dict | None = None
    in_code = False
    seen_h1 = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code = not in_code
            if current is not None:
                current["body"].append(line)
            continue
        m = None
        if not in_code:
            m = re.match(r"^(#{2,4}) (.+?)\s*$", line)
        if m:
            level = len(m.group(1))
            title = m.group(2)
            current = {"level": level, "title": title, "id": gh_slug(title), "body": []}
            sections.append(current)
            continue
        if not in_code and line.startswith("# ") and not seen_h1:
            seen_h1 = True
            continue
        if current is None:
            intro.append(line)
        else:
            current["body"].append(line)
    # Trim trailing blank lines from bodies.
    for sec in sections:
        while sec["body"] and not sec["body"][-1].strip():
            sec["body"].pop()
        while sec["body"] and not sec["body"][0].strip():
            sec["body"].pop(0)
    return sections, intro


# --------------------------------------------------------------------------- #
# Minimal markdown -> HTML (covers the syntax used by the reading guides)
# --------------------------------------------------------------------------- #

LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def inline_md(text: str) -> str:
    out = html.escape(text, quote=False)
    out = re.sub(r"`([^`]+)`", lambda m: f"<code>{m.group(1)}</code>", out)

    def link(m: re.Match) -> str:
        label, href = m.group(1), html.unescape(m.group(2))
        if not re.match(r"^(https?:|#|/)", href):
            href = "../example/" + href
        return f'<a href="{html.escape(href)}" target="_blank" rel="noopener">{label}</a>'

    out = LINK_RE.sub(link, out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    return out


def _is_cjk(ch: str) -> bool:
    return bool(ch) and ("\u4e00" <= ch <= "\u9fff")


def join_lines(lines: list[str]) -> str:
    text = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if not text:
            text = line
            continue
        sep = "" if (_is_cjk(text[-1]) or _is_cjk(line[0])) else " "
        text += sep + line
    return text


def _split_table_row(line: str) -> list[str]:
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    return [cell.strip() for cell in row.split("|")]


def render_md(lines: list[str]) -> str:
    out: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            i += 1
            code: list[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            cls = f' class="lang-{html.escape(lang)}"' if lang else ""
            out.append(
                f'<pre class="md-code"><code{cls}>'
                + html.escape("\n".join(code))
                + "</code></pre>"
            )
            continue

        if stripped.startswith("|") and i + 1 < n and re.match(
            r"^\s*\|?\s*:?-{2,}", lines[i + 1]
        ):
            head = _split_table_row(line)
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_table_row(lines[i]))
                i += 1
            cells = "".join(f"<th>{inline_md(cell)}</th>" for cell in head)
            body = "".join(
                "<tr>" + "".join(f"<td>{inline_md(cell)}</td>" for cell in row) + "</tr>"
                for row in rows
            )
            out.append(f'<div class="table-wrap"><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table></div>')
            continue

        if stripped.startswith(">"):
            quote: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip()[1:].lstrip())
                i += 1
            out.append(f"<blockquote>{render_md(quote)}</blockquote>")
            continue

        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
        if m:
            ordered = m.group(2)[0].isdigit()
            items: list[str] = []
            while i < n:
                mm = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", lines[i])
                if not mm:
                    break
                indent = len(mm.group(1))
                items.append(("  " if indent >= 2 else "") + inline_md(mm.group(3)))
                i += 1
            tag = "ol" if ordered else "ul"
            lis = "".join(f'<li class="{"sub" if it.startswith("  ") else ""}">{it.strip()}</li>' for it in items)
            out.append(f"<{tag}>{lis}</{tag}>")
            continue

        if not stripped:
            i += 1
            continue

        para: list[str] = []
        while i < n and lines[i].strip() and not re.match(
            r"^\s*(```|>|\||[-*]\s|\d+\.\s|#{2,4}\s)", lines[i]
        ):
            para.append(lines[i])
            i += 1
        out.append(f"<p>{inline_md(join_lines(para))}</p>")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# AST symbol -> line ranges
# --------------------------------------------------------------------------- #

def symbol_ranges(path: Path) -> dict[str, tuple[int, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    ranges: dict[str, tuple[int, int]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            ranges[f"function:{node.name}"] = (node.lineno, node.end_lineno)
        elif isinstance(node, ast.ClassDef):
            ranges[f"class:{node.name}"] = (node.lineno, node.end_lineno)
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef):
                    ranges[f"class:{node.name}.{sub.name}"] = (sub.lineno, sub.end_lineno)
    if isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant):
        ranges["docstring:module"] = (tree.body[0].lineno, tree.body[0].end_lineno)
    return ranges


# --------------------------------------------------------------------------- #
# Model anatomy (params / dimensions / KV) — computed from preset configs
# --------------------------------------------------------------------------- #

def model_math(c: dict) -> dict:
    layers, h = c["layers"], c["hidden"]
    qh, kh, hd = c["q_heads"], c["kv_heads"], c["head_dim"]
    ffn, experts, einter, topk = c["ffn"], c["experts"], c["expert_inter"], c["top_k"]
    vocab = c["vocab"]
    q_dim, kv_dim = qh * hd, kh * hd
    attn = h * q_dim + 2 * (h * kv_dim) + q_dim * h + 2 * hd
    router = h * experts if experts else 0
    ffn_p = experts * 3 * h * einter if experts else 3 * h * ffn
    per_layer = attn + ffn_p + router
    embed = vocab * h
    head = 0 if c.get("tie") else vocab * h
    pos = c["max_pos"] * h if c.get("pos_embed") else 0
    total = layers * per_layer + embed + head + pos
    active_layer = attn + router + (topk * 3 * h * einter if experts else ffn_p)
    active = layers * active_layer + embed + head
    kv_bytes = 2 * layers * kh * hd * 2
    return {
        "q_dim": q_dim,
        "kv_dim": kv_dim,
        "attn": attn,
        "ffn": ffn_p,
        "router": router,
        "per_layer": per_layer,
        "embed": embed,
        "head": head,
        "pos": pos,
        "total": total,
        "active": active,
        "kv_bytes": kv_bytes,
        "kv_kib": round(kv_bytes / 1024, 2),
        "weights_q4_gb": round(total * 4.85 / 8 / 1e9, 2),
        "weights_bf16_gb": round(total * 2 / 1e9, 2),
        "gemm_flops_per_token": 2 * active,
    }


def build_anatomy() -> dict:
    here = Path(__file__).resolve().parent
    spec = json.loads((here / "anatomy.json").read_text(encoding="utf-8"))
    presets = []
    for c in spec["presets"]:
        c = dict(c)
        c["math"] = model_math(c)
        presets.append(c)
    by_id = {p["id"]: p for p in presets}
    # 每个模型的推荐量化/KV 精度（显存计算器切换 preset 时自动套用）；键必须与 calc.js 的 QUANTS/KVDTYPES 一致。
    for p in presets:
        rec = p.get("recommend") or {}
        assert rec.get("quant") in {"q4", "q5", "q8", "fp8", "bf16"}, p["id"]
        assert rec.get("kv") in {"fp16", "q8", "q4"}, p["id"]
    assert by_id["qwen30b"]["recommend"]["quant"] == "fp8"
    assert by_id["qwen32b"]["recommend"]["quant"] == "bf16"
    assert by_id["tiny"]["recommend"]["quant"] == "bf16"
    # Sanity checks against the published sizes.
    assert abs(by_id["qwen30b"]["math"]["total"] / 1e9 - 30.5) < 0.2, by_id["qwen30b"]["math"]["total"]
    assert abs(by_id["qwen30b"]["math"]["active"] / 1e9 - 3.3) < 0.2, by_id["qwen30b"]["math"]["active"]
    assert by_id["qwen30b"]["math"]["kv_bytes"] == 96 * 1024
    assert by_id["qwen32b"]["math"]["kv_bytes"] == 256 * 1024
    # 预设保留 3 个：TinyModel 用来学习公式，32B dense 与 30B-A3B MoE 能处理复杂开发任务。
    assert [p["id"] for p in presets] == ["tiny", "qwen32b", "qwen30b"], [p["id"] for p in presets]
    sim_path = ROOT / "example" / "structure_sim.py"
    spec["simCode"] = {
        "file": "example/structure_sim.py",
        "lines": sim_path.read_text(encoding="utf-8").split("\n"),
    }
    spec["simOutput"] = run_example(sim_path)
    spec["presets"] = presets
    return spec


def run_example(path: Path) -> str:
    """Run a pure-stdlib example and return its stdout (for inline output)."""
    proc = subprocess.run(
        [sys.executable, str(path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{path} failed ({proc.returncode}):\n{proc.stderr}")
    return proc.stdout.strip()


def build_net() -> dict:
    here = Path(__file__).resolve().parent
    spec = json.loads((here / "net.json").read_text(encoding="utf-8"))
    sim_path = ROOT / "example" / "net_sim.py"
    spec["simCode"] = {
        "file": "example/net_sim.py",
        "lines": sim_path.read_text(encoding="utf-8").split("\n"),
    }
    spec["simOutput"] = run_example(sim_path)
    return spec


def build_train() -> dict:
    here = Path(__file__).resolve().parent
    spec = json.loads((here / "train.json").read_text(encoding="utf-8"))
    code_path = ROOT / "example" / "train_tiny.py"
    spec["code"] = {
        "file": "example/train_tiny.py",
        "lines": code_path.read_text(encoding="utf-8").split("\n"),
    }
    sim_path = ROOT / "example" / "train_sim.py"
    spec["simCode"] = {
        "file": "example/train_sim.py",
        "lines": sim_path.read_text(encoding="utf-8").split("\n"),
    }
    spec["simOutput"] = run_example(sim_path)
    return spec


def build_doc_sim(name: str) -> dict:
    """Doc chapter backed by one pure-stdlib simulation script (nccl / cuda)."""
    here = Path(__file__).resolve().parent
    spec = json.loads((here / f"{name}.json").read_text(encoding="utf-8"))
    sim_rel = f"example/{name}_sim.py"
    sim_path = ROOT / sim_rel
    spec["simCode"] = {
        "file": sim_rel,
        "lines": sim_path.read_text(encoding="utf-8").split("\n"),
    }
    spec["simOutput"] = run_example(sim_path)
    return spec


def build_nccl() -> dict:
    return build_doc_sim("nccl")


def build_cuda() -> dict:
    return build_doc_sim("cuda")


def build_gpu() -> dict:
    return build_doc_sim("gpu")


def build_npu() -> dict:
    return build_doc_sim("npu")


def build_transformer() -> dict:
    return build_doc_sim("transformer")


def build_ecn() -> dict:
    return build_doc_sim("ecn")


def build_opt() -> dict:
    return build_doc_sim("opt")


def build_engine_lab(key: str) -> dict:
    """The first two output columns are controls, the rest are displayed results."""
    spec = build_doc_sim(key)
    headers, *rows = [line.split(" | ") for line in spec["simOutput"].splitlines()]
    assert len(headers) > 2 and all(len(row) == len(headers) for row in rows), key
    axes = [set(row[i] for row in rows) for i in (0, 1)]
    assert all(len(axis) == 3 for axis in axes) and len(rows) == len({tuple(r[:2]) for r in rows}) == 9, key
    spec["calc"].update(headers=headers, samples=rows)
    return spec


def build_eval() -> dict:
    return build_doc_sim("eval")


def build_lmcache() -> dict:
    return build_doc_sim("lmcache")


def build_mooncake() -> dict:
    return build_doc_sim("mooncake")


def build_kveval() -> dict:
    return build_doc_sim("kveval")


def build_glossary() -> dict:
    """Chapter-grouped proper nouns / abbreviations for the #glossary tool page."""
    here = Path(__file__).resolve().parent
    return json.loads((here / "glossary.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #

def resolve_code(refs: list, ranges: dict[str, tuple[int, int]], step_id: str) -> list[dict]:
    resolved = []
    for ref in refs:
        tone = "a"
        if isinstance(ref, list):
            ref, tone = ref[0], ref[1]
        if ref not in ranges:
            raise KeyError(f"step {step_id!r}: unknown code ref {ref!r}")
        start, end = ranges[ref]
        resolved.append({"start": start, "end": end, "tone": tone, "ref": ref})
    return resolved


def build_chapter(spec_name: str = "steps.json", think_source: str = "pedagogy.json") -> dict:
    here = Path(__file__).resolve().parent
    spec = json.loads((here / spec_name).read_text(encoding="utf-8"))
    pedagogy = {}
    if think_source:
        pedagogy = json.loads((here / think_source).read_text(encoding="utf-8"))
    code_path = ROOT / spec["codeFile"]
    doc_path = ROOT / spec["docFile"]
    lines = code_path.read_text(encoding="utf-8").split("\n")
    ranges = symbol_ranges(code_path)
    sections, intro = parse_sections(doc_path)
    by_title = {sec["title"]: sec for sec in sections}

    # 整篇 Markdown 由阅读框展示：与 step 讲解共用 render_md / parse_sections，
    # 标题 id 沿用 step.anchor，打开时可定位到当前小节。
    doc_title = first_h1(doc_path) or spec["title"]
    doc_parts = [f'<h1 class="md-doc-title">{inline_md(doc_title)}</h1>']
    intro_html = render_md(intro)
    if intro_html.strip():
        doc_parts.append(intro_html)
    for sec in sections:
        level = min(4, max(2, sec["level"]))
        doc_parts.append(
            f'<h{level} class="md-doc-h{level}" id="{html.escape(sec["id"])}">'
            f'{inline_md(sec["title"])}</h{level}>'
        )
        doc_parts.append(render_md(sec["body"]))
    doc_sections = [
        {
            "id": sec["id"],
            "title": re.sub(r"[`*]", "", sec["title"]),
            "level": sec["level"],
        }
        for sec in sections
    ]

    steps = []
    for raw in spec["steps"]:
        section = by_title.get(raw["section"])
        if section is None:
            raise KeyError(f"step {raw['id']!r}: section {raw['section']!r} not found in {doc_path.name}")
        body_html = render_md(section["body"])
        if not body_html.strip():
            raise ValueError(f"step {raw['id']!r}: section {raw['section']!r} has empty body")
        steps.append(
            {
                "id": raw["id"],
                "think": pedagogy.get("stepThink", {}).get(raw["id"]),
                "title": raw["title"],
                "hint": raw.get("hint", ""),
                "sectionTitle": section["title"],
                "anchor": section["id"],
                "bodyHTML": body_html,
                "codeRanges": resolve_code(raw.get("code", []), ranges, raw["id"]),
                "viz": raw.get("viz", "none"),
                "scenario": raw.get("scenario"),
            }
        )
    return {
        "title": spec["title"],
        "codeFile": spec["codeFile"],
        "docFile": spec["docFile"],
        "docTitle": doc_title,
        "docHTML": "\n".join(doc_parts),
        "docSections": doc_sections,
        "lines": lines,
        "steps": steps,
    }


def build_overview() -> dict:
    sections, intro = parse_sections(ROOT / "README.md")
    why = next((s for s in sections if s["title"] == "为什么需要 KV Cache"), None)
    if why is None:
        raise KeyError("README.md: section '为什么需要 KV Cache' not found")
    lead_lines = []
    for ln in intro:
        if ln.strip().startswith("- **开始学习**"):
            break
        if ln.strip() and not ln.startswith("<!-- course-stats -->"):
            lead_lines.append(ln)
    return {
        "title": "whykvc",
        "lead": render_md(lead_lines[:3]),
        "whyTitle": why["title"],
        "whyHTML": render_md(why["body"]),
    }


def _norm_text(s: str) -> str:
    return re.sub(r"[\s，。！？、；：,.!?;:'\"“”‘’（）()\[\]【】]", "", s or "")


def _find_question(qs: list[dict], needle: str) -> dict:
    for q in qs:
        if needle in q.get("q", ""):
            return q
    raise AssertionError(f"question not found: {needle}")


def _check_question_shape(label: str, qs: list[dict]) -> None:
    for i, q in enumerate(qs):
        assert isinstance(q.get("options"), list) and len(q["options"]) >= 2, f"{label} Q{i + 1}: options"
        assert 0 <= q.get("answer", -1) < len(q["options"]), f"{label} Q{i + 1}: answer index"
        assert len(set(q["options"])) == len(q["options"]), f"{label} Q{i + 1}: duplicate options"
        assert q.get("q") and q.get("why"), f"{label} Q{i + 1}: missing q/why"


def check_question_bank(data: dict) -> None:
    """Question integrity: no answer leaks, no think/quiz duplicates, balanced positions."""
    pre = data["think"]["quiz"]
    post = data["think"]["postTest"]["questions"]
    assert len(pre) == 10 and len(post) == 10, "pre/post must each have 10 questions"
    for label, qs in (("前测", pre), ("后测", post)):
        _check_question_shape(label, qs)
        for q in qs:
            assert q.get("summary") and q.get("detail"), f"{label} {q.get('id')}: missing summary/detail"
            # 「背景 / 怎么想」不能直接出现正确选项原文（避免提交前泄题）。
            correct = _norm_text(q["options"][q["answer"]])
            if len(correct) >= 12:
                assert correct not in _norm_text(q["detail"]), \
                    f"{label} {q.get('id')}: detail leaks the correct option"
        from collections import Counter
        dist = Counter(q["answer"] for q in qs)
        assert max(dist.values()) <= 4, f"{label}: answer positions too concentrated: {dist}"

    lengths = {c["view"]: len(c.get("sections") or data[c["view"]]["steps"]) for c in chapters.CHAPTERS + chapters.ALGORITHMS}
    _check_question_shape("synthesis", data["synthesis"])
    for q in data["synthesis"]:
        sources = set()
        for link in q["links"]:
            view, number = link.removeprefix("#").split("/")
            assert 1 <= int(number) <= lengths[view], link
            sources.add(view)
        assert len(sources) >= 2, q["q"]
    for ch, lesson in data["lessons"].items():
        think = lesson.get("think") or []
        assert len(lesson["quiz"]) == 3, ch
        quiz = lesson["quiz"] + lesson["extraQuiz"]
        steps = lesson["quizSteps"]
        assert len(quiz) == len(steps) == len(set(steps)) and len(quiz) > 3, ch
        assert all(1 <= n <= lengths[ch] for n in steps), f"{ch}: invalid quizSteps"
        assert len(set(q["q"] for q in quiz)) == len(quiz), f"{ch}: duplicate quiz"
        _check_question_shape(f"{ch}.quiz", quiz)
        _check_question_shape(f"{ch}.think", think)
        sections = [q.get("section") for q in quiz]
        assert all(sections) and len(set(sections)) == len(sections), f"{ch}: quiz sections not distinct"
        think_text = {_norm_text(q["q"]) for q in think}
        for q in quiz:
            assert _norm_text(q["q"]) not in think_text, f"{ch}: quiz duplicates a think question"
        from collections import Counter
        dist = Counter(q["answer"] for q in quiz)
        assert max(dist.values()) < 3, f"{ch}: three questions with same answer position"


def check_question_numbers(data: dict) -> None:
    """Pin the numbers in question text to the same formulas used by the examples."""
    def option_text(q: dict) -> str:
        return q["options"][q["answer"]]

    # b2: prompt=8, n_new=7 -> prefill 8 + decode 6 = 14
    b2 = next(q for q in data["think"]["postTest"]["questions"] if q.get("id") == "b2")
    assert "8-token" in b2["q"] and "7 个" in b2["q"], "b2 question text changed"
    expected_b2 = 8 + (7 - 1)
    assert f"{expected_b2} 次" in option_text(b2), f"b2 answer should be {expected_b2}: {option_text(b2)}"
    assert str(expected_b2) in b2["why"], "b2 explanation must use 14"

    # KV: prompt=8, n_new=8 -> plain positions 92, cached 15, wasted 77
    kv_q = _find_question(data["lessons"]["kv"]["think"], "92 次位置前向")
    plain = sum(range(8, 8 + 8))
    cached = 8 + (8 - 1)
    assert plain == 92 and cached == 15 and plain - cached == 77
    for n in (str(plain), str(cached), str(plain - cached)):
        assert n in kv_q["q"], f"KV question lost {n}"
    assert "77" in kv_q["why"], "KV explanation must mention 77"

    # pre q8: 8-rank ring all-reduce, each rank sends 2(N-1)/N * S = 1.75 GiB
    ring = _find_question(data["think"]["quiz"], "8 卡做 ring")
    n, size_gib = 8, 1.0
    per_rank = 2 * (n - 1) / n * size_gib
    assert abs(per_rank - 1.75) < 1e-9
    assert "1.75" in option_text(ring), f"ring answer should mention 1.75: {option_text(ring)}"
    assert "1.75" in ring["why"]

    # NCCL: ring all-reduce 2(N-1) steps; N=8 -> 14
    nccl_steps = _find_question(data["lessons"]["nccl"]["think"], "ring all-reduce 一共要走多少步")
    assert 2 * (8 - 1) == 14 and "14" in option_text(nccl_steps)

    # NCCL: per-rank bytes for N=8, S=128 MiB -> 224 MiB
    nccl_bytes = _find_question(data["lessons"]["nccl"]["quiz"], "每卡大约要发出多少字节")
    per_rank_mib = 2 * (8 - 1) / 8 * 128
    assert per_rank_mib == 224 and "224" in option_text(nccl_bytes)

    # CUDA: 32 threads x 4 B contiguous = 128 B = 4 x 32 B sectors
    cuda_sectors = _find_question(data["lessons"]["cuda"]["think"], "32 个线程各读 4 B")
    assert 32 * 4 / 32 == 4 and "4 个" in option_text(cuda_sectors)

    # Train: BF16 weight 2 + grad 2 + AdamW 12 = 16 B/param
    train_bpp = _find_question(data["lessons"]["train"]["think"], "参数状态大约占多少 B/参数")
    assert 2 + 2 + 12 == 16 and "16 B" in option_text(train_bpp)

    # Eval: n=100, p=0.5 -> 95% Wilson half-width ~ 9.6pp
    eval_ci = _find_question(data["lessons"]["eval"]["think"], "ClassEval 只有 100 道题")
    z, p, n = 1.959963984540054, 0.5, 100
    half_pp = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)) * 100
    assert abs(half_pp - 9.6) < 0.1, half_pp
    assert "约 ±10 个百分点" in option_text(eval_ci), f"eval CI answer should be ~10pp: {option_text(eval_ci)}"


def check_sim_units(data: dict) -> None:
    """The generated sim stdout must use decimal GB, not mislabeled GiB."""
    for ch in ("gpu", "train", "transformer", "engine", "vllm", "llamacpp", "eval", "lmcache", "mooncake", "hicache", "kveval"):
        out = data[ch].get("simOutput", "")
        assert "GB" in out, f"{ch}: simOutput should use GB"
        assert "GiB" not in out, f"{ch}: simOutput still contains GiB"
    assert "CPU 桌面" in data["gpu"]["simOutput"] and "CPU 服务器" in data["gpu"]["simOutput"]
    assert "fit 72GB" in data["train"]["simOutput"]
    assert "68.6 tok/s" in data["engine"]["simOutput"]


# The glossary must cover every exploration chapter, in reading order, and
# every term must actually appear in that chapter's own sources — this keeps
# the page a reference for what is taught, not an invented mini-dictionary.
GLOSSARY_CHAPTERS = chapters.CORE
GLOSSARY_MARKDOWN = {
    "kv": ("KV_CACHE_READING.md", "kv_cache.py", "steps.json"),
    "prefix": ("PREFIX_CACHE_READING.md", "prefix_cache_demo.py", "steps.prefix.json"),
    "paged": ("PAGED_ATTENTION_READING.md", "paged_attention.py", "steps.paged.json"),
}


def _norm_term(text: str) -> str:
    """Lowercase and drop punctuation/spaces so Q/K/V == QKV == qkv."""
    return re.sub(r"[^0-9a-z\u4e00-\u9fff\u0370-\u03ff]", "", (text or "").lower())


def _glossary_corpus(chapter: str) -> str:
    here = Path(__file__).resolve().parent
    if chapter in GLOSSARY_MARKDOWN:
        md, code, steps = GLOSSARY_MARKDOWN[chapter]
        return "\n".join([
            (EXAMPLES / md).read_text(encoding="utf-8"),
            (EXAMPLES / code).read_text(encoding="utf-8"),
            (here / steps).read_text(encoding="utf-8"),
        ])
    return (here / f"{chapter}.json").read_text(encoding="utf-8")


def check_glossary(data: dict) -> None:
    groups = data["glossary"].get("groups") or []
    ids = [g.get("id") for g in groups]
    assert ids == GLOSSARY_CHAPTERS, f"glossary groups: {ids} != {GLOSSARY_CHAPTERS}"
    extra = data["glossary"]["advancedGroups"]
    assert [g["id"] for g in extra] == chapters.TOPICS
    groups = groups + extra
    total = 0
    for group in groups:
        chapter = group["chapter"]
        assert chapter == group["id"]
        assert chapter in data, f"glossary: unknown chapter {chapter!r}"
        terms = group.get("terms") or []
        assert 8 <= len(terms) <= 18, f"glossary {chapter}: {len(terms)} terms"
        corpus = _norm_term(_glossary_corpus(chapter))
        seen = set()
        for term in terms:
            name = term.get("term", "").strip()
            desc = term.get("desc", "").strip()
            assert name and desc, f"glossary {chapter}: empty term/desc"
            assert len(name) <= 24, f"glossary {chapter}: term too long: {name!r}"
            assert len(desc) <= 110, f"glossary {chapter}: desc too long: {name!r}"
            assert name not in seen, f"glossary {chapter}: duplicate term {name!r}"
            seen.add(name)
            needles = [name] + list(term.get("aliases") or [])
            if not any(_norm_term(n) and _norm_term(n) in corpus for n in needles):
                raise AssertionError(
                    f"glossary {chapter}: {name!r} not found in that chapter's sources"
                )
            total += 1
    print(f"glossary  : {len(groups)} chapters, {total} terms")


def version_assets(web: Path, page_html: str | None = None) -> None:
    """Use a deterministic per-file cache key for local scripts and styles."""
    page = web / "index.html"
    original = page.read_text(encoding="utf-8")
    source = page_html if page_html is not None else original

    def version(match: re.Match) -> str:
        attr, path = match.groups()
        digest = hashlib.sha256((web / path).read_bytes()).hexdigest()[:12]
        # Preserve the date already recorded for this content across rebuilds.
        if re.search(rf'\?v=\d{{4}}-\d{{2}}-\d{{2}}-{digest}"$', match[0]):
            return match[0]
        return f'{attr}="{path}?v={date.today().isoformat()}-{digest}"'

    result = re.sub(r'(src|href)="((?:assets|data)/[^"?]+\.(?:js|css|zip))(?:\?v=[^"]*)?"', version, source)
    if result != original:
        page.write_text(result, encoding="utf-8")


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    pedagogy = json.loads((here / "pedagogy.json").read_text(encoding="utf-8"))
    data = {
        "chapterGroups": chapters.GROUPS,
        "overview": build_overview(),
        "kv": build_chapter(),
        "prefix": build_chapter("steps.prefix.json", think_source=None),
        "paged": build_chapter("steps.paged.json", think_source=None),
        "think": {"quiz": pedagogy["quiz"], "postTest": pedagogy["postTest"]},
        "attribution": pedagogy["attribution"],
        "synthesis": pedagogy["synthesis"],
        "reflect": pedagogy["reflect"],
        "lessons": pedagogy["lessons"],
        "anatomy": build_anatomy(),
        "train": build_train(),
        "net": build_net(),
        "nccl": build_nccl(),
        "cuda": build_cuda(),
        "ecn": build_ecn(),
        "gpu": build_gpu(),
        "npu": build_npu(),
        "transformer": build_transformer(),
        "opt": build_opt(),
        "engine": build_doc_sim("engine"),
        "vllm": build_engine_lab("vllm"),
        "sglang": build_engine_lab("sglang"),
        "llamacpp": build_engine_lab("llamacpp"),
        "eval": build_eval(),
        "lmcache": build_lmcache(),
        "mooncake": build_mooncake(),
        "hicache": build_doc_sim("hicache"),
        "kveval": build_kveval(),
        "glossary": build_glossary(),
        "math": copy.deepcopy(chapters.MATH),
        "deepseek": json.loads((WEB / "tools/deepseek.json").read_text(encoding="utf-8")),
    }
    for key in chapters.TOPICS:
        data[key] = build_doc_sim(key)
        data[key]["view"] = key
        validation.topic(key, data[key])
    for entry in chapters.CHAPTERS:
        if entry["type"] == "doc":
            ch = entry["view"]
            data["lessons"][ch] = data[ch]["lesson"]
    page = (WEB / "index.html").read_text(encoding="utf-8")
    page = chapters.topic_views(page)
    chapters.validate(data, page)
    page = chapters.navigation(page)
    math_lessons.build(data)
    check_question_bank(data)
    check_question_numbers(data)
    check_sim_units(data)
    check_glossary(data)
    validation.check_math(data["math"], {
        ch["view"] + ":" + key
        for ch in chapters.CHAPTERS
        for key in (ch["sections"] if ch["type"] == "doc" else [s["id"] for s in data[ch["view"]]["steps"]])
    })
    validation.check_anchors(data)
    validation.hicache(data)
    data["courseStats"] = validation.counts(data)
    validation.check_docs(data["courseStats"], data["glossary"])
    data["bankVersions"] = validation.bank_versions(data)
    trace = collect_traces.build()
    prefix = collect_traces.prefix_trace()
    paged = collect_traces.paged_trace()
    # Keep each lesson once. The browser reads the merged lessons mapping.
    for entry in chapters.CHAPTERS:
        if entry["type"] == "doc":
            del data[entry["view"]]["lesson"]
    (DATA / "data.js").write_text(
        "window.LK_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8"
    )
    (DATA / "traces.js").write_text(
        "window.LK_TRACES = "
        + json.dumps({"kv": trace, "prefix": prefix, "paged": paged}, ensure_ascii=False)
        + ";\n",
        encoding="utf-8",
    )
    math_lessons.workbook(data, DATA / "math-chapters.zip")
    version_assets(WEB, page)
    kv = data["kv"]
    print(f"data.js   : {len(kv['lines'])} lines, {len(kv['steps'])} steps")
    print(f"traces.js : kv source={trace['source']} steps={len(trace['steps'])} · "
          f"prefix scenarios={len(prefix['scenarios'])}")
    doc = [f"{ch}: {len(data['lessons'][ch]['think'])} think / {len(data[ch]['simOutput'].splitlines())} out"
           for ch in chapters.ORDER if "simOutput" in data[ch]]
    print("doc chapters:", " · ".join(doc))
    print("built:", ", ".join(s["id"] for s in kv["steps"]))


if __name__ == "__main__":
    main()
