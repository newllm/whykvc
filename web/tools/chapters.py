"""Validate the ordered chapter registry and render static navbar markup."""
import json
import re
from html import escape
from pathlib import Path

REGISTRY = json.loads(Path(__file__).with_name("chapters.json").read_text(encoding="utf-8"))
GROUPS = [g for g in REGISTRY if g["id"] != "algorithms"]
ALGORITHM_GROUP, = [g for g in REGISTRY if g["id"] == "algorithms"]
ALGORITHM_KEYS = ALGORITHM_GROUP["sections"]
MATH = json.loads(Path(__file__).with_name(ALGORITHM_GROUP["source"]).read_text(encoding="utf-8"))
ALGORITHMS = [
    dict(view="algo-" + item["id"], title=item["title"], group=g["title"], type="doc",
         sections=ALGORITHM_KEYS, goal=item["question"], requires=[])
    for g in MATH for item in g["items"]
]
CHAPTERS = [ch for group in GROUPS for ch in group["chapters"]]
ORDER = [ch["view"] for ch in CHAPTERS]
TOPICS = [ch["view"] for group in GROUPS if group["id"] == "professional" for ch in group["chapters"]]
CORE = [ch for ch in ORDER if ch not in TOPICS]


def validate(data, page):
    group_ids = [g["id"] for g in GROUPS]
    assert len(set(group_ids)) == len(group_ids), "Duplicate menu group"
    assert len(set(ORDER)) == len(ORDER), "Duplicate chapter"
    assert set(ORDER) == set(data["lessons"]), "Registry and lessons disagree"
    pending = {ch["view"]: set(ch["requires"]) for ch in CHAPTERS}
    while pending:
        ready = {key for key, deps in pending.items() if not deps}
        assert ready, f"Missing or circular chapter prerequisites: {pending}"
        pending = {key: deps - ready for key, deps in pending.items() if key not in ready}
    for group in GROUPS:
        assert re.fullmatch("[a-z][a-z0-9]*", group["id"]) and group["chapters"], group
    for ch in CHAPTERS:
        key = ch["view"]
        assert re.fullmatch("[a-z][a-z0-9]*", key) and ch["title"] and ch["note"] and ch["menu"], key
        assert ch["type"] in ("doc", "code"), key
        assert ch["level"] in ("入门", "进阶", "深入") and ch["minutes"] > 0 and ch["goal"], key
        source = data[key]
        required = [f"view-{key}", f"stepnav-{key}"]
        if ch["type"] == "doc":
            required.extend([f"{key}-main", f"{key}-body"])
            sections = ch["sections"]
            assert sections and len(sections) == len(set(sections)), key
            for section in sections:
                assert section in source or section in source.get("sections", {}), f"{key}.{section}"
            assert all(item.get("section", sections[0]) in sections for item in ch["menu"]), key
        else:
            assert source["steps"] and "sections" not in ch, key
        for name in required:
            assert page.count(f'id="{name}"') == 1, f"Missing or duplicate element: {name}"


def render_menu(group):
    title = escape(group["title"])
    lines = [
        f'        <div role="group" aria-label="{title}" data-course>',
        f'          <span class="nav-heading">{title}</span>',
    ]
    for ch in group["chapters"]:
        for item in ch["menu"]:
            view = ch["view"]
            step = ""
            if "section" in item:
                number = ch["sections"].index(item["section"]) + 1
                step = f' data-step="{number}"'
            short = escape(item["short"])
            label = escape(item.get("title", ch["title"]))
            note = escape(item["description"])
            lines.append(
                f'          <button type="button" role="menuitem" data-view="{view}"{step} '
                f'data-short="{short}" title="{note}" aria-current="false">{label}</button>'
            )
    return "\n".join(lines + ["        </div>"])


def topic_views(page):
    start, end = "  <!-- topics:start -->", "  <!-- topics:end -->"
    assert page.count(start) == page.count(end) == 1 and page.index(start) < page.index(end)
    views = []
    for key in TOPICS + [c["view"] for c in ALGORITHMS]:
        assert re.fullmatch("[a-z][a-z0-9-]*", key)
        views.append(f"""  <section class="view" id="view-{key}">
    <div class="chapter doc-chapter">
      <aside class="stepnav" id="stepnav-{key}"></aside>
      <div class="doc-main" id="{key}-main"><div class="workshop" id="{key}-body"></div></div>
    </div>
  </section>""")
    return page[:page.index(start)] + "\n".join([start, *views, end]) + page[page.index(end) + len(end):]


def navigation(page):
    start = "    <!-- chapters:start -->"
    end = "    <!-- chapters:end -->"
    assert page.count(start) == page.count(end) == 1 and page.index(start) < page.index(end)
    menus = "\n".join(render_menu(g) for g in GROUPS if g["id"] != "professional")
    return page[:page.index(start)] + start + "\n" + menus + "\n" + page[page.index(end):]
