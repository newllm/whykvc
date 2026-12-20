"""Validate the ordered chapter registry and render static navbar markup."""
import json
import re
from html import escape
from pathlib import Path

GROUPS = json.loads(Path(__file__).with_name("chapters.json").read_text(encoding="utf-8"))
CHAPTERS = [ch for group in GROUPS for ch in group["chapters"]]
ORDER = [ch["view"] for ch in CHAPTERS]


def validate(data, page):
    group_ids = [g["id"] for g in GROUPS]
    assert len(set(group_ids)) == len(group_ids), "Duplicate menu group"
    assert len(set(ORDER)) == len(ORDER), "Duplicate chapter"
    assert set(ORDER) == set(data["lessons"]), "Registry and lessons disagree"
    for group in GROUPS:
        assert re.fullmatch("[a-z][a-z0-9]*", group["id"]) and group["chapters"], group
    for ch in CHAPTERS:
        key = ch["view"]
        assert re.fullmatch("[a-z][a-z0-9]*", key) and ch["title"] and ch["note"] and ch["menu"], key
        assert ch["type"] in ("doc", "code"), key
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
    menu = "menu-" + group["id"]
    lines = [
        '    <div class="nav-group" data-nav-group>',
        f'      <button class="nav-trigger" data-nav-trigger aria-haspopup="menu" aria-expanded="false" aria-controls="{menu}">',
        f'        <span data-nav-label>{title}</span><span class="caret" aria-hidden="true">▾</span>',
        '      </button>',
        f'      <div class="nav-menu" id="{menu}" role="menu" aria-label="{title}" hidden>',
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
            lines.extend([
                f'        <button type="button" role="menuitem" data-view="{view}"{step} data-short="{short}" aria-current="false">',
                f'          <span class="nav-item-title">{label}</span>',
                f'          <span class="nav-item-sub">{note}</span>',
                '        </button>',
            ])
    return "\n".join(lines + ["      </div>", "    </div>"])


def navigation(page):
    start = "    <!-- chapters:start -->"
    end = "    <!-- chapters:end -->"
    assert page.count(start) == page.count(end) == 1 and page.index(start) < page.index(end)
    menus = "\n".join(render_menu(g) for g in GROUPS)
    return page[:page.index(start)] + start + "\n" + menus + "\n" + page[page.index(end):]
