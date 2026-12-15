#!/usr/bin/env python3
"""
Zero-dependency compiler for Ray Reading Notes.

Reads `data/notes.yml` and `data/taxonomy.json`, verifies every local folder/PDF
target, and generates:
  1. `assets/masthead-light.svg`, `assets/masthead-dark.svg`, and `assets/ui/*.svg`
  2. `README.md` (Pure Editorial Print Sheet layout with collapsible <details>)
  3. `TOPICS.md` (Topic-grouped companion index)

Usage:
    python3 scripts/build.py
"""

from __future__ import annotations

import html
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
DATA_YML_PATH = ROOT / "data" / "notes.yml"
TAXONOMY_PATH = ROOT / "data" / "taxonomy.json"
README_PATH = ROOT / "README.md"
TOPICS_PATH = ROOT / "TOPICS.md"
ASSETS_DIR = ROOT / "assets"
ASSETS_UI_DIR = ASSETS_DIR / "ui"

SITE_URL = "https://0917ray.github.io/reading-notes/"
REPO_URL = "https://github.com/0917Ray/Reading_Notes"
STAR_HISTORY_TOKEN = (
    "Rem6KGfYL_ao-FtXSBSjqGDVkN39KJ7vHb0aGKwL236ZpMNdy7uMBXJ7fLVxRMx7q6vs9sxvaInXIhpO8yUhVOunUFx4-8"
    "JPYOmCzlQ9rW-2T2-lBSBbt8E6ksqI-Q9lq5EQjQPU_duEg4Loe2pfIkwUquDmJcgqtJg0rEd6hREKUeRAhLrJlhaqLIwf"
)


def unquote(val: str) -> Any:
    s = val.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        inner = s[1:-1]
        return inner.replace('\\"', '"').replace("\\\\", "\\")
    if s == "true":
        return True
    if s == "false":
        return False
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    return s


def parse_records_yml(yml_text: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    active_list_key: str | None = None
    active_block_key: str | None = None
    block_indent: int | None = None
    block_lines: list[str] = []

    def flush_block() -> None:
        nonlocal active_block_key, block_indent, block_lines
        if current is not None and active_block_key is not None:
            current[active_block_key] = "\n".join(block_lines).strip()
        active_block_key = None
        block_indent = None
        block_lines = []

    for raw_line in yml_text.splitlines():
        if active_block_key is not None:
            if not raw_line.strip():
                block_lines.append("")
                continue
            leading = len(raw_line) - len(raw_line.lstrip(" "))
            if leading >= (block_indent or 4):
                if block_indent is None:
                    block_indent = leading
                block_lines.append(raw_line[block_indent:])
                continue
            flush_block()

        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        leading = len(raw_line) - len(raw_line.lstrip(" "))
        if leading == 0 and raw_line.startswith("- "):
            active_list_key = None
            current = {}
            records.append(current)
            rest = raw_line[2:].strip()
            if ":" in rest:
                k, v = rest.split(":", 1)
                current[k.strip()] = unquote(v)
            continue

        if current is None:
            continue

        if stripped.startswith("- ") and active_list_key is not None and leading >= 2:
            current[active_list_key].append(unquote(stripped[2:]))
            continue

        active_list_key = None
        if ":" in stripped:
            k, v = stripped.split(":", 1)
            key = k.strip()
            val = v.strip()
            if val == "|":
                active_block_key = key
                block_indent = None
                block_lines = []
            elif val == "":
                active_list_key = key
                current[key] = []
            else:
                current[key] = unquote(val)

    flush_block()
    return records


def encode_rel_path(rel_path: str) -> str:
    return "/".join(quote(seg, safe="") for seg in rel_path.split("/"))


# Calibrated 15px/16px SVG text advance widths (per 100px) in SF Pro Text / Segoe UI / Helvetica
CHAR_ADVANCE_500: dict[str, float] = {
    "0": 63.2, "1": 46.5, "2": 60.1, "3": 62.5, "4": 64.3, "5": 61.8, "6": 63.6, "7": 56.6, "8": 64.2, "9": 63.6,
    "A": 67.7, "B": 65.3, "C": 70.8, "D": 71.8, "E": 58.9, "F": 56.5, "G": 73.5, "H": 74.0, "I": 26.9, "J": 54.3,
    "K": 65.9, "L": 56.0, "M": 86.9, "N": 73.5, "O": 76.0, "P": 63.2, "Q": 76.0, "R": 65.1, "S": 63.4, "T": 62.7,
    "U": 72.9, "V": 67.4, "W": 96.6, "X": 68.0, "Y": 65.7, "Z": 65.1, "a": 54.9, "b": 61.0, "c": 55.3, "d": 61.0,
    "e": 56.6, "f": 36.1, "g": 60.5, "h": 58.8, "i": 24.5, "j": 24.5, "k": 54.7, "l": 25.1, "m": 87.5, "n": 58.2,
    "o": 58.4, "p": 60.6, "q": 60.6, "r": 38.3, "s": 52.2, "t": 36.4, "u": 58.2, "v": 54.0, "w": 78.3, "x": 52.7,
    "y": 54.5, "z": 53.2, " ": 25.7, "-": 46.0, "_": 58.2, ".": 29.8, "/": 30.0, ":": 29.8, "&": 70.6, "(": 38.1,
    ")": 38.1, "[": 38.1, "]": 38.1, "'": 24.5, "’": 24.5, "+": 60.0, "↗": 75.9,
}
CHAR_ADVANCE_600: dict[str, float] = {
    "0": 65.1, "1": 48.0, "2": 61.5, "3": 64.0, "4": 65.6, "5": 63.2, "6": 65.2, "7": 57.7, "8": 65.9, "9": 65.2,
    "A": 69.7, "B": 66.6, "C": 71.8, "D": 72.5, "E": 59.8, "F": 57.3, "G": 74.1, "H": 75.4, "I": 28.5, "J": 56.5,
    "K": 67.7, "L": 57.0, "M": 88.0, "N": 74.4, "O": 76.6, "P": 64.5, "Q": 76.6, "R": 66.5, "S": 64.7, "T": 63.5,
    "U": 73.6, "V": 69.0, "W": 98.0, "X": 69.7, "Y": 67.5, "Z": 65.5, "a": 56.1, "b": 62.4, "c": 56.3, "d": 62.4,
    "e": 57.5, "f": 37.7, "g": 61.8, "h": 60.2, "i": 25.8, "j": 25.7, "k": 56.7, "l": 26.6, "m": 89.6, "n": 59.7,
    "o": 59.4, "p": 61.9, "q": 61.9, "r": 40.1, "s": 53.6, "t": 38.0, "u": 59.7, "v": 55.4, "w": 80.7, "x": 54.7,
    "y": 56.4, "z": 54.2, " ": 25.0, "-": 46.5, "_": 59.7, ".": 31.5, "/": 31.3, ":": 31.5, "&": 71.8, "(": 39.8,
    ")": 39.8, "[": 39.8, "]": 39.8, "'": 25.5, "’": 25.5, "+": 61.0, "↗": 77.1,
}


def measure_text_px(text: str, font_size: float, weight: int = 500) -> float:
    table = CHAR_ADVANCE_600 if weight >= 600 else CHAR_ADVANCE_500
    total_100 = sum(table.get(ch, 58.0) for ch in text)
    return (total_100 / 100.0) * font_size


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def group_wrap_tokens(label: str) -> list[str]:
    raw = label.split(" ")
    if len(raw) <= 1:
        return [label]
    tokens: list[str] = []
    for part in raw:
        if not part:
            continue
        if tokens and part in {"&", "↗"}:
            tokens[-1] = f"{tokens[-1]} {part}"
        else:
            tokens.append(part)
    return tokens


def build_inline_text_svg(
    label: str,
    *,
    dark: bool,
    role: str = "glaze",
    weight: int = 500,
    font_size: float = 16.0,
    underline: bool = True,
    mono: bool = False,
) -> tuple[str, int, int]:
    if role == "focal":
        fg = "#CC95A1" if dark else "#971B49"
        rule = ""
    else:
        fg = "#35B8BC" if dark else "#02797C"
        rule = "rgba(53,184,188,0.38)" if dark else "rgba(2,121,124,0.32)"

    if mono:
        font_family = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace"
        text_w = len(label) * font_size * 0.61
    else:
        font_family = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
        text_w = measure_text_px(label, font_size, weight=weight)

    height = 22
    width = max(10, int(math.ceil(text_w + 1.0)))
    baseline_y = 15.8
    underline_el = (
        f'<line x1="0" y1="19.0" x2="{text_w:.1f}" y2="19.0" stroke="{rule}" stroke-width="1"/>'
        if (underline and rule)
        else ""
    )
    text_esc = html.escape(label, quote=True)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{text_esc}">'
        f'<text x="0" y="{baseline_y}" fill="{fg}" font-family="{font_family}" '
        f'font-size="{font_size}" font-weight="{weight}">{text_esc}</text>'
        f"{underline_el}"
        f"</svg>\n"
    )
    return svg, width, height


class InlineSvgRegistry:
    def __init__(self) -> None:
        self.dims: dict[str, tuple[int, int]] = {}

    def ensure_pair(
        self,
        key: str,
        label: str,
        *,
        role: str = "glaze",
        weight: int = 500,
        font_size: float = 16.0,
        underline: bool = True,
        mono: bool = False,
    ) -> tuple[str, int, int]:
        if key not in self.dims:
            svg_l, width, height = build_inline_text_svg(
                label, dark=False, role=role, weight=weight, font_size=font_size, underline=underline, mono=mono
            )
            svg_d, _, _ = build_inline_text_svg(
                label, dark=True, role=role, weight=weight, font_size=font_size, underline=underline, mono=mono
            )
            (ASSETS_UI_DIR / f"{key}-light.svg").write_text(svg_l, encoding="utf-8")
            (ASSETS_UI_DIR / f"{key}-dark.svg").write_text(svg_d, encoding="utf-8")
            self.dims[key] = (width, height)
        w, h = self.dims[key]
        return key, w, h

    def link(
        self,
        key: str,
        label: str,
        href: str,
        *,
        weight: int = 500,
        font_size: float = 16.0,
        underline: bool = True,
        mono: bool = False,
        wrappable: bool = False,
    ) -> str:
        href_esc = html.escape(href, quote=True)
        tokens = group_wrap_tokens(label) if wrappable else [label]
        parts: list[str] = []
        for idx, tok in enumerate(tokens):
            tok_key = key if len(tokens) == 1 else f"{key}-{idx}"
            k, w, h = self.ensure_pair(
                tok_key, tok, role="glaze", weight=weight, font_size=font_size, underline=underline, mono=mono
            )
            alt = html.escape(tok, quote=True)
            parts.append(
                f"<picture>"
                f'<source media="(prefers-color-scheme: dark)" srcset="assets/ui/{k}-dark.svg">'
                f'<img alt="{alt}" src="assets/ui/{k}-light.svg" width="{w}" height="{h}" align="absmiddle">'
                f"</picture>"
            )
        return f'<a href="{href_esc}">{" ".join(parts)}</a>'

    def badge_text(self, text_short: str, *, font_size: float = 16.0, parens: bool = True) -> str:
        if not text_short:
            return ""
        label = f"({text_short})" if parens else text_short
        p_tag = "p" if parens else "np"
        key = f"badge-{slugify(text_short)}-{p_tag}-{int(font_size * 10)}"
        k, w, h = self.ensure_pair(key, label, role="focal", weight=600, font_size=font_size, underline=False)
        alt = html.escape(label, quote=True)
        return (
            f" <picture>"
            f'<source media="(prefers-color-scheme: dark)" srcset="assets/ui/{k}-dark.svg">'
            f'<img alt="{alt}" src="assets/ui/{k}-light.svg" width="{w}" height="{h}" align="absmiddle">'
            f"</picture>"
        )


def build_masthead_svg(notes: list[dict[str, Any]], topics_meta: list[dict[str, str]], dark: bool) -> str:
    if dark:
        bg = "#0C1415"
        hairline = "#1E3133"
        glaze = "#35B8BC"
        glaze_deep = "#68D3D6"
        focal = "#CC95A1"
        ink_strong = "#F0F7F7"
        ink_body = "#BDD0D1"
        ink_muted = "#829D9F"
    else:
        bg = "#FFFFFF"
        hairline = "#E3EDED"
        glaze = "#02797C"
        glaze_deep = "#004E51"
        focal = "#971B49"
        ink_strong = "#0C1B1C"
        ink_body = "#324648"
        ink_muted = "#60787A"

    meta_right = html.escape(f"{len(notes)} Note Series  ·  Courses · Textbooks · Cheat Sheets  ·  LaTeX & Code", quote=True)
    active_topics = [
        tm["en"]
        for tm in topics_meta
        if any(tm["id"] in (n.get("topics") or []) for n in notes)
    ]
    topics_line = html.escape("   ·   ".join(active_topics), quote=True)
    font_stack = "Sora, -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="920" height="212" viewBox="0 0 920 212" role="img" aria-label="Ray Reading Notes">
  <rect width="920" height="212" fill="{bg}"/>
  <rect x="0" y="0" width="920" height="3" fill="{glaze}"/>
  <line x1="0" y1="45" x2="920" y2="45" stroke="{hairline}" stroke-width="1"/>

  <text x="28" y="28" font-family="{font_stack}" font-size="15" font-weight="700" letter-spacing="-0.4">
    <tspan fill="{glaze}">R\\</tspan>
    <tspan dx="6" fill="{ink_strong}" font-weight="600">Reading Notes</tspan>
  </text>

  <text x="892" y="27.5" text-anchor="end" font-family="{font_stack}" font-size="12" font-weight="500" fill="{ink_muted}">
    <tspan fill="{focal}" font-size="9.5" dy="-0.5">●</tspan>
    <tspan dx="5" dy="0.5">{meta_right}</tspan>
  </text>

  <text x="28" y="100" font-family="{font_stack}" font-size="33" font-weight="700" letter-spacing="-0.9" fill="{ink_strong}">Ray Reading Notes</text>
  <text x="28" y="133" font-family="{font_stack}" font-size="14.2" font-weight="400" fill="{ink_body}">Systematic LaTeX lecture notes, textbook derivations, LLM tutorials from scratch, and formula cheat sheets.</text>

  <line x1="0" y1="164" x2="920" y2="164" stroke="{hairline}" stroke-width="1"/>
  <text x="28" y="191" font-family="{font_stack}" font-size="11" font-weight="700" letter-spacing="1.1" fill="{glaze_deep}">TAXONOMY</text>
  <text x="114" y="191" font-family="{font_stack}" font-size="12.2" font-weight="500" fill="{ink_muted}">{topics_line}</text>

  <rect x="0" y="209" width="920" height="3" fill="{glaze}"/>
</svg>
"""


def prepare_svg_dirs(notes: list[dict[str, Any]], topics_meta: list[dict[str, str]]) -> None:
    if ASSETS_DIR.exists():
        shutil.rmtree(ASSETS_DIR)
    ASSETS_UI_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "masthead-light.svg").write_text(build_masthead_svg(notes, topics_meta, dark=False), encoding="utf-8")
    (ASSETS_DIR / "masthead-dark.svg").write_text(build_masthead_svg(notes, topics_meta, dark=True), encoding="utf-8")


def generate_readme(
    notes: list[dict[str, Any]],
    topics_meta: list[dict[str, str]],
    formats_meta: list[dict[str, str]],
    ui: InlineSvgRegistry,
) -> str:
    by_format: dict[str, list[dict[str, Any]]] = {fm["id"]: [] for fm in formats_meta}
    for n in notes:
        by_format.setdefault(str(n["format"]), []).append(n)

    # 1. By Topic Table
    topic_rows = []
    for tm in topics_meta:
        tid = tm["id"]
        matched = [n for n in notes if tid in (n.get("topics") or [])]
        if matched:
            anchor = slugify(tid)
            scope = tm.get("desc", "").strip().rstrip(".")
            notes_md = " · ".join(
                ui.link(f"note-{n['id']}", n["short"], f"#{n['id']}", weight=500, font_size=16.0)
                for n in matched
            )
            topic_link = ui.link(
                f"topic-{anchor}", tm["en"], f"TOPICS.md#{anchor}", weight=600, font_size=16.0, wrappable=True
            )
            topic_rows.append(f"| {topic_link} | {scope} | {notes_md} |")
    topic_table = "\n".join(topic_rows)

    # 2. By Format Quick Index
    format_lines = []
    for fm in formats_meta:
        fid = fm["id"]
        items = by_format.get(fid, [])
        if not items:
            continue
        f_anchor = f"format-{slugify(fid)}"
        f_link = ui.link(f"format-{slugify(fid)}", fm["heading"], f"#{f_anchor}", weight=600, font_size=16.0)
        unit = fm["unit_singular"] if len(items) == 1 else fm["unit_plural"]
        count_label = f"{len(items)} {unit}"

        item_links = []
        for item in items:
            n_link = ui.link(f"note-{item['id']}", item["short"], f"#{item['id']}", weight=500, font_size=16.0)
            status_inline = ui.badge_text(str(item.get("status_badge") or ""), font_size=15.5, parens=False)
            inst_short = item.get("institution_short", "")
            meta_part = f"({inst_short}{status_inline})" if status_inline else f"*({inst_short})*"
            item_links.append(f"{n_link} {meta_part}")
        format_lines.append(f"- {f_link} · *{count_label}* — " + " · ".join(item_links))
    format_index_md = "\n".join(format_lines)

    # 3. Notes by Format Sections with Collapsible <details>
    format_sections = []
    for fm in formats_meta:
        fid = fm["id"]
        items = by_format.get(fid, [])
        if not items:
            continue
        f_anchor = f"format-{slugify(fid)}"
        entries_md = []
        for n in items:
            status_inline = ui.badge_text(str(n.get("status_badge") or ""), font_size=16.0)
            topic_chips = " ".join(f"`{tp}`" for tp in (n.get("topics") or []))

            links = []
            if n.get("folder_path"):
                folder_href = encode_rel_path(str(n["folder_path"]))
                links.append(ui.link("action-notes", "Notes", folder_href, weight=500, font_size=16.0))
            if n.get("pdf_path"):
                pdf_href = encode_rel_path(str(n["pdf_path"]))
                pdf_lbl = str(n.get("pdf_label") or "PDF")
                links.append(ui.link(f"action-{slugify(pdf_lbl)}", pdf_lbl, pdf_href, weight=500, font_size=16.0))
            if n.get("extra_path"):
                ex_href = encode_rel_path(str(n["extra_path"]))
                ex_lbl = str(n.get("extra_label") or "Supplement")
                links.append(ui.link(f"action-{slugify(ex_lbl)}", ex_lbl, ex_href, weight=500, font_size=16.0))
            if n.get("source_url"):
                src_lbl = str(n.get("source_label") or "Source")
                links.append(ui.link(f"action-{slugify(src_lbl)}", src_lbl, str(n["source_url"]), weight=500, font_size=16.0))
            links_str = f" · {' · '.join(links)}" if links else ""

            teaser_html = html.escape(str(n.get("teaser") or "Scope & contents"), quote=False)
            authors_str = str(n.get("authors") or "")
            summary_md = str(n.get("summary") or "")

            quote_lines = [f"  > **Instructors / Authors:** {authors_str}"]
            if topic_chips:
                quote_lines.extend(["  >", f"  > **Topics:** {topic_chips} · **Format:** `{n['format']}`"])
            if summary_md:
                quote_lines.extend(["  >", f"  > {summary_md}"])
            quote_block = "\n".join(quote_lines)

            entry = (
                f'<a id="{n["id"]}"></a>\n'
                f"- **{n['short']}** · *{n['title']}* · **{n['venue_label']}**{status_inline}{links_str}\n"
                f"  <details>\n"
                f"  <summary>Details · <i>{teaser_html}</i></summary>\n\n"
                f"{quote_block}\n\n"
                f"  </details>"
            )
            entries_md.append(entry)

        sec = f'<a id="{f_anchor}"></a>\n\n### {fm["heading"]}\n\n' + "\n\n".join(entries_md)
        format_sections.append(sec)

    notes_by_format_md = "\n\n".join(format_sections)

    nav_bar = " · ".join([
        ui.link("nav-explorer", "Interactive Web Explorer ↗", SITE_URL, weight=600, font_size=16.0),
        ui.link("nav-cite", "Citation", "#citation", weight=600, font_size=16.0),
        ui.link("nav-topic", "By Topic", "#by-topic", weight=600, font_size=16.0),
        ui.link("nav-format", "By Format", "#by-format", weight=600, font_size=16.0),
        ui.link("nav-notes", "Notes", "#notes-by-format", weight=600, font_size=16.0),
        ui.link("nav-stars", "Star History", "#star-history", weight=600, font_size=16.0),
    ])
    explorer_inline = ui.link("inline-explorer", "Ray Reading Notes Web Explorer", SITE_URL, weight=600, font_size=16.0)
    topics_doc_inline = ui.link("inline-topics-md", "TOPICS.md", "TOPICS.md", weight=600, font_size=16.0)
    notes_yml_inline = ui.link("inline-notes-yml", "data/notes.yml", "data/notes.yml", weight=500, font_size=14.5, mono=True)
    site_inline = ui.link("inline-website", "interactive reading notes page", SITE_URL, weight=500, font_size=16.0)

    return f"""<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/masthead-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/masthead-light.svg">
  <img alt="Ray Reading Notes" src="assets/masthead-light.svg" width="100%">
</picture>

<br>

[![Interactive Explorer](https://img.shields.io/badge/Interactive_Explorer-Website_%E2%86%97-971B49?style=flat-square&labelColor=0C1B1C)]({SITE_URL})
[![Notes](https://img.shields.io/badge/Notes-LaTeX_%26_Jupyter-02797C?style=flat-square&labelColor=0C1B1C)](#notes-by-format)
[![GitHub stars](https://img.shields.io/github/stars/0917Ray/Reading_Notes?style=flat-square&label=Stars&labelColor=0C1B1C&color=004E51)]({REPO_URL}/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/0917Ray/Reading_Notes?style=flat-square&label=Updated&labelColor=0C1B1C&color=324648)]({REPO_URL}/commits/main)
[![Contact](https://img.shields.io/badge/Contact-changrui0917%40gmail.com-60787A?style=flat-square&labelColor=0C1B1C)](mailto:changrui0917@gmail.com)

{nav_bar}

</div>

---

## Citation

If these LaTeX study notes or code tutorials help your learning or teaching, please consider citing or starring the repository:

```bibtex
@misc{{fang2026readingnotes,
  title        = {{Ray Reading Notes: Systematic LaTeX Notes on Machine Learning, Optimization, Statistics, and LLMs}},
  author       = {{Changrui Fang}},
  year         = {{2026}},
  howpublished = {{\\url{{{REPO_URL}}}}}
}}
```

---

## Browse & Taxonomy

> **Interactive Multi-Axis Filter:** Visit the {explorer_inline} to filter simultaneously across **topics**, **formats** (Courses / Textbooks / Tutorials), and **status**, or switch between **EN / 中文**. Inevitably there may be typos in the notes — corrections and discussions are always welcome (`changrui0917@gmail.com`).

### By Topic

See {topics_doc_inline} for the complete topic-grouped index.

| Topic | Scope & Coverage | Note Series |
| :--- | :--- | :--- |
{topic_table}

### By Format

{format_index_md}

---

## Notes by Format

{notes_by_format_md}

---

## Star History

<a href="https://www.star-history.com/?repos=0917Ray%2FReading_Notes&type=timeline&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=0917Ray/Reading_Notes&type=timeline&theme=dark&legend=top-left&sealed_token={STAR_HISTORY_TOKEN}" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=0917Ray/Reading_Notes&type=timeline&legend=top-left&sealed_token={STAR_HISTORY_TOKEN}" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=0917Ray/Reading_Notes&type=timeline&legend=top-left&sealed_token={STAR_HISTORY_TOKEN}" />
 </picture>
</a>

---

## Updating & Maintenance

All note series metadata live in {notes_yml_inline}.
Run `python3 scripts/build.py` after adding or updating lecture PDFs to regenerate `README.md`, `TOPICS.md`, and SVG typographic assets alongside the {site_inline}.
"""


def generate_topics_md(notes: list[dict[str, Any]], topics_meta: list[dict[str, str]]) -> str:
    sections = []
    for tm in topics_meta:
        tid = tm["id"]
        matched = [n for n in notes if tid in (n.get("topics") or [])]
        if not matched:
            continue
        anchor = slugify(tid)
        items = []
        for n in matched:
            status = f", {n['status_badge']}" if n.get("status_badge") else ""
            folder_href = encode_rel_path(str(n["folder_path"]))
            items.append(
                f"- [**{n['short']}**](README.md#{n['id']}) (*{n['title']}*, {n['venue_label']}{status}) — "
                f"{n['teaser']}. ([Folder]({folder_href}))"
            )
        sec = (
            f'<a id="{anchor}"></a>\n\n'
            f"## {tm['en']}\n\n"
            f"{tm.get('desc', '')}\n\n"
            + "\n".join(items)
        )
        sections.append(sec)

    body = "\n\n".join(sections)
    return f"""# Topics in Ray Reading Notes

Topic-oriented index generated automatically from [`data/notes.yml`](data/notes.yml). You can also filter across multiple topics and formats interactively on the [Ray Reading Notes Website]({SITE_URL}).

{body}
"""


def verify_paths(notes: list[dict[str, Any]]) -> None:
    for n in notes:
        for key in ("folder_path", "pdf_path", "extra_path"):
            rel = str(n.get(key) or "").strip()
            if rel and not (ROOT / rel).exists():
                raise FileNotFoundError(f"Missing path for {n['id']}.{key}: {ROOT / rel}")


def main() -> None:
    taxonomy = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
    notes = parse_records_yml(DATA_YML_PATH.read_text(encoding="utf-8"))
    verify_paths(notes)

    topics_list: list[dict[str, str]] = list(taxonomy.get("topics", []))
    formats_list: list[dict[str, str]] = list(taxonomy.get("formats", []))

    prepare_svg_dirs(notes, topics_list)
    ui = InlineSvgRegistry()
    README_PATH.write_text(generate_readme(notes, topics_list, formats_list, ui), encoding="utf-8")
    TOPICS_PATH.write_text(generate_topics_md(notes, topics_list), encoding="utf-8")
    print(f"Built {len(notes)} note series -> README.md, TOPICS.md, and {len(ui.dims) * 2 + 2} SVGs in assets/.")


if __name__ == "__main__":
    main()
