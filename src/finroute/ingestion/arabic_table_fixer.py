"""Conservative RTL post-processing for Docling's HTML table output."""

from __future__ import annotations

import re
from html import escape, unescape
from html.parser import HTMLParser

_ARABIC = re.compile(r"[\u0600-\u06ff]")
_LATIN = re.compile(r"[A-Za-z]")
_NUMERIC_ONLY = re.compile(r"^[0-9\u0660-\u0669.,/%+\-–—()\[\]\s:*]+$")


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.caption = ""
        self.rows: list[list[tuple[str, dict[str, str], str]]] = []
        self._row: list[tuple[str, dict[str, str], str]] | None = None
        self._cell: tuple[str, dict[str, str], list[str]] | None = None
        self._caption = False
        self._caption_parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if tag == "caption":
            self._caption = True
            self._caption_parts = []
        elif tag == "tr":
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell = (tag, attrs_dict, [])

    def handle_endtag(self, tag):
        if tag == "caption":
            self._caption = False
            self.caption = "".join(self._caption_parts).strip()
        elif tag in {"td", "th"} and self._cell is not None and self._row is not None:
            cell_tag, attrs, parts = self._cell
            self._row.append((cell_tag, attrs, "".join(parts).strip()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._caption:
            self._caption_parts.append(data)
        elif self._cell is not None:
            self._cell[2].append(data)


def _repair_cell(value: str) -> str:
    text = unescape(value).strip()
    if not text or not _ARABIC.search(text) or _NUMERIC_ONLY.fullmatch(text):
        return text
    if len(_LATIN.findall(text)) > 3:
        return text
    words = text.split()
    if len(words) < 2:
        return text
    repaired = " ".join(reversed(words))
    if ")" in repaired and "(" in repaired and repaired.find(")") < repaired.find("("):
        repaired = repaired.translate(str.maketrans("()", ")("))
    return repaired


def fix_arabic_table_html(table_html: str) -> str:
    """Reverse cell order and Arabic word order only for Arabic-dominant tables.

    Non-table, empty, and non-Arabic input is returned unchanged.
    """
    if not table_html or not _ARABIC.search(table_html):
        return table_html
    parser = _TableParser()
    try:
        parser.feed(table_html)
    except Exception:
        return table_html
    if not parser.rows:
        return table_html

    all_cell_text = " ".join(cell[2] for row in parser.rows for cell in row)
    if len(_ARABIC.findall(all_cell_text)) <= len(_LATIN.findall(all_cell_text)):
        return table_html

    rendered = ["<table>"]
    if parser.caption:
        rendered.append(f"<caption>{escape(parser.caption)}</caption>")
    rendered.append("<tbody>")
    for row in parser.rows:
        rendered.append("<tr>")
        for tag, attrs, text in reversed(row):
            preserved = "".join(
                f' {name}="{escape(value or "", quote=True)}"'
                for name, value in attrs.items()
                if not name.lower().startswith("on")
            )
            fixed = _repair_cell(text)
            if _ARABIC.search(fixed) and "dir" not in attrs:
                preserved += ' dir="rtl"'
            rendered.append(f"<{tag}{preserved}>{escape(fixed)}</{tag}>")
        rendered.append("</tr>")
    rendered.extend(("</tbody>", "</table>"))
    return "".join(rendered)

