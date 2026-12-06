"""Decide which extracted pages need image-based VLM review.

No OCR engine is used. Sparse pages and Arabic pages with dense numeric content
are routed to VLM using a rendered page image; figure crops are handled as
separate VLM inputs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser

from finroute.core.config import (
    ARABIC_NUMBER_DENSITY_THRESHOLD,
    LOW_TEXT_CHAR_THRESHOLD,
    USE_VLM_FOR_ARABIC_NUMBER_DENSE_PAGES,
    USE_VLM_FOR_LOW_TEXT_PAGES,
)

_ARABIC = re.compile(r"[\u0600-\u06ff]")
_LATIN = re.compile(r"[A-Za-z]")
_NUMBER = re.compile(r"(?<!\w)[0-9\u0660-\u0669]+(?:[.,/٫٬][0-9\u0660-\u0669]+)*%?[٪]?(?!\w)")
_DIGIT_TRANSLATION = str.maketrans({
    **dict(zip("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")),
    "٪": "%", "٫": ".", "٬": ",",
})


@dataclass(frozen=True)
class PagePlan:
    page_no: int
    text_chars: int
    numeric_tokens: int
    has_figure_crops: bool
    send_page_image_to_vlm: bool
    reasons: tuple[str, ...]


def _page_text(blocks: list[dict]) -> str:
    parts = []
    for block in blocks:
        if block.get("type") in {"text", "heading", "list", "caption", "footnote", "header", "footer", "other"}:
            parts.append(block.get("text", ""))
        elif block.get("type") == "table":
            parts.append(block.get("table", {}).get("html", ""))
    return " ".join(parts)


def plan_page(page_no: int, blocks: list[dict]) -> PagePlan:
    text = _page_text(blocks)
    text_chars = len(re.sub(r"\s+", "", text))
    numbers = _NUMBER.findall(text)
    arabic_count = len(_ARABIC.findall(text))
    latin_count = len(_LATIN.findall(text))
    has_figures = any(
        b.get("type") == "figure" and b.get("figure", {}).get("image_path")
        for b in blocks
    )
    reasons: list[str] = []

    if USE_VLM_FOR_LOW_TEXT_PAGES and text_chars < LOW_TEXT_CHAR_THRESHOLD:
        reasons.append("low native text")
    # The InDesign/Almarai issue described in the handoff reverses numbers in
    # Arabic text. Numeric density is a review signal only; we never blindly
    # reverse a financial value because valid numbers can look similar.
    if (
        USE_VLM_FOR_ARABIC_NUMBER_DENSE_PAGES
        and arabic_count > latin_count
        and len(numbers) >= ARABIC_NUMBER_DENSITY_THRESHOLD
    ):
        reasons.append("Arabic page with dense numeric content")

    return PagePlan(
        page_no=page_no,
        text_chars=text_chars,
        numeric_tokens=len(numbers),
        has_figure_crops=has_figures,
        send_page_image_to_vlm=bool(reasons),
        reasons=tuple(reasons),
    )


def plan_document(pages: list[dict]) -> list[PagePlan]:
    return [plan_page(int(page["page_no"]), page.get("blocks", [])) for page in pages]


def _canonical_number(value: str) -> str:
    value = value.translate(_DIGIT_TRANSLATION)
    # RTL reversal can introduce a leading zero (e.g. 2.50 -> 05.2).
    return re.sub(r"(?<![0-9])0+(?=[0-9])", "", value)


def _reverse_visual_number(value: str) -> str:
    """Reverse a complete bidi numeric run while keeping percent signs at end."""
    value = _canonical_number(value)
    percent = "%" if value.endswith("%") else ""
    body = value[:-1] if percent else value
    reversed_value = body[::-1]
    return _canonical_number(reversed_value + percent)


class _HtmlNumberReader(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.values: list[str] = []

    def handle_data(self, data):
        self.values.append(data)

    def handle_entityref(self, name):
        self.values.append(f"&{name};")

    def handle_charref(self, name):
        self.values.append(f"&#{name};")


def _html_text_numbers(html: str) -> list[str]:
    reader = _HtmlNumberReader()
    reader.feed(html)
    return [match.group(0) for part in reader.values for match in _NUMBER.finditer(part)]


def reconcile_reversed_numbers(blocks: list[dict], visual_number_text: str) -> int:
    """Correct only numeric tokens confirmed as exact reversals by page VLM.

    The visual transcription must contain the same number of numeric tokens,
    in reading order, and every differing pair must be a character reversal.
    Otherwise the function leaves the page untouched.
    """
    visual_numbers = [match.group(0) for match in _NUMBER.finditer(visual_number_text)]
    fields: list[tuple[dict, str, str]] = []
    extracted_numbers: list[str] = []
    for block in blocks:
        text_value = block.get("text")
        if isinstance(text_value, str):
            fields.append((block, "text", text_value))
            extracted_numbers.extend(m.group(0) for m in _NUMBER.finditer(text_value))
        table = block.get("table")
        if isinstance(table, dict) and isinstance(table.get("html"), str):
            html = table["html"]
            fields.append((table, "html", html))
            extracted_numbers.extend(_html_text_numbers(html))

    if not extracted_numbers or len(extracted_numbers) != len(visual_numbers):
        return 0

    replacements: list[str] = []
    correction_count = 0
    for extracted, visual in zip(extracted_numbers, visual_numbers):
        src = _canonical_number(extracted)
        target = _canonical_number(visual)
        if src == target:
            replacements.append(extracted)
        elif _reverse_visual_number(extracted) == target:
            replacements.append(visual)
            correction_count += 1
        else:
            return 0
    if correction_count == 0:
        return 0

    replacement_index = 0
    for owner, key, value in fields:
        if key == "text":
            def replace_text(match):
                nonlocal replacement_index
                result = replacements[replacement_index]
                replacement_index += 1
                return result
            owner[key] = _NUMBER.sub(replace_text, value)
            continue

        owner[key] = _replace_html_numbers(value, replacements, replacement_index)
        replacement_index += len(_html_text_numbers(value))
    return correction_count


class _HtmlNumberReplacer(HTMLParser):
    def __init__(self, replacements: list[str], start_index: int):
        super().__init__(convert_charrefs=False)
        self.replacements = replacements
        self.index = start_index
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.parts.append(self.get_starttag_text())

    def handle_startendtag(self, tag, attrs):
        self.parts.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        self.parts.append(f"</{tag}>")

    def handle_data(self, data):
        def replace(match):
            value = self.replacements[self.index]
            self.index += 1
            return value
        self.parts.append(_NUMBER.sub(replace, data))

    def handle_entityref(self, name):
        self.parts.append(f"&{name};")

    def handle_charref(self, name):
        self.parts.append(f"&#{name};")


def _replace_html_numbers(html: str, replacements: list[str], start_index: int) -> str:
    replacer = _HtmlNumberReplacer(replacements, start_index)
    replacer.feed(html)
    return "".join(replacer.parts)

