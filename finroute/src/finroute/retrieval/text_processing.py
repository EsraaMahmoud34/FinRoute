"""Bilingual Arabic & English lexical normalization and tokenization for BM25."""

from __future__ import annotations

import json
import re
import unicodedata
from html.parser import HTMLParser
from typing import Literal

NORMALIZER_VERSION = "bilingual-fin-v1"

_DIGIT_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_ARABIC_CHAR_TRANS = str.maketrans("أإآٱىؤئ", "اااايوي")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_DIACRITICS_TATWEEL_RE = re.compile(r"[\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
_FIGURE_JSON_RE = re.compile(r'\{[^{}]*"description"\s*:[^{}]*\}')
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(
    r"\d+(?:[.,/]\d+)*%?"
    r"|[\u0621-\u064a]+"
    r"|[a-z0-9]+(?:[-_/][a-z0-9]+)*"
)
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064a]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


class _TableTextExtractor(HTMLParser):
    """Extract cell and text content from HTML tables separated by spaces."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        stripped = data.strip()
        if stripped:
            self.parts.append(stripped)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"br", "tr", "td", "th", "p", "div", "li"}:
            self.parts.append(" ")


def unwrap_figure_json(text: str) -> str:
    """Replace embedded figure JSON blobs with their description and visible text."""

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        if not isinstance(obj, dict):
            return raw
        parts: list[str] = []
        desc = obj.get("description")
        if isinstance(desc, str) and desc.strip():
            parts.append(desc.strip())
        visible = obj.get("visible_text")
        if isinstance(visible, list):
            parts.extend(str(v).strip() for v in visible if str(v).strip())
        return " ".join(parts) if parts else " "

    return _FIGURE_JSON_RE.sub(_replace, text)


def strip_html_tags(text: str) -> str:
    """Strip HTML tags (such as <table> cells) while preserving inner text separated by spaces."""
    if "<" not in text or ">" not in text:
        return text
    try:
        parser = _TableTextExtractor()
        parser.feed(text)
        parser.close()
        extracted = " ".join(parser.parts)
        return re.sub(r"\s+", " ", extracted).strip()
    except Exception:
        return _HTML_TAG_RE.sub(" ", text)


def normalize_text(text: str, *, normalize_taa_marbuta: bool = True) -> str:
    """Normalize Arabic and English financial text for exact lexical matching."""
    if not text:
        return ""
    cleaned = unwrap_figure_json(text)
    cleaned = strip_html_tags(cleaned)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    cleaned = _INVISIBLE_RE.sub("", cleaned)
    cleaned = _DIACRITICS_TATWEEL_RE.sub("", cleaned)
    cleaned = cleaned.translate(_DIGIT_TRANS)
    cleaned = cleaned.replace("٫", ".").replace("٬", ",").replace("٪", "%")
    cleaned = cleaned.translate(_ARABIC_CHAR_TRANS)
    if normalize_taa_marbuta:
        cleaned = cleaned.replace("ة", "ه")
    cleaned = cleaned.lower()
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize_bilingual(text: str, *, normalize_taa_marbuta: bool = True) -> list[str]:
    """Tokenize normalized Arabic/English text while keeping numbers and codes intact."""
    norm = normalize_text(text, normalize_taa_marbuta=normalize_taa_marbuta)
    if not norm:
        return []
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(norm):
        token = raw.strip(".,/")
        if token:
            tokens.append(token)
    return tokens


def detect_query_language(query: str) -> Literal["ar", "en", "mixed"]:
    """Classify a query as 'ar', 'en', or 'mixed' for language-aware routing."""
    plain = _HTML_TAG_RE.sub(" ", unwrap_figure_json(query or ""))
    ar_count = len(_ARABIC_LETTER_RE.findall(plain))
    en_count = len(_LATIN_LETTER_RE.findall(plain))
    total = ar_count + en_count
    if total == 0:
        return "en"
    if ar_count > 0 and en_count > 0:
        minority_ratio = min(ar_count, en_count) / total
        if minority_ratio >= 0.2:
            return "mixed"
    return "ar" if ar_count >= en_count else "en"
