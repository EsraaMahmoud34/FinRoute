"""Compare FinRoute ground-truth and extracted JSON files by matched filename.

Run from the project root:
    python -m evaluation.compare_folders
    python -m evaluation.compare_folders --xlsx

Pairs are matched by relative path first, then by exact normalized file stem
within the same normalized parent folder, with a unique prefix fallback for
truncated filenames.

Block matching is page-local and supports split/merged blocks and alternate
Arabic table column order. By default, figure/chart blocks are evaluated by
presence and non-placeholder description availability (not literal CER/WER).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

try:
    from rapidfuzz.distance import Levenshtein as _Lev
except ImportError:
    _Lev = None

from finroute.core.config import DATA_ROOT, OUTPUT_DIR, PROJECT_ROOT

TRUTH_DIR = DATA_ROOT / "ground_truth"
PRED_DIR = OUTPUT_DIR
RESULTS_DIR = PROJECT_ROOT / "results" / "docling_only"
MATCH_THRESHOLD = 0.30
MERGE_GAIN = 0.01
LOW_ACCURACY_THRESHOLD = 0.70

AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
DIACRITICS = re.compile(r"[\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
NUMBER = re.compile(r"-?\d+(?:[.,/]\d+)*")

FIGURE_TYPES = {"figure", "image", "chart"}
PLACEHOLDER_DESCRIPTIONS = {
    "",
    "description pending visual analysis",
    "description unavailable",
    "pending",
    "n/a",
}


def edit_distance(a, b) -> int:
    if _Lev is not None:
        return _Lev.distance(a, b)
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (left != right),
                )
            )
        previous = current
    return previous[-1]


def clean(text: str | None) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = CONTROL_CHARS.sub("", text)
    text = INVISIBLE.sub("", text)
    text = DIACRITICS.sub("", text)
    text = text.translate(AR_DIGITS)
    text = text.replace("٫", ".").replace("٬", ",").replace("٪", "%")
    text = re.sub(r"(?<=\d),(?=\d{1,2}(?!\d))", ".", text)
    text = re.sub(r"(?<=\d)\.(?=\d{3}(?!\d))", ",", text)
    text = re.sub(r"[—–−]", "-", text)
    text = re.sub(r"\s+([،,.;:؟?!%)\]»])", r"\1", text)
    text = re.sub(r"([(\[«])\s+", r"\1", text)
    text = re.sub(r"\s*/\s*", "/", text)
    text = re.sub(r"[أإآٱ]", "ا", text).replace("ى", "ي")
    return re.sub(r"\s+", " ", text).strip()


class _TableRows(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.grid_cols_per_row: list[int] = []
        self._row: list[str] | None = None
        self._row_col_count: int = 0
        self._buf: list[str] | None = None
        self._caption: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
            self._row_col_count = 0
        elif tag == "caption":
            self._caption = []
            self._buf = self._caption
        elif tag in {"td", "th"}:
            self._buf = []
            attr_map = dict(attrs)
            try:
                colspan = max(1, int(attr_map.get("colspan") or 1))
            except ValueError:
                colspan = 1
            self._row_col_count += colspan

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self._buf is not None:
            value = "".join(self._buf).strip()
            if value and self._row is not None:
                self._row.append(value)
            self._buf = None
        elif tag == "caption" and self._caption is not None:
            value = "".join(self._caption).strip()
            if value:
                self.rows.append([value])
            self._caption = None
            self._buf = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            if self._row_col_count > 0:
                self.grid_cols_per_row.append(self._row_col_count)
            self._row = None
            self._row_col_count = 0

    def handle_data(self, data):
        if self._buf is not None:
            self._buf.append(data)


def _parse_table(html: str) -> tuple[str, str, list[int]]:
    parser = _TableRows()
    parser.feed(html or "")
    normal = " ".join(cell for row in parser.rows for cell in row)
    rtl = " ".join(cell for row in parser.rows for cell in reversed(row))
    return normal, rtl, parser.grid_cols_per_row


def _table_structure_score(gt_grid: list[int], pred_grid: list[int]) -> float | None:
    if not gt_grid and not pred_grid:
        return None
    if not gt_grid or not pred_grid:
        return 0.0
    r_gt, r_pr = len(gt_grid), len(pred_grid)
    c_gt, c_pr = max(gt_grid), max(pred_grid)
    cells_gt, cells_pr = sum(gt_grid), sum(pred_grid)

    row_score = 1.0 - abs(r_gt - r_pr) / max(r_gt, r_pr)
    col_score = 1.0 - abs(c_gt - c_pr) / max(c_gt, c_pr)
    cell_score = 1.0 - abs(cells_gt - cells_pr) / max(cells_gt, cells_pr)
    return (row_score + col_score + cell_score) / 3.0


def _valid_bbox(bbox) -> list[float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def _union_bbox(bboxes: list[list[float] | None]) -> list[float] | None:
    valid = [b for b in bboxes if b is not None]
    if not valid:
        return None
    return [
        min(b[0] for b in valid),
        min(b[1] for b in valid),
        max(b[2] for b in valid),
        max(b[3] for b in valid),
    ]


def _bbox_iou(a: list[float] | None, b: list[float] | None) -> float | None:
    if a is None or b is None:
        return None
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _is_figure_block(block: dict) -> bool:
    kind = (block.get("type") or "").lower()
    if kind in FIGURE_TYPES:
        return True
    return isinstance(block.get("figure"), dict)


def _figure_description_info(block: dict) -> tuple[str, bool]:
    fig = block.get("figure") or {}
    desc = clean(fig.get("description", ""))
    has_desc = desc.casefold() not in PLACEHOLDER_DESCRIPTIONS and len(desc) > 0
    return desc, has_desc


def _chart_text(figure: dict) -> str:
    parts = [figure.get("description", ""), *(figure.get("visible_text") or [])]
    chart = figure.get("chart") or {}
    for key in ("chart_type", "title", "x_axis_label", "y_axis_label", "unit", "source_note"):
        if chart.get(key):
            parts.append(str(chart[key]))
    for series in chart.get("series", []) or []:
        if series.get("name"):
            parts.append(str(series["name"]))
        for point in series.get("points", []) or []:
            if point.get("x") is not None:
                parts.append(str(point["x"]))
            if point.get("y") is not None:
                parts.append(str(point["y"]))
    return " ".join(str(part) for part in parts if part is not None)


def raw_block_texts(block: dict) -> tuple[str, str, list[int]]:
    kind = block.get("type")
    if kind == "table":
        return _parse_table(block.get("table", {}).get("html", ""))
    if kind == "figure":
        text = _chart_text(block.get("figure", {}))
        return text, text, []
    if kind == "equation":
        text = block.get("latex", "")
        return text, text, []
    text = block.get("text", "")
    return text, text, []


def _arabic_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    return sum("\u0600" <= char <= "\u06ff" for char in letters) / len(letters)


def _bigrams(text: str) -> Counter:
    text = text.replace(" ", "")
    if len(text) < 2:
        return Counter(text)
    return Counter(text[index:index + 2] for index in range(len(text) - 1))


def similarity(left: Counter, right: Counter) -> float:
    total = sum(left.values()) + sum(right.values())
    return 2 * sum((left & right).values()) / total if total else 0.0


def load_pages(
    path: Path,
    include_figure_text: bool = False,
) -> tuple[dict[int, list[dict]], dict[int, list[dict]]]:
    """Return (content_pages, figure_pages) keyed by page_no."""
    document = json.loads(path.read_text(encoding="utf-8"))
    content_pages: dict[int, list[dict]] = {}
    figure_pages: dict[int, list[dict]] = {}

    for page in document.get("pages", []):
        page_no = int(page["page_no"])
        content_blocks: list[dict] = []
        figure_blocks: list[dict] = []

        for index, block in enumerate(page.get("blocks", [])):
            bbox = _valid_bbox(block.get("bbox"))
            if _is_figure_block(block) and not include_figure_text:
                desc, has_desc = _figure_description_info(block)
                figure_blocks.append({
                    "idx": index,
                    "type": "figure",
                    "text": desc,
                    "has_description": has_desc,
                    "bbox": bbox,
                    "lang": "ar" if _arabic_ratio(desc) > 0.5 else "en",
                })
                continue

            raw_ltr, raw_rtl, table_grid = raw_block_texts(block)
            text = clean(raw_ltr)
            if not text:
                continue
            alt = clean(raw_rtl) if raw_rtl != raw_ltr else text
            content_blocks.append({
                "idx": index,
                "type": block.get("type", "unknown"),
                "text": text,
                "text_rtl": alt,
                "table_grid": table_grid,
                "bbox": bbox,
                "lang": "ar" if _arabic_ratio(text) > 0.5 else "en",
                "bigrams": _bigrams(text),
                "bigrams_rtl": _bigrams(alt),
            })

        content_pages[page_no] = content_blocks
        figure_pages[page_no] = figure_blocks

    return content_pages, figure_pages


def _join(blocks: list[dict], indexes: list[int], key: str = "text") -> str:
    return " ".join(blocks[index][key] for index in sorted(indexes))


def _variant_similarity(gt_block: dict, pred_block: dict) -> float:
    score = similarity(gt_block["bigrams"], pred_block["bigrams"])
    if pred_block["type"] == "table" and gt_block["lang"] == "ar":
        score = max(score, similarity(gt_block["bigrams"], pred_block["bigrams_rtl"]))
    return score


def _group_similarity(gt: list[dict], gt_indexes: list[int], pred: list[dict], pred_indexes: list[int]) -> float:
    gt_text = _bigrams(_join(gt, gt_indexes))
    pred_text = _bigrams(_join(pred, pred_indexes))
    score = similarity(gt_text, pred_text)
    if any(pred[index]["type"] == "table" for index in pred_indexes) and _arabic_ratio(_join(gt, gt_indexes)) > 0.5:
        score = max(score, similarity(gt_text, _bigrams(_join(pred, pred_indexes, "text_rtl"))))
    return score


def match_blocks(gt: list[dict], pred: list[dict]) -> tuple[list[dict], list[int], list[int]]:
    candidates = []
    for i, truth_block in enumerate(gt):
        for j, pred_block in enumerate(pred):
            score = _variant_similarity(truth_block, pred_block)
            if score >= MATCH_THRESHOLD:
                candidates.append((score, i, j))
    candidates.sort(reverse=True)

    used_gt: set[int] = set()
    used_pred: set[int] = set()
    groups: list[dict] = []
    for score, i, j in candidates:
        if i not in used_gt and j not in used_pred:
            used_gt.add(i)
            used_pred.add(j)
            groups.append({"g": [i], "p": [j], "sim": score})

    changed = True
    while changed:
        changed = False
        for i in [x for x in range(len(gt)) if x not in used_gt]:
            best = (MERGE_GAIN, None, None)
            for group in groups:
                if len(group["p"]) != 1:
                    continue
                new_score = _group_similarity(gt, group["g"] + [i], pred, group["p"])
                if new_score - group["sim"] > best[0]:
                    best = (new_score - group["sim"], group, new_score)
            if best[1] is not None:
                best[1]["g"] = sorted(best[1]["g"] + [i])
                best[1]["sim"] = best[2]
                used_gt.add(i)
                changed = True

    changed = True
    while changed:
        changed = False
        for j in [x for x in range(len(pred)) if x not in used_pred]:
            best = (MERGE_GAIN, None, None)
            for group in groups:
                if len(group["g"]) != 1:
                    continue
                new_score = _group_similarity(gt, group["g"], pred, group["p"] + [j])
                if new_score - group["sim"] > best[0]:
                    best = (new_score - group["sim"], group, new_score)
            if best[1] is not None:
                best[1]["p"] = sorted(best[1]["p"] + [j])
                best[1]["sim"] = best[2]
                used_pred.add(j)
                changed = True

    return (
        groups,
        [i for i in range(len(gt)) if i not in used_gt],
        [j for j in range(len(pred)) if j not in used_pred],
    )


def match_figures(gt_figs: list[dict], pred_figs: list[dict]) -> tuple[list[tuple[int, int, float | None]], list[int], list[int]]:
    """Match figure blocks on the same page by bbox IoU first, then by order."""
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matched: list[tuple[int, int, float | None]] = []

    iou_candidates = []
    for i, gf in enumerate(gt_figs):
        for j, pf in enumerate(pred_figs):
            iou = _bbox_iou(gf["bbox"], pf["bbox"])
            if iou is not None and iou >= 0.15:
                iou_candidates.append((iou, i, j))
    iou_candidates.sort(reverse=True)

    for iou, i, j in iou_candidates:
        if i not in used_gt and j not in used_pred:
            used_gt.add(i)
            used_pred.add(j)
            matched.append((i, j, iou))

    rem_gt = [i for i in range(len(gt_figs)) if i not in used_gt]
    rem_pred = [j for j in range(len(pred_figs)) if j not in used_pred]
    for i, j in zip(rem_gt, rem_pred):
        used_gt.add(i)
        used_pred.add(j)
        iou = _bbox_iou(gt_figs[i]["bbox"], pred_figs[j]["bbox"])
        matched.append((i, j, iou))

    missed = [i for i in range(len(gt_figs)) if i not in used_gt]
    extra = [j for j in range(len(pred_figs)) if j not in used_pred]
    return matched, missed, extra


def _best_pred_text(gt_text: str, pred: list[dict], indexes: list[int], has_table: bool) -> str:
    normal = _join(pred, indexes)
    if has_table and _arabic_ratio(gt_text) > 0.5:
        rtl = _join(pred, indexes, "text_rtl")
        if rtl != normal and edit_distance(gt_text, rtl) < edit_distance(gt_text, normal):
            return rtl
    return normal


def _page_reading_order(groups: list[dict]) -> tuple[int, int]:
    """Return (concordant_pairs, total_pairs) for matched content blocks on a page."""
    if len(groups) < 2:
        return 0, 0
    ordered = sorted(groups, key=lambda g: min(g["g"]))
    pred_pos = [min(g["p"]) for g in ordered]
    concordant = 0
    total_pairs = 0
    for i in range(len(pred_pos)):
        for j in range(i + 1, len(pred_pos)):
            total_pairs += 1
            if pred_pos[i] < pred_pos[j]:
                concordant += 1
    return concordant, total_pairs


@dataclass
class Totals:
    chars: int = 0
    char_err: int = 0
    words: int = 0
    word_err: int = 0
    num_ref: int = 0
    num_ok: int = 0
    matched_blocks: int = 0
    truth_blocks: int = 0
    missed_blocks: int = 0
    extra_blocks: int = 0
    merged_groups: int = 0
    split_groups: int = 0
    type_ok: int = 0
    groups: int = 0
    missed_chars: int = 0
    bbox_iou_sum: float = 0.0
    bbox_iou_count: int = 0
    order_concordant: int = 0
    order_pairs: int = 0
    table_struct_sum: float = 0.0
    table_struct_count: int = 0
    figures_truth: int = 0
    figures_matched: int = 0
    figures_with_description: int = 0
    figures_extra: int = 0

    def add_pair(
        self,
        reference: str,
        hypothesis: str,
        gt_count: int = 1,
        pred_count: int = 1,
        same_type: bool = True,
        bbox_iou: float | None = None,
        table_struct: float | None = None,
    ):
        self.chars += len(reference)
        self.char_err += edit_distance(reference, hypothesis)
        self.words += len(reference.split())
        self.word_err += edit_distance(reference.split(), hypothesis.split())
        ref_numbers, pred_numbers = Counter(NUMBER.findall(reference)), Counter(NUMBER.findall(hypothesis))
        self.num_ref += sum(ref_numbers.values())
        self.num_ok += sum((ref_numbers & pred_numbers).values())
        self.matched_blocks += gt_count
        self.groups += 1
        self.type_ok += int(same_type)
        if gt_count > 1:
            self.merged_groups += 1
        if pred_count > 1:
            self.split_groups += 1
        if bbox_iou is not None:
            self.bbox_iou_sum += bbox_iou
            self.bbox_iou_count += 1
        if table_struct is not None:
            self.table_struct_sum += table_struct
            self.table_struct_count += 1

    def as_dict(self) -> dict:
        return {
            "matched_blocks": self.matched_blocks,
            "truth_blocks": self.truth_blocks or self.matched_blocks + self.missed_blocks,
            "missed_blocks": self.missed_blocks,
            "extra_blocks": self.extra_blocks,
            "merged_groups": self.merged_groups,
            "split_groups": self.split_groups,
            "block_type_accuracy": self.type_ok / self.groups if self.groups else None,
            "matched_text_cer": self.char_err / self.chars if self.chars else None,
            "matched_text_wer": self.word_err / self.words if self.words else None,
            "matched_numbers_accuracy": self.num_ok / self.num_ref if self.num_ref else None,
            "matched_char_accuracy": max(0.0, 1 - self.char_err / self.chars) if self.chars else None,
            "matched_word_accuracy": max(0.0, 1 - self.word_err / self.words) if self.words else None,
            "char_accuracy_including_missed": (
                max(0.0, 1 - (self.char_err + self.missed_chars) / (self.chars + self.missed_chars))
                if self.chars + self.missed_chars
                else None
            ),
            "mean_bbox_iou": self.bbox_iou_sum / self.bbox_iou_count if self.bbox_iou_count else None,
            "reading_order_accuracy": self.order_concordant / self.order_pairs if self.order_pairs else None,
            "table_structure_accuracy": (
                self.table_struct_sum / self.table_struct_count if self.table_struct_count else None
            ),
            "figures_truth": self.figures_truth,
            "figures_matched": self.figures_matched,
            "figures_with_description": self.figures_with_description,
            "figures_extra": self.figures_extra,
            "figure_detection_rate": self.figures_matched / self.figures_truth if self.figures_truth else None,
            "figure_description_rate": (
                self.figures_with_description / self.figures_truth if self.figures_truth else None
            ),
        }


def _merge_totals(target: Totals, source: Totals) -> None:
    for field_name in Totals.__dataclass_fields__:
        setattr(target, field_name, getattr(target, field_name) + getattr(source, field_name))


def _norm_folder(relative: Path) -> str:
    value = relative.parent.as_posix().casefold().strip()
    value = re.sub(r"-\d{8}t\d{6}z-\d+-\d+", "", value)
    value = re.sub(r"\s+json$", "", value)
    return re.sub(r"\s+", " ", value).strip()


def _norm_name(stem: str) -> str:
    value = stem.casefold()
    value = re.sub(r"^finroute[_\s-]+", "", value)
    value = re.sub(r"\.partial$", "", value)
    value = re.sub(r"\(\d+\)", "", value)
    return re.sub(r"[\s_.-]+", "", value)


def match_files(truth_dir: Path, pred_dir: Path) -> tuple[list[tuple[Path, Path]], list[str], list[str]]:
    truth_files = sorted(truth_dir.rglob("*.json"))
    pred_files = sorted(pred_dir.rglob("*.json")) if pred_dir.is_dir() else []
    pred_by_rel = {path.relative_to(pred_dir).as_posix(): path for path in pred_files}

    normalized: dict[tuple[str, str], list[Path]] = defaultdict(list)
    by_folder: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for pred_path in pred_files:
        rel = pred_path.relative_to(pred_dir)
        folder = _norm_folder(rel)
        name = _norm_name(pred_path.stem)
        normalized[(folder, name)].append(pred_path)
        by_folder[folder].append((name, pred_path))

    pairs: list[tuple[Path, Path]] = []
    missing: list[str] = []
    used: set[Path] = set()

    for truth_path in truth_files:
        rel = truth_path.relative_to(truth_dir)
        folder = _norm_folder(rel)
        name = _norm_name(truth_path.stem)

        pred = pred_by_rel.get(rel.as_posix())
        if pred is not None and pred in used:
            pred = None

        if pred is None:
            candidates = [p for p in normalized.get((folder, name), []) if p not in used]
            if len(candidates) == 1:
                pred = candidates[0]

        if pred is None and len(name) >= 15:
            prefix_candidates = [
                p
                for p_name, p in by_folder.get(folder, [])
                if p not in used and len(p_name) >= 15 and (name.startswith(p_name) or p_name.startswith(name))
            ]
            if len(prefix_candidates) == 1:
                pred = prefix_candidates[0]

        if pred is None:
            missing.append(rel.as_posix())
            continue
        used.add(pred)
        pairs.append((truth_path, pred))

    extra = [path.relative_to(pred_dir).as_posix() for path in pred_files if path not in used]
    return pairs, missing, extra


def compare_document(
    truth_path: Path,
    pred_path: Path,
    truth_root: Path,
    pred_root: Path,
    include_figure_text: bool = False,
) -> tuple[dict, list[dict], Totals]:
    gt_pages, gt_fig_pages = load_pages(truth_path, include_figure_text=include_figure_text)
    pred_pages, pred_fig_pages = load_pages(pred_path, include_figure_text=include_figure_text)

    rel = truth_path.relative_to(truth_root)
    category = rel.parts[0] if len(rel.parts) > 1 else "Uncategorized"
    subfolder = rel.parent.as_posix()
    total = Totals()
    details: list[dict] = []

    all_pages = sorted(set(gt_pages) | set(pred_pages) | set(gt_fig_pages) | set(pred_fig_pages))
    for page_no in all_pages:
        gt, pred = gt_pages.get(page_no, []), pred_pages.get(page_no, [])
        groups, missed, extra = match_blocks(gt, pred)

        concordant, order_pairs = _page_reading_order(groups)
        total.order_concordant += concordant
        total.order_pairs += order_pairs

        for group in groups:
            gt_text = _join(gt, group["g"])
            gt_types = list(dict.fromkeys(gt[i]["type"] for i in group["g"]))
            pred_types = list(dict.fromkeys(pred[j]["type"] for j in group["p"]))
            same_type = set(gt_types) == set(pred_types)
            is_table_pair = "table" in gt_types and "table" in pred_types
            pred_text = _best_pred_text(gt_text, pred, group["p"], "table" in gt_types + pred_types)

            gt_bbox = _union_bbox([gt[i]["bbox"] for i in group["g"]])
            pred_bbox = _union_bbox([pred[j]["bbox"] for j in group["p"]])
            iou = _bbox_iou(gt_bbox, pred_bbox)

            table_struct = None
            if is_table_pair:
                gt_grid = [c for i in group["g"] for c in gt[i]["table_grid"]]
                pred_grid = [c for j in group["p"] for c in pred[j]["table_grid"]]
                table_struct = _table_structure_score(gt_grid, pred_grid)

            total.add_pair(
                gt_text,
                pred_text,
                len(group["g"]),
                len(group["p"]),
                same_type,
                bbox_iou=iou,
                table_struct=table_struct,
            )
            status = "merged" if len(group["g"]) > 1 else "split" if len(group["p"]) > 1 else "matched"
            accuracy = max(0.0, 1 - edit_distance(gt_text, pred_text) / max(len(gt_text), 1))
            details.append({
                "category": category,
                "subfolder": subfolder,
                "document": rel.name,
                "truth_path": rel.as_posix(),
                "page_no": page_no,
                "status": status,
                "truth_type": "+".join(gt_types),
                "pred_type": "+".join(pred_types),
                "type_ok": same_type,
                "similarity": group["sim"],
                "char_accuracy": accuracy,
                "bbox_iou": iou,
                "table_structure_score": table_struct,
                "has_description": None,
                "lang": "ar" if _arabic_ratio(gt_text) > 0.5 else "en",
                "gt_block_count": len(group["g"]),
                "pred_block_count": len(group["p"]),
                "truth_text": gt_text,
                "pred_text": pred_text,
            })

        for index in missed:
            block = gt[index]
            total.missed_blocks += 1
            total.truth_blocks += 1
            total.missed_chars += len(block["text"])
            details.append({
                "category": category,
                "subfolder": subfolder,
                "document": rel.name,
                "truth_path": rel.as_posix(),
                "lang": block["lang"],
                "gt_block_count": 1,
                "pred_block_count": 0,
                "page_no": page_no,
                "status": "MISSED",
                "truth_type": block["type"],
                "pred_type": "",
                "type_ok": False,
                "similarity": 0.0,
                "char_accuracy": 0.0,
                "bbox_iou": None,
                "table_structure_score": None,
                "has_description": None,
                "truth_text": block["text"],
                "pred_text": "",
            })

        for index in extra:
            block = pred[index]
            total.extra_blocks += 1
            details.append({
                "category": category,
                "subfolder": subfolder,
                "document": rel.name,
                "truth_path": rel.as_posix(),
                "lang": block["lang"],
                "gt_block_count": 0,
                "pred_block_count": 1,
                "page_no": page_no,
                "status": "EXTRA",
                "truth_type": "",
                "pred_type": block["type"],
                "type_ok": False,
                "similarity": 0.0,
                "char_accuracy": None,
                "bbox_iou": None,
                "table_structure_score": None,
                "has_description": None,
                "truth_text": "",
                "pred_text": block["text"],
            })

        # Figure presence & description check (no literal CER/WER penalty)
        if not include_figure_text:
            gt_figs = gt_fig_pages.get(page_no, [])
            pred_figs = pred_fig_pages.get(page_no, [])
            fig_matches, fig_missed, fig_extra = match_figures(gt_figs, pred_figs)

            total.figures_truth += len(gt_figs)
            total.figures_matched += len(fig_matches)
            total.figures_extra += len(fig_extra)

            for i, j, iou in fig_matches:
                gf, pf = gt_figs[i], pred_figs[j]
                if pf["has_description"]:
                    total.figures_with_description += 1
                if iou is not None:
                    total.bbox_iou_sum += iou
                    total.bbox_iou_count += 1
                details.append({
                    "category": category,
                    "subfolder": subfolder,
                    "document": rel.name,
                    "truth_path": rel.as_posix(),
                    "page_no": page_no,
                    "status": "matched",
                    "truth_type": "figure",
                    "pred_type": "figure",
                    "type_ok": True,
                    "similarity": 1.0 if pf["has_description"] else 0.5,
                    "char_accuracy": None,
                    "bbox_iou": iou,
                    "table_structure_score": None,
                    "has_description": pf["has_description"],
                    "lang": gf["lang"],
                    "gt_block_count": 1,
                    "pred_block_count": 1,
                    "truth_text": gf["text"],
                    "pred_text": pf["text"],
                })

            for i in fig_missed:
                gf = gt_figs[i]
                details.append({
                    "category": category,
                    "subfolder": subfolder,
                    "document": rel.name,
                    "truth_path": rel.as_posix(),
                    "page_no": page_no,
                    "status": "MISSED",
                    "truth_type": "figure",
                    "pred_type": "",
                    "type_ok": False,
                    "similarity": 0.0,
                    "char_accuracy": None,
                    "bbox_iou": None,
                    "table_structure_score": None,
                    "has_description": False,
                    "lang": gf["lang"],
                    "gt_block_count": 1,
                    "pred_block_count": 0,
                    "truth_text": gf["text"],
                    "pred_text": "",
                })

            for j in fig_extra:
                pf = pred_figs[j]
                details.append({
                    "category": category,
                    "subfolder": subfolder,
                    "document": rel.name,
                    "truth_path": rel.as_posix(),
                    "page_no": page_no,
                    "status": "EXTRA",
                    "truth_type": "",
                    "pred_type": "figure",
                    "type_ok": False,
                    "similarity": 0.0,
                    "char_accuracy": None,
                    "bbox_iou": None,
                    "table_structure_score": None,
                    "has_description": pf["has_description"],
                    "lang": pf["lang"],
                    "gt_block_count": 0,
                    "pred_block_count": 1,
                    "truth_text": "",
                    "pred_text": pf["text"],
                })

    total.truth_blocks += total.matched_blocks
    doc_summary = {
        "category": category,
        "subfolder": subfolder,
        "document": rel.name,
        "truth_path": rel.as_posix(),
        "prediction_path": pred_path.relative_to(pred_root).as_posix(),
        **total.as_dict(),
    }
    return doc_summary, details, total


def _rollup_by_doc_key(docs: list[dict], doc_totals: dict[str, Totals], group_key: str) -> list[dict]:
    grouped: dict[str, Totals] = defaultdict(Totals)
    for doc in docs:
        _merge_totals(grouped[doc[group_key]], doc_totals[doc["truth_path"]])
    return [{group_key: key, **grouped[key].as_dict()} for key in sorted(grouped)]


def _rollup_detail_dimension(details: list[dict], dimension: str) -> list[dict]:
    totals: dict[str, Totals] = defaultdict(Totals)
    for row in details:
        is_fig = row["truth_type"] == "figure" or row["pred_type"] == "figure"
        if is_fig and row["char_accuracy"] is None:
            group = row[dimension] or ("figure" if dimension == "truth_type" else "unknown")
            total = totals[group]
            if row["status"] == "matched":
                total.figures_truth += 1
                total.figures_matched += 1
                if row.get("has_description"):
                    total.figures_with_description += 1
                if row.get("bbox_iou") is not None:
                    total.bbox_iou_sum += row["bbox_iou"]
                    total.bbox_iou_count += 1
            elif row["status"] == "MISSED":
                total.figures_truth += 1
            elif row["status"] == "EXTRA":
                total.figures_extra += 1
            continue

        if row["status"] in {"matched", "merged", "split"}:
            group = row[dimension]
            total = totals[group]
            ref, hyp = row["truth_text"], row["pred_text"]
            total.chars += len(ref)
            total.char_err += edit_distance(ref, hyp)
            total.words += len(ref.split())
            total.word_err += edit_distance(ref.split(), hyp.split())
            r, h = Counter(NUMBER.findall(ref)), Counter(NUMBER.findall(hyp))
            total.num_ref += sum(r.values())
            total.num_ok += sum((r & h).values())
            total.matched_blocks += int(row.get("gt_block_count", 1))
            total.truth_blocks += int(row.get("gt_block_count", 1))
            total.groups += 1
            total.type_ok += int(bool(row["type_ok"]))
            if row["status"] == "merged":
                total.merged_groups += 1
            if row["status"] == "split":
                total.split_groups += 1
            if row.get("bbox_iou") is not None:
                total.bbox_iou_sum += row["bbox_iou"]
                total.bbox_iou_count += 1
            if row.get("table_structure_score") is not None:
                total.table_struct_sum += row["table_structure_score"]
                total.table_struct_count += 1
        elif row["status"] == "MISSED":
            total = totals[row[dimension]]
            total.missed_blocks += 1
            total.truth_blocks += int(row.get("gt_block_count", 1))
            total.missed_chars += len(row["truth_text"])
        elif row["status"] == "EXTRA":
            group = row[dimension] or ("EXTRA" if dimension == "truth_type" else "unknown")
            totals[group].extra_blocks += 1

    return [{dimension: key, **totals[key].as_dict()} for key in sorted(totals)]


def _write_csv(path: Path, rows: list[dict]) -> None:
    columns = [
        "category", "subfolder", "document", "truth_path", "page_no", "status",
        "truth_type", "pred_type", "lang", "gt_block_count", "pred_block_count",
        "type_ok", "similarity", "char_accuracy", "bbox_iou",
        "table_structure_score", "has_description", "truth_text", "pred_text",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_comparison(
    truth_dir: Path = TRUTH_DIR,
    pred_dir: Path = PRED_DIR,
    results_dir: Path = RESULTS_DIR,
    include_figure_text: bool = False,
) -> dict:
    if not truth_dir.is_dir():
        raise FileNotFoundError(f"Ground-truth folder not found: {truth_dir}")
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"Extracted JSON folder not found: {pred_dir}. Run the ingestion pipeline first.")

    pairs, missing, extra = match_files(truth_dir, pred_dir)
    if not pairs:
        raise FileNotFoundError("No JSON file pairs matched by relative path or normalized filename.")

    docs: list[dict] = []
    details: list[dict] = []
    doc_totals: dict[str, Totals] = {}
    overall_totals = Totals()

    for truth_path, pred_path in pairs:
        summary, block_rows, totals = compare_document(
            truth_path,
            pred_path,
            truth_dir,
            pred_dir,
            include_figure_text=include_figure_text,
        )
        docs.append(summary)
        details.extend(block_rows)
        doc_totals[summary["truth_path"]] = totals
        _merge_totals(overall_totals, totals)

    by_category = _rollup_by_doc_key(docs, doc_totals, "category")
    by_subfolder = _rollup_by_doc_key(docs, doc_totals, "subfolder")
    by_language = _rollup_detail_dimension(details, "lang")
    by_type = _rollup_detail_dimension(details, "truth_type")

    confusion = Counter(
        (row["truth_type"], row["pred_type"])
        for row in details
        if row["status"] in {"matched", "merged", "split"} and not row["type_ok"]
    )

    file_audit = []
    file_audit.extend(
        {
            "status": "matched",
            "truth_path": doc["truth_path"],
            "prediction_path": doc["prediction_path"],
            "category": doc["category"],
        }
        for doc in docs
    )
    file_audit.extend(
        {
            "status": "missing_prediction",
            "truth_path": path,
            "prediction_path": "",
            "category": Path(path).parts[0] if Path(path).parts else "",
        }
        for path in missing
    )
    file_audit.extend(
        {
            "status": "extra_prediction",
            "truth_path": "",
            "prediction_path": path,
            "category": Path(path).parts[0] if Path(path).parts else "",
        }
        for path in extra
    )

    result = {
        "paths": {"ground_truth": str(truth_dir), "predictions": str(pred_dir), "results": str(results_dir)},
        "overall": overall_totals.as_dict(),
        "by_category": by_category,
        "by_subfolder": by_subfolder,
        "by_language": by_language,
        "by_block_type": by_type,
        "type_confusion": [
            {"truth_type": key[0], "pred_type": key[1], "count": count}
            for key, count in confusion.most_common()
        ],
        "documents": docs,
        "block_details": details,
        "file_audit": file_audit,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    results_json = results_dir / "comparison_results.json"
    results_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(results_dir / "block_details.csv", details)
    print(f"Compared {len(pairs)} matched file(s); missing predictions: {len(missing)}; extra predictions: {len(extra)}")
    print(f"Results saved under {results_dir}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare ground-truth and extracted FinRoute JSON files")
    parser.add_argument("--truth-dir", type=Path, default=TRUTH_DIR)
    parser.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--include-figure-text",
        action="store_true",
        help="Evaluate figure descriptions with literal CER/WER instead of presence-only check",
    )
    parser.add_argument(
        "--xlsx",
        action="store_true",
        help="Automatically export Excel workbooks after comparison",
    )
    parser.add_argument("--low-accuracy-threshold", type=float, default=LOW_ACCURACY_THRESHOLD)
    args = parser.parse_args()

    run_comparison(
        args.truth_dir,
        args.pred_dir,
        args.results_dir,
        include_figure_text=args.include_figure_text,
    )
    if args.xlsx:
        from finroute.evaluation.export_excel import export_workbooks

        export_workbooks(
            args.results_dir / "comparison_results.json",
            args.results_dir,
            args.low_accuracy_threshold,
        )


if __name__ == "__main__":
    main()