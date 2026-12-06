"""Export comparison_results.json to the project Excel workbooks.

Run after compare_folders.py:
    python -m finroute.evaluation.export_excel
Or in one step:
    python -m finroute.evaluation.ingestion_eval --xlsx
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from finroute.core.config import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_JSON = RESULTS_DIR / "comparison_results.json"
LOW_ACCURACY_THRESHOLD = 0.70

HEADER_FILL = PatternFill("solid", fgColor="17365D")
HEADER_FONT = Font(color="FFFFFF", bold=True)
LOW_FILL = PatternFill("solid", fgColor="FCE4D6")

ILLEGAL_EXCEL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

PERCENT_HEADERS = {
    "similarity",
    "char_accuracy",
    "block_type_accuracy",
    "matched_text_cer",
    "matched_text_wer",
    "matched_numbers_accuracy",
    "matched_char_accuracy",
    "matched_word_accuracy",
    "char_accuracy_including_missed",
    "bbox_iou",
    "mean_bbox_iou",
    "reading_order_accuracy",
    "table_structure_score",
    "table_structure_accuracy",
    "figure_detection_rate",
    "figure_description_rate",
}


def _safe_sheet_title(title: str) -> str:
    return re.sub(r"[\\/*?:\[\]]", "_", title)[:31]


def _clean_excel_text(text: str) -> str:
    text = ILLEGAL_EXCEL_RE.sub("", text)
    if len(text) > 32000:
        return text[:31985] + " ...[truncated]"
    return text


def _excel_value(value):
    if isinstance(value, (dict, list, tuple)):
        return _clean_excel_text(json.dumps(value, ensure_ascii=False))
    if isinstance(value, str):
        return _clean_excel_text(value)
    return value


def _write_table(ws, headers: list[str], rows: list[dict]) -> None:
    ws.append(headers)
    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(vertical="center", wrap_text=True)

    for row in rows:
        ws.append([_excel_value(row.get(header)) for header in headers])

    ws.freeze_panes = "A2"
    if headers:
        ws.auto_filter.ref = ws.dimensions

    for index, header in enumerate(headers, start=1):
        values = [
            str(ws.cell(row=row_num, column=index).value or "")
            for row_num in range(1, min(ws.max_row, 150) + 1)
        ]
        width = min(max(max((len(v) for v in values), default=len(header)) + 2, 12), 48)
        if header in {"truth_text", "pred_text"}:
            width = 60
        ws.column_dimensions[get_column_letter(index)].width = width
        if header in PERCENT_HEADERS:
            for row_num in range(2, ws.max_row + 1):
                ws.cell(row=row_num, column=index).number_format = "0.0%"

    wrap_cols = {
        headers.index(col) + 1
        for col in ("truth_text", "pred_text")
        if col in headers
    }
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=cell.column in wrap_cols)


def _summary_rows(result: dict) -> list[dict]:
    overall = result.get("overall", {})
    statuses: dict[str, int] = {}
    for row in result.get("file_audit", []):
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    values = [
        {"metric": "Matched files", "value": statuses.get("matched", 0)},
        {"metric": "Missing predictions", "value": statuses.get("missing_prediction", 0)},
        {"metric": "Extra predictions", "value": statuses.get("extra_prediction", 0)},
    ]
    values.extend({"metric": key, "value": value} for key, value in overall.items())
    values.extend({"metric": f"Path: {key}", "value": value} for key, value in result.get("paths", {}).items())
    return values


def _category_filename(category: str) -> str:
    stem = re.sub(r"[^\w.-]+", "_", category, flags=re.UNICODE).strip("._")
    return (stem or "category")[:100] + ".xlsx"


def _create_category_workbooks(result: dict, out_dir: Path, low_threshold: float) -> list[Path]:
    per_category_dir = out_dir / "per_category"
    per_category_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    categories = sorted({doc["category"] for doc in result.get("documents", [])})

    for category in categories:
        docs = [doc for doc in result.get("documents", []) if doc["category"] == category]
        details = [row for row in result.get("block_details", []) if row["category"] == category]
        low_rows = [
            row
            for row in details
            if row.get("status") == "MISSED"
            or (row.get("char_accuracy") is not None and row["char_accuracy"] < low_threshold)
            or (row.get("truth_type") == "figure" and row.get("has_description") is False)
        ]

        workbook = Workbook()
        summary_ws = workbook.active
        summary_ws.title = _safe_sheet_title("Document_Summary")
        summary_headers = [
            "category", "subfolder", "document", "truth_path", "prediction_path",
            "matched_blocks", "truth_blocks", "missed_blocks", "extra_blocks",
            "merged_groups", "split_groups", "block_type_accuracy",
            "matched_text_cer", "matched_text_wer", "matched_numbers_accuracy",
            "matched_char_accuracy", "matched_word_accuracy", "char_accuracy_including_missed",
            "mean_bbox_iou", "reading_order_accuracy", "table_structure_accuracy",
            "figures_truth", "figures_matched", "figures_with_description", "figures_extra",
            "figure_detection_rate", "figure_description_rate",
        ]
        _write_table(summary_ws, summary_headers, docs)

        detail_ws = workbook.create_sheet(_safe_sheet_title("Block_Details"))
        detail_headers = [
            "subfolder", "document", "page_no", "status", "truth_type", "pred_type",
            "type_ok", "similarity", "char_accuracy", "bbox_iou",
            "table_structure_score", "has_description", "lang", "truth_text", "pred_text",
        ]
        _write_table(detail_ws, detail_headers, details)

        low_ws = workbook.create_sheet(_safe_sheet_title("Low_Accuracy_Blocks"))
        _write_table(low_ws, detail_headers, low_rows)
        for row_idx in range(2, low_ws.max_row + 1):
            for cell in low_ws[row_idx]:
                cell.fill = LOW_FILL

        path = per_category_dir / _category_filename(category)
        workbook.save(path)
        outputs.append(path)

    return outputs


def export_workbooks(
    results_json: Path = RESULTS_JSON,
    out_dir: Path = RESULTS_DIR,
    low_threshold: float = LOW_ACCURACY_THRESHOLD,
) -> list[Path]:
    if not results_json.is_file():
        raise FileNotFoundError(
            f"Comparison results not found: {results_json}. Run `python -m finroute.evaluation.ingestion_eval` first."
        )
    result = json.loads(results_json.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    workbook = Workbook()
    overall_ws = workbook.active
    overall_ws.title = _safe_sheet_title("Overall")
    _write_table(overall_ws, ["metric", "value"], _summary_rows(result))

    summary_sheets = [
        ("By_Category", "by_category", "category"),
        ("By_Subfolder", "by_subfolder", "subfolder"),
        ("By_Language", "by_language", "lang"),
        ("By_Block_Type", "by_block_type", "truth_type"),
        ("Type_Confusion", "type_confusion", "truth_type"),
    ]
    for title, key, first_column in summary_sheets:
        ws = workbook.create_sheet(_safe_sheet_title(title))
        rows = result.get(key, [])
        headers = list(rows[0].keys()) if rows else [first_column]
        _write_table(ws, headers, rows)

    all_docs_ws = workbook.create_sheet(_safe_sheet_title("All_Documents"))
    docs = result.get("documents", [])
    doc_headers = list(docs[0].keys()) if docs else ["category", "document"]
    _write_table(all_docs_ws, doc_headers, docs)

    audit_ws = workbook.create_sheet(_safe_sheet_title("File_Audit"))
    audit = result.get("file_audit", [])
    audit_headers = list(audit[0].keys()) if audit else ["status", "truth_path", "prediction_path", "category"]
    _write_table(audit_ws, audit_headers, audit)

    summary_path = out_dir / "metrics_summary.xlsx"
    workbook.save(summary_path)
    per_category = _create_category_workbooks(result, out_dir, low_threshold)
    outputs = [summary_path, *per_category]
    print("Created Excel workbooks:")
    for path in outputs:
        print(f"  {path}")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Export document comparison results to Excel")
    parser.add_argument("--input", type=Path, default=RESULTS_JSON)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--low-accuracy-threshold", type=float, default=LOW_ACCURACY_THRESHOLD)
    args = parser.parse_args()
    export_workbooks(args.input, args.out_dir, args.low_accuracy_threshold)


if __name__ == "__main__":
    main()