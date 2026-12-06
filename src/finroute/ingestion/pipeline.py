"""Run Docling extraction, page routing, visual repair, and validation.

Run from the project root with: ``python -m finroute.ingestion.pipeline``
OCR is deliberately disabled. Low-text pages and Arabic number-dense pages may
be sent to the VLM as page images; detected figures are sent as individual crops.
"""

from __future__ import annotations

import json
import logging
import re
import traceback
from pathlib import Path

import pypdfium2 as pdfium
from docling.datamodel.pipeline_options import PdfPipelineOptions
from jsonschema import Draft202012Validator

from finroute.core import config as settings
from finroute.ingestion import docling_extractor as docling
from finroute.ingestion.organizer import plan_document, reconcile_reversed_numbers
from finroute.ingestion.validator import OutputValidator
from finroute.ingestion.vlm_enricher import (
    enrich_figure_blocks,
    read_page_numbers,
    transcribe_page_image,
)

logger = logging.getLogger("document_ingestion")


def _configure_extractor() -> None:
    if settings.USE_OCR:
        raise RuntimeError("This pipeline is configured for OCR-free processing.")
    docling.USE_OCR = False
    docling.SAVE_FIGURE_CROPS = settings.SAVE_FIGURE_CROPS
    docling.IMAGE_SCALE = settings.IMAGE_SCALE
    docling.FIX_SPLIT_NUMBERS = settings.FIX_SPLIT_NUMBERS
    docling.FIX_ARABIC_TABLES = settings.FIX_ARABIC_TABLES
    docling.INCLUDE_HEADERS_FOOTERS = settings.INCLUDE_HEADERS_FOOTERS
    docling.LOW_TEXT_CHAR_THRESHOLD = settings.LOW_TEXT_CHAR_THRESHOLD


def _documents() -> list[Path]:
    root = settings.DOCUMENTS_DIR
    if not root.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {root}")
    files = sorted(p for p in root.rglob("*.pdf") if p.is_file() and not p.name.startswith("~$"))
    if settings.CATEGORIES is not None:
        allowed = {name.casefold() for name in settings.CATEGORIES}
        files = [p for p in files if p.relative_to(root).parts and p.relative_to(root).parts[0].casefold() in allowed]
    return files


def _render_page(pdf: pdfium.PdfDocument, page_no: int, target: Path) -> None:
    if page_no < 1 or page_no > len(pdf):
        raise IndexError(f"Page {page_no} is outside the PDF")
    target.parent.mkdir(parents=True, exist_ok=True)
    page = pdf[page_no - 1]
    try:
        bitmap = page.render(scale=settings.IMAGE_SCALE)
        bitmap.to_pil().save(target, format="PNG")
    finally:
        page.close()


def _all_blocks(pages: list[dict]):
    for page in pages:
        yield from page.get("blocks", [])


def _reset_block_ids(pages: list[dict]) -> None:
    for page in pages:
        page_no = int(page["page_no"])
        for index, block in enumerate(page.get("blocks", []), start=1):
            block["block_id"] = f"p{page_no:04d}_b{index:03d}"


def _replace_sparse_page_text(page: dict, transcript: str) -> None:
    # Page-level VLM fallback is used only when native extraction is sparse.
    # Keep Docling figure blocks (and their crop links), replace sparse text/table
    # output with one page transcription so corrupted native text is not retained.
    figures = [b for b in page.get("blocks", []) if b.get("type") == "figure"]
    page_no = int(page["page_no"])
    page["blocks"] = figures + [{
        "type": "text",
        "lang": "unknown",
        "text": transcript.strip(),
        "block_id": f"p{page_no:04d}_vlm",
    }]


def _process_one(pdf_path: Path, converter, validator: Draft202012Validator) -> tuple[bool, str]:
    relative = pdf_path.relative_to(settings.DOCUMENTS_DIR)
    output_path = (settings.OUTPUT_DIR / relative).with_suffix(".json")
    crop_dir = output_path.parent / f"{output_path.stem}_images"
    if settings.SKIP_EXISTING and output_path.exists():
        logger.info("Skip existing output: %s", relative)
        return True, "skipped"

    if settings.MAX_PAGES:
        page_count = docling.count_pdf_pages(pdf_path)
        if page_count > settings.MAX_PAGES:
            return True, f"skipped ({page_count} pages exceeds limit {settings.MAX_PAGES})"

    output, errors, notes = docling.process_document(
        converter, pdf_path, validator, crop_dir=crop_dir
    )
    for note in notes:
        logger.info("%s: %s", relative, note)
    if errors:
        return False, "initial schema validation failed: " + " | ".join(errors[:3])

    output["document"].update({
        "doc_id": pdf_path.stem,
        "title": pdf_path.stem,
        "category": relative.parts[0] if relative.parts else "unknown",
    })

    pages = output.get("pages", [])
    plans = plan_document(pages)
    if settings.USE_VLM:
        figure_count = enrich_figure_blocks(
            _all_blocks(pages), device=settings.VLM_DEVICE
        )
        if figure_count:
            logger.info("%s: VLM described %d figure crop(s)", relative, figure_count)

        routed = [plan for plan in plans if plan.send_page_image_to_vlm]
        if routed:
            pdf = pdfium.PdfDocument(str(pdf_path))
            try:
                for plan in routed:
                    page = next(p for p in pages if int(p["page_no"]) == plan.page_no)
                    page_image = crop_dir / f"p{plan.page_no:04d}_page.png"
                    try:
                        _render_page(pdf, plan.page_no, page_image)
                        page["image_path"] = str(page_image.resolve())
                    except Exception:
                        logger.exception("Could not render %s page %d", relative, plan.page_no)
                        continue

                    if plan.text_chars < settings.LOW_TEXT_CHAR_THRESHOLD and settings.USE_VLM_FOR_LOW_TEXT_PAGES:
                        transcript = transcribe_page_image(page_image, settings.VLM_DEVICE)
                        if transcript:
                            _replace_sparse_page_text(page, transcript)
                            logger.info("%s page %d: populated sparse page from VLM image", relative, plan.page_no)
                        continue

                    if settings.USE_VLM_FOR_ARABIC_NUMBER_DENSE_PAGES:
                        visual_numbers = read_page_numbers(page_image, settings.VLM_DEVICE)
                        if visual_numbers:
                            corrected = reconcile_reversed_numbers(page.get("blocks", []), visual_numbers)
                            if corrected:
                                logger.warning(
                                    "%s page %d: corrected %d RTL-reversed numeric token(s) using page-image confirmation",
                                    relative, plan.page_no, corrected,
                                )
                            else:
                                logger.info(
                                    "%s page %d: numeric sequence could not be safely reconciled; retained Docling values",
                                    relative, plan.page_no,
                                )
            finally:
                pdf.close()
    elif any(plan.send_page_image_to_vlm for plan in plans):
        logger.info("%s: VLM disabled; page-image routes were not processed", relative)

    _reset_block_ids(pages)
    final_errors = OutputValidator(settings.SCHEMA_PATH).validate(output)
    if final_errors:
        return False, "final schema validation failed: " + " | ".join(final_errors[:3])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return True, "saved"


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if not settings.SCHEMA_PATH.is_file():
        raise FileNotFoundError(f"Schema file not found: {settings.SCHEMA_PATH}")
    _configure_extractor()

    schema = json.loads(settings.SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    docs = _documents()
    logger.info("Found %d PDF(s) under %s", len(docs), settings.DOCUMENTS_DIR)
    if not docs:
        return 0

    converter = docling.build_converter()
    succeeded = failed = skipped = 0
    for index, path in enumerate(docs, start=1):
        logger.info("[%d/%d] %s", index, len(docs), path.relative_to(settings.DOCUMENTS_DIR))
        try:
            ok, status = _process_one(path, converter, validator)
            if not ok:
                failed += 1
                logger.error("Failed: %s — %s", path, status)
            elif status == "skipped" or status.startswith("skipped "):
                skipped += 1
                logger.info("%s", status)
            else:
                succeeded += 1
                logger.info("%s", status)
        except Exception as exc:
            failed += 1
            logger.error("Failed: %s (%s: %s)", path, type(exc).__name__, exc)
            logger.debug("%s", traceback.format_exc())

    logger.info("Finished: %d saved, %d skipped, %d failed", succeeded, skipped, failed)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

