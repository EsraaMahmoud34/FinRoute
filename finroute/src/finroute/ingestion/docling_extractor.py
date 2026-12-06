import json
import re
import traceback
from html import escape, unescape
from html.parser import HTMLParser
from pathlib import Path

import pypdfium2 as pdfium
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import ContentLayer, PictureItem, TableItem, TextItem
from jsonschema import Draft202012Validator

try:
    from finroute.core import config as settings
    from .arabic_table_fixer import fix_arabic_table_html as _shared_table_fixer
except ImportError:  # support direct execution from the src directory
    settings = None
    from arabic_table_fixer import fix_arabic_table_html as _shared_table_fixer


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = settings.DOCUMENTS_DIR if settings else BASE_DIR / "data" / "documents"
OUTPUT_DIR = settings.OUTPUT_DIR if settings else BASE_DIR / "data" / "extracted_json"
SCHEMA_PATH = settings.SCHEMA_PATH if settings else BASE_DIR / "schemas" / "finroute_v4_2_lite.schema (1).json"

# The ONE category (top-level folder inside data/) to process in this run.
# Use None to process every category.
CATEGORY = None

# Only PDFs with FEWER pages than this are converted. Longer ones are skipped.
MAX_PAGES = settings.MAX_PAGES if settings else 200

# OCR is OFF for this stage (Docling native extraction only).
USE_OCR = False

# Save cropped PNG images for figures/charts (ready for the VLM stage later).
SAVE_FIGURE_CROPS = settings.SAVE_FIGURE_CROPS if settings else True
IMAGE_SCALE = settings.IMAGE_SCALE if settings else 2.0

# Repair numbers that Docling scrambles because the PDF stores them in pieces.
FIX_SPLIT_NUMBERS = settings.FIX_SPLIT_NUMBERS if settings else True
PERCENT_AFTER_NUMBER = True

# Fix Arabic RTL tables (column order + reversed words inside Arabic cells).
FIX_ARABIC_TABLES = settings.FIX_ARABIC_TABLES if settings else True

# Keep page headers and footers; automatically retries without them if schema rejects.
INCLUDE_HEADERS_FOOTERS = settings.INCLUDE_HEADERS_FOOTERS if settings else True

# Flag pages whose extracted native text has fewer chars than this (for later OCR/VLM routing).
LOW_TEXT_CHAR_THRESHOLD = settings.LOW_TEXT_CHAR_THRESHOLD if settings else 30

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".html",
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp",
}

SKIP_EXISTING = settings.SKIP_EXISTING if settings else False


# ==========================================
# 2. BOUNDING BOX NORMALIZATION
# ==========================================

def normalize_bbox(item, doc):
    """
    Convert Docling bounding boxes into:
    [x0, y0, x1, y1] normalized to 0-1000, top-left origin.
    """
    if not getattr(item, "prov", None):
        return None

    prov = item.prov[0]
    page = doc.pages.get(prov.page_no)
    if page is None or page.size is None:
        return None

    width = page.size.width
    height = page.size.height
    if width <= 0 or height <= 0:
        return None

    bbox = prov.bbox
    origin = getattr(bbox.coord_origin, "value", bbox.coord_origin)

    x0 = bbox.l / width * 1000
    x1 = bbox.r / width * 1000

    if origin == "BOTTOMLEFT":
        y0 = (height - bbox.t) / height * 1000
        y1 = (height - bbox.b) / height * 1000
    else:
        y0 = bbox.t / height * 1000
        y1 = bbox.b / height * 1000

    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)

    return [
        max(0, min(1000, round(x0))),
        max(0, min(1000, round(y0))),
        max(0, min(1000, round(x1))),
        max(0, min(1000, round(y1))),
    ]


# ==========================================
# 3. ARABIC TABLE HTML POST-PROCESSOR
# ==========================================

_AR_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_NUM_ONLY_RE = re.compile(r"^[0-9\u0660-\u0669.,/%+\-–—()\[\]\s:*]+$")


class _DoclingTableParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.caption = ""
        self._in_caption = False
        self._cap_buf = []
        self.rows = []
        self._cur_row = None
        self._cur_cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "caption":
            self._in_caption = True
            self._cap_buf = []
        elif tag == "tr":
            self._cur_row = []
        elif tag in ("th", "td") and self._cur_row is not None:
            self._cur_cell = (tag, dict(attrs), [])

    def handle_endtag(self, tag):
        if tag == "caption":
            self._in_caption = False
            self.caption = "".join(self._cap_buf).strip()
        elif tag in ("th", "td") and self._cur_cell is not None:
            c_tag, c_attrs, buf = self._cur_cell
            self._cur_row.append((c_tag, c_attrs, "".join(buf).strip()))
            self._cur_cell = None
        elif tag == "tr" and self._cur_row is not None:
            if self._cur_row:
                self.rows.append(self._cur_row)
            self._cur_row = None

    def handle_data(self, data):
        if self._in_caption:
            self._cap_buf.append(data)
        elif self._cur_cell is not None:
            self._cur_cell[2].append(data)

    def handle_entityref(self, name):
        self.handle_data(f"&{name};")

    def handle_charref(self, name):
        self.handle_data(f"&#{name};")


def _fix_arabic_cell(text: str) -> str:
    s = unescape(text).strip()
    if not s:
        return s
    ar_cnt = len(_AR_CHAR_RE.findall(s))
    en_cnt = len(_LATIN_CHAR_RE.findall(s))
    if ar_cnt == 0 or en_cnt > 3 or _NUM_ONLY_RE.fullmatch(s):
        return s
    words = s.split()
    if len(words) <= 1:
        return s
    joined = " ".join(reversed(words))
    if ")" in joined and "(" in joined and joined.find(")") < joined.find("("):
        joined = joined.translate(str.maketrans("()", ")("))
    return joined


def fix_arabic_table_html(html: str) -> str:
    return _shared_table_fixer(html)

    if not html or not html.strip() or not _AR_CHAR_RE.search(html):
        return html
    p = _DoclingTableParser()
    p.feed(html)
    if not p.rows:
        return html

    all_text = " ".join(c[2] for r in p.rows for c in r)
    is_rtl_table = len(_AR_CHAR_RE.findall(all_text)) > len(_LATIN_CHAR_RE.findall(all_text))
    if not is_rtl_table:
        return html

    out = ["<table>"]
    if p.caption:
        out.append(f"<caption>{escape(unescape(p.caption))}</caption>")
    out.append("<tbody>")
    for row in p.rows:
        row_parts = []
        for tag, attrs, txt in reversed(row):
            fixed_txt = _fix_arabic_cell(txt)
            attr_str = ""
            for ak in ("colspan", "rowspan"):
                if ak in attrs:
                    attr_str += f' {ak}="{attrs[ak]}"'
            if attrs.get("dir") == "rtl" or _AR_CHAR_RE.search(fixed_txt):
                attr_str += ' dir="rtl"'
            row_parts.append(f"<{tag}{attr_str}>{escape(fixed_txt)}</{tag}>")
        out.append("<tr>" + "".join(row_parts) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


# ==========================================
# 4. MAP DOCLING ELEMENTS TO FINROUTE
# ==========================================

LABEL_MAPPING = {
    "title": "heading",
    "section_header": "heading",
    "text": "text",
    "paragraph": "text",
    "list_item": "list",
    "footnote": "footnote",
    "caption": "caption",
    "page_header": "header",
    "page_footer": "footer",
    "formula": "equation",
}


def map_block(item, doc, crop_dir=None, fig_counter=None):
    """
    Convert one Docling item into a FinRoute block dict.
    Returns None for empty or unsupported items.
    """
    raw_label = getattr(item.label, "value", str(item.label))
    label = raw_label.lower().split(".")[-1]
    bbox = normalize_bbox(item, doc)
    page_no = item.prov[0].page_no if getattr(item, "prov", None) else None

    # TABLE
    if isinstance(item, TableItem) or label == "table":
        html = item.export_to_html(doc=doc)
        if FIX_ARABIC_TABLES:
            html = fix_arabic_table_html(html)

        if len(html.strip()) >= 7:
            block = {
                "type": "table",
                "lang": "mixed",
                "table": {"html": html},
            }
        else:
            # Empty table (e.g. scanned page without OCR): keep schema valid
            block = {
                "type": "figure",
                "lang": "unknown",
                "figure": {
                    "kind": "other",
                    "description": "Empty table detected on unextracted page; pending OCR/VLM.",
                },
            }
        if bbox:
            block["bbox"] = bbox
        return block

    # FIGURE / IMAGE / CHART
    if isinstance(item, PictureItem) or label in ("picture", "figure", "chart"):
        kind = "chart" if label == "chart" else "image"
        crop_path = None

        if SAVE_FIGURE_CROPS and crop_dir is not None and page_no is not None:
            try:
                image = item.get_image(doc)
                if image is not None:
                    crop_dir.mkdir(parents=True, exist_ok=True)
                    idx = (fig_counter[0] + 1) if fig_counter is not None else (id(item) % 10000)
                    if fig_counter is not None:
                        fig_counter[0] = idx
                    target = crop_dir / f"p{page_no:04d}_fig_{idx:03d}.png"
                    image.save(target)
                    crop_path = str(target)
            except Exception:
                crop_path = None

        block = {
            "type": "figure",
            "lang": "unknown",
            "figure": {
                "kind": kind,
                "description": (
                    "Figure detected by Docling. "
                    "Visual extraction pending VLM processing."
                ),
            },
        }
        if crop_path:
            block["figure"]["image_path"] = crop_path
        if bbox:
            block["bbox"] = bbox
        return block

    # EQUATION
    if label == "formula":
        equation_text = (getattr(item, "text", "") or "").strip()
        if not equation_text:
            return None
        block = {
            "type": "equation",
            "lang": "unknown",
            "latex": equation_text,
        }
        if bbox:
            block["bbox"] = bbox
        return block

    # TEXT / HEADINGS / LISTS / FOOTNOTES / HEADERS / FOOTERS / OTHER
    if isinstance(item, TextItem) or hasattr(item, "text"):
        text = (getattr(item, "text", "") or "").strip()
        if not text:
            return None
        block = {
            "type": LABEL_MAPPING.get(label, "other"),
            "lang": "unknown",
            "text": text,
        }
        if bbox:
            block["bbox"] = bbox
        return block

    return None


# ==========================================
# 5. EXTRACT ONE DOCUMENT
# ==========================================

def build_converter():
    """Create the converter once and reuse it for every file."""
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = USE_OCR
    pipeline_options.do_table_structure = True
    pipeline_options.generate_page_images = SAVE_FIGURE_CROPS
    if SAVE_FIGURE_CROPS:
        pipeline_options.images_scale = IMAGE_SCALE

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def count_text_chars(doc, page_no: int) -> int:
    """Count native text characters Docling extracted on a given page."""
    total = 0
    for item, _level in doc.iterate_items():
        if not isinstance(item, TextItem):
            continue
        prov = item.prov[0] if getattr(item, "prov", None) else None
        if prov and prov.page_no == page_no:
            total += len(item.text or "")
    return total


def build_output(doc, include_furniture, crop_dir=None):
    """Turn a Docling document into the FinRoute JSON structure."""
    output = {
        "schema_version": "4.2",
        "document": {"language": "unknown"},
        "pages": [],
    }

    for page_no in sorted(doc.pages.keys()):
        output["pages"].append({
            "page_no": int(page_no),
            "blocks": [],
        })

    pages_lookup = {page["page_no"]: page for page in output["pages"]}

    if include_furniture:
        layers = {ContentLayer.BODY, ContentLayer.FURNITURE}
        items = doc.iterate_items(included_content_layers=layers)
    else:
        items = doc.iterate_items()

    fig_counter = [0]
    for item, _level in items:
        if not getattr(item, "prov", None):
            continue

        page_no = item.prov[0].page_no
        if page_no not in pages_lookup:
            continue

        block = map_block(item, doc, crop_dir=crop_dir, fig_counter=fig_counter)
        if block is None:
            continue

        pages_lookup[page_no]["blocks"].append(block)

    # Assign block IDs in reading order
    for page in output["pages"]:
        pno = page["page_no"]
        for idx, block in enumerate(page["blocks"], start=1):
            block["block_id"] = f"p{pno:04d}_b{idx:03d}"

    return output


# ==========================================
# 5b. REPAIR NUMBERS SPLIT INTO PIECES
# ==========================================

_NUM_CELL = re.compile(r"[0-9\u0660-\u0669.,\u066b\u066c%\u066a]+")
_HAS_DIGIT_OR_PCT = re.compile(r"[0-9\u0660-\u0669%\u066a]")
_PERCENT = {"%", "\u066a"}
_TOUCH = 1.0
_SAME_LINE = 3.0


def find_split_numbers(pdf_doc, page_no):
    from docling_core.types.doc.page import TextCellUnit

    page = pdf_doc.get_page(page_no)
    cells = []

    for c in page.iterate_cells(TextCellUnit.LINE):
        t = c.text.strip()
        if t and _NUM_CELL.fullmatch(t) and _HAS_DIGIT_OR_PCT.search(t):
            r = c.rect
            xs = [r.r_x0, r.r_x1, r.r_x2, r.r_x3]
            ys = [r.r_y0, r.r_y1, r.r_y2, r.r_y3]
            cells.append((t, min(xs), max(xs), sum(ys) / 4))

    cells.sort(key=lambda c: c[3])
    lines, current = [], []
    for c in cells:
        if current and abs(c[3] - current[-1][3]) > _SAME_LINE:
            lines.append(current)
            current = []
        current.append(c)
    if current:
        lines.append(current)

    fixes = []
    for line in lines:
        line.sort(key=lambda c: c[1])
        chains, chain = [], [line[0]]
        for c in line[1:]:
            if abs(c[1] - chain[-1][2]) <= _TOUCH:
                chain.append(c)
            else:
                chains.append(chain)
                chain = [c]
        chains.append(chain)

        for ch in chains:
            if len(ch) < 2:
                continue
            pieces = [c[0] for c in ch]
            docling_text = " ".join(reversed(pieces))
            digits = "".join(p for p in pieces if p not in _PERCENT)
            has_pct = any(p in _PERCENT for p in pieces)

            if PERCENT_AFTER_NUMBER:
                fixed = digits + ("%" if has_pct else "")
            else:
                fixed = "".join(pieces)

            if fixed != docling_text:
                fixes.append((docling_text, fixed))

    return fixes


def fix_split_numbers(output, pdf_path):
    from docling_parse.pdf_parser import DoclingPdfParser

    pdf_doc = DoclingPdfParser().load(str(pdf_path))
    total = 0

    for page in output["pages"]:
        fixes = find_split_numbers(pdf_doc, page["page_no"])
        fixes.sort(key=lambda f: len(f[0]), reverse=True)

        for block in page["blocks"]:
            text = block.get("text")
            if not text:
                continue

            for docling_text, fixed in fixes:
                pattern = re.compile(
                    r"(?<![0-9.,])" + re.escape(docling_text) + r"(?![0-9])"
                )
                text, n = pattern.subn(lambda m, f=fixed: f, text)
                total += n

            block["text"] = text

    return total


def process_document(converter, doc_path, validator, crop_dir=None):
    notes = []

    result = converter.convert(doc_path)
    if str(result.status).lower().endswith("failure"):
        raise RuntimeError(f"Docling conversion failed: {result.status}")

    doc = result.document
    is_pdf = doc_path.suffix.lower() == ".pdf"

    # Check if any pages have almost no native text (useful to know for VLM/OCR routing later)
    low_pages = [
        pno for pno in sorted(doc.pages.keys())
        if count_text_chars(doc, pno) < LOW_TEXT_CHAR_THRESHOLD
    ]
    if low_pages:
        notes.append(f"low-text pages (<{LOW_TEXT_CHAR_THRESHOLD} chars): {low_pages}")

    def make(include_furniture, save_crops_dir):
        out = build_output(doc, include_furniture, crop_dir=save_crops_dir)
        if FIX_SPLIT_NUMBERS and is_pdf:
            try:
                n = fix_split_numbers(out, doc_path)
                notes.append(f"repaired {n} split numbers")
            except Exception as exc:
                notes.append(f"number repair skipped ({type(exc).__name__}: {exc})")
        return out

    output = make(INCLUDE_HEADERS_FOOTERS, crop_dir)
    errors = validate_output(output, validator)

    if errors and INCLUDE_HEADERS_FOOTERS:
        notes.clear()
        if low_pages:
            notes.append(f"low-text pages (<{LOW_TEXT_CHAR_THRESHOLD} chars): {low_pages}")
        retry = make(False, crop_dir)
        retry_errors = validate_output(retry, validator)
        if not retry_errors:
            notes.append("headers/footers removed (schema rejected them)")
            return retry, [], notes

    return output, errors, notes


# ==========================================
# 6. VALIDATE JSON AGAINST SCHEMA
# ==========================================

def validate_output(output, validator):
    errors = sorted(
        validator.iter_errors(output),
        key=lambda error: str(list(error.absolute_path))
    )
    messages = []
    for error in errors:
        path = ".".join(str(part) for part in error.absolute_path)
        messages.append(f"{path or 'root'}: {error.message}")
    return messages


# ==========================================
# 7. FOLDER HANDLING
# ==========================================

def find_documents(data_dir, category):
    root = data_dir
    if category:
        matches = [
            d for d in data_dir.iterdir()
            if d.is_dir() and d.name.lower() == category.lower()
        ]
        if not matches:
            available = [d.name for d in data_dir.iterdir() if d.is_dir()]
            raise FileNotFoundError(
                f"Category folder '{category}' not found in {data_dir}.\n"
                f"Folders found: {available}"
            )
        root = matches[0]

    files = [
        p for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and not p.name.startswith("~$")
    ]
    return sorted(files)


def build_output_paths(files, data_dir, output_dir):
    stem_counts = {}
    for f in files:
        key = f.relative_to(data_dir).with_suffix("")
        stem_counts[key] = stem_counts.get(key, 0) + 1

    mapping = {}
    for f in files:
        rel = f.relative_to(data_dir)
        if stem_counts[rel.with_suffix("")] > 1:
            out_rel = rel.with_name(rel.name + ".json")
        else:
            out_rel = rel.with_suffix(".json")
        mapping[f] = output_dir / out_rel
    return mapping


def count_pdf_pages(pdf_path):
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        return len(pdf)
    finally:
        pdf.close()


def save_output(output, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=4)


# ==========================================
# 8. MAIN
# ==========================================

def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data folder not found: {DATA_DIR}")
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Schema not found: {SCHEMA_PATH}")

    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        validator = Draft202012Validator(json.load(f))

    files = find_documents(DATA_DIR, CATEGORY)
    mapping = build_output_paths(files, DATA_DIR, OUTPUT_DIR)

    print(f"Category: {CATEGORY or 'ALL'}")
    print(f"Found {len(files)} documents")
    print(f"OCR: {'ON' if USE_OCR else 'OFF'} | "
          f"Arabic Table Fix: {'ON' if FIX_ARABIC_TABLES else 'OFF'} | "
          f"Figure Crops: {'ON' if SAVE_FIGURE_CROPS else 'OFF'} | "
          f"Max pages: {('under ' + str(MAX_PAGES)) if MAX_PAGES else 'no limit'}")

    if not files:
        return

    converter = build_converter()

    done, skipped_existing = 0, 0
    too_long = []
    failed = []

    for n, doc_path in enumerate(files, start=1):
        rel = doc_path.relative_to(DATA_DIR)
        out_path = mapping[doc_path]
        crop_dir = (out_path.parent / f"{out_path.stem}_images") if SAVE_FIGURE_CROPS else None

        print(f"[{n}/{len(files)}] {rel}")

        if SKIP_EXISTING and out_path.exists():
            print("    skipped (JSON already exists)")
            skipped_existing += 1
            continue

        try:
            if MAX_PAGES and doc_path.suffix.lower() == ".pdf":
                pages = count_pdf_pages(doc_path)
                if pages >= MAX_PAGES:
                    print(f"    skipped: {pages} pages (limit is under {MAX_PAGES})")
                    too_long.append((rel, pages))
                    continue

            output, errors, notes = process_document(converter, doc_path, validator, crop_dir=crop_dir)

            for note in notes:
                print(f"    {note}")

            if errors:
                failed.append((rel, "schema validation: " + " | ".join(errors[:3])))
                print(f"    FAILED schema validation ({len(errors)} errors)")
                continue

            save_output(output, out_path)
            done += 1

        except Exception as exc:
            failed.append((rel, f"{type(exc).__name__}: {exc}"))
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc()

    print("\n========== SUMMARY ==========")
    print(f"Converted:            {done}")
    print(f"Already existed:      {skipped_existing}")
    print(f"Skipped (too long):   {len(too_long)}")
    print(f"Failed:               {len(failed)}")

    if too_long or failed:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if too_long:
        report = OUTPUT_DIR / "_skipped_too_long.txt"
        with open(report, "w", encoding="utf-8") as f:
            for rel, pages in too_long:
                f.write(f"{rel}\t{pages} pages\n")
        print(f"Too-long files listed in: {report}")

    if failed:
        report = OUTPUT_DIR / "_failed.txt"
        with open(report, "w", encoding="utf-8") as f:
            for rel, reason in failed:
                f.write(f"{rel}\t{reason}\n")
        print(f"Failed files listed in: {report}")

    print("=============================")


if __name__ == "__main__":
    main()
