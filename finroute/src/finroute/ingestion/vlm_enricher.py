"""Use PaddleOCR-VL-1.6 on figure crops or selected full-page images."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

MODEL_ID = "PaddlePaddle/PaddleOCR-VL-1.6"
MAX_PIXELS = 1280 * 28 * 28


def _resolve_device(torch, requested: str) -> str:
    requested = requested.lower()
    if requested in {"cuda", "gpu", "gpu:0", "cuda:0"}:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU was requested, but PyTorch CUDA is unavailable")
        return "cuda:0"
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested == "cpu":
        return "cpu"
    raise ValueError("device must be 'auto', 'cpu', 'gpu', or 'cuda'")


class FigureVLM:
    """Lazily load the VLM and describe one existing figure crop at a time."""

    def __init__(self, device: str = "auto", model_id: str = MODEL_ID):
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "VLM dependencies are missing. Install torch, transformers>=5, and pillow."
            ) from exc

        self.device = _resolve_device(torch, device)
        if self.device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

        logger.info("Loading %s on %s", model_id, self.device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=dtype
        ).to(self.device).eval()
        self.torch = torch

    def _generate(self, image_path: str | Path, prompt: str, max_new_tokens: int) -> str:
        from PIL import Image

        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Figure crop not found: {path}")

        with Image.open(path) as source:
            image = source.convert("RGB")

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }]
        image_processor = self.processor.image_processor
        size = getattr(image_processor, "size", None)
        if isinstance(size, dict) and size.get("shortest_edge") is not None:
            shortest_edge = size["shortest_edge"]
        elif getattr(size, "shortest_edge", None) is not None:
            shortest_edge = size.shortest_edge
        else:
            shortest_edge = getattr(image_processor, "min_pixels", 28 * 28 * 4)

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={
                "images_kwargs": {
                    "size": {
                        "shortest_edge": shortest_edge,
                        "longest_edge": MAX_PIXELS,
                    }
                }
            },
        ).to(self.device)

        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )

        input_length = inputs["input_ids"].shape[-1]
        description = self.processor.decode(
            output[0][input_length:], skip_special_tokens=True
        ).strip()
        return description or "Description unavailable"

    def describe(self, image_path: str | Path, kind: str = "image") -> str:
        if kind.lower() == "chart":
            prompt = (
                "Chart Recognition: Describe the chart, its visible labels, "
                "units, and trends. Do not guess values that are not legible."
            )
        else:
            prompt = (
                "Describe this figure in concise Arabic. Identify only visible "
                "components, labels, arrows, and relationships. Do not infer "
                "facts that are not visible."
            )
        return self._generate(image_path, prompt, 512)

    def transcribe_page(self, image_path: str | Path) -> str:
        """Read a page image as a visual fallback; this does not call OCR software."""
        prompt = (
            "Visually transcribe the legible printed content on this document page. "
            "Preserve every number, decimal separator, percent sign, date, and "
            "printed label exactly as it appears. Preserve the visible reading "
            "order. For tables, write each row on a separate line with cells "
            "separated by |. Do not summarize, translate, infer, or correct values. "
            "Return only the transcription."
        )
        return self._generate(image_path, prompt, 1024)

    def read_page_numbers(self, image_path: str | Path) -> str:
        """Return only visible numeric tokens for conservative number checking."""
        prompt = (
            "Inspect this page image. Return every visibly printed numeric token "
            "in normal reading order, including years, dates, decimals, percentages, "
            "table values, and page numbers. Ignore numbers inside charts, diagrams, "
            "and photos. Copy each token exactly. Separate "
            "tokens with a single | character. Return no words or explanation."
        )
        return self._generate(image_path, prompt, 512)


_instances: dict[str, FigureVLM] = {}


def describe_figure(
    image_path: str | Path, kind: str = "image", device: str = "auto"
) -> str:
    """Describe a crop; return a readable fallback if model inference fails."""
    try:
        import torch

        resolved = _resolve_device(torch, device)
        if resolved not in _instances:
            _instances[resolved] = FigureVLM(resolved)
        return _instances[resolved].describe(image_path, kind)
    except Exception:
        logger.exception("VLM failed for %s", image_path)
        return "Description unavailable"


def transcribe_page_image(
    image_path: str | Path, device: str = "auto"
) -> str | None:
    """Transcribe a rendered page visually; return None if inference fails."""
    try:
        import torch

        resolved = _resolve_device(torch, device)
        if resolved not in _instances:
            _instances[resolved] = FigureVLM(resolved)
        result = _instances[resolved].transcribe_page(image_path)
        return result if result and result != "Description unavailable" else None
    except Exception:
        logger.exception("Page VLM failed for %s", image_path)
        return None


def read_page_numbers(image_path: str | Path, device: str = "auto") -> str | None:
    """Visually read number tokens to verify suspected RTL reversals."""
    try:
        import torch

        resolved = _resolve_device(torch, device)
        if resolved not in _instances:
            _instances[resolved] = FigureVLM(resolved)
        result = _instances[resolved].read_page_numbers(image_path)
        return result or None
    except Exception:
        logger.exception("VLM number check failed for %s", image_path)
        return None


def enrich_figure_blocks(
    blocks: Iterable[dict], *, device: str = "auto"
) -> int:
    """Add VLM descriptions to figure blocks with existing ``image_path`` crops.

    Returns the number of figure blocks updated. Missing crops are skipped.
    """
    updated = 0
    for block in blocks:
        if block.get("type") != "figure":
            continue
        figure = block.get("figure") or {}
        image_path = figure.get("image_path")
        if not image_path or not Path(image_path).is_file():
            continue
        figure["description"] = describe_figure(
            image_path, figure.get("kind", "image"), device
        )
        block["figure"] = figure
        updated += 1
    return updated
