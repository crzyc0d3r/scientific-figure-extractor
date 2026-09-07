"""One Mistral OCR request per document, normalised into :class:`OcrDocument`.

The request asks for everything at once: page markdown, layout blocks, embedded
images as base64, per-page confidence scores and a document-level JSON annotation
that follows :data:`extractor.schema.DOCUMENT_ANNOTATION_FORMAT`.

``to_document`` accepts either the SDK response object or a plain dict with the same
shape, which is how the fixture in ``fixtures/`` is loaded for offline runs. The same
request/schema works against a self-hosted OCR deployment: point ``MISTRAL_OCR_URL``
at it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from extractor.schema import (
    BBOX_ANNOTATION_FORMAT,
    DOCUMENT_ANNOTATION_FORMAT,
    OcrBlock,
    OcrDocument,
    OcrImage,
    OcrPage,
)

DEFAULT_OCR_MODEL = "mistral-ocr-latest"


def ocr_model() -> str:
    """Model id, overridable with ``MISTRAL_OCR_MODEL``."""
    return os.getenv("MISTRAL_OCR_MODEL", DEFAULT_OCR_MODEL).strip() or DEFAULT_OCR_MODEL


def build_client(api_key: str | None = None) -> Any:
    """Construct the ``mistralai`` client (imported lazily so offline mode needs no SDK)."""
    key = api_key or os.getenv("MISTRAL_API_KEY")
    if not key:
        raise RuntimeError("MISTRAL_API_KEY is not set (use --demo for the offline path).")
    from mistralai.client import Mistral

    server_url = os.getenv("MISTRAL_OCR_URL")
    if server_url:
        return Mistral(api_key=key, server_url=server_url)
    return Mistral(api_key=key)


def run_ocr(client: Any, pdf_path: str | Path, *, annotate_images: bool = False) -> OcrDocument:
    """Upload the PDF, run one OCR request with document annotations, delete the upload."""
    path = Path(pdf_path)
    uploaded = client.files.upload(
        file={"file_name": path.name, "content": path.read_bytes()},
        purpose="ocr",
    )
    try:
        kwargs: dict[str, Any] = {
            "model": ocr_model(),
            "document": {"type": "file", "file_id": uploaded.id},
            "document_annotation_format": DOCUMENT_ANNOTATION_FORMAT,
            "include_image_base64": True,
            "include_blocks": True,
            "confidence_scores_granularity": "page",
        }
        if annotate_images:
            kwargs["bbox_annotation_format"] = BBOX_ANNOTATION_FORMAT
        response = client.ocr.process(**kwargs)
    finally:
        try:
            client.files.delete(file_id=uploaded.id)
        except Exception:  # best effort: do not leave papers in remote storage
            pass
    return to_document(response)


# --------------------------------------------------------------------------- normalisation


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Attribute or key access, so SDK objects and dicts normalise the same way."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _parse_annotation(raw: Any) -> dict[str, Any] | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _first(obj: Any, *names: str) -> Any:
    """First non-None value among several attribute/key names (raw SDK vs normalised shape)."""
    for name in names:
        value = _get(obj, name)
        if value is not None:
            return value
    return None


def _score(container: Any, raw: Any, nested_name: str, flat_name: str) -> float | None:
    """Confidence score from the SDK's nested ``confidence_scores`` or the flat normalised field."""
    value = _get(container, nested_name)
    return value if value is not None else _get(raw, flat_name)


def _to_image(raw: Any) -> OcrImage:
    return OcrImage(
        id=str(_get(raw, "id", "")),
        image_base64=_get(raw, "image_base64"),
        top_left_x=_get(raw, "top_left_x"),
        top_left_y=_get(raw, "top_left_y"),
        bottom_right_x=_get(raw, "bottom_right_x"),
        bottom_right_y=_get(raw, "bottom_right_y"),
        annotation=_first(raw, "image_annotation", "annotation"),
    )


def _to_block(raw: Any) -> OcrBlock:
    scores = _get(raw, "confidence_scores")
    return OcrBlock(
        type=str(_get(raw, "type", "unknown")),
        content=_get(raw, "content"),
        top_left_x=_get(raw, "top_left_x"),
        top_left_y=_get(raw, "top_left_y"),
        bottom_right_x=_get(raw, "bottom_right_x"),
        bottom_right_y=_get(raw, "bottom_right_y"),
        image_id=_get(raw, "image_id"),
        confidence=_score(scores, raw, "average_content_confidence_score", "confidence"),
    )


def _to_page(raw: Any, position: int) -> OcrPage:
    dims = _get(raw, "dimensions") or raw
    scores = _get(raw, "confidence_scores")
    index = _get(raw, "index")
    return OcrPage(
        index=int(index) if index is not None else position,
        markdown=_get(raw, "markdown", "") or "",
        images=[_to_image(img) for img in (_get(raw, "images") or [])],
        blocks=[_to_block(block) for block in (_get(raw, "blocks") or [])],
        width=_get(dims, "width"),
        height=_get(dims, "height"),
        dpi=_get(dims, "dpi"),
        average_confidence=_score(scores, raw, "average_page_confidence_score", "average_confidence"),
        minimum_confidence=_score(scores, raw, "minimum_page_confidence_score", "minimum_confidence"),
    )


def to_document(response: Any) -> OcrDocument:
    """Normalise an ``OCRResponse`` (or an equivalent dict) into :class:`OcrDocument`."""
    usage = _get(response, "usage_info") or response  # normalised shape keeps these at top level
    pages = [_to_page(page, position) for position, page in enumerate(_get(response, "pages") or [])]
    return OcrDocument(
        model=str(_get(response, "model", "") or ""),
        pages=pages,
        document_annotation=_parse_annotation(_get(response, "document_annotation")),
        pages_processed=_get(usage, "pages_processed"),
        doc_size_bytes=_get(usage, "doc_size_bytes"),
    )


# --------------------------------------------------------------------------- JSON round trip


def load_ocr_json(path: str | Path) -> OcrDocument:
    """Load a raw OCR response saved as JSON (fixtures, or ``save_ocr_json`` output)."""
    with open(path, encoding="utf-8") as handle:
        return to_document(json.load(handle))


def save_ocr_json(document: OcrDocument, path: str | Path) -> None:
    """Persist the normalised document (re-loadable with :func:`load_ocr_json`)."""
    payload = document.model_dump()
    if payload.get("document_annotation") is not None:
        payload["document_annotation"] = json.dumps(payload["document_annotation"])
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
