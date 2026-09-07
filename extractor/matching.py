"""Match structured figure records to the embedded images OCR extracted.

The document annotation says *what* each figure is; the page objects say *where*
the images are. Joining them:

1. Split the caption (falling back to the title) into words of four or more
   letters and compare against every page's OCR text. The page with the strongest
   overlap wins, provided the caption has enough tokens and the overlap clears a
   threshold.
2. If the caption is too short or ambiguous, fall back to the ``page_number`` the
   OCR model reported (1-based; the 0-based reading is tried first, then the raw
   value in case the model ignored the convention).
3. Hand out images with a per-page cursor, top to bottom, so two figures on the
   same page get two different images. A figure id that was already assigned
   (the annotation sometimes lists "Figure 2" and "Fig. 2" separately) reuses its
   image instead of consuming a new one; ``batching.dedupe_by_image`` drops the
   repeat later.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from extractor.schema import ExtractedFigure, FigureRecord, OcrImage, OcrPage

WORD_RE = re.compile(r"[a-zA-Z]{4,}")
MIN_MATCH_TOKENS = 4
MIN_MATCH_OVERLAP = 0.6


def tokens(text: str) -> set[str]:
    """Lower-cased words of four or more letters."""
    return {word.lower() for word in WORD_RE.findall(text or "")}


def normalize_figure_id(figure_id: str) -> str:
    """``"Fig. 2"`` and ``"Figure 2"`` -> ``"figure2"``."""
    text = figure_id.lower().strip()
    text = re.sub(r"\bfigs?\.?\b", "figure", text)
    text = re.sub(r"\bsupplementary\b", "s", text)
    return re.sub(r"[^a-z0-9]", "", text)


def resolve_page_by_caption(text: str, page_tokens: dict[int, set[str]]) -> tuple[int | None, float]:
    """Best-overlapping page index for ``text`` and the overlap ratio.

    Returns ``(None, overlap)`` when the caption has too few tokens or the best
    overlap is below :data:`MIN_MATCH_OVERLAP`.
    """
    caption = tokens(text)
    if len(caption) < MIN_MATCH_TOKENS:
        return None, 0.0
    best_index: int | None = None
    best_overlap = 0.0
    for index, words in page_tokens.items():
        if not words:
            continue
        overlap = len(caption & words) / len(caption)
        if overlap > best_overlap:
            best_index, best_overlap = index, overlap
    if best_overlap < MIN_MATCH_OVERLAP:
        return None, best_overlap
    return best_index, best_overlap


def images_top_to_bottom(page: OcrPage) -> list[OcrImage]:
    """Images with base64 payloads, ordered by their vertical position."""
    images = [image for image in page.images if image.image_base64]
    return sorted(images, key=lambda image: image.top_left_y if image.top_left_y is not None else 0)


@dataclass
class ImageCursor:
    """Per-page cursor so successive figures on one page take successive images."""

    images: dict[int, list[OcrImage]]
    position: dict[int, int] = field(default_factory=dict)

    @classmethod
    def from_pages(cls, pages: list[OcrPage]) -> ImageCursor:
        return cls(images={page.index: images_top_to_bottom(page) for page in pages})

    def remaining(self, page_index: int) -> int:
        return len(self.images.get(page_index, [])) - self.position.get(page_index, 0)

    def take(self, page_index: int) -> OcrImage | None:
        """Next unused image on the page, or ``None`` when the page is exhausted.

        Returning ``None`` beats reusing the last image, which would silently pair
        the figure with a picture that belongs to another one.
        """
        if self.remaining(page_index) <= 0:
            return None
        index = self.position.get(page_index, 0)
        self.position[page_index] = index + 1
        return self.images[page_index][index]


def fallback_page_index(record: FigureRecord, cursor: ImageCursor) -> int | None:
    """Page index from the OCR-reported 1-based page number, preferring one with images left."""
    if record.page_number is None:
        return None
    candidates = [record.page_number - 1, record.page_number]
    for candidate in candidates:
        if candidate >= 0 and cursor.remaining(candidate) > 0:
            return candidate
    return max(record.page_number - 1, 0)


def match_figures(records: list[FigureRecord], pages: list[OcrPage]) -> list[ExtractedFigure]:
    """Join every figure record with its most likely page and image."""
    page_tokens = {page.index: tokens(page.markdown) for page in pages}
    cursor = ImageCursor.from_pages(pages)
    assigned: dict[str, ExtractedFigure] = {}
    result: list[ExtractedFigure] = []

    for record in records:
        key = normalize_figure_id(record.figure_id)
        previous = assigned.get(key)
        if previous is not None:
            result.append(_with_match(record, previous.page_index, previous_image(previous), "same_id", previous.match_overlap))
            continue

        page_index, overlap = resolve_page_by_caption(record.caption or record.title, page_tokens)
        method = "caption"
        if page_index is None:
            page_index = fallback_page_index(record, cursor)
            method = "reported_page" if page_index is not None else "unmatched"
        image = cursor.take(page_index) if page_index is not None else None
        figure = _with_match(record, page_index, image, method, overlap)
        assigned[key] = figure
        result.append(figure)
    return result


def previous_image(figure: ExtractedFigure) -> OcrImage | None:
    """Rebuild the image object an already-matched figure was given."""
    if figure.image_id is None and figure.image_base64 is None:
        return None
    return OcrImage(id=figure.image_id or "", image_base64=figure.image_base64)


def _with_match(
    record: FigureRecord,
    page_index: int | None,
    image: OcrImage | None,
    method: str,
    overlap: float,
) -> ExtractedFigure:
    return ExtractedFigure(
        **record.model_dump(),
        page_index=page_index,
        image_id=image.id if image else None,
        image_base64=image.image_base64 if image else None,
        match_method=method,  # type: ignore[arg-type]
        match_overlap=round(overlap, 3),
    )
