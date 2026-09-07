"""Pure helpers used by the flow: image de-duplication, batching, retries, output checks."""

from __future__ import annotations

import hashlib
import re
import time
from typing import Callable, Iterable, Sequence, TypeVar

from extractor.schema import ExtractedFigure, FigureAnalysis

T = TypeVar("T")

DEFAULT_BATCH_SIZE = 5

# Chart types that are images of things rather than plots of data.
NON_QUANTITATIVE_RE = re.compile(
    r"micrograph|microscop|western\s*blot|\bblot\b|\bgel\b|photo|histolog|immunofluorescence|"
    r"schematic|illustration|diagram|cartoon|workflow|table",
    re.IGNORECASE,
)


def image_fingerprint(image_base64: str) -> str:
    """Stable hash of the image payload (data-URI prefix ignored)."""
    payload = image_base64.split(",", 1)[1] if image_base64.startswith("data:") else image_base64
    return hashlib.sha256(payload.encode("ascii", "ignore")).hexdigest()


def dedupe_by_image(figures: Iterable[ExtractedFigure]) -> tuple[list[ExtractedFigure], list[tuple[str, str]]]:
    """Drop figures whose image was already claimed by an earlier figure.

    Returns ``(kept, dropped)`` where ``dropped`` lists ``(dropped_id, kept_id)`` pairs.
    Figures without an image are kept (the analyst reports them as unverifiable).
    """
    seen: dict[str, str] = {}
    kept: list[ExtractedFigure] = []
    dropped: list[tuple[str, str]] = []
    for figure in figures:
        if not figure.image_base64:
            kept.append(figure)
            continue
        key = image_fingerprint(figure.image_base64)
        if key in seen:
            dropped.append((figure.figure_id, seen[key]))
            continue
        seen[key] = figure.figure_id
        kept.append(figure)
    return kept, dropped


def batched(items: Sequence[T], size: int = DEFAULT_BATCH_SIZE) -> list[list[T]]:
    """Split ``items`` into consecutive lists of at most ``size`` elements."""
    if size <= 0:
        raise ValueError("size must be positive")
    return [list(items[start : start + size]) for start in range(0, len(items), size)]


def with_retries(
    operation: Callable[[], T],
    attempts: int = 3,
    delay: float = 0.0,
    on_error: Callable[[int, Exception], None] | None = None,
) -> T:
    """Call ``operation`` until it succeeds or ``attempts`` are exhausted.

    ``on_error(attempt_number, exc)`` is invoked after each failed attempt; the last
    exception is re-raised when every attempt fails.
    """
    if attempts <= 0:
        raise ValueError("attempts must be positive")
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:  # noqa: BLE001 - the caller decides what is retryable
            last_error = exc
            if on_error:
                on_error(attempt, exc)
            if attempt < attempts and delay > 0:
                time.sleep(delay)
    assert last_error is not None
    raise last_error


def looks_non_quantitative(chart_type: str) -> bool:
    """Code-side check on the chart type label (micrographs, blots, photos, schematics)."""
    return bool(NON_QUANTITATIVE_RE.search(chart_type or ""))


def validate_analysis(analysis: FigureAnalysis, figure: ExtractedFigure | None = None) -> str | None:
    """Return a rejection reason, or ``None`` when the analysis should be kept.

    Combines the analyst's own verdicts with a keyword check on the chart type, so a
    blot never slips through just because the model ticked the wrong box.
    """
    if figure is not None and not figure.image_base64:
        return "no image could be matched to this figure"
    if looks_non_quantitative(analysis.chart_type):
        return f"chart_type '{analysis.chart_type}' is not a quantitative chart"
    if figure is not None and looks_non_quantitative(figure.chart_type) and not analysis.is_quantitative_chart:
        return f"OCR and analyst agree '{figure.chart_type}' is not a quantitative chart"
    if not analysis.is_quantitative_chart:
        return analysis.rejection_reason or "analyst judged the image is not a quantitative chart"
    if not analysis.is_legible_and_consistent:
        return analysis.rejection_reason or "image is not legible or does not match its caption"
    if not analysis.main_finding.strip():
        return "analyst returned no main finding"
    return None
