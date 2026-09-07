"""Shared fixtures: telemetry off, package importable, small hand-built OCR pages."""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extractor.schema import FigureRecord, OcrImage, OcrPage  # noqa: E402


def image(identifier: str, y: int, payload: str) -> OcrImage:
    return OcrImage(id=identifier, top_left_y=y, image_base64=payload)


@pytest.fixture
def pages() -> list[OcrPage]:
    """Three pages: one image, two images, two images (one of them a repeated logo)."""
    return [
        OcrPage(
            index=0,
            markdown="Introduction. Figure 1. Dose-response curve of compound alpha on viability after treatment.",
            images=[image("p0-logo", 10, "LOGO"), image("p0-a", 400, "IMG-A")],
            average_confidence=0.95,
        ),
        OcrPage(
            index=1,
            markdown=(
                "Figure 2. Kaplan-Meier survival curves for animals treated with vehicle or compound alpha. "
                "Figure 3. Representative western blot of caspase cleavage over time."
            ),
            images=[image("p1-b", 900, "IMG-B"), image("p1-a", 300, "IMG-C")],
            average_confidence=0.7,
        ),
        OcrPage(
            index=2,
            markdown="Figure 4. Scatter plot of tumour volume versus plasma concentration across animals.",
            images=[image("p2-logo", 10, "LOGO"), image("p2-a", 500, "IMG-D")],
            average_confidence=None,
        ),
    ]


def record(figure_id: str, caption: str, page_number: int | None = None, chart_type: str = "line") -> FigureRecord:
    return FigureRecord(figure_id=figure_id, caption=caption, page_number=page_number, chart_type=chart_type)
