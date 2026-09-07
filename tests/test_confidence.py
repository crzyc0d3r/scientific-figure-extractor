"""Document-level confidence."""

from __future__ import annotations

import pytest

from extractor.confidence import summarize_confidence
from extractor.schema import OcrPage


def test_average_and_low_page_flagging(pages: list[OcrPage]) -> None:
    report = summarize_confidence(pages, threshold=0.8)
    assert report.document_score == pytest.approx((0.95 + 0.7) / 2, abs=1e-4)
    assert report.low_pages == [1]
    assert report.pages_without_score == [2]
    assert report.is_reliable is False
    assert "low-confidence pages: 2" in report.describe()


def test_reliable_document() -> None:
    pages = [OcrPage(index=0, average_confidence=0.9), OcrPage(index=1, average_confidence=0.85)]
    report = summarize_confidence(pages, threshold=0.8)
    assert report.is_reliable is True
    assert report.document_score == 0.875
    assert report.describe() == "OCR confidence: 0.88 (threshold 0.80)"


def test_no_scores_at_all() -> None:
    report = summarize_confidence([OcrPage(index=0), OcrPage(index=1)])
    assert report.document_score is None
    assert report.low_pages == []
    assert report.describe() == "OCR confidence: not reported"
    assert report.is_reliable is False


def test_threshold_validation() -> None:
    with pytest.raises(ValueError):
        summarize_confidence([], threshold=1.5)
