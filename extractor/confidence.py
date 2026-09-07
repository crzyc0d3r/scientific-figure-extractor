"""Document-level OCR confidence from the per-page scores."""

from __future__ import annotations

from dataclasses import dataclass, field

from extractor.schema import OcrPage

DEFAULT_THRESHOLD = 0.8


@dataclass
class ConfidenceReport:
    """Average page confidence plus the pages that fall below the threshold."""

    threshold: float
    page_scores: dict[int, float] = field(default_factory=dict)
    document_score: float | None = None
    low_pages: list[int] = field(default_factory=list)
    pages_without_score: list[int] = field(default_factory=list)

    @property
    def is_reliable(self) -> bool:
        """True when a score exists and no page is flagged."""
        return self.document_score is not None and not self.low_pages

    def describe(self) -> str:
        """One-line summary for logs and the UI."""
        if self.document_score is None:
            return "OCR confidence: not reported"
        text = f"OCR confidence: {self.document_score:.2f} (threshold {self.threshold:.2f})"
        if self.low_pages:
            pages = ", ".join(str(index + 1) for index in self.low_pages)
            text += f"; low-confidence pages: {pages}"
        return text


def summarize_confidence(pages: list[OcrPage], threshold: float = DEFAULT_THRESHOLD) -> ConfidenceReport:
    """Average the per-page scores and flag pages below ``threshold``."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    report = ConfidenceReport(threshold=threshold)
    for page in pages:
        if page.average_confidence is None:
            report.pages_without_score.append(page.index)
            continue
        report.page_scores[page.index] = page.average_confidence
        if page.average_confidence < threshold:
            report.low_pages.append(page.index)
    if report.page_scores:
        report.document_score = round(sum(report.page_scores.values()) / len(report.page_scores), 4)
    return report
