"""End-to-end orchestration shared by the CLI and the Streamlit app."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from extractor.batching import DEFAULT_BATCH_SIZE
from extractor.confidence import DEFAULT_THRESHOLD, ConfidenceReport, summarize_confidence
from extractor.flow import FigureFlow, FigureFlowState
from extractor.matching import match_figures
from extractor.schema import ExtractedFigure, FigureAnalysis, OcrDocument


@dataclass
class PipelineResult:
    """Everything produced for one document."""

    document: OcrDocument
    figures: list[ExtractedFigure]
    confidence: ConfidenceReport
    state: FigureFlowState
    summary: dict[str, Any]

    @property
    def accepted(self) -> list[FigureAnalysis]:
        return self.state.accepted

    def figure_by_id(self, figure_id: str) -> ExtractedFigure | None:
        for figure in self.figures:
            if figure.figure_id == figure_id:
                return figure
        return None


def run_pipeline(
    document: OcrDocument,
    analyst: Any = None,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_attempts: int = 3,
    retry_delay: float = 2.0,
    threshold: float = DEFAULT_THRESHOLD,
    verbose: bool = False,
) -> PipelineResult:
    """Match figures to images, score OCR confidence, then run the analysis flow.

    ``verbose=False`` silences CrewAI's per-method flow banners; the flow keeps its
    own log in ``state.log`` either way.
    """
    figures = match_figures(document.figure_records, document.pages)
    confidence = summarize_confidence(document.pages, threshold)
    flow = FigureFlow(analyst=analyst, suppress_flow_events=not verbose)
    summary = flow.kickoff(
        inputs={
            "figures": [figure.model_dump() for figure in figures],
            "batch_size": batch_size,
            "max_attempts": max_attempts,
            "retry_delay": retry_delay,
        }
    )
    return PipelineResult(document=document, figures=figures, confidence=confidence, state=flow.state, summary=summary)
