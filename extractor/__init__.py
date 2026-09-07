"""Turn the figures in a scientific PDF into structured data.

Two separate stages, on purpose:

* **OCR reads text.** One Mistral OCR request returns page text, layout blocks,
  embedded images and a document-level JSON annotation listing every figure
  (``extractor.ocr``, ``extractor.schema``).
* **Vision reads charts.** A CrewAI Flow batches the matched figures and runs a
  multimodal analyst agent on the images (``extractor.flow``, ``extractor.analyst``).

Everything in between (``matching``, ``confidence``, ``batching``) is plain Python
and unit tested, so OCR mistakes stay visible instead of compounding inside prompts.
"""

from extractor.schema import (
    ExtractedFigure,
    FigureAnalysis,
    FigureAnalysisList,
    FigureRecord,
    OcrDocument,
    OcrImage,
    OcrPage,
)

__all__ = [
    "ExtractedFigure",
    "FigureAnalysis",
    "FigureAnalysisList",
    "FigureRecord",
    "OcrDocument",
    "OcrImage",
    "OcrPage",
]
