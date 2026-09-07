"""JSON schema sent to Mistral OCR and the pydantic models used downstream.

``DOCUMENT_ANNOTATION_FORMAT`` is passed as ``document_annotation_format`` to
``client.ocr.process``: the OCR model fills one ``FigureRecord`` per figure it finds
in the whole document. ``BBOX_ANNOTATION_FORMAT`` (optional) asks for a short
classification of every embedded image.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- OCR request schemas

FIGURE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "figures": {
            "type": "array",
            "description": "Every figure in the document, in reading order.",
            "items": {
                "type": "object",
                "properties": {
                    "figure_id": {
                        "type": "string",
                        "description": "Figure label as printed, e.g. 'Figure 1' or 'Fig. 2B'.",
                    },
                    "page_number": {
                        "type": "integer",
                        "description": (
                            "1-based position of the page inside this PDF file (first page = 1). "
                            "Never use a printed journal page number from a header or footer."
                        ),
                    },
                    "title": {"type": "string", "description": "Figure title or the caption's first clause."},
                    "caption": {"type": "string", "description": "Full caption text, verbatim."},
                    "chart_type": {
                        "type": "string",
                        "description": (
                            "bar, line, scatter, box plot, histogram, heatmap, survival curve, "
                            "dose-response, forest plot, western blot, micrograph, photograph, "
                            "schematic, other"
                        ),
                    },
                    "x_axis": {"type": "string", "description": "X-axis label with units, if any."},
                    "y_axis": {"type": "string", "description": "Y-axis label with units, if any."},
                    "experimental_conditions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Treatment arms, groups or conditions compared.",
                    },
                    "data_summary": {
                        "type": "string",
                        "description": "Key values, ranges or trends stated in the caption or text.",
                    },
                },
                "required": ["figure_id", "page_number", "title", "caption", "chart_type"],
            },
        }
    },
    "required": ["figures"],
}

DOCUMENT_ANNOTATION_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "figures",
        "description": "Structured list of the figures in a scientific document.",
        "schema_definition": FIGURE_SCHEMA,
        "strict": False,
    },
}

IMAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "image_type": {
            "type": "string",
            "description": "chart, micrograph, blot, photograph, schematic, table, logo, other",
        },
        "short_description": {"type": "string", "description": "One sentence describing the image."},
    },
    "required": ["image_type"],
}

BBOX_ANNOTATION_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "image_annotation",
        "description": "Classification of one embedded image.",
        "schema_definition": IMAGE_SCHEMA,
        "strict": False,
    },
}


# --------------------------------------------------------------------------- normalised OCR output


class OcrImage(BaseModel):
    """An embedded image on a page, with its bounding box in page pixels."""

    id: str
    image_base64: str | None = None
    top_left_x: int | None = None
    top_left_y: int | None = None
    bottom_right_x: int | None = None
    bottom_right_y: int | None = None
    annotation: str | None = Field(default=None, description="bbox annotation JSON, when requested")


class OcrBlock(BaseModel):
    """A layout block (text, title, caption, image, table, ...)."""

    type: str
    content: str | None = None
    top_left_x: int | None = None
    top_left_y: int | None = None
    bottom_right_x: int | None = None
    bottom_right_y: int | None = None
    image_id: str | None = None
    confidence: float | None = None


class OcrPage(BaseModel):
    """One page of OCR output."""

    index: int = Field(description="0-based page index")
    markdown: str = ""
    images: list[OcrImage] = Field(default_factory=list)
    blocks: list[OcrBlock] = Field(default_factory=list)
    width: int | None = None
    height: int | None = None
    dpi: int | None = None
    average_confidence: float | None = None
    minimum_confidence: float | None = None


class OcrDocument(BaseModel):
    """Whole-document OCR result plus the parsed document annotation."""

    model: str = ""
    pages: list[OcrPage] = Field(default_factory=list)
    document_annotation: dict[str, Any] | None = None
    pages_processed: int | None = None
    doc_size_bytes: int | None = None

    @property
    def figure_records(self) -> list[FigureRecord]:
        """Figures listed in the document annotation (empty when the annotation is missing)."""
        if not self.document_annotation:
            return []
        raw = self.document_annotation.get("figures") or []
        return [FigureRecord.from_raw(item, position) for position, item in enumerate(raw, start=1)]


# --------------------------------------------------------------------------- figures


class FigureRecord(BaseModel):
    """One figure as described by the OCR document annotation."""

    figure_id: str
    page_number: int | None = Field(default=None, description="1-based page reported by OCR")
    title: str = ""
    caption: str = ""
    chart_type: str = "unknown"
    x_axis: str | None = None
    y_axis: str | None = None
    experimental_conditions: list[str] = Field(default_factory=list)
    data_summary: str = ""

    @classmethod
    def from_raw(cls, item: dict[str, Any], position: int) -> FigureRecord:
        """Tolerant constructor for model output that may omit or mistype fields."""
        conditions = item.get("experimental_conditions") or item.get("conditions") or []
        if isinstance(conditions, str):
            conditions = [conditions]
        page = item.get("page_number")
        try:
            page = int(page) if page is not None else None
        except (TypeError, ValueError):
            page = None
        return cls(
            figure_id=str(item.get("figure_id") or f"Figure {position}"),
            page_number=page,
            title=str(item.get("title") or ""),
            caption=str(item.get("caption") or ""),
            chart_type=str(item.get("chart_type") or "unknown"),
            x_axis=item.get("x_axis") or None,
            y_axis=item.get("y_axis") or None,
            experimental_conditions=[str(c) for c in conditions],
            data_summary=str(item.get("data_summary") or ""),
        )


MatchMethod = Literal["caption", "reported_page", "same_id", "unmatched"]


class ExtractedFigure(FigureRecord):
    """A figure record joined with the embedded image it most likely refers to."""

    page_index: int | None = Field(default=None, description="0-based page the figure was matched to")
    image_id: str | None = None
    image_base64: str | None = None
    match_method: MatchMethod = "unmatched"
    match_overlap: float = 0.0

    @property
    def image_data_uri(self) -> str | None:
        """Base64 payload as a ``data:`` URI (what multimodal models accept)."""
        if not self.image_base64:
            return None
        if self.image_base64.startswith("data:"):
            return self.image_base64
        return f"data:image/png;base64,{self.image_base64}"


# --------------------------------------------------------------------------- analysis output


class FigureAnalysis(BaseModel):
    """What the multimodal analyst returns for one figure."""

    figure_id: str
    chart_type: str = Field(description="Most precise chart descriptor after looking at the image")
    main_finding: str = Field(description="One declarative sentence with direction and magnitude")
    variables_compared: list[str] = Field(default_factory=list)
    quantitative_observations: list[str] = Field(
        default_factory=list, description="Values, p-values, fold changes readable from the chart"
    )
    interpretation: str = Field(default="", description="Why the result matters, two or three sentences")
    tags: list[str] = Field(default_factory=list, description="4-8 short indexing tags")
    is_quantitative_chart: bool = Field(
        default=True,
        description="True only for plotted data (bar, line, scatter, box, heatmap, survival, ...); "
        "false for micrographs, blots, photographs, schematics.",
    )
    is_legible_and_consistent: bool = Field(
        default=True,
        description="True only if axes/labels are readable and the image matches the caption.",
    )
    rejection_reason: str | None = Field(default=None, description="Why a check failed, if it did")


class FigureAnalysisList(BaseModel):
    """Analyst output for one batch."""

    figures: list[FigureAnalysis] = Field(default_factory=list)
