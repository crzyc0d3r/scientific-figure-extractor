"""CrewAI Flow that turns matched figures into validated analyses.

Steps (each one is a flow method):

1. ``validate_document`` - abort when the document has no figures.
2. ``dedupe_figures``    - drop figures that point at the same image.
3. ``analyze_batches``   - groups of five, each with retries, through the analyst.
4. ``validate_outputs``  - keep quantitative, legible, caption-consistent charts;
                           record the rest as rejected (hidden from the summary).
5. ``collect_results``   - build the summary dict returned by ``kickoff``.

The analyst is injectable (``FigureFlow(analyst=...)``) so tests and the demo can
run the whole flow without an LLM.
"""

from __future__ import annotations

from typing import Any

from crewai.flow.flow import Flow, listen, router, start
from pydantic import BaseModel, Field

from extractor.batching import DEFAULT_BATCH_SIZE, batched, dedupe_by_image, validate_analysis, with_retries
from extractor.schema import ExtractedFigure, FigureAnalysis


class FigureFlowState(BaseModel):
    """Everything the flow reads and writes."""

    figures: list[ExtractedFigure] = Field(default_factory=list)
    batch_size: int = DEFAULT_BATCH_SIZE
    max_attempts: int = 3
    retry_delay: float = 2.0

    deduped: list[ExtractedFigure] = Field(default_factory=list)
    dropped_duplicates: list[tuple[str, str]] = Field(default_factory=list)
    analyses: list[FigureAnalysis] = Field(default_factory=list)
    accepted: list[FigureAnalysis] = Field(default_factory=list)
    rejected: list[tuple[str, str]] = Field(default_factory=list, description="(figure_id, reason)")
    failed_batches: list[list[str]] = Field(default_factory=list)
    log: list[str] = Field(default_factory=list)
    status: str = "pending"
    error: str | None = None


class FigureFlow(Flow[FigureFlowState]):
    """validate -> dedupe -> analyse in batches -> validate outputs -> collect."""

    analyst: Any = Field(default=None, exclude=True, description="Callable[[list[ExtractedFigure]], FigureAnalysisList]")

    def _log(self, message: str) -> None:
        self.state.log.append(message)

    def _analyst(self) -> Any:
        if self.analyst is not None:
            return self.analyst
        from extractor.analyst import analyze_batch  # lazy: needs an API key only when used

        return analyze_batch

    # ------------------------------------------------------------------ 1. validate

    @start()
    def validate_document(self) -> str:
        """Abort early when OCR found no figures."""
        if not self.state.figures:
            self.state.status = "empty"
            self.state.error = "No figures were extracted from the document."
            self._log("validate: no figures")
            return "empty"
        with_image = sum(1 for figure in self.state.figures if figure.image_base64)
        self._log(f"validate: {len(self.state.figures)} figures, {with_image} with an image")
        self.state.status = "validated"
        return "ok"

    @router(validate_document)
    def route_after_validation(self, verdict: str) -> str:
        return "run_analysis" if verdict == "ok" else "stop_early"

    # ------------------------------------------------------------------ 2. dedupe

    @listen("run_analysis")
    def dedupe_figures(self) -> int:
        """Drop figures whose image was already claimed."""
        kept, dropped = dedupe_by_image(self.state.figures)
        self.state.deduped = kept
        self.state.dropped_duplicates = dropped
        for dropped_id, kept_id in dropped:
            self._log(f"dedupe: dropped {dropped_id} (same image as {kept_id})")
        self._log(f"dedupe: {len(kept)} unique figures")
        return len(kept)

    # ------------------------------------------------------------------ 3. analyse

    @listen(dedupe_figures)
    def analyze_batches(self, _: int) -> int:
        """Batches of ``batch_size`` figures, each attempted up to ``max_attempts`` times."""
        analyst = self._analyst()
        batches = batched(self.state.deduped, self.state.batch_size)
        self._log(f"analyze: {len(batches)} batch(es) of up to {self.state.batch_size}")
        for number, batch in enumerate(batches, start=1):
            ids = [figure.figure_id for figure in batch]

            def _on_error(attempt: int, exc: Exception, ids: list[str] = ids) -> None:
                self._log(f"analyze: batch {ids} attempt {attempt} failed: {type(exc).__name__}: {exc}")

            try:
                output = with_retries(
                    lambda batch=batch: analyst(batch),
                    attempts=self.state.max_attempts,
                    delay=self.state.retry_delay,
                    on_error=_on_error,
                )
            except Exception:  # noqa: BLE001 - recorded, the flow continues with other batches
                self.state.failed_batches.append(ids)
                self._log(f"analyze: batch {number} skipped after {self.state.max_attempts} attempts")
                continue
            self.state.analyses.extend(output.figures)
            self._log(f"analyze: batch {number} returned {len(output.figures)} analyses")
        return len(self.state.analyses)

    # ------------------------------------------------------------------ 4. validate outputs

    @listen(analyze_batches)
    def validate_outputs(self, _: int) -> int:
        """Keep quantitative, legible, consistent charts; record everything else as rejected."""
        by_id = {figure.figure_id: figure for figure in self.state.deduped}
        for analysis in self.state.analyses:
            reason = validate_analysis(analysis, by_id.get(analysis.figure_id))
            if reason is None:
                self.state.accepted.append(analysis)
            else:
                self.state.rejected.append((analysis.figure_id, reason))
                self._log(f"validate outputs: rejected {analysis.figure_id}: {reason}")
        self._log(f"validate outputs: {len(self.state.accepted)} accepted, {len(self.state.rejected)} rejected")
        return len(self.state.accepted)

    # ------------------------------------------------------------------ 5. collect

    @listen(validate_outputs)
    def collect_results(self, _: int) -> dict[str, Any]:
        """Summary returned by ``kickoff``; rejected figures are counted but not listed."""
        self.state.status = "done" if not self.state.failed_batches else "partial"
        if self.state.failed_batches:
            failed = ", ".join(", ".join(ids) for ids in self.state.failed_batches)
            self.state.error = f"Analysis failed for: {failed}"
        return self.summary()

    @listen("stop_early")
    def handle_empty_document(self) -> dict[str, Any]:
        return self.summary()

    def summary(self) -> dict[str, Any]:
        """Serialisable outcome (accepted analyses only)."""
        return {
            "status": self.state.status,
            "error": self.state.error,
            "figures_in": len(self.state.figures),
            "unique_figures": len(self.state.deduped),
            "duplicates_dropped": len(self.state.dropped_duplicates),
            "analyses": [analysis.model_dump() for analysis in self.state.accepted],
            "rejected_count": len(self.state.rejected),
            "failed_batches": self.state.failed_batches,
        }
