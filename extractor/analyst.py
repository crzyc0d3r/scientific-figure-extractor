"""The multimodal analyst: one CrewAI agent that looks at a batch of figure images.

The agent runs on Mistral Small through CrewAI's ``LLM`` (``mistral/mistral-small-latest``,
override with ``FIGURE_ANALYST_MODEL``). ``multimodal=True`` gives it the
"Add image to content" tool; each figure's image is passed as a ``data:`` URI in the
task description and the agent is told to load it before answering.

``analyze_batch`` has the signature the flow expects (``Analyst``), so an offline
stand-in can be injected for tests and the demo.
"""

from __future__ import annotations

import os
from typing import Callable

from crewai import LLM, Agent, Crew, Process, Task

from extractor.schema import ExtractedFigure, FigureAnalysisList

DEFAULT_ANALYST_MODEL = "mistral/mistral-small-latest"

Analyst = Callable[[list[ExtractedFigure]], FigureAnalysisList]


def analyst_model() -> str:
    """Model id for the analyst agent."""
    return os.getenv("FIGURE_ANALYST_MODEL", DEFAULT_ANALYST_MODEL).strip() or DEFAULT_ANALYST_MODEL


def build_analyst_llm() -> LLM:
    """CrewAI LLM for the analyst (Mistral key comes from ``MISTRAL_API_KEY``)."""
    if not os.getenv("MISTRAL_API_KEY") and analyst_model().startswith("mistral/"):
        raise RuntimeError("MISTRAL_API_KEY is not set (use --demo for the offline path).")
    return LLM(model=analyst_model(), temperature=0.0)


def build_analyst_agent(llm: LLM | None = None) -> Agent:
    """Multimodal figure analyst."""
    return Agent(
        role="Scientific Figure Analyst",
        goal=(
            "Read each chart image and return precise, structured findings: chart type, the single "
            "main result with direction and magnitude, the variables compared, every number that can "
            "be read off the figure, a short interpretation and indexing tags."
        ),
        backstory=(
            "You are an experimental scientist who reviews figures for systematic reviews. You trust "
            "the image over the caption, you never invent values, and you flag images that are not "
            "data charts or that you cannot read."
        ),
        llm=llm or build_analyst_llm(),
        multimodal=True,
        allow_delegation=False,
        verbose=False,
        max_iter=12,
    )


def describe_figure(figure: ExtractedFigure) -> str:
    """Plain-text block for one figure (no curly braces: CrewAI interpolates them)."""
    lines = [
        f"figure_id: {figure.figure_id}",
        f"page: {figure.page_index + 1 if figure.page_index is not None else 'unknown'}",
        f"chart_type (from OCR): {figure.chart_type}",
        f"title: {figure.title}",
        f"caption: {figure.caption}",
        f"x_axis: {figure.x_axis or '-'}",
        f"y_axis: {figure.y_axis or '-'}",
        f"experimental_conditions: {', '.join(figure.experimental_conditions) or '-'}",
        f"data_summary: {figure.data_summary or '-'}",
        f"image_url: {figure.image_data_uri or 'none'}",
    ]
    return "\n".join(lines)


def build_analysis_task(agent: Agent, figures: list[ExtractedFigure]) -> Task:
    """One task per batch; output validated against ``FigureAnalysisList``."""
    blocks = "\n\n".join(describe_figure(figure) for figure in figures)
    return Task(
        name="analyze_figures",
        description=(
            "You receive figures extracted from a scientific paper by an OCR pass. Each block below has "
            "the OCR's text fields and an image_url holding the figure image as a data URI.\n\n"
            "For EVERY figure whose image_url is not 'none', first call the 'Add image to content' tool "
            "with that exact image_url so you can look at the chart. Never judge a figure from its "
            "caption alone when an image is available.\n\n"
            "Then, for every figure, produce one entry with: figure_id (copied exactly); chart_type "
            "(most precise descriptor you can see: bar chart, line chart, scatter plot, box plot, "
            "heatmap, survival curve, dose-response curve, western blot, micrograph, ...); "
            "main_finding (one declarative sentence with direction and magnitude); variables_compared "
            "(every group, arm or variable shown); quantitative_observations (every value, p-value, "
            "fold change or percentage readable from the image or caption; empty list if none); "
            "interpretation (two or three sentences on why the result matters); tags (4-8 short "
            "indexing tags: compounds, targets, assays, disease areas, statistics); "
            "is_quantitative_chart (true only for plotted data, false for micrographs, blots, "
            "photographs, schematics); is_legible_and_consistent (true only if axes and labels are "
            "readable AND the image matches the caption; false when no image was available); "
            "rejection_reason (one sentence when either flag is false, otherwise null).\n\n"
            "Return every figure, including the ones that fail the checks.\n\n"
            f"Figures:\n\n{blocks}"
        ),
        expected_output=(
            "A JSON object with one key, figures: a list with one entry per input figure containing "
            "figure_id, chart_type, main_finding, variables_compared, quantitative_observations, "
            "interpretation, tags, is_quantitative_chart, is_legible_and_consistent and rejection_reason."
        ),
        agent=agent,
        output_pydantic=FigureAnalysisList,
    )


def build_analyst_crew(figures: list[ExtractedFigure], llm: LLM | None = None, verbose: bool = False) -> Crew:
    """Single-agent, single-task crew for one batch."""
    agent = build_analyst_agent(llm)
    return Crew(agents=[agent], tasks=[build_analysis_task(agent, figures)], process=Process.sequential, verbose=verbose)


def analyze_batch(figures: list[ExtractedFigure]) -> FigureAnalysisList:
    """Run the analyst crew on one batch and return its structured output."""
    result = build_analyst_crew(figures).kickoff()
    output = result.pydantic
    if isinstance(output, FigureAnalysisList):
        return output
    if result.json_dict:
        return FigureAnalysisList(**result.json_dict)
    raise ValueError(f"Analyst returned no structured output: {result.raw[:200]}")
