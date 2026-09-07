"""Offline stand-ins: a canned analyst and a flaky wrapper that exercises the retry loop."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from extractor.matching import normalize_figure_id
from extractor.schema import ExtractedFigure, FigureAnalysis, FigureAnalysisList

FIXTURE_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "sample_ocr.json"

_CANNED: dict[str, dict] = {
    "figure1": {
        "chart_type": "dose-response curve",
        "main_finding": "NX-14 reduced HeLa viability in a dose-dependent manner with an IC50 of about 2.1 uM after 48 h.",
        "variables_compared": ["NX-14 concentration (0.1-30 uM)", "cell viability (%)"],
        "quantitative_observations": ["IC50 = 2.1 uM", "viability < 10% at 30 uM", "three replicates, s.d. error bars"],
        "interpretation": "The sigmoidal response and low-micromolar IC50 indicate potent, saturable cytotoxicity, consistent with an on-target mechanism rather than nonspecific toxicity.",
        "tags": ["NX-14", "HeLa", "viability assay", "IC50", "dose-response", "resazurin"],
    },
    "figure2": {
        "chart_type": "survival curve",
        "main_finding": "NX-14 treatment extended median survival of xenograft-bearing mice from 21 to 34 days versus vehicle.",
        "variables_compared": ["vehicle", "NX-14 10 mg/kg daily"],
        "quantitative_observations": ["median survival 21 vs 34 days", "log-rank p = 0.003", "n = 12 per arm"],
        "interpretation": "A 13-day median survival benefit with a significant log-rank test supports in vivo efficacy at a tolerated dose.",
        "tags": ["NX-14", "xenograft", "Kaplan-Meier", "survival", "log-rank", "in vivo"],
    },
    "figure3": {
        "chart_type": "western blot",
        "main_finding": "Cleaved caspase-3 signal increases over 24 h of NX-14 exposure.",
        "variables_compared": ["0 h", "6 h", "12 h", "24 h"],
        "quantitative_observations": [],
        "interpretation": "Blot bands suggest apoptosis induction but are not quantified.",
        "tags": ["caspase-3", "western blot", "apoptosis"],
        "is_quantitative_chart": False,
        "rejection_reason": "Western blot image, not a plotted data chart.",
    },
    "figure4": {
        "chart_type": "scatter plot",
        "main_finding": "Tumour volume at day 21 fell as plasma NX-14 concentration rose (Pearson r = -0.78).",
        "variables_compared": ["plasma NX-14 concentration (ng/mL)", "tumour volume (mm3)"],
        "quantitative_observations": ["Pearson r = -0.78", "p < 0.001"],
        "interpretation": "The strong negative correlation links exposure to anti-tumour effect, which is useful for dose selection.",
        "tags": ["NX-14", "pharmacokinetics", "tumour volume", "correlation", "exposure-response"],
    },
    "figure5": {
        "chart_type": "bar chart",
        "main_finding": "Mean tumour weight at study end was lowest in the NX-14 high-dose group.",
        "variables_compared": ["vehicle", "NX-14 low dose", "NX-14 high dose"],
        "quantitative_observations": ["vehicle ~1.2 g", "high dose ~0.4 g"],
        "interpretation": "Endpoint tumour weight corroborates the volume measurements with a dose-ordered effect.",
        "tags": ["NX-14", "tumour weight", "bar chart", "dose groups", "endpoint"],
    },
    "figure6": {
        "chart_type": "heatmap",
        "main_finding": "Pro-apoptotic genes were up-regulated and anti-apoptotic genes down-regulated 24 h after NX-14.",
        "variables_compared": ["BAX", "BAK1", "CASP3", "BCL2", "MCL1", "vehicle vs NX-14"],
        "quantitative_observations": ["BAX log2FC ~ +2.1", "BCL2 log2FC ~ -1.6"],
        "interpretation": "The expression pattern points to intrinsic apoptosis as the mechanism behind the viability loss.",
        "tags": ["NX-14", "gene expression", "heatmap", "apoptosis", "BCL2", "BAX"],
    },
}


def fake_analyst(batch: list[ExtractedFigure]) -> FigureAnalysisList:
    """Return canned analyses for the fixture figures (generic ones for anything else)."""
    analyses: list[FigureAnalysis] = []
    for figure in batch:
        canned = _CANNED.get(normalize_figure_id(figure.figure_id))
        if canned is None:
            analyses.append(
                FigureAnalysis(
                    figure_id=figure.figure_id,
                    chart_type=figure.chart_type,
                    main_finding=f"Offline stand-in analysis for {figure.figure_id}.",
                    interpretation="No canned analysis is available for this figure.",
                    is_legible_and_consistent=bool(figure.image_base64),
                    rejection_reason=None if figure.image_base64 else "no image available",
                )
            )
            continue
        analyses.append(FigureAnalysis(figure_id=figure.figure_id, **canned))
    return FigureAnalysisList(figures=analyses)


def flaky(analyst: Callable[[list[ExtractedFigure]], FigureAnalysisList], fail_first: int = 1):
    """Wrap ``analyst`` so its first ``fail_first`` calls raise, to show the retry loop."""
    calls = {"n": 0}

    def wrapped(batch: list[ExtractedFigure]) -> FigureAnalysisList:
        calls["n"] += 1
        if calls["n"] <= fail_first:
            raise ConnectionError("simulated transient API error")
        return analyst(batch)

    return wrapped
