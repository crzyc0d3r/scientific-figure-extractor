"""Dedupe, batching, retries and output validation."""

from __future__ import annotations

import pytest

from extractor.batching import (
    batched,
    dedupe_by_image,
    image_fingerprint,
    looks_non_quantitative,
    validate_analysis,
    with_retries,
)
from extractor.schema import ExtractedFigure, FigureAnalysis


def figure(figure_id: str, image: str | None, chart_type: str = "bar") -> ExtractedFigure:
    return ExtractedFigure(figure_id=figure_id, caption="c", chart_type=chart_type, image_base64=image)


def test_fingerprint_ignores_data_uri_prefix() -> None:
    assert image_fingerprint("data:image/png;base64,QUJD") == image_fingerprint("QUJD")
    assert image_fingerprint("QUJD") != image_fingerprint("QUJE")


def test_dedupe_keeps_first_and_reports_pairs() -> None:
    figures = [figure("Figure 1", "AAA"), figure("Fig. 1", "AAA"), figure("Figure 2", "BBB"), figure("Figure 3", None)]
    kept, dropped = dedupe_by_image(figures)
    assert [f.figure_id for f in kept] == ["Figure 1", "Figure 2", "Figure 3"]
    assert dropped == [("Fig. 1", "Figure 1")]


def test_batched_groups_of_five() -> None:
    items = list(range(12))
    assert batched(items, 5) == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11]]
    assert batched([], 5) == []
    assert batched(items) == batched(items, 5)
    with pytest.raises(ValueError):
        batched(items, 0)


def test_with_retries_succeeds_after_failures() -> None:
    calls = {"n": 0}
    seen: list[tuple[int, str]] = []

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("boom")
        return "ok"

    assert with_retries(flaky, attempts=3, delay=0, on_error=lambda a, e: seen.append((a, str(e)))) == "ok"
    assert calls["n"] == 3
    assert seen == [(1, "boom"), (2, "boom")]


def test_with_retries_reraises_last_error() -> None:
    def always_fails() -> None:
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        with_retries(always_fails, attempts=2, delay=0)
    with pytest.raises(ValueError):
        with_retries(lambda: 1, attempts=0)


@pytest.mark.parametrize(
    "label, expected",
    [
        ("bar chart", False),
        ("Kaplan-Meier survival curve", False),
        ("western blot", True),
        ("Western Blot", True),
        ("fluorescence micrograph", True),
        ("histology photograph", True),
        ("schematic diagram", True),
        ("heatmap", False),
    ],
)
def test_looks_non_quantitative(label: str, expected: bool) -> None:
    assert looks_non_quantitative(label) is expected


def analysis(**overrides) -> FigureAnalysis:
    payload = dict(figure_id="Figure 1", chart_type="bar chart", main_finding="Treatment halved tumour volume.")
    payload.update(overrides)
    return FigureAnalysis(**payload)


def test_validate_analysis_accepts_good_chart() -> None:
    assert validate_analysis(analysis(), figure("Figure 1", "AAA")) is None


def test_validate_analysis_rejects_by_keyword_even_if_model_says_quantitative() -> None:
    reason = validate_analysis(analysis(chart_type="western blot", is_quantitative_chart=True), figure("Figure 1", "AAA"))
    assert reason is not None and "western blot" in reason


def test_validate_analysis_uses_model_flags_and_reasons() -> None:
    assert "not a quantitative chart" in validate_analysis(analysis(is_quantitative_chart=False))
    assert validate_analysis(analysis(is_legible_and_consistent=False, rejection_reason="blurry")) == "blurry"
    assert "no main finding" in validate_analysis(analysis(main_finding="  "))


def test_validate_analysis_rejects_missing_image() -> None:
    assert "no image" in validate_analysis(analysis(), figure("Figure 1", None))
