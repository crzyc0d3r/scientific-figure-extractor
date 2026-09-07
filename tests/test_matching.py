"""Caption -> page -> image matching."""

from __future__ import annotations

from conftest import record

from extractor.matching import (
    ImageCursor,
    fallback_page_index,
    images_top_to_bottom,
    match_figures,
    normalize_figure_id,
    resolve_page_by_caption,
    tokens,
)
from extractor.schema import OcrPage


def test_tokens_keep_words_of_four_or_more_letters() -> None:
    assert tokens("A dose-response curve of NX-14 on HeLa cells") == {"dose", "response", "curve", "hela", "cells"}
    assert tokens("") == set()


def test_normalize_figure_id_variants() -> None:
    assert normalize_figure_id("Figure 2") == "figure2"
    assert normalize_figure_id("Fig. 2") == "figure2"
    assert normalize_figure_id("FIG 2B") == "figure2b"
    assert normalize_figure_id("Supplementary Figure 1") == "sfigure1"
    assert normalize_figure_id("Figure 2") != normalize_figure_id("Figure 3")


def test_resolve_page_by_caption_picks_strongest_overlap(pages: list[OcrPage]) -> None:
    page_tokens = {page.index: tokens(page.markdown) for page in pages}
    index, overlap = resolve_page_by_caption("Kaplan-Meier survival curves for animals treated with vehicle", page_tokens)
    assert index == 1
    assert overlap >= 0.6


def test_resolve_page_by_caption_rejects_short_or_weak_captions(pages: list[OcrPage]) -> None:
    page_tokens = {page.index: tokens(page.markdown) for page in pages}
    assert resolve_page_by_caption("Fig. 5", page_tokens) == (None, 0.0)
    index, overlap = resolve_page_by_caption("completely unrelated words about spectroscopy instruments", page_tokens)
    assert index is None
    assert overlap < 0.6


def test_images_sorted_top_to_bottom(pages: list[OcrPage]) -> None:
    assert [image.id for image in images_top_to_bottom(pages[1])] == ["p1-a", "p1-b"]


def test_cursor_hands_out_each_image_once(pages: list[OcrPage]) -> None:
    cursor = ImageCursor.from_pages(pages)
    assert cursor.take(1).id == "p1-a"
    assert cursor.take(1).id == "p1-b"
    assert cursor.take(1) is None
    assert cursor.remaining(0) == 2
    assert cursor.take(99) is None


def test_fallback_prefers_zero_based_page_with_images_left(pages: list[OcrPage]) -> None:
    cursor = ImageCursor.from_pages(pages)
    assert fallback_page_index(record("Figure 9", "Fig. 9", page_number=2), cursor) == 1
    cursor.take(1)
    cursor.take(1)  # page index 1 exhausted -> raw value 2 is tried next
    assert fallback_page_index(record("Figure 9", "Fig. 9", page_number=2), cursor) == 2
    assert fallback_page_index(record("Figure 9", "Fig. 9", page_number=None), cursor) is None


def test_match_figures_end_to_end(pages: list[OcrPage]) -> None:
    records = [
        record("Figure 1", "Dose-response curve of compound alpha on viability after treatment", 1),
        record("Figure 2", "Kaplan-Meier survival curves for animals treated with vehicle or compound alpha", 2),
        record("Figure 3", "Representative western blot of caspase cleavage over time", 2, chart_type="western blot"),
        record("Fig. 3", "Western blot of caspase cleavage over time in treated cells", 2, chart_type="western blot"),
        record("Figure 4", "Fig. 4", 3),  # too short -> reported page 3 -> index 2
    ]
    matched = match_figures(records, pages)
    by_id = {figure.figure_id: figure for figure in matched}

    assert by_id["Figure 1"].page_index == 0 and by_id["Figure 1"].image_id == "p0-logo"  # first image top-down
    assert by_id["Figure 1"].match_method == "caption"
    assert by_id["Figure 2"].image_id == "p1-a"
    assert by_id["Figure 3"].image_id == "p1-b"  # second figure on the page takes the next image
    assert by_id["Fig. 3"].image_id == "p1-b" and by_id["Fig. 3"].match_method == "same_id"
    assert by_id["Figure 4"].page_index == 2 and by_id["Figure 4"].match_method == "reported_page"
    assert by_id["Figure 4"].image_id == "p2-logo"
    assert all(figure.image_base64 for figure in matched)


def test_match_figures_when_page_runs_out_of_images(pages: list[OcrPage]) -> None:
    records = [
        record("Figure 2", "Kaplan-Meier survival curves for animals treated with vehicle or compound alpha", 2),
        record("Figure 3", "Representative western blot of caspase cleavage over time", 2),
        record("Figure 7", "Survival curves for animals treated with vehicle or compound alpha, western blot", 2),
    ]
    matched = match_figures(records, pages)
    assert matched[2].page_index == 1
    assert matched[2].image_id is None  # not silently reused
    assert matched[2].match_method == "caption"


def test_match_figures_unmatched_without_page_number(pages: list[OcrPage]) -> None:
    (figure,) = match_figures([record("Figure 8", "Fig. 8", None)], pages)
    assert figure.page_index is None
    assert figure.match_method == "unmatched"
    assert figure.image_data_uri is None
