"""Generate ``fixtures/sample_ocr.json``: a fake OCR response for a fictional paper.

The JSON mirrors the shape of a Mistral OCR response (``pages[].markdown``,
``pages[].images[].image_base64``, ``pages[].confidence_scores``,
``document_annotation`` as a JSON string) so ``extractor.ocr.to_document`` treats
it exactly like a live result. The images are small synthetic charts drawn with
Pillow. Deterministic; re-run with ``python fixtures/build_fixture.py``.

The document is designed to exercise every branch of the pipeline:
    * two figures on one page (per-page image cursor),
    * a duplicate annotation entry ("Fig. 2" next to "Figure 2") -> deduplicated,
    * a western blot -> rejected by output validation,
    * a caption too short to match ("Fig. 5") -> falls back to the reported page,
    * a low-confidence page (page 2) -> flagged by the confidence report,
    * six unique figures -> two analysis batches of five and one.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent / "sample_ocr.json"
SIZE = (320, 220)


def _canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", SIZE, "white")
    draw = ImageDraw.Draw(image)
    draw.line([(40, 190), (300, 190)], fill="black", width=2)  # x axis
    draw.line([(40, 20), (40, 190)], fill="black", width=2)  # y axis
    return image, draw


def _encode(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def dose_response() -> str:
    image, draw = _canvas()
    points = [(50, 40), (90, 45), (130, 60), (170, 110), (210, 160), (250, 180), (290, 185)]
    draw.line(points, fill=(30, 80, 200), width=3)
    for x, y in points:
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(30, 80, 200))
        draw.line([(x, y - 8), (x, y + 8)], fill="gray")
    draw.text((120, 195), "NX-14 (uM, log)", fill="black")
    draw.text((2, 100), "viab.", fill="black")
    return _encode(image)


def survival() -> str:
    image, draw = _canvas()
    vehicle = [(40, 30), (100, 30), (100, 80), (150, 80), (150, 140), (200, 140), (200, 185), (300, 185)]
    treated = [(40, 30), (140, 30), (140, 60), (200, 60), (200, 100), (260, 100), (260, 130), (300, 130)]
    draw.line(vehicle, fill=(180, 40, 40), width=3)
    draw.line(treated, fill=(30, 140, 60), width=3)
    draw.text((130, 195), "days", fill="black")
    draw.text((200, 25), "NX-14", fill=(30, 140, 60))
    draw.text((100, 150), "vehicle", fill=(180, 40, 40))
    return _encode(image)


def western_blot() -> str:
    image = Image.new("RGB", SIZE, (35, 35, 35))
    draw = ImageDraw.Draw(image)
    for lane, intensity in enumerate([60, 110, 170, 230]):
        x = 50 + lane * 65
        draw.rectangle([x, 70, x + 45, 90], fill=(intensity, intensity, intensity))
        draw.rectangle([x, 140, x + 45, 160], fill=(200, 200, 200))
    draw.text((10, 72), "cl-C3", fill="white")
    draw.text((10, 142), "actin", fill="white")
    return _encode(image)


def scatter() -> str:
    image, draw = _canvas()
    points = [(60, 60), (80, 80), (110, 70), (130, 105), (160, 120), (180, 110), (210, 150), (240, 160), (270, 175)]
    for x, y in points:
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(120, 40, 160))
    draw.line([(50, 50), (290, 180)], fill="gray", width=1)
    draw.text((110, 195), "plasma NX-14 (ng/mL)", fill="black")
    return _encode(image)


def bars() -> str:
    image, draw = _canvas()
    heights = [150, 100, 55]
    colours = [(150, 150, 150), (90, 130, 200), (30, 80, 200)]
    for index, (height, colour) in enumerate(zip(heights, colours)):
        x = 70 + index * 80
        draw.rectangle([x, 190 - height, x + 50, 190], fill=colour)
    draw.text((60, 195), "vehicle   low    high", fill="black")
    return _encode(image)


def heatmap() -> str:
    image = Image.new("RGB", SIZE, "white")
    draw = ImageDraw.Draw(image)
    genes = ["BAX", "BAK1", "CASP3", "BCL2", "MCL1"]
    values = [[0.1, 2.1], [0.0, 1.7], [0.2, 1.9], [0.0, -1.6], [-0.1, -1.2]]
    for row, (gene, pair) in enumerate(zip(genes, values)):
        draw.text((10, 30 + row * 34), gene, fill="black")
        for col, value in enumerate(pair):
            red = int(min(max(value, 0), 2.5) / 2.5 * 220)
            blue = int(min(max(-value, 0), 2.5) / 2.5 * 220)
            colour = (255 - blue, 255 - red - blue, 255 - red)
            x = 80 + col * 90
            draw.rectangle([x, 24 + row * 34, x + 80, 54 + row * 34], fill=colour, outline="black")
    draw.text((90, 5), "vehicle", fill="black")
    draw.text((180, 5), "NX-14", fill="black")
    return _encode(image)


def build() -> dict:
    """Assemble the fake OCR response."""
    pages = [
        {
            "index": 0,
            "markdown": (
                "# Compound NX-14 reduces HeLa cell viability through caspase-3 activation\n\n"
                "## Abstract\n\nWe characterise NX-14, a synthetic quinoline derivative, in cervical carcinoma cells "
                "and in a xenograft model.\n\n![img-0.png](img-0.png)\n\n"
                "**Figure 1.** Dose-response curve of compound NX-14 on HeLa cell viability after 48 h of treatment. "
                "Viability was measured with a resazurin assay; error bars show the standard deviation of three "
                "biological replicates. IC50 = 2.1 uM."
            ),
            "images": [
                {"id": "img-0.png", "top_left_x": 120, "top_left_y": 620, "bottom_right_x": 1180, "bottom_right_y": 1340, "image_base64": dose_response()}
            ],
            "dimensions": {"dpi": 200, "height": 2200, "width": 1700},
            "confidence_scores": {"average_page_confidence_score": 0.96, "minimum_page_confidence_score": 0.81},
        },
        {
            "index": 1,
            "markdown": (
                "## Results\n\nNX-14 prolonged survival of tumour-bearing animals.\n\n![img-1.png](img-1.png)\n\n"
                "**Figure 2.** Kaplan-Meier survival curves for xenograft-bearing mice treated with vehicle or NX-14 "
                "(10 mg/kg daily, n = 12 per arm). Median survival increased from 21 to 34 days (log-rank p = 0.003).\n\n"
                "![img-2.png](img-2.png)\n\n"
                "**Figure 3.** Representative western blot of cleaved caspase-3 and beta-actin loading control at "
                "0, 6, 12 and 24 h after NX-14 exposure."
            ),
            "images": [
                {"id": "img-1.png", "top_left_x": 120, "top_left_y": 300, "bottom_right_x": 1180, "bottom_right_y": 1020, "image_base64": survival()},
                {"id": "img-2.png", "top_left_x": 120, "top_left_y": 1250, "bottom_right_x": 1180, "bottom_right_y": 1970, "image_base64": western_blot()},
            ],
            "dimensions": {"dpi": 200, "height": 2200, "width": 1700},
            "confidence_scores": {"average_page_confidence_score": 0.71, "minimum_page_confidence_score": 0.42},
        },
        {
            "index": 2,
            "markdown": (
                "![img-3.png](img-3.png)\n\n"
                "**Figure 4.** Scatter plot of tumour volume at day 21 versus plasma NX-14 concentration across all "
                "treated animals (Pearson r = -0.78, p < 0.001).\n\n"
                "![img-4.png](img-4.png)\n\n"
                "**Figure 5.** Tumour weight by treatment group at study end.\n\n"
                "![img-5.png](img-5.png)\n\n"
                "**Figure 6.** Heatmap of apoptosis-related gene expression (log2 fold change versus vehicle) at 24 h."
            ),
            "images": [
                {"id": "img-3.png", "top_left_x": 120, "top_left_y": 150, "bottom_right_x": 1180, "bottom_right_y": 870, "image_base64": scatter()},
                {"id": "img-4.png", "top_left_x": 120, "top_left_y": 900, "bottom_right_x": 1180, "bottom_right_y": 1400, "image_base64": bars()},
                {"id": "img-5.png", "top_left_x": 120, "top_left_y": 1450, "bottom_right_x": 1180, "bottom_right_y": 2100, "image_base64": heatmap()},
            ],
            "dimensions": {"dpi": 200, "height": 2200, "width": 1700},
            "confidence_scores": {"average_page_confidence_score": 0.93, "minimum_page_confidence_score": 0.77},
        },
    ]

    figures = [
        {
            "figure_id": "Figure 1",
            "page_number": 1,
            "title": "Dose-response of NX-14 on HeLa viability",
            "caption": "Dose-response curve of compound NX-14 on HeLa cell viability after 48 h of treatment. Viability was measured with a resazurin assay; error bars show the standard deviation of three biological replicates. IC50 = 2.1 uM.",
            "chart_type": "dose-response",
            "x_axis": "NX-14 concentration (uM, log scale)",
            "y_axis": "Cell viability (% of control)",
            "experimental_conditions": ["0.1-30 uM NX-14", "48 h", "three biological replicates"],
            "data_summary": "Sigmoidal decrease in viability; IC50 = 2.1 uM.",
        },
        {
            "figure_id": "Figure 2",
            "page_number": 2,
            "title": "Survival of xenograft-bearing mice",
            "caption": "Kaplan-Meier survival curves for xenograft-bearing mice treated with vehicle or NX-14 (10 mg/kg daily, n = 12 per arm). Median survival increased from 21 to 34 days (log-rank p = 0.003).",
            "chart_type": "survival curve",
            "x_axis": "Days after treatment start",
            "y_axis": "Survival probability",
            "experimental_conditions": ["vehicle", "NX-14 10 mg/kg daily"],
            "data_summary": "Median survival 21 vs 34 days; log-rank p = 0.003.",
        },
        {
            "figure_id": "Fig. 2",
            "page_number": 2,
            "title": "Survival curves",
            "caption": "Survival curves for xenograft-bearing mice treated with vehicle or NX-14; median survival increased from 21 to 34 days.",
            "chart_type": "survival curve",
            "x_axis": "Days",
            "y_axis": "Survival",
            "experimental_conditions": ["vehicle", "NX-14"],
            "data_summary": "Duplicate entry produced from the in-text reference.",
        },
        {
            "figure_id": "Figure 3",
            "page_number": 2,
            "title": "Caspase-3 cleavage over time",
            "caption": "Representative western blot of cleaved caspase-3 and beta-actin loading control at 0, 6, 12 and 24 h after NX-14 exposure.",
            "chart_type": "western blot",
            "x_axis": None,
            "y_axis": None,
            "experimental_conditions": ["0 h", "6 h", "12 h", "24 h"],
            "data_summary": "Increasing cleaved caspase-3 band intensity over time.",
        },
        {
            "figure_id": "Figure 4",
            "page_number": 3,
            "title": "Tumour volume versus plasma concentration",
            "caption": "Scatter plot of tumour volume at day 21 versus plasma NX-14 concentration across all treated animals (Pearson r = -0.78, p < 0.001).",
            "chart_type": "scatter",
            "x_axis": "Plasma NX-14 concentration (ng/mL)",
            "y_axis": "Tumour volume at day 21 (mm3)",
            "experimental_conditions": ["all treated animals"],
            "data_summary": "Negative correlation, r = -0.78, p < 0.001.",
        },
        {
            "figure_id": "Figure 5",
            "page_number": 3,
            "title": "Tumour weight by group",
            "caption": "Fig. 5",
            "chart_type": "bar",
            "x_axis": "Treatment group",
            "y_axis": "Tumour weight (g)",
            "experimental_conditions": ["vehicle", "NX-14 low dose", "NX-14 high dose"],
            "data_summary": "Lowest tumour weight in the high-dose group.",
        },
        {
            "figure_id": "Figure 6",
            "page_number": 3,
            "title": "Apoptosis gene expression heatmap",
            "caption": "Heatmap of apoptosis-related gene expression (log2 fold change versus vehicle) at 24 h.",
            "chart_type": "heatmap",
            "x_axis": "Condition",
            "y_axis": "Gene",
            "experimental_conditions": ["vehicle", "NX-14", "24 h"],
            "data_summary": "BAX, BAK1, CASP3 up; BCL2, MCL1 down.",
        },
    ]

    return {
        "model": "mistral-ocr-latest",
        "usage_info": {"pages_processed": 3, "doc_size_bytes": 184320},
        "pages": pages,
        "document_annotation": json.dumps({"figures": figures}),
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
