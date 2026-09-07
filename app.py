"""Streamlit UI: upload a PDF (or load the demo fixture) and browse the figure analyses.

    streamlit run app.py                 # upload needs MISTRAL_API_KEY
    DEMO_MODE=1 streamlit run app.py     # fixture + offline analyst, no keys
"""

from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from extractor.batching import DEFAULT_BATCH_SIZE
from extractor.confidence import DEFAULT_THRESHOLD
from extractor.demo import FIXTURE_PATH, fake_analyst
from extractor.ocr import load_ocr_json
from extractor.pipeline import PipelineResult, run_pipeline
from extractor.schema import ExtractedFigure, FigureAnalysis

load_dotenv()


def decode_image(data: str | None) -> bytes | None:
    """Raw PNG/JPEG bytes from a base64 string or data URI."""
    if not data:
        return None
    payload = data.split(",", 1)[1] if data.startswith("data:") else data
    try:
        return base64.b64decode(payload)
    except ValueError:
        return None


def render_sidebar() -> tuple[bool, int, float]:
    """Settings. Returns (demo, batch_size, threshold)."""
    st.sidebar.title("Figure extractor")
    st.sidebar.caption("Mistral OCR reads the text; a CrewAI multimodal analyst reads the charts.")
    demo = st.sidebar.checkbox("Demo mode (fixture, offline analyst)", value=os.getenv("DEMO_MODE") == "1")
    batch_size = st.sidebar.slider("Figures per analyst call", 1, 10, DEFAULT_BATCH_SIZE)
    threshold = st.sidebar.slider("OCR confidence threshold", 0.5, 1.0, DEFAULT_THRESHOLD, 0.05)
    st.sidebar.divider()
    st.sidebar.markdown(
        "**Pipeline**  \n1. OCR + document annotation  \n2. caption -> page -> image matching  \n"
        "3. confidence report  \n4. flow: validate, dedupe, batch, analyse, validate outputs"
    )
    return demo, batch_size, threshold


def run_from_upload(pdf_bytes: bytes, name: str, batch_size: int, threshold: float) -> PipelineResult:
    """Live path: OCR the uploaded PDF, then the analyst flow."""
    from extractor.ocr import build_client, run_ocr

    if not os.getenv("MISTRAL_API_KEY"):
        st.error("MISTRAL_API_KEY is not set. Switch on demo mode or add the key to .env.")
        st.stop()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / (name or "upload.pdf")
        path.write_bytes(pdf_bytes)
        with st.spinner("Running OCR ..."):
            document = run_ocr(build_client(), path)
    with st.spinner("Analysing figures ..."):
        return run_pipeline(document, batch_size=batch_size, threshold=threshold)


def run_demo(batch_size: int, threshold: float) -> PipelineResult:
    """Offline path."""
    document = load_ocr_json(FIXTURE_PATH)
    return run_pipeline(document, fake_analyst, batch_size=batch_size, retry_delay=0.0, threshold=threshold)


def render_overview(result: PipelineResult) -> None:
    """Headline metrics and the confidence line."""
    summary = result.summary
    cols = st.columns(4)
    cols[0].metric("Pages", len(result.document.pages))
    cols[1].metric("Figures (OCR)", summary["figures_in"])
    cols[2].metric("Analysed", len(summary["analyses"]))
    cols[3].metric("Rejected / duplicates", f"{summary['rejected_count']} / {summary['duplicates_dropped']}")
    if result.confidence.low_pages:
        st.warning(result.confidence.describe())
    else:
        st.caption(result.confidence.describe())
    if summary.get("error"):
        st.error(summary["error"])


def render_analysis(analysis: FigureAnalysis, figure: ExtractedFigure | None) -> None:
    """One expandable card with thumbnail and structured fields."""
    page = f"page {figure.page_index + 1}" if figure and figure.page_index is not None else "page ?"
    with st.expander(f"{analysis.figure_id} - {analysis.chart_type} ({page})", expanded=True):
        left, right = st.columns([1, 2])
        image_bytes = decode_image(figure.image_base64) if figure else None
        if image_bytes:
            left.image(image_bytes, caption=figure.title if figure else None)
        else:
            left.markdown("*no image matched*")
        right.markdown(f"**Main finding:** {analysis.main_finding}")
        if analysis.variables_compared:
            right.markdown("**Variables compared:** " + ", ".join(analysis.variables_compared))
        if analysis.quantitative_observations:
            right.markdown("**Quantitative observations:**")
            for item in analysis.quantitative_observations:
                right.markdown(f"- {item}")
        if analysis.interpretation:
            right.markdown(f"**Interpretation:** {analysis.interpretation}")
        if analysis.tags:
            right.markdown(" ".join(f"`{tag}`" for tag in analysis.tags))
        if figure and figure.caption:
            st.caption(f"OCR caption: {figure.caption}")


def main() -> None:
    """Page layout."""
    st.set_page_config(page_title="Scientific figure extractor", layout="wide")
    demo, batch_size, threshold = render_sidebar()
    st.title("Scientific figure extractor")
    st.write("Turn the figures in a paper into structured findings: chart type, main result, variables, numbers, tags.")

    upload = None if demo else st.file_uploader("Upload a PDF", type=["pdf"])
    if st.button("Run", type="primary"):
        if demo:
            st.session_state["result"] = run_demo(batch_size, threshold)
        elif upload is None:
            st.warning("Upload a PDF first, or switch on demo mode.")
        else:
            st.session_state["result"] = run_from_upload(upload.getvalue(), upload.name, batch_size, threshold)

    result: PipelineResult | None = st.session_state.get("result")
    if result is None:
        st.caption("Press Run to start.")
        return
    render_overview(result)
    st.subheader(f"Figures ({len(result.accepted)})")
    for analysis in result.accepted:
        render_analysis(analysis, result.figure_by_id(analysis.figure_id))
    if result.state.rejected:
        with st.expander(f"Rejected by validation ({len(result.state.rejected)})", expanded=False):
            for figure_id, reason in result.state.rejected:
                st.markdown(f"- **{figure_id}**: {reason}")
    with st.expander("Flow log", expanded=False):
        st.code("\n".join(result.state.log))


main()
