"""Headless smoke test of the Streamlit app in demo mode (skipped when streamlit is absent)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parent.parent / "app.py"


def test_demo_run_shows_metrics_and_figures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "1")
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    labels = {metric.label: metric.value for metric in app.metric}
    assert labels["Figures (OCR)"] == "7"
    assert labels["Analysed"] == "5"
    assert labels["Rejected / duplicates"] == "1 / 1"
    assert any("low-confidence pages: 2" in block.value for block in app.warning)
    markdown = "\n".join(block.value for block in app.markdown)
    assert "Main finding" in markdown
    assert "Figure 3" in markdown  # listed under "rejected"
