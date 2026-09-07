"""The CrewAI Flow and the OCR normalisation, driven entirely offline."""

from __future__ import annotations

import json

from extractor.analyst import build_analysis_task, build_analyst_agent, describe_figure
from extractor.demo import FIXTURE_PATH, fake_analyst, flaky
from extractor.flow import FigureFlow
from extractor.ocr import load_ocr_json, save_ocr_json, to_document
from extractor.pipeline import run_pipeline
from extractor.schema import ExtractedFigure, FigureAnalysis, FigureAnalysisList


def test_fixture_normalises_like_an_sdk_response() -> None:
    document = load_ocr_json(FIXTURE_PATH)
    assert document.model == "mistral-ocr-latest"
    assert document.pages_processed == 3
    assert [page.index for page in document.pages] == [0, 1, 2]
    assert document.pages[1].average_confidence == 0.71
    assert document.pages[2].width == 1700
    assert len(document.pages[2].images) == 3
    assert document.pages[2].images[0].image_base64.startswith("data:image/png;base64,")
    records = document.figure_records
    assert [record.figure_id for record in records][:3] == ["Figure 1", "Figure 2", "Fig. 2"]
    assert records[0].experimental_conditions == ["0.1-30 uM NX-14", "48 h", "three biological replicates"]


def test_to_document_tolerates_missing_fields() -> None:
    document = to_document({"pages": [{"markdown": "x"}], "document_annotation": "not json"})
    assert document.pages[0].index == 0
    assert document.document_annotation is None
    assert document.figure_records == []
    assert to_document({"pages": [], "document_annotation": {"figures": [{"caption": "c"}]}}).figure_records[0].figure_id == "Figure 1"


def test_save_and_reload_round_trip(tmp_path) -> None:
    document = load_ocr_json(FIXTURE_PATH)
    path = tmp_path / "saved.json"
    save_ocr_json(document, path)
    reloaded = load_ocr_json(path)
    assert reloaded.model_dump() == document.model_dump()


def test_pipeline_offline_end_to_end() -> None:
    document = load_ocr_json(FIXTURE_PATH)
    result = run_pipeline(document, flaky(fake_analyst, fail_first=1), batch_size=5, retry_delay=0.0)
    summary = result.summary
    assert summary["status"] == "done"
    assert summary["figures_in"] == 7
    assert summary["unique_figures"] == 6
    assert summary["duplicates_dropped"] == 1
    assert summary["rejected_count"] == 1
    assert [a["figure_id"] for a in summary["analyses"]] == ["Figure 1", "Figure 2", "Figure 4", "Figure 5", "Figure 6"]
    assert result.state.rejected[0][0] == "Figure 3"
    assert any("attempt 1 failed" in line for line in result.state.log)
    assert any("2 batch(es)" in line for line in result.state.log)
    assert result.confidence.low_pages == [1]
    assert result.figure_by_id("Figure 5").match_method == "reported_page"


def test_flow_aborts_on_empty_document() -> None:
    flow = FigureFlow(analyst=fake_analyst)
    summary = flow.kickoff(inputs={"figures": []})
    assert summary["status"] == "empty"
    assert summary["analyses"] == []
    assert flow.state.error is not None


def test_flow_records_batches_that_keep_failing() -> None:
    def broken(batch: list[ExtractedFigure]) -> FigureAnalysisList:
        raise RuntimeError("model unavailable")

    figures = [ExtractedFigure(figure_id=f"Figure {i}", caption="c", image_base64=f"IMG{i}").model_dump() for i in range(1, 8)]
    flow = FigureFlow(analyst=broken)
    summary = flow.kickoff(inputs={"figures": figures, "batch_size": 5, "max_attempts": 2, "retry_delay": 0})
    assert summary["status"] == "partial"
    assert len(summary["failed_batches"]) == 2
    assert "Figure 6" in summary["error"]
    assert sum(1 for line in flow.state.log if "failed:" in line) == 4  # 2 batches x 2 attempts
    assert sum(1 for line in flow.state.log if "skipped" in line) == 2


def test_flow_hides_rejected_from_summary_but_keeps_them_in_state() -> None:
    def analyst(batch: list[ExtractedFigure]) -> FigureAnalysisList:
        return FigureAnalysisList(
            figures=[
                FigureAnalysis(figure_id=f.figure_id, chart_type="bar chart", main_finding="x", is_legible_and_consistent=(f.figure_id != "Figure 2"))
                for f in batch
            ]
        )

    figures = [ExtractedFigure(figure_id=f"Figure {i}", caption="c", image_base64=f"IMG{i}").model_dump() for i in (1, 2)]
    flow = FigureFlow(analyst=analyst)
    summary = flow.kickoff(inputs={"figures": figures, "retry_delay": 0})
    assert [a["figure_id"] for a in summary["analyses"]] == ["Figure 1"]
    assert summary["rejected_count"] == 1
    assert flow.state.rejected == [("Figure 2", "image is not legible or does not match its caption")]


def test_analyst_task_is_built_without_llm_calls(monkeypatch) -> None:
    from crewai import LLM

    figure = ExtractedFigure(figure_id="Figure 1", caption="Dose-response curve", chart_type="line", image_base64="QUJD", page_index=0)
    text = describe_figure(figure)
    assert "image_url: data:image/png;base64,QUJD" in text
    assert "{" not in text and "}" not in text
    agent = build_analyst_agent(LLM(model="mistral/mistral-small-latest", api_key="dummy"))
    assert agent.multimodal is True
    task = build_analysis_task(agent, [figure])
    assert task.output_pydantic is FigureAnalysisList
    assert "Add image to content" in task.description
    assert "{" not in task.description


def test_fake_analyst_covers_fixture_and_unknown_ids() -> None:
    known = ExtractedFigure(figure_id="Fig. 3", caption="c", chart_type="western blot", image_base64="x")
    unknown = ExtractedFigure(figure_id="Figure 42", caption="c", chart_type="bar", image_base64=None)
    output = fake_analyst([known, unknown])
    assert output.figures[0].is_quantitative_chart is False
    assert output.figures[1].is_legible_and_consistent is False
    assert json.loads(output.model_dump_json())["figures"][1]["figure_id"] == "Figure 42"
