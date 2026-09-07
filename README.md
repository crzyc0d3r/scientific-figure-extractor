# Scientific Figure Extractor

Turn the figures in a scientific PDF into structured data. One
[Mistral OCR](https://docs.mistral.ai/capabilities/document_ai/) request reads the
document and returns, alongside the page text, a JSON list of every figure (title,
caption, chart type, axes, conditions, data summary). A
[CrewAI Flow](https://docs.crewai.com/en/concepts/flows) then hands the matched figure
images, five at a time, to a multimodal analyst agent (Mistral Small) that reads the
charts and returns the main finding, the variables compared, the quantitative
observations, an interpretation and tags. A small [Streamlit](https://streamlit.io/) app
shows the results next to each figure's thumbnail.

Reference implementation this project reworks:
[patchy631/ai-engineering-hub / biotech-agentic-analyst](https://github.com/patchy631/ai-engineering-hub/tree/main/biotech-agentic-analyst).
The structure, schema and prompts were rewritten from scratch; the matching, dedup,
batching and validation steps are pure functions with tests, and there is a
complete offline path.

## Design principles

* **OCR reads text, vision reads charts.** The OCR model is good at captions, axis
  labels and layout; a vision model is good at what a curve actually does. Each gets
  the job it is good at, and the analyst is told to trust the image over the caption.
* **Keep extraction separate from analysis.** Extraction (OCR + annotation) produces a
  plain data structure that is saved, inspected and unit tested before any LLM sees it.
  If the OCR misreads a caption or mislabels a page, that error is visible in the
  extraction output instead of being silently absorbed into an analysis prompt where
  it would compound.
* **Validate outputs in code as well as in the model.** The analyst reports whether a
  figure is a quantitative chart and whether it is legible; a keyword check on the
  chart type (micrograph, blot, photograph, schematic) rejects the obvious cases even
  when the model ticks the wrong box. Rejections are recorded in the flow state but
  hidden from the summary.
* **Self-hostable.** OCR v4 can be deployed on your own infrastructure; the request in
  `extractor/ocr.py` (same `document_annotation_format`, `include_image_base64`,
  `include_blocks`, `confidence_scores_granularity`) works unchanged against it -
  set `MISTRAL_OCR_URL` to the deployment and `MISTRAL_OCR_MODEL` to its model id.

## Code map

```
scientific-figure-extractor/
├── extractor/
│   ├── __init__.py       package docstring, re-exports the models
│   ├── schema.py         JSON schema for the OCR document annotation (+ optional bbox
│   │                     annotation) and the pydantic models: OcrDocument/OcrPage/OcrImage,
│   │                     FigureRecord -> ExtractedFigure, FigureAnalysis(+List)
│   ├── ocr.py            one client.ocr.process(...) call with document annotations;
│   │                     to_document() normalises the SDK response (or an equivalent dict);
│   │                     load/save OCR JSON
│   ├── matching.py       caption words vs page text -> page; per-page image cursor;
│   │                     fallback to the OCR-reported page number
│   ├── confidence.py     per-page scores -> document score + low-confidence pages
│   ├── batching.py       dedupe by image hash, batches of five, retry helper,
│   │                     output validation rules
│   ├── analyst.py        the multimodal analyst crew (Agent(multimodal=True) on
│   │                     mistral/mistral-small-latest) and analyze_batch()
│   ├── flow.py           FigureFlow: validate -> dedupe -> analyse in batches (retries)
│   │                     -> validate outputs -> collect; analyst is injectable
│   ├── pipeline.py       run_pipeline(document, analyst) -> PipelineResult
│   └── demo.py           canned analyst + flaky wrapper for the offline path
├── fixtures/
│   ├── build_fixture.py  generates sample_ocr.json (synthetic charts drawn with Pillow)
│   └── sample_ocr.json   fake OCR response for a fictional 3-page paper (7 figure entries)
├── app.py                Streamlit: upload a PDF or run the demo fixture; thumbnails + results
├── run.py                CLI: run.py <pdf> | --ocr-json <file> | --demo
├── tests/
│   ├── test_matching.py      page resolution, cursor, fallback, end-to-end matching
│   ├── test_confidence.py    averaging and flagging
│   ├── test_batching.py      dedupe, batching, retries, validation rules
│   ├── test_flow_offline.py  fixture normalisation, the Flow with fake analysts, task building
│   └── test_app_smoke.py     headless Streamlit run in demo mode
├── .env.example
├── requirements.txt
└── pytest.ini
```

How the pieces fit: `run.py` (or `app.py`) obtains an `OcrDocument`, either from
`ocr.run_ocr` (live) or `ocr.load_ocr_json` (fixture / saved response). `pipeline.run_pipeline`
matches the annotation's figure records to page images (`matching.match_figures`),
computes the confidence report, and kicks off `FigureFlow` with the figures in its
state. The flow's `analyze_batches` step calls the analyst (`analyst.analyze_batch`,
i.e. a CrewAI crew whose task carries the images as data URIs; or `demo.fake_analyst`
offline). `validate_outputs` sorts analyses into accepted/rejected; `collect_results`
returns the summary shown in the terminal or the UI.

```mermaid
flowchart TD
    PDF[PDF] -->|files.upload + ocr.process<br/>document_annotation_format| OCR[Mistral OCR]
    FIX[fixtures/sample_ocr.json] -.--demo.-> DOC
    OCR --> DOC[OcrDocument<br/>pages, images b64, confidence,<br/>figure records]
    DOC --> M[matching: caption words -> page<br/>per-page image cursor / reported page]
    DOC --> C[confidence: avg page score,<br/>flag pages below threshold]
    M --> F1[Flow: validate document has figures]
    F1 --> F2[dedupe figures on the same image]
    F2 --> F3[batches of 5, retries]
    F3 -->|images as data URIs| A[multimodal analyst agent<br/>mistral-small]
    A --> F4[validate outputs:<br/>quantitative? legible? consistent?]
    F4 -->|accepted| S[summary: chart_type, main_finding,<br/>variables, observations, interpretation, tags]
    F4 -->|rejected, hidden| R[(state.rejected)]
    C --> S
    S --> UI[run.py report / Streamlit cards]
```

## The extraction schema

Passed to `client.ocr.process(..., document_annotation_format=...)`; one entry per
figure in the document:

| field | meaning |
|---|---|
| `figure_id` | label as printed ("Figure 1", "Fig. 2B") |
| `page_number` | 1-based position of the page in the file (never the printed journal page) |
| `title` | figure title or the caption's first clause |
| `caption` | full caption, verbatim |
| `chart_type` | bar, line, scatter, box plot, histogram, heatmap, survival curve, dose-response, forest plot, western blot, micrograph, photograph, schematic, other |
| `x_axis`, `y_axis` | axis labels with units |
| `experimental_conditions` | treatment arms, groups or conditions compared |
| `data_summary` | key values, ranges or trends stated in the caption or text |

The same request also asks for `include_image_base64=True` (embedded images),
`include_blocks=True` (layout blocks with bounding boxes) and
`confidence_scores_granularity="page"`. With `--annotate-images` a second, per-image
schema (`bbox_annotation_format`: `image_type`, `short_description`) is requested too.

The analyst returns, per figure: `chart_type`, `main_finding`, `variables_compared`,
`quantitative_observations`, `interpretation`, `tags`, plus the two verdict flags
`is_quantitative_chart` and `is_legible_and_consistent` with a `rejection_reason`.

## Matching figures to images

1. Split the caption (title as fallback) into words of four or more letters and
   compare the set against each page's OCR markdown. The page with the highest
   overlap wins if the caption has at least four tokens and the overlap is at least 0.6.
2. Otherwise fall back to the `page_number` the OCR reported: the 0-based reading
   first, then the raw value in case the model ignored the convention, preferring a
   page that still has unused images.
3. Images on a page are handed out top to bottom with a per-page cursor, so two
   figures on one page get two different images and a page that runs out yields
   `None` rather than a wrong picture. An annotation entry whose id normalises to one
   already seen ("Fig. 2" after "Figure 2") reuses that image; the flow's dedupe step
   then drops the repeat by image hash.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                          # add MISTRAL_API_KEY for live runs

# offline: fixture OCR JSON + canned analyst (exercises matching, confidence, dedup,
# batching, retries and validation without any API)
python run.py --demo
python run.py --demo --show-rejected          # also print rejections and the flow log
python run.py --demo --json
DEMO_MODE=1 streamlit run app.py

# live
python run.py paper.pdf --save-ocr paper.ocr.json     # OCR once, keep the response
python run.py --ocr-json paper.ocr.json               # re-run analysis without paying for OCR again
python run.py --ocr-json paper.ocr.json --offline-analyst   # real OCR, canned analyst
streamlit run app.py

# tests
pytest
```

Regenerate the fixture after editing `fixtures/build_fixture.py` with
`python fixtures/build_fixture.py`.

| variable | purpose |
|---|---|
| `MISTRAL_API_KEY` | OCR and the analyst LLM |
| `MISTRAL_OCR_MODEL` | default `mistral-ocr-latest` |
| `MISTRAL_OCR_URL` | self-hosted OCR endpoint (same request/schema) |
| `FIGURE_ANALYST_MODEL` | default `mistral/mistral-small-latest` (any vision model CrewAI's `LLM` can route) |
| `DEMO_MODE` | `1` pre-selects demo mode in the UI |

## Sample output

`python run.py --demo --show-rejected` (fictional paper, synthetic charts):

```
pages: 3 | figures listed by OCR: 7 | model: mistral-ocr-latest
OCR confidence: 0.87 (threshold 0.80); low-confidence pages: 2
matched: 7/7 figures have an image | duplicates dropped: 1 | rejected by validation: 1 | status: done

Figure 1 (p.1) - dose-response curve
  finding      : NX-14 reduced HeLa viability in a dose-dependent manner with an IC50 of about 2.1 uM after 48 h.
  variables    : NX-14 concentration (0.1-30 uM), cell viability (%)
  observations : IC50 = 2.1 uM; viability < 10% at 30 uM; three replicates, s.d. error bars
  interpretation: The sigmoidal response and low-micromolar IC50 indicate potent, saturable cytotoxicity, ...
  tags         : NX-14, HeLa, viability assay, IC50, dose-response, resazurin

Figure 2 (p.2) - survival curve
  finding      : NX-14 treatment extended median survival of xenograft-bearing mice from 21 to 34 days versus vehicle.
  ...
Figure 5 (p.3) - bar chart
  finding      : Mean tumour weight at study end was lowest in the NX-14 high-dose group.
  ...

rejected (hidden from the summary):
  Figure 3: chart_type 'western blot' is not a quantitative chart

flow log:
  validate: 7 figures, 7 with an image
  dedupe: dropped Fig. 2 (same image as Figure 2)
  dedupe: 6 unique figures
  analyze: 2 batch(es) of up to 5
  analyze: batch ['Figure 1', 'Figure 2', 'Figure 3', 'Figure 4', 'Figure 5'] attempt 1 failed: ConnectionError: simulated transient API error
  analyze: batch 1 returned 5 analyses
  analyze: batch 2 returned 1 analyses
  validate outputs: rejected Figure 3: chart_type 'western blot' is not a quantitative chart
  validate outputs: 5 accepted, 1 rejected
```

The demo deliberately makes the first analyst call fail once so the retry path is
visible; "Figure 5" is matched by the reported page number because its caption
("Fig. 5") is too short to match by words.

## Notes

* The analyst uses CrewAI's `Agent(multimodal=True)`, which adds the
  "Add image to content" tool; the task passes every image as a `data:` URI and
  instructs the agent to load it before answering. CrewAI marks this flag as deprecated
  in favour of native file inputs (`crewai-files`), but it is the mechanism that works
  with the installed 1.15 release without extra packages.
* Every batch is one crew kickoff. With 5 figures per batch a 20-figure paper costs 4
  analyst calls plus one OCR call.
* The fixture's images are synthetic drawings, not real charts; the canned analyses
  are illustrative.
