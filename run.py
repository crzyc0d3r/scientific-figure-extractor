"""Command-line entry point.

    python run.py --demo                     # fixture OCR JSON + offline analyst, no keys
    python run.py paper.pdf                  # Mistral OCR + multimodal analyst (needs MISTRAL_API_KEY)
    python run.py --ocr-json saved.json      # re-run matching/analysis on a saved OCR response
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from extractor.batching import DEFAULT_BATCH_SIZE
from extractor.confidence import DEFAULT_THRESHOLD
from extractor.demo import FIXTURE_PATH, fake_analyst, flaky
from extractor.ocr import load_ocr_json, save_ocr_json
from extractor.pipeline import PipelineResult, run_pipeline
from extractor.schema import OcrDocument


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI options."""
    parser = argparse.ArgumentParser(description="Extract structured data from the figures in a scientific PDF.")
    parser.add_argument("pdf", nargs="?", help="PDF to process with Mistral OCR.")
    parser.add_argument("--demo", action="store_true", help="Use the fixture OCR response and the offline analyst.")
    parser.add_argument("--ocr-json", help="Use a saved OCR response instead of calling the OCR API.")
    parser.add_argument("--save-ocr", help="Write the OCR response to this JSON file for later --ocr-json runs.")
    parser.add_argument("--offline-analyst", action="store_true", help="Use the canned analyst even for real OCR output.")
    parser.add_argument("--annotate-images", action="store_true", help="Also request bbox annotations for every image.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Figures per analyst call.")
    parser.add_argument("--max-attempts", type=int, default=3, help="Attempts per batch before it is skipped.")
    parser.add_argument("--retry-delay", type=float, default=None, help="Seconds between attempts (default 2, 0 in demo).")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Per-page OCR confidence threshold.")
    parser.add_argument("--json", action="store_true", help="Print the summary as JSON.")
    parser.add_argument("--show-rejected", action="store_true", help="Also list rejected figures and the flow log.")
    parser.add_argument("--verbose", action="store_true", help="Show CrewAI's flow/agent console output.")
    return parser.parse_args(argv)


def load_document(args: argparse.Namespace) -> OcrDocument:
    """Fixture, saved JSON or a live OCR call, depending on the flags."""
    if args.demo:
        return load_ocr_json(FIXTURE_PATH)
    if args.ocr_json:
        return load_ocr_json(args.ocr_json)
    if not args.pdf:
        sys.exit("Give a PDF path, --ocr-json <file>, or --demo.")
    if not os.getenv("MISTRAL_API_KEY"):
        sys.exit("MISTRAL_API_KEY is not set. Use --demo for the offline path.")
    from extractor.ocr import build_client, run_ocr

    print(f"OCR: {Path(args.pdf).name} ...")
    document = run_ocr(build_client(), args.pdf, annotate_images=args.annotate_images)
    if args.save_ocr:
        save_ocr_json(document, args.save_ocr)
        print(f"saved OCR response to {args.save_ocr}")
    return document


def print_report(result: PipelineResult, show_rejected: bool) -> None:
    """Human-readable report."""
    document = result.document
    print(f"pages: {len(document.pages)} | figures listed by OCR: {len(document.figure_records)} | model: {document.model or '-'}")
    print(result.confidence.describe())
    print(
        f"matched: {sum(1 for f in result.figures if f.image_base64)}/{len(result.figures)} figures have an image | "
        f"duplicates dropped: {result.summary['duplicates_dropped']} | "
        f"rejected by validation: {result.summary['rejected_count']} | status: {result.summary['status']}"
    )
    if result.summary.get("error"):
        print(f"warning: {result.summary['error']}")
    print()
    for analysis in result.accepted:
        figure = result.figure_by_id(analysis.figure_id)
        page = f"p.{figure.page_index + 1}" if figure and figure.page_index is not None else "p.?"
        print(f"{analysis.figure_id} ({page}) - {analysis.chart_type}")
        print(f"  finding      : {analysis.main_finding}")
        print(f"  variables    : {', '.join(analysis.variables_compared) or '-'}")
        print(f"  observations : {'; '.join(analysis.quantitative_observations) or '-'}")
        print(f"  interpretation: {analysis.interpretation}")
        print(f"  tags         : {', '.join(analysis.tags) or '-'}")
        print()
    if show_rejected:
        print("rejected (hidden from the summary):")
        for figure_id, reason in result.state.rejected:
            print(f"  {figure_id}: {reason}")
        print("\nflow log:")
        for line in result.state.log:
            print(f"  {line}")


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    load_dotenv()
    args = parse_args(argv)
    document = load_document(args)

    offline = args.demo or args.offline_analyst
    analyst = flaky(fake_analyst, fail_first=1) if args.demo else (fake_analyst if offline else None)
    retry_delay = args.retry_delay if args.retry_delay is not None else (0.0 if offline else 2.0)

    result = run_pipeline(
        document,
        analyst,
        batch_size=args.batch_size,
        max_attempts=args.max_attempts,
        retry_delay=retry_delay,
        threshold=args.threshold,
        verbose=args.verbose,
    )
    if args.json:
        payload = dict(result.summary)
        payload["confidence"] = {
            "document_score": result.confidence.document_score,
            "low_pages": [index + 1 for index in result.confidence.low_pages],
        }
        print(json.dumps(payload, indent=2))
    else:
        print_report(result, args.show_rejected)
    return 0 if result.summary["status"] in ("done", "partial") else 1


if __name__ == "__main__":
    raise SystemExit(main())
