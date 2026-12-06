#!/usr/bin/env python3
"""Gemini 4 leaderboard transcription and equivalence-judge CLI.

Two subcommands:
  - ``leaderboard``: transcribe N test images per source with a Gemini 4 model
    and score with the repository's existing metrics (same ``metrics.json`` and
    Markdown table shape as ``scripts/evaluate.py``).
  - ``judge``: given predictions JSONL, ask a Gemini 4 model whether prediction
    and reference denote the same mathematical formula and report agreement stats.

Runs in ``--dry-run`` mode by default (estimates tokens and cost, makes NO
network calls). Pass ``--execute`` to actually call the Gemini API.

Output paths under ``data/`` are always refused: Gemini outputs must never be
written into training labels or dataset manifests.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mathocr.gemini import (  # noqa: E402
    ALLOWED_MODELS,
    DEFAULT_EST_THINKING_TOKENS,
    DEFAULT_MEDIA_RESOLUTION,
    DEFAULT_THINKING_LEVEL,
    BudgetExceededError,
    CostMeter,
    GeminiClient,
    assert_not_under_data,
    calculate_cost_usd,
    estimate_call_tokens,
    validate_model,
)
from mathocr.metrics import (  # noqa: E402
    can_render,
    compile_rate,
    render_match_rate,
    score_pairs,
)
from mathocr.normalize import normalize  # noqa: E402
from mathocr.prompt import INSTRUCTION, clean_output  # noqa: E402

LOGGER = logging.getLogger("gemini_eval")

JUDGE_PROMPT_TEMPLATE = (
    "Determine whether Formula A and Formula B denote the same mathematical formula.\n"
    "Ignore purely cosmetic LaTeX formatting differences (such as spacing, \\left/\\right, "
    "or equivalent command aliases) if the mathematical meaning is identical.\n"
    "Formula A: {formula_a}\n"
    "Formula B: {formula_b}\n"
    'Respond with a JSON object only: {{"verdict": "equivalent" | "not_equivalent" | "uncertain", '
    '"reason": "<brief reason>"}}.'
)

EVAL_TABLE_COLS = [
    "n",
    "exact_match",
    "render_match",
    "within_1_token",
    "cer",
    "bleu4",
    "compile_rate",
    "seconds_per_image",
]


def format_metrics_table(res: dict[str, dict[str, Any]]) -> str:
    """Format metrics dict in the exact Markdown table shape of scripts/evaluate.py."""
    lines = [
        "| source | " + " | ".join(EVAL_TABLE_COLS) + " |",
        "|---|" + "---:|" * len(EVAL_TABLE_COLS),
    ]
    for k, s in res.items():
        cells = []
        for c in EVAL_TABLE_COLS:
            v = s.get(c)
            if v is None:
                cells.append("")
            elif c == "n":
                cells.append(str(v))
            elif c in ("exact_match", "render_match", "within_1_token", "compile_rate"):
                cells.append(f"{100 * v:.1f}%")
            elif c == "cer":
                cells.append(f"{v:.3f}")
            else:
                cells.append(f"{v:.1f}")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def score_prediction_rows(
    rows_by_source: dict[str, list[dict[str, Any]]],
    *,
    no_compile: bool = False,
) -> dict[str, dict[str, Any]]:
    """Score per-source {ref, hyp, seconds} rows with existing mathocr.metrics."""
    use_tex = bool(not no_compile and shutil.which("pdflatex"))
    use_render = bool(use_tex and can_render())
    res: dict[str, dict[str, Any]] = {}
    for source, rows in sorted(rows_by_source.items()):
        if not rows or "hyp" not in rows[0]:
            continue
        refs = [r["ref"] for r in rows]
        hyps = [r["hyp"] for r in rows]
        s = score_pairs(refs, hyps)
        s["render_match"] = render_match_rate(refs, hyps, use_tex=use_render)
        if use_tex:
            s["compile_rate"] = compile_rate(hyps)
            s["ref_compile_rate"] = compile_rate(refs)
        secs = [r.get("seconds") for r in rows if r.get("seconds") is not None]
        if secs:
            s["seconds_per_image"] = sum(secs) / len(secs)
        res[source] = s
    return res


def parse_judge_verdict(text: str) -> tuple[str, str]:
    """Parse model output into ``(verdict, reason)`` where verdict is equivalent/not_equivalent/uncertain."""
    cleaned = clean_output(text or "")
    # Handle fenced JSON blocks (```json ... ```)
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].strip()
    m_obj = re.search(r"\{.*\}", cleaned, re.S)
    if m_obj:
        try:
            obj = json.loads(m_obj.group(0))
            if isinstance(obj, dict):
                raw_v = str(obj.get("verdict", "")).strip().lower().replace(" ", "_").replace("-", "_")
                reason = str(obj.get("reason", "")).strip()
                if raw_v in ("equivalent", "same", "match", "yes", "true"):
                    return "equivalent", reason
                if raw_v in ("not_equivalent", "different", "mismatch", "no", "false"):
                    return "not_equivalent", reason
                if raw_v in ("uncertain", "unsure", "unknown"):
                    return "uncertain", reason
        except json.JSONDecodeError:
            pass

    lower = cleaned.lower()
    if "not_equivalent" in lower or "not equivalent" in lower or "different" in lower:
        return "not_equivalent", cleaned[:200]
    if "uncertain" in lower or "unsure" in lower:
        return "uncertain", cleaned[:200]
    if "equivalent" in lower:
        return "equivalent", cleaned[:200]
    return "uncertain", cleaned[:200]


def _load_manifests(
    data_dir: str,
    split: str,
    sources: list[str] | None,
    limit: int | None,
) -> list[tuple[str, list[dict[str, Any]]]]:
    pattern = os.path.join(data_dir, f"*_{split}.jsonl")
    out: list[tuple[str, list[dict[str, Any]]]] = []
    suffix = f"_{split}.jsonl"
    for man in sorted(glob.glob(pattern)):
        source = os.path.basename(man)[: -len(suffix)]
        if sources and source not in sources:
            continue
        with open(man, encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()]
        if limit is not None:
            recs = recs[:limit]
        out.append((source, recs))
    return out


def run_leaderboard(
    *,
    data_dir: str,
    out_dir: str,
    model: str = "gemini-4-neon",
    split: str = "test",
    sources: list[str] | None = None,
    limit: int | None = 20,
    max_usd: float = 5.0,
    ledger_path: str | None = None,
    media_resolution: str = DEFAULT_MEDIA_RESOLUTION,
    est_thinking_tokens: int = DEFAULT_EST_THINKING_TOKENS,
    no_compile: bool = False,
    execute: bool = False,
    sdk_client: Any | None = None,
) -> dict[str, Any]:
    """Run leaderboard transcription (or dry-run cost estimate) and score metrics."""
    validate_model(model)
    out_path = assert_not_under_data(out_dir)
    ledger = assert_not_under_data(ledger_path or str(out_path / "cost_ledger.jsonl"))

    manifests = _load_manifests(data_dir, split, sources, limit)
    if not manifests:
        raise FileNotFoundError(f"No *_{split}.jsonl manifests found in {data_dir}")

    per_source_todo: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]] = []
    total_calls = 0
    for source, recs in manifests:
        pred_file = out_path / f"{source}.jsonl"
        existing: list[dict[str, Any]] = []
        done_ids: set[str] = set()
        if pred_file.exists():
            with open(pred_file, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        existing.append(row)
                        done_ids.add(row["id"])
        todo = [r for r in recs if r["id"] not in done_ids]
        per_source_todo.append((source, existing, todo))
        total_calls += len(todo)

    inp_per_call, out_per_call = estimate_call_tokens(
        INSTRUCTION,
        has_image=True,
        media_resolution=media_resolution,
        est_visible_output_tokens=120,
        est_thinking_tokens=est_thinking_tokens,
    )
    est_total_input = inp_per_call * total_calls
    est_total_output = out_per_call * total_calls
    est_total_usd = calculate_cost_usd(model, est_total_input, est_total_output)

    if not execute:
        report = {
            "mode": "leaderboard",
            "dry_run": True,
            "model": model,
            "thinking_level": DEFAULT_THINKING_LEVEL,
            "media_resolution": media_resolution,
            "calls_by_source": {src: len(todo) for src, _, todo in per_source_todo},
            "total_calls": total_calls,
            "est_input_tokens": est_total_input,
            "est_output_tokens": est_total_output,
            "est_usd": round(est_total_usd, 6),
            "max_usd": max_usd,
            "within_budget": est_total_usd <= max_usd + 1e-12,
        }
        print(
            f"[DRY RUN] leaderboard | model={model} | calls={total_calls} "
            f"| est_tokens={est_total_input} in / {est_total_output} out "
            f"| est_cost=${est_total_usd:.4f} | cap=${max_usd:.2f}"
        )
        for src, _, todo in per_source_todo:
            print(f"  - {src}: {len(todo)} calls")
        if not report["within_budget"]:
            print(f"  WARNING: estimated cost (${est_total_usd:.4f}) exceeds --max-usd (${max_usd:.2f}).")
        print("Pass --execute to make API calls.")
        return report

    out_path.mkdir(parents=True, exist_ok=True)
    meter = CostMeter(max_usd=max_usd, ledger_path=ledger, logger=LOGGER)
    client = GeminiClient(
        model=model,
        cost_meter=meter,
        thinking_level=DEFAULT_THINKING_LEVEL,
        media_resolution=media_resolution,
        est_thinking_tokens=est_thinking_tokens,
        sdk_client=sdk_client,
    )

    budget_stopped = False
    rows_by_source: dict[str, list[dict[str, Any]]] = {}
    for source, existing, todo in per_source_todo:
        pred_file = out_path / f"{source}.jsonl"
        all_rows = list(existing)
        with open(pred_file, "a", encoding="utf-8") as f:
            for rec in todo:
                img_path = os.path.join(data_dir, rec["image"])
                with Image.open(img_path) as raw_img:
                    img = raw_img.convert("RGB")
                try:
                    res = client.generate(
                        INSTRUCTION,
                        image=img,
                        call_id=rec["id"],
                        mode="leaderboard",
                        est_visible_output_tokens=120,
                    )
                except BudgetExceededError as exc:
                    LOGGER.warning("Stopping before overspend: %s", exc)
                    budget_stopped = True
                    break
                row = {
                    "id": rec["id"],
                    "source": source,
                    "ref": rec["latex"],
                    "hyp": clean_output(res.text),
                    "seconds": round(res.seconds, 2),
                    "model": model,
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                all_rows.append(row)
        rows_by_source[source] = all_rows
        if budget_stopped:
            break

    metrics = score_prediction_rows(rows_by_source, no_compile=no_compile)
    with open(out_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    table = format_metrics_table(metrics)
    with open(out_path / "table.md", "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(table)
    return {
        "mode": "leaderboard",
        "dry_run": False,
        "model": model,
        "metrics": metrics,
        "table": table,
        "budget_stopped": budget_stopped,
        "cost": meter.summary(),
    }


def _load_prediction_rows(predictions_path: str) -> list[dict[str, Any]]:
    p = Path(predictions_path)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    rows: list[dict[str, Any]] = []
    for fp in files:
        if not fp.exists():
            raise FileNotFoundError(f"Predictions file not found: {fp}")
        default_source = fp.stem
        with open(fp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "ref" not in row or "hyp" not in row:
                    continue
                if "source" not in row:
                    row["source"] = default_source
                rows.append(row)
    return rows


def _index_manifest_images(data_dir: str | None) -> dict[str, str]:
    if not data_dir:
        return {}
    mapping: dict[str, str] = {}
    for man in sorted(glob.glob(os.path.join(data_dir, "*.jsonl"))):
        with open(man, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "id" in rec and "image" in rec:
                    mapping[rec["id"]] = os.path.join(data_dir, rec["image"])
    return mapping


def _resolve_image_path(row: dict[str, Any], data_dir: str | None, image_index: dict[str, str]) -> str | None:
    if row.get("image"):
        img = str(row["image"])
        if os.path.exists(img):
            return img
        if data_dir and os.path.exists(os.path.join(data_dir, img)):
            return os.path.join(data_dir, img)
    rid = row.get("id")
    if rid and rid in image_index and os.path.exists(image_index[rid]):
        return image_index[rid]
    return None


def _build_judge_prompt(ref: str, hyp: str, swap: bool) -> str:
    a, b = (hyp, ref) if swap else (ref, hyp)
    return JUDGE_PROMPT_TEMPLATE.format(formula_a=a, formula_b=b)


def run_judge(
    *,
    predictions_path: str,
    out_dir: str,
    data_dir: str | None = None,
    model: str = "gemini-4-hydrogen",
    limit: int | None = None,
    disagreements_only: bool = False,
    max_usd: float = 2.0,
    ledger_path: str | None = None,
    media_resolution: str = DEFAULT_MEDIA_RESOLUTION,
    est_thinking_tokens: int = DEFAULT_EST_THINKING_TOKENS,
    execute: bool = False,
    sdk_client: Any | None = None,
) -> dict[str, Any]:
    """Judge whether prediction and reference denote the same formula."""
    validate_model(model)
    out_path = assert_not_under_data(out_dir)
    ledger = assert_not_under_data(ledger_path or str(out_path / "cost_ledger.jsonl"))

    rows = _load_prediction_rows(predictions_path)
    if not rows:
        raise ValueError(f"No valid {{ref, hyp}} rows found in {predictions_path}")

    image_index = _index_manifest_images(data_dir)

    candidates: list[tuple[int, dict[str, Any], bool, str | None]] = []
    skipped_exact = 0
    for idx, row in enumerate(rows):
        is_exact = normalize(row["ref"]) == normalize(row["hyp"] or "")
        if disagreements_only and is_exact:
            skipped_exact += 1
            continue
        img_path = _resolve_image_path(row, data_dir, image_index)
        candidates.append((idx, row, is_exact, img_path))

    if limit is not None:
        candidates = candidates[:limit]

    est_total_input = 0
    est_total_output = 0
    for idx, row, _, img_path in candidates:
        prompt = _build_judge_prompt(row["ref"], row["hyp"] or "", swap=(idx % 2 == 1))
        inp, out = estimate_call_tokens(
            prompt,
            has_image=img_path is not None,
            media_resolution=media_resolution,
            est_visible_output_tokens=200,
            est_thinking_tokens=est_thinking_tokens,
        )
        est_total_input += inp
        est_total_output += out

    est_total_usd = calculate_cost_usd(model, est_total_input, est_total_output)

    if not execute:
        report = {
            "mode": "judge",
            "dry_run": True,
            "model": model,
            "thinking_level": DEFAULT_THINKING_LEVEL,
            "media_resolution": media_resolution,
            "total_rows": len(rows),
            "skipped_exact": skipped_exact,
            "total_calls": len(candidates),
            "calls_with_image": sum(1 for _, _, _, ip in candidates if ip is not None),
            "est_input_tokens": est_total_input,
            "est_output_tokens": est_total_output,
            "est_usd": round(est_total_usd, 6),
            "max_usd": max_usd,
            "within_budget": est_total_usd <= max_usd + 1e-12,
        }
        print(
            f"[DRY RUN] judge | model={model} | calls={len(candidates)} "
            f"(skipped_exact={skipped_exact}) | est_tokens={est_total_input} in / {est_total_output} out "
            f"| est_cost=${est_total_usd:.4f} | cap=${max_usd:.2f}"
        )
        if not report["within_budget"]:
            print(f"  WARNING: estimated cost (${est_total_usd:.4f}) exceeds --max-usd (${max_usd:.2f}).")
        print("Pass --execute to make API calls.")
        return report

    out_path.mkdir(parents=True, exist_ok=True)
    meter = CostMeter(max_usd=max_usd, ledger_path=ledger, logger=LOGGER)
    client = GeminiClient(
        model=model,
        cost_meter=meter,
        thinking_level=DEFAULT_THINKING_LEVEL,
        media_resolution=media_resolution,
        est_thinking_tokens=est_thinking_tokens,
        sdk_client=sdk_client,
    )

    verdicts_file = out_path / "judge_verdicts.jsonl"
    verdict_rows: list[dict[str, Any]] = []
    budget_stopped = False

    with open(verdicts_file, "w", encoding="utf-8") as f:
        for idx, row, is_exact, img_path in candidates:
            prompt = _build_judge_prompt(row["ref"], row["hyp"] or "", swap=(idx % 2 == 1))
            img = None
            if img_path is not None:
                with Image.open(img_path) as raw_img:
                    img = raw_img.convert("RGB")
            try:
                res = client.generate(
                    prompt,
                    image=img,
                    call_id=row.get("id", f"row-{idx}"),
                    mode="judge",
                    est_visible_output_tokens=200,
                )
            except BudgetExceededError as exc:
                LOGGER.warning("Stopping judge before overspend: %s", exc)
                budget_stopped = True
                break
            verdict, reason = parse_judge_verdict(res.text)
            vrow = {
                "id": row.get("id", f"row-{idx}"),
                "source": row.get("source", "unknown"),
                "ref": row["ref"],
                "hyp": row["hyp"],
                "exact_match": is_exact,
                "verdict": verdict,
                "reason": reason,
                "seconds": round(res.seconds, 2),
                "model": model,
            }
            f.write(json.dumps(vrow) + "\n")
            f.flush()
            verdict_rows.append(vrow)

    judged = len(verdict_rows)
    eq_count = sum(1 for r in verdict_rows if r["verdict"] == "equivalent")
    neq_count = sum(1 for r in verdict_rows if r["verdict"] == "not_equivalent")
    unc_count = sum(1 for r in verdict_rows if r["verdict"] == "uncertain")
    exact_in_judged = sum(1 for r in verdict_rows if r["exact_match"])
    recovered = sum(1 for r in verdict_rows if not r["exact_match"] and r["verdict"] == "equivalent")
    agree_exact = sum(
        1 for r in verdict_rows
        if (r["exact_match"] and r["verdict"] == "equivalent")
        or (not r["exact_match"] and r["verdict"] == "not_equivalent")
    )

    total_considered = skipped_exact + judged
    effective_eq = skipped_exact + eq_count
    stats: dict[str, Any] = {
        "model": model,
        "total": total_considered,
        "skipped_exact": skipped_exact,
        "judged": judged,
        "exact_match_count": skipped_exact + exact_in_judged,
        "exact_match_rate": (skipped_exact + exact_in_judged) / total_considered if total_considered else 0.0,
        "equivalent": eq_count,
        "not_equivalent": neq_count,
        "uncertain": unc_count,
        "judge_equivalent_rate": eq_count / judged if judged else 0.0,
        "effective_equivalent_rate": effective_eq / total_considered if total_considered else 0.0,
        "disagreements_recovered": recovered,
        "agreement_with_exact_match": agree_exact / judged if judged else 0.0,
        "budget_stopped": budget_stopped,
    }

    with open(out_path / "judge_metrics.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)

    print(
        "| model | total | judged | equivalent | not_equivalent | uncertain | agreement_with_exact | recovered |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|\n"
        f"| {model} | {total_considered} | {judged} | {eq_count} | {neq_count} | {unc_count} "
        f"| {100 * stats['agreement_with_exact_match']:.1f}% | {recovered} |"
    )
    return {
        "mode": "judge",
        "dry_run": False,
        "stats": stats,
        "budget_stopped": budget_stopped,
        "cost": meter.summary(),
    }


def _add_common_args(parser: argparse.ArgumentParser, *, default_model: str, default_max_usd: float) -> None:
    parser.add_argument("--out", required=True, help="Output directory (must not be under data/)")
    parser.add_argument(
        "--model",
        default=default_model,
        help=f"Gemini 4 model ID (allowed: {', '.join(ALLOWED_MODELS)})",
    )
    parser.add_argument("--max-usd", type=float, default=default_max_usd, help="Hard USD spend cap")
    parser.add_argument("--ledger", default=None, help="Cost ledger JSONL path (default: <out>/cost_ledger.jsonl)")
    parser.add_argument(
        "--media-resolution",
        default=DEFAULT_MEDIA_RESOLUTION,
        choices=["low", "medium", "high"],
        help="Image resolution tier for Gemini 4 (default: high)",
    )
    parser.add_argument(
        "--est-thinking-tokens",
        type=int,
        default=DEFAULT_EST_THINKING_TOKENS,
        help="Conservative thinking-token estimate per call for dry-run and pre-call budget checks",
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--dry-run",
        action="store_true",
        help="Estimate tokens and cost without calling the API (default)",
    )
    mode_grp.add_argument(
        "--execute",
        action="store_true",
        help="Actually call the Gemini API and incur spend",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Gemini 4 leaderboard and equivalence-judge tooling.")
    sub = ap.add_subparsers(dest="command", required=True)

    lb = sub.add_parser("leaderboard", help="Transcribe test images with Gemini 4 and score metrics.")
    lb.add_argument("--data", required=True, help="Directory with <source>_<split>.jsonl manifests")
    lb.add_argument("--split", default="test", help="Manifest split (default: test)")
    lb.add_argument("--sources", nargs="*", default=None, help="Subset of sources to run")
    lb.add_argument("--limit", type=int, default=20, help="Images per source (default: 20)")
    lb.add_argument("--no-compile", action="store_true", help="Skip pdflatex compile_rate and TeX render_match")
    _add_common_args(lb, default_model="gemini-4-neon", default_max_usd=5.0)

    jg = sub.add_parser("judge", help="Ask Gemini 4 whether predicted and reference LaTeX are equivalent.")
    jg.add_argument("--predictions", required=True, help="Predictions JSONL file or directory of JSONL files")
    jg.add_argument("--data", default=None, help="Optional data directory to attach formula images")
    jg.add_argument("--limit", type=int, default=None, help="Maximum number of pairs to judge")
    jg.add_argument(
        "--disagreements-only",
        action="store_true",
        help="Skip normalized exact-match pairs and only judge disagreements",
    )
    _add_common_args(jg, default_model="gemini-4-hydrogen", default_max_usd=2.0)
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = build_parser()
    a = ap.parse_args(argv)
    execute = bool(a.execute)

    if a.command == "leaderboard":
        run_leaderboard(
            data_dir=a.data,
            out_dir=a.out,
            model=a.model,
            split=a.split,
            sources=a.sources,
            limit=a.limit,
            max_usd=a.max_usd,
            ledger_path=a.ledger,
            media_resolution=a.media_resolution,
            est_thinking_tokens=a.est_thinking_tokens,
            no_compile=a.no_compile,
            execute=execute,
        )
        return 0

    if a.command == "judge":
        run_judge(
            predictions_path=a.predictions,
            out_dir=a.out,
            data_dir=a.data,
            model=a.model,
            limit=a.limit,
            disagreements_only=a.disagreements_only,
            max_usd=a.max_usd,
            ledger_path=a.ledger,
            media_resolution=a.media_resolution,
            est_thinking_tokens=a.est_thinking_tokens,
            execute=execute,
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
