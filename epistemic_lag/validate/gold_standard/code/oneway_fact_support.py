#!/usr/bin/env python3
"""
One-way fact support on a SciConBench gold standard (precision or recall).

Unlike track_change/run_fact_support.py, which judges two Cochrane versions against each other
in both directions, here each fact is judged once against one text (see code/tasks.py):
    --task precision  facts from the LLM-generated conclusion vs the Cochrane review text
    --task recall     facts from the Cochrane review vs the LLM-generated conclusion The judging itself - prompts,
judges, JSON schema, parsing, retries - is imported from run_fact_support.py, so results are
directly comparable with the main pipeline.

Input
-----
data/<task>/<task>_gold.json (built by code/<task>/build_<task>_gold.py):
    precision: {doi: {doi, generated_conclusions, reference_text, all_generated_facts}}
    recall:    {doi: {doi, generated_conclusions, all_cochrane_facts}}

Output (runs/<task>/)
------
    <prompt>_<model>_<effort>[_temp<t>][_noschema][_r<rep>]_results.json   - the deliverable (see write_results)
    <prompt>_<model>_<effort>[_temp<t>][_noschema][_r<rep>]_judgments.jsonl - one row per fact, for resume and audit

`--rep N` (N > 1) is for repeat runs of the same setting; rep 1 has no suffix.
Re-running the same command skips facts already judged; `--retry-errors` re-judges failures;
`--overwrite` deletes the run's existing judgments and starts it over.

Usage
-----
    python epistemic_lag/validate/gold_standard/code/oneway_fact_support.py --task recall \
        --prompt recall_gradepico --judge-model claude-haiku-5-5 --reasoning-effort low

For a grid of prompts x models x efforts use run_oneway_grid.py, which also scores at the end
(score_oneway_fact_support.py).

The judge model must be in ALLOWED_JUDGE_MODELS (.env) unless --allow-any-model is passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from epistemic_lag.track_change import run_fact_support as rfs  # noqa: E402

sys.path.insert(0, str(HERE))
import tasks  # noqa: E402

# --prompt is a key of rfs.PROMPTS: the prompt's file name in track_change/prompts/, plus
# _fewshot for the few-shot variant. Its prefix (precision_ / recall_) must match --task.
EFFORTS = ["none", "low", "medium", "high"]


def run_stem(prompt: str, model: str, effort: str, rep: int,
             temperature: float | None = None, json_schema: bool = True) -> str:
    """No temperature suffix = the API default (1.0 for GPT); _noschema = free-text output."""
    return (f"{prompt}_{model}_{effort}"
            + (f"_temp{temperature:g}" if temperature is not None else "")
            + ("" if json_schema else "_noschema")
            + (f"_r{rep}" if rep > 1 else ""))


def load_jobs(path: Path, task: tasks.Task) -> list[dict[str, Any]]:
    """One job per gold fact: (doi, fact_index, fact, the text it is judged against)."""
    gold = json.loads(path.read_text(encoding="utf-8"))
    jobs = []
    for doi, entry in sorted(gold.items()):
        text = (entry.get(task.source_field) or "").strip()
        if not text:
            sys.exit(f"{doi}: empty {task.source_field} in {path.name}")
        for idx, fact in enumerate(entry.get(task.facts_field) or []):
            jobs.append(
                {"doi": doi, "fact_index": idx, "atomic_fact": fact, "source_text": text}
            )
    return jobs


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_results(rows: list[dict[str, Any]], run: dict[str, Any], path: Path) -> None:
    """
        {"run": {prompt, prompt_key, judge_model, reasoning_effort, rep, source_text_kind},
         "results": {doi: {"doi": doi,
                           "facts": [{fact_index, atomic_fact, decision, reason, excerpts,
                                      status, input_tokens, output_tokens}]}}}

    fact_index matches fact_index in data/<task>/<task>_gold.csv. A fact whose latest row failed has
    decision None and status "error".
    """
    latest: dict[tuple[str, int], dict[str, Any]] = {}
    for r in rows:  # later rows (e.g. --retry-errors) override earlier ones
        latest[(r["doi"], r["fact_index"])] = r
    results: dict[str, dict[str, Any]] = {}
    for (doi, _), r in sorted(latest.items()):
        usage = r.get("token_usage") or {}
        results.setdefault(doi, {"doi": doi, "facts": []})["facts"].append(
            {
                "fact_index": r["fact_index"],
                "atomic_fact": r["atomic_fact"],
                "decision": r.get("decision"),
                "reason": r.get("reason"),
                "excerpts": r.get("excerpts"),
                "status": r.get("status"),
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
            }
        )
    path.write_text(
        json.dumps({"run": run, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    tasks.add_task_arg(p)
    p.add_argument("--prompt", required=True, choices=sorted(rfs.PROMPTS),
                   help="Prompt file in track_change/prompts/ (without .py), plus _fewshot for "
                        "the few-shot variant. Must start with the task (precision_ / recall_).")
    p.add_argument("--judge-model", required=True, help="Deployment name, e.g. claude-haiku-5-5.")
    p.add_argument("--reasoning-effort", required=True, choices=EFFORTS)
    p.add_argument("--rep", type=int, default=1, help="Repeat number (adds _r<rep> if > 1).")
    p.add_argument("--temperature", type=float, default=None,
                   help="Sampling temperature (adds _temp<t>). Omit for the API default; 1 is "
                        "GPT's default, so it runs as the default run (no _temp1). "
                        "GPT only; fails rather than silently dropping it.")
    p.add_argument("--no-json-schema", action="store_true",
                   help="Free-text output parsed afterwards, as in the SciConBench repo, instead "
                        "of a strict JSON schema enforced by the API (adds _noschema).")
    p.add_argument("--gold-json", type=Path, default=None,
                   help="Default: data/<task>/<task>_gold.json.")
    p.add_argument("--output-dir", type=Path, default=None, help="Default: runs/<task>/.")
    p.add_argument("--max-tokens", type=int, default=16000,
                   help="Output cap per call; reasoning tokens count toward it.")
    p.add_argument("--workers", type=int, default=4, help="Concurrent judge calls.")
    p.add_argument("--limit", type=int, default=None, help="Judge only the first N facts (debug).")
    p.add_argument("--retry-errors", action="store_true", help="Re-judge failed facts.")
    p.add_argument("--overwrite", action="store_true",
                   help="Delete this run's existing judgments and re-judge every fact.")
    p.add_argument("--allow-any-model", action="store_true",
                   help="Permit a judge model outside ALLOWED_JUDGE_MODELS.")
    p.add_argument("--dry-run", action="store_true", help="Report the job count; no API calls.")
    args = p.parse_args()
    task = tasks.get(args.task)
    args.gold_json = args.gold_json or task.gold_json
    args.output_dir = args.output_dir or task.runs_dir

    if args.judge_model not in rfs.ALLOWED_JUDGE_MODELS and not args.allow_any_model:
        sys.exit(
            f"REFUSING TO RUN: {args.judge_model!r} is not in ALLOWED_JUDGE_MODELS "
            f"{sorted(rfs.ALLOWED_JUDGE_MODELS)}. Add it in .env or pass --allow-any-model."
        )

    if args.temperature == 1.0:
        args.temperature = None  # GPT's API default: the default run, not a separate _temp1
    if args.temperature is not None and rfs.is_claude_model(args.judge_model):
        sys.exit("--temperature is not supported for Claude judges (they reject it).")

    if not args.prompt.startswith(f"{task.name}_"):
        sys.exit(f"--prompt {args.prompt} is not a {task.name} prompt (expected "
                 f"{task.name}_*); pass the matching --task.")
    prompt_key = args.prompt  # kept in the run metadata; same as prompt since the rename
    run = {
        "prompt": args.prompt,
        "prompt_key": prompt_key,
        "judge_model": args.judge_model,
        "reasoning_effort": args.reasoning_effort,
        "rep": args.rep,
        "temperature": args.temperature,
        "json_schema": not args.no_json_schema,
        "labels": list(rfs.labels_for(prompt_key)),
        "task": task.name,
        "source_text_kind": task.source_text_kind,
        "gold": args.gold_json.name,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = run_stem(args.prompt, args.judge_model, args.reasoning_effort, args.rep,
                    args.temperature, not args.no_json_schema)
    jsonl_path = args.output_dir / f"{stem}_judgments.jsonl"
    json_path = args.output_dir / f"{stem}_results.json"

    jobs = load_jobs(args.gold_json, task)
    if args.limit:
        jobs = jobs[: args.limit]

    if args.overwrite and not args.dry_run:
        for path in (jsonl_path, json_path):
            if path.exists():
                path.unlink()
                print(f"Deleted {path.name} (--overwrite)")
    existing = read_jsonl(jsonl_path)
    # The latest row per fact counts: a fact that failed and was later retried is done.
    latest = {(r["doi"], r["fact_index"]): r for r in existing}
    done = {
        k for k, r in latest.items()
        if not (args.retry_errors and r.get("status") == rfs.STATUS_ERROR)
    }
    todo = [j for j in jobs if (j["doi"], j["fact_index"]) not in done]

    print(f"Run: {stem}")
    print(f"{len(jobs)} facts; {len(jobs) - len(todo)} already judged, {len(todo)} to do")
    if args.dry_run or not todo:
        if existing:
            write_results(existing, run, json_path)
            print(f"Wrote {json_path}")
        return

    judge_args = argparse.Namespace(
        judge_model=args.judge_model,
        api_key=None,
        endpoint=None,
        no_json_schema=args.no_json_schema,
        reasoning_effort=args.reasoning_effort,
        verbosity=None,
        allow_temperature_drop=args.temperature is None,
    )
    judge = rfs.build_judge(judge_args, rfs.labels_for(prompt_key))  # fails here, before any call, on e.g. Opus + "none"

    def work(job: dict[str, Any]) -> dict[str, Any]:
        result = rfs.judge_one(
            judge, job["source_text"], job["atomic_fact"], args.max_tokens, prompt_key,
            temperature=args.temperature,
        )
        return {**{k: job[k] for k in ("doi", "fact_index", "atomic_fact")}, **result, **run}

    from tqdm import tqdm  # type: ignore[import-not-found]

    n_err = 0
    with jsonl_path.open("a", encoding="utf-8") as out_f, ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as pool:
        futures = [pool.submit(work, j) for j in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=stem):
            row = fut.result()
            n_err += row["status"] == rfs.STATUS_ERROR
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()

    write_results(read_jsonl(jsonl_path), run, json_path)
    print(f"Wrote {json_path}" + (f"  ({n_err} errors; rerun with --retry-errors)" if n_err else ""))


if __name__ == "__main__":
    main()
