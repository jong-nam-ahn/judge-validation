#!/usr/bin/env python3
"""
Average output tokens and response length per reasoning level, from the judge runs.

For each (prompt, model, reasoning effort, temperature) it averages, over the facts judged:
    out_tokens     usage.output_tokens - billed output, INCLUDING hidden thinking tokens
    resp_chars     length of raw_response - the visible answer (the JSON the judge returned)
    est_thinking   out_tokens - resp_chars / chars_per_token: a rough estimate of the hidden
                   thinking tokens. chars_per_token is calibrated per (prompt, model) on that
                   model's reasoning "none" run at the default temperature, where thinking is
                   (close to) off, so est_thinking is ~0 there by construction and measures the
                   extra output at higher efforts. Tokenizers differ (about 4.7 chars/token for
                   GPT, 2.7 for Claude on this JSON), which is why one fixed ratio does not work.
                   --chars-per-token overrides the calibration with a fixed ratio. Treat it as
                   a trend, not a count.
    in_tokens      usage.input_tokens (prompt + source text), for reference

Only the latest judgment per fact counts (as in scoring), and only successful ones. Repeated
runs of the same setting (--reps) are pooled. Reads runs/<task>/*_judgments.jsonl; no API calls.

    python epistemic_lag/validate/gold_standard/code/token_usage_by_effort.py \
        --task precision --prompts precision_sciconbench_fewshot

    python epistemic_lag/validate/gold_standard/code/token_usage_by_effort.py \
        --task recall --prompts recall_gradepico recall_gradepico_implicit \
        --models claude-haiku-5-5 claude-sonnet-5-5

Writes tables/<task>/token_usage_by_effort.csv (or --out) and prints the table.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tasks  # noqa: E402

EFFORT_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3}


def available(runs_dir: Path) -> tuple[set[str], set[str]]:
    """Prompts and judge models that have runs in runs_dir (from each run's results metadata)."""
    prompts, models = set(), set()
    for path in runs_dir.glob("*_results.json"):
        run = json.loads(path.read_text(encoding="utf-8")).get("run", {})
        prompts.add(run.get("prompt"))
        models.add(run.get("judge_model"))
    return prompts - {None}, models - {None}


def check_names(kind: str, asked: list[str] | None, have: set[str]) -> None:
    """Exit with the valid names (and a close match) if any requested name has no runs."""
    unknown = [a for a in asked or [] if a not in have]
    if not unknown:
        return
    lines = [f"No runs for {kind}: {', '.join(unknown)}"]
    for u in unknown:
        close = difflib.get_close_matches(u, sorted(have), n=1)
        if close:
            lines.append(f"  {u!r}: did you mean {close[0]!r}?")
    lines.append(f"{kind.capitalize()} with runs: " + ", ".join(sorted(have)))
    raise SystemExit("\n".join(lines))


def load_rows(runs_dir: Path, prompts: set[str] | None, models: set[str] | None) -> list[dict]:
    """Latest successful judgment per (run, fact) for the requested prompts and models."""
    rows = []
    for path in sorted(runs_dir.glob("*_judgments.jsonl")):
        latest: dict[tuple, dict] = {}
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if prompts and r.get("prompt") not in prompts:
                    break  # one run per file: skip the rest of it
                if models and r.get("judge_model") not in models:
                    break
                latest[(r["doi"], r["fact_index"])] = r  # later rows (retries) win
        rows.extend(r for r in latest.values() if r.get("status") == "ok")
    return rows


def summarize(rows: list[dict], chars_per_token: float | None) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = (r["prompt"], r["judge_model"], r["reasoning_effort"], r.get("temperature"),
               r.get("json_schema", True))
        groups[key].append(r)

    def means(rs: list[dict]) -> tuple[float, float]:
        out_tok = [(r.get("token_usage") or {}).get("output_tokens") or 0 for r in rs]
        chars = [len(r.get("raw_response") or "") for r in rs]
        return st.mean(out_tok), st.mean(chars)

    # chars per visible token, from each (prompt, model, schema)'s "none" run at default temp
    calib: dict[tuple, float] = {}
    for (prompt, model, effort, temp, schema), rs in groups.items():
        if effort == "none" and temp is None:
            o, c = means(rs)
            if o:
                calib[(prompt, model, schema)] = c / o

    out = []
    for (prompt, model, effort, temp, schema), rs in groups.items():
        usage = [r.get("token_usage") or {} for r in rs]
        out_tok = [u.get("output_tokens") or 0 for u in usage]
        in_tok = [u.get("input_tokens") or 0 for u in usage]
        chars = [len(r.get("raw_response") or "") for r in rs]
        cpt = chars_per_token or calib.get((prompt, model, schema))
        out.append({
            "prompt": prompt,
            "judge_model": model,
            "reasoning_effort": effort,
            "temperature": "default" if temp is None else f"{temp:g}",
            "json_schema": schema,
            "n_facts": len(rs),
            "runs": len({r.get("rep", 1) for r in rs}),
            "mean_out_tokens": round(st.mean(out_tok), 1),
            "median_out_tokens": st.median(out_tok),
            "mean_resp_chars": round(st.mean(chars), 1),
            "chars_per_token": None if cpt is None else round(cpt, 2),
            "mean_est_thinking": (None if cpt is None
                                  else round(st.mean(out_tok) - st.mean(chars) / cpt, 1)),
            "mean_in_tokens": round(st.mean(in_tok), 1),
        })
    out.sort(key=lambda r: (r["prompt"], r["judge_model"],
                            EFFORT_ORDER.get(r["reasoning_effort"], 9),
                            r["temperature"] != "default", r["temperature"], not r["json_schema"]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    tasks.add_task_arg(p)
    p.add_argument("--prompts", nargs="+", default=None,
                   help="Prompt names, e.g. precision_sciconbench_fewshot (default: all in "
                        "runs/<task>/).")
    p.add_argument("--models", nargs="+", default=None,
                   help="Judge models, e.g. claude-haiku-5-5 (default: all).")
    p.add_argument("--runs-dir", type=Path, default=None, help="Default: runs/<task>/.")
    p.add_argument("--out", type=Path, default=None,
                   help="CSV path (default: tables/<task>/token_usage_by_effort.csv).")
    p.add_argument("--chars-per-token", type=float, default=None,
                   help="Fixed ratio for turning the visible answer's characters into tokens in "
                        "est_thinking. Default: calibrated per prompt and model on its "
                        "reasoning-none run (est_thinking is blank without one).")
    args = p.parse_args()

    task = tasks.get(args.task)
    runs_dir = args.runs_dir or task.runs_dir
    out_path = args.out or task.tables_dir / "token_usage_by_effort.csv"

    have_prompts, have_models = available(runs_dir)
    check_names("prompts", args.prompts, have_prompts)
    check_names("models", args.models, have_models)
    rows = load_rows(runs_dir, set(args.prompts or []) or None, set(args.models or []) or None)
    if not rows:
        raise SystemExit(f"No successful judgments in {runs_dir} for these prompts/models.")
    table = summarize(rows, args.chars_per_token)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    cols = [("judge_model", 19), ("reasoning_effort", 8), ("temperature", 9), ("n_facts", 7),
            ("mean_out_tokens", 10), ("mean_resp_chars", 12), ("mean_est_thinking", 15),
            ("mean_in_tokens", 10)]
    heads = ["model", "effort", "temp", "facts", "out tok", "resp chars", "~thinking tok",
             "in tok"]
    prompt = None
    for r in table:
        if r["prompt"] != prompt:
            prompt = r["prompt"]
            print(f"\n[{prompt}]")
            print("  " + "".join(f"{h:<{w}}" if i < 3 else f"{h:>{w}}"
                                 for i, (h, (_, w)) in enumerate(zip(heads, cols))))
        flag = "" if r["json_schema"] else "  (no JSON schema)"
        print("  " + "".join(f"{'' if r[c] is None else str(r[c]):<{w}}" if i < 3
                             else f"{'' if r[c] is None else str(r[c]):>{w}}"
                             for i, (c, w) in enumerate(cols)) + flag)
    how = (f"a fixed {args.chars_per_token:g} chars/token" if args.chars_per_token
           else "chars/token calibrated on each model's reasoning-none run (so ~0 there)")
    print(f"\n~thinking tok = out tok - resp chars / chars_per_token, using {how}. Rough estimate.")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
