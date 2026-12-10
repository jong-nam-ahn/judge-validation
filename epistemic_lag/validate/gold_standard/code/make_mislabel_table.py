#!/usr/bin/env python3
"""
Mislabel table by physician agreement, in the same layout as the oneway fact-support table:
one block per model, a section per prompt, one row per reasoning level, plus a pooled
"all prompts and efforts" section per model.

For each run, every gold fact is put in one of two groups using `agreement` in
data/<task>/<task>_gold.csv: agreed (annotators A and B agreed) or tie-broken (C broke the tie).
Columns:
    Err. agreed       mislabel rate on agreed facts
    Err. tie-broken   mislabel rate on tie-broken facts
    Ratio             Err. tie-broken / Err. agreed (> 1: errors concentrate on tie-broken facts)
    Share tie-broken  fraction of the run's mislabels that are on tie-broken facts; compare
                      with the share of gold facts that are tie-broken (in the caption)
Labels are binarized (CONTRADICTED -> NOT SUPPORTED). Only complete runs count. With repeated
runs each cell is mean +/- SD over reps; the pooled row pools all judgments.

Writes, to tables/<task>/:
    mislabel_by_agreement_table.tex   booktabs table (needs booktabs, multirow)
    mislabel_by_agreement_table.png   the same table drawn with matplotlib
and prints a plain-text version.

    python epistemic_lag/validate/gold_standard/code/make_mislabel_table.py [--task recall]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_oneway_table as mot  # noqa: E402
import tasks  # noqa: E402
from mislabel_by_agreement import binarize, load_gold  # noqa: E402
from score_oneway_fact_support import scored_gold  # noqa: E402

HERE = Path(__file__).resolve().parent
METRICS = [
    ("err_agreed", "Err. agreed"),
    ("err_tiebroken", "Err. tie-broken"),
    ("ratio", "Ratio"),
    ("share_tiebroken", "Share tie-broken"),
]
POOLED = "__all__"
mot.PROMPT_LABELS.setdefault(POOLED, "all prompts and efforts (pooled)")


def counts(judged: dict, gold: dict) -> dict[str, int]:
    c = defaultdict(int)
    for k, (g, agreed) in gold.items():
        grp = "agreed" if agreed else "tiebroken"
        c[f"n_{grp}"] += 1
        c[f"e_{grp}"] += judged[k] != g
    return c


def metrics_from(c: dict[str, int]) -> dict[str, float | None]:
    ea = c["e_agreed"] / c["n_agreed"] if c["n_agreed"] else None
    et = c["e_tiebroken"] / c["n_tiebroken"] if c["n_tiebroken"] else None
    total = c["e_agreed"] + c["e_tiebroken"]
    return {
        "err_agreed": ea,
        "err_tiebroken": et,
        "ratio": et / ea if ea and et is not None else None,
        "share_tiebroken": c["e_tiebroken"] / total if total else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    tasks.add_task_arg(p)
    p.add_argument("--runs-dir", type=Path, default=None, help="Default: runs/<task>/.")
    p.add_argument("--gold-csv", type=Path, default=None,
                   help="Default: data/<task>/<task>_gold.csv.")
    p.add_argument("--out-dir", type=Path, default=None, help="Default: tables/<task>/.")
    p.add_argument("--models", nargs="+", default=mot.MODELS)
    p.add_argument("--prompts", nargs="+", default=None,
                   help="Default: make_oneway_table.TASK_PROMPTS[<task>].")
    p.add_argument("--efforts", nargs="+", default=mot.EFFORTS)
    p.add_argument("--no-pooled", action="store_true", help="Omit the pooled row per model.")
    args = p.parse_args()
    task = tasks.get(args.task)
    args.runs_dir = args.runs_dir or task.runs_dir
    args.gold_csv = args.gold_csv or task.gold_csv
    args.out_dir = args.out_dir or task.tables_dir
    args.prompts = args.prompts or mot.TASK_PROMPTS[task.name]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gold = load_gold(args.gold_csv)
    n_tb = sum(not a for _, a in gold.values())

    cells: dict = defaultdict(lambda: defaultdict(list))  # (model, prompt, effort) -> m -> vals
    pooled: dict = defaultdict(lambda: defaultdict(int))  # model -> summed counts
    skipped = []
    for path in sorted(args.runs_dir.glob("*_results.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        run = data["run"]
        if (run["judge_model"] not in args.models or run["prompt"] not in args.prompts
                or run["reasoning_effort"] not in args.efforts):
            continue
        judged = {
            (doi, f["fact_index"]): binarize(f.get("decision"))
            for doi, e in data["results"].items() for f in e["facts"] if f.get("status") == "ok"
        }
        run_gold = scored_gold(gold, run["prompt"], task.name)
        if any(judged.get(k) is None for k in run_gold):
            skipped.append(path.name)
            continue
        c = counts(judged, run_gold)
        key = (run["judge_model"], run["prompt"], run["reasoning_effort"])
        for m, v in metrics_from(c).items():
            if v is not None:
                cells[key][m].append(v)
        for k, v in c.items():
            pooled[run["judge_model"]][k] += v

    blocks = []
    for model in args.models:
        sections = []
        for prompt in args.prompts:
            rows = [
                {"key": (model, prompt, e), "effort": e,
                 "stats": {m: mot.summarize(cells.get((model, prompt, e), {}).get(m, []))
                           for m, _ in METRICS}}
                for e in args.efforts
            ]
            if any(r["stats"]["err_agreed"][0] is not None for r in rows):
                sections.append({"prompt": prompt, "rows": rows})
        if not sections:
            continue
        if not args.no_pooled and model in pooled:
            pm = metrics_from(pooled[model])
            sections.append({"prompt": POOLED, "rows": [
                {"key": (model, POOLED, "all"), "effort": "all", "label": "All",
                 "stats": {m: (pm[m], None) for m, _ in METRICS}}
            ]})
        blocks.append({"model": model, "sections": sections, "best": None})
    if not blocks:
        raise SystemExit(f"No complete runs in {args.runs_dir}")

    share = f"{n_tb}/{len(gold)} = {n_tb / len(gold):.3f}"
    caption = (
        r"Judge mislabel rates on facts the physicians agreed on vs.\ tie-broken facts "
        + (r"(SciConBench precision; CONTRADICTED counted as NOT SUPPORTED). "
           if task.name == "precision" else r"(SciConBench recall). ")
        + r"Ratio $>1$ means errors concentrate on tie-broken facts. "
        rf"Share tie-broken: fraction of a run's mislabels on tie-broken facts; "
        rf"tie-broken facts make up {share} of the gold set."
    )
    mot.print_text(blocks, METRICS,
                   footer=f"Tie-broken facts are {share} of the gold set "
                          f"(the expected 'Share tie-broken' if errors ignore agreement).")
    tex = args.out_dir / "mislabel_by_agreement_table.tex"
    png = args.out_dir / "mislabel_by_agreement_table.png"
    mot.write_tex(blocks, tex, METRICS, caption=caption, label="tab:mislabel-agreement")
    mot.write_png(blocks, png, METRICS, wide=True)
    print(f"\nWrote {tex}\nWrote {png}")
    if skipped:
        print(f"Skipped {len(skipped)} incomplete run(s): " + ", ".join(skipped))


if __name__ == "__main__":
    main()
