#!/usr/bin/env python3
"""
Compare judge models on the same prompt: the facts where they disagree, and which side the
gold standard (the physicians' label) is on.

Models are compared setting by setting: same prompt, same reasoning effort, same temperature,
same output format. For each such setting it lists every gold fact on which the models' labels
differ, with each model's label, the gold label, and which model(s) the gold agrees with.
Works for two models or more (with more, a disagreement is any fact where not all agree).

Labels are compared binarized by default, as in scoring (CONTRADICTED counts as NOT
SUPPORTED); --three-way compares them as given. Few-shot prompts skip their example facts, as in
scoring. A fact that failed or is missing in any model's run is left out of that comparison.

    python epistemic_lag/validate/gold_standard/code/compare_models.py --task precision \
        --prompts precision_sciconbench_fewshot --models claude-haiku-5-5 claude-sonnet-5-5

    # one effort, with each model's justification printed
    python epistemic_lag/validate/gold_standard/code/compare_models.py --task recall \
        --prompts recall_gradepico --models gpt-5.4-mini claude-haiku-5-5 \
        --efforts none --show-reasons

Prints a summary per setting and the disagreeing facts; writes all of them to
tables/<task>/model_disagreements.json (or --out):

    {"task", "prompts", "models", "labels",
     "settings": [{"prompt", "reasoning_effort", "temperature",
                   "n_compared", "n_left_out", "n_disagree",
                   "gold_agrees_with": {"<model(s)> or none": count},
                   "disagreements": [{"doi", "fact_index", "atomic_fact", "gold",
                                      "gold_agrees_with": [models],
                                      "judgments": {model: {"decision", "reason", "excerpts"}}}]}]}

Settings where every model has a run are listed even with no disagreements.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import textwrap
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tasks  # noqa: E402
from score_oneway_fact_support import binarize, scored_gold  # noqa: E402
from token_usage_by_effort import available, check_names  # noqa: E402

EFFORTS = ["none", "low", "medium", "high"]


def parse_temp(s: str) -> float | None:
    """'default' or 1 -> None (the API default, T=1 for GPT), as in run_oneway_grid.py."""
    if s == "default":
        return None
    t = float(s)
    return None if t == 1.0 else t


def temp_label(t: float | None) -> str:
    return "default" if t is None else f"T={t:g}"


def load_runs(runs_dir: Path, prompts: set[str], models: set[str], efforts: set[str],
              temperatures: set, json_schema: bool, rep: int) -> dict:
    """(prompt, effort, temperature) -> model -> {(doi, fact_index): fact} (successful only)."""
    runs: dict = defaultdict(dict)
    for path in sorted(runs_dir.glob("*_results.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        run = data["run"]
        temp = run.get("temperature")
        temp = None if temp in (None, 1.0) else float(temp)
        if (run["prompt"] not in prompts or run["judge_model"] not in models
                or run["reasoning_effort"] not in efforts or temp not in temperatures
                or run.get("json_schema", True) != json_schema or run.get("rep", 1) != rep):
            continue
        facts = {
            (doi, f["fact_index"]): f
            for doi, entry in data["results"].items()
            for f in entry["facts"]
            if f.get("status") == "ok" and f.get("decision")
        }
        runs[(run["prompt"], run["reasoning_effort"], temp)][run["judge_model"]] = facts
    return runs


def load_gold(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as f:
        return {(r["reference_doi"], int(r["fact_index"])): r["annotator_verdict"]
                for r in csv.DictReader(f)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    tasks.add_task_arg(p)
    p.add_argument("--prompts", nargs="+", required=True,
                   help="Prompt name(s), e.g. precision_sciconbench_fewshot.")
    p.add_argument("--models", nargs="+", required=True,
                   help="Two or more judge models, e.g. claude-haiku-5-5 claude-sonnet-5-5.")
    p.add_argument("--efforts", nargs="+", default=EFFORTS, choices=EFFORTS,
                   help="Reasoning efforts to compare at (default: all).")
    p.add_argument("--temperatures", nargs="+", type=parse_temp, default=[None],
                   help="Temperatures to compare at: 'default' (the default) and/or numbers, "
                        "e.g. default 0 0.2. 1 counts as default.")
    p.add_argument("--no-json-schema", action="store_true",
                   help="Compare the free-text (--no-json-schema) runs instead.")
    p.add_argument("--rep", type=int, default=1, help="Which repeat to compare (default 1).")
    p.add_argument("--three-way", action="store_true",
                   help="Compare labels as given instead of binarized (CONTRADICTED kept).")
    p.add_argument("--show-reasons", action="store_true",
                   help="Print each model's justification under every disagreement.")
    p.add_argument("--max-shown", type=int, default=None,
                   help="Print at most this many disagreements per setting (the JSON has all).")
    p.add_argument("--out", type=Path, default=None,
                   help="JSON path (default: tables/<task>/model_disagreements.json).")
    args = p.parse_args()

    if len(set(args.models)) < 2:
        raise SystemExit("--models needs at least two different models.")
    task = tasks.get(args.task)
    have_prompts, have_models = available(task.runs_dir)
    check_names("prompts", args.prompts, have_prompts)
    check_names("models", args.models, have_models)

    norm = (lambda x: x) if args.three_way else binarize
    gold_all = load_gold(task.gold_csv)
    runs = load_runs(task.runs_dir, set(args.prompts), set(args.models), set(args.efforts),
                     set(args.temperatures), not args.no_json_schema, args.rep)

    order = {m: i for i, m in enumerate(args.models)}
    settings_out = []
    print(f"Task: {task.name} | models: {', '.join(args.models)} | labels: "
          f"{'as given' if args.three_way else 'binarized (CONTRADICTED -> NOT SUPPORTED)'}")
    for prompt in args.prompts:
        for effort in args.efforts:
            for temp in args.temperatures:
                by_model = runs.get((prompt, effort, temp), {})
                setting = f"{prompt} | {effort} | {temp_label(temp)}"
                missing = [m for m in args.models if m not in by_model]
                if missing:
                    if len(missing) < len(args.models):
                        print(f"\n[{setting}] skipped: no run for {', '.join(missing)}")
                    continue

                gold = scored_gold(gold_all, prompt, task.name)
                keys = [k for k in sorted(gold)
                        if all(k in by_model[m] for m in args.models)]
                n_left_out = len(gold) - len(keys)
                dis = []
                for k in keys:
                    labels = {m: by_model[m][k]["decision"] for m in args.models}
                    if len({norm(v) for v in labels.values()}) > 1:
                        g = gold[k]
                        agree = [m for m in args.models if norm(labels[m]) == norm(g)]
                        dis.append((k, labels, g, agree))

                setting_out = {
                    "prompt": prompt, "reasoning_effort": effort,
                    "temperature": temp_label(temp), "n_compared": len(keys),
                    "n_left_out": n_left_out, "n_disagree": len(dis),
                    "gold_agrees_with": {}, "disagreements": [],
                }
                settings_out.append(setting_out)
                tally = defaultdict(int)
                for *_, agree in dis:
                    tally[", ".join(agree) if agree else "none"] += 1
                print(f"\n[{setting}] {len(dis)} of {len(keys)} facts disagree"
                      + (f" ({n_left_out} left out: failed/missing in a run)"
                         if n_left_out else ""))
                setting_out["gold_agrees_with"] = dict(
                    sorted(tally.items(), key=lambda x: (-x[1], x[0])))
                for who, n in sorted(tally.items(), key=lambda x: (-x[1], x[0])):
                    print(f"   gold agrees with {who}: {n}")

                for i, ((doi, idx), labels, g, agree) in enumerate(dis):
                    fact = by_model[args.models[0]][(doi, idx)]["atomic_fact"]
                    setting_out["disagreements"].append({
                        "doi": doi, "fact_index": idx, "atomic_fact": fact, "gold": g,
                        "gold_agrees_with": agree,
                        "judgments": {
                            m: {k2: by_model[m][(doi, idx)].get(k2)
                                for k2 in ("decision", "reason", "excerpts")}
                            for m in args.models
                        },
                    })
                    if args.max_shown is not None and i >= args.max_shown:
                        continue
                    print(f"\n  {doi.split('/')[-1]} #{idx}: "
                          + textwrap.shorten(fact, 150, placeholder="…"))
                    width = max(len(m) for m in args.models)
                    for m in sorted(args.models, key=order.get):
                        mark = "  <- gold" if m in agree else ""
                        print(f"    {m:<{width}}  {labels[m]}{mark}")
                    print(f"    {'gold':<{width}}  {g}")
                    if args.show_reasons:
                        for m in args.models:
                            reason = by_model[m][(doi, idx)].get("reason") or ""
                            print(textwrap.fill(f"{m}: {reason}", 110,
                                                initial_indent="      ",
                                                subsequent_indent="        "))
                if args.max_shown is not None and len(dis) > args.max_shown:
                    print(f"\n  … {len(dis) - args.max_shown} more in the JSON")

    if not settings_out:
        print("\nNo setting where every model has a run; nothing written.")
        return
    out = args.out or task.tables_dir / "model_disagreements.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "task": task.name, "prompts": args.prompts, "models": args.models,
        "labels": "as given" if args.three_way else "binarized (CONTRADICTED -> NOT SUPPORTED)",
        "json_schema_runs": not args.no_json_schema, "rep": args.rep,
        "settings": settings_out,
    }
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    n = sum(s["n_disagree"] for s in settings_out)
    print(f"\nWrote {n} disagreements across {len(settings_out)} settings to {out}")


if __name__ == "__main__":
    main()
