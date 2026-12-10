#!/usr/bin/env python3
"""
Do the judges' mislabels come from facts the physicians agreed on, or from tie-broken ones?

Splits every judgment by the gold fact's `agreement` in data/<task>/<task>_gold.csv (True = annotators
A and B agreed; False = they disagreed and C broke the tie) and reports, per model, the
mislabel rate in each group. Labels are binarized as in score_oneway_fact_support.py
(CONTRADICTED -> NOT SUPPORTED). Only complete runs (every gold fact judged, no errors) count.

    python epistemic_lag/validate/gold_standard/code/mislabel_by_agreement.py
    python epistemic_lag/validate/gold_standard/code/mislabel_by_agreement.py --task recall --by-prompt

Writes mislabel_by_agreement.csv (per model) and, with --by-prompt,
mislabel_by_agreement_by_prompt.csv (per model x prompt), to tables/<task>/.

Columns
-------
  n_runs                         complete runs pooled for this row
  agreed_n / tiebroken_n         judgments on agreed / tie-broken facts (facts x runs)
  agreed_err / tiebroken_err     mislabels among them
  agreed_err_rate / tiebroken_err_rate
  ratio                          tiebroken_err_rate / agreed_err_rate
  share_err_tiebroken            fraction of all mislabels that are on tie-broken facts
  share_facts_tiebroken          fraction of gold facts that are tie-broken (the expected share
                                 if errors were unrelated to agreement)
  *_false_ns / *_false_s         mislabels split into gold SUPPORTED judged NOT SUPPORTED
                                 (false_ns) and gold NOT SUPPORTED judged SUPPORTED (false_s)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasks  # noqa: E402
from score_oneway_fact_support import scored_gold  # noqa: E402

HERE = Path(__file__).resolve().parent
SUPPORTED = "SUPPORTED"


def binarize(label: str | None) -> str | None:
    if label is None:
        return None
    return SUPPORTED if label.strip().upper() == SUPPORTED else "NOT SUPPORTED"


def load_gold(path: Path) -> dict[tuple[str, int], tuple[str, bool]]:
    with path.open(encoding="utf-8") as f:
        return {
            (r["reference_doi"], int(r["fact_index"])): (
                binarize(r["annotator_verdict"]),
                r["agreement"].strip().lower() == "true",
            )
            for r in csv.DictReader(f)
        }


def pct(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    tasks.add_task_arg(p)
    p.add_argument("--runs-dir", type=Path, default=None, help="Default: runs/<task>/.")
    p.add_argument("--gold-csv", type=Path, default=None,
                   help="Default: data/<task>/<task>_gold.csv.")
    p.add_argument("--out-dir", type=Path, default=None, help="Default: tables/<task>/.")
    p.add_argument("--by-prompt", action="store_true", help="Also split rows by prompt.")
    args = p.parse_args()
    task = tasks.get(args.task)
    args.runs_dir = args.runs_dir or task.runs_dir
    args.gold_csv = args.gold_csv or task.gold_csv
    args.out_dir = args.out_dir or task.tables_dir
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gold = load_gold(args.gold_csv)
    n_tiebroken_facts = sum(not agreed for _, agreed in gold.values())

    # key -> counters; key is (model,) or (model, prompt)
    stats: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    skipped = []
    for path in sorted(args.runs_dir.glob("*_results.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        run = data["run"]
        judged = {
            (doi, f["fact_index"]): binarize(f.get("decision"))
            for doi, entry in data["results"].items()
            for f in entry["facts"]
            if f.get("status") == "ok"
        }
        run_gold = scored_gold(gold, run["prompt"], task.name)
        if any(judged.get(k) is None for k in run_gold):
            skipped.append(path.name)
            continue
        keys = [(run["judge_model"],)]
        if args.by_prompt:
            keys.append((run["judge_model"], run["prompt"]))
        for key in keys:
            s = stats[key]
            s["n_runs"] += 1
            for k, (g, agreed) in run_gold.items():
                grp = "agreed" if agreed else "tiebroken"
                s[f"{grp}_n"] += 1
                j = judged[k]
                if j != g:
                    s[f"{grp}_err"] += 1
                    s[f"{grp}_{'false_ns' if g == SUPPORTED else 'false_s'}"] += 1

    def rows(level: int) -> list[dict]:
        out = []
        for key in sorted(k for k in stats if len(k) == level):
            s = stats[key]
            a_rate = pct(s["agreed_err"], s["agreed_n"])
            t_rate = pct(s["tiebroken_err"], s["tiebroken_n"])
            row = {"model": key[0]}
            if level == 2:
                row["prompt"] = key[1]
            row.update(
                n_runs=s["n_runs"],
                agreed_n=s["agreed_n"], agreed_err=s["agreed_err"], agreed_err_rate=a_rate,
                tiebroken_n=s["tiebroken_n"], tiebroken_err=s["tiebroken_err"],
                tiebroken_err_rate=t_rate,
                ratio=round(t_rate / a_rate, 2) if a_rate else None,
                share_err_tiebroken=pct(s["tiebroken_err"], s["agreed_err"] + s["tiebroken_err"]),
                share_facts_tiebroken=pct(n_tiebroken_facts, len(gold)),
                agreed_false_ns=s["agreed_false_ns"], agreed_false_s=s["agreed_false_s"],
                tiebroken_false_ns=s["tiebroken_false_ns"],
                tiebroken_false_s=s["tiebroken_false_s"],
            )
            out.append(row)
        return out

    def write(path: Path, data: list[dict]) -> None:
        if not data:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
        print(f"Wrote {path}")

    def show(data: list[dict]) -> None:
        name_w = max(len(" / ".join(filter(None, (r["model"], r.get("prompt"))))) for r in data)
        print(f"{'':<{name_w}}  runs  {'agreed err':>16}  {'tie-broken err':>16}  ratio  "
              f"share of errors on tie-broken (expected {data[0]['share_facts_tiebroken']:.0%})")
        for r in data:
            name = " / ".join(filter(None, (r["model"], r.get("prompt"))))
            print(f"{name:<{name_w}}  {r['n_runs']:>4}  "
                  f"{r['agreed_err']:>5}/{r['agreed_n']:<5} {r['agreed_err_rate']:>5.0%}  "
                  f"{r['tiebroken_err']:>5}/{r['tiebroken_n']:<5} {r['tiebroken_err_rate']:>5.0%}  "
                  f"{r['ratio'] if r['ratio'] is not None else '-':>5}  "
                  f"{r['share_err_tiebroken']:.0%}")

    by_model = rows(1)
    if not by_model:
        raise SystemExit(f"No complete runs in {args.runs_dir}")
    print(f"Gold: {len(gold)} facts, {len(gold) - n_tiebroken_facts} agreed, "
          f"{n_tiebroken_facts} tie-broken\n")
    show(by_model)
    write(args.out_dir / "mislabel_by_agreement.csv", by_model)
    if args.by_prompt:
        print()
        by_prompt = rows(2)
        show(by_prompt)
        write(args.out_dir / "mislabel_by_agreement_by_prompt.csv", by_prompt)
    if skipped:
        print(f"\nSkipped {len(skipped)} incomplete run(s): " + ", ".join(skipped))


if __name__ == "__main__":
    main()
