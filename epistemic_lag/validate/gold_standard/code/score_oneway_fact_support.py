#!/usr/bin/env python3
"""
Score every oneway_fact_support run against the doctors' precision or recall labels.

Reads runs/<task>/*_results.json and data/<task>/<task>_gold.csv (--task, default precision).
The precision doctors use three labels (recall gold is already binary); most judge prompts
output two. For the binary metrics both the
gold label and the judge's label are binarized: SUPPORTED stays SUPPORTED; NOT SUPPORTED and
CONTRADICTED become NOT SUPPORTED. Three-label prompts (e.g. precision_sciconbench)
also get the *_3way metrics, which compare the labels unchanged.

Few-shot prompts whose worked examples are gold facts are scored without those facts
(tasks.TASKS[<task>].excluded_facts); n_gold shows how many facts each run is scored on.

Writes, to tables/<task>/:
  oneway_fact_support_scores.csv   - one row per run (prompt, model, effort, rep):
      n_gold, n_ok, n_error       facts in the gold set / judged / failed (failed facts are
                                  left out of every rate below)
      agreement                   share of judged facts where judge == binarized gold
      agreement_ab_agreed         ... on facts where annotators A and B agreed
      agreement_tiebroken         ... on facts annotator C had to settle
      kappa                       Cohen's kappa, judge vs binarized gold
      precision, recall, f1       SUPPORTED as the positive class (recall == supported_recall)
      supported_recall            gold SUPPORTED facts the judge called SUPPORTED
      not_supported_recall        gold NOT SUPPORTED/CONTRADICTED facts the judge rejected
      contradicted_caught         gold CONTRADICTED facts the judge rejected
      accuracy_3way               three-label runs only: share where judge == gold exactly
      macro_f1_3way               ... F1 averaged over SUPPORTED, NOT SUPPORTED, CONTRADICTED
      contradicted_recall_3way    ... gold CONTRADICTED facts the judge called CONTRADICTED
      contradicted_precision_3way ... judge CONTRADICTED calls that are gold CONTRADICTED
      n_judged_contradicted       ... how many facts the judge called CONTRADICTED
      mean_input_tokens, mean_output_tokens   per judged fact (output includes reasoning)
  oneway_fact_support_by_fact.csv  - one row per gold fact, one column per run, for reading
                                     the disagreements.

    python epistemic_lag/validate/gold_standard/code/score_oneway_fact_support.py --task recall
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tasks  # noqa: E402

EFFORT_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3}
SUPPORTED, NOT_SUPPORTED, CONTRADICTED = "SUPPORTED", "NOT SUPPORTED", "CONTRADICTED"
THREE_LABELS = (SUPPORTED, NOT_SUPPORTED, CONTRADICTED)


def binarize(label: str) -> str:
    return SUPPORTED if label == SUPPORTED else NOT_SUPPORTED


# Gold facts used as worked examples in a prompt are left out when scoring that prompt (they
# would leak the answer). They are listed per task in tasks.py.


def scored_gold(gold: dict, prompt: str, task: str = tasks.DEFAULT_TASK) -> dict:
    """The gold facts a run with this prompt is scored on."""
    excluded = tasks.get(task).excluded_facts.get(prompt, set())
    return {k: v for k, v in gold.items() if k not in excluded}


def three_way(pairs: list[tuple[str, str]]) -> dict[str, float | int | None]:
    """Unbinarized metrics; pairs are (judge, gold)."""
    def f1(label: str) -> float:
        tp = sum(j == label and g == label for j, g in pairs)
        fp = sum(j == label and g != label for j, g in pairs)
        fn = sum(j != label and g == label for j, g in pairs)
        return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0

    n_gold_c = sum(g == CONTRADICTED for _, g in pairs)
    n_judge_c = sum(j == CONTRADICTED for j, _ in pairs)
    tp_c = sum(j == CONTRADICTED and g == CONTRADICTED for j, g in pairs)
    return {
        "accuracy_3way": rate(sum(j == g for j, g in pairs), len(pairs)),
        "macro_f1_3way": round(sum(f1(l) for l in THREE_LABELS) / 3, 4) if pairs else None,
        "contradicted_recall_3way": rate(tp_c, n_gold_c),
        "contradicted_precision_3way": rate(tp_c, n_judge_c),
        "n_judged_contradicted": n_judge_c,
    }


NO_THREE_WAY = dict.fromkeys(
    ["accuracy_3way", "macro_f1_3way", "contradicted_recall_3way",
     "contradicted_precision_3way", "n_judged_contradicted"]
)


def rate(hits: int, n: int) -> float | None:
    return round(hits / n, 4) if n else None


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pe = sum(
        (sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n)
        for c in (SUPPORTED, NOT_SUPPORTED)
    )
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def macro_prf(pairs: list[tuple[str, str]]) -> dict[str, float | None]:
    """Binary macro precision / recall / F1: each computed for SUPPORTED and for NOT SUPPORTED
    (0 when undefined, as sklearn's zero_division=0), then averaged. pairs are (judge, gold),
    already binarized."""
    if not pairs:
        return {"macro_precision": None, "macro_recall": None, "macro_f1": None}
    ps, rs, fs = [], [], []
    for c in (SUPPORTED, NOT_SUPPORTED):
        tp = sum(j == c and g == c for j, g in pairs)
        fp = sum(j == c and g != c for j, g in pairs)
        fn = sum(j != c and g == c for j, g in pairs)
        ps.append(tp / (tp + fp) if tp + fp else 0.0)
        rs.append(tp / (tp + fn) if tp + fn else 0.0)
        fs.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return {"macro_precision": round(sum(ps) / 2, 4), "macro_recall": round(sum(rs) / 2, 4),
            "macro_f1": round(sum(fs) / 2, 4)}


def prf(pairs: list[tuple[str, str]]) -> dict[str, float | None]:
    """Precision / recall / F1 with SUPPORTED as the positive class; pairs are (judge, gold)."""
    tp = sum(j == SUPPORTED and g == SUPPORTED for j, g in pairs)
    fp = sum(j == SUPPORTED and g != SUPPORTED for j, g in pairs)
    fn = sum(j != SUPPORTED and g == SUPPORTED for j, g in pairs)
    p, r = rate(tp, tp + fp), rate(tp, tp + fn)
    f1 = round(2 * p * r / (p + r), 4) if p is not None and r is not None and p + r else None
    return {"precision": p, "recall": r, "f1": f1}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    tasks.add_task_arg(p)
    p.add_argument("--runs-dir", type=Path, default=None, help="Default: runs/<task>/.")
    p.add_argument("--gold-csv", type=Path, default=None,
                   help="Default: data/<task>/<task>_gold.csv.")
    p.add_argument("--out-dir", type=Path, default=None, help="Default: tables/<task>/.")
    args = p.parse_args()
    task = tasks.get(args.task)
    args.runs_dir = args.runs_dir or task.runs_dir
    args.gold_csv = args.gold_csv or task.gold_csv
    args.out_dir = args.out_dir or task.tables_dir
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with args.gold_csv.open(newline="", encoding="utf-8") as f:
        gold = {
            (r["reference_doi"], int(r["fact_index"])): {
                "verdict": r["annotator_verdict"],
                "agreed": r["agreement"] == "True",
            }
            for r in csv.DictReader(f)
        }

    runs = []
    for path in sorted(args.runs_dir.glob("*_results.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        decisions = {
            (doi, fact["fact_index"]): fact
            for doi, entry in data["results"].items()
            for fact in entry["facts"]
        }
        runs.append((path.name.removesuffix("_results.json"), data["run"], decisions))
    if not runs:
        raise SystemExit(f"No *_results.json in {args.runs_dir}")
    runs.sort(key=lambda r: (r[1]["prompt"], r[1]["judge_model"],
                             EFFORT_ORDER.get(r[1]["reasoning_effort"], 9),
                             -1 if r[1].get("temperature") is None else r[1]["temperature"],
                             not r[1].get("json_schema", True),
                             r[1].get("rep", 1)))

    score_rows = []
    for stem, run, decisions in runs:
        run_gold = scored_gold(gold, run["prompt"], task.name)
        ok = []  # (key, judge decision, gold record)
        n_error = 0
        for key, g in run_gold.items():
            d = decisions.get(key)
            if d and d.get("status") == "ok" and d.get("decision"):
                ok.append((key, d, g))
            else:
                n_error += 1  # failed, or missing from the run (e.g. --limit)

        def agree(subset):
            return rate(sum(binarize(d["decision"]) == binarize(g["verdict"])
                            for _, d, g in subset),
                        len(subset))

        def called(subset, label):
            return rate(sum(binarize(d["decision"]) == label for _, d, g in subset),
                        len(subset))

        score_rows.append({
            "run": stem,
            "prompt": run["prompt"],
            "judge_model": run["judge_model"],
            "reasoning_effort": run["reasoning_effort"],
            "rep": run.get("rep", 1),
            "temperature": run.get("temperature"),
            "json_schema": run.get("json_schema", True),
            "n_gold": len(run_gold),
            "n_ok": len(ok),
            "n_error": n_error,
            "agreement": agree(ok),
            "agreement_ab_agreed": agree([x for x in ok if x[2]["agreed"]]),
            "agreement_tiebroken": agree([x for x in ok if not x[2]["agreed"]]),
            "kappa": kappa([(binarize(d["decision"]), binarize(g["verdict"]))
                            for _, d, g in ok]),
            **prf([(binarize(d["decision"]), binarize(g["verdict"])) for _, d, g in ok]),
            **macro_prf([(binarize(d["decision"]), binarize(g["verdict"])) for _, d, g in ok]),
            "supported_recall": called(
                [x for x in ok if x[2]["verdict"] == SUPPORTED], SUPPORTED),
            "not_supported_recall": called(
                [x for x in ok if x[2]["verdict"] != SUPPORTED], NOT_SUPPORTED),
            "contradicted_caught": called(
                [x for x in ok if x[2]["verdict"] == "CONTRADICTED"], NOT_SUPPORTED),
            **(three_way([(d["decision"], g["verdict"]) for _, d, g in ok])
               if CONTRADICTED in (run.get("labels") or []) else NO_THREE_WAY),
            "mean_input_tokens": round(
                sum(d.get("input_tokens") or 0 for _, d, _ in ok) / len(ok)) if ok else None,
            "mean_output_tokens": round(
                sum(d.get("output_tokens") or 0 for _, d, _ in ok) / len(ok)) if ok else None,
        })

    scores_path = args.out_dir / "oneway_fact_support_scores.csv"
    with scores_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(score_rows[0]))
        w.writeheader()
        w.writerows(score_rows)

    by_fact_path = args.out_dir / "oneway_fact_support_by_fact.csv"
    with by_fact_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reference_doi", "fact_index", "annotator_verdict", "gold_binary",
                    "agreement", *(stem for stem, _, _ in runs)])
        for (doi, idx), g in sorted(gold.items()):
            w.writerow([doi, idx, g["verdict"], binarize(g["verdict"]), g["agreed"],
                        *((dec.get((doi, idx)) or {}).get("decision") or ""
                          for _, _, dec in runs)])

    cols = ["run", "n_ok", "n_error", "agreement", "kappa", "agreement_ab_agreed",
            "agreement_tiebroken", "mean_output_tokens"]
    width = max(len(r["run"]) for r in score_rows)
    print(f"{'run':<{width}}  " + "  ".join(f"{c:>10.10}" for c in cols[1:]))
    for r in score_rows:
        print(f"{r['run']:<{width}}  "
              + "  ".join(f"{'' if r[c] is None else r[c]!s:>10}" for c in cols[1:]))
    print(f"\nWrote {scores_path}\nWrote {by_fact_path}")


if __name__ == "__main__":
    main()
