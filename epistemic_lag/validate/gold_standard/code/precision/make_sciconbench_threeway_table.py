#!/usr/bin/env python3
"""
Three-way results table for the SciConBench three-label precision prompts, scored the way the
SciConBench paper does (Table S7): accuracy and macro-averaged precision / recall / F1 over the
three classes SUPPORTED, NOT SUPPORTED and CONTRADICTED, against the doctors' labels.

Unlike score_oneway_fact_support.py / make_oneway_table.py, nothing is binarized: CONTRADICTED is
its own class. Only prompts whose output has three labels are included
(precision_sciconbench and precision_sciconbench_fewshot). The few-shot
prompt is scored without its six example facts.

Reads runs/precision/*_results.json and writes, to tables/precision/:
    sciconbench_threeway_scores.csv   one row per run (model x prompt x effort x temperature x rep)
    sciconbench_threeway_table.tex    booktabs table (needs \\usepackage{booktabs,multirow})
    sciconbench_threeway_table.png    the same table drawn with matplotlib
and prints a plain-text version. Layout matches make_oneway_table.py: one block per model, a
section row per prompt, one row per reasoning level (reasoning None split by temperature where a
temperature sweep exists). Repeated runs are shown as mean +/- SD; the best row per model
(highest macro F1, then accuracy) is bold.

Metric definitions (sklearn's average="macro", zero_division=0):
    precision_c = TP_c / (TP_c + FP_c), recall_c = TP_c / (TP_c + FN_c),
    F1_c = 2 TP_c / (2 TP_c + FP_c + FN_c), each 0 when undefined;
    macro P / R / F1 = the mean over the three classes; accuracy = exact three-way agreement.
Facts whose judgment failed are left out of that run's scores (see n_error in the CSV).

    python epistemic_lag/validate/gold_standard/code/precision/make_sciconbench_threeway_table.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # code/: the shared modules
import make_oneway_table as mot  # noqa: E402
import tasks  # noqa: E402
from score_oneway_fact_support import EFFORT_ORDER, THREE_LABELS, scored_gold  # noqa: E402

TASK = tasks.get("precision")
THREE_LABEL_PROMPTS = ["precision_sciconbench", "precision_sciconbench_fewshot"]
# Column names reuse make_oneway_table's keys ("agreement" = accuracy) so its table code applies.
METRICS = [("macro_precision", "Macro P"), ("macro_recall", "Macro R"),
           ("macro_f1", "Macro F1"), ("agreement", "Accuracy")]
CAPTION = (
    r"Three-way agreement of LLM judges with physician precision annotations (SciConBench; "
    r"SUPPORTED / NOT SUPPORTED / CONTRADICTED). Precision, recall and F1 are macro-averaged "
    r"over the three classes; accuracy is exact three-way agreement. Few-shot rows exclude the "
    r"six example facts. Reasoning \emph{None}: OpenAI effort \texttt{none}, with sampling "
    r"temperature T where swept; Claude with thinking off. Best configuration per model in bold."
)


def macro_scores(pairs: list[tuple[str, str]]) -> dict[str, float | None]:
    """pairs are (judge, gold)."""
    if not pairs:
        return {"macro_precision": None, "macro_recall": None, "macro_f1": None,
                "agreement": None}
    ps, rs, fs = [], [], []
    for c in THREE_LABELS:
        tp = sum(j == c and g == c for j, g in pairs)
        fp = sum(j == c and g != c for j, g in pairs)
        fn = sum(j != c and g == c for j, g in pairs)
        ps.append(tp / (tp + fp) if tp + fp else 0.0)
        rs.append(tp / (tp + fn) if tp + fn else 0.0)
        fs.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return {
        "macro_precision": round(sum(ps) / 3, 4),
        "macro_recall": round(sum(rs) / 3, 4),
        "macro_f1": round(sum(fs) / 3, 4),
        "agreement": round(sum(j == g for j, g in pairs) / len(pairs), 4),
    }


def score_runs(runs_dir: Path, gold_csv: Path, prompts: list[str]) -> list[dict]:
    with gold_csv.open(newline="", encoding="utf-8") as f:
        gold = {(r["reference_doi"], int(r["fact_index"])): r["annotator_verdict"]
                for r in csv.DictReader(f)}
    rows = []
    for path in sorted(runs_dir.glob("*_results.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        run = data["run"]
        if run["prompt"] not in {p.removesuffix(mot.NOSCHEMA) for p in prompts}:
            continue
        decisions = {(doi, fact["fact_index"]): fact
                     for doi, entry in data["results"].items() for fact in entry["facts"]}
        pairs, n_error = [], 0
        for key, verdict in scored_gold(gold, run["prompt"], TASK.name).items():
            d = decisions.get(key)
            if d and d.get("status") == "ok" and d.get("decision"):
                pairs.append((d["decision"], verdict))
            else:
                n_error += 1
        rows.append({
            "run": path.name.removesuffix("_results.json"),
            "prompt": run["prompt"],
            "judge_model": run["judge_model"],
            "reasoning_effort": run["reasoning_effort"],
            "temperature": run.get("temperature"),
            "json_schema": run.get("json_schema", True),
            "rep": run.get("rep", 1),
            "n_gold": len(pairs) + n_error,
            "n_ok": len(pairs),
            "n_error": n_error,
            **macro_scores(pairs),
        })
    rows.sort(key=lambda r: (r["prompt"], r["judge_model"],
                             EFFORT_ORDER.get(r["reasoning_effort"], 9),
                             -1 if r["temperature"] is None else r["temperature"],
                             not r["json_schema"], r["rep"]))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--runs-dir", type=Path, default=TASK.runs_dir)
    p.add_argument("--gold-csv", type=Path, default=TASK.gold_csv)
    p.add_argument("--out-dir", type=Path, default=TASK.tables_dir)
    p.add_argument("--models", nargs="+", default=mot.MODELS)
    p.add_argument("--prompts", nargs="+", default=THREE_LABEL_PROMPTS)
    p.add_argument("--include-noschema", action="store_true",
                   help="Also show each prompt's free-text (--no-json-schema) runs as a section under "
                        "it. Without this, those runs appear only if named explicitly in --prompts "
                        "as <prompt>_noschema.")
    p.add_argument("--efforts", nargs="+", default=mot.EFFORTS)
    p.add_argument("--title", default="sciconbench_threeway_table",
                   help="File name (without extension) for the .png and .tex, e.g. "
                        "gpt-5.4-mini_precision -> gpt-5.4-mini_precision.png / .tex.")
    args = p.parse_args()

    rows = score_runs(args.runs_dir, args.gold_csv, args.prompts)
    if not rows:
        raise SystemExit(f"No runs of {args.prompts} in {args.runs_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "sciconbench_threeway_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: ("" if v is None else v) for k, v in r.items()} for r in rows)

    blocks = mot.build_rows(mot.load_cells(csv_path), args.models, args.prompts, args.efforts,
                            args.include_noschema)
    if not blocks:
        raise SystemExit("No scored runs for these models.")
    mot.print_text(blocks, METRICS,
                   footer="* best configuration per model (macro F1, then accuracy)")
    stem = args.title.removesuffix(".png").removesuffix(".tex")
    tex_path = args.out_dir / f"{stem}.tex"
    png_path = args.out_dir / f"{stem}.png"
    mot.write_tex(blocks, tex_path, METRICS, caption=CAPTION, label="tab:sciconbench-threeway")
    mot.write_png(blocks, png_path, METRICS)
    print(f"\nWrote {csv_path}\nWrote {tex_path}\nWrote {png_path}")


if __name__ == "__main__":
    main()
