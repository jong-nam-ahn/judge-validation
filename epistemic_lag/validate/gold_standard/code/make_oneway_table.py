#!/usr/bin/env python3
"""
Results table for the one-way fact-support grid: Model x Prompt x Reasoning ->
macro Precision / Recall / F1 and Accuracy against the doctors' precision or recall labels.

Reads tables/<task>/oneway_fact_support_scores.csv (run score_oneway_fact_support.py first) and
writes, to tables/<task>/:
    oneway_fact_support_table.tex   booktabs table for the paper (needs \\usepackage{booktabs,
                                    multirow} in the preamble)
    oneway_fact_support_table.png   the same table drawn with matplotlib, for a quick look
and prints a plain-text version.

Layout follows the SciConBench judge table: one block per model, a section row per prompt,
one row per reasoning level. Where explicit-temperature runs exist (only reasoning None accepts
temperature), that level gets one row per temperature (T=0, 0.2, ...). The T=1 row is the
explicit _temp1 run where one exists (older runs), else the default-temperature run, since T=1
is GPT's API default. With repeated runs (--reps in run_oneway_grid.py) each cell is mean +/- SD over reps.
Every row tied for a model's highest F1 (macro F1 by default) is bold.

Labels are binarized (CONTRADICTED counts as NOT SUPPORTED). Precision, recall and F1 are
macro-averaged over the two classes SUPPORTED and NOT SUPPORTED (the binary analogue of the
SciConBench three-way table); accuracy is binary agreement. The SUPPORTED-positive precision /
recall / f1 are still in the scores CSV.

    python epistemic_lag/validate/gold_standard/code/make_oneway_table.py --task recall
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tasks  # noqa: E402

MODELS = ["gpt-6-luna", "gpt-5.6-terra", "gpt-5.4-mini", "claude-haiku-5-5", "claude-sonnet-5-5"]
PROMPTS = ["precision_sciconbench_fewshot",
           "precision_sciconbench_binary_fewshot",
           "precision_gradepico_fewshot"]
# Default prompts shown per task (PROMPTS above is the precision default).
TASK_PROMPTS = {
    "precision": PROMPTS,
    "recall": ["recall_sciconbench_fewshot",
               "recall_gradepico_fewshot",
               "recall_gradepico_implicit_fewshot"],
}
EFFORTS = ["none", "low", "medium", "high"]
METRICS = [("macro_precision", "Macro P"), ("macro_recall", "Macro R"),
           ("macro_f1", "Macro F1"), ("agreement", "Accuracy")]
# --metrics supported: SUPPORTED as the positive class (the scores CSV's precision / recall / f1).
SUPPORTED_METRICS = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
                     ("agreement", "Accuracy")]

# Section-row label per prompt; rename here for the paper.
PROMPT_LABELS = {
    "precision_sciconbench": "SciConBench precision, 3 labels (zero-shot)",
    "precision_sciconbench_fewshot":
        "SciConBench precision (few-shot), original",
    "precision_sciconbench_binary_fewshot":
        "SciConBench precision (few-shot), binary",
    "precision_gradepico_fewshot": "GRADE + PICO prompt (few-shot)",
    # recall
    "recall_sciconbench": "SciConBench recall (zero-shot)",
    "recall_sciconbench_fewshot": "SciConBench recall (few-shot)",
    "recall_gradepico": "GRADE + PICO recall prompt (zero-shot)",
    "recall_gradepico_fewshot": "GRADE + PICO recall prompt (few-shot)",
    "recall_gradepico_implicit": "GRADE + PICO recall prompt, implicit (zero-shot)",
    "recall_gradepico_implicit_fewshot": "GRADE + PICO recall prompt, implicit (few-shot)",
}
# Runs with free-text output (--no-json-schema) are keyed "<prompt>_noschema". They are shown only
# when asked for: --include-noschema, or "<prompt>_noschema" named in --prompts.
NOSCHEMA = "_noschema"
PROMPT_LABELS.update({k + NOSCHEMA: v + ", no JSON schema" for k, v in list(PROMPT_LABELS.items())})
EFFORT_LABELS = {"none": "None", "low": "Low", "medium": "Medium", "high": "High"}


DEFAULT_CAPTION = (
    r"Agreement of LLM judges with physician precision annotations "
    r"(SciConBench; CONTRADICTED counted as NOT SUPPORTED). Precision, recall and F1 are "
    r"macro-averaged over SUPPORTED and NOT SUPPORTED; accuracy is binary agreement. "
    r"Reasoning \emph{None}: OpenAI effort \texttt{none}; Claude with thinking off. "
    r"Configurations with each model's highest macro F1 in bold."
)


def row_label(row) -> str:
    return row.get("label") or EFFORT_LABELS[row["effort"]]


def load_cells(path: Path) -> dict[tuple, dict[str, list[float]]]:
    """(model, prompt, effort, temperature) -> metric -> values over reps.

    temperature is None for runs that sent none (the API default, 1.0 for GPT)."""
    cells: dict = defaultdict(lambda: defaultdict(list))
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            temp = float(r["temperature"]) if r.get("temperature") else None
            prompt = r["prompt"] + (NOSCHEMA if r.get("json_schema") == "False" else "")
            key = (r["judge_model"], prompt, r["reasoning_effort"], temp)
            for m, _ in METRICS + SUPPORTED_METRICS[:3]:
                if r.get(m) not in (None, ""):
                    cells[key][m].append(float(r[m]))
    return cells


def summarize(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else None)


def fmt(mean: float | None, sd: float | None) -> str:
    if mean is None:
        return "–"
    return f"{mean:.3f}" + (f" ± {sd:.3f}" if sd is not None else "")


def build_rows(cells, models, prompts, efforts, include_noschema: bool = False,
               metrics=None, f1_key: str = "macro_f1", best_by: str = "f1"):
    """Blocks of rows per model, with block["best"] = the set of row keys to bold:
    best_by="f1": the single best row (highest f1_key, then accuracy);
    best_by="f1_ties": every row tied for the model's highest f1_key;
    best_by="accuracy": every row tied for the model's highest accuracy."""
    metrics = metrics or METRICS
    if include_noschema:
        prompts = [x for p in prompts for x in (p, p + NOSCHEMA)]
    blocks = []
    for model in models:
        sections = []
        best_key, best_score = None, None
        acc_by_key, f1_by_key = {}, {}
        for prompt in prompts:  # sections without data are dropped
            rows = []
            for effort in efforts:
                # One row per explicit temperature where such runs scored (only reasoning none
                # accepts temperature); otherwise one row for the default-temperature run.
                temps = sorted({k[3] for k, v in cells.items()
                                if k[:3] == (model, prompt, effort) and k[3] is not None
                                and v.get(f1_key)})
                # The default run is T=1 (GPT's API default); show it as the T=1 row unless an
                # older explicit _temp1 run already fills that row.
                if (temps and 1.0 not in temps
                        and cells.get((model, prompt, effort, None), {}).get(f1_key)):
                    temps.append(None)
                for temp in temps or [None]:
                    key = (model, prompt, effort, temp)
                    stats = {m: summarize(cells.get(key, {}).get(m, [])) for m, _ in metrics}
                    f1, acc = stats[f1_key][0], stats["agreement"][0]
                    if f1 is not None:
                        f1_by_key[key] = f1
                        if acc is not None:
                            acc_by_key[key] = acc
                        score = (f1, acc or 0)
                        if best_score is None or score > best_score:
                            best_key, best_score = key, score
                    label = EFFORT_LABELS[effort]
                    if temp is not None:
                        label += f", T={temp:g}"
                    elif temps:  # the default run standing in for T=1
                        label += ", T=1"
                    rows.append({"key": key, "effort": effort, "label": label, "stats": stats})
            if any(r["stats"][f1_key][0] is not None for r in rows):  # skip prompts not run
                sections.append({"prompt": prompt, "rows": rows})
        if any(r["stats"][f1_key][0] is not None for s in sections for r in s["rows"]):
            tie_scores = {"accuracy": acc_by_key, "f1_ties": f1_by_key}.get(best_by)
            if tie_scores:
                top = max(tie_scores.values())
                best = {k for k, v in tie_scores.items() if abs(v - top) < 1e-9}
            else:
                best = {best_key}
            blocks.append({"model": model, "sections": sections, "best": best})
    return blocks


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_")


def write_tex(blocks, path: Path, metrics=None, caption: str = DEFAULT_CAPTION,
              label: str = "tab:oneway-judge") -> None:
    metrics = metrics or METRICS
    n_cols = 2 + len(metrics)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{ll" + "c" * len(metrics) + "}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Reasoning} & "
        + " & ".join(rf"\textbf{{{lab}}}" for _, lab in metrics) + r" \\",
        r"\midrule",
    ]
    for bi, block in enumerate(blocks):
        n_rows = sum(len(s["rows"]) + 1 for s in block["sections"])
        first = True
        for section in block["sections"]:
            model_cell = (
                rf"\multirow{{{n_rows}}}{{*}}{{\texttt{{{tex_escape(block['model'])}}}}}"
                if first else ""
            )
            first = False
            sec = tex_escape(PROMPT_LABELS.get(section["prompt"], section["prompt"]))
            lines.append(
                f"{model_cell} & \\multicolumn{{{n_cols - 1}}}{{c}}{{\\textit{{{sec}}}}} \\\\"
            )
            for row in section["rows"]:
                bold = row["key"] in (block["best"] or ())
                vals = []
                for m, _ in metrics:
                    v = fmt(*row["stats"][m]).replace("±", r"$\pm$")
                    vals.append(rf"\textbf{{{v}}}" if bold and v != "–" else v)
                lines.append(f" & {row_label(row)} & " + " & ".join(vals) + r" \\")
        lines.append(r"\bottomrule" if bi == len(blocks) - 1 else r"\midrule")
    lines += [
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_png(blocks, path: Path, metrics=None, wide: bool = False) -> None:
    metrics = metrics or METRICS
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Row list: ("header",) / ("section", model_or_None, label) / ("data", row, bold)
    items: list[tuple] = []
    model_spans = []  # (model, first item index, last item index)
    for block in blocks:
        start = len(items)
        for section in block["sections"]:
            items.append(("section", PROMPT_LABELS.get(section["prompt"], section["prompt"])))
            for row in section["rows"]:
                items.append(("data", row, row["key"] in (block["best"] or ())))
        model_spans.append((block["model"], start, len(items) - 1))

    plt.rcParams["font.size"] = 10
    # "mean ± SD" cells need about twice the width of a bare mean.
    has_sd = any(
        row["stats"][m][1] is not None
        for b in blocks for s in b["sections"] for row in s["rows"] for m, _ in metrics
    ) or wide
    row_h = 0.24
    n = len(items) + 1  # + header
    fig_h = row_h * (n + 1)
    fig, ax = plt.subplots(figsize=(11.5 if has_sd else 8, fig_h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, n + 0.6)
    ax.axis("off")
    if has_sd:
        xs = {"model": 0.09, "reasoning": 0.25}
        metric_x = [0.39 + i * 0.175 for i in range(len(metrics))]
    else:
        xs = {"model": 0.13, "reasoning": 0.36}
        metric_x = [0.52 + i * 0.13 for i in range(len(metrics))]

    def y(i: int) -> float:  # i = 0 is the header
        return n - i

    def rule(yy: float, lw: float, x0: float = 0.0, x1: float = 1.0) -> None:
        ax.plot([x0, x1], [yy, yy], color="black", lw=lw, solid_capstyle="butt")

    rule(y(0) + 0.5, 1.4)
    ax.text(xs["model"], y(0), "Model", ha="center", va="center", weight="bold")
    ax.text(xs["reasoning"], y(0), "Reasoning", ha="center", va="center", weight="bold")
    for x, (_, lab) in zip(metric_x, metrics):
        ax.text(x, y(0), lab, ha="center", va="center", weight="bold")
    rule(y(0) - 0.5, 0.8)

    for k, item in enumerate(items, start=1):
        if item[0] == "section":
            ax.text((xs["reasoning"] + metric_x[-1]) / 2 + 0.03, y(k), item[1],
                    ha="center", va="center", style="italic")
        else:
            row, bold = item[1], item[2]
            ax.text(xs["reasoning"], y(k), row_label(row), ha="center", va="center")
            for x, (m, _) in zip(metric_x, metrics):
                ax.text(x, y(k), fmt(*row["stats"][m]), ha="center", va="center",
                        weight="bold" if bold else "normal")

    for bi, (model, first, last) in enumerate(model_spans):
        ax.text(xs["model"], (y(first + 1) + y(last + 1)) / 2, model, ha="center",
                va="center", family="monospace")
        rule(y(last + 1) - 0.5, 1.4 if bi == len(model_spans) - 1 else 0.8)

    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def print_text(blocks, metrics=None,
               footer: str = "* best configuration per model (macro F1, then accuracy)") -> None:
    metrics = metrics or METRICS
    head = f"{'Model':<20} {'Reasoning':<10} " + " ".join(f"{l:>15}" for _, l in metrics)
    print(head)
    print("-" * len(head))
    for block in blocks:
        for section in block["sections"]:
            print(f"{block['model']:<20} [{PROMPT_LABELS.get(section['prompt'], section['prompt'])}]")
            for row in section["rows"]:
                star = "*" if row["key"] in (block["best"] or ()) else " "
                print(f"{'':<19}{star} {row_label(row):<10} "
                      + " ".join(f"{fmt(*row['stats'][m]):>15}" for m, _ in metrics))
        print()
    if footer:
        print(footer)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    tasks.add_task_arg(p)
    p.add_argument("--scores", type=Path, default=None,
                   help="Default: tables/<task>/oneway_fact_support_scores.csv.")
    p.add_argument("--out-dir", type=Path, default=None, help="Default: tables/<task>/.")
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--prompts", nargs="+", default=None,
                   help="Default: TASK_PROMPTS[<task>].")
    p.add_argument("--include-noschema", action="store_true",
                   help="Also show each prompt's free-text (--no-json-schema) runs as a section under "
                        "it. Without this, those runs appear only if named explicitly in --prompts "
                        "as <prompt>_noschema.")
    p.add_argument("--efforts", nargs="+", default=EFFORTS)
    p.add_argument("--metrics", choices=["macro", "supported"], default="macro",
                   help="macro (default): precision / recall / F1 averaged over SUPPORTED and NOT "
                        "SUPPORTED. supported: SUPPORTED as the positive class. Files get a "
                        "_supported suffix.")
    args = p.parse_args()
    task = tasks.get(args.task)
    args.scores = args.scores or task.tables_dir / "oneway_fact_support_scores.csv"
    args.out_dir = args.out_dir or task.tables_dir
    args.prompts = args.prompts or TASK_PROMPTS[task.name]
    base_caption = DEFAULT_CAPTION.replace("physician precision annotations",
                                           f"physician {task.name} annotations")
    if task.name == "recall":
        base_caption = base_caption.replace(" (SciConBench; CONTRADICTED counted as NOT SUPPORTED)",
                                            " (SciConBench)")

    if args.metrics == "supported":
        metrics, f1_key, suffix = SUPPORTED_METRICS, "f1", "_supported"
        caption = base_caption.replace(
            "Precision, recall and F1 are "
            r"macro-averaged over SUPPORTED and NOT SUPPORTED",
            "Precision, recall and F1 treat SUPPORTED as the positive class"
        ).replace("highest macro F1 in bold", "highest F1 in bold")
        footer = "* highest F1 per model (all ties marked)"
    else:
        metrics, f1_key, suffix = METRICS, "macro_f1", ""
        caption = base_caption
        footer = "* highest macro F1 per model (all ties marked)"

    cells = load_cells(args.scores)
    blocks = build_rows(cells, args.models, args.prompts, args.efforts, args.include_noschema,
                        metrics, f1_key, best_by="f1_ties")
    if not blocks:
        raise SystemExit(f"No scored runs for these models in {args.scores}")
    print_text(blocks, metrics, footer=footer)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tex_path = args.out_dir / f"oneway_fact_support_table{suffix}.tex"
    png_path = args.out_dir / f"oneway_fact_support_table{suffix}.png"
    write_tex(blocks, tex_path, metrics, caption=caption)
    write_png(blocks, png_path, metrics)
    print(f"\nWrote {tex_path}\nWrote {png_path}")


if __name__ == "__main__":
    main()
