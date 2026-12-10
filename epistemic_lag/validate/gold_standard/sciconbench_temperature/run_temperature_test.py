#!/usr/bin/env python3
"""Recall judge, gpt-5.4-mini at reasoning none: T=0.2 vs T=1.0, using SciConBench's own judge code.

Why: our recall table put T=0.2 first, while SciConBench recommends T=1.0 for recall. Released
SciConBench never sent the temperature for GPT-5 models (OpenAIResponsesJudge.complete() dropped
it), so its "T=0.2" and "T=1.0" were both the API default. The submodule fork
(jong-nam-ahn/SciConBench, sciconbench-track-fix-temperature) sends it. This script runs
SciConBench's make_recall_judge() unchanged except for the temperature (zero-shot prompt, its
system prompt, Responses API call, free-text parsing and repair retry, max_tokens 1024), so the
temperature is the only setting that differs between the runs.

For each temperature x rep it judges the 119 recall gold facts, then prints and saves a table
(metrics as in code/score_oneway_fact_support.py), with our own pipeline's recall_sciconbench
gpt-5.4-mini none runs from runs/recall/ alongside for comparison.

    S=epistemic_lag/validate/gold_standard/sciconbench_temperature/run_temperature_test.py
    python $S --dry-run                     # list the runs, no API calls
    python $S                               # T=0.2 and T=1.0, 3 reps each
    python $S --reps 5
    python $S --temperatures 0.2 1 released # 'released' = no temperature sent (as released SciConBench)
    python $S --score-only                  # table from existing runs only

Runs resume: facts already judged without error are skipped, failed ones are retried.
Outputs (this folder): runs/scb_recall_<model>_<T>_r<rep>.jsonl (git-ignored, like all runs/),
tables/temperature_scores.csv. Needs OPENAI_API_KEY (and OPENAI_BASE_URL) in the repo's .env.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
GS = HERE.parent  # gold_standard/
sys.path.insert(0, str(GS / "code"))
import score_oneway_fact_support as sc  # noqa: E402  (same metric definitions as our table)
import tasks  # noqa: E402

TASK = tasks.get("recall")
RUNS = HERE / "runs"
TABLES = HERE / "tables"
# Our own pipeline's runs with SciConBench's recall prompt, shown for comparison.
OURS = {
    "ours T=1 (API default)": TASK.runs_dir / "recall_sciconbench_gpt-5.4-mini_none_results.json",
    "ours T=0.2": TASK.runs_dir / "recall_sciconbench_gpt-5.4-mini_none_temp0.2_results.json",
}
METRICS = ["agreement", "kappa", "macro_f1", "macro_precision", "macro_recall",
           "supported_recall", "not_supported_recall"]


def parse_temp(s: str) -> float | str:
    return "released" if s.lower() == "released" else float(s)


def tag(temp: float | str) -> str:
    return "released" if temp == "released" else f"T{temp:g}"


def run_path(model: str, temp: float | str, rep: int) -> Path:
    return RUNS / f"scb_recall_{model}_{tag(temp)}_r{rep}.jsonl"


# --- gold -------------------------------------------------------------------------------------

def load_gold() -> tuple[dict, list[dict]]:
    """gold: (doi, fact_index) -> {verdict, agreed}; items: what each judge call needs."""
    data = json.loads(TASK.gold_json.read_text(encoding="utf-8"))
    gold, items = {}, []
    with TASK.gold_csv.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["reference_doi"], int(r["fact_index"]))
            gold[key] = {"verdict": r["annotator_verdict"], "agreed": r["agreement"] == "True"}
            rec = data[key[0]]
            items.append({"doi": key[0], "fact_index": key[1],
                          "fact": rec[TASK.facts_field][key[1]],
                          "text": rec[TASK.source_field]})
    return gold, items


# --- judging ----------------------------------------------------------------------------------

def check_fixed_sciconbench() -> None:
    """Refuse a real-temperature run on released SciConBench, where it would silently be T=1."""
    from sciconharness.mcp_client.llm_providers.openai_provider import OpenAIProvider
    if "temperature" not in inspect.signature(OpenAIProvider.call_llm).parameters:
        import sciconharness
        raise SystemExit(
            f"SciConBench at {Path(sciconharness.__file__).parent.parent} drops the temperature. "
            "Install the fixed one: git submodule update --init external/SciConBench && "
            "pip install --no-deps -e external/SciConBench")


def make_analyzer(model: str, temp: float | str):
    from data_labeling import make_recall_judge

    analyzer = make_recall_judge(model=model)
    if temp == "released":
        analyzer._temperature = None  # None = not sent: the request released SciConBench makes
        analyzer._max_tokens = None
    else:
        analyzer._temperature = float(temp)  # the knob make_precision_judge sets to 0.2
    return analyzer


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    latest = {}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        latest[(r["doi"], r["fact_index"])] = r
    return {k for k, r in latest.items() if r["status"] == "ok"}


def judge_run(model: str, temp: float | str, rep: int, items: list[dict], workers: int) -> None:
    path = run_path(model, temp, rep)
    done = done_keys(path)
    todo = [it for it in items if (it["doi"], it["fact_index"]) not in done]
    if not todo:
        return
    analyzer = make_analyzer(model, temp)

    def one(it: dict) -> dict:
        r = analyzer.check_fact_support(it["text"], it["fact"])
        # check_fact_support returns 'excerpts' only for a parsed, valid answer; on any failure
        # it returns support=False with the error in 'justification' instead.
        ok = "excerpts" in r
        return {"doi": it["doi"], "fact_index": it["fact_index"], "model": model,
                "temperature": None if temp == "released" else temp, "rep": rep,
                "status": "ok" if ok else "error",
                "decision": ("SUPPORTED" if r.get("support") else "NOT SUPPORTED") if ok else None,
                "justification": r.get("justification"), "excerpts": r.get("excerpts"),
                "token_usage": r.get("token_usage")}

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        for row in tqdm(ex.map(one, todo), total=len(todo), desc=path.stem, unit="fact"):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


# --- scoring ----------------------------------------------------------------------------------

def load_scb_run(path: Path) -> dict:
    """(doi, fact_index) -> decision or None (failed), latest row per fact."""
    out = {}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        out[(r["doi"], r["fact_index"])] = r["decision"] if r["status"] == "ok" else None
    return out


def load_our_run(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {(doi, f["fact_index"]): (f["decision"] if f.get("status") == "ok" else None)
            for doi, e in data["results"].items() for f in e["facts"]}


def score(decisions: dict, gold: dict) -> dict:
    """Same definitions as score_oneway_fact_support.py (zero-shot: all 119 facts scored)."""
    ok = [(sc.binarize(decisions[k]), sc.binarize(g["verdict"]), g["agreed"])
          for k, g in gold.items() if decisions.get(k)]
    pairs = [(j, g) for j, g, _ in ok]

    def agree(sub):
        return sc.rate(sum(j == g for j, g, _ in sub), len(sub))

    sup = [(j, g) for j, g in pairs if g == sc.SUPPORTED]
    not_sup = [(j, g) for j, g in pairs if g != sc.SUPPORTED]
    return {"n_ok": len(ok), "n_error": len(gold) - len(ok),
            "agreement": agree(ok), "kappa": sc.kappa(pairs), **sc.macro_prf(pairs),
            "supported_recall": sc.rate(sum(j == sc.SUPPORTED for j, _ in sup), len(sup)),
            "not_supported_recall": sc.rate(sum(j != sc.SUPPORTED for j, _ in not_sup),
                                            len(not_sup)),
            "agreement_ab_agreed": agree([x for x in ok if x[2]]),
            "agreement_tiebroken": agree([x for x in ok if not x[2]])}


def flips(a: dict, b: dict) -> int:
    """Facts both runs judged where their labels differ."""
    return sum(1 for k in a if a.get(k) and b.get(k) and a[k] != b[k])


def fmt(v) -> str:
    return "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def mean_sd(vals: list) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    return f"{statistics.mean(vals):.3f}" + (f"±{statistics.stdev(vals):.3f}" if len(vals) > 1 else "")


def print_table(rows: list[dict], cols: list[str], title: str) -> None:
    print(f"\n{title}")
    widths = {c: max(len(c), *(len(fmt(r.get(c))) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    print("  ".join("-" * widths[c] for c in cols))
    for r in rows:
        print("  ".join(fmt(r.get(c)).ljust(widths[c]) for c in cols))


def report(model: str, temps: list, reps: int, gold: dict) -> None:
    runs = {}  # (label, temp, rep) -> decisions
    for temp in temps:
        for rep in range(1, reps + 1):
            p = run_path(model, temp, rep)
            if p.exists():
                runs[(f"SciConBench code {tag(temp)}", temp, rep)] = load_scb_run(p)
    for label, p in OURS.items():
        if p.exists():
            runs[(label, None, 1)] = load_our_run(p)
    if not runs:
        raise SystemExit(f"No runs in {RUNS} yet.")

    rows = [{"run": f"{label} r{rep}", **score(d, gold)} for (label, _, rep), d in runs.items()]
    print_table(rows, ["run", "n_ok", "n_error", *METRICS],
                f"Recall gold ({len(gold)} facts), {model}, reasoning none: one row per run")

    # mean ± SD over reps, per temperature (SciConBench-code runs only)
    summary = []
    for temp in temps:
        reps_scores = [score(d, gold) for (lab, t, _), d in runs.items()
                       if t == temp and lab.startswith("SciConBench")]
        if reps_scores:
            summary.append({"run": f"SciConBench code {tag(temp)}", "n_reps": len(reps_scores),
                            **{m: mean_sd([s[m] for s in reps_scores]) for m in METRICS}})
    if summary:
        print_table(summary, ["run", "n_reps", *METRICS], "Mean ± SD over reps")

    # label flips: within a temperature (pure run-to-run noise) vs across temperatures
    scb = {(t, r): d for (lab, t, r), d in runs.items() if lab.startswith("SciConBench")}
    within = [flips(scb[a], scb[b]) for a, b in combinations(scb, 2) if a[0] == b[0]]
    across = [flips(scb[a], scb[b]) for a, b in combinations(scb, 2) if a[0] != b[0]]
    if within or across:
        print("\nLabel flips between SciConBench-code runs (facts judged differently):")
        if within:
            print(f"  same temperature : mean {statistics.mean(within):.1f} (n={len(within)} pairs)"
                  "  <- run-to-run noise")
        if across:
            print(f"  different temps  : mean {statistics.mean(across):.1f} (n={len(across)} pairs)")
        print("  If 'different temps' is not clearly above 'same temperature', the temperature "
              "effect is within noise.")

    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / "temperature_scores.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="gpt-5.4-mini")
    p.add_argument("--temperatures", nargs="+", type=parse_temp, default=[0.2, 1.0],
                   help="Floats are sent for real; 'released' sends none. Default: 0.2 1.0")
    p.add_argument("--reps", type=int, default=3, help="Runs per temperature (default 3).")
    p.add_argument("--workers", type=int, default=4, help="Concurrent judge calls.")
    p.add_argument("--score-only", action="store_true", help="Print the table; no API calls.")
    p.add_argument("--dry-run", action="store_true", help="List the runs; no API calls.")
    args = p.parse_args()

    gold, items = load_gold()
    plan = [(t, r) for t in args.temperatures for r in range(1, args.reps + 1)]
    if args.dry_run:
        for t, r in plan:
            path = run_path(args.model, t, r)
            print(f"{path.name:<45} {len(items) - len(done_keys(path)):>3} facts to judge")
        return
    if not args.score_only:
        load_dotenv()
        if any(t != "released" for t in args.temperatures):
            check_fixed_sciconbench()
        for t, r in plan:
            judge_run(args.model, t, r, items, args.workers)
    report(args.model, args.temperatures, args.reps, gold)


if __name__ == "__main__":
    main()
