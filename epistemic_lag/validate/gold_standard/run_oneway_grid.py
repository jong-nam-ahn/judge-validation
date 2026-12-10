#!/usr/bin/env python3
"""
Run code/oneway_fact_support.py over a grid of prompts x models x reasoning efforts, then score.

--task picks the gold standard (code/tasks.py): precision (default) or recall. Each task has its
own gold data (data/<task>/), judge outputs (runs/<task>/), tables (tables/<task>/) and default
prompts, so the two never share or resume each other's runs.

Each model gets its own worker thread (separate deployments have separate rate limits), and
works through its prompt x effort runs one at a time. A failed run is logged and skipped, never
fatal; rerunning the grid resumes, since oneway_fact_support.py skips facts already judged.

    # the full grid: every prompt x model x effort, plus temperatures 0-0.8 for GPT at none
    python epistemic_lag/validate/gold_standard/run_oneway_grid.py

    # the recall gold standard
    python epistemic_lag/validate/gold_standard/run_oneway_grid.py --task recall

    # a subset
    python epistemic_lag/validate/gold_standard/run_oneway_grid.py \
        --models claude-haiku-5-5 --efforts none low

    # see what would run, without calling anything
    python epistemic_lag/validate/gold_standard/run_oneway_grid.py --dry-run

    # long grids: keep it running after the terminal closes
    nohup python epistemic_lag/validate/gold_standard/run_oneway_grid.py > grid.log 2>&1 &

    # progress table, from any terminal, while it runs (add the same --models/... as the run)
    python epistemic_lag/validate/gold_standard/run_oneway_grid.py --status
    watch -n 10 python epistemic_lag/validate/gold_standard/run_oneway_grid.py --status

While running it shows progress bars: one for the whole grid and one per model, counted in
facts judged. Per-run logs go to runs/<task>/logs/<run>.log. At the end it prints which
runs succeeded or failed and runs code/score_oneway_fact_support.py --task <task>.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
RUNNER = CODE / "oneway_fact_support.py"
SCORER = CODE / "score_oneway_fact_support.py"
sys.path.insert(0, str(CODE))
import tasks  # noqa: E402

# Default prompts per task: tasks.TASKS[<task>].default_prompts.
MODELS = ["gpt-6-luna", "gpt-5.6-terra", "gpt-5.4-mini", "claude-haiku-5-5", "claude-sonnet-5-5"]
EFFORTS = ["none", "low", "medium", "high"]
# Temperatures swept when --temperatures is not given: only where the API accepts one
# (GPT at reasoning none); every other model/effort runs once at the API default. None is the
# API default, which is T=1 for GPT, so there is no separate 1.0 (no new _temp1 runs).
TEMPERATURES = [None, 0.0, 0.2, 0.4, 0.6, 0.8]


def unsupported(model: str, effort: str) -> str | None:
    """Combinations known to be impossible, skipped instead of failing."""
    if effort == "none" and "claude" in model and "opus" in model:
        return "Opus 5.5 cannot turn thinking off"
    return None


def run_stem(prompt: str, model: str, effort: str, rep: int,
             temperature: float | None = None, json_schema: bool = True) -> str:
    """No temperature suffix = the API default (1.0 for GPT); _noschema = free-text output."""
    return (f"{prompt}_{model}_{effort}"
            + (f"_temp{temperature:g}" if temperature is not None else "")
            + ("" if json_schema else "_noschema")
            + (f"_r{rep}" if rep > 1 else ""))


def parse_temp(s: str) -> float | None:
    """'default' or 1 -> None: T=1 is GPT's API default, so it runs as the default run."""
    if s == "default":
        return None
    t = float(s)
    return None if t == 1.0 else t


def n_gold_facts(task: tasks.Task) -> int:
    gold = json.loads(task.gold_json.read_text(encoding="utf-8"))
    return sum(len(e.get(task.facts_field) or []) for e in gold.values())


def progress(stem: str, runs_dir: Path) -> tuple[int, int]:
    """(facts judged, of which errored) for one run, from its judgments JSONL."""
    path = runs_dir / f"{stem}_judgments.jsonl"
    if not path.exists():
        return 0, 0
    latest: dict[tuple[str, int], str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a line still being written
                continue
            latest[(r["doi"], r["fact_index"])] = r.get("status", "")
    return len(latest), sum(s != "ok" for s in latest.values())


def print_status(plan: dict[str, list[tuple]], total: int, runs_dir: Path,
                 json_schema: bool = True) -> None:
    rows = [run_stem(p, m, e, r, t, json_schema) for m, runs in plan.items() for p, e, r, t in runs]
    width = max(len(s) for s in rows)
    grand_done = grand_err = 0
    n_complete = 0
    for stem in rows:
        done, err = progress(stem, runs_dir)
        grand_done += done
        grand_err += err
        state = "done" if done >= total else ("running" if done else "-")
        n_complete += done >= total
        bar = "#" * round(20 * done / total) + "." * (20 - round(20 * done / total))
        print(f"{stem:<{width}}  [{bar}] {done:>4}/{total}"
              + (f"  {err} errors" if err else "") + f"  {state}")
    grand_total = total * len(rows)
    print(f"\nTotal: {grand_done}/{grand_total} facts ({100 * grand_done / grand_total:.1f}%), "
          f"{n_complete}/{len(rows)} runs complete" + (f", {grand_err} errors" if grand_err else ""))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    tasks.add_task_arg(p)
    p.add_argument("--prompts", nargs="+", default=None,
                   help="Default: the task's default_prompts in code/tasks.py.")
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--efforts", nargs="+", default=EFFORTS,
                   choices=["none", "low", "medium", "high"])
    p.add_argument("--reps", type=int, default=1, help="Repeat each setting N times (r1..rN).")
    p.add_argument("--temperatures", nargs="+", type=parse_temp, default=None,
                   help="Sampling temperatures, e.g. default 0 0.2; 'default' (or 1, GPT's API "
                        "default) = the default run, no _temp suffix. Omitted: every possible "
                        "combination, i.e. default and "
                        f"{' '.join(f'{t:g}' for t in TEMPERATURES if t is not None)} for GPT at "
                        "reasoning none and the API default everywhere else.")
    p.add_argument("--no-json-schema", action="store_true",
                   help="Run every planned run with free-text output instead of a strict JSON "
                        "schema (passed to oneway_fact_support.py; files get _noschema).")
    p.add_argument("--workers", type=int, default=4,
                   help="Concurrent calls within each run (passed to oneway_fact_support.py).")
    p.add_argument("--overwrite", action="store_true",
                   help="Delete each planned run's existing judgments and re-judge from scratch. "
                        "Use once; to resume an interrupted overwrite, rerun WITHOUT it.")
    p.add_argument("--retry-errors", action="store_true",
                   help="Re-judge failed facts in runs that already exist.")
    p.add_argument("--no-score", action="store_true", help="Skip scoring at the end.")
    p.add_argument("--dry-run", action="store_true", help="List the runs; no API calls.")
    p.add_argument("--status", action="store_true",
                   help="Print each run's progress and exit; no API calls.")
    args = p.parse_args()
    task = tasks.get(args.task)
    args.prompts = args.prompts or task.default_prompts
    run_dir, log_dir = task.runs_dir, task.logs_dir

    plan: dict[str, list[tuple]] = {m: [] for m in args.models}
    skipped = []
    for model in args.models:
        for prompt in args.prompts:
            for effort in args.efforts:
                why = unsupported(model, effort)
                if why:
                    skipped.append(f"{prompt} {model} {effort}: {why}")
                    continue
                if args.temperatures is not None:
                    temps = args.temperatures
                elif effort == "none" and "claude" not in model:
                    temps = TEMPERATURES
                else:
                    temps = [None]
                for temp in temps:
                    if temp is not None and effort != "none":
                        skipped.append(f"{prompt} {model} {effort} temp {temp:g}: "
                                       "reasoning efforts above none reject temperature")
                        continue
                    if temp is not None and "claude" in model:
                        skipped.append(f"{prompt} {model} {effort} temp {temp:g}: "
                                       "Claude rejects temperature")
                        continue
                    for rep in range(1, args.reps + 1):
                        plan[model].append((prompt, effort, rep, temp))
    total = n_gold_facts(task)

    if args.status:
        print_status(plan, total, run_dir, not args.no_json_schema)
        return

    n_runs = sum(len(v) for v in plan.values())
    print(f"Task: {task.name} ({total} gold facts; runs in {run_dir})")
    print(f"{n_runs} runs across {len(args.models)} models"
          + (f"; {len(skipped)} skipped" if skipped else ""))
    for s in skipped:
        print(f"  skip  {s}")
    if args.dry_run:
        for model, runs in plan.items():
            for prompt, effort, rep, temp in runs:
                print(f"  {prompt:<20} {model:<20} {effort:<7} "
                      f"temp={'default' if temp is None else f'{temp:g}':<8} r{rep}")
        return

    from tqdm import tqdm  # type: ignore[import-not-found]

    log_dir.mkdir(parents=True, exist_ok=True)
    # Bars: position 0 is the whole grid, then one per model; counted in facts judged.
    overall = tqdm(total=total * n_runs, desc="grid", unit="fact", position=0,
                   dynamic_ncols=True)
    model_bars = {
        m: tqdm(total=total * len(plan[m]), desc=m, unit="fact", position=i + 1,
                dynamic_ncols=True, leave=True)
        for i, m in enumerate(args.models)
    }
    current: dict[str, str] = {}  # model -> stem it is running now
    lock = threading.Lock()
    outcomes: list[tuple[str, str, float]] = []  # (run, "ok"/"FAILED", minutes)
    stop = threading.Event()

    def refresh() -> None:
        with lock:
            grid_done = 0
            for m, runs in plan.items():
                done = sum(progress(run_stem(p_, m, e, r, t, not args.no_json_schema), run_dir)[0]
                           for p_, e, r, t in runs)
                grid_done += done
                bar = model_bars[m]
                bar.n = done
                bar.set_postfix_str(current.get(m, "waiting"), refresh=False)
                bar.refresh()
            overall.n = grid_done
            overall.refresh()

    def monitor() -> None:
        while not stop.wait(3):
            refresh()

    def run_model(model: str) -> None:
        for prompt, effort, rep, temp in plan[model]:
            stem = run_stem(prompt, model, effort, rep, temp, not args.no_json_schema)
            cmd = [sys.executable, str(RUNNER), "--task", task.name,
                   "--prompt", prompt, "--judge-model", model,
                   "--reasoning-effort", effort, "--rep", str(rep),
                   "--workers", str(args.workers)]
            if temp is not None:
                cmd += ["--temperature", str(temp)]
            if args.no_json_schema:
                cmd.append("--no-json-schema")
            if args.retry_errors:
                cmd.append("--retry-errors")
            if args.overwrite:
                cmd.append("--overwrite")
            with lock:
                current[model] = (f"{prompt} {effort}"
                                  + (f" temp{temp:g}" if temp is not None else "")
                                  + (f" r{rep}" if rep > 1 else ""))
            t0 = time.time()
            with (log_dir / f"{stem}.log").open("a", encoding="utf-8") as log:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
            mins = (time.time() - t0) / 60
            status = "ok" if rc == 0 else "FAILED"
            with lock:
                outcomes.append((stem, status, mins))
                tqdm.write(f"[{status:>6}] {stem}  ({mins:.1f} min)"
                           + ("" if rc == 0 else f"  see {log_dir / (stem + '.log')}"))
        with lock:
            current[model] = "finished"

    refresh()
    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    with ThreadPoolExecutor(max_workers=len(args.models)) as pool:
        list(pool.map(run_model, args.models))
    stop.set()
    watcher.join()
    refresh()
    for bar in (*model_bars.values(), overall):
        bar.close()

    failed = [o for o in outcomes if o[1] != "ok"]
    print(f"\nDone: {len(outcomes) - len(failed)} ok, {len(failed)} failed")
    for stem, _, _ in failed:
        print(f"  FAILED  {stem}  -> {log_dir / (stem + '.log')}")
    print("(A run can be 'ok' with some facts errored; rerun with --retry-errors to fill them.)")

    if not args.no_score:
        print()
        subprocess.run([sys.executable, str(SCORER), "--task", task.name])


if __name__ == "__main__":
    main()
