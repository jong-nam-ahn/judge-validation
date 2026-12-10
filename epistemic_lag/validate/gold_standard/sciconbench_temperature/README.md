# SciConBench recall judge: T=0.2 vs T=1.0

Our recall table ranks gpt-5.4-mini (reasoning none, SciConBench's zero-shot recall prompt) best at
T=0.2. SciConBench recommends T=1.0. This folder tests whether that gap comes from the temperature
or from the code.

**The code issue.** For GPT-5 models, released SciConBench's `OpenAIResponsesJudge.complete()` never
sent `temperature` or `max_tokens`, so every one of its "temperatures" ran at the API default
(T=1.0). The fix is on the fork `jong-nam-ahn/SciConBench`, branch
`sciconbench-track-fix-temperature`, which is what `external/SciConBench` uses in the main epistemic-inertia repo. Upstream PR:
hayoungjungg/SciConBench#1.

**What the script does.** `run_temperature_test.py` calls SciConBench's `make_recall_judge()`
unchanged: the zero-shot prompt, its system prompt, the Responses API call, free-text parsing with
one repair retry, and `max_tokens` 1024. Only the temperature is set. It judges the 119 recall gold
facts at each temperature, over several reps, and then prints:
- one row per run, using the same metrics as `code/score_oneway_fact_support.py`, with our own
  pipeline's `recall_sciconbench_gpt-5.4-mini_none` runs (T=1 and T=0.2) alongside
- mean ± SD over reps for each temperature
- label flips between runs at the same temperature (run-to-run noise) vs between temperatures

```
S=epistemic_lag/validate/gold_standard/sciconbench_temperature/run_temperature_test.py
python $S --dry-run                      # list runs, no API calls
python $S                                # T=0.2 and T=1.0, 3 reps each (6 x 119 calls)
python $S --temperatures 0.2 1 released  # add released SciConBench's request (no temperature)
python $S --score-only                   # table from existing runs
```

**Requirements.** The fixed SciConBench must be installed:
`git submodule update --init external/SciConBench && pip install --no-deps -e external/SciConBench`.
The script refuses a real-temperature run otherwise.

**Outputs.** `runs/scb_recall_<model>_<T>_r<rep>.jsonl` (committed here, so `--score-only` works
without API calls) and `tables/temperature_scores.csv`.

**How to read the results.** Two runs at the same setting already disagreed on 13/119 facts in our
earlier runs. Only call the temperature effect real if the means differ by more than their SD, and
if flips between temperatures clearly exceed flips within a temperature.
