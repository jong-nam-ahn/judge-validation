# SciConBench gold standards

Validates the fact-support judge prompts against SciConBench's physician annotations, in two
directions:

| task | facts come from | judged against | gold |
|---|---|---|---|
| `precision` | the LLM-generated conclusion | the Cochrane review text | 129 facts, 13 DOIs, 3 labels (CONTRADICTED is scored as NOT SUPPORTED) |
| `recall` | the Cochrane review | the LLM-generated conclusion | 119 facts, 13 DOIs, 2 labels |

## Layout

```
run_oneway_grid.py      entry point: judge a prompt x model x effort grid, then score
code/                   shared scripts; each takes --task precision|recall (default precision)
  tasks.py              per-task paths, gold fields, default prompts, excluded few-shot facts
  oneway_fact_support.py        judge one setting
  score_oneway_fact_support.py  score every run of a task
  make_oneway_table.py          macro P/R/F1 table
  mislabel_by_agreement.py, make_mislabel_table.py   errors on agreed vs tie-broken facts
  precision/            precision-only: build_precision_gold.py, make_sciconbench_threeway_table.py
  recall/               recall-only: build_recall_gold.py
sciconbench_temperature/ recall judge at T=0.2 vs T=1.0 with SciConBench's own judge code (see its README.md)
data/<task>/            physician annotations and the gold JSON/CSV built from them
runs/<task>/            judge outputs (*_judgments.jsonl, *_results.json, logs/)
tables/<task>/          scores CSVs and .tex/.png tables
```

## Usage

```
python epistemic_lag/validate/gold_standard/run_oneway_grid.py --task recall --dry-run
python epistemic_lag/validate/gold_standard/run_oneway_grid.py --task recall
python epistemic_lag/validate/gold_standard/code/make_oneway_table.py --task recall
```

Few-shot prompts are scored without the gold facts they use as examples
(`tasks.TASKS[<task>].excluded_facts`).
