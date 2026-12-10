# Fact-support judge validation on SciConBench gold standards

This repo holds the code, prompts and result tables used to check our LLM fact-support judge
against SciConBench's physician annotations. It was taken from the `epistemic-inertia` project,
and the folder layout is unchanged, so the scripts run without edits.

| task | facts come from | judged against | gold |
|---|---|---|---|
| `precision` | LLM-generated conclusion | Cochrane review text | 129 facts, 13 DOIs, 3 labels (CONTRADICTED scored as NOT SUPPORTED) |
| `recall` | Cochrane review | LLM-generated conclusion | 119 facts, 13 DOIs, 2 labels |

## Where things are

```
epistemic_lag/track_change/
  prompts/                      judge prompts: <task>_<style>.py (gradepico, sciconbench, ...)
  run_fact_support.py           judge runner (prompt registry, API calls, parsing)
  azure_openai_judge.py         OpenAI / Azure OpenAI client
  azure_anthropic_judge.py      Anthropic (Azure Foundry) client
epistemic_lag/validate/gold_standard/
  README.md                     details of the validation code
  run_oneway_grid.py            entry point: prompt x model x effort grid, then score
  code/                         judging, scoring and table scripts (--task precision|recall)
  data/<task>/                  physician annotations and the gold sets built from them
  runs/<task>/                  raw judge outputs and logs for every run
  tables/<task>/                scores (CSV) and tables/figures (.tex/.png)
  sciconbench_temperature/      recall judge at T=0.2 vs T=1.0 using SciConBench's own judge code
```

Raw judge outputs for every run are in `gold_standard/runs/<task>/` (`*_judgments.jsonl`,
`*_results.json`, `logs/`); the scores in `tables/` were computed from them.

## Setup

```
pip install -r requirements.txt
```

Put API settings in a `.env` file at the repo root: `OPENAI_API_KEY`, `OPENAI_ENDPOINT`,
`ANTHROPIC_API_KEY`, `ANTHROPIC_ENDPOINT`, plus `JUDGE_MODEL` / `ALLOWED_JUDGE_MODELS` if needed.

`sciconbench_temperature/` also needs SciConBench with the temperature fix installed
(fork `jong-nam-ahn/SciConBench`, branch `sciconbench-track-fix-temperature`).

## Usage

```
python epistemic_lag/validate/gold_standard/run_oneway_grid.py --task recall --dry-run
python epistemic_lag/validate/gold_standard/run_oneway_grid.py --task recall
python epistemic_lag/validate/gold_standard/code/make_oneway_table.py --task recall
```

Few-shot prompts are scored without the gold facts they use as examples
(`code/tasks.py`, `TASKS[<task>].excluded_facts`).

## Data source

The physician annotations in `data/*/factual_*_annotations.json` come from SciConBench
(`data/llm-judge-human-annotations/`).
