"""
Where each gold-standard task's files live, and what differs between the two tasks.

    precision: facts from the LLM-generated conclusion, judged against the Cochrane review text
               (data/precision/precision_gold.json: reference_text, all_generated_facts)
    recall:    facts from the Cochrane review, judged against the LLM-generated conclusion
               (data/recall/recall_gold.json: generated_conclusions, all_cochrane_facts)

Layout (ROOT = gold_standard/):
    run_oneway_grid.py       the entry point (--task precision|recall)
    code/                    shared scripts, all taking --task
    code/<task>/             scripts used by one task only (gold builders, ...)
    data/<task>/             annotations and the gold files built from them
    runs/<task>/             judge outputs (*_judgments.jsonl, *_results.json, logs/)
    tables/<task>/           scores CSVs, .tex and .png tables
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK_NAMES = ("precision", "recall")
DEFAULT_TASK = "precision"


@dataclass(frozen=True)
class Task:
    name: str
    gold_json: Path
    gold_csv: Path
    source_field: str        # key in gold_json holding the text facts are judged against
    facts_field: str         # key in gold_json holding the list of facts
    source_text_kind: str    # recorded in each run's metadata
    default_prompts: list[str]
    # --prompt name -> gold facts that prompt uses as few-shot examples (left out of scoring).
    excluded_facts: dict[str, set[tuple[str, int]]] = field(default_factory=dict)

    @property
    def runs_dir(self) -> Path:
        return ROOT / "runs" / self.name

    @property
    def logs_dir(self) -> Path:
        return self.runs_dir / "logs"

    @property
    def tables_dir(self) -> Path:
        return ROOT / "tables" / self.name


# Precision few-shot examples: every precision few-shot prompt uses the same six gold facts.
_PRECISION_EXAMPLES = {
    ("10.1002/14651858.CD000247.pub4", 6),
    ("10.1002/14651858.CD002243.pub5", 2),
    ("10.1002/14651858.CD002122.pub3", 0),
    ("10.1002/14651858.CD002974.pub3", 1),
    ("10.1002/14651858.CD003333.pub4", 3),
    ("10.1002/14651858.CD003477.pub5", 9),
}
_PRECISION_FEWSHOT = [
    "precision_sciconbench_fewshot",
    "precision_sciconbench_binary_fewshot",
    "precision_gradepico_fewshot",
]

# Recall few-shot examples: prompts/recall_sciconbench.py and prompts/recall_gradepico.py share
# these six gold facts.
_RECALL_EXAMPLES = {
    ("10.1002/14651858.CD000247.pub4", 0),
    ("10.1002/14651858.CD000547.pub3", 3),
    ("10.1002/14651858.CD002042.pub6", 0),
    ("10.1002/14651858.CD001920.pub4", 1),
    ("10.1002/14651858.CD001920.pub4", 7),
    ("10.1002/14651858.CD002769.pub6", 4),
}
_RECALL_FEWSHOT = [
    "recall_sciconbench_fewshot",
    "recall_gradepico_fewshot",
    "recall_gradepico_implicit_fewshot",
]

TASKS = {
    "precision": Task(
        name="precision",
        gold_json=ROOT / "data" / "precision" / "precision_gold.json",
        gold_csv=ROOT / "data" / "precision" / "precision_gold.csv",
        source_field="reference_text",
        facts_field="all_generated_facts",
        source_text_kind="reference",
        default_prompts=[
            "precision_gradepico_fewshot",
            "precision_sciconbench_fewshot",
            "precision_sciconbench_binary_fewshot",
        ],
        excluded_facts={p: _PRECISION_EXAMPLES for p in _PRECISION_FEWSHOT},
    ),
    "recall": Task(
        name="recall",
        gold_json=ROOT / "data" / "recall" / "recall_gold.json",
        gold_csv=ROOT / "data" / "recall" / "recall_gold.csv",
        source_field="generated_conclusions",
        facts_field="all_cochrane_facts",
        source_text_kind="generated_conclusion",
        default_prompts=[
            "recall_sciconbench",
            "recall_sciconbench_fewshot",
            "recall_gradepico",
            "recall_gradepico_fewshot",
        ],
        excluded_facts={p: _RECALL_EXAMPLES for p in _RECALL_FEWSHOT},
    ),
}


def get(name: str) -> Task:
    return TASKS[name]


def add_task_arg(parser) -> None:
    parser.add_argument("--task", choices=TASK_NAMES, default=DEFAULT_TASK,
                        help="Which gold standard: precision (default) or recall. Sets the "
                             "default gold, runs and tables paths.")
