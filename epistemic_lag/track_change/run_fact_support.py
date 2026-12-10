#!/usr/bin/env python3
"""
Atomic-fact support against the other version's review text, driven by two JSON files.

Input
-----
`epistemic_lag/data/current_changed.json` and `epistemic_lag/data/prior_changed.json`, both
keyed by the current version's DOI:

    current_changed.json:  {current_doi: {doi, current_publication_date, authors_conclusions,
                                          reference_text, all_current_facts}}
    prior_changed.json:    {current_doi: {doi (the prior version's DOI), prior_publication_date,
                                          authors_conclusions, reference_text, all_prior_facts}}

The files cover different sets of reviews, so a pair is judged only when its current DOI is in
both; the rest are reported and skipped.

`--pairs-csv` reads a combined pairs CSV instead (e.g. `atomic_facts/prompt_test_pairs.csv`
for the 85-fact prompt test), with columns:

    base_doi, current, prior, current_doi, prior_doi, current_pubdate, prior_pubdate,
    conclusion_changed, current_reference, prior_reference,
    current_conclusion, prior_conclusion,
    current_all_facts, prior_all_facts        (JSON-encoded lists of strings)

Unit of judgement
-----------------
One atomic fact, checked against the other version's text. By default the SOURCE TEXT is that
version's **full reference text** - abstract, background, objectives, methods, results,
authors' conclusions, plain language summary - so a fact may be supported by a statement
anywhere in the review, not only in its conclusions.

Bidirectional
-------------
For each review pair:

    every fact in prior_all_facts   -> checked against the CURRENT version's text   role="prev"
    every fact in current_all_facts -> checked against the PRIOR version's text     role="curr"

`--source-text` chooses what that text is: `reference` (default) uses the full review reference
text, `conclusion` uses only the authors' conclusions.

`role` says which version the *atomic fact* came from; the SOURCE TEXT is always the other
version's.

Output
------
- `fact_support.json`            - the deliverable: judgments nested by current DOI, with
  prior-version facts under "prev" and current-version facts under "curr" (see write_json).
- `fact_support_judgments.jsonl` - one row per atomic fact per direction, with the source text
  and token usage, for resume and audit.

Resuming
--------
Re-running with the same --output-root skips facts already judged. `--retry-errors` re-judges
rows that failed. A run refuses to append to an output root judged by a different prompt or
model.

Credentials
-----------
Read from the repo-root `.env`: OPENAI_ENDPOINT and OPENAI_API_KEY. `--judge-model` is the
Azure *deployment* name, not the upstream model id; it defaults to JUDGE_MODEL and must be in
ALLOWED_JUDGE_MODELS (both settable in `.env`) unless `--allow-any-model` is passed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import re
from collections import Counter
from pathlib import Path
from typing import Any

_this_file = Path(__file__).resolve()
repo_root = _this_file.parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from dotenv import load_dotenv  # type: ignore[import-not-found]

# Explicit path: `load_dotenv()` with no argument inspects the caller's stack frame and fails
# when this module is run in ways that have none.
load_dotenv(repo_root / ".env", override=False)

from epistemic_lag.track_change.azure_openai_judge import (  # noqa: E402
    AzureOpenAIResponsesJudge,
)
from epistemic_lag.track_change.azure_anthropic_judge import (  # noqa: E402
    AzureAnthropicJudge,
    is_claude_model,
)

Judge = AzureOpenAIResponsesJudge | AzureAnthropicJudge
from epistemic_lag.track_change.prompts import (  # noqa: E402
    precision_gradepico,
    precision_sciconbench,
    precision_sciconbench_binary,
    recall_gradepico,
    recall_gradepico_implicit,
    recall_sciconbench,
)

# Selectable judge prompts: name -> (system prompt, user prompt template). Each name is the
# prompt's file in track_change/prompts/ and starts with its task: precision_* judge a fact
# against the Cochrane review text, recall_* judge a Cochrane fact against an LLM response.
#   precision_gradepico             GRADE + PICO precision prompt [formerly fact_text_prompt4]
#   precision_sciconbench(_binary)  SciConBench's precision prompt [formerly sciconbench_precision]
#   recall_sciconbench              SciConBench's recall prompt, verbatim [formerly fact_text]
#   recall_gradepico                GRADE + PICO rewrite of recall_sciconbench
#   recall_gradepico_implicit       the same, describing PICO/GRADE without asking the judge to
#                                   decompose the fact into them
# Runs under the former names (e.g. in runs/) are records of those names; the main pipeline
# refuses to resume them under a new name. (The older comparison, fact_text_prev,
# fact_text_precision and fact_text_prompt2 prompts are retired.)
PROMPTS = {
    "recall_sciconbench": (
        recall_sciconbench.system_prompt,
        recall_sciconbench.factual_recall_zero_shot_prompt,
    ),
    # Its few-shot examples are the same six recall gold facts as recall_sciconbench's.
    "recall_gradepico": (
        recall_gradepico.system_prompt,
        recall_gradepico.ledger_zero_shot_prompt,
    ),
    "recall_gradepico_implicit": (
        recall_gradepico_implicit.system_prompt,
        recall_gradepico_implicit.ledger_zero_shot_prompt,
    ),
    "precision_gradepico": (
        precision_gradepico.system_prompt,
        precision_gradepico.ledger_zero_shot_prompt,
    ),
    # SciConBench's original three-label precision prompt (SUPPORTED / NOT SUPPORTED /
    # CONTRADICTED); see PROMPT_LABELS.
    "precision_sciconbench": (
        precision_sciconbench.system_prompt,
        precision_sciconbench.ledger_zero_shot_prompt,
    ),
    # The same prompt with six worked examples. NOTE: the examples are facts from the
    # SciConBench precision gold set, so score_oneway_fact_support.py leaves them out.
    "precision_sciconbench_fewshot": (
        precision_sciconbench.system_prompt,
        precision_sciconbench.ledger_few_shot_prompt,
    ),
    # Two-label (SUPPORTED / NOT SUPPORTED) rewrite of the few-shot prompt above, with
    # NOT SUPPORTED split into ABSENT / CONTRADICTED / OVERCLAIM / UNDERSPECIFIED. Same six
    # gold-set examples, so score_oneway_fact_support.py excludes them too.
    "precision_sciconbench_binary_fewshot": (
        precision_sciconbench_binary.system_prompt,
        precision_sciconbench_binary.ledger_few_shot_prompt,
    ),
}
# A few-shot variant ("<name>_fewshot") of each two-label prompt, defined in the same prompt
# file. The examples are SciConBench gold facts (precision or recall, matching the prompt), so
# score_oneway_fact_support.py excludes them.
FEWSHOT_PROMPTS = {
    "recall_sciconbench": recall_sciconbench.factual_recall_few_shot_prompt,
    "recall_gradepico": recall_gradepico.ledger_few_shot_prompt,
    "recall_gradepico_implicit": recall_gradepico_implicit.ledger_few_shot_prompt,
    "precision_gradepico": precision_gradepico.ledger_few_shot_prompt,
}
FEWSHOT_BASE_PROMPTS = list(FEWSHOT_PROMPTS)
for _name, _template in FEWSHOT_PROMPTS.items():
    PROMPTS[f"{_name}_fewshot"] = (PROMPTS[_name][0], _template)
DEFAULT_PROMPT = "precision_gradepico"

# Judge deployment safeguards. The default and the allowlist can both be overridden in .env:
#     JUDGE_MODEL=gpt-6-luna
#     ALLOWED_JUDGE_MODELS=gpt-6-luna,gpt-5.4-nano
# An unlisted deployment aborts the run rather than quietly billing the wrong model.
DEFAULT_JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-6-luna")
ALLOWED_JUDGE_MODELS = {
    m.strip()
    for m in os.getenv("ALLOWED_JUDGE_MODELS", "gpt-6-luna").split(",")
    if m.strip()
}

SUPPORTED = "SUPPORTED"
NOT_SUPPORTED = "NOT SUPPORTED"
CONTRADICTED = "CONTRADICTED"
BINARY_LABELS = (SUPPORTED, NOT_SUPPORTED)
THREE_LABELS = (SUPPORTED, NOT_SUPPORTED, CONTRADICTED)

# Labels each prompt may return; prompts not listed are binary. The JSON schema and the label
# parser both follow this, so a binary prompt still treats "CONTRADICTED" as unusable output.
PROMPT_LABELS = {
    "precision_sciconbench": THREE_LABELS,
    "precision_sciconbench_fewshot": THREE_LABELS,
}


def labels_for(prompt_name: str) -> tuple[str, ...]:
    return PROMPT_LABELS.get(prompt_name, BINARY_LABELS)

STATUS_OK = "ok"
STATUS_ERROR = "error"

ROLE_PREV = "prev"
ROLE_CURR = "curr"

TASK = "fact_support"

# Structured output matching the prompt's Outputs section.
fact_support_json_schema = {
    "name": "atomic_fact_support",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["LABEL", "EXCERPTS", "JUSTIFICATION"],
        "properties": {
            "LABEL": {
                "type": "string",
                "enum": [NOT_SUPPORTED, SUPPORTED],
                "description": "The label for the ATOMIC FACT.",
            },
            "EXCERPTS": {
                "type": "array",
                "description": "Sentence(s) from the SOURCE TEXT that justify the label.",
                "items": {"type": "string"},
            },
            "JUSTIFICATION": {
                "type": "string",
                "description": "Explanation of the label.",
            },
        },
    },
}


# Enum order follows each prompt's label assignment order: the label checked first comes first.
SCHEMA_ENUM_ORDER = (CONTRADICTED, SUPPORTED, NOT_SUPPORTED)  # SciConBench three-label prompts
SCHEMA_ENUM_ORDER_BINARY = (NOT_SUPPORTED, SUPPORTED)          # two-label prompts


def json_schema_for(labels: tuple[str, ...] = BINARY_LABELS) -> dict[str, Any]:
    """fact_support_json_schema with LABEL restricted to `labels`, in the order the prompts
    check them: CONTRADICTED, SUPPORTED, NOT SUPPORTED for three labels; NOT SUPPORTED,
    SUPPORTED for two."""
    order = SCHEMA_ENUM_ORDER if CONTRADICTED in labels else SCHEMA_ENUM_ORDER_BINARY
    schema = json.loads(json.dumps(fact_support_json_schema))
    schema["schema"]["properties"]["LABEL"]["enum"] = [l for l in order if l in labels]
    return schema


def fill_prompt(template: str, source_text: str, atomic_fact: str) -> str:
    """
    Substitute the prompt's two slots.

    Uses str.replace rather than str.format so literal braces in the prompt are safe, and
    raises if a placeholder survives - a renamed slot otherwise fails silently, handing the
    judge the literal text "{article_facts_text}" and still getting back a confident label.
    """
    filled = (
        template.replace("{llm_response_text}", source_text)
        .replace("{article_facts_text}", atomic_fact)
        # SciConBench prompt slot names
        .replace("{ground_truth_text}", source_text)
        .replace("{llm_fact}", atomic_fact)
    )
    leftover = sorted(set(re.findall(r"\{[a-z][a-z0-9_]*\}", filled)))
    if leftover:
        raise ValueError(
            f"Prompt template still contains unfilled placeholder(s): {', '.join(leftover)}."
        )
    return filled


def normalize_label(raw: Any, labels: tuple[str, ...] = BINARY_LABELS) -> str | None:
    """
    Map a model-emitted label onto one of `labels`; None when unmappable.

    CONTRADICTED is returned only when `labels` includes it; for a binary prompt it is
    unusable output (None), as before.

    The negative form is checked first: "NOT SUPPORTED" contains "SUPPORTED" as a substring,
    so any contains-based test has to rule it out before the positive one.
    """
    s = " ".join(str(raw or "").upper().replace("_", " ").replace("-", " ").split())
    s = re.sub(r"[*`#\"']", "", s).strip()
    if not s:
        return None
    if "CONTRADICT" in s:
        return CONTRADICTED if CONTRADICTED in labels else None
    if s in (NOT_SUPPORTED, "NOTSUPPORTED"):
        return NOT_SUPPORTED
    if s == SUPPORTED:
        return SUPPORTED
    if s.startswith("NOT ") or "NOT SUPPORT" in s or "UNSUPPORTED" in s:
        return NOT_SUPPORTED
    if "SUPPORT" in s:
        return SUPPORTED
    return None


def _strip_markdown_json_fence(text: str) -> str:
    s = (text or "").strip()
    if not s.startswith("```"):
        return s
    lines = s.split("\n")
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _extract_first_json_object(text: str) -> str | None:
    """First balanced `{ ... }` span, respecting string literals."""
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def parse_judge_response(text: str) -> dict[str, Any] | None:
    """Parse judge output: plain JSON, fenced JSON, a JSON object embedded in prose, or None."""
    if not (text or "").strip():
        return None
    work = _strip_markdown_json_fence(text)
    try:
        parsed = json.loads(work)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    subset = _extract_first_json_object(work)
    if subset:
        try:
            parsed = json.loads(subset)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    # Last resort: recover at least the label from truncated or prose output.
    m = re.search(r'"LABEL"\s*:\s*"([^"]+)"', work, re.IGNORECASE)
    if m and normalize_label(m.group(1), THREE_LABELS):
        just = re.search(r'"JUSTIFICATION"\s*:\s*"((?:[^"\\]|\\.)*)"', work, re.S | re.I)
        return {
            "LABEL": m.group(1),
            "EXCERPTS": [],
            "JUSTIFICATION": (just.group(1) if just else "Recovered from partial output."),
        }
    return None

DATA_DIR = repo_root / "epistemic_lag" / "data"
DEFAULT_CURRENT_JSON = DATA_DIR / "current_changed.json"
DEFAULT_PRIOR_JSON = DATA_DIR / "prior_changed.json"

# The reference-text and fact columns hold whole documents and JSON lists; the stdlib default
# field limit (128 KiB) is not guaranteed to cover them.
csv.field_size_limit(10**9)


def base_doi(doi: str) -> str:
    """Strip the version suffix: 10.1002/14651858.CD000093.pub6 -> 10.1002/14651858.CD000093."""
    return re.sub(r"\.pub\d+$", "", doi.strip())


def pub_label(doi: str) -> str:
    """Version label from the DOI suffix; a DOI with no .pubN suffix is the first version."""
    m = re.search(r"\.(pub\d+)$", doi.strip())
    return m.group(1).lower() if m else "pub1"


def _facts(raw: Any) -> list[str] | None:
    if not isinstance(raw, list):
        return None
    return [str(x).strip() for x in raw if str(x).strip()]


def load_pairs_json(
    current_path: Path, prior_path: Path, kind: str = "reference"
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Pair current_changed.json with prior_changed.json by the current version's DOI.

    current_changed.json is keyed by the current DOI. prior_changed.json is keyed by the
    current DOI it pairs with, and each entry's own `doi` is the prior version's DOI. The two
    files cover different reviews, so only DOIs in both are judged; the rest are reported.

    `kind` selects which text the judge will read as SOURCE TEXT: "reference" for the full
    review text, "conclusion" for the authors' conclusions only.

    Returns (pairs, problems), as load_pairs does.
    """
    with current_path.open("r", encoding="utf-8") as f:
        current = json.load(f)
    with prior_path.open("r", encoding="utf-8") as f:
        prior = json.load(f)

    text_field = "reference_text" if kind == "reference" else "authors_conclusions"
    pairs: list[dict[str, Any]] = []
    problems: list[str] = []
    no_prior = sorted(set(current) - set(prior))
    if no_prior:
        problems.append(
            f"{len(no_prior)} current DOI(s) have no entry in {prior_path.name}: "
            + ", ".join(no_prior)
        )
    n_prior_only = len(set(prior) - set(current))
    if n_prior_only:
        problems.append(
            f"{n_prior_only} entr(ies) in {prior_path.name} have no current DOI in "
            f"{current_path.name} (not judged)"
        )

    for cur_doi in sorted(set(current) & set(prior)):
        cur, pri = current[cur_doi], prior[cur_doi]
        pri_doi = (pri.get("doi") or "").strip()
        base = base_doi(cur_doi)
        if base_doi(pri_doi) != base:
            problems.append(f"{cur_doi}: prior entry is for a different review ({pri_doi})")
            continue
        cur_text = (cur.get(text_field) or "").strip()
        pri_text = (pri.get(text_field) or "").strip()
        if not cur_text or not pri_text:
            problems.append(f"{base}: empty {kind} text on one side")
            continue
        cur_facts = _facts(cur.get("all_current_facts"))
        pri_facts = _facts(pri.get("all_prior_facts"))
        if cur_facts is None or pri_facts is None:
            problems.append(f"{base}: fact list is not a JSON array")
            continue
        pairs.append(
            {
                "base_doi": base,
                "current": pub_label(cur_doi),
                "prior": pub_label(pri_doi),
                "current_doi": cur_doi,
                "prior_doi": pri_doi,
                "current_pubdate": (cur.get("current_publication_date") or "").strip(),
                "prior_pubdate": (pri.get("prior_publication_date") or "").strip(),
                # Both files hold only reviews whose conclusions changed.
                "conclusion_changed": "True",
                "current_text": cur_text,
                "prior_text": pri_text,
                "source_text_kind": kind,
                "current_facts": cur_facts,
                "prior_facts": pri_facts,
            }
        )
    return pairs, problems


def load_pairs(csv_path: Path, kind: str = "reference") -> tuple[list[dict[str, Any]], list[str]]:
    """
    Read a combined pairs CSV (e.g. atomic_facts/prompt_test_pairs.csv) into review-pair records.

    `kind` selects which text the judge will read as SOURCE TEXT: "reference" for the full
    review text, "conclusion" for the authors' conclusions only.

    Returns (pairs, problems). A row is dropped, with a reason, when either side's source
    text is empty or either fact list does not parse - silently judging half a pair would put
    unexplained gaps in the output.
    """
    pairs: list[dict[str, Any]] = []
    problems: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):  # start=2: line 1 is the header
            base = (row.get("base_doi") or "").strip()
            if not base:
                problems.append(f"line {i}: no base_doi")
                continue
            col_cur = "current_reference" if kind == "reference" else "current_conclusion"
            col_pri = "prior_reference" if kind == "reference" else "prior_conclusion"
            cur_text = (row.get(col_cur) or "").strip()
            pri_text = (row.get(col_pri) or "").strip()
            if not cur_text or not pri_text:
                problems.append(f"{base}: empty {kind} text on one side")
                continue
            try:
                cur_facts = json.loads(row.get("current_all_facts") or "[]")
                pri_facts = json.loads(row.get("prior_all_facts") or "[]")
            except json.JSONDecodeError as e:
                problems.append(f"{base}: unparseable fact list ({e})")
                continue
            if not isinstance(cur_facts, list) or not isinstance(pri_facts, list):
                problems.append(f"{base}: fact list is not a JSON array")
                continue
            pairs.append(
                {
                    "base_doi": base,
                    "current": (row.get("current") or "").strip().lower(),
                    "prior": (row.get("prior") or "").strip().lower(),
                    "current_doi": (row.get("current_doi") or "").strip(),
                    "prior_doi": (row.get("prior_doi") or "").strip(),
                    "current_pubdate": (row.get("current_pubdate") or "").strip(),
                    "prior_pubdate": (row.get("prior_pubdate") or "").strip(),
                    "conclusion_changed": (row.get("conclusion_changed") or "").strip(),
                    "current_text": cur_text,
                    "prior_text": pri_text,
                    "source_text_kind": kind,
                    "current_facts": [str(x).strip() for x in cur_facts if str(x).strip()],
                    "prior_facts": [str(x).strip() for x in pri_facts if str(x).strip()],
                }
            )
    return pairs, problems


def write_json(rows: list[dict[str, Any]], path: Path) -> None:
    """
    Nest the judgments by current DOI, mirroring current_changed.json / prior_changed.json:

        {"run": {prompt, judge_model, reasoning_effort, source_text_kind},
         "results": {current_doi: {base_doi, current_doi, prior_doi,
                                   current_pubdate, prior_pubdate,
                                   "prev": [facts], "curr": [facts]}}}

    "prev" holds prior-version facts judged against the current text; "curr" holds
    current-version facts judged against the prior text. Each fact carries fact_index,
    atomic_fact, decision, reason, excerpts and status.
    """

    def one_or_all(key: str) -> Any:
        vals = sorted({str(r.get(key)) for r in rows if r.get(key) is not None})
        return vals[0] if len(vals) == 1 else vals

    results: dict[str, dict[str, Any]] = {}
    for r in rows:
        # prev: the fact is from the prior version and the text from the current one.
        if r.get("role") == ROLE_PREV:
            cur_doi, pri_doi = r.get("source_text_doi"), r.get("fact_doi")
        else:
            cur_doi, pri_doi = r.get("fact_doi"), r.get("source_text_doi")
        entry = results.setdefault(
            str(cur_doi),
            {
                "base_doi": r.get("base_doi"),
                "current_doi": cur_doi,
                "prior_doi": pri_doi,
                "current_pubdate": r.get("current_pubdate"),
                "prior_pubdate": r.get("prior_pubdate"),
                ROLE_PREV: [],
                ROLE_CURR: [],
            },
        )
        entry[r.get("role", ROLE_CURR)].append(
            {
                "fact_index": r.get("fact_index"),
                "atomic_fact": r.get("atomic_fact"),
                "decision": r.get("decision"),
                "reason": r.get("reason"),
                "excerpts": r.get("excerpts"),
                "status": r.get("status"),
            }
        )
    for entry in results.values():
        for role in (ROLE_PREV, ROLE_CURR):
            entry[role].sort(key=lambda f: f["fact_index"] if f["fact_index"] is not None else -1)

    out = {
        "run": {
            "prompt": one_or_all("prompt"),
            "judge_model": one_or_all("judge_model"),
            "reasoning_effort": one_or_all("reasoning_effort"),
            # None = the API default (1.0 for GPT); rows from before --temperature have none.
            "temperature": one_or_all("temperature") or None,
            "source_text_kind": one_or_all("source_text_kind"),
        },
        "results": dict(sorted(results.items())),
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


def build_jobs(pairs: list[dict[str, Any]], wanted_roles: set[str]) -> list[dict[str, Any]]:
    """One job per (atomic fact, other version's source text)."""
    jobs: list[dict[str, Any]] = []
    for p in pairs:
        # role="prev": prior facts against the current version's source text.
        # role="curr": current facts against the prior version's source text.
        sides = (
            (ROLE_PREV, p["prior"], p["prior_doi"], p["prior_facts"],
             p["current"], p["current_doi"], p["current_text"]),
            (ROLE_CURR, p["current"], p["current_doi"], p["current_facts"],
             p["prior"], p["prior_doi"], p["prior_text"]),
        )
        for role, fact_pub, fact_doi, facts, text_pub, text_doi, text in sides:
            if role not in wanted_roles:
                continue
            for idx, fact in enumerate(facts):
                jobs.append(
                    {
                        "base_doi": p["base_doi"],
                        "role": role,
                        "fact_pub": fact_pub,
                        "fact_doi": fact_doi,
                        "fact_id": f"{fact_pub}:f{idx}",
                        "fact_index": idx,
                        "atomic_fact": fact,
                        "text_pub": text_pub,
                        "text_doi": text_doi,
                        "source_text": text,
                        "source_text_kind": p["source_text_kind"],
                        "conclusion_changed": p["conclusion_changed"],
                        "current_pubdate": p["current_pubdate"],
                        "prior_pubdate": p["prior_pubdate"],
                    }
                )
    return jobs


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    seen: dict[tuple[str, ...], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("task") != TASK:
                continue
            key = row.get("resume_key")
            k = tuple(str(x) for x in key) if isinstance(key, list) else (str(len(seen)),)
            seen[k] = row  # last wins, so a re-judged row supersedes the failed one
    return list(seen.values())


def check_judge_model(args: argparse.Namespace, stored_rows: list[dict[str, Any]]) -> None:
    """
    Abort before spending anything if the deployment looks wrong.

    Two ways a run bills the wrong model: naming a deployment that is not the approved one, and
    appending to an output root whose existing rows were judged by a different model - which
    silently mixes two judges in one dataset. Both are refusals, each with its own override.
    """
    model = args.judge_model
    if model not in ALLOWED_JUDGE_MODELS and not args.allow_any_model:
        raise SystemExit(
            f"\nREFUSING TO RUN: judge model {model!r} is not in the allowlist "
            f"{sorted(ALLOWED_JUDGE_MODELS)}.\n"
            "  - to use it once:      add --allow-any-model\n"
            "  - to allow it always:  set ALLOWED_JUDGE_MODELS in .env\n"
            "  - to change the default: set JUDGE_MODEL in .env\n"
        )
    temps = {r.get("temperature") for r in stored_rows} - {args.temperature}
    if temps:
        raise SystemExit(
            f"\nREFUSING TO RUN: {args.output_root} already holds judgements at temperature "
            f"{sorted(temps, key=str)} (None = API default), but this run uses "
            f"{args.temperature}. Use a different --output-root.\n"
        )
    prior = {r.get("judge_model") for r in stored_rows if r.get("judge_model")}
    other = prior - {model}
    if other and not args.allow_model_mix:
        raise SystemExit(
            f"\nREFUSING TO RUN: {args.output_root} already holds judgements from "
            f"{sorted(other)}, but this run would use {model!r}.\n"
            "Mixing judges in one output root makes the results uncomparable.\n"
            "  - use a different --output-root (recommended), or\n"
            "  - pass --allow-model-mix if you really intend to mix them\n"
        )


def build_judge(args: argparse.Namespace, labels: tuple[str, ...] = BINARY_LABELS) -> Judge:
    """`claude-*` deployments go to Claude on Foundry; everything else to Azure OpenAI."""
    schema = None if args.no_json_schema else json_schema_for(labels)
    if is_claude_model(args.judge_model):
        return AzureAnthropicJudge(
            model=args.judge_model,
            api_key=args.api_key or os.getenv("ANTHROPIC_API_KEY"),
            base_url=args.endpoint or os.getenv("ANTHROPIC_ENDPOINT"),
            json_schema=schema,
            reasoning_effort=args.reasoning_effort,
        )
    return AzureOpenAIResponsesJudge(
        model=args.judge_model,
        api_key=args.api_key or os.getenv("OPENAI_API_KEY"),
        base_url=args.endpoint or os.getenv("OPENAI_ENDPOINT"),
        json_schema=schema,
        reasoning_effort=args.reasoning_effort,
        verbosity=args.verbosity,
        allow_temperature_drop=getattr(args, "allow_temperature_drop", True),
    )


def judge_one(
    judge: Judge,
    source_text: str,
    atomic_fact: str,
    max_tokens: int,
    prompt_name: str = DEFAULT_PROMPT,
    temperature: float | None = None,
) -> dict[str, Any]:
    """
    Judge one (source text, atomic fact) pair.

    A failure never becomes NOT SUPPORTED: it returns decision=None with status="error", so
    that "the judge said NOT SUPPORTED" stays distinguishable from "this fact was never
    successfully judged".
    """
    system_prompt, template = PROMPTS[prompt_name]
    prompt = fill_prompt(template, source_text, atomic_fact)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    try:
        max_attempts = max(1, int(os.getenv("TRACK_CHANGE_JUDGE_MAX_ATTEMPTS", "3")))
    except ValueError:
        max_attempts = 3

    usage_total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    content = ""
    try:
        for attempt in range(max_attempts):
            content, usage = judge.complete(messages, temperature=temperature, max_tokens=max_tokens)
            for k in usage_total:
                usage_total[k] += int(usage.get(k, 0) or 0)
            parsed = parse_judge_response(content)
            label = normalize_label((parsed or {}).get("LABEL"), labels_for(prompt_name))
            if label:
                excerpts = parsed.get("EXCERPTS") or []
                if not isinstance(excerpts, list):
                    excerpts = [str(excerpts)]
                return {
                    "decision": label,
                    "reason": str(parsed.get("JUSTIFICATION") or ""),
                    "excerpts": [str(e) for e in excerpts],
                    "raw_response": content,
                    "token_usage": usage_total,
                    "status": STATUS_OK,
                }
            if attempt < max_attempts - 1:
                print(f"  WARNING: unusable judge output (attempt {attempt + 1}/{max_attempts})")
        err = "No parseable label after retries"
    except Exception as e:  # network, provider, content filter, ...
        err = f"{type(e).__name__}: {e}"
        print(f"  ERROR: {err}")
    return {
        "decision": None,
        "reason": err,
        "excerpts": [],
        "raw_response": content,
        "token_usage": usage_total,
        "status": STATUS_ERROR,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description="Judge each atomic fact against the other version's review text, "
        "pairing current_changed.json with prior_changed.json by DOI"
    )
    p.add_argument("--output-root", type=Path, required=True, help="Output directory.")
    p.add_argument(
        "--current-json",
        type=Path,
        default=DEFAULT_CURRENT_JSON,
        help="Current versions (default: epistemic_lag/data/current_changed.json).",
    )
    p.add_argument(
        "--prior-json",
        type=Path,
        default=DEFAULT_PRIOR_JSON,
        help="Prior versions, keyed by current DOI (default: epistemic_lag/data/prior_changed.json).",
    )
    p.add_argument(
        "--pairs-csv",
        type=Path,
        default=None,
        help="Read a combined pairs CSV instead of the JSONs (e.g. atomic_facts/prompt_test_pairs.csv).",
    )
    p.add_argument(
        "--judge-model",
        type=str,
        default=DEFAULT_JUDGE_MODEL,
        help=(
            f"Azure deployment name, not the upstream model id (default: "
            f"{DEFAULT_JUDGE_MODEL}, from JUDGE_MODEL in .env). Must be in "
            f"ALLOWED_JUDGE_MODELS unless --allow-any-model is passed."
        ),
    )
    p.add_argument(
        "--allow-any-model",
        action="store_true",
        help="Permit a judge model outside the allowlist for this run.",
    )
    p.add_argument(
        "--allow-model-mix",
        action="store_true",
        help="Permit appending to an output root judged by a different model.",
    )
    p.add_argument(
        "--roles",
        type=str,
        choices=["both", "prev", "curr"],
        default="both",
        help=(
            "Which directions to judge. prev: prior-version facts against the current "
            "version's source text. curr: current-version facts against the prior version's."
        ),
    )
    p.add_argument(
        "--source-text",
        type=str,
        choices=["reference", "conclusion"],
        default="reference",
        help=(
            "What the judge reads as SOURCE TEXT: reference (default) is the other version's "
            "full review text; conclusion is only its authors' conclusions."
        ),
    )
    p.add_argument(
        "--prompt",
        type=str,
        choices=sorted(PROMPTS),
        default=DEFAULT_PROMPT,
        help=(
            "Judge prompt: the file of that name in track_change/prompts/ (default "
            "precision_gradepico). Add _fewshot for the few-shot variant."
        ),
    )
    p.add_argument("--doi-base", type=str, default=None, help="Run only this base DOI.")
    p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Output cap per call. Default 3000 for OpenAI, 16000 for Claude (whose always-on "
        "thinking counts toward it).",
    )
    p.add_argument(
        "--verbosity",
        type=str,
        default=None,
        choices=["low", "medium", "high"],
        help="OpenAI only; ignored for Claude.",
    )
    p.add_argument(
        "--reasoning-effort",
        type=str,
        default="low",
        choices=["none", "low", "medium", "high"],
        help=(
            "How much the judge reasons before answering. OpenAI: sent as reasoning.effort. "
            "Claude: low/medium/high go to output_config.effort; none turns thinking off "
            "(Haiku 5.5, Sonnet 5.5; not possible on Opus 5.5)."
        ),
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=(
            "Sampling temperature. Omit for the API default (1.0 for GPT; 1 is treated as the "
            "default). GPT at --reasoning-effort none only: reasoning efforts above none and "
            "Claude reject it, and the run stops rather than silently ignoring it."
        ),
    )
    p.add_argument("--no-json-schema", action="store_true", help="Disable structured output.")
    p.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Defaults to OPENAI_API_KEY, or ANTHROPIC_API_KEY for claude-* models "
        "(Entra ID login if unset).",
    )
    p.add_argument(
        "--endpoint",
        type=str,
        default=None,
        help="Defaults to OPENAI_ENDPOINT, or ANTHROPIC_ENDPOINT for claude-* models.",
    )
    p.add_argument("--limit", type=int, default=None, help="Cap facts judged (debug).")
    p.add_argument("--retry-errors", action="store_true", help="Re-judge failed rows.")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the job list and report its size without calling the judge.",
    )
    p.add_argument(
        "--summarize-only",
        action="store_true",
        help="Skip judging; rebuild fact_support.json from the existing JSONL.",
    )
    args = p.parse_args()
    claude = is_claude_model(args.judge_model)
    if args.temperature == 1.0:
        args.temperature = None  # GPT's API default, as in the gold-standard runs
    if args.temperature is not None:
        if claude:
            raise SystemExit("--temperature is not supported for Claude judges (they reject it).")
        if args.reasoning_effort != "none":
            raise SystemExit("--temperature needs --reasoning-effort none (reasoning efforts "
                             "above none reject temperature).")
    # Fail instead of quietly running at the default when a temperature was asked for.
    args.allow_temperature_drop = args.temperature is None
    if args.max_tokens is None:
        args.max_tokens = 16000 if claude else 3000

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_root / "fact_support_judgments.jsonl"
    json_path = out_root / "fact_support.json"

    if args.summarize_only:
        rows = read_jsonl(jsonl_path)
        write_json(rows, json_path)
        print(f"Wrote {json_path} from {len(rows)} stored rows")
        return

    if args.pairs_csv is not None:
        pairs, problems = load_pairs(Path(args.pairs_csv), args.source_text)
    else:
        pairs, problems = load_pairs_json(
            Path(args.current_json), Path(args.prior_json), args.source_text
        )
    only = (args.doi_base or "").strip() or None
    if only:
        pairs = [p for p in pairs if p["base_doi"] == only]
    for msg in problems:
        print(f"  SKIP {msg}")

    wanted_roles = {ROLE_PREV, ROLE_CURR} if args.roles == "both" else {args.roles}
    jobs = build_jobs(pairs, wanted_roles)
    if args.limit is not None:
        jobs = jobs[: max(0, int(args.limit))]

    existing = read_jsonl(jsonl_path)
    # The resume key does not include the prompt, so resuming under a different prompt would
    # silently reuse the other prompt's judgments. Rows from before --prompt existed used
    # the (now retired) comparison prompt.
    other_prompts = {r.get("prompt", "comparison") for r in existing} - {args.prompt}
    if other_prompts:
        sys.exit(
            f"{jsonl_path} holds judgments from prompt(s) {sorted(other_prompts)}, but this run "
            f"uses {args.prompt!r}. Use a different --output-root."
        )
    stored = {
        tuple(str(x) for x in r["resume_key"]): r
        for r in existing
        if isinstance(r.get("resume_key"), list)
    }
    if args.retry_errors:
        stored = {k: r for k, r in stored.items() if r.get("status") != STATUS_ERROR}
    remaining = sum(
        1
        for j in jobs
        if (TASK, j["base_doi"], j["fact_doi"], j["text_doi"], j["fact_id"]) not in stored
    )

    # Refuse before the first call if the deployment is unlisted, or if this output root was
    # judged by a different model.
    check_judge_model(args, existing)

    by_role = Counter(j["role"] for j in jobs)
    print(f"Judge: {args.judge_model} (reasoning {args.reasoning_effort}, temperature "
          f"{'API default' if args.temperature is None else args.temperature})")
    print(f"Prompt: {args.prompt}")
    print(f"{len(pairs)} review pairs -> {len(jobs)} facts "
          f"(prev={by_role[ROLE_PREV]}, curr={by_role[ROLE_CURR]}); "
          f"{len(jobs) - remaining} already judged, {remaining} to do")
    if args.dry_run:
        return

    from tqdm import tqdm  # type: ignore[import-not-found]

    judge: Judge | None = None
    with jsonl_path.open("a", encoding="utf-8") as out_f, tqdm(
        total=len(jobs), desc=f"{args.judge_model}"
    ) as bar:
        for job in jobs:
            resume_key = (
                TASK, job["base_doi"], job["fact_doi"], job["text_doi"], job["fact_id"],
            )
            if resume_key in stored:
                bar.update(1)
                continue

            if judge is None:
                judge = build_judge(args, labels_for(args.prompt))
            result = judge_one(
                judge, job["source_text"], job["atomic_fact"], args.max_tokens, args.prompt,
                temperature=args.temperature,
            )

            row: dict[str, Any] = {
                "task": TASK,
                "judge_model": args.judge_model,
                "reasoning_effort": args.reasoning_effort,
                "temperature": args.temperature,
                "prompt": args.prompt,
                "base_doi": job["base_doi"],
                "atomic_fact_source": job["fact_pub"],
                "atomic_fact": job["atomic_fact"],
                "source_text_source": job["text_pub"],
                "source_text": job["source_text"],
                "source_text_kind": job["source_text_kind"],
                "decision": result["decision"],
                "reason": result["reason"],
                "role": job["role"],
                "fact_id": job["fact_id"],
                "fact_index": job["fact_index"],
                "excerpts": result["excerpts"],
                "conclusion_changed": job["conclusion_changed"],
                "current_pubdate": job["current_pubdate"],
                "prior_pubdate": job["prior_pubdate"],
                "fact_doi": job["fact_doi"],
                "source_text_doi": job["text_doi"],
                "status": result["status"],
                "token_usage": result["token_usage"],
                "resume_key": list(resume_key),
            }
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()
            stored[resume_key] = row
            bar.update(1)

    rows = read_jsonl(jsonl_path)
    write_json(rows, json_path)

    counts = Counter(str(r.get("decision")) for r in rows)
    roles = Counter(r.get("role") for r in rows)
    print(f"\nWrote {jsonl_path} ({len(rows)} facts judged)")
    print(f"Wrote {json_path}")
    print("Decisions: " + ", ".join(f"{k}={v}" for k, v in counts.most_common()))
    print("By role: " + ", ".join(f"{k}={v}" for k, v in roles.most_common()))
    n_err = sum(1 for r in rows if r.get("status") == STATUS_ERROR)
    if n_err:
        print(f"{n_err} fact(s) failed to judge; re-run with --retry-errors.")


if __name__ == "__main__":
    main()
