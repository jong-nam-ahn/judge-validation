"""Build gold-standard files from SciConBench expert *precision* annotations.

Inputs:
  data/precision/factual_precision_annotations.json  - facts from LLM-generated conclusions,
                                                       judged against the Cochrane review text
  data/recall/factual_recall_annotations.json        - used only to recover each DOI's
                                                       LLM-generated conclusion (its reference_text)

Outputs (data/precision/):
  precision_gold.csv   - reference_doi, fact_index, annotator_verdict, agreement
                         (verdict = consensus label: A/B if they agree, else C;
                          agreement = not disagreed)
  precision_gold.json  - {doi: {doi, generated_conclusions, reference_text,
                                all_generated_facts}}, same layout as
                         data/current_changed.json minus publication date.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
HERE = DATA / "precision"  # outputs go here

precision = json.loads((HERE / "factual_precision_annotations.json").read_text())
recall = json.loads((DATA / "recall" / "factual_recall_annotations.json").read_text())

# --- (1) CSV ---------------------------------------------------------------
rows = sorted(precision, key=lambda r: (r["doi"], r["atomic_fact_index"]))
with open(HERE / "precision_gold.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["reference_doi", "fact_index", "annotator_verdict", "agreement"])
    for r in rows:
        w.writerow([r["doi"], r["atomic_fact_index"], r["consensus_label"], not r["disagreed"]])

# --- (2) JSON --------------------------------------------------------------
generated = defaultdict(set)  # recall task: reference_text is the LLM conclusion
for r in recall:
    generated[r["doi"]].add(r["reference_text"])

out = {}
for r in rows:
    doi = r["doi"]
    if doi not in out:
        gens = generated.get(doi, set())
        if len(gens) != 1:
            raise ValueError(f"{doi}: expected 1 generated conclusion, found {len(gens)}")
        out[doi] = {
            "doi": doi,
            "generated_conclusions": next(iter(gens)),
            "reference_text": r["reference_text"],
            "all_generated_facts": [],
        }
    elif out[doi]["reference_text"] != r["reference_text"]:
        raise ValueError(f"{doi}: inconsistent reference_text across facts")
    facts = out[doi]["all_generated_facts"]
    if r["atomic_fact_index"] != len(facts):
        raise ValueError(f"{doi}: non-contiguous fact index {r['atomic_fact_index']}")
    facts.append(r["fact"])

(HERE / "precision_gold.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

print(f"{len(rows)} facts, {len(out)} DOIs, "
      f"{sum(not r['disagreed'] for r in rows)} agreed / {sum(r['disagreed'] for r in rows)} tie-broken")
