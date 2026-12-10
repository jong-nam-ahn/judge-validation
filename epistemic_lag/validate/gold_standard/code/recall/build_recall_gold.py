"""Build gold-standard files from SciConBench expert *recall* annotations.

Recall direction: each fact comes from the actual Cochrane review (the DOI), and is judged
against the LLM-generated conclusion (the annotations' reference_text).

Input (data/recall/):
  factual_recall_annotations.json  - Cochrane facts judged against the LLM-generated
                                     conclusion

Outputs (data/recall/):
  recall_gold.csv   - reference_doi, fact_index, annotator_verdict, agreement
                      (verdict = consensus label: A/B if they agree, else C;
                       agreement = not disagreed)
  recall_gold.json  - {doi: {doi, generated_conclusions, all_cochrane_facts}}
"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "data" / "recall"

recall = json.loads((HERE / "factual_recall_annotations.json").read_text())
rows = sorted(recall, key=lambda r: (r["doi"], int(r["atomic_fact_index"])))

# --- (1) CSV ---------------------------------------------------------------
with open(HERE / "recall_gold.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["reference_doi", "fact_index", "annotator_verdict", "agreement"])
    for r in rows:
        w.writerow([r["doi"], int(r["atomic_fact_index"]), r["consensus_label"], not r["disagreed"]])

# --- (2) JSON --------------------------------------------------------------
out = {}
for r in rows:
    doi = r["doi"]
    if doi not in out:
        out[doi] = {
            "doi": doi,
            "generated_conclusions": r["reference_text"],  # the LLM conclusion
            "all_cochrane_facts": [],
        }
    elif out[doi]["generated_conclusions"] != r["reference_text"]:
        raise ValueError(f"{doi}: inconsistent generated conclusion across facts")
    facts = out[doi]["all_cochrane_facts"]
    if int(r["atomic_fact_index"]) != len(facts):
        raise ValueError(f"{doi}: non-contiguous fact index {r['atomic_fact_index']}")
    facts.append(r["fact"])

(HERE / "recall_gold.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

print(f"{len(rows)} facts, {len(out)} DOIs, "
      f"{sum(not r['disagreed'] for r in rows)} agreed / {sum(r['disagreed'] for r in rows)} tie-broken")
