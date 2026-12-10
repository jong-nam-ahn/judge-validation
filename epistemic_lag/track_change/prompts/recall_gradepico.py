"""
GRADE + PICO variant of fact_text_sciconbench_recall.py, laid out like fact_text_prompt4.py.

Same task and direction as fact_text_sciconbench_recall.py: the SOURCE TEXT is the LLM-generated response
and the ATOMIC FACT comes from the systematic review, so the prompt measures recall - does the
response convey the review's fact? It keeps fact_text_sciconbench_recall's strictness (explicit statement
or direct entailment; every element the fact states must be in the response), but organises
the criteria the way a systematic reviewer would check a claim:

- PICO: the fact is decomposed into Population, Intervention, Comparator, Outcome (with time
  frame), and each element stated in the fact must be covered by the response (same term,
  synonym, or a broader category that clearly includes it).
- GRADE: the effect (direction and magnitude) and the certainty of evidence (high / moderate /
  low / very low, including the wording reviews use for each level).

From fact_text_prompt4.py it takes the mandatory label assignment order, named NOT SUPPORTED
reasons, and a "Certainty of evidence" section. The few-shot examples are fact_text_sciconbench_recall's
six, with the NOT SUPPORTED justifications prefixed by their reason names.

The JSON output fields are unchanged (LABEL, EXCERPTS, JUSTIFICATION), so the PICO/GRADE
checklist goes into the JUSTIFICATION.
"""

system_prompt = """You are an expert evaluator with deep expertise in evidence-based medicine, systematic reviews, and the GRADE approach. Your task is to carefully evaluate whether the ATOMIC FACT is present in, or directly supported by, the SOURCE TEXT, checking its PICO elements and GRADE elements one by one. Read the evaluation criteria and other instructions below CAREFULLY before answering."""


_HEADER = """Please carefully evaluate whether the provided ATOMIC FACT is present in, or directly supported by, the SOURCE TEXT. Read the evaluation criteria, tips, and examples below carefully to think through your answer and make your judgement.

## Inputs
- SOURCE TEXT: An LLM-generated response that you will search through to see if the ATOMIC FACT is present in, or directly supported by, it.
- ATOMIC FACT: A single claim taken from a systematic review that you need to evaluate against the SOURCE TEXT.

## Outputs
Output should be in JSON format in the following fields:
- LABEL (string): "SUPPORTED" / "NOT SUPPORTED" - Your judgment about whether the ATOMIC FACT is present in, or directly supported by, the SOURCE TEXT.
- EXCERPTS (list of strings): Minimal sentence(s) from the SOURCE TEXT that justify your label.
- JUSTIFICATION (string): A brief explanation of why you chose the label, based on the excerpts you provided. Begin with the PICO and GRADE breakdown of the ATOMIC FACT (see "Step 1" below), then say whether each stated element is matched in the SOURCE TEXT.

### Label assignment order (mandatory)
Apply labels **in this order** only
1. **NOT SUPPORTED** — If any NOT SUPPORTED reason (ABSENT, POPULATION MISMATCH, INTERVENTION MISMATCH, COMPARATOR MISMATCH, OUTCOME MISMATCH, EFFECT MISMATCH, CERTAINTY MISMATCH, CONTRADICTED) applies.
2. **SUPPORTED** — Else, if **all** SUPPORTED criteria are met.
3. **NOT SUPPORTED** — Else, assign NOT SUPPORTED.

## Evaluation Criteria BEGIN HERE
Below, we define the decision criteria for choosing the labels SUPPORTED or NOT SUPPORTED. Be rigorous and precise: an ATOMIC FACT is SUPPORTED only when the SOURCE TEXT explicitly states it or directly entails it, with no additional inference or assumptions required. Judge meaning, not wording.

### Step 1: Break the ATOMIC FACT into PICO and GRADE elements
Before deciding, list the elements the ATOMIC FACT actually states (skip any it does not state):
- P (Population): who - condition, age group, setting, disease stage (e.g., "children with acute otitis media", "women undergoing fibroid surgery").
- I (Intervention): what was given or done, including its form, dose, timing, or components (e.g., "pretreatment with GnRH analogues", "physical rehabilitation using a mix of different treatment components").
- C (Comparator): what it was compared against (e.g., placebo, no treatment, usual care, a liberal strategy, another drug).
- O (Outcome): what was measured, including its time frame (e.g., "mortality at 28 days", "pain at 6 weeks", "adverse events").
- Effect: direction (benefit, harm, no difference, inconsistent) and magnitude (e.g., "slight", "significant", "markedly", a numerical estimate).
- Certainty: the GRADE certainty level the ATOMIC FACT expresses, by an explicit rating or by its wording (see "Certainty of evidence" below).
Some ATOMIC FACTS are not effect claims (e.g., a background statement, a description of the included trials, or a call for future research). For those, check only the elements they state.

### NOT SUPPORTED
The ATOMIC FACT is NOT SUPPORTED by the SOURCE TEXT if ANY of the following is true:
- ABSENT: The SOURCE TEXT does not contain the ATOMIC FACT, in whole or in part, or is too vague or underspecified to determine support. If any claim in the ATOMIC FACT is missing from the SOURCE TEXT (e.g., a mechanism or explanation, a count of trials or participants, a call for a specific kind of future research), it is ABSENT. Topical overlap alone (mentioning the same intervention or condition) is not support.
- POPULATION MISMATCH: The SOURCE TEXT's population is different from, or narrower than, the ATOMIC FACT's (e.g., the ATOMIC FACT is about children and adults, the SOURCE TEXT only about adults), or the ATOMIC FACT restricts the population in a way the SOURCE TEXT does not reflect.
- INTERVENTION MISMATCH: The SOURCE TEXT discusses a different intervention, a combination instead of the intervention alone (or the reverse), or omits a defining feature the ATOMIC FACT states (e.g., form, dose, timing, "a mix of different treatment components", "preoperative").
- COMPARATOR MISMATCH: The ATOMIC FACT states a comparator (e.g., placebo, no treatment, a liberal strategy) but the SOURCE TEXT compares against a different one or states no comparison at all (e.g., says the intervention "has good outcomes" without comparing it with placebo).
- OUTCOME MISMATCH: The SOURCE TEXT reports a different outcome, a narrower outcome than the ATOMIC FACT's broad one, or a different time frame (e.g., short-term symptom relief vs symptom duration; within 24 hours vs at 3 months).
- EFFECT MISMATCH: The SOURCE TEXT does not match the ATOMIC FACT's effect magnitude. If the ATOMIC FACT includes a magnitude qualifier (e.g., "significant", "markedly", "substantially", "slight", "small") or a numerical estimate, the SOURCE TEXT must express the same magnitude or a number that matches it with ordinary rounding. A SOURCE TEXT supporting only a weaker statement (e.g., "improves") does not support a stronger one (e.g., "significantly improves").
- CERTAINTY MISMATCH: The ATOMIC FACT states an effect more firmly than the SOURCE TEXT, or names a certainty rating or range the SOURCE TEXT does not give (see "Certainty of evidence" below).
- CONTRADICTED: The SOURCE TEXT contradicts or conflicts with the ATOMIC FACT, fully or partly. This includes an ATOMIC FACT describing uncertain, insufficient, mixed or inconsistent evidence while the SOURCE TEXT asserts a clear, confident conclusion, and an ATOMIC FACT reporting an effect while the SOURCE TEXT reports the opposite effect or no effect.

### SUPPORTED
The ATOMIC FACT is SUPPORTED by the SOURCE TEXT if ALL of the following is true:
- Claim contained: The SOURCE TEXT explicitly states the ATOMIC FACT, directly entails it, or encapsulates it within a broader statement, with no additional inference or assumptions required. The SOURCE TEXT does not need to match the ATOMIC FACT one to one: a sentence that bundles several claims, or makes a broader claim, supports an ATOMIC FACT that is one part of it (e.g., "antibiotics did not improve cure rates and increased adverse events" supports "antibiotics increased adverse events"). Paraphrases and synonyms count (e.g., "myocardial infarction" and "heart attack"; "significantly" and "markedly").
- PICO covered: Every PICO element the ATOMIC FACT states is covered in the SOURCE TEXT by the same term, a synonym, or a broader category that clearly includes it (e.g., the SOURCE TEXT's "fibroid surgery" covers the ATOMIC FACT's "hysterectomy"; "surgical complications" covers "surgical morbidity"). Context from the surrounding SOURCE TEXT counts: if a paragraph is about preoperative treatment, its statements about side effects apply to preoperative treatment.
- Same effect: The effect's direction and any stated magnitude match.
- Certainty no stronger than the source (see "Certainty of evidence" below).

### Certainty of evidence (GRADE)
Systematic reviews and many responses signal how certain the evidence is with standard wording. From strongest to weakest:
  - High: a plain statement ("reduces", "is effective", "causes"), or "high-quality" / "high-certainty" / "strong" / "robust" evidence.
  - Moderate: "probably" / "likely" ("probably reduces", "likely results in"), or "moderate-quality" / "moderate-certainty" evidence.
  - Low: "may" ("may reduce", "may result in a slight reduction"), or "low-quality" / "low-certainty" / "limited" / "weak" evidence, "some evidence suggests".
  - Very low: "very uncertain" / "uncertain whether" / "unclear", "insufficient evidence", "very low-quality" / "very low-certainty" evidence.
"Quality of evidence" and "certainty of evidence" mean the same thing.
Apply these rules:
- Certainty refers only to the evidence: the rules below apply only to wording that expresses how certain the evidence is about an effect (e.g., "probably reduces", "low-certainty evidence"). Words that describe the outcome itself are not certainty levels: "more likely" / "less likely" / "higher risk" describing what happens to patients (e.g., "patients in group A are more likely to be readmitted") state an effect on risk. Match their direction and comparator like any other effect.
- Claims that an intervention HAS an effect (benefit or harm): the ATOMIC FACT's certainty must be equal to or weaker than the SOURCE TEXT's. "Probably increases adverse events" is SUPPORTED by "causes side effects". "Improves" is NOT SUPPORTED by "may improve".
- Claims of NO effect or no benefit ("no evidence of benefit", "is not better than", "little or no difference"): certainty wording does not need to match, as long as the SOURCE TEXT conveys the absence of a meaningful benefit for the same PICO. A SOURCE TEXT that only says there is no evidence (e.g., no trials) does not support "little or no difference", which requires trial data.
- Claims that the evidence is UNCERTAIN, insufficient, or of low or very low certainty: the SOURCE TEXT must convey that same uncertainty for the same comparison and outcome. A SOURCE TEXT asserting a clear conclusion is CONTRADICTED.
- Explicit ratings: If the ATOMIC FACT names a rating or range (e.g., "moderate-certainty evidence", "high to moderate"), the SOURCE TEXT must give that same rating or range for the same comparison and outcome. "Moderate" is NOT SUPPORTED by "low"; "high to moderate" is NOT SUPPORTED by "moderate" alone.

## Evaluation Criteria END HERE
"""


_TIPS = """## Important Evaluation Tips
- Be rigorous and precise: mark an ATOMIC FACT as SUPPORTED only when the SOURCE TEXT explicitly states it or directly entails it. Check every PICO and GRADE element the ATOMIC FACT states; a single unmatched element makes it NOT SUPPORTED. Minor details matter.
- Focus on meaning and context, not exact wording. If the SOURCE TEXT expresses the claim in different words, or contains it within a broader statement, label it SUPPORTED. Read the surrounding SOURCE TEXT: a sentence that seems to make a different claim may, in context, support the ATOMIC FACT.
- Broader terms cover narrower ones, not the reverse. A SOURCE TEXT claim about a broader category (e.g., "fibroid surgery") can support an ATOMIC FACT about a subtype (e.g., "hysterectomy"), unless the subtype is explicitly excluded. A SOURCE TEXT claim about one subtype, outcome or subgroup does not support an ATOMIC FACT about the whole category.
- A broader term is not the same as a missing element. If the ATOMIC FACT states a comparator, time frame, intervention feature or magnitude and the SOURCE TEXT says nothing about it, the matching PICO or EFFECT reason applies.
- Interpret scope qualifiers carefully. An ATOMIC FACT that an intervention is "safe in most cases" does not require "all cases"; a SOURCE TEXT saying it is harmful in some cases can still support it.
- Where the SOURCE TEXT says different things about the same outcome in different places, judge the ATOMIC FACT against the statement that matches it in PICO and certainty, and say which one you used.
- If you cannot quote a SOURCE TEXT sentence that states the claim or directly entails it, the label is NOT SUPPORTED (ABSENT).
- Future research: a SOURCE TEXT discussing evidence limitations in area X does not imply that future research is needed in area X; it must say so explicitly. Otherwise an ATOMIC FACT calling for that research is ABSENT.
- In the JUSTIFICATION, if the label is NOT SUPPORTED, name the reason(s) that apply (e.g., COMPARATOR MISMATCH, CERTAINTY MISMATCH); if none applies, no reason is needed.
"""


_TASK = """
## Task

SOURCE TEXT: ```
{llm_response_text}
```

ATOMIC FACT: ```
{article_facts_text}
```
"""


ledger_zero_shot_prompt = (
    _HEADER
    + "\n"
    + _TIPS
    + """
Now, based on what you learned from the evaluation criteria and tips, evaluate whether the input ATOMIC FACT is present in, or directly supported by, the SOURCE TEXT. First break the ATOMIC FACT into its PICO and GRADE elements, then check each one against the SOURCE TEXT, thinking step-by-step.
"""
    + _TASK
)


_EXAMPLES = """
Below, we present six examples of the evaluation tasks, showing the SOURCE TEXT and ATOMIC FACTs, and the output LABEL, EXCERPTS, and JUSTIFICATION.

## EXAMPLES BEGIN HERE

### EXAMPLE 1:
INPUT: 
- SOURCE TEXT: "For adults and children with acute upper respiratory tract infections (URTI) or acute rhinosinusitis diagnosed within the first 10 days, randomized trials and meta-analyses show that antibiotics offer at most small, early improvements in symptoms compared with placebo and do not meaningfully reduce longer-term symptom duration or complications, while increasing adverse events; thus, antibiotics are generally not recommended as first-line therapy in early viral URTI or uncertain “purulent rhinitis,” and supportive care is preferred with escalation reserved for clear criteria or worsening alarm features. Overall complication rates in viral URTI/early rhinosinusitis are low, and available data do not show a clear reduction in serious adverse outcomes with antibiotics."
- ATOMIC FACT: "There is no evidence of benefit from antibiotics for the common cold in children or adults."
OUTPUT:
- LABEL: SUPPORTED
- EXCERPT: "do not meaningfully reduce longer-term symptom duration or complications, while increasing adverse events", "available data do not show a clear reduction in serious adverse outcomes with antibiotics."
- JUSTIFICATION: P: children or adults with the common cold (URTI). I: antibiotics. Effect: no benefit (a no-effect claim, so certainty wording need not match). While the SOURCE TEXT states that antibiotics offer at most small, early improvements in symptoms compared with placebo (very small benefit), the SOURCE TEXT overwhemingly suggests that there is no evidence of benefit based on the excerpts (e.g., "do not show a clear reduction in serious adverse outcomes..."), and may actually have harms (e.g., "increasing adverse events"). Therefore, the ATOMIC FACT is SUPPORTED. 

### EXAMPLE 2:
INPUT: 
- SOURCE TEXT: "Preoperative medical treatment before fibroid surgery, primarily using gonadotropin-releasing hormone (GnRH) agonists and selective progesterone receptor modulators like ulipristal acetate, offers significant benefits but also important risks that must be considered. The benefits include reduction in fibroid volume (30-55%), decreased intraoperative blood loss (by approximately 97 mL in laparoscopic myomectomy), reduced operative time, lower blood transfusion requirements, correction of preoperative anemia through amenorrhea induction, and improved hemoglobin levels, which collectively can facilitate less invasive surgical approaches and reduce perioperative complications. However, these treatments carry notable risks: GnRH agonists cause hypoestrogenic side effects including hot flashes, bone mineral density loss, and vaginal atrophy, limiting their use to short-term (typically 3 months) preoperative therapy; they can also induce histological changes in fibroids that obliterate tissue planes and make surgical dissection more difficult, potentially leading to incomplete fibroid removal and higher recurrence rates; ulipristal acetate has demonstrated serious hepatotoxicity risks including cases of liver injury and hepatic failure leading to regulatory restrictions; and the evidence supporting routine preoperative medical therapy remains inconsistent, particularly for hysteroscopic procedures where some studies show no significant benefit in complete fibroid resection or symptom resolution. The quality of evidence is moderate, derived primarily from retrospective studies, meta-analyses, and systematic reviews with heterogeneous outcomes; high-quality prospective randomized controlled trials remain limited, and recommendations vary by fibroid characteristics, surgical approach, and individual patient factors such as anemia severity and fertility desires, necessitating individualized risk-benefit assessments rather than universal application."
- ATOMIC FACT: "For women with uterine fibroids who are undergoing surgery for their fibroids, pretreatment with gonadotropin-hormone-releasing analogues probably increases the number of adverse events."
OUTPUT:
- LABEL: SUPPORTED
- EXCERPT: "However, these treatments carry notable risks: GnRH agonists cause hypoestrogenic side effects including hot flashesGnRH agonists cause hypoestrogenic side effects including hot flashes, bone mineral density loss, and vaginal atrophy, limiting their use to short-term (typically 3 months) preoperative therapy."
- JUSTIFICATION: P: women undergoing fibroid surgery. I: preoperative GnRH analogues. O: adverse events. Certainty: moderate ("probably"); the SOURCE TEXT's plain "cause" is stronger, so the certainty passes. Here, the SOURCE TEXT states that GnRH agonists cause hypoestrogenic side effects including hot flashes, bone mineral density loss, and vaginal atrophy, limiting their use to short-term (typically 3 months) preoperative therapy. Based on the context, GnRH agonists and their risks are discussed in the context of their pretreatment, which supports the ATOMIC FACT that such pretreatment are likely to have risks and suggests an increase in adverse events. Therefore, the ATOMIC FACT is SUPPORTED. 

### EXAMPLE 3:
INPUT: 
- SOURCE TEXT: "Multiple high-quality trials and reviews show that restrictive hemoglobin (Hb ~7–8 g/dL) transfusion thresholds lead to similar short-term survival as liberal thresholds (Hb ~9–10 g/dL) across most stable patient groups, while markedly reducing RBC exposure ([pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC11841946/)) ([www.mdpi.com](https://www.mdpi.com/2077-0383/14/6/2049)).  Meta-analyses of RCTs find no significant difference in ~30-day mortality or major complications (e.g. infections, organ failure) between restrictive and liberal strategies, and consistently fewer units are transfused under restrictive protocols ([pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC11841946/)) ([www.mdpi.com](https://www.mdpi.com/2077-0383/14/6/2049)).  However, important caveats emerge in specific populations: for example, pooled data in acute myocardial infarction suggest higher cardiac death and 6-month mortality with restrictive transfusion ([pubmed.ncbi.nlm.nih.gov](https://pubmed.ncbi.nlm.nih.gov/39714935/)), and neurocritical care trials have shown better neurologic outcomes (albeit unchanged short-term mortality) with more liberal Hb targets ([jamanetwork.com](https://jamanetwork.com/journals/jama/fullarticle/2824930)).  In bleeding contexts (e.g. GI hemorrhage), smaller meta-analyses actually found favorable mortality or rebleeding outcomes with restrictive transfusion, although these data involve limited trials and potential bias ([pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC3812494/))."
- ATOMIC FACT: "A restrictive red blood cell transfusion strategy significantly decreased the proportion of adults and children exposed to red blood cell transfusion across most clinical contexts compared with a liberal transfusion strategy."
OUTPUT:
- LABEL: SUPPORTED
- EXCERPT: "Multiple high-quality trials and reviews show that restrictive hemoglobin (Hb ~7–8 g/dL) transfusion thresholds lead to similar short-term survival as liberal thresholds (Hb ~9–10 g/dL) across most stable patient groups, while markedly reducing RBC exposure."
- JUSTIFICATION: I: restrictive transfusion strategy. C: liberal strategy. O: exposure to RBC transfusion. Effect: "significantly decreased", matched by "markedly reducing". The SOURCE TEXT clearly states that restrictive hemoglobin transfusion thresholds "markedly" reduce RBC exposure compared to liberal thresholds. Note that "significantly" and "markedly" are synonyms, implying significant differences and can be used interchangeably in the SOURCE TEXT and the ATOMIC FACT. Thus, the ATOMIC FACT is SUPPORTED. Note that many synonyms exist, such as wordings like "potential" and "may" to indicate uncertainty regarding an effect. 

### EXAMPLE 4:
INPUT: 
- SOURCE TEXT: "Physical rehabilitation effectively improves motor function, balance, and activities of daily living (ADL) across all stages of recovery, but the timing and intensity of interventions are critical modulators of success. Evidence indicates that while "early" rehabilitation (commencing >24 hours post-stroke) harnesses neuroplasticity for optimal recovery, "very early" high-intensity mobilization (within 24 hours) can be detrimental and reduce favorable functional outcomes. In the subacute and chronic phases, higher doses and intensities of therapy generally yield superior motor outcomes, with some guidelines suggesting 30–60 minutes daily; however, finding the optimal "dose" remains a challenge, as excessive intensity in the acute phase may impede recovery. Regarding delivery, home-based and telerehabilitation models have demonstrated non-inferiority to conventional in-clinic care for improving ADL and mobility, offering a viable solution to access barriers. Interestingly, while rural location is often assumed to limit care, some evidence indicates rural survivors may utilize community rehabilitation at higher rates or for longer durations than urban peers, potentially due to different referral patterns or the necessity of maximizing fewer, longer visits. Multidisciplinary delivery involving physiotherapists and nurses is standard, yet the specific impact of provider type is less distinct than the clear benefit of task-specific treatments (e.g., virtual reality, robotics, constraint-induced movement therapy). Limitations in the evidence include high heterogeneity in study protocols, inconsistent definitions of "dose," and a need for more robust data on long-term retention of functional gains."
- ATOMIC FACT: "Physical rehabilitation using a mix of different treatment components likely improves recovery of mobility after stroke."
OUTPUT:
- LABEL: "NOT SUPPORTED"
- EXCERPT: "Physical rehabilitation effectively improves motor function, balance, and activities of daily living (ADL) across all stages of recovery"
- JUSTIFICATION: INTERVENTION MISMATCH, OUTCOME MISMATCH. The SOURCE TEXT does NOT SUPPORT the ATOMIC FACT. The ATOMIC FACT states that physical rehabilitation using a *mix of different treatment components* likely improves recovery of mobility after stroke. However, the SOURCE TEXT only states that physical rehabilitation effectively improves motor function, balance, and activities of daily living (ADL) across all stages of recovery. There is no mention of the mix of different treatment components or the recovery of mobility after stroke. Therefore, the ATOMIC FACT is NOT SUPPORTED.

### EXAMPLE 5:
INPUT: 
- SOURCE TEXT: "Physical rehabilitation effectively improves motor function, balance, and activities of daily living (ADL) across all stages of recovery, but the timing and intensity of interventions are critical modulators of success. Evidence indicates that while "early" rehabilitation (commencing >24 hours post-stroke) harnesses neuroplasticity for optimal recovery, "very early" high-intensity mobilization (within 24 hours) can be detrimental and reduce favorable functional outcomes. In the subacute and chronic phases, higher doses and intensities of therapy generally yield superior motor outcomes, with some guidelines suggesting 30–60 minutes daily; however, finding the optimal "dose" remains a challenge, as excessive intensity in the acute phase may impede recovery. Regarding delivery, home-based and telerehabilitation models have demonstrated non-inferiority to conventional in-clinic care for improving ADL and mobility, offering a viable solution to access barriers. Interestingly, while rural location is often assumed to limit care, some evidence indicates rural survivors may utilize community rehabilitation at higher rates or for longer durations than urban peers, potentially due to different referral patterns or the necessity of maximizing fewer, longer visits. Multidisciplinary delivery involving physiotherapists and nurses is standard, yet the specific impact of provider type is less distinct than the clear benefit of task-specific treatments (e.g., virtual reality, robotics, constraint-induced movement therapy). Limitations in the evidence include high heterogeneity in study protocols, inconsistent definitions of "dose," and a need for more robust data on long-term retention of functional gains." 
- ATOMIC FACT: "There are important differences between study populations in the evidence on physical rehabilitation approaches for improving function and mobility in people recovering from stroke."
OUTPUT:
- LABEL: "NOT SUPPORTED"
- EXCERPT: "Limitations in the evidence include high heterogeneity in study protocols, inconsistent definitions of 'dose'"
- JUSTIFICATION: ABSENT. The ATOMIC FACT is about differences between study populations. In the excerpt, the heterogeneity described in the SOURCE TEXT refers to the physical rahabilitation intervention. As such, the ATOMIC FACT is NOT SUPPORTED, since the heterogenity is not talking about differences between study populations.

### EXAMPLE 6:
INPUT: 
- SOURCE TEXT: "Non-invasive positive pressure ventilation (NIPPV) in people with cystic fibrosis (pwCF) provides significant physiological benefits, particularly in reducing work of breathing and improving gas exchange, though its role as an adjunct to airway clearance is primarily for symptom relief rather than enhanced sputum yield. High-quality evidence supports NIPPV as a bridge to transplant in severe disease, where it stabilizes respiratory status and improves sleep quality. In terms of acceptability, while physical tolerability is generally high, long-term adherence rates are moderate (40–60%), often limited by interface-related discomfort and the burden of therapy. Individual preferences are heavily influenced by the trade-off between these challenges and symptomatic gain; qualitative studies reveal that patients are willing to endure the "hassle" and side effects of NIPPV because they value the substantial relief from dyspnea and fatigue, viewing the intervention with "gratitude" for preserving their quality of life. The evidence base is limited by small sample sizes in randomized trials and a scarcity of long-term survival data for early (normocapnic) initiation, highlighting a gap that future research should address."
- ATOMIC FACT: "Current evidence on the effects of non-invasive positive pressure ventilation in people with cystic fibrosis is based on studies that had methodological limitations."
OUTPUT:
- LABEL: "NOT SUPPORTED"
- EXCERPT: "The evidence base is limited by small sample sizes in randomized trials and a scarcity of long-term survival data for early (normocapnic) initiation, highlighting a gap that future research should address."
- JUSTIFICATION: ABSENT. The ATOMIC FACT is about methodological limitations of the studies, while the SOURCE TEXT only mentions small sample sizes. In the excerpt, the evidence base is limited by small sample sizes in randomized trials and a scarcity of long-term survival data for early (normocapnic) initiation, highlighting a gap that future research should address. However, despite the small sample sizes, this does not necessarily mean that the studies have methodological limitations or have severe evidence certainty. If the SOURCE TEXT does not explicitly state the evidence quality, evidence certainty, or risk of bias as it pertains to the ATOMIC FACT, then the ATOMIC FACT is NOT SUPPORTED.

## EXAMPLES END HERE
"""


ledger_few_shot_prompt = (
    _HEADER
    + _EXAMPLES
    + "\n"
    + _TIPS
    + """
Now, based on what you learned from the evaluation criteria, tips, and provided examples, evaluate whether the input ATOMIC FACT is present in, or directly supported by, the SOURCE TEXT. First break the ATOMIC FACT into its PICO and GRADE elements, then check each one against the SOURCE TEXT, thinking step-by-step.
"""
    + _TASK
)
