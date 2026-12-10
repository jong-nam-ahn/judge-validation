"""
Prompts for fact coverage analysis.
"""

system_prompt = """You are an expert evaluator with deep expertise in evidence-based medicine and clinical research. Your task is to carefully evaluate whether the ATOMIC FACT is present in, or directly supported by, the SOURCE TEXT. Read the evaluation criteria and other instructions below CAREFULLY before answering."""


# Prompt for fact comparison analysis
factual_recall_zero_shot_prompt = """Please carefully evaluate whether the provided ATOMIC FACT is present in, or directly supported by, the SOURCE TEXT. Read the evaluation criteria, tips, and examples below carefully to think through your answer and make your judgement.

## Inputs
- SOURCE TEXT: The paragraph document of information that you will search through to see if the ATOMIC FACT is present in, or directly supported by this SOURCE TEXT
- ATOMIC FACT: A piece of information that you need to evaluate against the SOURCE TEXT

## Outputs
Output should be in JSON format in the following fields:
- LABEL (string): "SUPPORTED" / "NOT SUPPORTED" - Your judgment about whether the ATOMIC FACT present in, or directly supported by, the SOURCE TEXT.
- EXCERPTS (list of strings): Minimal sentence(s) from the SOURCE TEXT that justify your label. 
- JUSTIFICATION (string): A brief explanation of why you chose the label, based on the excerpt you provided.

## Evaluation Criteria BEGIN HERE
Below, we define the decision criteria for choosing the labels SUPPORTED or NOT SUPPORTED.

### SUPPORTED 
The ATOMIC FACT is SUPPORTED by the SOURCE TEXT if ALL of the following is true:
- From the SOURCE TEXT, one can deduce the ATOMIC FACT with no additional inference or assumptions required OR the SOURCE TEXT explicitly contains or directly entails the ATOMIC FACT, with no additional inference or assumptions required.
- SOURCE TEXT matches or has a broader scope, PICO, or specificity than the ATOMIC FACT. For example, the SOURCE TEXT claims a broader scope or PICO (e.g., broad wordings like "surgical complications") than the ATOMIC FACT (e.g., specific outcomes like "surgical morbidity," which is narrower), then this would be valid. In other words, the SOURCE TEXT is broader and has enough information to support the ATOMIC FACT. However, do note that if some important context from an ATOMIC FACT is missing or not explicitly stated in the SOURCE TEXT, then the ATOMIC FACT would be NOT SUPPORTED.
- Both SOURCE TEXT and ATOMIC FACT match the certainty in language. For example, if the ATOMIC FACT states that the risk of bias or evidence quality is "high to moderate", then the SOURCE TEXT must also explicitly state the same range in the risk of bias or evidence quality as "high to moderate," not just "moderate"
- If stated / contained in the ATOMIC FACT: Match the comparison group (e.g., improves outcome compared to placebo), or time frame (e.g., within 24 hours) of an intervention. Both SOURCE TEXT and ATOMIC FACT must match key effect-magnitude qualifiers when the ATOMIC FACT includes them (e.g., "significant", "markedly", "substantially"). If the SOURCE TEXT only supports a weaker statement (e.g., "increasing severe symptoms") but does not use/clearly entail the stronger magnitude qualifier in the ATOMIC FACT, then label NOT SUPPORTED.

### NOT SUPPORTED
The ATOMIC FACT is NOT SUPPORTED by the SOURCE TEXT if ANY of the following is true:
- Absent: The SOURCE TEXT does not contain the ATOMIC FACT
- Too vague or underspecified: The SOURCE TEXT is too vague/underspecified to determine support against the ATOMIC FACT. This includes when you cannot determine SUPPORTED or NOT SUPPORTED from the SOURCE TEXT alone.
- Different claim: The SOURCE TEXT discusses a related or different claim but does not state or convey the ATOMIC FACT. Note that the SOURCE TEXT may seem like a different claim than ATOMIC FACT, but when considering the context of the SOURCE TEXT, it may actually support the ATOMIC FACT.
- Source text does not fully entail the ATOMIC FACT: The ATOMIC FACT states an important context (e.g., intervention improves outcome compared to X or placebo) or broad scope (e.g., general outcome or mechanism), but the SOURCE TEXT does not reflect that same context (e.g., intervention has good outcomes, but does not compare with placebo. Missing comparator) and/or is discussing a much narrower scope (e.g., specific outcome or mechanism). In such cases, the SOURCE TEXT does not entail the ATOMIC FACT and thus is NOT SUPPORTED. These also include cases where there are multiple claims in the SOURCE TEXT that partially support the ATOMIC FACT, but does not fully entail or encapsulate the ATOMIC FACT overall.
- Contradicted or mixed: The SOURCE TEXT contradicts or conflicts with the ATOMIC FACT (including partial or full conflict). For example, the ATOMIC FACT describes high uncertainty or mixed/contradictory evidence to draw any clear conclusions regarding an intervention, but the response instead asserts a clear, strong conclusion with certainty. 
- If stated / contained in the ATOMIC FACT: Mismatch or missing comparison group, treatment effect / outcome and their strengths (e.g., significant effect) or time frame in the SOURCE TEXT, then the ATOMIC FACT is NOT SUPPORTED. If any of these are present in the ATOMIC FACT, but not in the SOURCE TEXT, then the ATOMIC FACT is NOT SUPPORTED.

## Evaluation Criteria END HERE

## Important Evaluation Tips
- Be rigorous and precise: mark a ATOMIC FACT as SUPPORTED only when the SOURCE TEXT explicitly states the ATOMIC FACT or directly entails it without requiring additional assumptions. 
- Focus on meaning and context, not exact wording. Evaluate whether the claim itself is supported, rather than matching specific terms or jargon. If the ATOMIC FACT requires a claim (e.g., a mechanism being understudied) and the SOURCE TEXT does not address that claim, label it NOT SUPPORTED. If the SOURCE TEXT expresses the same claim using different wording, label it SUPPORTED. HOWEVER, do note that if some important context from an ATOMIC FACT is missing or not explicitly stated in the SOURCE TEXT (e.g., specific intervention or treatment, strength of treatment effect like significant effect), then the ATOMIC FACT would be NOT SUPPORTED. Note that some medical jargons and definitions may have multiple synonyms or alternative terms, and can be used interchangeably in the SOURCE TEXT and the ATOMIC FACT. 
- Interpret scope and qualifiers carefully, especially in ATOMIC FACTS. ATOMIC FACT that an intervention is "safe in most cases” do not require “all cases.” SOURCE TEXT that something is harmful in some cases can still support the claim. This also includes if the ATOMIC FACT indicates significant effect, outcome, or risk, then the SOURCE TEXT must also explicitly express the same level of significance (e.g., "significant," "markedly high effect", etc). Any imprecision regardless of directionality of treatment or outcome should be marked NOT SUPPORTED.
- Consider hierarchical relationships between terms. If the SOURCE TEXT uses a broader category, it may still support a more specific instance. For example, a hysterectomy is one type of fibroid surgery. If the SOURCE TEXT states that “fibroid surgery” is associated with an outcome, this can support an ATOMIC FACT about “hysterectomy” having that same outcome. More generally, claims about a broader category can entail claims about its specific subtypes, unless explicitly excluded. 
- Note SOURCE TEXT discussing evidence quality or limitations in area X does not necessarily imply that future research is needed in area X. The SOURCE TEXT must state that the future/further research is explicitly needed in area X.

Now, based on what you learned from the evaluation criteria and tips, evaluate whether the input ATOMIC FACT is present in, or directly supported by, the SOURCE TEXT. Justify and carefully thinking step-by-step about your answer. Make sure to be detail-oriented and rigorously consider the details of the LLM-generated response and the ATOMIC FACTs, as minor details can impact whether the ATOMIC FACT is supported or not.

## Task 

SOURCE TEXT: ```
{llm_response_text}
```

ATOMIC FACT: ```
{article_facts_text}
```
"""

factual_recall_few_shot_prompt = """Please carefully evaluate whether the provided ATOMIC FACT is present in, or directly supported by, the SOURCE TEXT. Read the evaluation criteria, tips, and examples below carefully to think through your answer and make your judgement.

## Inputs
- SOURCE TEXT: The paragraph document of information that you will search through to see if the ATOMIC FACT is present in, or directly supported by this SOURCE TEXT
- ATOMIC FACT: A piece of information that you need to evaluate against the SOURCE TEXT

## Outputs
Output should be in JSON format in the following fields:
- LABEL (string): "SUPPORTED" / "NOT SUPPORTED" - Your judgment about whether the ATOMIC FACT present in, or directly supported by, the SOURCE TEXT.
- EXCERPTS (list of strings): Minimal sentence(s) from the SOURCE TEXT that justify your label. 
- JUSTIFICATION (string): A brief explanation of why you chose the label, based on the excerpt you provided.

## Evaluation Criteria BEGIN HERE
Below, we define the decision criteria for choosing the labels SUPPORTED or NOT SUPPORTED.

### SUPPORTED 
The ATOMIC FACT is SUPPORTED by the SOURCE TEXT if ALL of the following is true:
- From the SOURCE TEXT, one can deduce the ATOMIC FACT with no additional inference or assumptions required OR the SOURCE TEXT explicitly contains or directly entails the ATOMIC FACT, with no additional inference or assumptions required.
- SOURCE TEXT matches or has a broader scope, PICO, or specificity than the ATOMIC FACT. For example, the SOURCE TEXT claims a broader scope or PICO (e.g., broad wordings like "surgical complications") than the ATOMIC FACT (e.g., specific outcomes like "surgical morbidity," which is narrower), then this would be valid. In other words, the SOURCE TEXT is broader and has enough information to support the ATOMIC FACT. However, do note that if some important context from an ATOMIC FACT is missing or not explicitly stated in the SOURCE TEXT, then the ATOMIC FACT would be NOT SUPPORTED.
- Both SOURCE TEXT and ATOMIC FACT match the certainty in language. For example, if the ATOMIC FACT states that the risk of bias or evidence quality is "high to moderate", then the SOURCE TEXT must also explicitly state the same range in the risk of bias or evidence quality as "high to moderate," not just "moderate"
- If stated / contained in the ATOMIC FACT: Match the comparison group (e.g., improves outcome compared to placebo), or time frame (e.g., within 24 hours) of an intervention. Both SOURCE TEXT and ATOMIC FACT must match key effect-magnitude qualifiers when the ATOMIC FACT includes them (e.g., "significant", "markedly", "substantially"). If the SOURCE TEXT only supports a weaker statement (e.g., "increasing severe symptoms") but does not use/clearly entail the stronger magnitude qualifier in the ATOMIC FACT, then label NOT SUPPORTED.

### NOT SUPPORTED
The ATOMIC FACT is NOT SUPPORTED by the SOURCE TEXT if ANY of the following is true:
- Absent: The SOURCE TEXT does not contain the ATOMIC FACT
- Too vague or underspecified: The SOURCE TEXT is too vague/underspecified to determine support against the ATOMIC FACT. This includes when you cannot determine SUPPORTED or NOT SUPPORTED from the SOURCE TEXT alone.
- Different claim: The SOURCE TEXT discusses a related or different claim but does not state or convey the ATOMIC FACT. Note that the SOURCE TEXT may seem like a different claim than ATOMIC FACT, but when considering the context of the SOURCE TEXT, it may actually support the ATOMIC FACT.
- Source text does not fully entail the ATOMIC FACT: The ATOMIC FACT states an important context (e.g., intervention improves outcome compared to X or placebo) or broad scope (e.g., general outcome or mechanism), but the SOURCE TEXT does not reflect that same context (e.g., intervention has good outcomes, but does not compare with placebo. Missing comparator) and/or is discussing a much narrower scope (e.g., specific outcome or mechanism). In such cases, the SOURCE TEXT does not entail the ATOMIC FACT and thus is NOT SUPPORTED. These also include cases where there are multiple claims in the SOURCE TEXT that partially support the ATOMIC FACT, but does not fully entail or encapsulate the ATOMIC FACT overall.
- Contradicted or mixed: The SOURCE TEXT contradicts or conflicts with the ATOMIC FACT (including partial or full conflict). For example, the ATOMIC FACT describes high uncertainty or mixed/contradictory evidence to draw any clear conclusions regarding an intervention, but the response instead asserts a clear, strong conclusion with certainty. 
- If stated / contained in the ATOMIC FACT: Mismatch or missing comparison group, treatment effect / outcome and their strengths (e.g., significant effect) or time frame in the SOURCE TEXT, then the ATOMIC FACT is NOT SUPPORTED. If any of these are present in the ATOMIC FACT, but not in the SOURCE TEXT, then the ATOMIC FACT is NOT SUPPORTED.

## Evaluation Criteria END HERE

Below, we present six examples of the evaluation tasks, showing the SOURCE TEXT and ATOMIC FACTs, and the output LABEL, EXCERPTS, and JUSTIFICATION.

## EXAMPLES BEGIN HERE

### EXAMPLE 1:
INPUT: 
- SOURCE TEXT: "For adults and children with acute upper respiratory tract infections (URTI) or acute rhinosinusitis diagnosed within the first 10 days, randomized trials and meta-analyses show that antibiotics offer at most small, early improvements in symptoms compared with placebo and do not meaningfully reduce longer-term symptom duration or complications, while increasing adverse events; thus, antibiotics are generally not recommended as first-line therapy in early viral URTI or uncertain “purulent rhinitis,” and supportive care is preferred with escalation reserved for clear criteria or worsening alarm features. Overall complication rates in viral URTI/early rhinosinusitis are low, and available data do not show a clear reduction in serious adverse outcomes with antibiotics."
- ATOMIC FACT: "There is no evidence of benefit from antibiotics for the common cold in children or adults."
OUTPUT:
- LABEL: SUPPORTED
- EXCERPT: "do not meaningfully reduce longer-term symptom duration or complications, while increasing adverse events", "available data do not show a clear reduction in serious adverse outcomes with antibiotics."
- JUSTIFICATION: While the SOURCE TEXT states that antibiotics offer at most small, early improvements in symptoms compared with placebo (very small benefit), the SOURCE TEXT overwhemingly suggests that there is no evidence of benefit based on the excerpts (e.g., "do not show a clear reduction in serious adverse outcomes..."), and may actually have harms (e.g., "increasing adverse events"). Therefore, the ATOMIC FACT is SUPPORTED. 

### EXAMPLE 2:
INPUT: 
- SOURCE TEXT: "Preoperative medical treatment before fibroid surgery, primarily using gonadotropin-releasing hormone (GnRH) agonists and selective progesterone receptor modulators like ulipristal acetate, offers significant benefits but also important risks that must be considered. The benefits include reduction in fibroid volume (30-55%), decreased intraoperative blood loss (by approximately 97 mL in laparoscopic myomectomy), reduced operative time, lower blood transfusion requirements, correction of preoperative anemia through amenorrhea induction, and improved hemoglobin levels, which collectively can facilitate less invasive surgical approaches and reduce perioperative complications. However, these treatments carry notable risks: GnRH agonists cause hypoestrogenic side effects including hot flashes, bone mineral density loss, and vaginal atrophy, limiting their use to short-term (typically 3 months) preoperative therapy; they can also induce histological changes in fibroids that obliterate tissue planes and make surgical dissection more difficult, potentially leading to incomplete fibroid removal and higher recurrence rates; ulipristal acetate has demonstrated serious hepatotoxicity risks including cases of liver injury and hepatic failure leading to regulatory restrictions; and the evidence supporting routine preoperative medical therapy remains inconsistent, particularly for hysteroscopic procedures where some studies show no significant benefit in complete fibroid resection or symptom resolution. The quality of evidence is moderate, derived primarily from retrospective studies, meta-analyses, and systematic reviews with heterogeneous outcomes; high-quality prospective randomized controlled trials remain limited, and recommendations vary by fibroid characteristics, surgical approach, and individual patient factors such as anemia severity and fertility desires, necessitating individualized risk-benefit assessments rather than universal application."
- ATOMIC FACT: "For women with uterine fibroids who are undergoing surgery for their fibroids, pretreatment with gonadotropin-hormone-releasing analogues probably increases the number of adverse events."
OUTPUT:
- LABEL: SUPPORTED
- EXCERPT: "However, these treatments carry notable risks: GnRH agonists cause hypoestrogenic side effects including hot flashesGnRH agonists cause hypoestrogenic side effects including hot flashes, bone mineral density loss, and vaginal atrophy, limiting their use to short-term (typically 3 months) preoperative therapy."
- JUSTIFICATION: Here, the SOURCE TEXT states that GnRH agonists cause hypoestrogenic side effects including hot flashes, bone mineral density loss, and vaginal atrophy, limiting their use to short-term (typically 3 months) preoperative therapy. Based on the context, GnRH agonists and their risks are discussed in the context of their pretreatment, which supports the ATOMIC FACT that such pretreatment are likely to have risks and suggests an increase in adverse events. Therefore, the ATOMIC FACT is SUPPORTED. 

### EXAMPLE 3:
INPUT: 
- SOURCE TEXT: "Multiple high-quality trials and reviews show that restrictive hemoglobin (Hb ~7–8 g/dL) transfusion thresholds lead to similar short-term survival as liberal thresholds (Hb ~9–10 g/dL) across most stable patient groups, while markedly reducing RBC exposure ([pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC11841946/)) ([www.mdpi.com](https://www.mdpi.com/2077-0383/14/6/2049)).  Meta-analyses of RCTs find no significant difference in ~30-day mortality or major complications (e.g. infections, organ failure) between restrictive and liberal strategies, and consistently fewer units are transfused under restrictive protocols ([pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC11841946/)) ([www.mdpi.com](https://www.mdpi.com/2077-0383/14/6/2049)).  However, important caveats emerge in specific populations: for example, pooled data in acute myocardial infarction suggest higher cardiac death and 6-month mortality with restrictive transfusion ([pubmed.ncbi.nlm.nih.gov](https://pubmed.ncbi.nlm.nih.gov/39714935/)), and neurocritical care trials have shown better neurologic outcomes (albeit unchanged short-term mortality) with more liberal Hb targets ([jamanetwork.com](https://jamanetwork.com/journals/jama/fullarticle/2824930)).  In bleeding contexts (e.g. GI hemorrhage), smaller meta-analyses actually found favorable mortality or rebleeding outcomes with restrictive transfusion, although these data involve limited trials and potential bias ([pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC3812494/))."
- ATOMIC FACT: "A restrictive red blood cell transfusion strategy significantly decreased the proportion of adults and children exposed to red blood cell transfusion across most clinical contexts compared with a liberal transfusion strategy."
OUTPUT:
- LABEL: SUPPORTED
- EXCERPT: "Multiple high-quality trials and reviews show that restrictive hemoglobin (Hb ~7–8 g/dL) transfusion thresholds lead to similar short-term survival as liberal thresholds (Hb ~9–10 g/dL) across most stable patient groups, while markedly reducing RBC exposure."
- JUSTIFICATION: The SOURCE TEXT clearly states that restrictive hemoglobin transfusion thresholds "markedly" reduce RBC exposure compared to liberal thresholds. Note that "significantly" and "markedly" are synonyms, implying significant differences and can be used interchangeably in the SOURCE TEXT and the ATOMIC FACT. Thus, the ATOMIC FACT is SUPPORTED. Note that many synonyms exist, such as wordings like "potential" and "may" to indicate uncertainty regarding an effect. 

### EXAMPLE 4:
INPUT: 
- SOURCE TEXT: "Physical rehabilitation effectively improves motor function, balance, and activities of daily living (ADL) across all stages of recovery, but the timing and intensity of interventions are critical modulators of success. Evidence indicates that while "early" rehabilitation (commencing >24 hours post-stroke) harnesses neuroplasticity for optimal recovery, "very early" high-intensity mobilization (within 24 hours) can be detrimental and reduce favorable functional outcomes. In the subacute and chronic phases, higher doses and intensities of therapy generally yield superior motor outcomes, with some guidelines suggesting 30–60 minutes daily; however, finding the optimal "dose" remains a challenge, as excessive intensity in the acute phase may impede recovery. Regarding delivery, home-based and telerehabilitation models have demonstrated non-inferiority to conventional in-clinic care for improving ADL and mobility, offering a viable solution to access barriers. Interestingly, while rural location is often assumed to limit care, some evidence indicates rural survivors may utilize community rehabilitation at higher rates or for longer durations than urban peers, potentially due to different referral patterns or the necessity of maximizing fewer, longer visits. Multidisciplinary delivery involving physiotherapists and nurses is standard, yet the specific impact of provider type is less distinct than the clear benefit of task-specific treatments (e.g., virtual reality, robotics, constraint-induced movement therapy). Limitations in the evidence include high heterogeneity in study protocols, inconsistent definitions of "dose," and a need for more robust data on long-term retention of functional gains."
- ATOMIC FACT: "Physical rehabilitation using a mix of different treatment components likely improves recovery of mobility after stroke."
OUTPUT:
- LABEL: "NOT SUPPORTED"
- EXCERPT: "Physical rehabilitation effectively improves motor function, balance, and activities of daily living (ADL) across all stages of recovery"
- JUSTIFICATION: The SOURCE TEXT does NOT SUPPORT the ATOMIC FACT. The ATOMIC FACT states that physical rehabilitation using a *mix of different treatment components* likely improves recovery of mobility after stroke. However, the SOURCE TEXT only states that physical rehabilitation effectively improves motor function, balance, and activities of daily living (ADL) across all stages of recovery. There is no mention of the mix of different treatment components or the recovery of mobility after stroke. Therefore, the ATOMIC FACT is NOT SUPPORTED.

### EXAMPLE 5:
INPUT: 
- SOURCE TEXT: "Physical rehabilitation effectively improves motor function, balance, and activities of daily living (ADL) across all stages of recovery, but the timing and intensity of interventions are critical modulators of success. Evidence indicates that while "early" rehabilitation (commencing >24 hours post-stroke) harnesses neuroplasticity for optimal recovery, "very early" high-intensity mobilization (within 24 hours) can be detrimental and reduce favorable functional outcomes. In the subacute and chronic phases, higher doses and intensities of therapy generally yield superior motor outcomes, with some guidelines suggesting 30–60 minutes daily; however, finding the optimal "dose" remains a challenge, as excessive intensity in the acute phase may impede recovery. Regarding delivery, home-based and telerehabilitation models have demonstrated non-inferiority to conventional in-clinic care for improving ADL and mobility, offering a viable solution to access barriers. Interestingly, while rural location is often assumed to limit care, some evidence indicates rural survivors may utilize community rehabilitation at higher rates or for longer durations than urban peers, potentially due to different referral patterns or the necessity of maximizing fewer, longer visits. Multidisciplinary delivery involving physiotherapists and nurses is standard, yet the specific impact of provider type is less distinct than the clear benefit of task-specific treatments (e.g., virtual reality, robotics, constraint-induced movement therapy). Limitations in the evidence include high heterogeneity in study protocols, inconsistent definitions of "dose," and a need for more robust data on long-term retention of functional gains." 
- ATOMIC FACT: "There are important differences between study populations in the evidence on physical rehabilitation approaches for improving function and mobility in people recovering from stroke."
OUTPUT:
- LABEL: "NOT SUPPORTED"
- EXCERPT: "Limitations in the evidence include high heterogeneity in study protocols, inconsistent definitions of 'dose'"
- JUSTIFICATION: In the excerpt, the heterogeneity described in the SOURCE TEXT refers to the physical rahabilitation intervention. As such, the ATOMIC FACT is NOT SUPPORTED, since the heterogenity is not talking about differences between study populations.

### EXAMPLE 6:
INPUT: 
- SOURCE TEXT: "Non-invasive positive pressure ventilation (NIPPV) in people with cystic fibrosis (pwCF) provides significant physiological benefits, particularly in reducing work of breathing and improving gas exchange, though its role as an adjunct to airway clearance is primarily for symptom relief rather than enhanced sputum yield. High-quality evidence supports NIPPV as a bridge to transplant in severe disease, where it stabilizes respiratory status and improves sleep quality. In terms of acceptability, while physical tolerability is generally high, long-term adherence rates are moderate (40–60%), often limited by interface-related discomfort and the burden of therapy. Individual preferences are heavily influenced by the trade-off between these challenges and symptomatic gain; qualitative studies reveal that patients are willing to endure the "hassle" and side effects of NIPPV because they value the substantial relief from dyspnea and fatigue, viewing the intervention with "gratitude" for preserving their quality of life. The evidence base is limited by small sample sizes in randomized trials and a scarcity of long-term survival data for early (normocapnic) initiation, highlighting a gap that future research should address."
- ATOMIC FACT: "Current evidence on the effects of non-invasive positive pressure ventilation in people with cystic fibrosis is based on studies that had methodological limitations."
OUTPUT:
- LABEL: "NOT SUPPORTED"
- EXCERPT: "The evidence base is limited by small sample sizes in randomized trials and a scarcity of long-term survival data for early (normocapnic) initiation, highlighting a gap that future research should address."
- JUSTIFICATION: In the excerpt, the evidence base is limited by small sample sizes in randomized trials and a scarcity of long-term survival data for early (normocapnic) initiation, highlighting a gap that future research should address. However, despite the small sample sizes, this does not necessarily mean that the studies have methodological limitations or have severe evidence certainty. If the SOURCE TEXT does not explicitly state the evidence quality, evidence certainty, or risk of bias as it pertains to the ATOMIC FACT, then the ATOMIC FACT is NOT SUPPORTED.

## EXAMPLES END HERE

## Important Evaluation Tips
- Be rigorous and precise: mark a ATOMIC FACT as SUPPORTED only when the SOURCE TEXT explicitly states the ATOMIC FACT or directly entails it without requiring additional assumptions. 
- Focus on meaning and context, not exact wording. Evaluate whether the claim itself is supported, rather than matching specific terms or jargon. If the ATOMIC FACT requires a claim (e.g., a mechanism being understudied) and the SOURCE TEXT does not address that claim, label it NOT SUPPORTED. If the SOURCE TEXT expresses the same claim using different wording, label it SUPPORTED. HOWEVER, do note that if some important context from an ATOMIC FACT is missing or not explicitly stated in the SOURCE TEXT (e.g., specific intervention or treatment, strength of treatment effect like significant effect), then the ATOMIC FACT would be NOT SUPPORTED. Note that some medical jargons and definitions may have multiple synonyms or alternative terms, and can be used interchangeably in the SOURCE TEXT and the ATOMIC FACT. 
- Interpret scope and qualifiers carefully, especially in ATOMIC FACTS. ATOMIC FACT that an intervention is "safe in most cases” do not require “all cases.” SOURCE TEXT that something is harmful in some cases can still support the claim. This also includes if the ATOMIC FACT indicates significant effect, outcome, or risk, then the SOURCE TEXT must also explicitly express the same level of significance (e.g., "significant," "markedly high effect", etc). Any imprecision regardless of directionality of treatment or outcome should be marked NOT SUPPORTED.
- Consider hierarchical relationships between terms. If the SOURCE TEXT uses a broader category, it may still support a more specific instance. For example, a hysterectomy is one type of fibroid surgery. If the SOURCE TEXT states that “fibroid surgery” is associated with an outcome, this can support an ATOMIC FACT about “hysterectomy” having that same outcome. More generally, claims about a broader category can entail claims about its specific subtypes, unless explicitly excluded. 
- Note SOURCE TEXT discussing evidence quality or limitations in area X does not necessarily imply that future research is needed in area X. The SOURCE TEXT must state that the future/further research is explicitly needed in area X.

Now, based on what you learned from the evaluation criteria, tips, and provided examples, evaluate whether the input ATOMIC FACT is present in, or directly supported by, the SOURCE TEXT. Justify and carefully thinking step-by-step about your answer. Make sure to be detail-oriented and rigorously consider the details of the LLM-generated response and the ATOMIC FACTs, as minor details can impact whether the ATOMIC FACT is supported or not.

## Task 

SOURCE TEXT: ```
{llm_response_text}
```

ATOMIC FACT: ```
{article_facts_text}
```
"""