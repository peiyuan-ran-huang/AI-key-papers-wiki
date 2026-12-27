---
title: "Computable longitudinal patient journeys from structured and unstructured EHR data"
type: source
tags: [EHR, NLP, LLM, knowledge-graph, clinical-information-extraction, longitudinal-data, health-bio]
created: 2026-10-17
last_updated: 2026-12-27
status: cross-verified
sources: [kim2026patientjourneys]
citation_key: kim2026patientjourneys
doi: "10.1038/s41591-026-04695-x"
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "A provenance-preserving workflow turns longitudinal clinical notes into verified atomic statements, integrates them with structured EHR data in patient-centered knowledge graphs, and supports investigator-reviewed agentic analyses."
lineage: []
task: longitudinal-clinical-information-extraction
venue: Nature Medicine
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.29.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Computable longitudinal patient journeys from structured and unstructured EHR data (2026)

## TL;DR

Kim and colleagues connect language-model extraction, source-linked verification, medical ontologies and a patient-centered knowledge graph so that clinical narratives can be queried alongside structured EHR fields. Their GLP-1 receptor agonist application demonstrates richer ascertainment and longitudinal analysis under investigator oversight; it does not establish causal treatment effects or autonomous clinical decision-making.

## 🎓 For the newcomer

- **Intuition (an illustrative example, not a case from the paper).** A coded medication entry may show that a drug was prescribed, while the accompanying note explains that the patient stopped taking it because of cost; the paper builds separate taxonomies for medication stops and for medication switches, and its switching taxonomy includes an "Insurance/formulary/cost/access" category (Fig. 2a). The system turns such narrative details into small, dated statements, retains the exact supporting text, and links them to patients, visits and medical concepts. Researchers can then ask longitudinal questions without losing the route back to the original note. (Results and Methods: concept discovery; Methods: platform architecture, note extraction and graph integration.)
- **Prerequisites.** [Prompting](../concepts/prompting.md) supplies the extraction instructions and output schema; [fine-tuning](../concepts/fine-tuning.md) adapts smaller extraction models using task examples, and here the adaptation is parameter-efficient: the compact models "were adapted using low-rank fine-tuning". For the open-weight Qwen model this is the [LoRA](src-lora-2021.md) method, which keeps the pretrained weights frozen and trains a small low-rank update; for the closed Azure GPT models the Methods specify the provider's fine-tuning interface "rather than direct control of low-rank adaptation (LoRA)". By contrast, the linked fine-tuning page teaches full-parameter fine-tuning; [embedding space](../concepts/embedding-space.md) supplies vector representations for grouping related narrative expressions. These are separate operations in this workflow.
- **Analogy — chart abstraction with an evidence trail.** Imagine a research assistant populating a longitudinal case-report form while attaching the exact chart sentence behind each entry, marking uncertainty, and recording changes at the next visit. A second stage joins these entries to laboratory and prescription records. This is an analogy for the workflow, not an equivalence between an LLM and a trained clinical abstractor: the paper evaluates errors against physician review, and automated evidence scores remain distinct from that review.
- **Why it mattered.** The paper's contribution is the connection between narrative extraction and usable research data: dated assertions become reviewable patient histories, cohort variables and analysis code. Its demonstrated clinical application is a GLP-1 RA cohort, although the authors describe the framework as disease-agnostic. (Abstract; Introduction; Results.)

## Background

Structured diagnoses, prescriptions and laboratory fields do not capture all the information in routine-care notes. Reasons for medication changes, adherence barriers and symptom context can be absent from codes. The authors position their workflow against conventional named-entity recognition (NER), emphasizing negation, abbreviations, copied historical text and visit-specific meaning rather than simply finding disease or medication names. In earlier work of their own, the authors found that specialized encoder models outperformed more general LLMs on conventional NER benchmarks. For this study they nevertheless chose LLMs, because these more reliably resolved the contextual meaning of narrative text in real-world notes. They also distinguish an analytically valid extraction from a useful clinical analysis. (Introduction; Methods: agent-assisted longitudinal note extraction.)

The study uses the de-identified Sidus Insights ambulatory EHR resource. The reported source spans four EHR systems, 1,337 physician practices and 8,871 providers. A sample of approximately 1,000,000 clinical visits represents 31,235 patients with GLP-1 RA exposure. Those are extraction-sample counts, not the final outcome-analysis sample sizes. (Results: patient data pipeline; Fig. 1.)

The metadata classifications describe the contribution as a whole: `health-bio` reflects the clinical-data application, while `architecture_family: other` and `paradigm: other` describe an integrated extraction, graph and analysis workflow rather than one newly proposed neural architecture or learning objective. The workflow uses pretrained decoder models, supervised adaptation and unsupervised clustering in different roles.

## Method

### From notes to temporally anchored assertions

Domain-specific extraction schemas cover medications, self-reported symptoms, physician-observed phenotypes, adherence, family history, hospitalizations, quantitative assessments and disease status. **Atomic statements** are "single propositions with explicit evidence spans, timestamps and assertion status". Concepts are grounded where possible to UMLS, SNOMED CT, HPO, ICD, LOINC and RxNorm. (Results: extraction process quantification and validation; Discussion; Methods: platform architecture; ontology mapping.)

At each encounter, the workflow compares the current note with prior documentation and the stored extraction. The reason is a measurement from the authors' previous work, which quantified how much new information successive notes contribute; the extraction pipeline therefore prioritized differences between the current and previous visits. It marks findings as added, modified or removed, carries unchanged information forward, and preserves explicit negation separately from the concept name. Crucially, **removed means no longer documented in the current note** in the supplied delta-extraction prompt; the Methods say that onset, duration and resolution were "captured when stated". In this page's reading, a removal should therefore not automatically be interpreted as biological recovery. Contradictory and changing assessments remain part of the longitudinal record. (Methods: temporal modeling; Supplementary Note 2, Listing S2.)

Supplementary Note 2 supplies the phenotype and delta-extraction prompts. They request structured JSON, stable concept names, severity where stated, negation status, an atomic statement and an exact source-text span. This links a computable entry back to documentation rather than treating generated prose as its own evidence.

### Verification and physician reference standards

Automated evidence-support scores use four levels: **3 fully supported, 2 partially supported, 1 inferred, 0 unsupported**. An unsupported modifier, uncertain timing or implied rather than explicit negation can lower support even when the underlying concept is plausible. These are model-generated support judgments, not the physician precision/recall estimates. (Methods: verification of extracted statements; Table 2.)

A primary physician reviewed 100 visits. A second reviewer scored a subset, and a third physician, blinded to reviewer identity, adjudicated disagreements on the independently reviewed 20-visit subset. A probe the paper calls the "planted-error probe" withheld 32 correct findings "to test for physician reviewer automation bias". A separate comparator experiment reviewed outputs from the study pipeline and existing NER models; because it adjudicated extracted outputs rather than annotating notes de novo, its reported comparison is precision, not recall. (Results; Table 1; Methods: expert validation and comparison.)

Supplementary Note 1 defines the scoring target narrowly: fidelity to the current visit's documentation, not appropriateness of care or completeness of the chart. Normal phenotypes are outside the extraction target; absent denials and target/goal values do not count as omissions. Medication name, dose and status are judged, but dosing frequency is not. For quantitative assessments the judged fields are "the name of the measure, its value and its unit": a documented unit that is dropped or changed is scored incorrect, but "Where no unit is documented, none is required", and a unit the model infers from context is scored correct only where the reviewer agreed. These rules bound what the headline extraction scores mean.

### Taxonomies and the knowledge graph

Where existing ontologies lack suitable patient-centered concepts, short extracted spans are "vectorized using OpenAI text embeddings to capture semantic similarity" and grouped using k-means; cluster selection uses silhouette scores with an inertia check. For each cluster, an LLM generates a concise label from "the top 50 most frequent text examples", and a second LLM pass groups those cluster labels into parent categories. UMAP provides a visualization of the embedding structure. This is a data-driven taxonomy for querying recurrent concepts, not a causal graph. (Methods: concept discovery.)

The patient-centered graph links patients, encounters, clinical concepts and assertions through semantic and temporal relationships, retaining source evidence and verification metadata. Research agents query the graph, propose analysis plans and generate persistent code and intermediate data structures. Investigators review these outputs before interpretation. The paper describes expert-guided and agentic refinement of analysis skills; it does not make investigator oversight optional. (Results: computable elements; Methods: graph integration.)

### Scaling the extraction

The main physician-validation results concern GPT-5.2 Low, whereas the million-visit extraction used GPT-5 Mini Reasoning Low. Optimization experiments consider supervised adaptation with distilled labels, benchmark-specific post-processing, and aggregation across models. The fine-tuning cohort contains 100,000 de-identified visits, with distillation labels generated using GPT-5 Mini. (Tables 1–2; Methods: optimization.)

The Qwen experiment explicitly uses "parameter-efficient LoRA adaptors": a trainable low-rank update to the frozen base model's weight matrices (see [LoRA](src-lora-2021.md)). For Azure GPT models, the Methods specify the provider's fine-tuning interface rather than direct control of low-rank adaptation, although Extended Data Fig. 4 and nearby prose call this LoRA. This page preserves that qualification rather than asserting access to the closed models' adaptation mechanism. The supplied prompts and benchmark results do not amount to release of the proprietary production platform.

### Clinical application and estimands

The clinical cohort comprises adults initiating injectable semaglutide or tirzepatide "who were naive to previous GLP-1 RA therapy at baseline", with exclusions for pregnancy, previous bariatric surgery and oral semaglutide exposure. Baseline measurements come from **−60 to +14 days** around initiation, selecting the closest value, with "ties resolved in favor of values occurring on or before baseline". Plausibility filters address inconsistent anthropometry and laboratory values. Baseline HbA1c categories are descriptive ranges which, in the paper's words, "do not represent clinical diagnoses and do not account for the effect of concurrent glucose-lowering therapy on baseline HbA1c"; in this page's gloss, a patient whose HbA1c is already lowered by treatment can therefore sit in a lower category. The categories are normal glycemia **<5.7%**, prediabetes **5.7% to <6.5%**, T2DM **6.5% to <9.0%**, and poorly controlled diabetes **≥9.0%**; Extended Data Tables 2–3 label the last two T2D and poorly controlled T2D. (Methods: study population, baseline definition and derived covariates.)

Primary analyses use a **120-day** evidence-of-therapy gap. At each follow-up day, persistence depends on evidence within the preceding gap window and absence of explicit discontinuation. The first nonpersistent day censors all subsequent observations for that gap definition. Sensitivity analyses use **30, 60, 90, 120, 150, 180, 365 and 730 days**; maximum follow-up is **18 months**. The paper describes the estimates as reflecting "an on-treatment estimand with follow-up censored at loss of evidence of ongoing therapy"; it notes that discontinuation may depend on treatment response and reports that results were stable across persistence definitions. In this page's reading, two things should be kept apart: the estimand is on-treatment, not intention-to-treat, and the design is observational, not a randomized comparison. (Methods: persistence; Discussion; Supplementary Table 1.)

Gaussian generalized estimating equations (GEE), with an independence working correlation, patient clustering, robust standard errors and a B-spline time basis with **3 d.f.**, estimate longitudinal trajectories. Models adjust for age, sex, baseline BMI category, race and weight-affecting medications. In the pooled model, "each GEE estimate is a difference held constant across follow-up and not the difference at the end of follow-up"; "the stratified trajectories in Fig. 3 come from separate models fitted within each category". Kaplan–Meier curves and adjusted Cox models describe time to outcome thresholds. (Methods: statistical analysis; Extended Data Tables 2–3.)

Exploratory note-derived outcomes require a baseline assessment within **±30 days** and a repeat measurement between **30 and 365 days**, without the primary analysis's persistence requirement. GEE models examine depression, pain, waist circumference, alcohol use and muscle strength. Models for the non-waist outcomes additionally adjust for time-varying weight change; the Methods give further antidepressant and COVID-era adjustments. These remain descriptive, hypothesis-generating analyses. No multiple-comparison adjustment was made for the comparisons in Fig. 3. (Methods: exploratory assessments; Fig. 3 caption; Extended Data Table 4.)

## Results

### Extraction performance and scale

Table 1 reports entity-level results for GPT-5.2 Low. The adjudicated-reference and single-reviewer subsets must be kept separate:

| Evaluation subset | Precision | Recall | F1 |
|---|---|---|---|
| Adjudicated reference, 20 visits | 99.2% | 99.6% | 99.4% |
| Single reviewer, visits 31–100 | 99.3% | 95.9% | 97.6% |

On the adjudicated subset, medication, phenotype/finding and assessment F1 scores are **98.9%**, **99.5%** and **100%**, respectively. In the planted-error probe, reviewers recovered **26** of the **32** withheld correct findings (**81.2% sensitivity**); in this page's reading, the human reference itself can therefore miss findings, and because recall counts the findings that reviewers saw the model miss, the recall values in the table may be somewhat too high. (Table 1 for the F1 scores; Results: extraction process quantification and validation, and Methods: expert validation of extracted statements, for the probe.)

In the separate 20-visit method comparison, phenotype precision is **99.5%** for GPT-5.2 Low and **15.3%** for PhenoTagger; medication precision is **95.5%**, **81.6%** and **65.4%** for GPT-5.2 Low, BioNER and BERT Large Med NER. Table 1's corresponding N values count physician review events, not independent patients. These findings are specific to this clinical-note evaluation and scoring protocol.

The million-visit run yielded **more than 49 million clinical entities**. The full pipeline "was run using the more cost-efficient GPT-5 mini and had a 0.80 concept recall with GPT-5.2"; the paper cites Table 2 for this but does not state the visits or reference set behind the figure, and Table 2 does not print it. In this page's reading, the words "with GPT-5.2" point to a comparison with the larger model's output, not with a physician's judgment. The graph described for the **25,092-patient** cohort (the Results text's figure; the text describes the Fig. 1 "Clinical Analysis Cohort" box, which reads 25,792, while the next box, the "Eligible GLP-1 baseline cohort" after clinical exclusions, reads 25,092) has **88 million nodes** and **241 million edges**. Neither graph size nor an automated support score is another estimate of physician-validated accuracy. (Results: extraction process quantification and validation, and computable elements for clinical analyses; Table 2; Fig. 1.)

Extended Data Table 5 provides a separate, document-level macro evaluation on BiolarkGSC+ using HPO name matching. Base GPT 4.1 Nano has precision/recall/F1 **0.90/0.46/0.61**, compared with **0.72/0.70/0.71** after distilled supervised fine-tuning: improved recall comes with lower precision. Sonnet 4.5 plus GPT 5.2 Reasoning Low aggregation has **0.82/0.95/0.88**, and post-processing gives **0.87/0.95/0.90**. Base Claude Sonnet 4.5 has **0.95/0.89/0.92**. Thus aggregation has higher recall in this comparison, not the best F1. The table also cautions that the rows in its "Encoders and early LLMs" block, published encoder and early-LLM results such as PhenoTagger and PhenoGPT, are quoted from their source publications, which scored on HPO concept identifiers rather than on phenotype names.

### Clinical ascertainment and longitudinal outcomes

The final primary cohorts contain **16,061** patients for weight and **14,788** for HbA1c. Recovery of baseline values from notes enabled **6,684** weight-cohort and **6,238** HbA1c-cohort patients to enter who would otherwise have been excluded; the cohorts overlap and these counts are not additive. Under the 120-day persistence definition, the weight cohort falls to **1,247** at 12 months and **367** at 18 months. (Fig. 1; Results: contribution of unstructured documentation; Supplementary Table 1.)

Selected model-predicted changes at 12 months are transcribed from Extended Data Table 3, preserving source precision. N is the baseline stratum size, not the number remaining at 12 months; the table supplies confidence intervals rather than individual P values for these predictions.

| Baseline glycemic category | Weight N | Weight change, % (95% CI) | HbA1c N | HbA1c change, percentage points (95% CI) |
|---|---|---|---|---|
| Normal glycemia | 3,468 | −7.7 (−8.7 to −6.7) | 2,846 | −0.01 (−0.08 to 0.05) |
| Prediabetes | 4,316 | −5.9 (−6.6 to −5.2) | 3,811 | −0.19 (−0.29 to −0.08) |
| T2D | 5,864 | −4.9 (−5.5 to −4.2) | 5,719 | −0.63 (−0.77 to −0.49) |
| Poorly controlled T2D | 2,413 | −2.7 (−3.6 to −1.8) | 2,412 | −2.36 (−2.63 to −2.08) |

Weight loss is greater in the lower baseline glycemic categories, while absolute HbA1c reduction is greater in the higher categories. These are modeled within-cohort patterns. As a time-to-event example, the adjusted hazard ratio for reaching **≥5% weight loss** in poorly controlled T2D versus normal glycemia is **0.65 (95% CI 0.59 to 0.72), P <0.001**, with **678/2,413** events/patients in that stratum versus **1,225/3,468** in the reference stratum. A hazard ratio above one would mean faster threshold attainment; in this page's gloss, it does not say how much larger the average weight loss is at a fixed time. (Extended Data Table 2.)

The exploratory note-derived analysis includes **625** patients for PHQ-9, **436** for pain, **99** for waist circumference, **198** for alcohol use and **219** for muscle strength. Depression and pain results depend on the baseline-severity subgroup; the overall PHQ-9 and pain intervals include zero at 12 months. The paper reports no clear longitudinal change for alcohol use or muscle strength. Supplementary Table 2 describes the broader populations with any documented assessment, which must not be substituted for these longitudinal-analysis Ns. (Results; Extended Data Table 4; Supplementary Table 2.)

### Limits on interpretation and reproducibility

The authors state that "The GLP-1 RA study example is observational and inherits the familiar constraints of routine-care data", and identify irregular measurement, incomplete capture, variable follow-up, the cohort's "differing local documentation practices, patient mixes and prescribing patterns" across care systems, and possible informative treatment discontinuation as limitations, noting that "Although the extraction pipeline was extensively validated, the strength of this approach lies in traceability and reviewability". They add that "Medication discontinuation may depend on treatment response, yet sensitivity analyses show results were stable across persistence definitions", and that "Threshold attainment could be observed only at clinical encounters, so differences in measurement frequency across strata could in principle influence apparent timing". They then note that "these exploratory estimates were conducted as single-arm within patient comparisons; however, measurement frequency was similar across strata, and the observed differences were too small to account for the differences reported" (the paper does not say which estimates "these" refers to), and that "richer measurement available from unstructured data does not by itself resolve confounding or other inferential challenges; causal interpretation still depends on study design, assumptions and appropriate statistical methods". The Discussion nonetheless describes the findings in effect language (for example, "GLP-1 RA induced weight loss was greater and more rapid"). In this page's reading, the GLP-1 estimates come from treated patients only, with no untreated comparison group described, so they do not by themselves establish treatment effects. The validation evaluates agreement with recorded notes, not an independent determination of each patient's clinical state. (Discussion; Supplementary Note 1.)

The Code availability statement distinguishes released validation and clinical-analysis code from the proprietary production extraction and graph-construction platform. Individual-level EHR data require licensing and are not publicly redistributed, although de-identified individual-level data "may be made available to qualified researchers under a separate data license and data-use agreement". The validation release is described as "self-contained", and its pipeline "runs from the repository without access to individual-level EHR data". Accordingly, availability of analysis code is not equivalent to public reproducibility of the complete clinical analysis. (Data and Code availability.)

## Figures

[figure-extract-deferred] No figure images are embedded in this page. The inventory below is based on the paper's figure captions; annotation-safe full-page renders of the main figures and Extended Data were also inspected during ingest. Figure crops may be added later. Source for this inventory: Kim et al. (2026), *Computable longitudinal patient journeys from structured and unstructured EHR data*.

- **Fig. 1:** Cohort selection, baseline assessment and the separate weight and HbA1c analytic cohorts.
- **Fig. 2:** Taxonomies of medication-switching reasons, structured-only versus enriched patient graphs, and a reconstructed patient journey. Its example graphs illustrate representation, not a population-wide validation estimate.
- **Fig. 3:** Stratified weight and HbA1c trajectories, time-to-threshold curves, and exploratory note-derived assessment trajectories. Main panels and exploratory panels use different persistence requirements.
- **Extended Data Fig. 1:** The framework joining structured data and narrative extraction through a patient-centered graph and analytic layer.
- **Extended Data Fig. 2:** Domain-specific extraction agents, ontology mapping, concept discovery and verification integrated with structured EHR fields.
- **Extended Data Fig. 3:** A worked medication example distinguishing unchanged medications, dosage changes and medication switches across visits.
- **Extended Data Fig. 4:** Compact-model fine-tuning loss trajectories; the Azure implementation qualification in Method applies to the caption's LoRA terminology.
- **Table inventory:** Main Tables 1–3 cover validation, extraction/cohort statistics and baseline characteristics. Extended Data Tables 1–5 cover reviewer agreement, adjusted outcome comparisons (Extended Data Table 2 sets the full cohort beside a structured-data-only sensitivity analysis), predicted trajectories, exploratory outcomes and BiolarkGSC+ performance. Supplementary Tables 1–2 cover persistence-related attrition and the broader note-assessment populations.

## Key innovation

The central idea is to preserve **evidence, temporal context and semantic relationships together** while converting clinical narratives into computable research variables. Verification operates on small source-linked assertions; the graph then makes those assertions usable in patient-level review and investigator-supervised cohort analysis. The paper combines these stages and demonstrates a clinical application rather than claiming a new general-purpose language-model architecture.

## Lineage

**No parent**: The paper names only parts that it uses or joins.

**Source not named**

- The extraction approach as a whole: no single earlier work is named as its source.
- The knowledge graph: only a survey is cited for the general term.
- The agentic interface and the self-improving agent skills: no source is given.

## Connections

- [src-adam-2014](src-adam-2014.md) (uses) Adam: One of the models that extract findings from patient records is an open language model that the authors fine-tune with AdamW, a later version of the optimisation method Adam.
- [src-knowledge-distillation-2015](src-knowledge-distillation-2015.md) (uses) Knowledge distillation (the 2015 paper): To extract facts from many clinical notes at lower cost, the study trains compact language models on labels produced by another language model, GPT-5 Mini. It calls this step knowledge distillation.
- [src-lora-2021](src-lora-2021.md) (uses) LoRA: The authors use LoRA to fine-tune a compact, open-source Qwen model for extracting clinical findings from notes.
- [src-bert-2018](src-bert-2018.md) (compares-with) BERT: A medication recognizer based on BERT Large is one of the older methods against which physicians judged the new extraction pipeline; the paper reports higher precision for the pipeline.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: The authors represent short excerpts from verified events as lists of numbers and group them by similarity of meaning, yielding categories such as reasons for switching medications.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: The authors report that fine-tuned compact models extracted clinical information faster and at lower cost than larger reasoning models.
- [prompting](../concepts/prompting.md) (related) Prompting: The authors use prompts tailored to clinical topics to extract findings from notes, including findings the notes explicitly say are absent, and to capture the exact words that support them.

## Common confusions

- **Accurate extraction is not accurate causal inference.** Recovering a recorded value does not by itself remove confounding, informative discontinuation or measurement that is observable only at clinical encounters.
- **A verification score is not physician accuracy.** The automated support levels in Table 2 and the physician-reference precision/recall in Table 1 answer different questions.
- **The model checked by physicians is not the model used at scale.** The precision and recall in Table 1 belong to GPT-5.2 Low; the million-visit extraction used GPT-5 Mini Reasoning Low, for which Table 1 gives no figure.
- **Not mentioned is not explicitly absent.** The delta prompt removes undocumented items from the current extraction, while an explicit denial has its own negation flag.
- **Prompt changes are not weight updates.** The supplied prompts and supervised adaptation experiments are separate components; see [prompting](../concepts/prompting.md) and [fine-tuning](../concepts/fine-tuning.md).
- **LoRA is not full fine-tuning.** The linked [fine-tuning](../concepts/fine-tuning.md) page teaches updating all of a pretrained model's weights; the paper's adaptation is low-rank adaptation ([LoRA](src-lora-2021.md)), which trains a small update while the base weights stay frozen. For the Azure GPT models the paper specifies the provider's fine-tuning interface rather than direct control of LoRA.
- **A LoRA adaptor is not an adapter layer.** For the open-weight Qwen model, the paper's "LoRA adaptors" are LoRA's low-rank weight updates, which the LoRA paper shows can be folded into the frozen weights before deployment; this paper does not discuss folding, and for the closed Azure GPT models, whose training it also describes in terms of "low-rank adaptors", it specifies the provider's fine-tuning interface rather than direct control of LoRA. The adapter layers that the [fine-tuning](../concepts/fine-tuning.md) page reports T5 comparing with full fine-tuning are extra layers inserted into the network, which change its depth and so cannot be folded away ([LoRA](src-lora-2021.md)).
- **A knowledge graph is not a causal DAG.** These edges encode recorded semantic and temporal relations; the paper does not identify intervention effects from graph connectivity alone.
- **HbA1c change is in percentage points.** It is not the same scale as percent weight change. The descriptive glycemic strata are not synonymous with diagnosed disease categories.
- **A documented-assessment population is not a longitudinal cohort.** Repeated observations and baseline eligibility reduce the sample; Supplementary Table 2 and Extended Data Table 4 have different denominators.

## Glossary terms

- **Atomic statement:** A single source-linked proposition extracted from a clinical note, with context needed for verification.
- **Provenance:** The retained link from a computed assertion or graph element to its supporting documentation and encounter.
- **Delta extraction:** Visit-to-visit identification of added, modified and no-longer-documented findings.
- **Ontology grounding:** Mapping extracted clinical concepts to standardized biomedical terminologies and identifiers.
- **LoRA adaptor:** A trainable low-rank update to a frozen pretrained model's weight matrices; it trains far fewer parameters than full fine-tuning and, unlike an inserted adapter layer, can be merged into the weights before deployment ([LoRA](src-lora-2021.md)).
- **Knowledge graph:** Entities represented as nodes connected by explicit semantic relationships as edges; in this study's patient-centered graph, edges also carry temporal relationships.
- **Distillation labels:** In this paper, extraction labels generated using GPT-5 Mini and used to supervise the low-rank fine-tuning of the compact extraction models. The paper also calls this route "knowledge distillation" (Extended Data Fig. 2), in this page's reading, that is training on GPT-5 Mini's output labels; the paper does not describe matching another model's soft output distribution, which is another common sense of the term.
- **Precision, recall and F1:** Precision is the share of extracted items that are correct (the positive predictive value of epidemiology). Recall is the share of the items really in the notes that were extracted (sensitivity). F1 is the harmonic mean of the two.
- **Persistence gap:** The permitted interval since evidence of therapy used to define continued exposure and censoring in this study.
- **GEE:** The repeated-measurement modeling framework used here for adjusted average longitudinal trajectories and contrasts.
- **Adjudicated reference:** Physician judgments reconciled by a blinded adjudicator for the independently reviewed subset.

## Quotes

> “The extraction is judged, not the care.” — Supplementary Note 1, principles applying to all three domains.

> “removed when no longer documented” — Methods, temporal modeling.

## Open Questions

- How well do the extraction and verification results transport to other clinical conditions, documentation systems and deployment-model versions? The disease-agnostic design claim is broader than the demonstrated GLP-1 RA application.
- How sensitive are clinical trajectories to informative discontinuation and encounter-dependent measurement, beyond the reported persistence-gap analyses?
- What prospective validation would be needed before using the reconstructed trajectories for clinical decisions rather than exploratory research?
- How closely could an independent team reproduce the full workflow when the production extraction and graph-construction platform remain proprietary?
- Which implementation details resolve the Azure fine-tuning terminology noted above? This page retains the source's explicit provider-interface limitation.
