---
title: "The TRIPOD-LLM reporting guideline for studies using large language models"
type: source
tags: [LLM, NLP, reporting-guidelines, evaluation, transparency, health-bio]
created: 2026-11-05
last_updated: 2026-11-10
status: cross-verified
sources: [gallifant2025tripodllm]
audit_scope: facts-and-teaching
audited_on: 2026-11-10
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: GPT ingest + Claude Step-6 FIX-1..3): codex(gpt-6.1-sol) + claude(claude-opus-5-5), both CLEAN, report _meta/audit-reports/2026-11-10-1701-src-tripod-llm-2025-r4.md
cross_model_verified_on: 2026-11-10
citation_key: gallifant2025tripodllm
doi: 10.1038/s41591-024-03425-5
url: https://www.nature.com/articles/s41591-024-03425-5
year: 2025
category: health-bio
architecture_family: other
paradigm: other
task: biomedical-LLM-study-reporting
venue: "Nature Medicine 31:60–69"
key_innovation: "A modular reporting guideline that selects biomedical LLM reporting requirements by research design and task, with a living update process."
lineage: []
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# The TRIPOD-LLM reporting guideline for studies using large language models (2025)

## TL;DR

TRIPOD-LLM extends TRIPOD+AI to reporting biomedical and healthcare studies that develop, tune, or evaluate large language models. The authors describe it as **minimum reporting recommendations** (main PDF p. 6) and report a checklist of **19 main items and 50 subitems**, with applicability determined jointly by research design and LLM task; it emphasizes data and model provenance, prompting, human assessment, and intended use. It is reporting guidance: **“The checklist is not a quality appraisal tool”**, and TRIPOD-LLM “does not prescribe how to develop or evaluate LLMs specifically” (main PDF p. 2).

## 🎓 For the newcomer

- **Intuition.** “The model answered correctly” leaves many questions unanswered: which model version, which input and prompt, which evaluation data, and who decided the answer was correct? TRIPOD-LLM asks authors to expose these details so readers can understand and appraise the study. Its modular structure avoids pretending that building a model, evaluating a chatbot, and forecasting an outcome require identical reports (main PDF pp. 2–5, Tables 1–2).
- **Prerequisites.** [Language models](../concepts/language-model.md) assign probabilities to text, and the paper describes LLMs as autoregressive, meaning, “in the simplest possible terms”, that they are “trained to predict the next word in a sequence given the words that preceded it” (main PDF p. 2); [prompting](../concepts/prompting.md) specifies what a model should do through its input; [fine-tuning](../concepts/fine-tuning.md) further trains a pretrained model. Prompt design and weight-updating training are different activities that require different disclosures (main PDF Box 2, p. 7; Table 2, items 6 and 9).
- **Analogy — explicitly an analogy.** As in writing an epidemiological study, reporting the population, measurements, analysis, and missing information lets a reader appraise the work; it does not make a flawed design sound. Here, identifying the study design and language task also determines which reporting questions apply. This analogy describes the role of reporting, not equivalence between LLM evaluation and a particular epidemiological design (main PDF pp. 2–3).
- **Why it mattered.** The guideline broadens the prediction-model reporting tradition to LLM applications such as summarization, document generation, and conversational systems. It adds attention to prompt development, model changes over time, generative-output evaluation, and human oversight, while proposing a living update process for a rapidly changing field (main PDF pp. 2–3, 6–8).

## Background

The article is a consensus statement by **Jack Gallifant and colleagues**, published online on **8 January 2025** in **Nature Medicine 31, 60–69**, DOI [10.1038/s41591-024-03425-5](https://doi.org/10.1038/s41591-024-03425-5). The version-of-record publication year is **2025**, which also governs this page's citation key. The [publisher record](https://www.nature.com/articles/s41591-024-03425-5) and [PubMed record](https://pubmed.ncbi.nlm.nih.gov/39779929/) agree with the supplied main PDF's title, first author, and publication metadata.

The authors argue that existing reporting guidance does not fully address the methodological variety of LLM research. For unstructured-text tasks “such as letter generation or summarization”, most automated metrics “prioritize overlap and similarity between input and output text”, producing scores that may not capture factual accuracy or relevance and “may not detect hallucinations or omissions”; human evaluation of text is a subjective process, “complicated by the ambiguity of language and uncertainties inherent to many clinical tasks”. The authors conclude that “specific details are needed to guide reporting of how performance is evaluated” (main PDF p. 2).

**Source set and locators.** The main PDF has **12 PDF pages**: the numbered article occupies pp. 60–69, followed by two unnumbered Methods/end-matter pages. Locators below use **PDF page numbers**. The owner-merged supplementary PDF preserves five publisher files in numerical MOESM order:

| Publisher component | Merged supplement pages | Role |
|---|---|---|
| MOESM1, Supplementary Information | 1–55 | Cover and de-identified consensus transcript material |
| MOESM2, Supplementary Table 1 | 56–59 | Completed checklist for the NYUTron study |
| MOESM3, Supplementary Table 2 | 60–63 | Checklist with an empty page-location column |
| MOESM4, Supplementary Table 3 | 64–73 | Expanded checklist, “Explanation and Elaboration Light” |
| MOESM5, Supplementary Data | 74–118 | Separately supplied transcript of a later meeting (shortly after its opening quorum check, a speaker says “Where we finished last time”) |

These are local file-pagination facts, not study sample sizes. Both complete annotation-safe text extracts were read, supplemented by safe renders of text-empty supplementary pages **2–5, 14, 23–24, and 48**, and main PDF p. **11**. Redacted transcript text is unavailable and was not reconstructed; the article states only that the transcripts “have been de-identified and any sensitive information removed” (main PDF p. 12), and the supplement cover reads “In the format provided by the authors and unedited” (supplement p. 1). Discussion transcripts are historical deliberations rather than alternative final checklists. The page describes the **published 2025 source snapshot**; it does not establish the current contents of the living website.

## Method

### Development of the guideline

The TRIPOD-2015 and TRIPOD+AI guidelines and “associated literature on reporting guidelines for LLMs” informed the initial candidate item list (main PDF p. 11), which D.S.B. and J.G. drafted (Author contributions, main PDF p. 12); the steering group and expert panel expanded it through additional literature review. The list was standardized to **64 unique items**. An expedited Delphi survey asked participants to rate items as “can be omitted,” “possibly include,” “desirable for inclusion,” or “essential for inclusion,” and allowed comments and new proposals. Responses were anonymous, collected in English through Google Forms (main PDF p. 11).

The reported first round ran from **1 March 2024 to 23 April 2024**. **56** people were invited and **26** completed the survey; “No minimum sample size was placed on the number of participants”. The authors report participants from **nine countries**: **14** from North America, **5** from Europe, **2** from Asia, **1** from South America, and **1** from Australasia; **three** did not provide this information. **20 of 26 (77%)** selected a primary field in AI, machine learning, clinical informatics, or NLP, and **14 of 26** selected healthcare; participants could select more than one field (main PDF p. 11).

Online consensus meetings were held on **22 and 24 April**. Items with **<50%** support as “essential” were highlighted for discussion; the article describes discussion until no panel member had further comments or disagreement, with consensus reached in all cases without a third party. This is not a rule that every retained item had to pass an identical voting threshold. The survey end date and first meeting date overlap as reported; no alternative chronology is inferred here (main PDF pp. 11–12).

The meetings agreed to modular categories; the steering committee approved their final grouping. The supplementary transcripts illuminate the reasoning about applicability, annotation, prompt development, compute proxies, and oversight. They are not evidence that every suggestion made during a meeting became a final requirement (supplement pp. 1–55, 74–118).

### Select both research design and task

The design categories in **Table 1** are:

| Design | Scope described in the paper |
|---|---|
| De novo LLM development (D) | Building a new language model from scratch, or substantially fine-tuning existing base models to develop new functionalities or to adapt to new tasks |
| LLM methods (M) | Quantitative or theoretical investigations of new architectures of model design, new computational methods to understand LLMs, new methods to evaluate LLMs and/or new methods to optimize LLM prompting |
| LLM evaluation (E) | Assessing or testing an existing LLM to determine its efficacy, accuracy or suitability for a specific task within healthcare; may also include evaluating the risks and biases arising from its use |
| LLM evaluation in healthcare settings (H) | Evaluating integration into a clinical workflow and effects on clinical, administrative, or workforce outcomes |

The task categories are **text processing; classification; long-form question answering; information retrieval; conversational agent (chatbot); documentation generation; summarization and simplification; machine translation; and outcome forecasting**. Table 1 places multiple-choice question answering under **classification**, rather than long-form question answering (main PDF p. 3).

Categories can overlap. The paper states that studies “may include more than one design and task” and that “Items applicable to every type and task covered in the study should be reported”; so, on this page's reading, a study cannot pick a single category to set aside requirements that apply to its other activities. The Methods text names the design categories more loosely than Table 1 (“LLM methods such as fine-tuning, prompt-engineering techniques and architecture modifications” and “intrinsic LLM evaluation”) and refers readers to Table 1 for definitions. Its list of task categories also differs from Table 1: it names eight, without information retrieval (main PDF p. 12). The authors acknowledge imperfect boundaries and anticipate future changes (main PDF pp. 2, 12).

### What the final checklist asks authors to report

The following paraphrases **Table 2**, rather than reproducing its full wording or its complete applicability matrix. The original design/task columns and conditional wording remain necessary when filling the checklist (main PDF pp. 4–5).

| Main item | Required subject of reporting, with important qualifications |
|---|---|
| 1 — Title | Development, fine-tuning and/or evaluation; task, population, and predicted outcome |
| 2 — Abstract | The separate TRIPOD-LLM for abstracts checklist |
| 3 — Background | Healthcare rationale and existing approaches; target population, intended use and intended users within the care pathway for E/H |
| 4 — Objectives | Which development, fine-tuning, or validation stages the study addresses |
| 5 — Data | Separate training, tuning and/or evaluation sources, distributions, text dates, preprocessing and quality checks, missingness and imbalance |
| 6 — Analytical methods | Model name, version and last date of training; development and alignment for M/D; generation/prompting/inference settings, as relevant, for M/D/E; initial and postprocessed outputs; classification details and, if applicable, probabilities and thresholds (C/OF tasks) |
| 7 — LLM output | Generative-output quality metrics for the listed generative tasks; downstream relevance and outcome/inference details for E/H; if outcome assessment requires subjective interpretation, the assessors' qualifications, instructions, demographics and interassessor agreement; comparison methods |
| 8 — Annotation | If annotation occurred: labeling guidelines and examples, annotator counts, multiple annotation and agreement, and annotator/model background |
| 9 — Prompting | If prompting occurred: design, curation and selection processes, and data used to develop prompts |
| 10 — Summarization | Preprocessing before summarization (SS task) |
| 11 — Instruction tuning/alignment | If used: instructions, data, evaluation interface and evaluating populations (M/D) |
| 12 — Compute | Resources or proxies, including machine/time/cost or inference/compute measures (M/D/E) |
| 13 — Ethical approval | Approving committee and informed consent or waiver |
| 14 — Open science | Funding and conflicts; protocol and registration for H; data and code availability |
| 15 — Public involvement | Involvement in research activities, or a statement of none (H) |
| 16 — Participants | Where patient/EHR data are used: data flow, characteristics, sample sizes and per-analysis counts; clinical-variable comparisons between development and evaluation data, if available, for clinical-outcome evaluations (E/H) |
| 17 — Performance | Prespecified metrics and/or human evaluation |
| 18 — LLM updating | If applicable: updated model and subsequent performance |
| 19 — Discussion and usability | Interpretation including fairness, limitations, and future research; data challenges, intended use/oversight, poor inputs and user expertise for E/H, with conditional clauses preserved |

“All” in an applicability column does not remove an item's internal condition, such as **“If annotation was done”**. For studies using existing LLMs, Table 2's footnote says users “should include reference(s) to reportable information if provided by the original developers or state that this information is not available” (main PDF p. 5).

### Details made concrete by the expanded checklist

- **Data provenance and dates.** Separate study data from information about an existing base model. If any synthetic data were used, expanded item 5a asks for the reasons and for how they were created and used, with code; 5c covers development and evaluation text dates. Preprocessing and missingness should be described in their relevant setting, rather than assuming the same issues apply identically to every corpus (supplement pp. 65–66).
- **Generation and postprocessing.** Explain inference settings and how they were chosen, constrained decoding if used, and transformations from initial output to final output. Item 6e asks for a rationale for the chosen classification thresholds (items 6c–e, supplement p. 67).
- **Evaluation and human judgment.** Describe the reference standard or scoring procedure, consistency across prompt variations, how metrics relate to downstream use, assessor instructions and background, how comparisons with other models are and are not fair, and any differences in the generation and evaluation process when performance is compared with humans. Closed-source models may change without a name change, which motivates reporting the inference date (items 7a–e, supplement pp. 67–68).
- **Overlap between prompt-development and evaluation data.** Expanded item 9b asks authors to “Report if there was any overlap between the datasets used to develop the prompts and to evaluate the methods”. On this page's reading, selecting a prompt is part of the study process that needs disclosure even when the model's weights are not updated; the paper itself reserves the term data leakage for test data used in training or fine-tuning (Box 2) (supplement p. 69).
- **Uncertainty and subgroups.** Expanded item 17 asks for overall and key-subgroup performance and says to **consider** confidence intervals and estimates of uncertainty in generated output. This wording should not be rewritten as either an unconditional CI mandate or a claim that CIs are impossible for LLM evaluation (supplement p. 71; MOESM5 transcript discussion, approximately 00:22:37–00:27:07).
- **Oversight and access.** For E/H designs, define the intended use, including the intended input, end-user and level of autonomy/human oversight, and (expanded item 19d) discuss barriers to access by the intended end-user; if applicable, also describe how poor-quality or unavailable input data should be assessed and handled, and what level of expertise is required of users. These are reporting considerations; the article explicitly places deployment reliability and observability outside its scope (items 19d–f, supplement p. 72; main PDF p. 6).

The page's `architecture_family: other` and `paradigm: other` classify the **guideline contribution**, not the architectures or learning paradigms of the LLMs it covers.

## Results

The outputs are a reporting checklist, a separate abstract checklist, an interactive completion website, and supporting examples and explanation. They are **not a model-performance experiment or a clinical-benefit estimate** (main PDF pp. 1–2, 8).

| Published checklist description | Reported count |
|---|---|
| Full checklist | **19 main items and 50 subitems** |
| Applicable across all research-design/task categories | **14 main items and 32 subitems** |
| Specific to particular designs or tasks | **5 main items and 18 subitems** |

These counts reproduce the authors' wording (main PDF pp. 1–2). Table 2's own rows do not reproduce the subitem figures: they list 39 lettered subitems and 10 unlettered main items (49 reportable rows), and the article does not explain how its 50 / 32 / 18 subitem counts were derived; no conversion is inferred here (main PDF pp. 4–5). **Figure 1 separately starts with 59 reporting items**, illustrating **57** after task selection and **50** after design selection. Its example uses classification and LLM evaluation. These are the figure's illustrated filtering counts, not counts that apply to every study; the text does not explicitly reconcile the figure's “59” with its main-item/subitem accounting. The two presentations are retained without inventing a conversion (main PDF p. 11, Fig. 1).

**Abstract checklist.** Table 3 labels its entries **2a–2l**: title, background, objectives, setting, data/splits, model identity, model-building steps, tasks/inputs/outputs, evaluation datasets/populations/endpoints and measures, results, broader implications/concerns, and registration. As with the full checklist, the research-design/task columns determine applicability (main PDF p. 8).

**Supporting materials.** The completed NYUTron checklist demonstrates mapping report items to page locations for de novo development, evaluation, and healthcare-setting evaluation, with classification and forecasting tasks. Its “N/A” and “None” entries are part of that example, not evidence that those items should be omitted in another study. The empty checklist supplies a reporting-location column; the expanded checklist explains what disclosures can look like. No additional NYUTron model-performance claim is inferred from the example (supplement pp. 56–73).

**Living update proposal.** The authors propose expert-panel meetings every **3 months**, review of intervening literature and public comments, steering-committee revision, and expert-panel review/approval. Review can leave a component unmodified, modify its substantive content (small editorial revisions are not a modification), merge or split components (only within a component type), or retire it (adapted from ref. 33). Expert panel members can trigger an ad hoc review “to accommodate major, unexpected changes in the field that warrant more urgent discussion”, and users are asked to cite the version used. This describes the publication-time plan, not verified evidence that every subsequent meeting or update occurred (main PDF pp. 3–6).

**Source differences retained.** The final main Table 2 item **7a** explicitly includes presence/type of errors. None of the three supplementary checklists reproduces “presence/type of errors”, and the expanded checklist (Supplementary Table 3) lists “similarity” among its examples. Expanded items **5d** and **6d** direct readers to **14e** for code, while the final main checklist assigns data availability to **14e** and code availability to **14f**. Main p. 2 also attaches reference **18** to its mention of TRIPOD+AI for abstracts, whereas the bibliography's reference 18 is GLUE. This list is selective: other wording differences between the main and supplementary checklists are not itemized here, and all three supplementary checklists carry the working title “The TRIPOD-LLM Statement: A Targeted Guideline For Reporting Large Language Models Use”. These source differences are not silently repaired or used to invent a separate bibliographic lineage key (main PDF pp. 2, 4–5, 9; supplement pp. 56–57, 60–61, 64, 66–67).

**Limits.** The authors acknowledge that expedited development can limit consensus and breadth of input. The guideline “was developed with text-only LLMs in mind”. The authors state that “Many of the reporting considerations will be shared between text-only LLMs and these multimodal models” (for vision-language models, “both text and image preprocessing should be reported”), and that “unique considerations may arise that merit discussion in future versioning of TRIPOD-LLM or related guidelines”; for example, “studies reporting the development of LLMs that use imaging data should report details of image acquisition”. “In the interim”, they suggest “that studies reporting the development and/or evaluation of a method that includes an LLM as a primary component use the TRIPOD-LLM statement”, acknowledging that “this may be subject to interpretation”; they advise “a common-sense approach to deciding on the appropriate reporting guideline”, and say users “may also refer to methodological guides from multiple AI fields, such as radiomics” (main PDF pp. 6–8). They also state that “LLM evaluation and validation require specialized expertise and resources”, and that the checklist “should be seen as part of a continuous process for evaluating LLMs due to the temporal and geographic-specific contexts these models inherit, which can impact the generalizability of performance and fairness across sites or at the same site over time”, so that effort “must be placed on understanding trends and heterogeneity of effects instead of single-point estimates that proclaim universal validation” (main PDF p. 8). They also expect the printed checklist to “likely become outdated” and direct users to the living website. Better reporting is an intended benefit, not measured proof of safety, fairness, reproducibility, or clinical effectiveness (main PDF pp. 6–8).

## Figures

No figure extraction was run at ingest, so no figure crops or `figures_manifest` are supplied. Figure 1 was inspected in the annotation-safe full-page render of main PDF p. 11; its description below follows that viewed image and its printed caption.

**Figure 1 — TRIPOD-LLM workflow.** A narrowing funnel shows the full checklist filtered first by research task and then by research design, ending in an online checklist that can be printed to PDF. The illustrated counts are **59 → 57 → 50**; the example is not a universal item-count rule. Source: Gallifant et al. (2025), *The TRIPOD-LLM reporting guideline for studies using large language models*, Fig. 1, main PDF p. 11. No source image is reproduced here.

Main **Table 1** defines the modules (p. 3), **Table 2** gives the full checklist/applicability matrix (pp. 4–5), and **Table 3** gives abstract reporting items (p. 8). **Box 1** describes changes from TRIPOD-2015/TRIPOD+AI (p. 6); **Box 2** defines terms in this guideline's context (p. 7). Supplementary Tables 1–3 are mapped in Background and summarized above. Text-empty transcript pages were rendered to read visible content and locate redaction bars; no inference is made about text behind those redactions.

## Key innovation

1. **Reporting varies along two axes.** Research design and LLM task jointly determine applicability, allowing the same guideline to cover model development, methodological research, evaluation, and healthcare use (main PDF Tables 1–2, Fig. 1).
2. **LLM-specific transparency within a living guideline.** Prompt development data, generation settings, output evaluation, human roles, model timing, and update versioning receive explicit attention. This is a reporting framework, not a new LLM architecture or training objective (main PDF pp. 2–8).

## Lineage

**Builds on.** No `lineage:` key; the ground is an owner ruling, read against the paper's own sentences quoted here. The paper presents itself as an extension of TRIPOD+AI: it is “an extension of the TRIPOD + artificial intelligence statement” (abstract, main PDF p. 1), and “Here we report the TRIPOD-LLM statement, an extension of TRIPOD + AI” (main PDF p. 2, reference 11). It also describes content carried forward: “The TRIPOD-2015 and TRIPOD + AI guidelines … and associated literature on reporting guidelines for LLMs were used to inform the initial candidate item list” (main PDF p. 11); “Box 1 summarizes noteworthy additions and changes to TRIPOD-2015 and TRIPOD + AI” (main PDF p. 2; cf. the Box 1 title, p. 6); and “the TRIPOD + AI for abstracts statement18 is revised (TRIPOD-LLM for abstracts; Table 3)” (main PDF p. 2; the superscript 18 is the paper's own, see “Source differences retained”). The paper runs no ablation. The predecessor guideline is described here and not entered as a `lineage:` key because on 2026-11-10 the owner ruled that this page, as a successor reporting guideline, withholds its predecessor guideline's key (`collins2024tripodai`) and describes it only in this prose; `_meta/decisions/0024` § Applied case, 2026-11-10 records that ruling as an owner decision on the framing presented, not as a verdict established from these quotations. The predecessor is Collins et al. (2024), *TRIPOD + AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods*, BMJ 385, e078378 (reference 11); its vault page is `wiki/sources/src-tripod-ai-2024.md`.

TRIPOD-2015 (Collins et al., 2015, *Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis (TRIPOD): the TRIPOD statement*, BMJ 350, g7594; reference 9) is named beside TRIPOD+AI as a source of “the initial candidate item list” (main PDF p. 11) and as one of the two guidelines to which Box 1 lists “noteworthy additions and changes” (main PDF p. 2), as Box 1's title, “TRIPOD-LLM noteworthy changes and additions to TRIPOD-2015 and TRIPOD + AI”, also says (main PDF p. 6); reference 9 is also the precedent for the Delphi rating scale (“as has been conducted in previous TRIPOD guidelines”, main PDF p. 11). No `lineage:` key is entered for it. Whether the owner's 2026-11-10 class ruling (`_meta/decisions/0024` § Applied case, 2026-11-10), which withholds the predecessor guideline keys of four named pages, this one among them, and describes them only in `## Lineage` prose, also covers TRIPOD-2015 is an open question. That record lists `collins2024tripodai` as this page's only key on the ruling date and does not name TRIPOD-2015 for this page. Its Boundary limits it to “the predecessor reporting-guideline keys of these four pages” and says it “decides nothing about any other key these pages carry or any other work they cite”. This page reads TRIPOD-2015, which Box 1's title presents beside TRIPOD+AI as a guideline TRIPOD-LLM changes and adds to, as one of those predecessor guidelines. That reading is the page's, not the owner's, and the coverage question is flagged for the owner's decision. Until it is answered, no key is entered. The living-update passage says its approach is “informed by processes established in developing living systematic reviews” and clinical practice guidelines (main PDF p. 3, references **33–36**: El Mikati et al., Cochrane Community, Akl et al., and Fraile Navarro et al.). This is a collective methodological influence, recorded here without expanding the bundle into individual lineage keys. The same passage narrows to one of them for a single component: the list of review actions (no modification, modification, merging, splitting, retiring) is “adapted from ref. 33” (El Mikati et al., 2022, a framework for living practice guidelines; main PDF p. 3). That sentence attributes to ref. 33 one of the things a component of the update process is made of (its list of review actions), and does not say that the guideline itself builds on that work; under the textual tests that govern emission (`_meta/decisions/0024` Q1, asked first, and `_meta/decisions/0021`), ref. 33 is therefore an ingredient, and no key is emitted for it.

**Led to.** Later derivative publications are not established by this source snapshot; no downstream derivation edge is asserted here.

## Connections

- [prompting](../concepts/prompting.md) (requires-disclosure) — prompt design, selection and development data affect interpretation of reported performance (items 6c and 9).
- [fine-tuning](../concepts/fine-tuning.md) (requires-disclosure) — training changes and alignment need details distinct from inference-time inputs (items 6b and 11).
- [in-context-learning](../concepts/in-context-learning.md) (clarifies) — Box 2 defines in-context learning as learning “a new task from examples provided within the prompt at inference time”, and separately defines fine-tuning as further training of a pretrained model (main PDF p. 7); Box 2 notes that its definitions “relate to the specific context of TRIPOD-LLM” and are “not necessarily applicable to other areas of research”, and the vault concept page also counts instruction-only prompting as in-context learning.
- model-evaluation (structures-reporting) — disclose evaluation data, metrics, human judgment, comparators and intended use; evaluation of generated text here uses metrics such as “consistency, relevance, accuracy and presence/type of errors compared to gold standards” (item 7a); this is a **forward link**, with no current concept page (Table 2).
- data-leakage (requires-disclosure) — The Discussion ties training-data cut-off dates to “the potential for data leakage or contamination during evaluation”, and expanded item 9b separately asks about overlap between prompt-development and evaluation data; this is a **forward link**, with no current concept page (main PDF p. 6; item 5c; expanded item 9b).

## Common confusions

- **Reporting completeness versus study quality or deployment readiness.** A filled checklist supports scrutiny; it neither repairs methods nor certifies safe use. The paper explicitly says that “The checklist is not a quality appraisal tool” and that TRIPOD-LLM “does not prescribe how to develop or evaluate LLMs specifically” (main PDF p. 2), although reporting its items “will help users understand and appraise the quality of LLM study methods” (main PDF p. 6).
- **TRIPOD-LLM versus CANGARU and CHART.** The paper names CANGARU (ChatGPT, generative artificial intelligence and natural large language models for accountable reporting and use) and CHART (Chatbot Assessment Reporting Tool) as “complementary guidelines that relate to generative AI more broadly and chatbots specifically” (main PDF p. 2, references 31–32). Covering chatbot tasks does not make TRIPOD-LLM the only reporting guideline relevant to such a study.
- **TRIPOD-LLM versus TRIPOD+AI.** Both are TRIPOD statements, and the paper calls TRIPOD-LLM “an extension of TRIPOD + AI” (main PDF p. 2). It also says that LLMs raise challenges “not fully addressed by original TRIPOD guidelines or their newer extensions as we shift from classifier AI models to generative AI”, and that “This expansion broadens the TRIPOD scope beyond its original focus on prediction models” (main PDF p. 2). Box 1 says “A dedicated checklist has been developed to address the unique aspects of reporting LLMs” (main PDF p. 6); that checklist covers “key aspects from title to discussion” (main PDF p. 1) and comes with its own abstract checklist, which revises TRIPOD+AI for abstracts (main PDF p. 2; Table 3). Outcome forecasting is one of TRIPOD-LLM's own task categories (Table 1, main PDF p. 3). The article does not say whether an LLM study that forecasts outcomes should also complete TRIPOD+AI (a consensus-meeting transcript discusses the point, supplement p. 12, but transcripts are deliberations, not adopted guidance); its nearest guidance, given for multimodal models, suggests that studies of “a method that includes an LLM as a primary component use the TRIPOD-LLM statement” and acknowledges that “this may be subject to interpretation” (main PDF p. 7). The predecessor's own scope is described on its vault page, `wiki/sources/src-tripod-ai-2024.md`.
- **General “LLM” versus the paper's operational scope.** The article uses LLM to include chatbots and was developed with text-only models in mind. Its generative/autoregressive description is offered “in the simplest possible terms” (main PDF p. 2) and is not a definition of every possible [language-model](../concepts/language-model.md) architecture (main PDF pp. 2, 6–8; Box 2).
- **Task versus research design.** Classification is a task; evaluation is a design. A study may occupy multiple categories, and items applicable to every type and task covered in the study should be reported (Tables 1–2; Methods).
- **Prompting versus [instruction tuning](../concepts/instruction-tuning.md) and alignment.** A prompt is “The query or instruction that is input into an LLM to elicit a response” (Box 2); in the vault's terms ([prompting](../concepts/prompting.md)) it leaves the model's weights unchanged. Instruction tuning is “A fine-tuning approach where models are trained on datasets consisting of natural language instructions and their corresponding desired outputs” (Box 2), and the paper uses alignment for preference ranking (main PDF p. 2), with alignment strategies such as reinforcement learning and direct preference optimization (item 6b). Both of the latter involve further training: instruction tuning is “A fine-tuning approach”, and Box 2 defines reinforcement learning as a technique that “trains a model to optimize its output according to humans’ preferences”. Instructions to human assessors or preference raters are also distinct from the instruction given to the model (items 7d and 9; for labelers in the alignment process, expanded item 6b, supplement p. 66).
- **Similarity versus factual accuracy.** Overlap-based automated scores need not detect hallucinations or omissions. Human assessment also needs its criteria and assessors disclosed (main PDF p. 2; item 7).
- **Model version versus data date versus inference date.** These answer different questions. A model name alone may not reveal a closed service's changes; unknown developer information should be declared unavailable (items 5c, 6a, 7c; expanded checklist).
- **Final checklist versus meeting proposal.** The transcripts preserve debates, including claims about CIs and suggestions for additional items. Their presence in the record does not make them an endorsed statistical principle or a final reporting requirement.

## Glossary terms

- **LLM:** the paper uses the term “to refer to both LLMs and chatbots” (main PDF p. 2), in the context of biomedical and healthcare studies.
- **Hallucination:** generated text unrelated or loosely related to input, often involving fabricated or inaccurate information; Box 2 gives confabulation as “An alternative term for hallucination, highlighting the production of false information that is not intended to deceive”.
- **Prompt engineering:** designing inputs to elicit desired responses, including iterations, examples, and chain-of-thought prompting (Box 2).
- **Instruction tuning:** further training with instruction/desired-response pairs (Box 2). Main PDF p. 2 also names this chatbot component “question answering (referred to as instruction tuning or supervised fine-tuning)”, a training step distinct from the long-form question-answering task (Table 1).
- **Alignment:** the paper's term for preference ranking (main PDF p. 2); for M/D designs, item 6b asks for the alignment strategy (for example, reinforcement learning and direct preference optimization) and alignment goals (for example, helpfulness, honesty and harmlessness).
- **Temperature:** a parameter that changes randomness by scaling logits before softmax (Box 2).
- **Data leakage:** “The use of test data during model training and/or fine-tuning, resulting in a model that performs better than the corresponding performance on unseen data”; prompt-development overlap is additionally requested in expanded item 9b (Box 2; supplement p. 69).
- **Living guideline:** a statement with a defined review/revision process whose users are requested to cite the version they used (main PDF pp. 3–6).

## Quotes

> “The checklist is not a quality appraisal tool.” — Main PDF p. 2, “The TRIPOD-LLM statement.”

> “Items applicable to every type and task covered in the study should be reported.” — Main PDF p. 12, Methods.

## Open Questions

- Which refinements will make research-design/task categories easier to apply without discarding requirements for overlapping studies? The authors explicitly acknowledge imperfect and overlapping categories (main PDF pp. 2, 12).
- Which additional reporting details are needed for multimodal systems with an LLM component? The article says that for vision-language models “both text and image preprocessing should be reported”, but that “unique considerations may arise that merit discussion in future versioning of TRIPOD-LLM or related guidelines”, giving as its example that “studies reporting the development of LLMs that use imaging data should report details of image acquisition” (main PDF pp. 6–7).
- How much do guideline adoption and living updates actually improve reporting, reproducibility, or downstream care? Those effects are aspirations in this consensus statement, rather than measured outcomes (main PDF pp. 6–8).
- For a concrete EHR text study, can readers identify the base-model version, data dates, prompt-development/evaluation separation, reference-standard assessment, and intended oversight? This is a source-derived reading application, not a new validation recipe (Table 2; expanded items 7 and 9).

