---
title: Will Autonomous AI Exceed AI-Aided Physicians as the Best Medical Care?
type: source
tags: [AI, LLM, medicine, clinical-evaluation, human-AI-collaboration]
created: 2026-10-04
last_updated: 2026-12-28
status: cross-verified
sources: [emanuel2026autonomous]
citation_key: emanuel2026autonomous
doi: 10.1001/jama.2026.15380
url: https://jamanetwork.com/journals/jama/fullarticle/2852952
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: The Perspective argues for comparing AI alone directly with physician-controlled hybrids and distinguishes who controls the final clinical decision.
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-19
audited_by: paper-audit-v0.20.0
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-19
venue: JAMA
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Will Autonomous AI Exceed AI-Aided Physicians as the Best Medical Care? (2026)

## TL;DR

Emanuel and colleagues argue that, in cognitive medical functions, AI-alone care “is likely to be better than physician-only or physician-AI hybrid care”: when AI alone is consistently superior to humans alone, they argue, hybrids with humans in the loop are likely to worsen rather than improve AI performance, and they read the studies published since 2024 as suggesting that AI alone is currently equivalent or superior to humans alone at 5 core cognitive tasks (radiology excepted). Their Perspective assembles comparative evidence and forecasts that superior autonomous AI will likely be ready to be deployed in “some, maybe many” workflows by 2030, while acknowledging significant implementation barriers; it is not a new clinical trial establishing superior comprehensive patient care. The article and supplement retain counterexamples, mostly simulated-task evidence, workflow-dependent comparisons and substantial implementation and safety barriers.

## 🎓 For the newcomer

- **Intuition.** Adding a doctor to an AI system may catch AI errors, but it may also introduce errors by rejecting a correct recommendation. The authors argue that the balance changes as the AI's task performance improves; they ask whether the hybrid actually beats AI alone, not just whether it improves on unaided doctors.
- **Prerequisites.** [language-model](../concepts/language-model.md) explains the model class; [in-context-learning](../concepts/in-context-learning.md) explains how task instructions affect use; [fine-tuning](../concepts/fine-tuning.md) helps distinguish adapting a model from merely changing prompts. These are background concepts, not evidence that every system in the tables was fine-tuned.
- **Analogy — explicitly an analogy, not an identity.** A diagnostic-study comparison needs separate groups for AI alone, doctors alone and their combined workflow. Comparing only doctors with versus without AI resembles evaluating a combined strategy without measuring the alternative strategy on its own: it cannot establish that the combination is best. This analogy illustrates comparator choice; it does not equate vignette scores with clinical outcomes or make heterogeneous studies a single randomized comparison.
- **Why it mattered.** The paper challenges the assumption that keeping a physician in charge automatically supplies the best care. Its useful question is empirical and workflow specific: who makes the final decision, on which task, with what information, and with what measured consequences?

## Background

**Source and scope.** Ezekiel J. Emanuel, Abe Baker-Butler, Neal Khosla and Vinod Khosla; Perspective in *JAMA* 336(11), 915–918; published online August 17, 2026. Emanuel and Baker-Butler are designated co–first authors. The page uses the complete owner-supplied four-page journal PDF and 59-page Supplemental Online Content through annotation-safe extracts. The supplement contains **eTable 1 (AI alone vs physicians alone)** and **eTable 2 (AI alone vs physician-AI hybrids)**; it is scientific evidence material, not merely administrative reporting.

The authors dispute the prevailing physician-led framing of medical AI. Their argument concerns five cognitive tasks: eliciting relevant information, differential diagnosis, diagnostic testing, guideline-concordant treatment and chronic-disease management. Physical examination and procedures are distinct implementation constraints. (pp. 915, 917.)

Relevant disclosed interests include Neal Khosla's role at Curai Health and Vinod Khosla's investments in OpenAI, Curai Health and Limbic. These are source disclosures, not an explanation assumed for the authors' conclusions. (p. 917, Article Information.)

## Method

### An evidence-based argument, not a new model or trial

The Perspective reviews comparative studies and uses two supplementary tables to organize task, case material, evaluator, AI model, human/hybrid comparator, comparative performance and limitations. The tables include favorable findings, physician advantages, hybrid advantages and comparisons with no clear difference. There is no newly trained architecture, common experimental protocol or new pooled estimator specified by this Perspective; `architecture_family: other` and `paradigm: other` classify the article's contribution, not every cited model.

The authors describe a lookback beginning January 1, 2024, motivated by rapid model improvement. The table end notes explicitly add selected studies outside the stated criteria. eTable 1 names seven exceptions, including older chronic-disease studies; eTable 2 adds seven selected examples and three reviews. Thus the tables' contents should not be treated as a uniform cohort of studies meeting one date/task criterion or as a preregistered systematic-review protocol. (Supplement, end notes to eTables 1–2.)

### Stated scope limit and assumptions

The authors' claim about AI alone versus physicians alone excludes radiology, which they call “a domain in which AI alone does not reliably exceed physicians”; outside radiology they count only 9 studies published since January 1, 2024, that concluded physicians alone are equivalent or superior to AI alone. They discount such contrary evidence on stated grounds: most of those studies “exclude the best AI models, are outdated, or have methodological flaws”. For example, a study of 80 emergency and intensive care cases in which humans alone exceeded AI alone excluded OpenAI's and Google's LLMs, and in an 83-study meta-analysis reporting no significant difference between AI and all physicians but worse performance by AI than expert physicians, 80 of the 83 studies used outdated versions of ChatGPT. They add that comparisons often use LLMs out of the box rather than with customized prompts and agent architectures, so that “existing studies may systematically underestimate AI performance”. In the other direction, they report Bean et al's finding that the “transmission of information between the LLM and the user” is a particular point of failure, and state that this failure “is not detected when text-based clinical vignettes are fed directly to LLMs, as they are in many simulated studies, which may overestimate AI clinical performance” (p. 917). These are the authors' assumptions for weighing the evidence, not results that the tables establish. They also grant that some evidence suggests humans alone currently match or exceed the best AI alone at particular tasks, such as diagnosing paroxysmal atrial fibrillation and cases with atypical features. (pp. 915–917.)

### Who controls the hybrid matters

The central conditional argument is that when AI alone is consistently superior to humans alone, AI alone surpasses human-AI hybrids: hybrid care with humans in (or on) the loop is likely to worsen rather than improve AI performance. The article distinguishes **physician-controlled hybrids**, where the human controls the final decision, from **AI-controlled hybrids**, where human input is aggregated under an AI/algorithmic decision process. It discusses favorable AI-controlled hybrid results separately; “hybrid” does not identify one intervention. (pp. 915–916; eTable 2.)

The authors propose algorithm aversion, errors in deciding when to trust AI, and deskilling as mechanisms that could explain poorer human-controlled performance. They also acknowledge that integrating humans in the loop “catches some AI errors and adds insights”, but add that these benefits dwindle as AI improves and exceeds humans, whereas physician-introduced errors remain constant or increase. On workflow design, they cite one study (Agarwal et al in eTable 2) showing that “the design of hybrid workflows can affect hybrid performance” and note insufficient testing of which AI implementations are optimal, but judge that “as long as a hybrid is human controlled, workflow design improvements seem unlikely to eliminate the human-introduced error present in hybrids and absent in AI alone”. These are the Perspective's explanatory claims, not mechanisms newly established by an intervention experiment here. (pp. 916–917.)

## Results

### Selected numerical evidence reported in the main article

These are **results quoted from other studies by the Perspective**, not newly generated estimates. Values retain the article's precision and comparator scope.

| Evidence example | Values as reported | Comparator and limitation | Source |
|---|---|---|---|
| AMIE information elicitation | 159 simulated OSCE scenarios; complaints 97% vs 50% favorable; systems review 88% vs 35%; medical history 85% vs 50%; family history 50% vs 21%; medication history 68% vs 45%; P < .001 for all comparisons | Physician judgments of patient-actor encounters, not real-patient outcome rates. | p. 915; eTable 1, Tu row |
| ChatGPT o3 diagnosis | Final diagnosis ranked first in 60% of 377 cases; physicians 15.9% in a 302-case subset | Different stated case denominators; curated complex cases, with possible training-data overlap noted in the supplement. | p. 915; eTable 1, Buckley/McDuff rows |
| Microsoft AI Diagnostic Orchestrator | 56 complex cases; $8000 budget; correct final diagnosis 4.02 times more frequently, at 19.1% lower cost ($2396 vs $2963) | Physicians lacked colleagues, textbooks and internet; this is not ordinary unrestricted clinical practice. | p. 915; eTable 1, Nori row |
| Voice-based insulin dosing | 16 patients per group; optimal-dose time median 15 vs >56 days (P = .006); adherence 83% vs 50% (P = .01); distress difference −3.6 points (P = .03) | A cited 2023 randomized trial; comparator included physician-titrated insulin and automated daily voice reminders to log insulin. | p. 915; eTable 1, Nayak row |
| Conditional human-AI collaboration meta-analysis | 106 experiments, at least 20 in medicine; when humans alone were better, hybrids vs humans alone: g = 0.46, 95% CI 0.28–0.66, t104 = 5.06, 2-tailed P < .001; when AI alone was better, hybrids vs AI alone: g = −0.54, 95% CI −0.71 to −0.37, t104 = −6.20, 2-tailed P < .001 | The two effects use different reference arms: hybrids improved on humans alone in the first subgroup and performed worse than AI alone in the second. Mixed domains and tasks, not a clinical-outcome effect. Content-creation results were not limited to the subgroup where AI alone was better. | p. 916; eTable 2, Vaccaro row |
| GPT-4 diagnostic reasoning | AI alone median 92%, 95% CI 76%–100%, IQR 82%–97%; physicians using GPT-4 76%, IQR 66%–87% | Clinical vignette comparison, with study-author evaluation disclosed in the supplement. | p. 916; eTable 2, Goh row |

### What the supplement adds to the interpretation

- **Real cases are not necessarily real encounters.** eTable 1 describes curated case reports, simulated patient conversations, structured discharge-summary inputs and study-specific evaluators. Possible case overlap with model training and unequal information access recur as limitations. (Buckley, McDuff, Ferber and Tu rows.)
- **Comparator exposure may be uncertain.** The Zeltzer row notes that physicians had access to AI recommendations but may or may not have viewed them; it also describes a single-center retrospective study with unblinded adjudication. Preserve that uncertainty when reading the main article's treatment comparison.
- **A favorable point estimate can carry uncertainty.** The Brodeur row in eTable 2 reports a diagnostic comparison of o1-preview with previously studied GPT-4-assisted physicians: 18.6% higher, 95% CI −2.0% to 39.3%, p = 0.076. The article explicitly notes the absence of a direct o1-preview-hybrid comparison. This does not establish that a newer model beats a hybrid using the same newer model. (p. 916; eTable 2, Brodeur row.)
- **Counterexamples are part of the evidence.** eTable 1 includes physician advantages or comparable performance in particular diagnostic tasks and chronic-disease settings. eTable 2 separately lists physician-controlled hybrid advantages, AI-controlled hybrid advantages and no-difference findings. Colon-lesion results depend on how uncertain AI outputs are scored; a hyperlipidemia hybrid advantage is a simulation with unspecified assumptions. (eTable 2, Reverberi, Ucdal, Zoller, Ruffle, Wu and Goh rows.)
- **Limited tasks do not establish whole-care superiority.** The supplement repeatedly records small or selected case sets, simulated workflows, missing real-world outcomes, potential publication bias and differences from normal clinical resources. Its limitation columns are essential to the comparison, not optional footnotes.

**Source-format note.** The Vaccaro row of eTable 2 prints two-tailed P = .000 where the main article prints P < .001. The results table above follows the main article's inequality; the supplementary formatting difference is retained here rather than treated as a literal zero probability or silently harmonized.

### Caveats and forecast

Most comparisons are simulations of discrete cognitive tasks. The authors call for real clinical encounters and more direct AI-alone versus hybrid comparisons. Their caveats include brittle performance under adversarial stress, failures in communication between users and LLMs, publication bias, insufficient workflow testing, physical procedures requiring physicians, liability/regulatory/reimbursement barriers, engineering costs, internet loss, cyberattacks and hallucinations. (p. 917, “Caveats and Additional Research”.)

The forecast that superior autonomous AI will likely be ready for cognitive tasks in “some, maybe many” workflows by 2030 is the authors' prospective judgment. It is not an observed deployment outcome, a general recommendation to replace physicians, or a measured effect on patient morbidity or mortality. (p. 917, Conclusions.)

## Figures


The visual evidence consists of supplementary **eTables 1–2**, whose full text was read. Selected quantitative rows are transcribed in Results, with study limitations retained in prose. Main p. 916 and supplement PDF pp. 46–47 were also viewed as annotation-hidden renders; this is a selected-page check, not a claim that all 59 supplementary pages were visually inspected. No standalone table images are reproduced. Source: Emanuel, Baker-Butler, Khosla and Khosla (2026), *Will Autonomous AI Exceed AI-Aided Physicians as the Best Medical Care?*, main article and Supplemental Online Content, eTables 1–2.

## Key innovation

The useful organizing distinction is between **augmentation relative to unaided physicians** and **superiority relative to AI alone**. The paper also separates physician-controlled from AI-controlled combinations. Its contribution is an argument about the appropriate comparators and decision authority, supported by a heterogeneous evidence inventory; it is not a validated universal ranking of medical-care systems.

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

## Connections

- [src-amie-ddx-2025](src-amie-ddx-2025.md) (reviews) AMIE: The commentary discusses AMIE’s diagnostic accuracy. In the study’s published cases, AMIE included the correct diagnosis among its leading suggestions more often than physicians working alone or with the system.
- [src-llm-physician-reasoning-2026](src-llm-physician-reasoning-2026.md) (reviews) LLM on a physician's reasoning tasks: The commentary reports that o1-preview working alone scored higher on the same cases than an earlier model. It notes that the study made no direct comparison with physicians using o1-preview.
- [src-sequential-diagnosis-2026](src-sequential-diagnosis-2026.md) (reviews) Sequential diagnosis with language models: The commentary uses the study on sequential diagnosis as its example that AI can choose tests better than physicians: held to a fixed budget, the system reached the right diagnosis more often and at lower cost than physicians who had no colleagues, textbooks or internet to consult.
- [src-amie-multimodal-2026](src-amie-multimodal-2026.md) (related) Multimodal AMIE: Both discuss tests of Google’s AMIE against physicians in simulated consultations. The commentary reports how AMIE elicited patients’ complaints, and the other study tests a version that can also interpret images and documents.
- [src-llm-vs-clinical-ai-2026](src-llm-vs-clinical-ai-2026.md) (related) General-purpose LLMs and clinical AI tools compared: Both ask how well AI performs medical tasks, but against different comparators: the commentary weighs AI alone against physicians and against physicians aided by AI, while the other study compares general-purpose language models with specialised clinical AI tools.
- [clinical-ai-deployment-and-safety](../concepts/clinical-ai-deployment-and-safety.md) (related) Clinical AI deployment and safety: The article expects artificial intelligence that works without a doctor to be ready for some medical tasks soon. It touches on safe introduction into care by calling for urgent work on liability and regulation.
- [clinical-ai-diagnostic-evaluation](../comparisons/clinical-ai-diagnostic-evaluation.md) (related) Clinical-AI diagnostic evaluation: The commentary discusses how studies compare AI with physicians on diagnosis and other medical tasks. It notes that most studies simulate individual tasks instead of observing real clinical encounters.

## Common confusions

- **AI-aided doctors beat doctors alone ⇒ the hybrid beats AI alone.** The first comparison does not establish the second; a direct AI-alone arm is needed.
- **Human-in-the-loop vs AI-controlled collective.** Both combine inputs, but the final decision rule differs and may change performance.
- **Diagnostic reasoning score vs patient outcome.** Vignette scores, expert preferences, guideline concordance and patient morbidity are different endpoints.
- **Real patient case vs live clinical care.** A curated case report or discharge summary may omit the communication and operational difficulties of an actual encounter.
- **Latest standalone model vs older-model hybrid.** Such a comparison does not isolate the benefit or harm of adding a human to the same model.
- **All medical work vs cognitive tasks.** The authors explicitly separate cognitive performance from procedures and examinations that AI cannot yet perform autonomously through robotics.
- **Prediction vs demonstrated result.** The 2030 statement is a forecast with qualifications, not an achieved clinical milestone.

## Glossary terms

- **Autonomous AI / AI alone:** a system supplying task decisions without a physician controlling each final decision, as classified in the cited comparison.
- **Physician-controlled hybrid:** an AI-assisted workflow with final decisions under physician control.
- **AI-controlled hybrid:** a combined workflow in which AI/algorithmic aggregation controls the final output.
- **Algorithm aversion:** reluctance to rely on an algorithm, discussed as one possible mechanism for harmful overrides.
- **Deskilling:** reduced human skill after reliance on assistance, a concern raised by the authors.
- **OSCE:** objective structured clinical examination; the cited scenarios use patient actors.
- **Guideline concordance:** agreement with recommended care, distinct from a directly measured improvement in patient outcomes.
- **Tail risk:** uncommon but potentially severe failures, such as infrastructure loss or cyberattack, discussed in the deployment caveats.

## Quotes

- “necessary but insufficient for clinical implementation” — p. 917, “Caveats and Additional Research”, describing cognitive-task superiority over hybrids.
- “some, maybe many, workflows by 2030” — p. 917, Conclusions; a qualified forecast, not a measured result.

## Open Questions

1. What do prospectively evaluated, matched AI-alone/physician-alone/hybrid workflows show in real clinical encounters?
2. How much of a performance difference comes from the model version, case selection, available resources or who controls the final decision?
3. Which outcomes measure patient benefit and harm beyond diagnostic or guideline-concordance scores?
4. The authors judge that workflow design is unlikely to eliminate human-introduced error while a hybrid is human controlled; what evidence beyond the one study they cite (Agarwal et al) bears on whether deliberate design and training can retain human benefits without adding harmful overrides?
5. How should tail risks, physical procedures, costs, liability, regulation and reimbursement alter a deployment decision?
6. How do publication bias and selected exceptions affect the Perspective's claimed overall direction of the evidence?
