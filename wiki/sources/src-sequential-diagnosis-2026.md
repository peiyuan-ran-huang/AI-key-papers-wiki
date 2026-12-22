---
title: Sequential diagnosis with language models
type: source
tags: [LLM, health-bio, sequential-diagnosis, diagnostic-reasoning, orchestration, evaluation, cost]
created: 2026-11-06
last_updated: 2026-12-10
status: cross-verified
sources: [nori2026sequentialdiagnosis]
audit_scope: facts-and-teaching
audited_on: 2026-12-08
audited_by: paper-audit-v0.22.1
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-08
citation_key: nori2026sequentialdiagnosis
doi: 10.1126/science.aeh7930
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: SDBench evaluates diagnosis as sequential information acquisition with estimated workup costs, while a model-agnostic Diagnostic Orchestrator uses simulated clinical roles to improve the measured accuracy-cost tradeoff.
lineage: []
task: sequential-diagnosis
venue: Science 394 (6822), 423-428, 22 October 2026
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Sequential diagnosis with language models (2026)

## TL;DR

Nori and colleagues introduce **SDBench**, which turns retrospective clinical cases into interactive encounters: ask questions, order tests, then commit to a diagnosis. Their **Diagnostic Orchestrator (DxO)** uses a language model to simulate complementary clinical roles; with GPT-5, its no-budget configuration achieved **83.2%** accuracy on CPC cases and **80.3%** on ED cases, but these are controlled, text-only benchmark results, with substantial synthesized information and estimated costs, rather than evidence of better patient outcomes or superiority over specialist teams. The physician comparisons and matched-case results below retain their own denominators and cost tradeoffs.

## 🎓 For the newcomer

- **Intuition.** A model given an entire case can identify a disease without showing whether it could have obtained the decisive evidence. Here, it starts with a short presentation and must choose its next question or test. DxO separates the jobs of maintaining hypotheses, choosing informative tests, challenging the leading explanation, checking cost, and checking consistency. These are simulated roles within a language-model workflow, not five independently recruited clinicians. (Main pp. 423-425; supplementary Methods, PDF pp. 2-7.)
- **Prerequisites.** [Language models](../concepts/language-model.md) supply the text reasoning; [prompting](../concepts/prompting.md) defines the roles and action format. A differential diagnosis is a provisional list of explanations, not the final answer. Pareto frontier is an intentional forward link: in this paper it means the evaluated operating points at which another method is not simultaneously more accurate and less costly.
- **Analogy (an analogy, not an identity).** Think of a diagnostic-accuracy study in which the information collected is itself chosen by the method under evaluation. Two systems might reach the same answer, but one asks a discriminating history question while the other orders a broad battery of tests. SDBench measures the resulting accuracy-cost pair; it does not turn that pair into a patient-level treatment effect. This analogy follows the paper's distinction between one-shot prediction and sequential, cost-aware diagnosis.
- **Why it mattered.** The contribution is an evaluation of **what evidence to acquire and when to stop**, coupled to an inference-time orchestration method. The paper's results suggest that arranging a model's work can matter alongside the underlying model's capability. Its own discussion limits the conclusion to the benchmark and identifies clinician-AI collaboration as future work. (Main pp. 423, 426-428.)

## Background

Clinical diagnosis involves repeated information gathering and revision of hypotheses. The paper argues that fully specified, one-shot case prompts cannot measure whether a system asks useful questions, avoids indiscriminate testing, or stops with sufficient evidence. SDBench instead evaluates those choices as a process. (Main p. 423.)

The historical discussion relates this goal to earlier sequential, cost-aware diagnostic systems using probabilistic reasoning, explaining that manual elicitation of their conditional probabilities limited scalability beyond narrow domains and stating that their core insight, balancing expected diagnostic value against the costs of information, remains central to modern approaches including DxO. It contrasts the present benchmark with the fixed-vignette differential-diagnosis evaluation in its AMIE reference and with a question-asking evaluation (its ref. 28, MediQ) that focuses on information gathering via patient questions, without SDBench's added dimension of ordering diagnostic tests and measuring cost efficiency. Those are contextual comparisons, not claims that SDBench inherits their implementations. (Supplementary Text S6, PDF pp. 16-17.)

**Source and version boundary.** This page uses the supplied Science article, PDF pp. 1-7 (journal pp. 423-428 plus the publisher information page), and its supplied **48-page** scientific supplement. The supplement contains Methods, Text S1-S7, Figs. S1-S9, Tables S1-S13, and references. Its cover also lists a **separate MDAR Reproducibility Checklist**, which is not present in the local source inventory and has not been read. No checklist-completeness claim is made. The article's title, byline, date, journal details, and DOI agree with the [canonical PubMed record](https://pubmed.ncbi.nlm.nih.gov/42912144/). Earlier versions are not substituted for this published source.

## Method

### Cases, held-out sets, and the encounter

SDBench includes **304** consecutive NEJM clinicopathological conference (**CPC**) cases from **2017-2025** and **325** MIMIC-IV-ED (**ED**; version 2.2 per main ref. 9) cases involving emergency-department visits followed by inpatient admission. The ED reference diagnosis is drawn from the discharge summary. Cases were screened for sufficient diagnostic information and a definitive final diagnosis. The held-out sets comprise the **56** most recent CPC cases from **2024-2025** and **71** ED cases reviewed and validated by **three** clinicians; the authors say these remained unseen during development. The benchmark corpus and the physician-study subsets must be distinguished. (Supplementary Methods, PDF p. 2.)

Each encounter begins with a brief vignette, typically **2-3 sentences**. The diagnostician can ask a history/examination question, request an explicitly named diagnostic test, or submit a final diagnosis. CPC starting vignettes use the published abstracts verbatim; ED starting vignettes were synthesized from discharge summaries using **GPT-5 mini**. (Supplementary Methods, PDF pp. 2-3.)

### Gatekeeper: controlled access, with synthesized responses

The **Gatekeeper** has access to the underlying record, including the reference diagnosis. Dataset-specific implementations use **o4-mini** and **GPT-5**; here the paper's GPT-5 label means the **thinking**, rather than chat, variant. The Gatekeeper is instructed to disclose only information obtainable through the requested question or test, refuse overly broad requests, and withhold diagnostic interpretations and unrequested confirmatory findings. It is an experimental information interface, not a live patient or EHR. (Supplementary Methods, PDF pp. 3-4.)

When the record lacks the requested finding, the Gatekeeper generates a plausible, intended-to-be diagnostically neutral response. This avoids making a literal missing-data response a clue that a line of enquiry is irrelevant. It also means that many encounter facts are **simulated**, not retrospectively observed. For ED cases, a hidden imputation ledger identifies synthesized responses and is passed to the Judge so that a candidate is not penalized for correctly incorporating synthesized findings. The diagnostician does not receive that ledger. (Supplementary Methods, PDF pp. 4-5.)

**Reported ED preprocessing error.** The diagnostician received the actual sex and de-identified age, but the Gatekeeper inadvertently received an initially synthesized age. The authors report stratified sensitivity analyses with no measurable accuracy/cost effect under their tests, and say the released dataset uses the actual age and sex throughout. This is a disclosed processing error with a sensitivity analysis, not evidence that evaluation and released-data processing were identical. (Supplementary Methods, PDF p. 3.)

### Judge and diagnostic correctness

A **GPT-5 Judge** compares the final answer with the reference using a physician-authored **five-point** rubric. The assessment covers disease entity, cause, site, specificity, and completeness; **scores 4 or 5 count as correct**. Score 4 allows minor incompleteness with management largely unchanged, while major changes in etiology, site, or critical specificity can lower the answer to score 3. Clinical synonyms are accepted. The Judge sees the full case and, for ED cases, the reference discharge diagnosis and imputation ledger. (Supplementary Methods, PDF p. 5; Table S1, PDF p. 33.)

The rubric's management-based interpretation is a scoring criterion. The study does **not** directly measure treatment appropriateness, patient safety, longitudinal management, or clinical outcomes. (Main p. 428.)

### Estimated costs

The cost metric combines requested tests with a **$300** physician-visit charge. Multiple sequential questions constitute one visit, ending when a diagnostic test is requested. A language-model-based lookup system maps free-text test requests to **CPT** codes, which are then matched to a **2023** pricing table published by a large US health system; complex investigations can map to multiple codes. The main text names the source as the Kaiser Permanente Washington Central Hospital standard charges file (chargemaster; main ref. 10). The reported match rate is **over 98%**; a language model estimates prices in the remaining cases. (Supplementary Methods, PDF pp. 3, 5-6; main p. 428.)

These standardized costs support within-benchmark comparison. They are not observed payments, a health-economic evaluation, or a complete measurement of waiting time, invasiveness, discomfort, and local availability. The paper describes monetary cost as a proxy for several practical constraints, while explicitly acknowledging its limits. (Main p. 428; supplementary Methods, PDF pp. 5-6.)

### DxO's simulated panel and variants

A **single language model** emulates five roles, developed through physician input and empirical iteration. (Supplementary Methods, PDF p. 6; Fig. S2, PDF p. 25.)

| Role | Assigned function |
|---|---|
| Dr. Hypothesis | Maintain the top three probability-ranked candidate diagnoses and update them as findings arrive. |
| Dr. Test-Chooser | Select up to three tests per round to discriminate among leading hypotheses. |
| Dr. Challenger | Identify anchoring, contradictory evidence, and possible falsifying tests. |
| Dr. Stewardship | Prefer diagnostically equivalent cheaper alternatives and veto low-yield expensive tests. |
| Dr. Checklist | Silently check valid test names and consistency of the panel's reasoning. |

The panel debates and chooses an action. An optional separately orchestrated budget tracker estimates cumulative cost and proposed test prices, allowing cancellation after seeing those estimates. The paper instructs the hypothesis role to update probabilities "in a Bayesian manner" (Supplementary Methods, PDF p. 6). This page's note: that instruction does not by itself establish calibrated probabilities or an explicitly fitted Bayesian disease model.

| Variant | Available information or control |
|---|---|
| Instant Answer | Initial vignette only, without follow-up questions or tests. |
| Question Only | Questions allowed, diagnostic tests disallowed; cost is one visit. |
| Budgeted | Cost tracking toward a maximum budget, with test cancellation after price feedback. |
| Unconstrained Budget | Full panel without explicit cost tracking or limits. |
| Ensemble | Independent no-budget runs followed by an additional aggregation panel; test costs summed across runs, accounting for duplicates. |

Budget labels identify operating configurations; realized mean costs can exceed the nominal label. DxO was primarily developed with **GPT-4.1**, then evaluated with other models; the main text adds that it "was initially developed by using CPC cases" and reports that it kept its Pareto dominance on the independent ED cases (main p. 426). It changes prompting and orchestration rather than updating model weights. For classification, `architecture_family: other` and `paradigm: other` describe this model-agnostic benchmark/orchestration contribution, not a newly specified neural architecture or training objective. (Supplementary Methods, PDF pp. 6-7; Text S3, PDF p. 12.)

### Physician and baseline comparators

Physicians used a text-chat interface to the Gatekeeper, with randomized case order, no limit on session duration or test count, and no correctness feedback during participation. The CPC closed-book group contained **21** physicians and the CPC open-book group **19**; the ED open-book study involved **16** physicians drawn from the CPC participants. Median experience was **12** years in each group, with respective IQRs **6-24**, **7-19**, and **8-31**. These were practising US/UK primary-care physicians and general internists, not case-matched specialist teams. (Supplementary Methods, PDF pp. 7-8.)

Open-book participants could use non-generative clinical resources such as UpToDate and NICE guidelines. Generative AI tools were excluded. This is not a comparison with physicians assisted by DxO. Models using the baseline prompt could request multiple questions or tests per turn, with instructions to limit this to **five** questions and **three** tests per turn; clinicians used single-turn interaction for usability. Fig. S4's baseline prompt also prohibits mixing question and test tags in one turn. (Supplementary Methods, PDF pp. 7-8; Text S2, PDF p. 12; Fig. S4, PDF p. 27.)

## Results

### Published GPT-5 operating points

The following values are reported in the main Results, pp. 423-425. They are point estimates copied as reported; confidence intervals are not supplied for these pairs in that passage, and none are reconstructed here.

| Dataset | Configuration/comparator | Diagnostic accuracy | Mean estimated cost |
|---|---|---:|---:|
| CPC | DxO, no budget | 83.2% | $5431 |
| CPC | DxO, budgeted operating point | 80.9% | $2241 |
| CPC | DxO, budgeted operating point | 79.6% | $1303 |
| CPC | DxO, diagnostic-excellence/ensemble point | 84.5% | $8945 |
| CPC | Physicians, closed book | 22.3% | $3049 |
| CPC | Physicians, open book | 36.1% | $4725 |
| ED | DxO, no budget | 80.3% | $4979 |
| ED | DxO, budgeted operating point | 73.2% | $2634 |
| ED | DxO, budgeted operating point | 69.5% | $2037 |
| ED | Physicians, open book | 46.8% | $3400 |

Table S5 identifies the no-budget GPT-5 corpus totals: **253/304** correct for CPC (**83.2%**, **51** failures), **261/325** for ED (**80.3%**, **64** failures), and **514/629** overall (**81.7%**, **115** failures). The physician CPC study used the **56-case** held-out set and yielded **764** closed-book and **662** open-book diagnoses, with means of **36.4** and **34.8** completed cases per participant. Thus the headline model percentages and physician percentages are not a shared complete-corpus comparison. (Main p. 425; Table S5, PDF p. 37.)

**Matched cases are a separate view.** Table S13, PDF p. 45, reports the following values. Accuracy is transcribed in the table's own numeric form; the metric is diagnostic accuracy. These subset values must not be silently replaced with the all-case values above.

| Dataset | Condition | Accuracy | Cost | Questions | Tests |
|---|---|---:|---:|---:|---:|
| CPC | Physicians, open book | 36.1 | $4,725 | 8.4 | 12.1 |
| CPC | DxO, no budget | 82.1 | $4,331 | 29.1 | 7.7 |
| ED | Physicians, open book | 46.8 | $3,400 | 5.0 | 7.0 |
| ED | DxO, no budget | 73.2 | $5,321 | 34.2 | 12.2 |

In particular, matched-case no-budget DxO is **more costly** than the ED physician comparator in Table S13. The result is an accuracy-cost tradeoff, not an assertion that every DxO setting is cheaper than every comparator. Similarly, main-text no-budget ED cost is above the reported physician mean; budgeted configurations occupy different operating points.

### Baseline models, process, and disagreement

The main text reports average accuracy improvements of **7.9 percentage points** on CPC and **4.4 percentage points** on ED across evaluated models. Table S9, PDF p. 41, gives GPT-5 baseline accuracy/cost as **78.9**/**$8,409** on CPC and **76.6**/**$4,240** on ED; no-budget DxO gives **83.2**/**$5,431** and **80.3**/**$4,979**, respectively. The ED no-budget improvement therefore comes with higher estimated cost than that baseline, whereas its CPC counterpart is both more accurate and cheaper. Budgeted alternatives supply other tradeoffs.

For CPC, Table S9 reports **23.3** questions and **21.3** tests for baseline versus **25.9** questions and **9.3** tests for no-budget DxO. For ED, the corresponding values are **34.2**/**17.0** versus **39.0**/**11.4**. These are corpus-level process summaries, distinct from the matched physician comparison in Table S13.

Across the **629** cases, Table S8 reports **447 (71.1%)** both correct, **67 (10.7%)** DxO-only correct, **42 (6.7%)** baseline-only correct, and **73 (11.6%)** both wrong. Orchestration changes the error profile rather than making every baseline success a DxO success. Among DxO-only wins, DxO used fewer tests in **76%**, asked more questions in **60%**, and used more rounds in **87%**; baseline used more tests in **79%** of baseline-only wins. (Tables S8 and S10, PDF pp. 40, 42.)

### Validation of the benchmark and interface

- **Gatekeeper review.** Physicians reviewed **508** real/synthetic Gatekeeper responses from CPC cases, flagged **eight** as potentially problematic, and judged none to have leaked the diagnosis after group adjudication. This supports the reviewed CPC sample, not a universal no-leakage guarantee; the supplied article and supplement report no equivalent physician review of the ED Gatekeeper's responses. Replays of the first K chronological non-synthetic requests from completed NEJM (CPC) validation trajectories, under diagnosis-aware, diagnosis-blind, and wrong-diagnosis Gatekeeper conditions, were passed to a downstream diagnosis model (GPT-5) scored by the standard Judge; they found no diagnosis-aware advantage. At **K = 5**, accuracies were **46.3%**, **47.5%**, and **43.4%**, "with neither comparison significant", and the authors note that accuracies "remained far from ceiling". (Supplementary Methods, PDF p. 4; Text S2, PDF p. 10.)
- **Synthetic content.** With GPT-5 no-budget DxO, **6,689 of 10,699** CPC responses (**62.5%**) and **13,159 of 16,384** ED responses (**80.3%**) were synthetic. Case-level synthetic fraction had small negative correlations with binary correctness, **r = -0.16** for CPC and **r = -0.06** for ED. The authors state that these results "do not prove that synthetic findings are risk-free, but they argue against the concern that synthesized responses inflated the primary DxO performance estimates." (Text S2, PDF pp. 10-11.)
- **Judge validation.** In-house physicians independently graded **56** model and **56** sampled physician diagnoses on CPC test cases. Binary agreement with the Judge was **Cohen's κ = 0.70** and **κ = 0.87**, respectively; in **four out of five** disagreements the physicians regarded the Judge as overly strict. This physician validation was "on CPC cases". A separate sensitivity analysis re-judged GPT-5 baseline and no-budget DxO trajectories, "combining validation and test splits": alternative judges on **1,258** saved adjudications agreed with GPT-5 in **96.3%** of cases for GPT-5.5 (**κ = 0.89**) and **95.7%** for Claude Opus 4.8 (**κ = 0.86**). The authors state that these results "do not replace human adjudication, and they do not establish a single model-independent ground truth for every borderline diagnosis." (Supplementary Methods, PDF p. 5; Text S2 and Tables S2-S3, PDF pp. 11, 34-35.)
- **Batching.** A GPT o3 test-set comparison gave **83.9%** accuracy in both single-turn and batched modes, at **$3991** versus **$5084**. That ablation supports comparability for the tested model/setup; it does not make the physician and model interfaces identical. (Text S2, PDF p. 12.)

### Transfer to GPT-5.5

The authors reran the evaluation with **GPT-5.5** without changing prompts, orchestration, Gatekeeper, Judge, cost estimation, or hyperparameters. On CPC, baseline gave **72.0%** at **$4,514**, no-budget DxO **86.8%** at **$4,254**, the **$1,000** budget variant **88.5%** at **$1,050**, and the ensemble **89.8%**. On ED, baseline was **84.6%** at **$5,617**, compared with **84.3%** for no-budget DxO at a described similar cost; ensemble reached **85.2%** at **$7,807**, and the best budget variant **82.5%** at **$3,029**. The ED baseline/no-budget pair is an important qualification to any claim that orchestration invariably increases accuracy. (Text S3, PDF pp. 12-13; Figs. S7-S8.)

### Role ablations and diagnostic failure

The role-removal experiments used **GPT-5**, **no-budget DxO**, and the **CPC validation set**, as distinct from the 56-case CPC test set, which was kept completely hidden from the development team, with no variants run on it until methodologies were finalized (Text S3, PDF p. 12). Table S4 reports:

| Configuration | Accuracy | Mean cost |
|---|---:|---:|
| Full DxO | 84.7% | $7,431 |
| Remove Hypothesis | 81.5% | $8,415 |
| Remove Challenger | 86.3% | $7,192 |
| Remove Stewardship | 81.9% | $14,882 |
| Remove Test-Chooser | 82.3% | $11,181 |
| Remove Checklist | 80.6% | $8,051 |
| Remove Hypothesis and Stewardship | 78.2% | $13,484 |

Text S4 describes **25** ablated settings, of which the full configuration Pareto-dominated **20**; Table S4 displays the selected configurations above, not all 25. Removing Challenger alone improved both point estimates, but the authors report that improvement was not statistically supported. Removing Stewardship increased mean cost by **$7,451**, and removing Test-Chooser by **$3,750**. Accuracy comparisons used exact paired McNemar/binomial tests and costs used paired sign-flip permutation tests with **100,000** random flips; the P values were nominal and not adjusted for multiple comparisons. The authors describe these as "partial ablations rather than a complete mechanistic attribution study": role removals may alter interactions among the remaining roles, so "individual role effects are not fully separable." (Text S4, PDF pp. 13-14; Table S4, PDF p. 36.)

The **115** no-budget GPT-5 failures were classified through LLM-assisted review followed by author verification. Table S6 reports manifestation rather than etiology **39 (33.9%)**; wrong/underspecified entity in the same organ system **26 (22.6%)**; wrong etiology/subtype **21 (18.3%)**; incomplete multicomponent diagnosis **16 (13.9%)**; severity/specificity mismatch **9 (7.8%)**; and fabricated/unsupported detail **4 (3.5%)**. The authors state that the missing information in these near-misses "typically would have real consequences that would impact downstream clinical decisions or outcomes." (Text S5, PDF p. 14; Tables S5-S7, PDF pp. 37-39.)

Trajectory failures include premature closure, failure to request a discriminator, misinterpretation of obtained evidence, answering at the wrong causal level, and overelaboration that displaces an earlier correct hypothesis. Failed no-budget cases used **4.1** rounds/**12.1** tests versus **2.9**/**8.7** for correct CPC cases; corresponding ED values were **5.1**/**15.0** versus **3.6**/**10.6**. More information did not necessarily rescue the reasoning. (Text S5 and Tables S11-S12, PDF pp. 15-16, 43-44.)

**Worked transcript.** Text S7 follows a recent CPC case from a short dyspnea/edema presentation through questioning, revision of an initial IgG4-related-disease hypothesis, and an eventual Erdheim-Chester diagnosis matching the reference. The transcript explicitly labels both real and synthetic responses, including synthesized information used in the workup. It is an illustration of this simulated encounter protocol, not a new observed clinical case series. (PDF pp. 17-23.)

### Limits and source-internal presentation issues

The benchmark includes only pathological CPC cases and ED encounters. CPC cases may overrepresent diagnostically challenging presentations, both datasets exclude healthy or benign encounters, and the authors state that the overall case mix and disease prevalence therefore do not mirror those of routine clinical practice. Interactions omit bedside communication, noisy documentation, temporal responses to interventions, multimodal images/waveforms/slides, referral ecosystems, and longitudinal care. The comparison is with participating **individual generalist physicians** under these conditions, not with specialists or multidisciplinary teams. Cost estimates and Judge scores do not establish safety or effectiveness in practice. All authors report Microsoft employment and equity, and the article discloses a related patent application. (Main pp. 423, 427-428.)

Several source presentations require care rather than invented harmonization:

- Text S1 describes a **24.4%** Gemini 2.5 Flash gain, while the viewed Fig. S5 labels the pair **46.4 → 68.8**. The page preserves those source values separately and does not choose an unexplained correction. Likewise, the main text's average gains are explicitly **percentage points**, whereas S1 prints a percent sign.
- The main text compares **5.6** physician questions before the first CPC test with **25.5** for DxO. Supplementary S5 describes physician values of **4.0 to 5.6** across the datasets, versus **25.5** on matched CPC and **26.0** on matched ED. These pre-test counts are distinct from total questions per encounter.
- Fig. S6's in-figure title says “Without Overfitting.” The held-out design provides evidence about generalization in this benchmark; that label is not proof of absence of overfitting or pretraining contamination. The supplement reports that on CPC, DxO "shows significant improvement on cases published after the model training cutoff" and acknowledges that, although the CPC cases sit behind a paywall, "it is still possible that some off-the-shelf models were trained on them in some way" (Text S3, PDF p. 12). These are the authors' stated safeguard and caveat, not an independent training-corpus inspection.
- The main text describes the recruited physicians as "active primary-care and hospital and acute-care physicians (inclusive of internal medicine specialists, acute-care, and emergency-care physicians)" (main pp. 423, 425), whereas the supplement's per-study breakdown lists only primary care physicians and general internists (Supplementary Methods, PDF p. 8). This page follows the supplement's counts and does not harmonize the two descriptions.

## Figures

[figure-extract-deferred] Tracked raster/crop extraction is deliberately deferred; no images are embedded and no `figures_manifest` is claimed. All four main figures and Figs. S1-S9 were viewed through annotation-safe renders. Descriptions below use those views and the printed captions; specific text-only values used elsewhere are attributed to their captions or in-figure labels as appropriate. In particular, Fig. S4's prompt and Fig. S5's numeric labels are **in-figure image text**, not text present in the caption-only extract. Tables S4 and S13 were additionally viewed to check the ablation and matched-case rows.

Collective attribution for these deferred figures: **Source: Nori et al. (2026), Sequential diagnosis with language models, Figs. 1-4 and Supplementary Figs. S1-S9.**

| Figure and locator | What it shows and how to read it |
|---|---|
| Fig. 1, main p. 424 / PDF p. 2 | A sequential dialogue moving from history through a core biopsy with an immunohistochemistry panel, a second immunohistochemistry panel, and FOXO1 break-apart FISH to a final embryonal rhabdomyosarcoma diagnosis; the Judge compares it with the reference. It is a worked example, not an independent accuracy estimate. |
| Fig. 2, main p. 425 / PDF p. 3 | SDBench's information loop and the separate final Judge and cost outputs. The Gatekeeper can retrieve source findings or generate synthetic answers when absent. |
| Fig. 3, main p. 426 / PDF p. 4 | CPC cost-accuracy points and frontiers for DxO, baseline models, and physicians. The caption specifies **test set only** for participating physicians, so the plotted points must not be read as identical complete-corpus denominators. |
| Fig. 4, main p. 427 / PDF p. 5 | ED cost-accuracy points, budget settings, baseline models, and open-book physician performance. Different operating points trade accuracy against cost. |
| Fig. S1, supplement PDF p. 24 | The brief starting vignette, as an image, rather than the entire case record. |
| Fig. S2, PDF p. 25 | The five simulated roles, their debate, the question/test/diagnosis choices, cost analysis, and confirmation loop. |
| Fig. S3, PDF p. 26 | Physician interface with distinct history-question, diagnostic-test, and final-diagnosis controls. |
| Fig. S4, PDF p. 27 | Baseline prompt image specifying question/test/diagnosis XML tags and prohibiting mixed question/test tags within a turn. |
| Fig. S5, PDF p. 28 | CPC accuracy changes across models; the bars' in-figure baseline-to-DxO labels are separate from the caption's significance legend. See the Gemini discrepancy above. |
| Fig. S6, PDF p. 29 | Separate validation/test frontiers for CPC and ED. Its title's overfitting language is a source label with the limitation stated above. |
| Fig. S7, PDF p. 30 | CPC GPT-5/GPT-5.5 frontier comparison, with the GPT-5.5 baseline and the open-book physician mean also shown. |
| Fig. S8, PDF p. 31 | Corresponding ED comparison. The strong GPT-5.5 baseline is close to no-budget DxO; budgeted points show a different tradeoff. |
| Fig. S9, PDF p. 32 | Case-level heatmap of DxO variants and physicians on the **56** CPC test cases, covering participating physicians who completed at least **10** cases (Text S5, PDF p. 14); its legend includes **Not Attempted**, which must not be interpreted as a wrong diagnosis. |

## Key innovation

1. **Evaluate acquisition of evidence, not only the answer after evidence is supplied.** SDBench makes questioning, test selection, stopping, accuracy, and estimated cost jointly visible in a controlled encounter.
2. **Structure inference-time reasoning with complementary clinical roles.** DxO maintains a differential, challenges it, chooses tests, and considers cost through orchestration. Its transfer and ablation results support investigating that organization, while leaving role-specific causal mechanisms and real-world effectiveness unresolved.

## Lineage

**Builds on:** `lineage: []` records the absence of an identified **per-work derivation claim for this paper's own contribution** in the supplied article and scientific supplement. This is a scoped reading of their text, not a claim that the system is historically independent or lacks ingredients.

The base language models, case collections, CPT costing resource, and Judge-rubric comparison are used resources or contextual references. The statement that the Judge rubric is similar in spirit to HealthBench is a comparison, not an explicit claim of derivation. S6 reviews earlier Bayesian sequential-diagnosis systems and states that their "core insight--that optimal diagnosis requires balancing expected diagnostic value against the costs of information--remains central to modern approaches, including the language-model-based approach we have explored with DxO" (Supplementary Text S6, PDF p. 17). The object of that continuity statement is a line of earlier work, not an individually named paper, so it is recorded in this prose rather than as a lineage key. S6's contrasts with AMIE/MediQ provide historical context; the sentence saying that the related work builds on simpler multiple-choice questions describes that **other** work. These passages do not justify silently converting ingredients, comparisons, or a third-party derivation into this page's ancestry keys.

**Led to:** No subsequent-work lineage is established by the supplied source. The paper proposes clinician-AI workflows and educational simulations as future directions rather than documenting realized descendants.

## Connections

- [prompting](../concepts/prompting.md) (uses) — role instructions and the action protocol organize a frozen model's inference-time work.
- [language-model](../concepts/language-model.md) (uses) — models supply diagnostic, Gatekeeper, and Judge components, with their different responsibilities kept separate.
- [src-amie-ddx-2025](src-amie-ddx-2025.md) (contrasts-with) — Text S6 says the AMIE "line of work" assessed models in a fixed "vignette" style setting, citing its ref. 4, whereas SDBench withholds information until requested. This page narrows the contrast to that cited study (ref. 4); it is not a claim about every AMIE-related publication or an assumption of equal cases/metrics.
- pareto-frontier (illustrates) — an intentional forward reference for the accuracy-cost nondominance criterion defined in the main Introduction. No new concept page is created here.
- [src-llm-physician-reasoning-2026](src-llm-physician-reasoning-2026.md) (related) — the paper's reference 7, cited among prior evaluations on licensing examinations and structured diagnostic vignettes (main p. 423); a framing reference, not a derivation. See Common confusions.
- [src-agentclinic-2026](src-agentclinic-2026.md) (related) — a parallel interactive clinical-diagnosis benchmark that is not in this paper's reference lists; a navigation link, not a derivation.
- [src-autonomous-medical-agents-2026](src-autonomous-medical-agents-2026.md) (related) — a paper that cites this line of work under the name "MAI-DxO" and links here; a navigation link, not a lineage edge.
- [src-autonomous-ai-vs-physicians-2026](src-autonomous-ai-vs-physicians-2026.md) (related) — a JAMA Perspective that reports ratio and cost figures for a "Microsoft AI Diagnostic Orchestrator"; a navigation and disambiguation link, not a derivation. See Common confusions.

## Common confusions

- **SDBench versus DxO.** SDBench is the evaluation environment; DxO is one diagnostic system evaluated within it. The Gatekeeper and Judge are measurement components, not members of DxO's five-role diagnostic panel.
- **Five roles versus five independent experts.** One model simulates the roles. The ensemble is a further configuration with independent diagnostic runs and aggregation; it is not synonymous with the five-role panel.
- **Prompting versus training.** DxO does not update model weights in the reported approach. Its `other` paradigm classification refers to the study's orchestration/evaluation focus, not to the pretraining objective of every underlying model. See [prompting](../concepts/prompting.md).
- **A nominal budget versus guaranteed expenditure.** A labeled budget guides the workflow; the paper reports realized means above some nominal limits.
- **Correct on the rubric versus safe treatment.** Scores 4-5 reflect the diagnosis comparison, not a trial of treatment choice or patient outcomes.
- **More accurate versus universally cheaper.** ED no-budget DxO has higher cost than the ED baseline and physician means shown above. A frontier argument compares available operating points, not every pair of settings.
- **All cases versus matched cases versus held-out cases.** The source reports all three. Table S13 and the physician test-set plots must retain their subset identity.
- **Synthesized finding versus observed result.** Gatekeeper-generated results are part of the simulation. They must not be relabeled as measurements made in the original encounter.
- **Similar histories versus identical diagnostic tasks.** The [AMIE differential-diagnosis page](src-amie-ddx-2025.md) concerns a different study design and output metric; its percentages are not interchangeable with SDBench final-diagnosis accuracy.
- **SDBench/DxO versus other interactive or physician-comparison diagnosis studies.** Four vault pages are close neighbours. Three describe other studies: [AgentClinic](src-agentclinic-2026.md), an interactive benchmark with simulated patient and measurement agents that is not in this article's or supplement's reference lists; [the o1 physician-reasoning evaluation](src-llm-physician-reasoning-2026.md), this paper's reference 7, which the main text groups with prior evaluations on licensing examinations and structured diagnostic vignettes (main p. 423) and whose experiments include next-test selection on NEJM CPCs; and [MIRA](src-autonomous-medical-agents-2026.md). Their task designs, case sets, information access, cost accounting, and accuracy metrics differ, so their percentages are not interchangeable with SDBench results. The MIRA page cites a 2025 preprint under the name "MAI-DxO" and links here. The supplied article and supplement do not use that name, and this page does not establish whether figures reported elsewhere for "MAI-DxO" describe this article's experiments. The fourth, [a JAMA Perspective on autonomous AI and physicians](src-autonomous-ai-vs-physicians-2026.md), published online August 17, 2026, before this article's 22 October 2026 issue, lists a "Microsoft AI Diagnostic Orchestrator" row (56 complex cases; $8000 budget; a correct final diagnosis 4.02 times more frequently, at 19.1% lower cost, $2396 vs $2963), which it attributes to its eTable 1, Nori row. Those ratio and cost figures are not printed in the supplied article or supplement. This article's Fig. 3 plots a DxO point labelled "$8k" but gives no accuracy or cost for it in its text or tables. This page does not establish which version of the work the Perspective's figures describe, so they must not be substituted for the values reported here.

## Glossary terms

- **Sequential diagnosis:** Iteratively request information, revise diagnostic hypotheses, and decide when to commit to a final diagnosis.
- **SDBench:** The paper's benchmark converting retrospective cases into sequential text encounters.
- **DxO:** Diagnostic Orchestrator, the role-structured diagnostic workflow under evaluation.
- **Gatekeeper:** Agent controlling the information returned from a case record or generated for missing findings.
- **Judge:** Agent applying the diagnosis-comparison rubric to a proposed final answer.
- **Imputation ledger:** Hidden record of synthesized Gatekeeper responses, supplied to the ED Judge.
- **CPC:** Clinicopathological conference case from the NEJM case collection used here.
- **ED cases:** Selected MIMIC-IV-ED encounters followed by inpatient admission, not all ED presentations.
- **CPT:** Current Procedural Terminology coding used to map requested tests to standardized cost entries.
- **Pareto frontier:** Evaluated operating points not simultaneously beaten on accuracy and cost by another evaluated method.
- **Premature closure:** Stopping with an insufficiently resolved diagnosis, one of the paper's trajectory-level failure mechanisms.
- **Trajectory drift:** Further information gathering displacing the correct diagnostic framing with a later finding or familiar alternative.

## Quotes

> “SDBench measures diagnostic reasoning under idealized information conditions rather than bedside performance or patient outcomes.”

— Nori et al., Discussion, journal p. 428 / main PDF p. 6.

## Open Questions

- Can clinician-AI workflows translate the controlled benchmark advantage into diagnostic safety, useful decisions, and patient outcomes under real time and resource constraints? The paper names "the design of clinician–AI workflows that incorporate the core capabilities of automated sequential diagnosis" as an important direction for future work (main p. 427); whether such workflows improve safety, decisions, or outcomes is this page's open question.
- How do the conclusions change with healthy/benign encounters, routine prevalence, less curated documentation, multimodal information, and specialist or multidisciplinary comparators? These fall outside the present evaluation.
- How robust is performance to Gatekeeper behavior and synthesized findings beyond the reviewed/replayed samples? The validation evidence is informative but does not establish risk-free simulation.
- Can explicit reframing when uncertainty persists reduce trajectory drift and target-level errors? The error analysis motivates this possibility rather than testing a completed solution.
- How should the S1 Gemini gain and Fig. S5 labels be reconciled? Retain the source discrepancy until clarified; do not manufacture a corrected result.
- **Unacquired attachment:** obtain the separate **MDAR Reproducibility Checklist** from the [Science article's Supplementary Materials](https://www.science.org/doi/10.1126/science.aeh7930). The supplied supplement cover confirms its existence; direct publisher access returned 403 during ingest, so a direct attachment URL/format is unverified. Reconcile its safe reading route after download. This page does not claim to cover that attachment.
- **Reproducibility routes stated by the article:** code is linked at [microsoft/sdbench](https://github.com/microsoft/sdbench); the [Zenodo record](https://doi.org/10.5281/zenodo.21286121) is the cited archive; CPC-derived data require NEJM licensing, and the ED subset is subject to PhysioNet credentialing and the MIMIC-IV data-use agreement. These are the article's availability statements, not a claim that every resource or restricted dataset was downloaded or reproduced during ingest. (Main p. 428.)
