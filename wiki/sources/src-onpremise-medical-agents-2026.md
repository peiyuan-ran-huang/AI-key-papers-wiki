---
title: "On-premise medical AI agents for reliable clinical decision-making"
type: source
tags: [LLM, agent, health-bio, uncertainty, calibration, selective-prediction, on-premise, evaluation]
created: 2026-11-04
last_updated: 2026-12-27
status: cross-verified
sources: [zhang2026onpremiseagents]
audit_scope: facts-and-teaching
audited_on: 2026-11-04
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-04
citation_key: zhang2026onpremiseagents
doi: "10.1038/s41591-026-04609-x"
year: 2026
category: health-bio  # a clinical diagnostic agent and its reliability signals, evaluated on clinical benchmarks; the alternative is agent
architecture_family: other  # an agent framework run on third-party open-weight LLMs; no model architecture is proposed or trained
paradigm: other  # no model is trained; the contribution is a deployment setting and an evaluation of inference-time reliability signals
key_innovation: "A fully on-premise, tool-using physician-and-patient agent simulation for diagnosis, adapted from the MIRA framework, evaluated with a multi-perspective reliability framework that scores both the final diagnosis and the reasoning trace by internal token likelihood, hedging language, clinical concept density and cross-run semantic consistency, finding that cross-run consistency of the diagnosis best separated correct from incorrect answers and could gate which cases the agent handles alone and which it defers to a clinician."
lineage: [wang2023selfconsistency, farquhar2024semanticentropy, ferber2026autonomousagents]
task: clinical-diagnosis-agent-with-decision-time-reliability-signals
venue: "Nature Medicine 32, 3705–3716 (October 2026); received 10 February 2026, accepted 27 July 2026, published online 15 September 2026 (p. 1). The PDF read for this page is the journal article (30 PDF pages: main text, Methods, Extended Data Tables 1–4 and Extended Data Figs 1–6 on pp. 1–27, and the Nature Portfolio Reporting Summary on pp. 28–30, which has no text layer and was not read) with its Supplementary Information PDF (Supplementary Fig. 1, Tables S1–S38)."
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# On-premise medical AI agents for reliable clinical decision-making (2026)

*Locator convention for this page: "p. N" is the PDF page of the journal article. Pages 1–12 carry the printed page numbers 3705–3716 (p. 1 is page 3705); pp. 13–17 are Methods, references and declarations; pp. 18–27 are Extended Data. Supplementary items are cited by their labels (Supplementary Table N, Supplementary Fig. 1). Several supplementary tables (S1, S6, S8, S9) lose their column alignment in the text extract, so this page takes no number from them that the main text does not also state.*

## TL;DR
The paper builds a **diagnostic agent that runs entirely on the hospital's own hardware** ("on-premise") with open-weight LLMs, and asks how a hospital could tell, case by case, when to trust its answer. A Physician Agent questions a simulated Patient Agent, orders tests through tools and submits a diagnosis with a reasoning trace (p. 3). On the MIMIC-IV-derived MIRA-v2 benchmark the best on-premise model, Qwen-3.5, reached 90.0% against 90.7% for the cloud model GPT-5.2 (p. 2). The authors then score each answer with several **reliability signals** and find that **cross-run consistency of the diagnosis** (ask the same case five times and measure how similar the five diagnoses are) separated correct from incorrect answers best (AUC = 0.860) and stayed informative under a stress test (AUC = 0.875) (abstract, p. 1). "At a consistency threshold of 0.90, 49.4% of cases were retained at 98.9% diagnostic accuracy" (p. 1); the rest would go to a clinician.

## 🎓 For the newcomer

- **Intuition.** An LLM is not deterministic: run it twice on the same case and it may answer differently (p. 2). The paper turns that weakness into a test. If five independent runs of the agent all land on essentially the same diagnosis, the answer is probably right; if they scatter, the answer is less trustworthy, though often still right: at the paper's 0.90 consistency threshold, 230 of the 279 cases sent to a doctor were correct, but that group held 49 of the 52 errors (Fig. 6c, p. 10). The agent can then handle the stable cases alone and send the unstable ones to a doctor. The paper compares this "behavioral" signal with signals scored within each run and then averaged over the same five runs: how probable the model found its own words, and how much hedging language ("may", "possibly") it used (p. 15).
- **Prerequisites.** What an LLM is ([language model](../concepts/language-model.md)); sampling several answers to the same question and comparing them ([self-consistency](src-self-consistency-2022.md)), which the paper cites as a motivation for its consistency score but does not use as a voting rule (p. 16); text turned into vectors by an encoder trained so that their closeness tracks similarity of meaning, which is a property of the encoder and its training rather than of an embedding space as such ([embedding space](../concepts/embedding-space.md), [Sentence-BERT](src-sentence-bert-2019.md)); the paper uses the sentence encoder all-MiniLM-L6-v2 and tests other encoders as a sensitivity check (p. 16; Extended Data Table 2, p. 19), and this is how the five diagnoses are compared (p. 16); and the ROC curve and its AUC, which summarise how well a score ranks correct cases above incorrect ones (0.5 is chance, 1.0 is perfect).
- **Analogy (this is an analogy, not an identity).** Think of **test-retest reliability used as a triage rule**. A measurement that gives the same reading on repeat is more trustworthy than one that jumps around, so a screening service might act directly on stable readings and send unstable ones for confirmatory testing. The paper's accuracy-coverage curve is the familiar trade-off of moving a referral threshold: a stricter threshold refers more cases and lets fewer errors through (p. 6). The analogy fails in one place: a reliable measurement can still be biased, and so can a consistent agent. The paper finds high-consistency errors where the agent "converged on a clinically plausible but ultimately incorrect diagnosis" on VivaBench (p. 6), and on MIRA-v2 three errors remained among the 272 cases the 0.90 threshold kept (p. 6).
- **Why it mattered.** The authors argue that clinical use needs two kinds of trust: "operational", meaning governance of data and models, which motivates on-premise deployment, and "decisional", meaning whether outputs are reliable enough for clinicians to rely on (p. 1). They write that "Safety, therefore, depends on reliable decision-time signals indicating when to trust, verify or defer" (p. 2). The paper tests both on the same system.

## Background
The paper frames clinical translation of autonomous agents as limited by "two unmet requirements: institutionally governed deployment and reliable decision-time uncertainty estimation" (abstract, p. 1).
- **Operational trust** "concerns governance of data and models, including privacy, auditability, version stability and deployment control, motivating on-premise or similarly governed deployment in healthcare" (p. 1). The references include the European Health Data Space regulation, NHS guidance, HIPAA cloud guidance, the GDPR and FDA guidance (refs 7, 8, 12, 13, 15, 17, 18).
- **Decisional trust** "concerns whether an agent’s outputs are reliable enough to support appropriate clinician reliance" (p. 1).
- LLMs "are non-deterministic by default: the same input can yield different outputs under common sampling settings, even when reproducibility controls are used" (ref. 20), and in agents "small stochastic differences can propagate across multi-step reasoning and tool use" (ref. 21) (p. 2). The paper also cites evidence that sociodemographic labels can shift LLM recommendations (ref. 22, p. 2).
- Existing confidence approaches "often rely on relatively simple proxies, such as raw model probabilities or heuristic linguistic cues", and work on semantic entropy, confidence-weighted self-consistency and uncertainty-aware diagnosis was "mostly in single-turn settings" rather than "multi-step agentic workflows" (refs 11, 24–28, p. 2).

## Method

**The agent (pp. 3, 13–14; Extended Data Table 1, p. 18).**
- A dual-agent simulation: a **Physician Agent** (the on-premise LLM) and a **Patient Agent**, "a non-tool-using conversational model restricted to case-specific information provided at initialization", namely the chief complaint, a clinical history summary and, when available, pre-admission medications (p. 13).
- "The architecture is adapted from the MIRA framework" (ref. 29) (p. 13). One stated change: "Given the context budget constraints of on-premise models, we removed the explicit Plan tool used in the original MIRA framework"; the Physician Agent "instead performed implicit planning" (p. 13).
- Tools, called by function calling: physical exam, laboratory test, urine test, radiology (returns the radiologist's report), microbiology, and the submission action "Admission"; VivaBench adds a bedside-test tool and an "other investigation" tool (Extended Data Table 1, p. 18). The table notes that the full MIRA-v2 framework also has therapeutic tools, "but the present study focuses on the diagnostic toolset" (p. 18).
- Each episode ends when the agent calls "admission", giving "(1) a single diagnosis (Dx) and (2) a structured reasoning trace (R)" (p. 13), or at "the 10-turn limit" (p. 13).
- Interoperability standards such as FHIR "were not modeled" (p. 13).

**Deployment (p. 14; Extended Data Table 2, p. 19).**
- Models were served "using vLLM on NVIDIA H200 and NVIDIA RTX PRO 6000 GPUs"; the system "was built using the OpenAI Agents SDK" (p. 14).
- GLM-4.5-Air was the primary model, "selected ... after several candidates were excluded because of malformed tool calls, unsupported serving infrastructure or context-length limitations"; GPT-OSS, GLM-5 and Qwen-3.5 "were additionally evaluated" during revision (pp. 13–14).
- The main reliability analyses used GLM-4.5-Air "with T = 0.01, top_p = 1.0 and top_k = 0" (p. 14).
- The cloud baseline, GPT-5.2, ran through the OpenAI API (Extended Data Table 2, p. 19).

**Benchmarks (pp. 2, 13, 16).**
- **MIRA-v2** (n = 551; seven conditions: appendicitis, cholecystitis, diverticulitis, pancreatitis, pneumonia, pulmonary embolism, urinary tract infection), the primary benchmark, derived from MIMIC-IV version 2.2. The pancreatic cancer subset (n = 23) of the original MIRA benchmark was excluded, among other reasons because its evaluation "is inherently multimodal" (p. 13). Dyke Ferber, first author of the MIRA paper, is a co-author here and provided the MIRA-v2 dataset and code (p. 17).
- **CDM** (Clinical Decision Making, ref. 30; n = 2,400; appendicitis, cholecystitis, diverticulitis, pancreatitis), also MIMIC-IV-derived, "a cross-validation benchmark for diagnostic reasoning at scale" (p. 13).
- **VivaBench** (ref. 32; n = 990; 10 specialty groups), "an independent PubMed-derived diagnostic benchmark" of "physician-curated cases drawn from published case reports" (p. 13).

**Scoring (pp. 14–15).**
- MIRA-v2: an LLM judge "run independently from the clinical agent", given the predicted and reference diagnoses; "All LLM-based adjudication analyses reported here used Gemini 3.1 Flash-Lite as the evaluator model" (p. 14).
- CDM: "the published fuzzy-matching evaluation procedure", kept for comparability with the CDM leaderboard (p. 14). On one CDM run the LLM judge and fuzzy matching agreed with "Cohen’s κ = 0.95" (p. 15); Extended Data Fig. 6 gives 98.6% agreement, κ = 0.952, and accuracies of 82.04% for the LLM evaluator and 81.79% for fuzzy matching (p. 27).
- VivaBench: an LLM judge checking the diagnosis list and the accepted differentials; "A case was counted as incorrect only when both decision and partial_credit were false" (p. 15).
- Physician review: 181 MIRA-v2 cases in two blinded rounds (111, then 70 more to enrich small diseases; the second round added the remaining 23 pneumonia cases, bringing pneumonia to full review, 29 of 29), by board-certified physicians (p. 15; Supplementary Table 2).

**The multi-perspective confidence framework (pp. 15–16).** Every metric is computed "without access to ground truth labels", separately for the diagnosis (Dx) and the reasoning trace (R), giving "eight confidence scores in total (four metrics × two streams)" (Fig. 1 caption, p. 3).
- **ProbScore** (internal confidence): the geometric mean token probability of the output, $`S_{\text{prob}} = \exp\left(\frac{1}{k}\sum_{i=1}^{k}\log P(t_i \mid t_{<i}, C)\right)`$ for $`k`$ tokens given context $`C`$ (p. 15).
- **LingCert** (expressed confidence): hedging-cue density, $`S_{\text{ling}} = 1 - \frac{h}{k+\epsilon}`$, with $`h`$ matched hedging cues among $`k`$ words and $`\epsilon = 1`$; the main analyses use the refined lexicon of 35 terms, one of three versions evaluated (15, 48 and 35 terms), with terms such as "may", "might", "suggest" and "possible" (p. 15; Extended Data Table 3, p. 20).
- **ConceptDensity** (expressed confidence): $`S_{\text{cd}} = |T_{\text{core}}| / |T|`$, the fraction of valid tokens (excluding punctuation and whitespace) inside entities linked by spaCy and scispaCy to UMLS semantic types on a whitelist of core clinical categories (p. 16; Extended Data Table 4, p. 21).
- **Consistency** (behavioral confidence): embed each of $`N`$ runs' outputs with a sentence encoder (all-MiniLM by default) and take the mean pairwise cosine similarity, $`\bar{s} = \frac{2}{N(N-1)}\sum_{1 \le i < j \le N}\cos(e_i, e_j)`$, clipped to $`[0, 1]`$ as $`S_{\text{con}} = \min(1, \max(0, \bar{s}))`$ (p. 16). Default $`N = 5`$ (p. 16).
- ProbScore, LingCert and ConceptDensity are averaged across runs; Consistency "was computed once per case using the full set of runs" (p. 15).

**Further experiments.**
- **Stress test** (p. 14): the Patient Agent's chief complaint and history were removed from its prompt, so it "was forced to confabulate context"; everything else was held constant.
- **Multi-agent variant** (p. 14): a "DDx Critic Agent" on MedGemma that the Physician Agent "can optionally consult" before submitting.
- **Selective autonomy** (pp. 6, 16): retain a case for autonomous handling only if a score exceeds a threshold; report accuracy among retained cases and coverage (the share retained), with Wilson confidence intervals. The threshold analyses are "descriptive operating characteristic analyses over predefined threshold grids rather than ... formal threshold optimization" (p. 16).
- **Sensitivity analyses** (p. 14): run count N = 3, 5, 10; temperature T = 0.01, 0.3, 0.6, 0.9; encoder MiniLM, MPNet, BGE.

**Statistics (p. 16).** ROC AUC with bootstrapped 95% confidence intervals; DeLong's test for the ConsistencyDx against ProbScoreDx comparison; Mann-Whitney U tests with Holm correction; exact McNemar and Wilcoxon signed-rank tests for the paired stress test.

## Results

**Diagnostic accuracy, MIRA-v2 (p. 2; Fig. 2a).** Same agent and pipeline, only the LLM differs; each model at its best temperature:

| Model | Deployment | Accuracy |
|---|---|---|
| Qwen-3.5 | on-premise | 90.0% |
| GLM-5 | on-premise | 89.7% |
| GLM-4.5-Air | on-premise | 88.4% |
| GPT-OSS | on-premise | 85.3% |
| GPT-5.2 | cloud | 90.7% |

"The best on-premise model was, therefore, within 0.7 percentage points of the cloud baseline"; accuracy "was lowest for pneumonia across all models" (p. 2). The abstract gives the agent's seven-disease accuracy as "90.04%" (p. 1).

**CDM (p. 2).** Qwen-3.5 83.8% and GLM-4.5-Air 81.2%; "The highest previously reported open-weight result on this benchmark was 70.5% (Gemma-3)". Accuracy "varied little across five independent runs".

**Errors and physician review (p. 2; Fig. 2c–f).**
- Errors concentrated in overlapping categories, "including pancreatitis versus cholecystitis and appendicitis versus diverticulitis".
- On the 181 reviewed cases, "Physician consensus judged 81.8% of reviewed cases clinically valid for both the agent diagnosis and the reference label; in 4.4%, the agent diagnosis was considered clinically valid despite disagreement with the electronic health record (EHR) label".
- The LLM judge agreed with physician consensus in "92.3% overall (167/181; Gwet’s Agreement Coefficient 1 (AC1) = 0.898". Agreement was lowest for pneumonia (raw 0.724, AC1 0.454; Supplementary Table 5).

**Critic agent (p. 2).** "The critic did not improve overall diagnostic accuracy relative to the baseline single-agent configuration (87.1% with critic versus 88.4% without ...), although pneumonia showed a partial exception." Later analyses therefore used the single agent.

**Which signal tracks correctness (pp. 2, 4; Fig. 3, GLM-4.5-Air, MIRA-v2, n = 551).**

| Metric | Diagnosis stream AUC | Reasoning stream AUC |
|---|---|---|
| Consistency | 0.860 | 0.785 |
| ProbScore | 0.747 | 0.721 |
| LingCert | 0.629 | 0.792 |
| ConceptDensity | 0.674 | 0.426 |

(AUCs from the Fig. 3a legend, p. 7, and the text, pp. 2, 4.)
- ConsistencyDx against ProbScoreDx: "difference in AUC = 0.114, P = 0.0011; false discovery rate (FDR)-adjusted P = 0.0034" (pp. 2, 4).
- In the reasoning stream, LingCertR slightly exceeded ConsistencyR (p. 4).
- ConceptDensityR "showed below-chance discrimination (AUC = 0.426) and no significant separation between correct and incorrect cases (Holm-adjusted P = 0.08)", so "reasoning trace concept density did not behave as a confidence signal" (p. 4).
- On Qwen-3.5, GLM-5 and GPT-OSS, ConsistencyDx "remained the strongest evaluated diagnostic stream metric" (Supplementary Table 34; p. 4).

**How the signals relate (p. 4; Fig. 4).**
- Internal probability and diagnostic behavioral consistency correlated at Pearson's r = 0.51, "indicating partial overlap without equivalence"; the strongest association was between ConsistencyDx and ConsistencyR, r = 0.68 (p. 4).
- In a grid of probability bins by consistency bins, "accuracy approached ceiling levels across the high-consistency row (99.0−100.0%), regardless of internal probability bin" (p. 4).
- Four reviewed cases illustrate the failure modes (p. 4; Fig. 4, p. 8). Case A was a consistent "wrong" answer (epiploic appendagitis against a diverticulitis label) traced to the absence of a dedicated ICD-9 code. Case B chose pancreatitis, which "was documented as a secondary diagnosis in the full record but was not credited by the single-label protocol". Cases C and D were correct with reduced signals where evidence was missing or ambiguous.

**Stress test (pp. 4, 6; Fig. 5, p. 9).**
- Withholding the patient's history dropped accuracy "from 90.6% (499/551) in the Baseline condition to 70.2% (387/551) in the Perturbed condition, a decrease of 20.3 percentage points" (Fig. 5 caption). The exact McNemar test found 11 pairs improving and 123 worsening, "P = 4.139 × 10−25". This 90.6% counts cases over all 551 and is not the 88.4% five-run mean in the accuracy table above; the paper does not state how a case is labelled correct from its five runs (see Open Questions).
- Consistency "decreased sharply in parallel with accuracy", whereas ProbScore and LingCert "showed limited downward shifts and, in some settings, remained high despite lower accuracy" (p. 4). In pneumonia, ProbScoreDx and LingCertR "increased and remained above 0.90, indicating overconfident outputs under informational scarcity" (p. 4).
- Discrimination stayed broadly stable; ConsistencyDx preserved it "with a slight increase in AUC (0.875)" (p. 4).

**Selective autonomy (p. 6; Fig. 6, p. 10).**
- "A ConsistencyDx threshold of 0.90 retained 49.4% of cases (n = 272) while achieving 98.9% diagnostic accuracy in the retained subset" (p. 6).
- Routed as a triage policy, the agent "handled 272 of 551 cases autonomously with three residual autonomous errors; the deferred stream concentrated the remaining 49 errors for clinician review" (p. 6). Fig. 6c shows 269 autonomous correct, 3 autonomous errors, 230 deferred correct and 49 deferred errors (p. 10).
- "ProbScoreDx did not reach this accuracy level within the evaluated thresholds" (p. 6); at ≥0.98 it kept 22.5% of cases at 97.6% accuracy (Fig. 6 caption, p. 10).
- Residual autonomous errors fell with stricter thresholds "but did not fall to zero within the evaluated ConsistencyDx threshold range" (Supplementary Table 35; p. 6).

**External benchmark, VivaBench (p. 6; Extended Data Fig. 4, p. 25).**
- Top-1 approximate accuracy: Qwen-3.5 "72.22 ± 0.92%" and GPT-OSS "67.96 ± 1.09%" (p. 6), lower than on the MIMIC-derived benchmarks "As expected for this more demanding external setting" (p. 6).
- The confidence analyses here ran on Qwen-3.5 "with model-default Hugging Face sampling settings (top_k = 20, top_p = 0.95)" (p. 14). ConsistencyDx was again the strongest signal, "(AUC = 0.719)" (p. 6), above ConsistencyR (0.684; Extended Data Fig. 4).
- The best retained accuracy in the evaluated range was at ConsistencyDx ≥ 0.85, "89.9% accuracy at 32.0% coverage" (p. 6).
- Physician review of high-consistency errors found two patterns: a "timepoint mismatch", where the agent named the presenting syndrome and the benchmark a diagnosis established later, and "stable but incorrect reasoning" by "anchoring on a familiar syndrome narrative" (p. 6; Supplementary Table 13).

**Implementation sensitivity and cost (pp. 7–8; Extended Data Fig. 5, p. 26).**
- At ConsistencyDx ≥ 0.90, retained accuracy rose "from 97.5% (N = 3) to 98.9% (N = 5) and 99.6% (N = 10)" while coverage fell "from 51.7% to 49.4% and 46.3%", and residual autonomous errors fell "from seven (N = 3) to three (N = 5) and one (N = 10)" (pp. 7–8).
- The encoder had "the largest effect on threshold calibration" (p. 8), meaning where the consistency cut-off falls and how many cases it keeps, not calibration in the sense of the Common confusions entry below: at ≥0.85, "BGE retained 73.9% of cases compared to 62.6% for MiniLM and 63.7% for MPNet, without a corresponding retained-accuracy advantage" (p. 8). The authors conclude that thresholds "must be calibrated to the deployment configuration" (p. 8).
- Five runs "increased doctor agent token use by approximately five-fold relative to single-pass inference" (p. 8).

**Subgroups (Extended Data Fig. 1, p. 22).** Accuracy fell with age: on MIRA-v2 "from 91.8% in the 18-39 age group to 79.7% in the ≥65 group", and on CDM "from 88.2% in the 18-39 group to 72.5% in the ≥65 group". The Discussion calls these analyses "descriptive" and asks for "dedicated bias auditing" (p. 11).

**Limitations stated by the authors (p. 11).** Both primary benchmarks come from MIMIC-IV, "a single-institution data ecology", and "VivaBench broadens the evaluation setting but does not substitute for validation on independent datasets or in prospective workflows"; the evaluation "is limited to text-based diagnostic reasoning"; the circumstances under which the critic's critique is beneficial are left "undefined"; "absolute consistency thresholds were not universal"; and "all evaluations were retrospective simulations", so prospective studies and bias audits are needed.

## Figures
[figure-extract-deferred] Figures are described from their verbatim captions and, where quoted, verbatim in-figure labels read from the text extract, not from viewing the figure images. No image is reproduced and no manifest is attached. The formulas on pp. 15–16 were checked against page renders of p. 15 and p. 16.

Attribution for all figures below: Source: Zhang et al. (2026), *On-premise medical AI agents for reliable clinical decision-making*, Nature Medicine 32, 3705–3716.

- **Fig. 1** (p. 3), "On-premise autonomous clinical agent: simulation architecture and evaluation framework." Panel a shows the encounter workflow in "a fully local environment (steps 1−6)" from chief complaint to "a diagnostic admission decision producing both a diagnosis and a reasoning trace"; panel b decomposes confidence into "Internal Confidence (probabilistic score), Expressed Confidence (hedging-based linguistic certainty; clinical concept density) and Behavioral Confidence (cross-run consistency; computed across N = 5 independent stochastic runs per case)".
- **Fig. 2** (caption p. 4, panels p. 5), "Diagnostic performance of a fully on-premise clinical agent across standardized benchmarks." Panels: (a) MIRA-v2 accuracy of four on-premise models and GPT-5.2; (b) CDM accuracy against the CDM leaderboard's top score (Gemma-3); (c, d) confusion matrices; (e) blinded physician adjudication (n = 181); (f) agreement between the LLM judge and physician consensus.
- **Fig. 3** (caption p. 6, panels p. 7), "Discriminative power of confidence metrics across diagnostic outcome and reasoning process." Dual-stream ROC curves and the distributions of each metric for correct (n = 499) and incorrect (n = 52) MIRA-v2 cases.
- **Fig. 4** (p. 8), "Confidence−state interactions and diagnostic outcomes." Panels: (a) correlation matrix of the top metrics; (b) internal probability against behavioral consistency, with the illustrative cases A–D; (c) an accuracy heatmap over probability and consistency bins.
- **Fig. 5** (p. 9), "Stress testing decisional trust under induced information scarcity." Panels: (a) accuracy by disease, baseline against perturbed; (b) paired changes in ConsistencyDx, ProbScoreDx and LingCertR; (c) ROC curves in the perturbed condition.
- **Fig. 6** (p. 10), "Operationalizing trust through selective autonomy using confidence-based filtering." Panels: (a, b) accuracy-coverage trade-offs for ConsistencyDx and ProbScoreDx thresholds; (c) the simulated triage workflow at a consistency threshold of 0.90.

## Key innovation
The paper addresses two requirements jointly, institutionally governed deployment and decision-time reliability (pp. 1, 8). It shows that an agent run on locally hosted open-weight models can come close to a cloud model on a clinical diagnosis benchmark (within 0.7 percentage points on MIRA-v2, p. 2). It then evaluates, inside a multi-turn tool-using agent, which reliability signals can decide when that agent should act alone. Its central finding is that cross-run consistency of the diagnosis outperformed token likelihood and hedging language, each scored within a run and averaged over the same five runs, as a signal of correctness, stayed informative when the input was degraded, and supported a threshold rule that kept about half the cases at 98.9% accuracy. Two caveats are the paper's own: the threshold must be recalibrated for each deployment configuration, and residual errors did not reach zero (pp. 6, 8).

## Lineage

**Grew out of**

- [Self-consistency](src-self-consistency-2022.md) (`wang2023selfconsistency`; idea). For: multi-perspective confidence framework. Kept: drawing several outputs for the same case and reading how far they agree. Changed: agreement is measured on embeddings of whole outputs and serves as a signal of reliability, not to choose the answer. “This choice was motivated by previous work on self-consistency reasoning and related semantic uncertainty methods \[26,42\], but here the resulting cross-run agreement score was used as an inference-time reliability signal rather than as a decoding or answer-selection rule.” (PDF p. 16)
- Farquhar, 2024, Detecting hallucinations in large language models using semantic entropy (`farquhar2024semanticentropy`; method; no page here). For: multi-perspective confidence framework (internal likelihood, expressed uncertainty in language, behavioral stability across repeated runs). Kept: The same question is asked several times, and answers that agree in meaning count as a sign that the model is sure. Changed: The agreement is measured on the whole answers, turned into rows of numbers, instead of by sorting the answers into groups, and separately for the diagnosis and for the reasoning. “We report ConsistencyDx and ConsistencyR. This approach is ... related to self-consistency methods and semantic entropy but differs ... in that it operates on full-output embeddings rather than discrete ... answer clusters” (PDF p. 16)
- [Towards autonomous medical AI agents](src-autonomous-medical-agents-2026.md) (`ferber2026autonomousagents`; method). For: a fully on-premise clinical agent. Kept: the simulation in which a physician agent talks to a patient agent and requests findings through tools, with its prompts and its benchmark cases. Changed: runs on local open-weight models, the explicit Plan tool is removed, and reliability measures are added. “The architecture is adapted from the MIRA \[29\] framework and centers on two interacting agents: a Physician Agent and a Patient Agent” (PDF p. 13)

**Source not named**

- internal likelihood (ProbScore): the mean token probability is introduced without a source.

## Connections

- [src-autonomous-medical-agents-2026](src-autonomous-medical-agents-2026.md) (builds-on) Towards autonomous medical AI agents: The local agent adapts MIRA’s physician–patient dialogue and a MIRA prompt. The physician agent requests clinical findings through tools, and the new system drops MIRA’s separate planning tool and adds reliability checks.
- [src-self-consistency-2022](src-self-consistency-2022.md) (builds-on) Self-consistency: Self-consistency samples several lines of reasoning and picks the most consistent answer. This paper also repeats each case, but uses the similarity between the outputs as a signal of how reliable a diagnosis is, not to choose the answer.
- [src-c-pack-2023](src-c-pack-2023.md) (uses) C-Pack: The study tests an English encoder from C-Pack’s BGE family to see how encoder choice affects its consistency score. At the same cutoff, BGE retained more cases than the other encoders without improving accuracy among the retained cases.
- [src-open-medical-vlm-2026](src-open-medical-vlm-2026.md) (uses) MedGemma: In an extended version of its diagnostic system, the study uses MedGemma as a second reviewer that looks for weak points in the main agent's list of possible diagnoses.
- [src-sentence-bert-2019](src-sentence-bert-2019.md) (uses) Sentence-BERT: The study uses an encoder from Sentence-Transformers, the software project released with Sentence-BERT, to turn repeated outputs into vectors. It compares them using cosine similarity, a measure Sentence-BERT was designed to support.
- [src-gemma-2-2024](src-gemma-2-2024.md) (compares-with) Gemma 2: On one test of diagnosis, the paper sets its agents beside Gemma 3, a later version of Gemma 2, which held the best earlier result of a model with openly available weights. The new agents are more often right.
- [language-model](../concepts/language-model.md) (applies) Language model: Language models play both the physician and the patient in the local simulation. One reliability measure uses the probabilities the model assigns to the pieces of text it generates.
- [src-clinical-agent-benchmark-2026](src-clinical-agent-benchmark-2026.md) (related) Benchmark of agent systems for clinical decisions: Both works test agents built on language models in simulated clinical diagnosis. The benchmark asks what agent systems gain over plain language models and at what cost; this paper asks which signals show that an agent's diagnosis can be trusted.
- [src-medagentbench-2025](src-medagentbench-2025.md) (related) MedAgentBench: Both concern medical agents built on language models. MedAgentBench tests such agents with tasks in a virtual health record that follows FHIR, a common standard for health data; this paper studies diagnostic reasoning and signals of confidence, and leaves such standards out.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: The diagnosis and the reasoning of every repeated run are turned into vectors. How close these vectors lie on average, measured by cosine similarity, is the paper's measure of how stable the agent's answer is.
- [medical-agent-evaluation](../comparisons/medical-agent-evaluation.md) (treated-in) Medical agent evaluation: Sets this work beside others on the same question.

## Common confusions
- **Consistency here versus self-consistency decoding.** Self-consistency samples several answers and returns the majority one, and its own paper already reads the degree of agreement as a cheap uncertainty estimate (see the [self-consistency](src-self-consistency-2022.md) page). This paper returns no combined answer. It scores how similar the runs' outputs are, separately for the diagnosis and the reasoning, and uses the score to decide routing (p. 16). It also compares outputs by embedding similarity; the paper says its approach is "related to self-consistency methods and semantic entropy but differs in that it operates on full-output embeddings rather than discrete answer clusters" (p. 16).
- **Consistency here versus semantic entropy.** The paper describes semantic-entropy methods as working on "discrete answer clusters" (p. 16); this paper's Consistency score instead averages the pairwise cosine similarity of full-output embeddings (p. 16). The authors did test a "semantic-entropy-inspired comparison (SemanticCertaintyDx)": it "showed strong discrimination but remained highly correlated with ConsistencyDx, which retained superior performance" (p. 10). Its AUC was 0.832 against 0.860 for ConsistencyDx, with a Pearson correlation of 0.865, and it "was not incorporated into the primary framework because of the high correlation between the two measures" (Supplementary Table 37).
- **On-premise versus open-weight.** On-premise refers to where the model runs: on the institution's own hardware, so "No protected health information or deidentified clinical text was transmitted to ... any external entities or model providers" (p. 13). Open-weight refers to the model's weights being downloadable. The paper's on-premise models are open-weight models served locally with vLLM (Extended Data Table 2, p. 19). The LLM judge, Gemini 3.1 Flash-Lite, was reached through OpenRouter (Extended Data Table 2, p. 19), and GPT-5.2 is the cloud comparison.
- **Discrimination versus calibration.** An AUC measures whether a score ranks correct cases above incorrect ones; it does not say the score's value equals a probability of being right. The stress test shows the difference: ConsistencyDx kept its AUC (0.875) while its values shifted downward, and ProbScoreDx and LingCertR stayed high in pneumonia even as accuracy fell (pp. 4, 6). The paper calls the latter pattern "inconsistent with a calibrated confidence signal" (p. 4).
- **Retained accuracy versus overall accuracy.** The 98.9% applies only to the 272 cases the 0.90 threshold kept (49.4%); the other 279 cases, holding 49 of the 52 errors, go to clinician review (p. 6; Fig. 6c, p. 10).
- **The diagnosis stream versus the reasoning stream.** Each metric is scored twice: on the single final diagnosis (Dx) and on the reasoning trace (R). The best signal differs: ConsistencyDx for the diagnosis, LingCertR narrowly for the reasoning (p. 4). The paper reads this as hedging appearing more "in extended explanatory language than in a brief final diagnosis" (p. 9).
- **Benchmark error versus clinical error.** Some answers the benchmark scores as wrong were judged clinically valid by physicians (4.4% of the 181 reviewed cases, p. 2), and some high-consistency "errors" were timepoint mismatches (p. 6). The authors still treat "the truly high-confidence failures that remained" as important (p. 11).

## Glossary terms
- **On-premise deployment**: running the models on hardware the institution controls; in this study "No protected health information or deidentified clinical text was transmitted to, stored by or accessible to any external entities or model providers" (p. 13), although the evaluator and the cloud baseline were reached through outside APIs (OpenRouter and the OpenAI API; Extended Data Table 2, p. 19).
- **Operational trust / decisional trust**: the paper's two dimensions of trust: governance of data and models, and reliability of each output (p. 1).
- **Selective autonomy**: letting the agent act alone only on cases whose reliability score passes a threshold, and deferring the rest to clinician review (pp. 1, 6).
- **Coverage**: the proportion of cases retained for autonomous handling at a threshold (p. 6).
- **Dx / R streams**: the final diagnosis and the reasoning trace, each scored separately (p. 13).
- **ProbScore**: the geometric mean probability of the output's tokens (p. 15).
- **LingCert**: one minus the density of hedging words in the output (p. 15).
- **ConceptDensity**: the share of valid output tokens (excluding punctuation and whitespace) covered by whitelisted clinical concepts (p. 16).
- **Consistency**: the mean pairwise cosine similarity of the embedded outputs of repeated runs, clipped to [0, 1] (p. 16).
- **LLM-as-a-judge**: an LLM that decides whether a predicted diagnosis is clinically equivalent to the reference label (p. 14).
- **Gwet's AC1**: an agreement coefficient, here between the LLM judge and physician consensus (pp. 2, 16).
- **DeLong's test**: a test comparing two correlated ROC curves' AUCs (p. 16).
- **Wilson score interval**: the method used for confidence intervals of retained accuracy and coverage (p. 16).

## Quotes
- "Diagnostic behavioral consistency provided the strongest discrimination of correctness (area under the curve (AUC) = 0.860) and remained informative under stress testing (AUC = 0.875)." (abstract, p. 1)
- "Selective autonomy, therefore, does not remove uncertainty but redistributes it." (p. 10)
- "At the same time, confidence-based routing is a mechanism for risk stratification, not a substitute for continuing clinical governance." (p. 10)
- "Repeated-run consistency is, therefore, a useful but computationally costly decision-time reliability signal whose deployment value must be balanced against infrastructure constraints." (p. 8)

## Open Questions
- The baseline accuracy behind the confidence analyses is 90.6% (499/551 correct, Fig. 5 caption, p. 9; Fig. 3 caption, p. 6), while Fig. 2a reports 88.4% for GLM-4.5-Air (p. 2). The 88.4% is a mean over five runs; the paper does not state how a case-level "correct" label is formed from five runs. This page does not reconcile the two figures.
- Would the consistency threshold transfer to a different hospital's data? The authors say thresholds "must be calibrated to the deployment configuration" (p. 8) and that both primary benchmarks share one institution's data (p. 11).
- Does routing by consistency change which patients are handled autonomously? The Discussion notes lower accuracy in older patients and calls for "dedicated bias auditing" (p. 11).
