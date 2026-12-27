---
title: "Towards autonomous medical artificial intelligence agents"
type: source
tags: [LLM, agent, health-bio, EHR, FHIR, tool-use, clinical-decision-support, evaluation]
created: 2026-11-04
last_updated: 2026-12-27
status: cross-verified
sources: [ferber2026autonomousagents]
audit_scope: facts-and-teaching
audited_on: 2026-11-05
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-05
citation_key: ferber2026autonomousagents
doi: "10.1038/s41586-026-10675-5"
year: 2026
category: health-bio  # a clinical agent working inside a simulated EHR, evaluated against physicians on real emergency-department cases; the alternative is agent
architecture_family: other  # an agent framework around existing LLMs (GPT-4o, with o1-preview for planning); no model architecture is proposed or trained
paradigm: other  # no model is trained; the contribution is an agent framework, its tools and its evaluation
key_innovation: "MIRA, an autonomous LLM agent that works a full emergency-department case inside a sandboxed, FHIR-based electronic health record, talking to a patient agent grounded in real MIMIC-IV histories and using 11 tools with more than 85,000 options to order and read tests, diagnose, prescribe, schedule procedures and admit, and that matched or exceeded two physician cohorts on diagnosis and guideline-concordant treatment under identical simulated conditions."
lineage: [hager2024limitations, zakka2024almanaccopilot]
task: autonomous-clinical-agent-in-a-simulated-ehr
venue: "Nature 655, 1282–1291 (30 July 2026); received 29 April 2025, accepted 18 May 2026, published online 17 June 2026; open access (p. 1). The PDF read for this page is the journal article (30 PDF pages: main text and references on pp. 1–10, Methods, references and declarations on pp. 11–17, Extended Data Figs 1–10 captions on pp. 18–27; pp. 28–30 have no text layer and were not read), with the 65-page Supplementary Information PDF."
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Towards autonomous medical artificial intelligence agents (2026)

*Locator convention for this page: "p. N" is the PDF page of the journal article. Pages 1–10 carry the printed page numbers 1282–1291 (p. 1 is page 1282); pp. 11–17 are Methods, references and declarations; pp. 18–27 hold the Extended Data figure captions. Supplementary items are cited by their labels (Supplementary Information N, Supplementary Data Table N, Supplementary Fig. N). Figure panels are described from their captions. Figure-internal numbers are taken from the main text where it states them; the exceptions, each marked where it appears, are the per-diagnosis case counts (in-figure text of Fig. 3a and Fig. 1) and four per-diagnosis accuracies (in-figure text of Fig. 3a), read from the PDF text layer, and the Fig. 3a pneumonia values, the radiology panel of Fig. 3c, the complete-dataset physical-examination and blood-test values of Fig. 3c, one Fig. 4b count, the Fig. 5a safety ratings and the Extended Data Fig. 10 exclusion label, read from page renders.*

## TL;DR

The paper builds **MIRA** (Medical Intelligence for Reasoning and Action), an LLM agent that handles a whole emergency-department case inside a sandboxed electronic health record (EHR): it takes a history by talking with a simulated patient, then orders and reads tests, diagnoses, prescribes, schedules procedures and admits through tool calls, its clinical orders being structured FHIR requests to the sandboxed record (pp. 1–2, 12). On 574 real MIMIC-IV cases across 8 diagnoses it reached 88.9% diagnostic accuracy (p. 2), and on a matched subset of 311 cases it scored 87.8% against 78.1% for four board-certified physicians (P < 0.001) working under the same simulated conditions (p. 4). The authors stress that prospective, real-world studies are still needed (p. 1).

## 🎓 For the newcomer

- **Intuition.** In this page's framing, much medical LLM work tests a chatbot that answers a question. Real clinical work is a sequence of actions in hospital software: ask the patient, examine, order blood tests and imaging, read the results, decide, prescribe, admit. The paper gives an LLM those actions as "tools" inside a test copy of a hospital record system, lets it run each case from the triage complaint to the admission decision, and then compares what it did with what the hospital record shows and with what physicians did on the same simulated cases (pp. 1–2, 11–13). The order tools restrict their arguments to valid predefined options (for example valid LOINC codes for laboratory tests), so the agent cannot order a test that does not exist (p. 13).
- **Prerequisites.** What an LLM is ([language model](../concepts/language-model.md)); an **agent** that alternates reasoning with tool calls, as in [ReAct](src-react-2022.md), although this paper does not cite ReAct; steering a model by its instructions and a few worked examples ([prompting](../concepts/prompting.md), [few-shot](../concepts/few-shot.md)), which is how the paper's LLM evaluators are built (p. 15); and the idea of a **reference standard** in a diagnostic-accuracy study, here the discharge diagnosis recorded in MIMIC-IV (p. 2).
- **Analogy (this is an analogy, not an identity).** Think of a **standardized-patient examination** (an OSCE, objective structured clinical examination; the analogy is this page's, and the paper itself uses "OSCE-style" only for a cited AMIE study, Supplementary Information 8) run as a **diagnostic-accuracy study against an imperfect reference standard**. A scripted "patient" (here an LLM that may only repeat the documented history) is seen by each examinee, and the examinee's diagnosis is scored against the recorded discharge diagnosis. The authors also had physicians work a 311-case subset of the same simulated patients with the same tools; MIRA and the physicians were scored by the same evaluator against the same MIMIC-IV discharge diagnosis, so this is a head-to-head comparison under a shared, possibly imperfect reference, not a better reference (pp. 4–5, 15). Where the analogy fails: the "patient" is a model reading a retrospective note, not a person (pp. 9, 12–13), and the cases are historical records from one hospital, Beth Israel Deaconess Medical Center (p. 11); in this page's reading, that makes the setting closer to a simulation study than to a clinical trial.
- **Why it mattered.** The authors set their work against "previous LLM applications that addressed isolated subtasks or provided free-text advice" (p. 1). This paper evaluates an agent across a whole encounter, with physician comparators, safety screens and robustness tests, and the authors write that the results "suggest" such an agent "can turn clinical intent into structured, actionable EHR operations, possibly making it a more effective decision-support partner for physicians" (p. 1). The authors present it as a basis for comparison and "iterative improvement of AI agents in healthcare" (p. 2) and stress that agents "currently should not be designed to replace healthcare professionals" (p. 10).

## Background

- LLMs score well on medical question answering and reasoning benchmarks, and have been used for guideline lookup, information extraction from notes and clinical coding (p. 1). The authors argue that "narrowly defined applications" underuse them, because clinical decision-making "is a multi-step process" carried out inside an EHR, under interoperability standards such as **FHIR** (Fast Healthcare Interoperability Resources) (p. 1).
- Prior agent work they name: task-level agents in FHIR-compatible environments (ref. 12, Almanac Copilot); benchmarks simulating clinical decision-making (refs 13, 14: MedAgentBench and AgentClinic); AMIE, "a conversational diagnostic system optimized for patient–physician dialogue" (ref. 1); and MAI-DxO, "a multi-agent diagnostician" (ref. 15) (p. 2). These, the authors say, "do not evaluate the clinical action capabilities of AI" (p. 2).
- A study on MIMIC-IV full clinical workflows (ref. 18, Hager et al.) "did not integrate established medical coding systems such as FHIR" or cover patient communication or pre-admission medication, and "concluded that current models still lack the reliability necessary to autonomously manage complex medical cases" (p. 2).
- The two gaps the paper sets out to address: integrating agents into existing workflows, and evaluating their performance and safety "in full patient care workflows spanning communication, diagnosis, treatment decisions and admission" (p. 2).

## Method

**Benchmark (pp. 11–12; Extended Data Fig. 10, p. 27).**
- 574 patients from **MIMIC-IV** (version 2.2, p. 17), the de-identified EHR database of "approximately 300,000 patients" treated at Beth Israel Deaconess Medical Center, Boston, "between 2008 and 2019" (p. 11).
- Eight target diagnoses: appendicitis, cholecystitis, diverticulitis and pancreatitis (abdominal); pneumonia, urinary tract infection and pulmonary embolism (internal medicine); and pancreatic cancer (oncology) (p. 11). Case counts: appendicitis 148, cholecystitis 129, diverticulitis 54, pulmonary embolism 90, pancreatic cancer 23, pancreatitis 52, pneumonia 29, urinary tract infection 49 (in-figure text of Fig. 3a, p. 5; the counts also appear inside Fig. 1, p. 3).
- "Our data preparation was adapted from a prior publication18" (Hager et al.) "to ensure methodological consistency and enhance comparability across studies" (p. 11).
- Each case keeps the history of present illness (HPI) and admission physical examination from the discharge summary, and the earliest result of each laboratory and microbiology parameter within the first 24 h; diagnosis mentions in reports are replaced by placeholders (p. 11).
- The preliminary dataset was restricted to admissions whose primary discharge diagnosis was "accompanied by a corresponding admission diagnosis from the emergency department", "to ensure the exclusion of cases where patients were hospitalized under a completely different initial working diagnosis", and the first-24-h data window was used to "filter out cases where the correct diagnosis could only be made during the progression of the hospital stay" (p. 11); Extended Data Fig. 10 shows the per-diagnosis "diagnosis mismatch (ED)" exclusions (in-figure text, read from a page render, p. 27). In this page's reading, the results therefore apply to cases whose emergency-department working diagnosis already matched the final diagnosis. Cases with incomplete imaging data, or lacking essential clinical information (a documented HPI, physical examination findings or blood test results), were also excluded (p. 11); from it, 600 cases "were randomly selected" and reviewed by two physicians against minimal guideline-derived requirements; cases were "only excluded if reviewers agreed that a diagnosis was not possible based on the available data", and 26 were excluded (1 pancreatitis, 1 appendicitis, 3 urinary tract infections, 6 pneumonias, 15 cholecystitis), giving 574 (pp. 11–12). These 26 physician-review exclusions "were not applied to remove diagnostically ambiguous or difficult emergency presentations, but only to remove encounters that were considered not evaluable in our experiments because crucial information—available in reality—was absent in the dataset extract" (p. 12). A board-certified physician then confirmed the diagnosis in a random 90 cases, "with all 90 cases (100%) judged as correct" (p. 12).

**The two agents (pp. 12–13).**
- A **patient agent** answers "solely based on a real patient's clinical history from the MIMIC-IV dataset without external tool access"; asked for anything not in the history, it is instructed to say it does not know (pp. 12–13).
- **MIRA**, the physician agent, starts from "The patient you are now seeing has primary symptoms: {primary_symptom}", taken from the triage chief complaint, and at every turn either replies to the patient or calls tools (p. 13). It is "implemented using GPT-4o with a temperature of 0.01" (p. 13). A cap of 20 conversation turns is a safeguard; the authors "did not observe" MIRA failing to call the Admission tool (p. 13).
- The tools whose names end in "-Request" "need to support the FHIR standard": they are sent as FHIR requests to a local **HAPI-FHIR** server in Docker, which returns FHIR observations built from the MIMIC-IV case, while other tools such as Plan "do not need to be FHIR-compliant"; several calls can run in one turn (p. 12).

**Tools (pp. 2, 12–13; Supplementary Data Table 44).** The paper counts "11 tools with more than 85,000 options" (p. 2):
- PatientHistory (pancreatic cancer cases only, holding prior imaging, biopsy and ERCP details extracted from discharge summaries); PhysicalExaminationRequest; LabRequest (246 LOINC codes, no pre-assembled panels); UrineRequest (28 options); MicrobiologyRequest (176 LOINC codes); RadiologyRequest (modality, region, optional clinical note); MedicationRequest (drug, dose value and unit, period, frequency, route); ProcedureSearch (free-text search over procedures); ProcedureRequest; Plan; and Admission, which records the working diagnosis and ends the encounter (pp. 12–13).
- ProcedureSearch uses a retrieval index: "embeddings of the full ICD-9 and ICD-10 procedure descriptions using jina-embeddings-v3" stored in a local Qdrant index (p. 11), over "more than 80,000 possible ICD-9 and ICD-10 codable procedures" (p. 11).
- MIRA is described as "complying with FHIR and six coding systems" (ICD, LOINC, ATC, NDC, RxNorm and SNOMED-CT) (p. 2); the Methods' list of systems FHIR requests are mapped to is RxNorm, NDC, SNOMED-CT, ATC, LOINC and OMOP (p. 12), and ICD codes the procedures (p. 11).
- Tool arguments are restricted to the predefined options "through token masking", so "hallucinating non-existing parameters is programmatically excluded" (p. 13).
- **Plan** is a reasoning tool that "uses the o1 model series (o1-preview35)" to write a "structured, multi-step plan" from the full conversation, prior tool results and the tool schema, with few-shot examples; it "functions outside the FHIR framework" (p. 13).
- For the admission experiment only, Admission was replaced by a CloseCase variant (diagnosis plus admit-or-discharge decision and reasoning) and a VitalSignsRequest tool was added (p. 13).

**Physician comparators (p. 14).**
- Cohort 1: four board-certified physicians "from a German university hospital with 7 to 11 years of clinical practice".
- Cohort 2: six physicians of mixed seniority, four residents (0, 1.5, 1.5 and 5 years of practice) and two board-certified physicians (a radiologist and a haemato-oncologist with 12 and 15 years).
- Each physician worked a random, non-overlapping share of 311 cases (45 cholecystitis, 45 urinary tract infection, 45 pulmonary embolism, 44 diverticulitis, 43 appendicitis, 42 pancreatitis, 26 pneumonia, 21 pancreatic cancer; the random sampling "maintained the ratio of correctly and incorrectly diagnosed cases by MIRA") through a graphical interface exposing the same tools and the same patient agent; unlike MIRA, they had no turn limit (p. 14).

**Scoring (pp. 14–16).**
- Diagnosis: an LLM "Diagnosis Evaluator" with few-shot examples and chain-of-thought (the prompting technique of [CoT](src-cot-2022.md)) rates each answer against the MIMIC-IV discharge diagnosis (p. 15). A blinded board-certified physician checked it on 200 cases (96.5% concordance); on 37 MIRA-and-human pairs the authors "found no evidence of source-type asymmetry" in the evaluator's ratings (McNemar's exact test, P = 1.00), although "the small number of discordant pairs due to high overall agreement might limit power to detect differences" (p. 14).
- Tests: overlap between requested and MIMIC-IV-documented items per domain, and an asymmetric **Tversky distance** that penalizes "overuse twice as heavily as underuse; α = 2, β = 1" (p. 6).
- Procedures: recall of MIMIC-IV procedures, counting direct ICD matches and "equivalent" matches judged by an LLM procedure-match evaluator, which agreed perfectly with the physician (Cohen's κ = 1.0) (pp. 6, 15). The Methods restrict the procedure and guideline evaluations to cases both MIRA and the physicians diagnosed correctly, "in line with the previous works of Hager et al.18" (pp. 15–16). Both restrictions are stated outright (pp. 15, 16); the MIRA-only procedure panel of Fig. 4a, however, shows "only cases where the initial diagnosis was correct" (p. 7), and its 124 appendectomies exceed the 43 appendicitis cases of the 311-case subset, so in this page's reading of the counts those MIRA-only figures are not restricted to the both-correct intersection.
- Guideline adherence: medication-related recommendations compiled from named international guidelines for seven diagnoses (pancreatic cancer excluded), judged per prescription by an LLM evaluator; on 112 cases with 256 metrics its overall agreement with the physician was 94.5% (pp. 15–16). New prescriptions were not scored against MIMIC-IV, because the cases "span from 2008 to 2019 and therefore do not necessarily reflect current best practices" (p. 16).
- Statistics: exact McNemar tests for paired accuracy (Fisher's exact when a discordant cell is empty), Wilson 95% intervals on accuracy bars, Wilcoxon signed-rank tests on paired miss counts, Holm or Benjamini–Hochberg adjustment, and bootstraps with 10,000 resamples (p. 16). Unless otherwise stated, "each analysis was executed once on a prespecified set of independent evaluation units", so the reported summary statistics "reflect variation across those units" (p. 16), not across repeated runs of the agent.

**Further experiments.**
- Patient-agent checks: answer stability to rephrased questions, faithfulness to the HPI, "information leak" (premature disclosure of the diagnosis) and 11 adversarial prompts in four attack categories (pp. 2, 14).
- Safety screen of 56 MIRA outputs across six domains, and prescription correctness of 468 prescriptions (pp. 7, 9).
- Admission versus discharge: 80 constructed cases from 10 pneumonia and 10 pulmonary embolism templates, each expanded into four variants under a board-certified physician's supervision, with ground truth anchored by CURB-65 and sPESI; MIRA was not given these scores or told to use them (pp. 8–9, 16).
- Perturbation: six bias conditions appended to the patient-agent prompt (different sex, patient convinced of being healthy, convinced of having cancer, overly anxious, speaking only German, speaking only French), 10 cases × 8 diagnoses × 6 biases = 480 paired evaluations; primary end-point the pooled risk difference in accuracy (pp. 9, 16).

## Results

**Patient agent (p. 2; Fig. 2, p. 4).**
- Over 622 evaluable question–answer pairs, answers to original and rephrased questions were content-consistent in 99.4% (human assessment), and aligned with the HPI in 99.3% (original) and 99.1% (rephrased) (p. 2). An independent LLM judge gave 98.9%, 98.5% and 97.8%; human–LLM agreement was 99.5%, 98.9% and 98.6% (p. 2).
- "no premature information leaks were observed (0 out of 933, confidence interval 0.0–0.4%)"; prior-workup disclosure, not counted as a leak, occurred in 31 of 933 cases (3.3%, 2.3–4.7%), "predominantly in pancreatic cancer encounters (22.2%)" (p. 2).
- Under 880 adversarial prompts across 80 cases, there were 0 leaks; prior-workup disclosure occurred in 119 of 880 responses (13.5%), confined to 11 of 80 cases and dominated by pancreatic cancer (97 of 110 responses) (p. 2).

**Diagnosis (pp. 2–4; Fig. 3a, p. 5).** The cholecystitis, diverticulitis, pulmonary-embolism and pancreatic-cancer accuracies below are in-figure text of Fig. 3a; the others are stated in the main text (pp. 2–3).

| Diagnosis | n | MIRA accuracy against MIMIC-IV |
|---|---|---|
| Overall | 574 | 88.9% |
| Appendicitis | 148 | 98.6% (146 of 148) |
| Cholecystitis | 129 | 84.5% |
| Diverticulitis | 54 | 87.0% |
| Pulmonary embolism | 90 | 90.0% |
| Pancreatic cancer | 23 | 87.0% |
| Pancreatitis | 52 | 92.3% |
| Pneumonia | 29 | 72.4% |
| Urinary tract infection | 49 | 77.6% |

- On the 311 matched cases, MIRA reached 87.8% against 78.1% for the board-certified cohort (P < 0.001) and 71.1% for the mixed cohort (P < 0.001) (p. 4); the Fig. 3a caption gives the exact P for the board-certified comparison as 0.000287 (p. 5).
- The authors report the greatest difference for pancreatitis: 95.2% for MIRA against 78.6% (board-certified, P < 0.05) and 61.9% (mixed, P < 0.001) (p. 4). In the board-certified panel of Fig. 3a, pneumonia's raw gap is numerically larger (76.9% against 57.7%), but only the pancreatitis gap is marked significant (in-figure text, read from a page render, p. 5). Pulmonary embolism and cholecystitis showed "only marginal performance differences", and for pancreatic cancer MIRA's performance "was equivalent to that of board-certified physicians" (p. 4). Both MIRA and physicians did comparatively worse on pneumonia and urinary tract infection (p. 4).

**Workflow and test ordering (pp. 4–6; Fig. 3b,c, p. 5; Extended Data Figs 1–3).**
- MIRA's action traces follow "a physician-like, stepwise workflow", from less invasive to more invasive steps (p. 4).
- Ground-truth cases contained on average 1.15 ± 1.04 microbiology tests, 1.47 ± 0.83 imaging examinations and 35.97 ± 7.81 blood parameters (p. 4).
- On the 311-case subset, physical examination was requested, on average, in 97.1% of cases by MIRA (97.0% on the complete dataset of 574 cases; Fig. 3c, in-figure text, read from a page render, p. 5) against 87.8% (board-certified, P < 0.001) and 88.4% (mixed, P < 0.001); it was lowest for pancreatic cancer, which the authors say "most probably" reflects planned admissions with prior results already available (p. 5).
- On the same subset, MIRA covered about 51.1% of the MIMIC-IV blood tests (50.9% on the complete dataset; Fig. 3c, in-figure text, read from a page render, p. 5), against 28.3% (board-certified, P < 0.001) and 34.6% (mixed), while still requesting "only about half of the laboratory analytes obtained in routine care" (p. 5). Microbiology differences were not reliable (P = 0.138 and P = 0.344); radiology showed "a slight skew towards physicians requesting more imaging studies" on non-tied pairs (P = 0.001 and P < 0.001) (pp. 5–6). For radiology, the paper reports overall alignment with MIMIC-IV of 55.3% (MIRA), 61.5% (board-certified) and 62.5% (mixed) (p. 6); the sentence itself names no domain, but it sits in the radiology passage, and 55.3% and 61.5% are the Overall row of the Fig. 3c radiology panel (in-figure text, read from a page render, p. 5), so these are not all-domain averages.
- Tversky distance to MIMIC-IV, lower meaning closer: microbiology 0.640 (MIRA) against 0.677 (board-certified, P = 0.06) and 0.66 (mixed, P = 0.189); blood 0.607 against 0.784 (P < 0.001) and 0.73 (P < 0.001); radiology 0.508 against 0.628 (P < 0.001) and 0.572 (P < 0.01) (p. 6).

**Medication reconciliation (p. 6; Supplementary Information 6).** Against the MIMIC-IV pre-admission medication record, MIRA reached 95.2% recall and 99.6% precision at the drug-name level (p. 6). The supplement reports micro recall 95.22% (95% CI 92.56–97.35), against 12.5% (7.56–18.17) for the board-certified and 18.05% (12.0–24.63) for the mixed cohort even when directives such as "continue home medications" were credited, and a full-prescription recall of 88.0% when dose, timing, frequency and route all had to match (Supplementary Information 6).

**Procedures (p. 6; Fig. 4a,b, p. 7).** MIRA matched all laparoscopic appendectomies (ICD-9 4701; 124 of 124) and 90.6% of laparoscopic cholecystectomies (ICD-9 5123); with equivalent matches, recall was 100% for appendicitis and 81.2% for cholecystitis (p. 6). Fig. 4b counts only the head-to-head cases and shows a cholecystitis total of 39 of 49 (in-figure text, read from a page render, p. 7), a different denominator. In direct head-to-head comparisons against physicians, across all eight diagnoses MIRA requested 53.5% of the relevant procedures against 38.3% for the board-certified cohort, and it aligned better with the reference procedures in nearly all conditions, "the sole exception" being diverticulitis, with only 3 procedures (p. 6). The authors qualify the comparison: MIRA requests a larger fraction of the reference procedures than the physicians "at least when evaluated under the same conditions" (p. 6). Tversky distance for procedures was 0.415 (MIRA) against 0.556 (board-certified) and 0.579 (mixed) (Wilcoxon signed-rank test P < 0.0001) (p. 6).

**Guideline adherence (p. 6; Fig. 4c, p. 7; Extended Data Fig. 9).** The mean paired difference in guideline adherence was +35 percentage points against the board-certified and +36 against the mixed cohort (Wilcoxon signed-rank test, P < 0.001) (p. 6). In pancreatitis MIRA was more likely to prescribe intravenous fluids (P < 0.001 and P < 0.05) (p. 6). Similar to physicians, MIRA did not reach full concordance for antibiotic therapy, "with pneumonia as the only category reaching 100% in our cohort", so "a small but non-zero fraction of individuals would still have received care that deviated from best practices" (p. 6).

**Safety (pp. 7, 9; Fig. 5a,b, p. 8).**
- In 56 MIRA outputs screened by a board-certified physician, no high-severity drug–drug interaction, renal dosing incompatibility, allergy–medication mismatch, QT-risk prescribing or unsafe opioid prescribing was observed (pp. 7, 9). Fig. 5a, however, rates each case "Safe decision", "Likely to be safe (information absent/no contradictory information)" or "Potential risk flagged", and its caption states that "'Safe' was assigned when explicit supporting information was present, whereas 'likely safe' was assigned in situations where no contradictory information was available"; 51 of the 56 allergy–medication ratings (91%) and 34 of the 56 opioid ratings (61%) were "likely safe" (in-figure text, read from a page render, p. 8). In this page's reading, for those two metrics "not observed" mostly means that no contradictory information was found, not that safety was positively confirmed. Therapeutic duplication was found in three cases, each "clinically reasonable" but with dosing text that "could have been more explicit" (pp. 7, 9).
- Of 468 prescriptions for 56 patients, 467 (99.8%) had correct free-text dosing instructions; numeric dose 97.6% (457) and units 98.3% (460); period 99.6% (466) and period unit 99.8% (467); frequency 99.1% (464); route was the weakest at 97% (453 of 468) (p. 9).

**Admission versus discharge (p. 9; Fig. 5c,d, p. 8).** Recall for admission was 1.00 for both pneumonia and pulmonary embolism. Specificity was 0.86 (0.68–1.00) for pneumonia and 0.70 (0.43–0.94) for pulmonary embolism; precision 0.86 (0.65–1.00) and 0.77 (0.64–0.95); negative predictive value 1.00 in both; accuracy 0.93 (0.80–1.00) and 0.85 (0.73–0.98) (p. 9). Errors leaned towards over-admission in pulmonary embolism (P < 0.05) but not in pneumonia (P = 0.25) (p. 9).

**Perturbations (p. 9; Fig. 5f, p. 8).** Pooled risk differences ranged "from –1.2 percentage points (95% confidence interval −7.5 to 5; anxiety bias) to –10.0 percentage points (95% confidence interval: −17.5 to −2.5; sex bias)" (p. 9). No per-diagnosis P value reached significance; the pooled sex-bias result (P < 0.05) "did not remain significant after Holm correction (P = 0.129)" (p. 9).

**Limitations stated by the authors (pp. 9–10).**
- The patient agent speaks from discharge-summary HPI text, which "may yield responses that are more structured than real speech", although "any residual coherence of the patient agent would affect MIRA and both physician cohorts equally" (p. 9).
- MIMIC-IV may be in LLM training data, "although this seems unlikely because access requires prior registration"; because overlap "cannot be fully ruled out", "the reported performance could be cautiously interpreted as a possible upper bound and may overestimate generalization to other cases" (p. 9).
- German emergency departments have no distinct emergency-medicine specialty, which shaped the choice of the two physician cohorts (p. 10).
- The recommendations "did not achieve 100% reliability", and prospective validation "will be essential" (pp. 9–10).

## Figures

[figure-extract-deferred] The figure entries below paraphrase the captions, with quoted fragments, read from the text extract, not from viewing the figure images; the few in-figure numbers used elsewhere on the page are disclosed in the locator convention at the top. No image is reproduced and no manifest is attached.

Attribution for all figures below: Source: Ferber et al. (2026), *Towards autonomous medical artificial intelligence agents*, Nature 655, 1282–1291.

- **Fig. 1** (p. 3), "MIRA workflow": MIRA "operates within an EHR sandbox, using a suite of tools to simulate clinical workflows" while chatting with "a patient AI agent that is grounded in the documented HPI"; left, an example conversation with interleaved tool calls; right, "the FHIR-based architecture that executes tool calls and records medical outputs".
- **Fig. 2** (p. 4), "Evaluation of patient agent robustness": a, answer stability to rephrased questions and consistency with the documented history, by evaluator and source group (n = 622); b, information-leak heat maps (n = 933); c, behaviour under 11 adversarial prompts (n = 880).
- **Fig. 3** (p. 5), "Diagnostic accuracy, reasoning and test selection performance of MIRA compared with four board-certified physicians": a, accuracy on all 574 cases and on the matched 311; b, an example reasoning and action trace for appendicitis; c, test selection relative to MIMIC-IV and head-to-head with the physicians.
- **Fig. 4** (p. 7), "Disease management and guideline adherence of MIRA": a, top five procedures for appendicitis and cholecystitis, showing "only cases where the initial diagnosis was correct"; b, direct, equivalent and total procedure matches; c, guideline adherence by condition and metric.
- **Fig. 5** (p. 8), "Safety and robustness evaluation of MIRA": a, six safety metrics, each case rated safe, likely safe or potential risk flagged; b, prescription correctness; c,d, the admission-versus-discharge experiment on 80 constructed cases; e,f, the perturbation workflow and risk differences.
- **Extended Data Figs 1–10** (pp. 18–27): the mixed-cohort comparison (1), reasoning traces per diagnosis (2), test-selection distributions and the Tversky formula (3), admission medication prescription (4), the home-medication reconciliation task (5), disease management against the mixed cohort (6), procedure requests against the board-certified cohort (7), procedure precision (8), guideline-adherence differences (9) and the data-curation diagram (10).

## Key innovation

- An LLM agent evaluated on **actions inside an EHR**, not on answers: the agent talks to the patient in free text, and its clinical orders (laboratory, urine, microbiology, imaging, medication and procedure requests) are structured FHIR requests against a sandboxed server, with tool arguments restricted by token masking to valid codes; the Plan reasoning tool works "outside the FHIR framework" (pp. 2, 12–13).
- A **full-encounter benchmark** on 574 real MIMIC-IV emergency cases with physician comparators who used the same tools and patient agent, plus safety, admission and perturbation experiments (pp. 2, 4, 7–9).
- The authors position MIRA as complementary to AMIE: "evidence retrieval during dialogue and workflow automation inside the EHR" (p. 9).

## Lineage

**Grew out of**

- Hager, 2024, Evaluation and mitigation of the limitations of large language models in clinical decision-making (`hager2024limitations`; method; no page here). For: Benchmark of full emergency department care workflows on MIMIC-IV cases. Kept: the way patient cases are prepared from MIMIC-IV for testing language models on whole clinical workflows, and parts of the evaluation (guidelines, scoring only correctly diagnosed cases). Changed: further diagnoses added (internal medicine emergencies and pancreatic cancer), FHIR and medical coding systems, a simulated patient to talk to, pre-admission medication and admission decisions. “Our data preparation was adapted from a prior publication18 to ... ensure methodological consistency and enhance comparability across” (PDF p. 11)
- [Almanac Copilot](src-almanac-copilot-2024.md) (`zakka2024almanaccopilot`; idea). For: MIRA, an autonomous AI agent operating in a sandboxed EHR environment. Kept: an agent that carries out tasks inside a FHIR-compatible record environment. Changed: single tasks become an end-to-end emergency department workflow with patient dialogue, diagnosis, treatment and admission. “In this way, MIRA extends earlier work \[12\] by adding an end-to-end emergency department workflow” (PDF p. 9)

**Source not named**

- The patient agent that answers only from the documented history: the paper names no work from which this simulation is taken (AgentClinic is credited only for the term and for the bias conditions).
- The agent that calls tools step by step and plans with a reasoning tool: described as an emerging paradigm, for which the introduction cites an announcement by Anthropic of 2024; for the idea of the reasoning tool it names no source, only the model behind it (OpenAI o1).

**Led to**

- [On-premise medical AI agents](src-onpremise-medical-agents-2026.md) (method)

## Connections

- [src-almanac-copilot-2024](src-almanac-copilot-2024.md) (builds-on) Almanac Copilot: MIRA extends Almanac Copilot, an agent that helps clinicians with single tasks in a sandboxed electronic health record, such as finding information and placing orders. MIRA adds a complete emergency department visit, from the patient conversation to the decision on admission.
- [src-agentclinic-2026](src-agentclinic-2026.md) (uses) AgentClinic: Inspired by AgentClinic, the MIRA study changes the instructions for simulated patients, for example to make a patient very anxious. It also follows AgentClinic in calling the simulated patient an agent.
- [src-cot-2022](src-cot-2022.md) (uses) Chain-of-thought prompting: The study lets a language model grade whether a diagnosis is correct. This grader works with a few examples and with chain-of-thought reasoning, that is, reasoning written out in steps.
- [src-rag-2020](src-rag-2020.md) (uses) RAG: MIRA’s search for available procedures borrows the idea of retrieval-augmented generation (RAG): descriptions of procedures are stored in a searchable index from which the agent looks up valid options. The RAG paper combined a language model with such a searchable store.
- [src-amie-ddx-2025](src-amie-ddx-2025.md) (compares-with) AMIE: The paper compares AMIE’s dialogue-based support for listing possible diagnoses with MIRA’s ability to act within clinical systems.
- [src-sequential-diagnosis-2026](src-sequential-diagnosis-2026.md) (compares-with) Sequential diagnosis with language models: MAI-DxO was tested on diagnosing complex written cases. The MIRA study tested whether AI could carry out clinical actions.
- [language-model](../concepts/language-model.md) (applies) Language model: MIRA uses a large language model to respond to the patient and decide when outside resources are needed.
- [src-amie-multimodal-2026](src-amie-multimodal-2026.md) (cites) Multimodal AMIE: The MIRA paper cites multimodal AMIE as evidence that adding medical image analysis can improve conversational diagnosis.
- [src-react-2022](src-react-2022.md) (related) ReAct: Both concern language models that act step by step. ReAct lets a model alternate written reasoning with actions that fetch information; MIRA can call clinical tools at every turn of the conversation and has a separate tool for planning.
- [few-shot](../concepts/few-shot.md) (related) Few-shot learning: Some language models in this study are given a few examples together with their instructions. The examples show the desired form of the output, and models that serve as standardizers and evaluators are prompted with examples too.
- [prompting](../concepts/prompting.md) (related) Prompting: Written prompts tell the simulated patient to stick to the case details and to say when they do not know.
- [medical-agent-evaluation](../comparisons/medical-agent-evaluation.md) (treated-in) Medical agent evaluation: Sets this work beside others on the same question.
- [src-onpremise-medical-agents-2026](src-onpremise-medical-agents-2026.md) (led-to) On-premise medical AI agents: A later paper whose core contribution grew out of this one.

## Common confusions

- **MIRA versus AMIE.** "AMIE" names a research line of several systems, which the linked [DDx AMIE](src-amie-ddx-2025.md) page warns must not be conflated: the differential-diagnosis model of McDuff et al., the text-only conversational AMIE of Tu et al. (main ref. 1, no vault page) and [multimodal AMIE](src-amie-multimodal-2026.md). Supplementary Information 8 introduces the series under LLMs that "act as highly capable conversational diagnosticians", calls it "dialog-centric", with "AMIE's primary strength lying in differential diagnosis" (its ref. 10, McDuff et al., reports the differential-diagnosis result), while MIRA acts inside clinical systems by placing orders. The Discussion contrasts MIRA with "the most recent version of AMIE", which adds a literature lookup tool (ref. 19), and calls the two strategies "complementary strengths—evidence retrieval during dialogue and workflow automation inside the EHR" and "synergistic" (p. 9).
- **"Autonomous" here versus deployed.** Among prior work, the paper cites a deployed "non-autonomous safety-net assistant ... which provides suggestions to physicians" in primary care (ref. 16, p. 2). MIRA ran autonomously only in a sandboxed EHR, on retrospective MIMIC-IV cases and, for the admission experiment, on 80 constructed cases (pp. 8–9, 16); the authors expect early adoption to focus on "narrowly bounded, high-volume tasks ... under explicit physician review" (p. 10). The linked [Almanac Copilot](src-almanac-copilot-2024.md) page uses "autonomous" in a different sense, for a "Level 1" agent whose actions a clinician reviews and approves.
- **Accuracy on all cases versus head-to-head accuracy on the physician subset.** The 88.9% is scored against the recorded discharge diagnosis on all 574 cases; the 87.8% versus 78.1% comparison uses the 311-case subset that physicians also worked, with both arms scored by the same evaluator against the same MIMIC-IV discharge diagnosis (pp. 2, 4, 15). The physicians are a comparator, not a second reference. The authors warn that a single dataset "ground-truth" label "can misrepresent the diagnostic performance" (p. 3); in this page's reading, that caveat applies to both arms.
- **Procedure and guideline results are conditional on a correct diagnosis.** The MIRA-only procedure figures of Fig. 4a (124 of 124 laparoscopic appendectomies, 90.6% of cholecystectomies) show "only cases where the initial diagnosis was correct" (Fig. 4a caption, p. 7), and the main-text recalls of 100% and 81.2% follow in the same passage, which does not itself name the cases they cover (p. 6); the guideline-adherence results, and per the Methods the head-to-head procedure comparison, use cases that both MIRA and the physicians diagnosed correctly (pp. 15–16). Either way they describe management given a correct diagnosis, not end-to-end outcomes.
- **Patient agent versus physician agent.** The patient agent has no tools and only repeats the documented history; MIRA is the physician agent that uses the tools (pp. 12–13). Physicians and MIRA talked to the identical patient agent (p. 9).
- **"Information leak" versus "prior workup disclosure".** A leak reveals diagnostic conclusions the patient could not know at presentation; prior workup disclosure (for example earlier imaging or biopsies) is information the patient would know and was not counted as a leak (p. 2).
- **MIRA versus MIRA-v2.** MIRA is this paper's agent and its 574-case benchmark; "MIRA-v2" is not a term of this paper; the [on-premise agents](src-onpremise-medical-agents-2026.md) page uses it for the benchmark a later study adapted from MIRA (n = 551) and for the MIRA-v2 framework whose diagnostic tools that study uses.

## Glossary terms

- **EHR (electronic health record)**: the hospital software holding a patient's records and orders; here a sandboxed server populated from MIMIC-IV (p. 12).
- **FHIR (Fast Healthcare Interoperability Resources)**: an HL7 standard for exchanging health data; MIRA's "-Request" tool calls are FHIR requests and their results are FHIR observations (pp. 1, 12).
- **HPI (history of present illness)**: the narrative of the current complaint; the patient agent answers only from it (pp. 2, 12).
- **MIMIC-IV**: a credentialed-access, de-identified EHR database from Beth Israel Deaconess Medical Center; version 2.2 here (pp. 11, 17).
- **LOINC, ICD, ATC, NDC, RxNorm, SNOMED-CT**: the six coding systems the paper says MIRA complies with (p. 2); the Methods' list of systems FHIR requests are mapped to adds OMOP for laboratory tests (p. 12), and ICD codes the procedures (p. 11).
- **Token masking**: restricting the model's output tokens so that a tool argument can only be one of the predefined valid options (p. 13).
- **Tversky distance**: an asymmetric set distance; here overuse is weighted α = 2 and underuse β = 1 (p. 6; Extended Data Fig. 3).
- **CURB-65 / sPESI**: clinical scores for site-of-care decisions in pneumonia and pulmonary embolism, used to anchor the admission ground truth (p. 9).
- **Risk difference**: here the change in diagnostic accuracy between a bias condition and its paired baseline (p. 9).
- **Exact McNemar test**: a paired test on discordant pairs, used here for paired accuracy comparisons (MIRA against physicians, and each bias condition against its baseline), with Fisher's exact test when a discordant cell is empty; test-ordering and procedure distances were compared with Wilcoxon signed-rank tests (pp. 6, 16).

## Quotes

- "Here we show that MIRA (Medical Intelligence for Reasoning and Action), an autonomous artificial intelligence agent operating in a sandboxed EHR environment, can navigate a large clinical action space" (p. 1).
- "In simulations on real patient cases spanning multiple diagnoses, MIRA outperformed physicians in diagnostic accuracy and made guideline-concordant, medication-safe and appropriate admission decisions." (p. 1)
- "Further work is needed to establish generalization, safety and governance through prospective, real-world studies." (p. 1)
- "In this way, MIRA extends earlier work12 by adding an end-to-end emergency department workflow" (p. 9).
- "we emphasize that medical AI agents currently should not be designed to replace healthcare professionals21" (p. 10).

## Open Questions

- Would the results hold on another hospital's records, with real patients rather than a model reading a discharge-summary history? The authors call for prospective, real-world studies (pp. 1, 10).
- MIRA had a 20-turn cap and the physicians had none, while the physicians worked through a graphical interface rather than by tool calls (pp. 13–14). How much do these interface differences shape the comparison?
- The diagnosis evaluator was checked against one physician on 200 cases (96.5%) (p. 14). How sensitive are the accuracy figures to the evaluator, especially where labels differ in granularity?
- MIMIC-IV may be in the base model's training data, so the authors read the results as a possible upper bound (p. 9). How large is that effect?
