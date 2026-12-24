---
title: "Medical agent evaluation: simulated consultations, virtual records and stepwise diagnosis"
type: comparison
tags: [LLM, agent, health-bio, EHR, evaluation, benchmark, tool-use, reliability]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [schmidgall2026agentclinic, jiang2025medagentbench, liu2026agentbenchmark, ferber2026autonomousagents, zhang2026onpremiseagents, zakka2024almanaccopilot, nori2026sequentialdiagnosis]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
compares: [src-agentclinic-2026, src-medagentbench-2025, src-clinical-agent-benchmark-2026, src-autonomous-medical-agents-2026, src-onpremise-medical-agents-2026, src-almanac-copilot-2024, src-sequential-diagnosis-2026]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Medical agent evaluation: simulated consultations, virtual records and stepwise diagnosis

> **Status: `cross-verified`.** A `comparison` page synthesised from the seven source pages it `compares:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is *inherited* rather than freshly run (`cross_model_verified_by: provenance-chain`, carried from the seven cited pages; no independent-model pass is made on this page itself). Facts and numbers come from those pages. A sentence marked *this page's reading* is a grouping or comparison made here, not a statement of any paper. A sentence marked *general background* is standard knowledge that the cited pages use without defining it.

## In short

A medical *agent* is used here for a system built on a large language model (LLM) that takes several steps: it asks, looks up, orders or records before it finishes (*this page's reading*). A full test of it therefore needs more than a list of questions: it needs an environment that answers back (*this page's reading*).

The seven studies here build or use three kinds of environment (*this page's grouping*):

- **A simulated consultation.** The agent questions a simulated patient, requests tests and names a diagnosis. AgentClinic, Liu et al., MIRA and the on-premise agent study work this way. MIRA also places orders in a test copy of a hospital record system.
- **A records task.** The agent receives a clinician's request and works with an electronic health record (EHR). MedAgentBench and Almanac Copilot work this way, but Almanac Copilot's test scores only the agent's plan of function calls.
- **A stepwise diagnosis with a price.** The agent buys information one step at a time, and its estimated cost is scored together with its accuracy. SDBench works this way.

All seven are simulations or test systems. None of them measures what happens to patients in care. Their scores answer different questions, so they are not ranked here.

**Border with a neighbouring page.** [clinical-ai-diagnostic-evaluation](clinical-ai-diagnostic-evaluation.md) compares four other studies, in which language models are tested on diagnosis and other clinical reasoning against physicians or against other products. One of those four also uses simulated consultations, with human patient-actors. This page is about the test environments built for systems that act over several steps.

## 🎓 For the newcomer

- **Intuition.** An exam question hands over all the facts. A clinician has to find them. An agent test hides the facts and lets the system ask for them, so the score depends on two things: which information the system collected, and what it concluded (*this page's reading*). It also depends on the environment, because another program plays the patient or the record system.
- **What to know first.** [language-model](../concepts/language-model.md) explains the models inside these systems. [prompting](../concepts/prompting.md) explains how a model is steered by its input text. [ReAct](../sources/src-react-2022.md) describes a loop of reasoning, acting and reading the result. A *tool* is a function the model may call, such as "return this laboratory result". *FHIR* is a standard interface for exchanging health data.
- **Analogy (an analogy, not an identity).** The page on [MIRA](../sources/src-autonomous-medical-agents-2026.md) compares its test with a standardized-patient examination that is run as a diagnostic-accuracy study with an imperfect reference standard. Each examinee sees a scripted "patient", and the diagnosis is compared with the recorded one. The analogy fails because the "patient" is a model reading an old note, not a person, and because the cases are past records from one hospital.
- **Why it matters.** A reader of such a study can ask four questions: what the environment was, who played the patient, who scored the answer, and whether the same case was run more than once. The sections below take up these questions.

## The seven studies at a glance

**What is tested, and where**

| Study | System tested | Environment and cases | Who supplies the information | What the system can do |
|---|---|---|---|---|
| [AgentClinic](../sources/src-agentclinic-2026.md) (2026) | LLMs in the role of the doctor | Simulated consultations. The paper's Discussion counts 215 cases from US licensing-exam questions, 120 with images, 260 from specialties and 749 across seven languages. There are also cases from MIMIC-IV, a hospital record database | One LLM plays the patient, another returns test results | Ask questions, request tests or images, and use added tools in some experiments. Most experiments allow 20 turns |
| [Liu et al.](../sources/src-clinical-agent-benchmark-2026.md) (2026) | Two agent systems, OpenManus and Manus, against plain LLMs | AgentClinic (214, 200 and 120 cases in three subsets) and two sets of exam-style questions. Manus could only be tested on the question sets | In AgentClinic, GPT-4o-mini plays the patient and returns test results | Search the web, run code and edit text between dialogue turns |
| [MIRA](../sources/src-autonomous-medical-agents-2026.md) (2026) | One agent, run on GPT-4o, with o1-preview for its planning tool | 574 emergency-department cases from MIMIC-IV, eight diagnoses, in a test copy of an EHR | An LLM plays the patient, using only the recorded history. The test copy returns the recorded results | Use 11 tools to examine, order tests, prescribe, order procedures and admit |
| [On-premise agents](../sources/src-onpremise-medical-agents-2026.md) (2026) | One agent design run on open-weight LLMs (models that can be downloaded, *general background*) on local hardware, with GPT-5.2 as a cloud comparison | MIRA-v2 (551 cases) and CDM (2,400 cases), both from MIMIC-IV, and VivaBench (990 cases from published case reports) | An LLM plays the patient, limited to information about the case. Tools return examination and test results | Use diagnostic tools and submit one diagnosis, within 10 turns |
| [MedAgentBench](../sources/src-medagentbench-2025.md) (2025) | 12 LLMs in one simple agent | 300 tasks written by physicians, in a virtual EHR with 100 deidentified Stanford patients | The virtual EHR | Send read or write requests through nine FHIR functions, within eight rounds |
| [Almanac Copilot](../sources/src-almanac-copilot-2024.md) (2024 preprint) | One agent with a model of 33 billion parameters (a measure of its size, *general background*), against three other LLMs | EHR-QA: 300 synthetic questions based on MIMIC-IV histories | A test EHR (a "sandbox") and other tools | Choose, fill in and chain predefined functions. By design, a clinician approves every action |
| [SDBench](../sources/src-sequential-diagnosis-2026.md) (2026) | LLMs with and without DxO, a method in which one LLM plays five clinical roles | 304 published case conferences (CPC) and 325 emergency-department (ED) cases from MIMIC-IV-ED | The Gatekeeper, an LLM that holds the full record and invents a plausible answer when the record has none | Ask a question, request a named test or give a final diagnosis |

**What is scored, and by whom**

| Study | Main measures | Who or what scores | Physicians as comparison |
|---|---|---|---|
| AgentClinic | Diagnostic accuracy | An LLM moderator that knows the reference diagnosis | Three physicians |
| Liu et al. | Accuracy, tokens (computing effort, explained below), time, workflow complexity and hallucinations | Accuracy: match with the correct label. In AgentClinic, GPT-4o-mini has the moderator role. Hallucinations: manual review | None reported |
| MIRA | Diagnostic accuracy, choice of tests, procedures, guideline adherence and safety | For the diagnosis: an LLM evaluator, against the recorded discharge diagnosis | Four board-certified physicians, and a second group of six with mixed experience. Each group shared out 311 of the cases |
| On-premise agents | Diagnostic accuracy, and how well a signal separates right from wrong answers | An LLM judge on MIRA-v2 and VivaBench. A published text-matching procedure on CDM | None reported as test takers. Physicians reviewed 181 cases |
| MedAgentBench | Share of tasks done correctly at the first attempt | Reference answers and hand-written rules | None reported |
| Almanac Copilot | Up to three points per question: right functions, right parameters, valid script | Three authors are named as having carried out the evaluations. How they judged is not described | None reported |
| SDBench | Diagnostic accuracy and estimated cost | An LLM judge with a five-point rubric written by physicians. Scores of 4 or 5 count as correct | 21 and 19 physicians in two CPC groups. 16 of the CPC participants also did ED cases |

## What each environment shows

### AgentClinic: the score depends on the surroundings

AgentClinic gives the doctor model a short opening and hides the rest. The paper's results show that scores on static medical questions do not carry over straightforwardly to this setting. They also show how much the surroundings matter:

- **Number of turns.** In one analysis, accuracy was 25% with 10 turns, 52% with 20 and 43% with 30. The authors put the drop at 10 turns partly down to the doctor model giving no diagnosis at all, and the slight decrease at 30 turns likely to the growing input. The paper does not name the doctor model or the patient model for this analysis.
- **Who plays the patient.** On the cases built from licensing-exam questions, with GPT-4 as the doctor, accuracy was 52%, 48% and 46% when GPT-4, GPT-3.5 and Mixtral played the patient. The authors note that a model playing both sides may have an advantage.

Three physicians scored 54 ± 28.5 on the cases built from licensing-exam questions. The paper does not say what the ± stands for. The authors say that “these findings should not be interpreted as generalizable to the broader population of clinicians.”

### Liu et al.: does the agent framework add anything?

This study asks whether wrapping an LLM in an agent framework helps. Every OpenManus variant ran on the same LLM, Llama-4, so OpenManus against plain Llama-4 is the comparison closest to the framework's own effect (*this page's reading*). On the 214 AgentClinic cases from licensing-exam questions:

| System | Accuracy (95% CI) | Mean tokens per case |
|---|---|---|
| Llama-4 alone | 51.4% (44.7–58.1) | 14,576 |
| OpenManus, unmodified | 48.1% (41.5–54.8) | 92,954 |
| OpenManus with medical prompts and encouraged tool use | 60.3% (53.6–66.6) | 168,957 |

A *token* is a small piece of text, so the count is a measure of computing effort (*general background*). The gain of the last variant over Llama-4 was not statistically significant.

On MedAgentsBench, a set of hard multiple-choice questions, unmodified OpenManus scored 30.3% and Llama-4 alone 23.2%, a statistically significant improvement (p < 0.001). The difference from GPT-4.1 (28.8%) was not statistically significant (p = 0.871).

The study also reviewed the agents' reasoning by hand for *hallucinations*, here patient replies or test results that the agent assumed without having received them. They were counted before a filtering step. For the last variant, 36.0% of the 214 cases contained at least one that was classed as affecting the diagnosis. The class is wide: it holds every hallucination except those that the agent's words to the patient did not treat as an established fact. The paper found no statistically significant difference in diagnostic accuracy between cases with and without hallucinations. It does not say how many reviewers there were. The authors see “promising improvements in accuracy”, but conclude that such systems “currently remain insufficiently robust, efficient, and reliable for routine clinical deployment.”

### MIRA: a whole emergency case, next to physicians

MIRA works from the first complaint to the admission decision. It reached 88.9% diagnostic accuracy on all 574 cases. On the 311 cases that physicians also worked, with the same tools and the same simulated patient, it reached 87.8%. These cases were sampled so as to keep MIRA's own ratio of right to wrong diagnoses. The four board-certified physicians reached 78.1% and the group of six 71.1%. The agent had a limit of 20 turns and the physicians had none.

Four limits belong to these numbers. The cases were selected: an admission was kept only if its main discharge diagnosis had a corresponding emergency-department diagnosis. Patients admitted under a completely different first diagnosis are therefore not represented. The cases come from one hospital. The recorded discharge diagnosis serves as the reference for both sides, and the authors warn that such a label can misrepresent performance. The authors think it unlikely that MIMIC-IV was in the training data of the model, but cannot rule it out. They therefore say that the performance could be cautiously read as a possible upper bound.

### On-premise agents: when can one answer be trusted?

This study adapts MIRA's design and asks a different question: can a hospital tell, case by case, whether to trust the agent? It runs each case five times and measures how similar the five diagnoses are. This *consistency*, a score from 0 to 1, needs no knowledge of the right answer.

On MIRA-v2, with the model GLM-4.5-Air, consistency separated right from wrong diagnoses with an AUC of 0.860. An AUC of 0.5 means chance and 1.0 means perfect ranking (*general background*). With a consistency threshold of 0.90, the agent would keep 272 of 551 cases (49.4%), and 98.9% of those diagnoses were correct. The other 279 cases would go to a clinician. This group held 49 of the 52 errors, but in 230 of the 279 cases the diagnosis was correct.

On VivaBench, with the model Qwen-3.5, the AUC was 0.719. The best accuracy among kept cases, over the thresholds tried, was 89.9%, with 32.0% of the cases kept.

The authors call the threshold analyses descriptive. MIRA-v2 and CDM both come from one institution, and all evaluations were retrospective simulations. The authors also say that the threshold has to be set again for each deployment, and that running each case five times uses about five times the tokens of a single run. In their words, “Selective autonomy, therefore, does not remove uncertainty but redistributes it.”

### MedAgentBench: can it do the record work?

MedAgentBench has no simulated patient. A task may be to look up a laboratory value or to order a drug. Half of the 300 tasks only read the record, and the other half have to write to it. Each task gets one attempt, because in health care “even a single incorrect action or response can have significant consequences”.

The best model overall, Claude 3.5 Sonnet v2, completed 69.67% of all tasks: 85.33% of the reading tasks and 54.00% of the writing tasks. Gemini 1.5 Pro was best on the writing tasks, with 71.33%. The orders were checked by rules. They were apparently not written to the virtual record, although the paper does not say so directly. The paper reports no confidence intervals, and all patient profiles come from one hospital.

### Almanac Copilot: is the plan of calls right?

EHR-QA scores the plan, not its result. An answer earns points in sequence for the right functions, the right parameters and a script that would run. A later point is not given if an earlier step is wrong. Almanac Copilot earned all three points on 74% of the 300 questions, with a mean score of 2.45 out of 3 (95% CI 2.34–2.56). GPT-4 had a mean of 2.39 (2.28–2.49). The paper reports no statistical test between the models. It also does not report whether running a full-score plan would return the clinically correct value. The authors say that “EHR-QA fails to capture the diversity and distribution of real-world clinical queries”.

### SDBench: accuracy and cost together

SDBench starts each case with a short description. The system then decides what to ask, which tests to request and when to stop. Each test and each physician visit has an estimated price. On the subset of cases that the physicians also worked (for CPC, a set of 56 cases), with GPT-5 as the model:

| Cases | Who | Accuracy | Mean estimated cost |
|---|---|---|---|
| CPC | Physicians with reference works | 36.1% | $4,725 |
| CPC | DxO without a budget | 82.1% | $4,331 |
| ED | Physicians with reference works | 46.8% | $3,400 |
| ED | DxO without a budget | 73.2% | $5,321 |

So DxO without a budget was more accurate in both sets, but on the ED cases it also cost more. The gap to the physicians is probably not all due to DxO (*this page's reading*). On all cases, GPT-5 alone reached 78.9% (CPC) and 76.6% (ED), and with DxO without a budget 83.2% and 80.3%. The physicians were generalists, worked through a text chat and could not use generative AI. The costs are estimates from a price table, not payments. The cases exclude healthy or benign encounters, so the accuracy says nothing about false alarms (*this page's reading*). The authors write: “SDBench measures diagnostic reasoning under idealized information conditions rather than bedside performance or patient outcomes.”

## Who checks the simulator and the scorer?

In four of the studies a language model plays the patient, and in SDBench a language model gives out the information. A language model also judges the diagnosis in AgentClinic, which Liu et al. use too, in MIRA and in SDBench, and on two of the three on-premise benchmarks. Each of these is a measuring instrument that needs a check of its own (*this page's reading*).

| Instrument | Check that was reported |
|---|---|
| AgentClinic's dialogues | Three physicians rated 20 dialogues. The simulated patient scored 6.7 on a scale from 1 to 10 |
| AgentClinic's moderator | The authors did not test how the results change with another moderator model or prompt |
| MIRA's patient | Over 622 question-and-answer pairs, the answers to original and rephrased questions agreed in content in 99.4%, by human assessment. No early leak of the diagnosis was seen (0 of 933). In 31 of 933 the patient mentioned earlier work-up, which was not counted as a leak |
| MIRA's diagnosis evaluator | It agreed with a blinded physician in 96.5% of 200 cases |
| The on-premise study's judge | It agreed with physician consensus in 92.3% of 181 MIRA-v2 cases. Agreement was lowest for pneumonia |
| SDBench's Gatekeeper | Physicians reviewed 508 responses from CPC cases. They flagged eight as potentially problematic and found that none gave away the diagnosis. No such review is reported for the ED cases |
| SDBench's judge | On CPC cases, agreement with physicians (Cohen's κ, which measures agreement beyond chance, *general background*) was 0.70 for 56 model diagnoses and 0.87 for 56 physician diagnoses |

In SDBench, invention is part of the design. When GPT-5 with DxO (no budget) was tested, 62.5% of the Gatekeeper's answers in CPC cases and 80.3% in ED cases were invented, because the record did not contain what was asked. The authors argue against the concern that this inflated their main results, and add that their checks “do not prove that synthetic findings are risk-free”.

## One run or several?

The on-premise paper recalls that an LLM can give different outputs for the same input under common settings. Whether a score comes from one run or several therefore matters (*this page's reading*).

- **MedAgentBench** allows one attempt per task and names the reliability of repeated action tasks as future work.
- **MIRA** ran each analysis once unless otherwise stated. Its summary statistics describe variation between the units evaluated, not between repeated runs.
- **The on-premise study** makes repetition its main tool. It uses disagreement between runs as a warning sign.

"Reliable" can thus mean two different things: right in a high share of cases that are each tried once, and stable when the same case is repeated (*this page's reading*). A stable agent can still be wrong. In the on-premise study, three errors remained among the 272 cases that passed the threshold.

## Why the scores cannot be put in one ranking

- **The outcome differs.** A correct diagnosis, a completed record task and a valid plan of function calls are different things.
- **The cases differ.** SDBench's CPC cases may overrepresent difficult presentations. MIRA's cases have one of eight diagnoses.
- **The information differs.** MIRA's patient is instructed to say that it does not know when something is not in the history. SDBench's Gatekeeper invents a plausible answer.
- **The versions differ.** AgentClinic's own paper counts 215 cases from licensing-exam questions, and Liu et al. used 214. In the first paper's main comparison GPT-4 played the patient, and in the second GPT-4o-mini did.

## Common confusions

- **MedAgentBench and MedAgentsBench.** The first is the virtual EHR described here. The second, with an "s", is a set of hard multiple-choice questions that Liu et al. used.
- **The agent and its language model.** OpenManus and DxO are ways of organising a model's work, not models. A score belongs to the combination.
- **The benchmark and the system.** SDBench and EHR-QA are tests. DxO and Almanac Copilot are systems. MIRA is an agent, and its paper's set of 574 cases goes by the same name. MIRA-v2 is a benchmark that a later study adapted from it.
- **"Autonomous".** MIRA acted alone, but only in a test copy of a record system. Almanac Copilot's title speaks of "autonomous" navigation, yet at the level its authors give it “the clinician reviews and approves all actions”.
- **Ordering a test and doing a test.** In AgentClinic a requested test returns a simulated answer. No procedure is carried out.

## Connections

- [src-agentclinic-2026](../sources/src-agentclinic-2026.md) (grounded-in) AgentClinic: The paper is the source for the simulated consultation: the tested model plays the doctor and talks with a simulated patient. How well a model answers fixed exam questions says only little about its success there.
- [src-almanac-copilot-2024](../sources/src-almanac-copilot-2024.md) (grounded-in) Almanac Copilot: The paper is the source for a test that scores how an agent plans its work in a patient record: it earns points for choosing the right functions, filling them in correctly and joining them into a script that could run.
- [src-autonomous-medical-agents-2026](../sources/src-autonomous-medical-agents-2026.md) (grounded-in) Towards autonomous medical AI agents: The paper evaluates an agent in a simulated health-record system, where it questions a simulated patient, orders tests, proposes possible diagnoses and plans treatment. Its performance is compared with that of physicians.
- [src-clinical-agent-benchmark-2026](../sources/src-clinical-agent-benchmark-2026.md) (grounded-in) Benchmark of agent systems for clinical decisions: The paper is the source for the question whether software that lets a language model plan and use tools adds anything. In medical tests the gain in accuracy was modest, while the computing effort rose substantially.
- [src-medagentbench-2025](../sources/src-medagentbench-2025.md) (grounded-in) MedAgentBench: The paper is the source for tasks in a virtual patient record: the agent has to look up information or order a test, for example. It gets one attempt at each task, and the result is checked against reference answers or by rules.
- [src-onpremise-medical-agents-2026](../sources/src-onpremise-medical-agents-2026.md) (grounded-in) On-premise medical AI agents: The paper is the source for the question when a single answer can be trusted: the agent works on each case several times, and how far the diagnoses agree was the best of the tested signs that they are correct.
- [src-sequential-diagnosis-2026](../sources/src-sequential-diagnosis-2026.md) (grounded-in) Sequential diagnosis with language models: The paper is the source for a stepwise diagnosis with a price: the system decides at each step what to ask, which test to order or when to stop. Accuracy and the estimated cost of the tests are judged together.
- [tool-use](../concepts/tool-use.md) (treats) Tool use: The use of tools is one of the lines of the comparison: the systems differ in what they may call, from asking for a test result to placing an order, and some tests score the calls themselves.
- [clinical-ai-diagnostic-evaluation](clinical-ai-diagnostic-evaluation.md) (related) Clinical-AI diagnostic evaluation: Both comparisons examine how to assess clinical AI. Agent benchmarks can score actions across a simulated case, while diagnostic evaluations also use reader studies and curated cases to measure diagnostic performance.

## What the cited pages do not answer

- Whether a good score in any of these environments predicts safe or useful behaviour in care. The MIRA and on-premise papers call for prospective studies, and Liu et al. for prospective validation.
- How the same agent would score in several of these environments. None of the seven studies tests one agent in both a simulated consultation and MedAgentBench or EHR-QA.
- How large the effect of the simulated patient is on each ranking of systems.
- Whether clinicians who work with such an agent do better than clinicians without it. None of the physician comparisons above tests that.
