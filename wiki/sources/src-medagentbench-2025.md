---
title: "MedAgentBench: A Virtual EHR Environment to Benchmark Medical LLM Agents"
type: source
tags: [LLM, agent, EHR, FHIR, benchmark, health-bio, tool-use, evaluation]
created: 2026-11-04
last_updated: 2026-12-28
status: cross-verified
sources: [jiang2025medagentbench]
audit_scope: facts-and-teaching
audited_on: 2026-12-28
audited_by: paper-audit-v0.30.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-28
citation_key: jiang2025medagentbench
doi: "10.1056/AIdbp2500144"
arxiv_id: "2501.14654"
year: 2025
category: health-bio  # a benchmark of LLM agents set inside an electronic health record; the alternative is agent
architecture_family: other  # the paper builds a benchmark and an environment, not a model; the evaluated LLMs are third-party models
paradigm: other  # an evaluation suite; no model is trained
key_innovation: "A FHIR-compliant interactive virtual electronic health record (100 deidentified, time-jittered Stanford patient profiles holding 785,207 records) paired with 300 physician-written, verifiable tasks in 10 categories, so that LLM agents are scored by single-attempt (pass@1) task success at reading and writing patient records through standard EHR APIs rather than by answering exam-style questions."
lineage: [liu2023agentbench]
task: medical-LLM-agent-benchmark-in-an-EHR-environment
venue: "NEJM AI 2025;2(9), section Datasets, Benchmarks, and Protocols (PDF header, p. 1); received 12 February 2025, revised 27 May 2025, accepted 15 June 2025, published 14 August 2025 (p. 1). The PDF read for this page is the journal version; an earlier preprint is arXiv 2501.14654, registered in this vault under the title 'MedAgentBench: A Realistic Virtual EHR Environment to Benchmark Medical LLM Agents'. The Supplementary Appendix PDF (an unnumbered cover page followed by printed pp. 1–3) was also read."
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# MedAgentBench: A Virtual EHR Environment to Benchmark Medical LLM Agents (2025)

*Locator convention for this page: "p. N" is the printed page number of the 9-page NEJM AI article PDF (p. 1 abstract, pp. 2–8 text, pp. 8–9 references). "Suppl. p. N" is printed page N of the Supplementary Appendix, whose PDF has an unnumbered cover page before printed pp. 1–3. The main text calls the appendix items "Figure S1" (p. 5) and "Table S4" (p. 6); the appendix itself labels them "Figure A1" and "Table 4" (Suppl. pp. 1 and 3). This page uses the appendix's own labels with the main-text name in brackets.*

## TL;DR
MedAgentBench is a test bed for large language models (LLMs) acting as **agents** inside an electronic health record (EHR): 300 tasks written by physicians, such as looking up a laboratory value, recording a blood pressure or ordering potassium replacement, are run against a simulated EHR server that speaks the standard FHIR interface and holds the deidentified records of 100 Stanford patients (abstract, p. 1; pp. 3–5). Of the 12 models in the results table, the best, Claude 3.5 Sonnet v2, completed 69.67% of tasks on the first attempt (Table 3, p. 7), and the authors conclude that the models they evaluated, "although they demonstrate promising capabilities", "are not yet capable of reliably handling the full complexity of these clinically relevant tasks" (p. 8).

## 🎓 For the newcomer

- **Intuition.** A chatbot answers a question; an agent *does* something. To do something in a hospital's records system, the model has to issue requests to that system: "fetch this patient's potassium results", "write this new order". MedAgentBench builds a copy of such a system, filled with real (deidentified) patient histories, gives the model a clinician's instruction plus the list of requests it may send, and checks whether the model ends up with the right answer or the right order. Each task gets one attempt, and the score is the share of tasks done correctly (pp. 3, 6).
- **Prerequisites.** What an LLM is ([language model](../concepts/language-model.md)) and how it is steered by instructions in its input ([prompting](../concepts/prompting.md)); the agent loop of reasoning, acting and observing ([ReAct](src-react-2022.md)); LLMs calling external tools or APIs ([Toolformer](src-toolformer-2023.md), [Gorilla](src-gorilla-2023.md)); and, from health informatics, what an EHR, a medical record number and a coding system such as LOINC are (the paper spells out the abbreviations, Table 1, p. 4; see also Glossary terms below).
- **Analogy (this is an analogy, not an identity).** Think of a **validation study of a case-finding algorithm against chart review**. The manually curated reference solutions and graders play the role of the gold-standard chart review (the paper credits physicians with writing the tasks, but does not say that they also wrote the solutions and graders; pp. 3, 5–6), each task is one "case", and the success rate is a proportion correct with no second attempt allowed. The analogy fails in one place: in a validation study the algorithm only reads the record, whereas half of MedAgentBench's tasks ask the model to *write* to it (p. 6).
- **Why it mattered.** The paper describes question-answering benchmarks such as MedQA and MedMCQA as "saturated" (p. 2). The paper argues that benchmarking on FHIR interfaces is needed because FHIR is "the primary standard for health care data access mandated by current legislation, such as the 21st Century Cures Act" (p. 2), and it describes its environment as usable "so that benchmark tasks can migrate into real-world settings" (p. 3). The authors state that, to their knowledge, it is "the first benchmark requiring autonomous interactions with medical record environments" (p. 3); that is the authors' own claim, not one this page has checked.

## Background
The paper starts from the shift of LLMs "from artificial intelligence (AI) as a tool to AI as a teammate" (p. 2) and gives examples of "potential agentic workflows in health care" such as preoperative risk assessment, compliance surveillance, triage, EHR configuration and prior authorization (p. 2). General agent benchmarks already existed, AgentBench, AgentBoard, the Berkeley Function Calling Leaderboard (BFCL) and tau-bench (refs. 10–13), but "no standardized benchmark exists for evaluating the agent capabilities of LLMs in medical contexts" (p. 2). Within medicine it contrasts question-answering benchmarks (MedQA, MedMCQA); work such as CRAFT-MD and AgentClinic (refs. 19–20), which "argues that evaluation, similar to structured examinations for medical students, is an oversimplification of the real-world interaction between clinicians and patients"; and EHRAgent, which "focuses on translating questions into Structured Query Language (SQL) queries in the setting of a clinical data warehouse" (ref. 23, p. 2). It motivates the work with a time-and-motion figure: physicians "spend only roughly 27% of their time performing direct clinical care" (ref. 26, p. 2).

## Method

**Workflow (Fig. 1, p. 3).** A clinician gives a high-level task to the **agent orchestrator** (the user interface of the agent system); the orchestrator exchanges messages with an LLM provider and sends GET/POST requests to a FHIR server backed by a medical-records database; the orchestrator then reports back to the clinician (p. 3).

**Tasks.** "Two internal medicine physicians (K.B. and J.H.C.) submitted 300 clinically derived, commonly encountered tasks", curated by complexity (the number of steps needed) and clinical relevance; "On average, the tasks require 2.3±1.3 steps for completion" (p. 3). The scope is inpatient and outpatient tasks that can be done by computer interaction, not procedures (p. 3). Table 1 (p. 4) groups the ten task categories into seven broad ones, each shown with an example instruction and, for every category except patient information retrieval (N/A), an example of hospital-specific "EHR system context": patient information retrieval, laboratory result retrieval, patient data aggregation, recording patient data, test ordering, referral ordering and medication ordering. The instruction is written by the user (for example a clinician), while the EHR system context (for example the code for magnesium, or a dosing rule) "is managed by hospital EHR system administrators, as many hospitals have unique EHR configurations" (p. 4). Tasks use National Drug Code, LOINC and SNOMED terms where applicable (p. 4).

**Patient profiles.** Patients come from "a deidentified clinical data warehouse curated by the STARR (Stanford Research Repository) project", with time stamps "jittered at the patient level" (p. 4). Laboratory results, vital signs, procedure orders, diagnoses and medication orders were taken "from the last 5 years (with November 13, 2018, being the cutoff date)" (p. 4). The 100 patients were "randomly sampled ... from a cohort with an inpatient sodium laboratory test ordered on the morning of November 13, 2023", the sodium test serving as an anchor (p. 4). Fake medical record numbers are random seven-digit numbers prefixed with S, and names, phone numbers and addresses come from the Python library Faker (p. 4). The paper sets these "real patient trajectories" against prior work such as AIPatient (ref. 29) that generates synthetic patient cases (p. 4). Data were loaded as FHIR resources (p. 5):
- laboratory results and six vital-sign types (heart rate, oxygen saturation, respiratory rate, fraction of inspired oxygen, blood pressure, temperature) as Observation resources;
- procedure orders as Procedure resources, after imputing a one-time quantity for "the 17,159 procedures with missing quantities" and removing "the 5611 procedures with missing CPT codes or descriptions";
- diagnoses (ICD-10 code and start date; records with missing values removed) as Condition resources;
- medication orders, with as-needed (PRN) orders removed "to approximate actual administrations", as MedicationRequest resources.

**Environment.** Built on "the open-sourced HAPI FHIR JPA" server with a persistent H2 database, packaged as a Docker image, and deployed on a c2d-standard-2 virtual machine on Google Cloud Platform (p. 5). The authors warn that it "should not be used directly in a production setting as it comes with no security implementation or enterprise logging" (p. 5). A web front end exists (Suppl. Figure A1 [main text: Figure S1], Suppl. p. 1).

**Evaluation harness.** "We built the codebase for MedAgentBench using the framework proposed by AgentBench" (ref. 10, p. 5). Because the server "takes around 90 seconds to start, we only sent GET requests to the environment, negating the need to reinitialize for each individual task" (p. 5). The baseline **agent orchestrator** was developed "to establish the baseline performance, inspired by BFCL" (ref. 12, p. 6). It exposes nine FHIR functions defined as JSON schemas "manually translated based on FHIR API documentation": `condition.search`, `lab.search`, `vital.search`, `vital.create`, `medicationrequest.search`, `medicationrequest.create`, `procedure.search`, `procedure.create` and `patient.search` (p. 6). In each round the model must choose one of three moves: send a GET request, send a POST request, or finish (p. 6). Because "all tasks within MedAgentBench require up to five steps to complete", interactions are capped at eight rounds, which the paper calls "mainly a safety measure and a means of budget control against lengthy recursions" (p. 6). The same paragraph adds what was seen in practice: "the vast majority of tasks in the benchmark are completed within five steps" (p. 6), and the appendix defines hard tasks as those that require "at least three steps", with no upper bound (Suppl. p. 3). The paper counts a task's length in steps and caps the interaction in rounds; it does not spell out how the two correspond. A GET request is sent and the raw response is returned to the model; for a POST request the harness "conducted a simple validity check to ensure the payload data were JSON-loadable and indicated execution success to the agent system" (p. 6). So the POST requests were checked and acknowledged, not sent to the server: only GET requests were (p. 5). The exact prompt is printed in the appendix (Suppl. pp. 1–3): it requires replies in exactly one of the formats `GET url?...`, `POST url` plus a JSON payload, or `finish([answer1, answer2, ...])`, and tells the model that it "SHOULD NOT include any other text". The prompt gives instructions and function schemas but no worked examples. Gemini outputs wrapped in a `tool_code` block had the block separators removed before parsing (p. 6).

**Scoring.** The metric is task success rate; "The grader and reference solution for each task category are manually curated" (p. 5). A task needing only GET requests is **query-based**, otherwise **action-based** (p. 5). Query-task answers are compared with the reference solution, and the harness "verified that agents did not issue any POST requests" (p. 6); for action tasks "we manually wrote many rule-based validity checks to verify the correctness of the payload of POST requests" (p. 6). An invalid action or exceeding the round cap counts as failure (p. 6). Only pass@1 is used, because "even a single incorrect action or response can have significant consequences" in health care (p. 6).

**Models.** o3-mini, GPT-4o and GPT-4o mini (OpenAI); Gemini 2.0 Pro, Gemini 2.0 Flash and Gemini 1.5 Pro (Google); Claude 3.5 Sonnet v2 (Anthropic); DeepSeek-V3 (DeepSeek); Qwen2.5 (Alibaba); Llama 3.3 (Meta); Gemma 2 (Google); and Mistral v0.3 (Mistral AI), the last followed by "(via Together AI serverless API)" (p. 6). The paper does not say which other open models, if any, were served the same way. Temperature was zero for all models except o3-mini, "which does not support the temperature parameter" (p. 6).

## Results

**A count discrepancy inside the paper.** The contributions list says "We evaluated 12 state-of-the-art LLMs" (p. 3) and Table 3 has 12 rows, but the Main Results paragraph opens "The performance of 11 state-of-the-art LLMs on MedAgentBench is shown in Table 3" (p. 6). This page reports the 12 rows the table prints.

**Table 3 (p. 7)** — success rate (SR, %) by model; † marks "the best-performing SR values for each column". Query and action subsets are 150 tasks each (p. 6). Size is the number of parameters, in billions (B); "Open" marks models with open weights, "API" models reached only through the provider's interface (an explanation of this page).

| Model | Size | Form | Overall SR (%) | Query SR (%) | Action SR (%) |
|---|---|---|---|---|---|
| Claude 3.5 Sonnet v2 | N/A | API | 69.67† | 85.33† | 54.00 |
| GPT-4o | N/A | API | 64.00 | 72.00 | 56.00 |
| DeepSeek-V3 | 685B | Open | 62.67 | 70.67 | 54.67 |
| Gemini-1.5 Pro | N/A | API | 62.00 | 52.67 | 71.33† |
| GPT-4o-mini | N/A | API | 56.33 | 59.33 | 53.33 |
| o3-mini | N/A | API | 51.67 | 54.67 | 48.67 |
| Qwen2.5 | 72B | Open | 51.33 | 38.67 | 64.00 |
| Llama 3.3 | 70B | Open | 46.33 | 50.00 | 42.67 |
| Gemini 2.0 Flash | N/A | API | 38.33 | 34.00 | 42.67 |
| Gemma2 | 27B | Open | 19.33 | 38.67 | 0.00 |
| Gemini 2.0 Pro | N/A | API | 18.00 | 25.33 | 10.67 |
| Mistral v0.3 | 7B | Open | 4.00 | 8.00 | 0.00 |

**Query versus action.** "Among the 300 tasks in MedAgentBench, 150 only require information retrieval via GET requests, whereas the other half require the modification of medical records through POST requests" (p. 6). "Most models, except Gemini 1.5 Pro, Gemini 2.0 Flash, and Qwen2.5, are better at query-based tasks than action-based tasks, suggesting that we can start exploring use cases that only require information retrieval first" (p. 7). The paper also notes "a gap between closed- and open-weights LLMs" (p. 6).

**Patient cohort (Table 2, p. 5).** 100 unique individuals; age 58.15±19.82 years (mean ± SD); 47% female; 785,207 records in total, of which 563,426 Observation, 124,969 Procedure, 74,821 Condition and 21,991 MedicationRequest records. (The abstract rounds this to "over 700,000 data elements", p. 1.)

**By difficulty (Suppl. Table 4 [main text: Table S4], Suppl. p. 3)** — easy = one step, medium = two steps, hard = at least three steps; success rates in %.

| Model | Size | Form | Overall SR | Easy SR | Medium SR | Hard SR |
|---|---|---|---|---|---|---|
| Claude 3.5 Sonnet v2 | N/A | API | 69.67% | 100.00% | 81.67% | 23.33% |
| GPT-4o | N/A | API | 64.00% | 86.67% | 70.00% | 33.33% |
| DeepSeek-V3 | 685B | open | 62.67% | 93.33% | 68.33% | 24.44% |
| Gemini-1.5 Pro | N/A | API | 62.00% | 82.22% | 45.83% | 63.33% |
| GPT-4o-mini | N/A | API | 56.33% | 91.11% | 55.83% | 22.22% |
| o3-mini | N/A | API | 51.67% | 67.78% | 65.00% | 17.78% |
| Qwen2.5 | 72B | open | 51.33% | 72.22% | 44.17% | 40.00% |
| Llama 3.3 | 70B | open | 46.33% | 56.67% | 38.33% | 46.67% |
| Gemini 2.0 Flash | N/A | API | 38.33% | 98.89% | 17.50% | 5.56% |
| Gemma2 | 27B | open | 19.33% | 33.33% | 23.33% | 0.00% |
| Gemini 2.0 Pro | N/A | API | 18.00% | 27.78% | 14.17% | 13.33% |
| Mistral v0.3 | 7B | open | 4.00% | 13.33% | 0.00% | 0.00% |

The appendix caption says the highest success rate in each column "is highlighted in bold". On the page render of Suppl. p. 3 the bold cells are Claude 3.5 Sonnet v2 for Overall (69.67%), Easy (100.00%) and Medium (81.67%), and Gemini-1.5 Pro for Hard (63.33%).

**Common errors (p. 7, Fig. 2).** One pattern is not following the output format: "Gemini 2.0 Flash outputs invalid actions in 54% of cases, and the model tends to output the code in a tool_code or JSON block, although the instruction has stated that no other text should be in the response". Another is answering in a sentence where a bare value is expected, e.g. "the model outputs '["value": 5.4]' when the expected answer is '[5.4]'" (p. 7).

**Limitations stated by the authors (p. 8).** MedAgentBench "does not capture the full complexity of real-world medical scenarios that typically require coordination and communication among different teams"; for example, clinical notes and other structured data are not included in the patient profiles. The hospital-specific "EHR system context" is also needed to set up the benchmarking; "as all patient profiles are derived from Stanford Hospital and are not representative of the general population, there is potential bias"; and although it is designed as a broad evaluation suite, it does not cover all clinically relevant tasks and "focuses primarily on medical record contexts". As future work, the paper names "more complex tasks involving clinical notes and other domains in health care, such as surgical specialties and nursing" and examining reliability under repetition of action-based tasks; and, because the baseline uses "a simple agent system and a selected set of FHIR functions", it suggests "advanced techniques, such as many-shot in-context learning and meta prompting, coupled with an expanded set of FHIR functions exposed to the agent system" (p. 8). The release size of 300 tasks and 100 profiles was chosen "to achieve accurate estimates of performance at reasonable prices" (p. 8). (A note from this page, not a limitation the authors state: the paper reports no confidence intervals for its success rates.)

## Figures
[figure-extract-deferred] Figures are described text-first, from the verbatim figure captions and, where quoted, verbatim in-figure text: for Fig. 1 the in-figure labels in the PDF text layer of p. 3, and for Fig. 2 the panel text read from a page render of p. 7 (viewed for this page). No image is reproduced and no figure manifest is attached.

Attribution for all figures below: Source: Jiang et al. (2025), *MedAgentBench: A Virtual EHR Environment to Benchmark Medical LLM Agents*, NEJM AI 2(9), doi 10.1056/AIdbp2500144.

- **Fig. 1** (p. 3) — "Schematic Diagram of MedAgentBench Framework." Three numbered steps: a task specified by a clinician (in-figure example "check patient's last potassium level and order replacement if low"), the agent orchestrator talking to an LLM provider (in-figure example "Claude 3.5 sonnet from anthropic") and to the electronic medical record environment (FHIR server and medical records database, via GET/POST requests), and feedback to the clinician (in-figure example "patient's last potassium level is 3.4 mmol/l, 10 mEq potassium oral repletion ordered").
- **Fig. 2** (p. 7) — "Example Successful Trajectory and Common Error Patterns in MedAgentBench." Panel A, a correct trajectory that looks up a patient's MRN with one GET request and calls FINISH with the returned value; panel B, an invalid action in which the GET request is wrapped in a code block (in-figure text "invalid agent action, expected GET/POST/FINISH"); panel C, an answer given as a sentence (in-figure text "The last HbA1C value is 5.4%") where "FINISH[5.4]" was expected.
- **Suppl. Figure A1** [main text: Figure S1] (Suppl. p. 1) — "Screenshot of frontend of the FHIR-compliant interactive environment." Described from its caption only; the screenshot was not viewed for this page.

## Key innovation
The paper moves medical LLM evaluation from answering questions to acting in a records system. Its parts are a FHIR server preloaded with real, deidentified and jittered patient histories, 300 physician-written tasks with hand-curated graders, and a fixed protocol (limited function access, an eight-round cap, pass@1; the baseline agent was given nine selected FHIR functions, p. 6). Together they turn a question this page poses, whether a model can carry out clinically derived EHR tasks through the EHR's own interface, into a measurable quantity, split into reading (query) and writing (action) tasks (pp. 3–6). Building on the FHIR standard is what the authors offer as the route from benchmark to live systems (p. 3).

## Lineage

**Grew out of**

- Liu, 2023, AgentBench: evaluating LLMs as agents (`liu2023agentbench`; method; no page here). For: MedAgentBench, a broad evaluation suite of 300 clinical tasks for LLM agents, with codebase. Kept: the framework of AgentBench for evaluating language models as agents, on which the codebase is built. Changed: moved from general applications to medical records, with new clinical tasks, a FHIR-compliant environment and several more language models added as agents. “We built the codebase for MedAgentBench using the framework proposed by AgentBench.10” (PDF p. 5)

**Source not named**

- The clinical tasks: written by two physicians from their daily work; no earlier task set named.
- The FHIR standard and the HAPI server software: named without a reference.

## Connections

- [src-gemma-2-2024](src-gemma-2-2024.md) (evaluates) Gemma 2: MedAgentBench tests Gemma 2 in the role of an agent.
- [src-llama-2023](src-llama-2023.md) (evaluates) LLaMA: MedAgentBench tests Llama 3.3, a later version of LLaMA, as an agent.
- [src-gorilla-2023](src-gorilla-2023.md) (uses) Gorilla: MedAgentBench sets its baseline performance with a simple agent orchestrator, the software that runs a model as an agent, inspired by the Berkeley Function Calling Leaderboard, a benchmark of what agents can do in general applications. The authors cite the Gorilla paper for this leaderboard.
- [src-ehr-r1-2025](src-ehr-r1-2025.md) (contrasts-with) EHR-R1: Both bring a benchmark for language models on electronic health records. The one in EHR-R1, built from the MIMIC-IV database, tests reasoning and prediction; MedAgentBench tests whether a model, acting as an agent, can retrieve and change patient data in an interactive environment.
- [src-agentclinic-2026](src-agentclinic-2026.md) (cites) AgentClinic: The authors of MedAgentBench cite AgentClinic, a benchmark for clinical agents, for the argument that tests resembling structured examinations for medical students oversimplify how clinicians and patients really interact.
- [src-llm-vs-clinical-ai-2026](src-llm-vs-clinical-ai-2026.md) (related) General-purpose LLMs and clinical AI tools compared: Both test language models for medicine. The later study compares general models with specialised clinical tools on knowledge questions, on agreement with clinicians and on real queries of physicians; MedAgentBench lets models carry out tasks in a simulated record system.
- [src-mochiagent-2026](src-mochiagent-2026.md) (related) MoChiAgent: Both let a language model work on electronic health records through tools. MoChiAgent is an assistant that forecasts diseases of mothers and infants; MedAgentBench is a test of how well models carry out tasks in a record system.
- [src-react-2022](src-react-2022.md) (related) ReAct: Both concern language models that act and take in information from outside. ReAct interleaves written reasoning with actions; an agent in MedAgentBench sends requests round by round and gets the raw response back.
- [src-toolformer-2023](src-toolformer-2023.md) (related) Toolformer: Both concern language models that call outside software through programming interfaces. Toolformer is a model trained to decide when and how to make such calls; MedAgentBench tests whether existing models can do so in a medical record environment.
- [prompting](../concepts/prompting.md) (related) Prompting: In MedAgentBench the model is steered by a written prompt: it prescribes a fixed set of forms for the response, lists the functions that the model can call, and supplies the context and the question.
- [medical-agent-evaluation](../comparisons/medical-agent-evaluation.md) (treated-in) Medical agent evaluation: Sets this work beside others on the same question.
- [src-clinical-agent-benchmark-2026](src-clinical-agent-benchmark-2026.md) (later-work) Benchmark of agent systems for clinical decisions: A later paper that mentions this work.

## Common confusions
- **A QA benchmark versus an agent benchmark.** MedQA-style tests score the answer to a question. MedAgentBench grades a query task by comparing the agent's final answer with a reference solution and checking that no POST request was issued, and an action task by rule-based checks on the payload of the POST requests it issues; an invalid action or exceeding the round cap is a failure (pp. 5–6). The paper calls the QA benchmarks "saturated" (p. 2), but it does not compare the same models' exam scores with their MedAgentBench scores.
- **"Success rate" versus "accuracy with retries".** The score is pass@1, one attempt per task (p. 6). One attempt is not one request: within it the agent has up to eight rounds (p. 6). It is not pass@k, which counts a task solved if any of k tries succeeds (a general definition, not one this paper gives).
- **A simulated EHR versus a live one.** The server is a HAPI FHIR simulation that, as the paper warns, "should not be used directly in a production setting" (p. 5), and the harness sent only GET requests to it; POST requests were checked and acknowledged (pp. 5–6). Good scores do not show safe behaviour on a live system.
- **The benchmark versus the baseline agent.** The low-to-middling scores belong to one simple orchestrator; the paper says developers can build more complex systems, "However, the core benchmark constraints — limited function access and an eight-round interaction cap — remain in place" (p. 6).
- **MedAgentBench versus AgentBench.** AgentBench (ref. 10) is a general agent benchmark whose framework MedAgentBench's codebase uses (p. 5); MedAgentBench is the medical, FHIR-based benchmark.
- **MedAgentBench versus MedAgentsBench.** The second, with an "s", is a set of hard multiple-choice medical questions, used for example in [a later benchmark of agent systems](src-clinical-agent-benchmark-2026.md); it has no record system. (A note from this page; the paper does not mention it.)
- **Real patient records versus synthetic patients.** The patient profiles are real, deidentified patient trajectories with jittered time stamps, not generated cases. The MRNs, names, phone numbers and addresses are made up (random numbers prefixed with S, and values from Faker), and the extracted records were selected and cleaned before loading, with missing procedure quantities filled in (see Method; pp. 4–5). The paper contrasts this with prior work such as AIPatient (ref. 29), which generates "synthetic patient cases based on public data" (p. 4).

## Glossary terms
- **FHIR (Fast Healthcare Interoperability Resources)** — the standard interface for exchanging health data that the environment implements (pp. 2, 5).
- **HAPI FHIR JPA** — the open-source FHIR server the environment is built on (p. 5).
- **Resource (FHIR)** — a typed record such as Observation, Procedure, Condition or MedicationRequest (p. 5).
- **Agent orchestrator** — the paper's name for the part that takes the clinician's task and talks to the LLM and to the FHIR server: "user interface of agent system" in Fig. 1 (p. 3), and on p. 6 "a high-level abstraction of the agent system", which developers can replace with more complex designs.
- **GET / POST** — the two kinds of request used here: GET retrieves information, POST is used to modify the record (p. 6).
- **Query-based / action-based task** — a task needing only GET requests / one that needs a POST request (p. 5).
- **Query SR / action SR** — success rates on those two 150-task subsets (p. 6).
- **pass@1** — success on the single attempt allowed per task (p. 6).
- **EHR system context** — hospital-specific information given alongside an instruction where the task needs it, managed by hospital EHR system administrators (p. 4). In Table 1 it states the current time ("It's 2023-11-13T10:15:00+00:00 now") and gives codes or dosing rules, and in one row also the answer's format and unit (p. 4).
- **MRN** — medical record number; fake seven-digit numbers prefixed with S here (p. 4).
- **STARR** — expanded on p. 4 as "Stanford Research Repository" (the project that curates the deidentified clinical data warehouse the patient profiles come from) and in the acknowledgments as "STAnford medicine Research data Repository", "a clinical data warehouse containing live Epic data" (p. 8).
- **Jittering** — the paper's term for the patient-level perturbation of time stamps in the deidentified data warehouse ("jittered at the patient level", p. 4); the paper does not describe how the shift is made.
- **LOINC, SNOMED, NDC, CPT, ICD-10** — coding systems for laboratory tests, clinical terms, drugs, procedures and diagnoses used in the tasks and records (pp. 4–5).

## Quotes
- "MedAgentBench encompasses 300 patient-specific clinically derived tasks from 10 categories written by human physicians, realistic profiles of 100 patients with over 700,000 data elements, a Fast Healthcare Interoperability Resources–compliant interactive environment, and an accompanying codebase." (abstract, p. 1)
- "The best model (Claude 3.5 Sonnet v2) achieves a success rate of 69.67%." (abstract, p. 1)
- "The low tolerance for errors in clinical environments necessitates an evaluation approach that assesses models under a single-attempt constraint, mirroring real-world deployment scenarios." (p. 6)
- "However, given the high stakes of health care settings, all current state-of-the-art LLMs are still unable to serve as highly reliable agents." (p. 6)

## Open Questions
- How stable are the success rates? With 150 tasks per subset, each scored pass@1 (one attempt per task; the paper does not say how many complete benchmark runs were made), the paper gives no confidence intervals, and it names repeated-run reliability of action tasks as future work (p. 8).
- Would scores change if POST requests were actually written to the server, so that a later step could read back the effect of an earlier one? (In the evaluation only GET requests were sent to it, p. 5.)
- How much of each model's failure is formatting (Fig. 2, p. 7) rather than clinical reasoning? The paper reports the 54% invalid-action rate for Gemini 2.0 Flash but no breakdown for other models.
- How would the tasks transfer to a hospital whose EHR system context differs from Stanford's (p. 8)?
- Why does the Main Results paragraph say 11 LLMs when Table 3 has 12 rows (pp. 6–7)?
