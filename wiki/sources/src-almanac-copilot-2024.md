---
title: "Almanac Copilot: Towards Autonomous Electronic Health Record Navigation"
type: source
tags: [LLM, agent, EHR, FHIR, tool-use, benchmark, health-bio, evaluation]
created: 2026-11-04
last_updated: 2026-11-05
status: cross-verified
sources: [zakka2024almanaccopilot]
audit_scope: facts-and-teaching
audited_on: 2026-11-04
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-04
citation_key: zakka2024almanaccopilot
arxiv_id: "2405.07896"
year: 2024
category: health-bio  # an LLM agent built for electronic health record tasks and evaluated on a clinician-derived EHR benchmark; the alternative is agent
architecture_family: transformer  # the paper describes its LLM as "a 33B parameter instruction-tuned Transformer decoder" (p. 4) and does not name a base model
paradigm: supervised  # taxonomy bucket: the paper says "We tailor our instruction-tuning dataset for tool use" (p. 4) but gives no training data, size or procedure; the system's contribution is an agent framework, so `other` is the alternative
key_innovation: "A locally run, Level-1 (clinician-approved) EHR agent that answers clinicians' requests by selecting, filling and chaining predefined FHIR-based functions, a browser and clinical calculators around a 33B instruction-tuned LLM, evaluated on EHR-QA, a 300-question synthetic benchmark built from 40 clinician template questions over MIMIC-IV patient histories and scored on three sequential criteria (functions called, parameter choice, script validity)."
lineage: []
task: EHR-agent-tool-use-for-clinician-requests
venue: "arXiv preprint 2405.07896 (cs.AI), v2 dated 14 May 2024 (PDF header, p. 1; v1 30 April 2024). The PDF read for this page is v2, 14 printed pages, no supplement. No journal version was found at ingest; a Research Square preprint with the identical title (2025) exists in Crossref and was not read for this page."
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Almanac Copilot: Towards Autonomous Electronic Health Record Navigation (2024)

*Locator convention for this page: "p. N" is the printed page number of the 14-page arXiv v2 PDF, which equals its PDF page number (p. 1 title and abstract, pp. 1–8 text, p. 9 Appendix A, pp. 9–14 references).*

## TL;DR
Almanac Copilot is an LLM **agent** meant to help clinicians with electronic health record (EHR) work, such as looking up results and drafting orders: a 33B-parameter language model run on local hardware picks, fills in and chains predefined tools (FHIR-based record functions, a literature browser, clinical calculators) to answer a request (pp. 2–5). On EHR-QA, a set of 300 synthetic clinician questions built by the authors, it scored full marks on 74% of tasks (n = 221) with a mean score of 2.45 out of 3, against 2.39 for GPT-4, which the authors say "performed comparably" (p. 7), and 2.28 for Claude 3 Opus (abstract, p. 1; p. 7).

## 🎓 For the newcomer

- **Intuition.** A clinician types a request (paraphrasing Fig. 1: what is the ionized calcium level, and if it is below 3, order a calcium infusion). Instead of answering from memory, the model writes a short plan of tool calls: which record function to call, with which patient and which parameters, and in what order (Fig. 1, p. 2). The tools do the real work of fetching data or drafting an order, and the clinician approves anything before it happens; the paper calls this "Level 1" autonomy (pp. 2–3). The benchmark checks whether the model picked the right tools, filled them in correctly and chained them into a plan that would run (Table 2, p. 5).
- **Prerequisites.** What an LLM is ([language model](../concepts/language-model.md)) and how instruction-tuned models follow requests ([instruction tuning](../concepts/instruction-tuning.md)); LLMs calling external tools or APIs ([Toolformer](src-toolformer-2023.md)) and acting in a loop ([ReAct](src-react-2022.md)); the Transformer decoder and its multi-head attention ([Transformer](src-transformer-2017.md), [self-attention](../concepts/self-attention.md)), which this model modifies; and, from health informatics, FHIR, the standard interface for exchanging EHR data, which the paper introduces on p. 3.
- **Analogy (this is an analogy, not an identity).** Think of the scoring as **grading a data-extraction protocol rather than its result**. A reviewer checks whether the right source tables were chosen, whether the right variables and filters were used, and whether the query would run, in that order, giving no credit for a later step if an earlier one is wrong (p. 7). The analogy fails in one place: a protocol review still ends with the extracted data, whereas this benchmark scores the plan of calls and does not report whether running it returned the right clinical answer.
- **Why it mattered.** It puts an LLM agent inside the EHR's own interface (FHIR) rather than having it write database code, which the authors argue "may not only be misaligned with the current technological framework of hospitals but also pose risks to data security and integrity" (p. 3). It also argues for running the model locally, on "consumer-grade GPUs", so that patient data never leave the hospital (p. 3). Its benchmark is small and synthetic, and its own authors list why it falls short of real clinical queries (p. 8).

## Background
The paper opens with the burden EHRs place on clinicians: the move to digital records "has been largely completed" in the United States, where "more than 95% of acute care facilities and 85% of outpatient practices" use "basic or certified" EHR systems (p. 1), yet "nearly 75% of clinicians with burnout symptoms pinpointing EHRs as a source" (p. 2). It says generative-AI tools such as digital scribes, early clinical decision systems and summarization tools "fall short in two key areas": they focus on "isolated clinical encounters or highly curated retrospective datasets", and they do not address the wider causes of EHR fatigue (p. 2).

It defines "three desiderata of an autonomous EHR" (p. 2):
- **Information retrieval and summarization**: faster access to patient data and medical knowledge.
- **Data Manipulation**: drafting clinical notes and placing orders for tests, medications and other interventions.
- **Alert surfacing**: prioritizing and presenting alerts "while minimizing alert fatigue".

It also defines three levels of autonomy (pp. 2–3):
- **Level 0**: the clinician does everything.
- **Level 1**: "The agent assists by preparing tasks based on explicit clinician commands, but the clinician reviews and approves all actions."
- **Level 2**: "The agent proactively suggests actions based on contextual understanding and previous interactions, requiring clinician validation before placing them."

Almanac Copilot is presented as "a Level 1 autonomous agent framework" (p. 3).

On prior work, the paper groups tool learning for LLMs (ToolLLM, Toolformer, WebGPT, GPT4Tools and others, refs 24–28), clinical and biomedical LLMs (BioGPT, SciBERT, NYUTron, MedPalm-2, refs 29–32), and LLM agents (refs 39–46, among them MetaGPT, ReAct and HuggingGPT). It says that in medicine, agent "efforts have mostly been confined to a combination of population-based questions operating directly on Structured Query Language (SQL) databases [17] or open-ended medical question-answering on EHR extracted clinical scenarios [18]" (p. 3), where ref. 17 is EHRAgent (Shi et al.) and ref. 18 is Vaid et al. (p. 11). It describes existing EHR question datasets (refs 22–23, EHRSQL and a text-to-SQL dataset) as falling "short in benchmarking the most common processes of clinical workflows" (p. 3).

## Method
**Stated contributions (p. 3).**
- **FHIR compatibility**: the system uses the FHIR standard instead of generating SQL.
- **A clinically aligned benchmark**: "a clinician-derived synthetic benchmark comprising 300 questions across the core EHR tasks previously defined".
- **Privacy first**: "our methodology is built on local model execution, optimized for consumer-grade GPUs". The paper contrasts this with "sending data to external servers via application processing interfaces (APIs)".

**Architecture (Fig. 1, p. 2; § 3.1, pp. 4–5).** The system is "composed of a series of components working asynchronously" (p. 4). Upon receiving a query, "the system dynamically selects a subset of APIs from a predetermined list of functions (i.e. FHIR functions, browser, calculator)" (Fig. 1 caption, p. 2).

- **Large language model** (§ 3.1.1, pp. 4–5): "a 33B parameter instruction-tuned Transformer decoder [47], with major architectural improvements". The paper says "We tailor our instruction-tuning dataset for tool use - or the ability for the model to select, populate, and chain pre-defined functions when presented with a query" (p. 4). It does not name a base model, nor give the instruction-tuning data, its size or the training procedure. Three architectural changes are listed:
  - Multi-Query Attention [48] replaces multi-headed attention, "to reduce the memory requirement during decoding, allowing for higher batch sizes and higher inference throughput" (p. 4).
  - Rotary positional embeddings [49] replace absolute positional embeddings, "allowing for the flexibility to expand generation to any sequence length" (p. 5).
  - "Both the input and output of each transformer sub-layer are normalized using RMSNorm to improve training stability and efficiency" (Normalizer Location [50], p. 5).
- **Embedding model** (§ 3.1.2, p. 5): a "flexible Matryoshka embedding model" based on Matryoshka Representation Learning [51], which "embeds information at multiple granularity levels, in a coarse-to-fine manner, within a single high-dimensional vector". The model itself is not named.
- **Tools** (§ 3.1.3, p. 5):
  - *Functions.* "Sample functions from a total of 9 pre-defined functions are provided in Table 1 for reference" (p. 5). Each is presented to the model as a schema giving its purpose, parameters, descriptions and return type. Table 1 (p. 4) shows three of them: `search_medical_literature`, `create_medication_request_order` (which creates a FHIR MedicationRequest with status, intent, name and further parameters) and `search_medication_request_database`.
  - *Browser* [33]: retrieves answers "from a list of publicly available medical data repositories (e.g. PubMed)".
  - *Calculators*: clinical calculators "sourced from MDCalc", stored in the vector database and evaluated in a Python REPL.
  - *Database*: a vector similarity engine using sparse and dense retrieval, Qdrant v. 1.8.0 [52].
  - *EHR system*: "A sandboxed version of an electronic health record system is populated with a combination of synthetic patient data [53] and publicly available de-identified patient data (e.g. MIMIC-IV [54, 55])", reached "with carefully designed FHIR-based function calls" (p. 5). Ref. 53 is Synthea.

**EHR-QA dataset (§ 3.2, p. 6; Appendix A, p. 9).**
- *Templates.* The paper describes "a series of 40 template questions based on common clinician use cases" that "are manually curated" (Table A1 caption, p. 9). The task categories named are "information retrieval, summarization and data entry" (p. 6). The templates range from "What were the results of < test > on < date >?" to order requests such as "Can you place an order for < medication > with < dosage > for < frequency >?" (p. 9; spacing inside the angle brackets as printed).
- *Generation.* The dataset was built "iteratively for 300 rounds": in each round "a patient is randomly selected from our pool of proxy EHR data", and "an off-the-shelf LLM is used to generate a grounded question using a randomly selected template question" (p. 6).
- *Unanswerable questions.* To mimic questions with no clear answer, the model also generates an unrelated question "with a probability p = 0.1". The paper calls this the Negative Prompt (p. 6).
- *Inspection.* "The final dataset is manually inspected to ensure that the synthetic questions correlate with the information present in the full patient history" (p. 6).
- *Proxy data.* The proxy patient data are MIMIC-IV (p. 6).
- *Template authorship.* Template questions are described both as "physician-generated template questions generated in a crowd-sourced fashion" (p. 6) and, in the author contributions, as "curated by G.F. and R.S." (p. 8).

**Scoring (§ 3.3, p. 7; Table 2, p. 5).** Each answer earns up to 3 points, one per criterion:
- Functions Called: "Are the functions called appropriate in nature to answer the given query?"
- Parameter Choice: "Are the parameters used in each of the functions derived from and technically valid for the given query?"
- Script Validity: "Can the provided answer be executed as a valid script?"

"Scoring is sequential — subsequent correct actions are not credited if preceding steps are incorrect" (p. 7). The paper says it measures "the nature, sequence, parameter choice, and overall execution validity of each of the functions called" (p. 7). It sets aside summarization and retrieval-augmented generation quality, which "fall outside the scope of this analysis" (p. 7). Who judged each answer, and how (for example blinding, adjudication or agreement between evaluators), is not described; the author contributions say "Evaluations were carried out by C.Z., J.C., and G.F." (p. 8).

**Hardware and baselines (p. 7).**
- All local experiments ran on "4 NVIDIA Quadro RTX A5000 24GB GPUs".
- ChatGPT-4: "gpt-4-turbo-preview, Accessed April 12, 2024".
- Claude 3 Opus: "claude-3-opus-20240229, Accessed April 12, 2024".
- BioMistral [58]: no version or size given.

## Results
EHR-QA, 300 questions. Scores are the number of points earned, 0–3 (p. 7; Fig. 2, p. 6). Means are given with the paper's 95% CIs; the paper does not say how they were computed.

| Model | 3 points | 2 points | 1 point | 0 points | Mean score (95% CI) |
|---|---|---|---|---|---|
| Almanac Copilot | 74% (n = 221) | 1% (n = 3) | 22% (n = 66) | 3% (n = 10) | 2.45 (2.34–2.56) |
| ChatGPT-4 (gpt-4-turbo-preview) | 69% (n = 208) | 1% (n = 2) | 29% (n = 88) | 1% (n = 2) | 2.39 (2.28–2.49) |
| Claude 3 Opus | 64% (n = 193) | 1% (n = 2) | 33% (n = 100) | 2% (n = 5) | 2.28 (2.17–2.39) |
| BioMistral | 0% (n = 1) | 4% (n = 12) | 21% (n = 62) | 75% (n = 225) | 0.30 (0.23–0.36) |

The abstract states the headline as "a successful task completion rate of 74% (n = 221 tasks) with a mean score of 2.45/3 (95% CI:2.34-2.56)" (p. 1).

The counts in each row sum to 300, and each reported mean equals the count-weighted mean of the scores. For Almanac Copilot, (3 × 221 + 2 × 3 + 1 × 66) / 300 = 2.45. This check is this page's arithmetic, not the paper's.

The paper reports no statistical test comparing the models. Its 95% CIs for Almanac Copilot (2.34–2.56) and ChatGPT-4 (2.28–2.49) overlap.

**Failure analysis (p. 7).** "the majority of failures for the top three performing models occur as a result of hallucinations". These "often manifested as incorrect medication indications, fabricated tools, or the confounding of patient ID numbers with International Organization for Standardization (ISO) format dates" (p. 7). No counts of failure types are given.

**The authors' summary claim (p. 7).** Almanac Copilot "achieves a success rate of 74% matching the performance of models with parameter counts orders of magnitude larger than it". The paper gives no parameter counts for the comparison models.

**Limitations stated by the authors (p. 8).**
- The agent may "hallucinate, particularly when faced with incomplete data inputs from users". Prompt engineering, supervised fine-tuning and RLHF "have shown potential in reducing these behaviors", but "do not entirely eliminate them, and may paradoxically negatively impact model behavior".
- "EHR-QA fails to capture the diversity and distribution of real-world clinical queries".
- "the dataset’s focus on single-hop or dual-hop reasoning tasks also falls short of encompassing the complexity of clinician queries".

**Future work (p. 8).** For "Level 2 autonomous EHR agents", the authors name:
- better context retention "over multiple interactions";
- "reducing inference times and latency";
- interpreting imaging modalities "via specialized model calls".

(A note from this page, not a limitation the authors state: the evaluation is on a sandbox, not on a live hospital system. The "Alert surfacing" desideratum of p. 2 is not among the dataset's task categories on p. 6. And the paper does not report how many of the 300 questions came from the Negative Prompt, nor how those were scored.)

## Figures
[figure-extract-deferred] Figures are described text-first, from the verbatim figure captions and, where quoted, the verbatim in-figure text read from page renders of p. 2 and p. 6 (both viewed for this page). No image is reproduced and no figure manifest is attached.

Attribution for all figures below: Source: Zakka et al. (2024), *Almanac Copilot: Towards Autonomous Electronic Health Record Navigation*, arXiv 2405.07896.

- **Fig. 1** (p. 2), "Overview of the Almanac Copilot Architecture."
  - Layout: a query passes through an LLM to "Data stores" (in-figure labels "EHR" and "Patient History Vector DB"), then through an LLM to "Tools" ("FHIR Functions", "Calculator", "Browser"), and finally to an "Output".
  - In-figure example query: "What is the ionized calcium level? If it's less than 3, can you place an order for a calcium infusion of 2g Calcium Gluconate. In 50 mL of NS over 10 mins?"
  - In-figure example output: "The patient's calcium level was 2.7, so I placed a draft order for an IV infusion as requested."
  - Tool annotations: "Place infusion order" and "Check guidelines for standard of care".
- **Fig. 2** (p. 6), "Performance Evaluation of Almanac Copilot, ChatGPT-4, Claude 3 Opus and Biomistral on EHR-QA".
  - Panel a: a stacked bar plot titled "Score Distribution for Each Model", giving the frequency of each score over the 300 questions.
  - Panel b: heatmaps titled "Heatmap Analysis for Each Model", one square per question, with legend "Score 0" to "Score 3". Per the caption, green is a perfect score and red the lowest.
- **Table 1** (p. 4), sample functions, and **Table 2** (p. 5), the three scoring criteria, are summarized in `## Method`. **Table A1** (p. 9), the 40 template questions, is summarized there.

## Key innovation
The paper's contribution is a working pattern rather than a new model. A locally hosted LLM is instruction-tuned for tool use and wired to the EHR through FHIR functions, so that it answers a clinician's request with a chain of function calls that the clinician then approves. The paper pairs this with a benchmark scored on whether those calls are the right ones, correctly filled and executable (pp. 3–7). Its two claimed differences from prior LLM-EHR work are its ability to "natively and securely interface with the majority of modern EHR and healthcare infrastructures", and its "clinically-focused evaluation benchmark" (pp. 7–8).

## Lineage
`lineage: []`. The paper makes no per-work derivation claim that emits a key; its one sentence about the Transformer was ruled on by the owner (below).

**Not emitted, and why.**
- **The Almanac paper.** The system's name, and its shared first and last authors, suggest continuity with the earlier Almanac paper (ref. 33, Zakka et al., "Almanac — retrieval-augmented language models for clinical medicine", NEJM AI 2024). The text, however, uses it only as a cited component ("Browser [33]", p. 5), a citation for retrieval-augmented generation and open-ended question-answering (p. 7), and, in related work, an example of a task clinical LLMs have been used for ("open-ended question-answering [33]", p. 3). It never says the system builds on Almanac. The criterion is textual (`_meta/decisions/0019`), so the name alone is no warrant.
- **The Transformer and its modifications.** The paper says "The large language model architecture is a 33B parameter instruction-tuned Transformer decoder [47], with major architectural improvements detailed below" (p. 4), then adopts Multi-Query Attention [48], rotary positional embeddings [49] and RMSNorm [50] (pp. 4–5) and instruction-tunes the model on its own tool-use dataset (p. 4). This is an "improve" sentence about a whole named architecture, which `_meta/decisions/0024` § Applied case 2026-11-01 Boundary (ii) sends to the owner. On 2026-11-05 the owner ruled that it emits no key: the Transformer is a constituent that the paper modifies and instruction-tunes on its own data, as in the 2026-09-24 applied case and the 2026-11-04 Delphi-2M ruling (`_meta/decisions/0024` § Applied case, 2026-11-05). The MQA, RoPE and RMSNorm components [48–50], the Matryoshka embedding model [51], Qdrant [52], Synthea [53] and MIMIC-IV [54, 55] are components the paper swaps in ("MHA is replaced with Multi-Query Attention", p. 4) or tools and datasets it uses ("we make use of", p. 5), which the emission criterion places in the excluded "merely uses" class.
- **EHRAgent and Vaid et al.** These (refs 17, 18) are works the paper contrasts itself with ("our approach takes a nuanced path", p. 3; "our approach differs", pp. 7–8), not works it builds on.

**Led to** — within the vault: [src-autonomous-medical-agents-2026](src-autonomous-medical-agents-2026.md) (led-to) — MIRA (Ferber et al., 2026, "Towards autonomous medical artificial intelligence agents"; `ferber2026autonomousagents`), whose paper writes "In this way, MIRA extends earlier work12 by adding an end-to-end emergency department workflow" (its p. 9; its ref. 12 is this paper) *(post-publication context, not in this source)*.

## Connections
- [src-autonomous-medical-agents-2026](src-autonomous-medical-agents-2026.md) (led-to): MIRA, an LLM agent that works a whole emergency-department case inside a sandboxed FHIR-based EHR; its paper says MIRA "extends earlier work12 by adding an end-to-end emergency department workflow" (its p. 9, ref. 12 being this paper); see `## Lineage`.
- [src-medagentbench-2025](src-medagentbench-2025.md) (related): a later benchmark of LLM agents acting on a FHIR server holding deidentified records. MedAgentBench scores task success: answers to query tasks, retrieved by read (GET) requests sent to the server, are compared with reference answers, and the payloads of write (POST) requests for action tasks are checked by rules without being sent to the server (the MedAgentBench paper states that it "only sent GET requests to the environment", p. 5). EHR-QA scores whether the plan of function calls is correct and executable.
- [src-toolformer-2023](src-toolformer-2023.md) (related): tool use by LLMs, cited in the related work (ref. 25, p. 3).
- [src-react-2022](src-react-2022.md) (related): a general LLM agent method, cited among the LLM-agent works (ref. 41, p. 3).
- [src-hugginggpt-2023](src-hugginggpt-2023.md) (related): an LLM that selects and calls external models as tools, cited among the LLM-agent works (ref. 42, p. 3).
- [src-metagpt-2023](src-metagpt-2023.md) (related): a multi-agent framework, cited among the LLM-agent works (ref. 40, p. 3).
- [src-transformer-2017](src-transformer-2017.md) (uses): the LLM is a Transformer decoder (ref. 47, p. 4), modified with multi-query attention, rotary embeddings and RMSNorm.
- [src-ehr-r1-2025](src-ehr-r1-2025.md) (related): an LLM for EHR analysis; Almanac Copilot instead wires a general instruction-tuned LLM to EHR tools.
- [instruction-tuning](../concepts/instruction-tuning.md) (uses): the model is instruction-tuned for tool use (p. 4).
- [self-attention](../concepts/self-attention.md) (related): Multi-Query Attention is a variant of the multi-headed attention at the core of the Transformer (p. 4).
- [embedding-space](../concepts/embedding-space.md) (related): the Matryoshka embedding model stores information "at multiple granularity levels" in one vector for retrieval (p. 5).

## Common confusions
- **Almanac versus Almanac Copilot.** Almanac (ref. 33, NEJM AI 2024) is the same group's retrieval-augmented language model for clinical questions. Almanac Copilot is an EHR agent that uses a browser tool citing that work (p. 5). This page covers only Almanac Copilot.
- **"Autonomous" versus Level 1.** The title and abstract say "autonomous". The paper's own scale places the system at Level 1, where "the clinician reviews and approves all actions" (pp. 2–3). Fig. 1's example output speaks of a "draft order".
- **Synthetic questions versus synthetic patients.** EHR-QA's questions are generated by an LLM from templates, grounded in MIMIC-IV patient histories (p. 6). The sandbox EHR additionally holds Synthea synthetic patients (p. 5). The abstract's "synthetic evaluation dataset of 300 common EHR queries based on real patient data" refers to the questions.
- **Score versus clinical correctness.** A 3-point answer called appropriate functions with valid parameters in an executable sequence (Table 2, p. 5). The paper does not report whether executing the calls returned the clinically correct value, and it places summarization quality outside its scope (p. 7).
- **Success rate versus mean score.** "Success rate" (74%) is the share of questions scoring all 3 points. The mean score (2.45 of 3) also credits partial answers (p. 7).

## Glossary terms
- **FHIR (Fast Healthcare Interoperability Resources)**: "a set of rules and specifications for exchanging electronic health care data" (p. 3). In the sandbox, "Interactions with the database are made possible with carefully designed FHIR-based function calls" (p. 5); patient history is also retrieved from a vector database (Fig. 1, p. 2).
- **MedicationRequest**: the FHIR resource for a medication order. The `create_medication_request_order` function creates one, with fields such as status and intent ("a proposal, plan, or an original order", Table 1, p. 4).
- **EHR-QA**: the paper's benchmark of 300 synthetic clinician questions generated from 40 templates over MIMIC-IV histories (pp. 6, 9).
- **Level 0 / 1 / 2 autonomy**: the paper's scale, running from manual work, to agent-prepared tasks approved by the clinician, to proactively suggested actions that the clinician validates (pp. 2–3).
- **Positive and Negative Prompt**: the two generation prompts. The Positive Prompt makes a template question answerable from the patient history; the Negative Prompt, used with probability 0.1, makes a question unrelated to it (p. 6).
- **Multi-Query Attention (MQA)**: a variant of multi-headed attention in which all query heads share a single key head and a single value head, used here "to reduce the memory requirement during decoding" (p. 4). The sharing mechanism is a general definition from ref. 48, not spelled out in this paper.
- **Matryoshka Representation Learning (MRL)**: a representation-learning method that embeds information "at multiple granularity levels, in a coarse-to-fine manner, within a single high-dimensional vector" (p. 5); the system uses "a flexible Matryoshka embedding model" (p. 5).
- **Sequential scoring**: a later criterion earns no credit unless the earlier ones are met (p. 7).

## Quotes
- "In this study, we introduce Almanac Copilot, a Level 1 autonomous agent framework aimed at enhancing the clinical workflow by alleviating the cognitive and administrative burdens on healthcare professionals." (p. 3)
- "Rather than solely depending on large language models (LLMs) as lossy knowledgebases, we leverage their capabilities for knowledge extraction and external tool utilization embedded within the context of modern EHRs." (p. 3)
- "Scoring is sequential — subsequent correct actions are not credited if preceding steps are incorrect." (p. 7)
- "We note that the majority of failures for the top three performing models occur as a result of hallucinations - or the erroneous generation of information without any basis in the provided query or context data within the parameters." (p. 7)
- "EHR-QA fails to capture the diversity and distribution of real-world clinical queries, which may seek information beyond the scope of a well-curated dataset such as Med-QA." (p. 8)

## Open Questions
- **The base model.** The paper does not name the 33B model it instruction-tuned, nor the tool-use data. Which open model was used, and how was it trained?
- **Execution.** Does executing a 3-point answer against the sandbox return the clinically correct result? The benchmark scores the plan, not the outcome.
- **Unanswerable questions.** How many of the 300 questions came from the Negative Prompt, and what counts as a correct response to them?
- **The comparison claim.** Is "matching the performance of models with parameter counts orders of magnitude larger" (p. 7) supported, given that no comparison-model parameter counts and no test of the difference are reported?
- **Later versions.** Does the 2025 Research Square posting with the same title differ in model, benchmark or results from arXiv v2?
- **Shared lineage.** How does this system relate to MedAgentBench (2025), which evaluates agents on a FHIR server with physician-written tasks, comparing answers from executed read requests with reference answers and checking write-request payloads by rule?
