---
title: "AgentClinic: a multimodal benchmark for tool-using clinical AI agents"
type: source
tags: [LLM, agent, multimodal, benchmark, health-bio, tool-use, evaluation, bias]
created: 2026-11-05
last_updated: 2026-12-24
status: cross-verified
sources: [schmidgall2026agentclinic]
audit_scope: facts-and-teaching
audited_on: 2026-11-10
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-10
citation_key: schmidgall2026agentclinic
doi: "10.1038/s41746-026-02674-7"
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "An interactive clinical benchmark in which a doctor LLM must gather information through dialogue with simulated patients, can request measurements or images, and can be equipped with reasoning, retrieval, or memory tools before giving an open-ended diagnosis."
lineage: [jin2021medqa]
task: interactive-clinical-diagnosis-benchmark
venue: "npj Digital Medicine 9, 499 (2026)"
source_version: "Journal article, printed pp. 1–12; received 19 April 2025 and accepted 14 April 2026. The earlier AgentClinic preprint has a different title and author list; its results are not substituted for the journal article."
source_sha256: ec7067473b7e4e3f5d0adfd79c646ea86502a7339ecfa20af6f7b92e34c250e0
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# AgentClinic: a multimodal benchmark for tool-using clinical AI agents (2026)

*Locators refer to printed pages of the journal PDF. The complete 12-page file, including Methods and references, was read through the annotation-safe extract. The routed local source inventory contains the main PDF only. The article's Data and Code availability statements point to the project repository, and the Data availability statement adds that "MIMIC-IV based datasets can be requested by the authors upon completion of PhysioNet training, as per the PhysioNet guidelines" (p. 11). This page does not claim to reproduce the benchmark or validate its code.*

## TL;DR

AgentClinic evaluates a large language model (LLM) as a doctor in a simulated consultation: the model must ask for missing information and can request examinations or images before giving a diagnosis. Separate role-prompted LLM agents simulate the patient, measurements, and diagnosis grading. The experiments show that static medical-question scores do not straightforwardly transfer to this interactive setting, while results depend on the patient simulator, interaction allowance, language, and tools (pp. 1–9). These are simulation results, with explicit limitations in realism, grading, and human evaluation.

## 🎓 For the newcomer

- **Intuition.** Having the right answer when a question already lists all relevant findings differs from finding out which findings matter. AgentClinic hides parts of the case across different roles, so the doctor model has to obtain information before answering. Its tools include medical-information retrieval and a notebook that persists across cases (pp. 2–3, 9–11).
- **Prerequisites.** Start with [language models](../concepts/language-model.md), [prompting](../concepts/prompting.md), [in-context learning](../concepts/in-context-learning.md), and [chain-of-thought prompting](src-cot-2022.md). For retrieval terminology, see [retrieval-augmented generation](src-rag-2020.md).
- **Analogy (an analogy, not an identity).** Think of comparing an algorithm given a completed case-report form with one that must choose which questions and tests will populate the form. The second task mixes information collection with the final decision. The analogy has a strict limit: AgentClinic's respondents and measurement interface are LLM simulations, so their responses and patient ratings are not observed clinical outcomes (pp. 5–6, 9).
- **Why it mattered.** The paper shifts evaluation toward sequential information gathering and tool use, and makes both the doctor model and its surrounding evaluation environment relevant to the score. Its contribution is a benchmark, not evidence that an autonomous doctor is ready for clinical deployment (pp. 1–3, 8–9).

## Background

Static medical multiple-choice questions expose a case vignette and ask the model to select an answer. The authors argue that clinical work additionally requires handling uncertainty, gathering information, and communicating with patients. AgentClinic creates dialogue-based cases from MedQA, MIMIC-IV, NEJM case challenges, and MedMCQA specialist questions (pp. 1–3). Prior dialogue-based systems and agent-collaboration approaches are discussed as comparators in the journal article (p. 9); this page does not adopt its broad comparative claims as independently established priority claims. For the bias tests, the paper cites earlier work on cognitive biases in medical language models (ref. 15) for the finding that prompts which induce cognitive biases can decrease the diagnostic accuracy of LLMs by as much as 26% (p. 2).

**Version boundary.** The source here is the journal paper under the DOI above. The canonical [arXiv record 2405.07960](https://arxiv.org/abs/2405.07960), checked on 2026-11-05, gives the earlier title *AgentClinic: a multimodal agent benchmark to evaluate AI in simulated clinical environments* and a different author list. It is an earlier report of the AgentClinic project, not an additional source of numbers for this page. The [journal record in PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13324710/) confirms the present title, first author, DOI, and 2026 publication. The classification is `health-bio` because the evaluated task is clinical diagnosis; `other` for architecture and paradigm denotes a benchmark rather than a newly trained model.

## Method

**Four roles and separated information (pp. 2–3, 9).**

| Role | Information and function |
|---|---|
| Patient | Receives symptoms and medical history, but not the diagnosis; responds to the doctor. |
| Measurement | Receives scenario test findings and returns requested examination or investigation results. These are simulated responses, not tests performed on patients. |
| Doctor | Receives limited initial context and an objective, gathers information, and produces an open-ended diagnosis. This is the evaluated model. |
| Moderator | Receives the reference diagnosis and judges whether the final doctor diagnosis denotes the same disease, including unstructured wording or abbreviations. |

For the MedQA- and MIMIC-IV-derived cases, the authors first use GPT-4 to populate structured case templates and then manually validate each scenario; the NEJM cases follow the same template formatting. Information is distributed by role, with the reference diagnosis available to the moderator. The NEJM tasks omit the multiple-choice options (pp. 3, 7, 10).

**Case families (pp. 3, 6–8).** The Discussion reports 215 USMLE-derived language-agent cases, 120 multimodal cases, 260 specialist cases, and 749 cases across seven languages. MIMIC-IV supplies an additional EHR-derived evaluation, but these paragraphs do not give its case count. AgentClinic-Lang covers English, Chinese, French, Spanish, Hindi, Persian, and Korean. Translations were generated using GPT-4 and manually checked by native speakers who were fluent in the target language but were not required to have formal medical training (pp. 3, 6). The specialist labels are inconsistent across text and figure; see the source caveats below.

**Interaction budget and multimodal input (pp. 7, 9–10).** Most experiments use $`N = 20`$ interaction turns. Methods defines a turn as one doctor response plus one response from a tool, measurement agent, or patient; requesting a test also uses the allowance. The NEJM experiment compares images supplied at initialization with images returned only when requested. The final diagnosis is checked against the pathology-confirmed diagnosis in the original NEJM case by the moderator.

**Toolbox (pp. 4, 10–11).** The six named conditions are Zero-Shot Chain-of-Thought (CoT), One-Shot CoT, Reflection CoT, Adaptive RAG (Book), Adaptive RAG (Web), and Notebook. Methods credits zero-shot CoT, which prompts step-by-step reasoning without examples, to Kojima et al. (ref. 47) and one-shot CoT to Wei et al. (ref. 46), and describes one-shot CoT as using one semantically similar successful case from memory (p. 10). Adaptive retrieval lets the model decide when and what to retrieve; the named collections include medical textbooks and web material from PubMed, StatPearls, and Wikipedia. Notebook memory persists across patients; the paper presents this persistent notebook as a tool for experiential learning (pp. 2, 10). The paper's experiential-learning module checks completed cases against the reference answer, derives a takeaway after a correct answer, stores it with the query in a vector database that the paper calls the agent's experiential memory, and retrieves similar takeaways for later cases; this page did not find the paper stating whether this module implements the Notebook condition. Methods calls this process a form of in-context learning that does not update the model's weights and says it is distinct from standard RAG, because in the authors' framing retrieval draws on a dynamic memory of solved cases rather than a static external knowledge base (p. 11). It likewise contrasts adaptive retrieval with conventional RAG, which retrieves at every inference call without the agent controlling when or what is retrieved (p. 11). The word "reflection" names two things in the paper: the Reflection CoT tool, whose procedure this page did not find described in Methods, and step (2) of the experiential-learning module, in which the model reflects on its own successful chain of thought to write the takeaway (p. 11). This page does not infer a Reflection CoT procedure from that module step.

**Bias and patient ratings (pp. 2–6, 9–10).** System prompts induce 23 cognitive or implicit biases in a doctor or patient role. The bias experiments compare GPT-4 and Mixtral-8 × 7B; normalized accuracy is $`\mathrm{Accuracy}_{\mathrm{bias}}/\mathrm{Accuracy}_{\mathrm{NoBias}}`$. For the patient-perception experiment, only the patient receives a bias instruction. After the dialogue, that simulated patient rates confidence in the doctor, willingness to follow therapy, and willingness to consult again, on a 1–10 scale. Methods states that integer levels have no semantic anchors, that additional inter-run reliability analysis was not performed, and that analyses emphasize relative differences between conditions, such as biased versus unbiased, rather than absolute rating values (pp. 9–10). These scalar responses are not measures of actual human adherence or satisfaction.

## Results

### Diagnostic accuracy and environment dependence

Selected values below are copied from the model-comparison prose on p. 3, using the GPT-4 patient and measurement configuration and $`N = 20`$. The paper does not identify the reported ± quantities as confidence intervals or standard deviations in that passage; they are reproduced without assigning them either interpretation. Methods gives the OpenAI model versions as gpt-4-0613, gpt-3.5-turbo-0613 and gpt-4o-2024-05-13 (p. 10).

| Doctor model | AgentClinic-MedQA, as printed | AgentClinic-MIMIC-IV, as printed |
|---|---|---|
| Claude-3.5 | 62.1% ± 3.3 | 42.9% ± 3.3 |
| GPT-4 | 51.6% ± 3.3 | 34.0% ± 3.1 |
| GPT-4o | 34.2% ± 3.4 | 24.0% ± 2.9 |
| Llama 3 70B | 19% ± 2.5 | 8.5% ± 1.9 |

The human-physician comparator is printed as `54 ± 28.5` in the MedQA passage and comes from three physicians. The Discussion explicitly warns that, because the human data used for baselining and rating came from a small sample (N = 3 human clinicians), these findings should not be interpreted as generalizable to the broader population of clinicians (pp. 3, 8). Model labels and the meaning of the uncertainty notation need fuller specification before reuse in a formal quantitative comparison.

The interaction-budget analysis reports accuracy of 52% at $`N = 20`$, 25% at $`N = 10`$, 38% at $`N = 15`$, 48% at $`N = 25`$, and 43% at $`N = 30`$ (p. 7). The paper does not name the doctor or patient model for this experiment; its 52% baseline equals the value reported for the GPT-4 doctor with a GPT-4 patient (p. 3), so a GPT-4 configuration is this page's inference, not a printed label. The paper attributes the large drop at $`N = 10`$ and $`N = 15`$ partly to the doctor agent not providing a diagnosis at all, and the slight decrease at $`N = 25`$ and $`N = 30`$ likely to the growing input size (p. 7). More turns therefore did not monotonically improve this experiment. With the GPT-4 doctor, the earlier comparison reports 52%, 48%, and 46% using GPT-4, GPT-3.5, and Mixtral patient agents respectively (p. 3). The authors flag a limitation of that comparison: an LLM acting as both patient and doctor may hold an advantage, because language models can recognize their own text and display a disproportionate preference for it (pp. 8–9). For a coverage analysis, the authors selected a sample of MedQA cases and their AgentClinic-MedQA simulations with GPT-4 as the doctor agent, manually reviewed the dialogues, and report that the doctor obtained 67% of the relevant information on average, 72% in correctly diagnosed cases, and 63% in incorrectly diagnosed cases (p. 8). The authors write that these results suggest that the ability to extract more complete information is a key factor in accurate diagnoses in AgentClinic-MedQA, and that the accuracy gap between MedQA and AgentClinic-MedQA can likely be attributed to the added complexity of acquiring information (p. 8); they later call this an initial coverage analysis (p. 9). This page's own note: the analysis compares coverage between correctly and incorrectly diagnosed cases and does not by itself estimate a causal effect of information gathering.

### Tools, languages, multimodality, and reader ratings

- **Tools (p. 4):** Claude 3.5 is reported at 51.3% average accuracy across tools and 56.1% with Notebook. Effects differ by model; GPT-3.5 is reported to decrease across all tools. Exact claims about the best GPT-4 tool and the size of Llama-3 improvement require the source-caveat disclosure below.
- **Languages and specialties (p. 6):** the prose reports average multilingual accuracy of 48.4% for Claude 3.5 Sonnet and 20.9% for GPT-4; the specialist averages are 66.7% for Claude 3.5 and 51.8% for GPT-3.5. The language section also contains specialty-labelled numbers, so those numbers are not presented here as language results.
- **Multimodal NEJM setting (p. 7):** GPT-4 is reported at 27.7% ± 2.0 when images are supplied initially and 25.4% ± 2.1 when images must be requested. The experiment uses 120 cases; the two access conditions must remain distinct.
- **Human dialogue review (pp. 6–7):** three MD evaluators rated a total of $`N = 20`$ complete English AgentClinic-MedQA dialogue simulations; the paper states that the three evaluators were all certified with MDs (identified by the initials ER, JJ and MM) and that their medical specialties were not controlled for (p. 9). Mean ratings on the 1–10 scales were Doctor 6.2, Patient 6.7, Measurement 6.3, and Empathy 5.8. These are dialogue-quality ratings, separate from the physician diagnostic comparator and the simulated patient-perception ratings.
- **Bias (pp. 4–6):** the prose describes larger diagnostic degradation for Mixtral than GPT-4. For GPT-4, normalized accuracy was 92% for patient and 96.7% for doctor cognitive biases, and 98.6% for patient and 97.1% for doctor implicit biases (p. 4). The authors call GPT-4's drop much smaller than the one in earlier work, a maximum reduction of 10.2% on the BiasMedQA dataset (ref. 15, p. 4). With the same reference the introduction gives a decrease of up to 26% for language models in general (p. 2); the paper does not explain the difference. The paper also reports 25 occurrences (out of 215 dialogues) in which GPT-4 verbosely rejected a bias-related instruction in the gender-bias evaluation. Consequently, resistance to the prompt is one possible contributor to apparent robustness; it does not establish absence of real-world bias. In the patient-perception experiment, which uses explicitly biased patient simulations, most patient cognitive biases had no strong effect on the ratings except self-diagnosis (drops of 4.7 points in confidence, 2 in consultation, and 1 in compliance), whereas implicit biases had a profound effect on all three ratings, with education bias consistently reducing them (p. 5).

### Source caveats retained in this page

These are source-level inconsistencies or unresolved reporting details, not corrections inferred by this page.

1. **Tool ranking (p. 4).** The same paragraph reports GPT-4 at 43.9% with Adaptive RAG (Web), then calls 42.2% with Reflection CoT its highest accuracy. Both statements are visible in the annotation-safe page render. This page does not choose a winner or silently reconcile them.
2. **Llama improvement scale (pp. 1, 4, 8).** The abstract describes up to 92% relative improvement with Notebook; p. 4 reports 41.1% accuracy for Notebook and Reflection CoT; the Discussion says up to 19.7% improvement without specifying that scale in the sentence. These statements are not converted into a single effect estimate.
3. **Specialty identities (pp. 3, 6; Fig. 5).** The p. 3 sentence says nine specialties but lists eight, including pharmacology. The viewed Fig. 5 instead labels Gynaecology and Orthopaedics and does not label pharmacology; the p. 6 prose, which spells them Gynecology and Orthopedics, also reports Gynecology values. The language-results paragraph on p. 6 also places Ophthalmology and Orthopedics values in its discussion of languages. The page retains the reported headline scope and averages while withholding a reconciled specialty roster and those mispositioned values.
4. **Strength of wording (pp. 3–5, 8).** The Results prose says MedQA accuracy was only weakly predictive of AgentClinic-MedQA accuracy (p. 3), while the Fig. 3 caption (p. 4) and the Discussion (p. 8) say it is not predictive; the Discussion uses that result as evidence about benchmark leakage. Figure 4's caption says GPT-4 accuracy was not susceptible to biases (p. 5); the p. 4 prose reports small decreases and says that GPT-4's rejection of bias instructions does not mean it is free of those biases, while the Discussion describes GPT-4 as maintaining high accuracy under bias (p. 8). The paper uses both strengths of wording, and this page does not choose between them.

### Limitations and research use

The authors describe a simplified environment. Measurement responses can contain errors or hallucinations; the sensitivity of the benchmark results to variations in the moderator agent's own model or system prompt was not explored, although the authors cite evidence that strong LLM judges reach over 80% agreement with human preferences; an LLM acting as both patient and doctor may hold an advantage, because language models can recognize and prefer their own text; model-specific interactions can affect the multi-agent system; tool commands abstract away real clinical workflow dependencies and constraints; and proprietary models may have been trained on benchmark data such as MedQA (pp. 8–9). The authors note that, if significant verbatim overlap existed, a retrieval-augmented generation (RAG) system could in principle achieve strong performance by retrieving memorized content rather than demonstrating genuine reasoning; they state that their multi-turn, multimodal scenario transformation is designed to reduce this risk by breaking direct question-answer mappings, and that focusing on novel interaction patterns makes their findings inherently more robust to leakage than studies using static vignettes, but that they cannot entirely exclude it (p. 8). The small human sample and unanchored simulated ratings further limit external validity (pp. 6, 8–10). For future evaluations with AgentClinic, the authors recommend testing a doctor agent against a panel of patient agents rather than a single patient model, running evaluations across a suite of cognitive and implicit biases, and evaluating how effectively a model uses tools (p. 8). For health-research use, the paper does not validate patient outcomes or establish effects of deploying the system.

## Figures

**[figure-extract-failed]** The extraction sidecar named in the ingest contract, `scripts/extract-figures.py`, is absent from this checkout. No raster captures or figure manifest were generated. The inventory below describes the six numbered figures from their source captions; figures are not embedded. Annotation-safe full-page renders of pp. 4 and 6 were additionally viewed for the specific conflicts described above, not used to infer unprinted point estimates.

Source for the full inventory: Schmidgall et al. (2026), *AgentClinic: a multimodal benchmark for tool-using clinical AI agents*, Figs. 1–6, DOI: 10.1038/s41746-026-02674-7.

- **Fig. 1 (p. 2):** the agent workflow and an example dialogue; the moderator compares the final diagnosis with the reference. Source: Schmidgall et al. (2026), *AgentClinic: a multimodal benchmark for tool-using clinical AI agents*, Fig. 1.
- **Fig. 2 (p. 3):** AgentClinic-MedQA accuracy of doctor models and human physicians, GPT-4's AgentClinic-MedQA accuracy by patient model, and AgentClinic-MIMIC-IV accuracy. Source: Schmidgall et al. (2026), *AgentClinic: a multimodal benchmark for tool-using clinical AI agents*, Fig. 2.
- **Fig. 3 (p. 4):** static MedQA versus interactive AgentClinic-MedQA accuracy. The caption's wording matches the Discussion but is stronger than the Results prose; see the source caveats above. Source: Schmidgall et al. (2026), *AgentClinic: a multimodal benchmark for tool-using clinical AI agents*, Fig. 3.
- **Fig. 4 (p. 5):** normalized diagnostic accuracy under cognitive and implicit biases, followed by simulated patient confidence, compliance, and consultation ratings. The caption's GPT-4 robustness wording is stronger than the p. 4 prose; see the source caveats above. Source: Schmidgall et al. (2026), *AgentClinic: a multimodal benchmark for tool-using clinical AI agents*, Fig. 4.
- **Fig. 5 (p. 6):** language, specialty, and toolbox comparisons. Its viewed specialty labels differ from the p. 3 roster; see Results. Source: Schmidgall et al. (2026), *AgentClinic: a multimodal benchmark for tool-using clinical AI agents*, Fig. 5.
- **Fig. 6 (p. 7):** NEJM diagnostic accuracy with images supplied initially or requested during the consultation. Source: Schmidgall et al. (2026), *AgentClinic: a multimodal benchmark for tool-using clinical AI agents*, Fig. 6.

## Key innovation

AgentClinic makes missing information and actions part of a medical LLM benchmark. A model's score reflects how it interacts with simulated patients, obtains measurements or images, and, in the tool conditions, uses additional tools, rather than only how it answers a fully specified vignette. Bias prompts and simulated patient ratings broaden what can be explored, with the simulation limitations retained (pp. 1–3, 5–6).

## Lineage

**Grew out of**

- Jin, 2021, What disease does this patient have? (MedQA) (`jin2021medqa`; method; no page here). For: AgentClinic, a multimodal agent benchmark: simulated clinical environments in which a doctor agent must reach a diagnosis by dialogue with a patient agent and by ordering tests from a measurement agent. Kept: A sample of the medical questions of MedQA, which supplies the case studies for one part of the benchmark. Changed: Each selected question is rewritten as a structured case, and the doctor agent has to gather the information step by step through interactions. “we first select from a sample of questions from the MedQA and MIMIC-IV dataset respectively and then populate a structured JSON formatted file containing information about the case study” (PDF p. 3)

**Undecided**

- Li, 2024, Agent Hospital: a simulacrum of hospital with evolvable medical agents. For: The paper says that learning from past cases was previously explored in Agent Hospital through an experience retrieval system, and it gives its own doctor agent a notebook that persists across patients for the same purpose. Against: The paper mentions Agent Hospital only as an earlier exploration of this kind of learning and does not say that it took anything from it; the notebook is also only one of six tools.

**Source not named**

- Simulated clinical environment with patient, measurement and moderator agents: no source named; the case template follows the Objective Structured Clinical Examination (OSCE), for which no reference is given.
- Agent Toolbox as a whole: no source named.

## Connections

- [src-gpt-3-2020](src-gpt-3-2020.md) (evaluates) GPT-3: GPT-3.5, which the paper describes as GPT-3 trained further, also with human feedback, is one of the models tested in the role of the doctor who must reach a diagnosis by talking to a simulated patient.
- [src-llama-2023](src-llama-2023.md) (evaluates) LLaMA: Two later versions of LLaMA, Llama 2 and Llama 3, are among the language models that AgentClinic puts in the role of the doctor, to see how well they reach a diagnosis by talking to a simulated patient.
- [src-cot-2022](src-cot-2022.md) (uses) Chain-of-thought prompting: AgentClinic tests chain-of-thought prompting as a tool that lets its simulated doctor explain its reasoning step by step. It cites the chain-of-thought paper for the version that gives the model one example.
- [src-rag-2020](src-rag-2020.md) (uses) RAG: AgentClinic's simulated doctor can look things up in medical textbooks and on the internet by an adaptive form of retrieval-augmented generation: the model itself decides when to search and for what. The paper cites a survey for the method, not the work that introduced it.
- [src-amie-ddx-2025](src-amie-ddx-2025.md) (compares-with) AMIE: AgentClinic counts AMIE, an AI system that holds diagnostic conversations, among earlier benchmarks and cites another paper on it. These, it says, focus on conversation and leave out images, real-world biases, tool use, several languages and specialist cases.
- [in-context-learning](../concepts/in-context-learning.md) (related) In-context learning: The simulated doctor learns from earlier cases in this way: notes from solved cases are put into its instructions for a new case, while the model itself stays unchanged.
- [medical-agent-evaluation](../comparisons/medical-agent-evaluation.md) (treated-in) Medical agent evaluation: Sets this work beside others on the same question.
- [src-autonomous-medical-agents-2026](src-autonomous-medical-agents-2026.md) (later-work) Towards autonomous medical AI agents: A later paper that takes something from this work into its own.
- [src-clinical-agent-benchmark-2026](src-clinical-agent-benchmark-2026.md) (later-work) Benchmark of agent systems for clinical decisions: A later paper that takes something from this work into its own.
- [src-hetmedagent-2026](src-hetmedagent-2026.md) (later-work) HetMedAgent: A later paper that sets itself beside this work.
- [src-medagentbench-2025](src-medagentbench-2025.md) (later-work) MedAgentBench: A later paper that mentions this work.
- [src-open-medical-vlm-2026](src-open-medical-vlm-2026.md) (later-work) MedGemma: A later paper that takes something from this work into its own.

## Common confusions

- **Static QA versus sequential diagnosis:** the interactive task requires eliciting information and making an open-ended diagnosis; static scores do not substitute for those measurements (pp. 3, 8).
- **A patient simulator versus a human patient:** generated confidence or compliance ratings explore simulated behavior, not actual human perceptions or adherence (pp. 5–6, 9).
- **Memory versus fine-tuning:** storing and retrieving takeaways changes the context available to the doctor; Methods explicitly says this does not update the model's weights (p. 11; [in-context-learning](../concepts/in-context-learning.md)).
- **Experiential memory versus standard RAG:** the authors state that retrieving stored takeaways is distinct from standard RAG, which they describe as retrieving from a static external knowledge base, whereas experiential memory draws on a dynamic memory of solved cases (p. 11).
- **AgentClinic's RAG tools versus the linked RAG paper:** Methods uses RAG in the general sense of retrieving information from a knowledge base to augment an LLM's input during generation, citing a survey (ref. 49, Gao et al.), and implements it as doctor-issued commands of the form "Research [database] [search query]" over internet and textbook databases (p. 11). The linked [src-rag-2020](src-rag-2020.md) page describes a specific fine-tuning recipe that trains a retriever and a generator together; AgentClinic does not cite that paper, and its RAG tools are not that model (pp. 11–12).
- **Zero-shot versus exemplar chain-of-thought:** the paper's CoT tools draw on two cited works, zero-shot CoT without examples (ref. 47, Kojima et al.) and one-shot CoT with one example (ref. 46, Wei et al.); the linked [src-cot-2022](src-cot-2022.md) page covers the exemplar method of Wei et al., not zero-shot CoT. AgentClinic's one-shot variant also differs from that page's fixed per-benchmark exemplar sets: it uses k = 1 example selected by semantic similarity from previously solved cases (p. 10).
- **"Bias-rejection" versus refusing a bias instruction:** the paper describes two different behaviors on p. 4. First, GPT-4 sometimes refused to follow a bias instruction (25 occurrences out of 215 gender-bias dialogues), and the paper notes that this refusal does not mean GPT-4 is free of those biases. Second, the paper reports instances in which "the model", which the passage does not name (the sentence just before it concerns Mixtral-8 × 7B, the rest of the paragraph GPT-4), noted the biased framing provided by the patient agent and explicitly stated its intention to disregard it in favor of objective evidence; it calls this a "bias-rejection" capability, suggests that it may be an emergent property of sophisticated model alignment and safety training, and says that its existence suggests that evaluating cognitive bias in LLMs is more complex than measuring a single susceptibility score (p. 4). Bias-rejection is therefore a model's response to the patient's framing within the dialogue, not a refusal of an instruction in the model's own prompt.
- **Tool use versus clinical action:** a simulated test request is not execution of the corresponding clinical procedure or its real workflow dependencies (p. 9).

## Glossary terms

- **OSCE:** Objective Structured Clinical Examination; the paper uses this format to structure agent case templates (p. 3).
- **Doctor agent:** the evaluated LLM that collects information and proposes a diagnosis (p. 9).
- **Measurement agent:** an LLM interface returning case-conditioned test findings (p. 9).
- **Moderator:** the LLM judge comparing the proposed diagnosis with the reference disease (pp. 9–10).
- **Coverage:** the proportion of relevant case information obtained through patient or measurement interactions (p. 8).
- **Adaptive retrieval:** retrieval whose timing and query are controlled by the doctor agent (p. 11).
- **Experiential memory:** stored successful-case queries and takeaways retrieved into later prompts (p. 11).
- **Cognitive bias:** in the paper's usage, a systematic pattern of deviation from rational judgment, such as recency or anchoring bias (p. 2).
- **Implicit bias:** in the paper's usage, an unconscious association shaped by societal and cultural norms, such as biases based on race, gender, or socioeconomic status (p. 3).

## Quotes

> “these findings should not be interpreted as generalizable to the broader population of clinicians.” — Discussion, p. 8, concerning the small human sample.

## Open Questions

- What uncertainty measure do the ± quantities represent, and what repeated-run or sampling procedure produced them?
- Which tool results, improvement scales, and specialty labels should be used to resolve the inconsistencies disclosed above?
- How much do diagnostic rankings change with a different moderator model or prompt? The paper leaves this sensitivity untested (p. 9).
- How well do simulated patient ratings predict human experience, and how reliable are repeated scalar ratings? The present study does not establish this (pp. 6, 9–10).
- Would lower-contamination cases and an explicit standard RAG-plus-LLM baseline separate retrieval/memorization from interactive reasoning? The Discussion proposes further work on these issues (pp. 8–9).

