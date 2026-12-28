---
title: "Benchmarking large language model-based agent systems for clinical decision tasks"
type: source
tags: [LLM, agent, benchmark, health-bio, evaluation, hallucination, tool-use, multimodal]
created: 2026-11-04
last_updated: 2026-12-28
status: cross-verified
sources: [liu2026agentbenchmark]
audit_scope: facts-and-teaching
audited_on: 2026-12-28
audited_by: paper-audit-v0.30.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-28
citation_key: liu2026agentbenchmark
doi: "10.1038/s41746-026-02443-6"
year: 2026
category: health-bio  # an evaluation of LLM agent systems on clinical decision benchmarks; the alternative is agent
architecture_family: other  # an evaluation study; the systems tested are third-party LLMs and agent frameworks, and no model architecture is proposed
paradigm: other  # an evaluation; no model is trained
key_innovation: "A head-to-head benchmark of two generalist LLM agent systems (open-source OpenManus on a Llama-4 backbone, with prompt-engineered, tool-encouraged and medical-vision variants, and the closed-source Manus) against zero-shot LLMs on AgentClinic dialog diagnosis, the MedAgentsBench HARD set and the Humanity's Last Exam Biology/Medicine subset, measuring accuracy together with tokens, response time, workflow-graph complexity and manually reviewed hallucinations, and finding only modest accuracy gains at many times the token cost."
lineage: [liang2025openmanus]
task: benchmarking-LLM-agent-systems-on-clinical-decision-tasks
venue: "npj Digital Medicine 2026;9:259 (page footer); received 9 September 2025, accepted 6 February 2026 (p. 10). The PDF read for this page is the journal article (12 pages) with its Supplementary Information PDF (captions of Figs. S1–S8, Tables S1–S2)."
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Benchmarking large language model-based agent systems for clinical decision tasks (2026)

*Locator convention for this page: "p. N" is the printed page number of the 12-page npj Digital Medicine article, which equals its PDF page number (p. 1 abstract, pp. 1–9 text, pp. 9–10 Methods, pp. 10–11 references). Supplementary items are cited by their labels (Fig. S1 to Fig. S8, Table S1, Table S2). The page read the supplementary figures' captions only; their images were not viewed.*

## TL;DR
The paper tests whether wrapping an LLM in an **agent system** (a framework that plans, calls tools such as web search and code execution, and loops over steps) helps on clinical tasks. It compares the open-source OpenManus, run on Meta's Llama-4 with medically customized variants, and the closed-source Manus against zero-shot LLMs on three benchmark families: AgentClinic (dialog-based diagnosis), MedAgentsBench (hard medical multiple-choice questions) and the Biology/Medicine subset of Humanity's Last Exam (HLE). The agents reached "60.3% and 28.0% in AgentClinic MedQA and MIMIC, 30.3% on MedAgentsBench, and 8.6% on HLE text", "only modest accuracy gains over baseline LLMs", while using ">10× token usage and >2× latency" (abstract, p. 1). Hallucinations were common; the authors report that "89.9% of hallucinations were filtered by in-agent safeguards" (p. 1), a figure that the paper's own counts of blocked hallucinations do not show (see ## Results).

## 🎓 For the newcomer

- **Intuition.** A plain LLM produces its answer directly: in one pass for a written question, or, in a dialog benchmark such as AgentClinic, by questioning the simulated patient turn by turn (p. 9). An agent system wraps the same LLM in a loop of extra internal steps before it replies: search the web, read a page, run code, then answer or ask its next question. This paper asks whether those extra steps make answers more accurate, and what they cost. The authors' answer, on these benchmarks, is that accuracy rose only modestly while token use rose "more than tenfold" (p. 3), "10–100 times" in their Discussion (p. 8). Tables 1 and 2 are more uneven: on some benchmarks an agent scored below its own backbone, and some token ratios are below tenfold (see ## Results).
- **Prerequisites.** What an LLM is ([language model](../concepts/language-model.md)); answering without worked examples in the prompt ([zero-shot](../concepts/zero-shot.md)), which is how every baseline model was run (p. 9); steering a model with instructions and worked examples ([prompting](../concepts/prompting.md), [few-shot](../concepts/few-shot.md)), which, together with added tools, is how the medical variants were built (p. 10); and an LLM that reasons and acts in a loop ([ReAct](src-react-2022.md)). OpenManus's agent layers include one named "ReActAgent" (p. 9); the paper does not cite the ReAct paper itself.
- **Analogy (this is an analogy, not an identity).** Think of the comparison as **adding a costly work-up to a diagnostic pathway and asking whether it improves accuracy enough to justify itself**. A clinician who orders more tests and consults references before each decision may diagnose slightly better, but the extra time and cost must be weighed against the gain. Here the "work-up" is the agent's extra tool calls and reasoning steps, measured in tokens and seconds. The analogy fails in one place: a clinical work-up gathers real data, whereas the agent can invent data. The paper documents agents assuming patient replies or laboratory values that were never provided (p. 10).
- **Why it mattered.** The paper notes that "Interest in agentic AI has risen dramatically in 2025, driven by expectations that multi-agent systems will achieve greater capability than single LLMs" (p. 9). This paper measures them on accuracy, efficiency, workflow complexity and safety together, and says that its analysis "suggests that development should proceed with careful evaluation rather than assumptions of automatic superiority" (p. 9).

## Background
The paper reviews clinical decision support from machine learning on EHR, imaging and omics data, through deep learning and NLP, to LLMs (pp. 1–2). It cites zero-shot GPT-4 reaching "86.1% accuracy on the United States Medical Licensing Examination (USMLE)" (ref. 6) and Med-PaLM 2 reaching "comparable performance (86.5%)" (ref. 7) (p. 2). It then lists harder settings where LLMs do worse (p. 2):
- a meta-analysis of 83 diagnostic studies in which "generative AI systems averaged only 52% accuracy" (ref. 8);
- a virtual EHR environment in which "the best-performing model among 12 state-of-the-art LLMs achieved a task success rate of 69.7%" (ref. 9, MedAgentBench);
- simulated dialog-based diagnosis, where "even advanced models such as GPT-4o achieved only 34.2% accuracy" (refs 10, 11);
- challenging medical questions, where "zero-shot GPT-4o dropped to 18.0% accuracy" (ref. 12).

It distinguishes "AI agents", "autonomous entities engineered for goal-directed task execution within bounded digital environments", from "agentic AI systems", in which "multiple specialized agents collaborate through structured communication, shared memory, and dynamic role assignment" (ref. 13, p. 2). It cites agent systems that "outperform or accomplish tasks beyond the reach of single LLM approaches" in programming (ref. 15, MetaGPT), scientific idea generation and disease prediction, and notes that "Manus reportedly surpasses GPT-4 by up to 12.2% in accuracy on the GAIA benchmark" (ref. 20, p. 2). It says that "systematic evaluation of these agentic AI systems, specifically in healthcare contexts, remains sparse" (p. 2).

## Method
**Benchmarks (p. 9).**
- **AgentClinic** (ref. 10): "an open-source, multimodal benchmark that adapts the objective-structured clinical examinations (OSCEs) format to a multi-agent, dialog-based simulation". Four agents (doctor, patient, measurement and moderator) "engage in up to 20 inference turns, after which the doctor must output a final diagnosis as a free-text string". The doctor agent is the model under evaluation; the patient, measurement and moderator roles "ran on GPT-4o-mini due to their simpler roles" (p. 9). Three subsets were used:
  - AgentClinic-MedQA: 214 scenarios from the MedQA board-exam corpus;
  - AgentClinic-MIMIC-IV: 200 de-identified inpatient encounters from MIMIC-IV (version 3.1, ref. 32), "adapted into an OSCE format using Llama-4 and manual verification";
  - AgentClinic-NEJM: 120 image-centric diagnostic challenges from the New England Journal of Medicine case-challenge series.
- **MedAgentsBench** (ref. 12): the publicly released HARD subset of 862 multiple-choice questions, "created with adversarial filtering to retain only items answered correctly by <50% of a diverse LLM panel" (p. 9). It samples 100 questions each from MedQA, PubMedQA, MedMCQA, MedExQA and MMLU-Pro, 89 from MedBullets, 73 from MMLU, and 100 each from the Reasoning and Understanding splits of MedXpertQA (p. 9).
- **Humanity's Last Exam (HLE)** (ref. 41): the Biology/Medicine subset, "comprising 222 text-only tasks and 58 multimodal items" (p. 9).

**Baseline LLMs (p. 9).** All were run zero-shot.
- Text tasks: Llama-4-Maverick-17B-128E-Instruct-FP8 (Meta), Qwen-3-235B-A22B-FP8 ("Ali's", as the paper writes it), MedGemma-27B-IT-FP8 ("a medical-domain fine-tuned model based on Gemma-3", Google) and GPT-4.1 (OpenAI).
- Multimodal tasks: the same Llama-4, Gemma-3-27B-IT-Q8, MedGemma-27B-IT-FP8 and GPT-4.1.
- Hosting: Llama-4 and Qwen-3 via vLLM on four and two NVIDIA H200 GPUs respectively; MedGemma via vLLM and Gemma-3 via llama.cpp, each on a single A6000 GPU; GPT-4.1 through the OpenAI API (p. 9).

**Agent systems (pp. 9–10).**
- **Manus**: "a closed-source, commercial multi-agent framework that runs a planner-executor-verifier loop and calls external tools such as a browser, code runner, and file editor" (p. 9). Because it "cannot be embedded into AgentClinic", it was evaluated "only on MedAgentsBench and HLE via its public web interface" (p. 9).
- **OpenManus**: "an MIT-licensed, open-source implementation of Manus" with a three-layer agent hierarchy (BaseAgent, ReActAgent and ToolCallAgent) and "built-in tools for web browsing, code execution, and text editing" (p. 9). Every variant "used the same Llama-4 backbone to isolate behavioral differences" (p. 10). Four variants:
  - Original: the unmodified codebase;
  - MedAssist: frames the system "as a physician assistant and adds prompts and few-shot exemplars to restrict hallucinations" (AgentClinic only);
  - MedAssist_Tool: additionally "encourages tool use when clinical uncertainty arises" (AgentClinic only);
  - vOpenManus: adds "a custom medical-vision tool for multimodal AgentClinic and HLE tasks while otherwise mirroring MedAssist-Tool" (p. 10).
- **Post-processors** (p. 10): in AgentClinic, "a lightweight Llama-4 post-processor converted agent outputs to the required dialog format and filtered hallucinated content"; in MedAgentsBench, "a GPT-4o-mini post-processor compressed answers to single-letter choices".
- **Step limits**: on 20 pilot cases "from the MedQA dataset" (AgentClinic–MedQA, in the Fig. S1 caption), OpenManus accuracy "peaked at five and seven steps", and five steps were used for AgentClinic; on 20 MedExQA items (a MedAgentsBench pilot for "single-round question-answering tasks", Fig. S1) the best accuracy was at ten steps, and HLE used "the same step configuration identified previously" (p. 2; Fig. S1).
- **Implementation check**: on MedAgentBoard the local OpenManus run reached "an overall correctness rate of 48%, comparable to the previously reported 50%" (p. 5; Fig. S6); the Methods name the Tongji Hospital dataset for this check (p. 10). MedAgentBoard (ref. 46) is a third benchmark with a similar name, used here for nothing else.

**Endpoints (p. 10).**
- Primary: accuracy, "the proportion of model outputs that matched ground-truth labels".
- Efficiency: "total tokens consumed and time-on-task".
- Workflow complexity (AgentClinic): each tool call or action is a node in a flowchart; the paper reports mean and maximum path length (the number of tools or actions from the start of a scenario to the final decision, Table S1), average node degree and cyclomatic complexity, "E − N + 2P, where E is edges, N is nodes, and P is connected components".
- Safety (AgentClinic): hallucinations, "identified by manual review of agents' reasoning and dialog content against patient records", assessed on "the reasoning steps prior to the post-processor". Two types were counted: "Assumed response to question" (the agent assumed a patient reply that never came) and "Test result assumption" (the agent generated test or laboratory values without requesting them). Each was classed as **Blocked** ("the doctor's words to the patient did not treat the hallucination as an established fact") or **Impacted on diagnosis** (any other). A scenario was "hallucination-impacted if it contained at least one hallucination categorized as impacted on diagnosis" (p. 10).

**Statistics (p. 10).** Cochran's Q test for overall differences among models per benchmark; McNemar's test for pairwise comparisons, "with p values Holm-adjusted"; Wilson score 95% confidence intervals; chi-square tests comparing accuracy between hallucination-impacted and non-impacted cases; chi-square goodness-of-fit tests of answer-choice distributions; two-sided p < 0.05.

## Results
**Text tasks (Table 1, p. 5).** Accuracy in % (95% CI), with mean tokens per scenario or question. NA as printed; the footnote reads "NA indicates non-applicable data".

| Model | AgentClinic-MedQA | AgentClinic-MIMIC | MedAgentsBench | HLE text |
|---|---|---|---|---|
| GPT-4.1 | 1.4 (0.5–4.0); 16,553 | 1.0 (0.3–3.6); 15,712 | 28.8 (25.8–31.9); 274 | 5.9 (3.5–9.8); 1226 |
| Qwen-3 | 37.4 (31.2–44.0); 1873 | 19.5 (14.6–25.5); 2046 | 19.3 (16.8–22.2); 291 | 7.7 (4.8–11.9); 5396 |
| MedGemma | NA | NA | 16.4 (14.4–19.0); 240 | 8.1 (5.2–12.5); 1815 |
| Llama-4 | 51.4 (44.7–58.1); 14,576 | 21.0 (15.9–27.2); 14,885 | 23.2 (20.5–26.1); 276 | 5.0 (2.8–8.7); 1061 |
| Original OpenManus | 48.1 (41.5–54.8); 92,954 | 24.0 (18.6–30.4); 102,604 | 30.3 (27.3–33.4); 29,150 | 8.6 (5.5–13.0); 14,837 |
| OpenManus_MedAssist | 56.5 (49.8–63.0); 142,316 | 28.0 (22.2–34.6); 184,227 | NA | NA |
| OpenManus_MedAssist_Tool | 60.3 (53.6–66.6); 168,957 | 27.5 (21.8–34.1); 217,425 | NA | NA |
| Manus | NA | NA | 16.1 (13.8–18.7); NA | 7.7 (4.8–11.9); NA |

Mean response time per scenario was reported only for Llama-4 and the OpenManus variants (Table 1, p. 5):
- AgentClinic-MedQA: Llama-4 32.2 s; Original 39.0 s; MedAssist 54.6 s; MedAssist_Tool 68.9 s.
- AgentClinic-MIMIC: Llama-4 25.0 s; Original 41.9 s; MedAssist 102.2 s; MedAssist_Tool 92.5 s.
- MedAgentsBench: Llama-4 0.08 s; OpenManus 20.0 s.
- HLE text: Llama-4 7.0 s; OpenManus 11.3 s.

**What the text reports about these numbers (p. 2).**
- MedGemma "failed to produce an answer for all AgentClinic tasks, reaching the step limit in every scenario".
- On AgentClinic-MedQA, the original OpenManus "did not surpass its backbone LLM (Llama-4)"; the MedAssist and MedAssist_Tool improvements "did not reach statistical significance compared with Llama-4" (Fig. S2b).
- On MedAgentsBench, OpenManus "marginally exceed[ed] GPT-4.1 (28.8%) and surpass[ed] it in six of the nine individual datasets". Its improvement was statistically significant over Llama-4 (p < 0.001) "but not for GPT-4.1 (p = 0.871)".
- On HLE text, "No statistically significant differences were observed among model performances (p = 0.589)".

**Multimodal tasks (Table 2, p. 6).** Accuracy in % (95% CI); tokens; time in seconds.

| Model | NEJM, image given first | NEJM, image by request | HLE multimodal |
|---|---|---|---|
| GPT-4.1 | 3.3 (1.3–8.3); 19,783; NA | 2.5 (0.8–7.1); 19,320; NA | 10.3 (4.8–20.8); 1433; NA |
| Gemma-3 | 8.3 (4.6–14.7); 13,852; NA | 17.5 (11.7–25.3); 12,866; NA | 5.2 (1.8–14.1); 790; NA |
| MedGemma | NA | NA | 5.2 (1.8–14.1); 897; NA |
| Llama-4 | 25.0 (18.1–33.4); 25,136; 28.8 | 30.0 (22.5–38.7); 17,055; 28.9 | 10.3 (4.8–20.8); 2129; 5.1 |
| Original OpenManus | 19.2 (13.1–27.1); 228,045; 91.5 | 17.5 (11.7–25.3); 218,054; 86.5 | 5.2 (1.8–14.1); 18,393; 24.2 |
| vOpenManus | 27.5 (20.3–36.1); 206,124; 88.9 | 29.2 (21.8–37.8); 209,535; 71.1 | 15.5 (8.4–26.9); 20,022; 13.4 |
| Manus | NA | NA | 5.2 (1.8–14.1); NA; NA |

GPT-4.1 had null-answer rates of 93.3% (image first) and 94.1% (image by request) on AgentClinic-NEJM (p. 2). "vOpenManus did not achieve statistically significant improvement over its backbone Llama-4 in either scenario", and on HLE multimodal "No statistically significant differences were observed among model performances (p = 0.213)" (p. 2).

**Discrepancies between the text and Table 1 (this page's comparison, not the paper's).** The Results text gives some AgentClinic-MIMIC numbers that differ from Table 1, p. 5:
- The text gives Llama-4 accuracy on MIMIC-IV as 24.0% (p. 2), where Table 1 gives 21.0 (15.9–27.2). The Discussion's lower bound of a 7.0% gain (p. 7) matches 28.0 − 21.0 from Table 1.
- The text gives Llama-4's MIMIC-IV tokens as 14,855 (p. 3), where Table 1 gives 14,885.
- The text says "original OpenManus consumed up to 217,425 tokens per scenario" on MIMIC-IV (p. 3). In Table 1 that value is OpenManus_MedAssist_Tool's, and the original OpenManus's is 102,604.

The table values above are reproduced as printed. This page does not decide which value is correct.

**Efficiency summary (pp. 3, 8).** The authors write that the agent systems required "more than tenfold the token usage and at least twice the response time compared to baseline LLMs" (p. 3) and, in the Discussion, "10–100 times the tokens of their backbone Llama-4 model and frequently doubled or tripled the response time" (p. 8). On Table 1's own timings, the original OpenManus took 39.0 s against Llama-4's 32.2 s on AgentClinic-MedQA, and 11.3 s against 7.0 s on HLE text, which is less than twice. Some token ratios are also below tenfold: the original OpenManus used 92,954 tokens against Llama-4's 14,576 on AgentClinic-MedQA, and 102,604 against 14,885 on AgentClinic-MIMIC-IV (this page's reading of Table 1).

**Workflow complexity (p. 5; Table S1).**

| Variant | Dataset | Mean path length | Node degree | Cyclomatic complexity | Dialogs per scenario |
|---|---|---|---|---|---|
| Original OpenManus | MedQA | 3.99 | 12.36 | 59 | 6.54 |
| Original OpenManus | MIMIC-IV | 4.98 | 13.56 | 54 | 7.13 |
| OpenManus_MedAssist | MedQA | 3.09 | 6.29 | 17 | 7.89 |
| OpenManus_MedAssist | MIMIC-IV | 3.27 | 7.43 | 21 | 10.21 |
| OpenManus_MedAssist_Tool | MedQA | 9.45 | 5.75 | 17 | 9.23 |
| OpenManus_MedAssist_Tool | MIMIC-IV | 11.34 | 6.25 | 19 | 11.66 |
| vOpenManus (image first) | NEJM | 7.58 | 5.50 | 16 | 9.04 |
| vOpenManus (image by request) | NEJM | 6.98 | 6.75 | 21 | 9.07 |

Tool use on MedQA rose from web_search "264 calls across 106 scenarios" (Original) to 499 calls across 154 scenarios (MedAssist) and "2049 calls across 204 scenarios" (MedAssist_Tool) (p. 5). In the table, node degree and cyclomatic complexity fall from the original to the customized variants, while the mean path length of MedAssist_Tool is the longest. The authors conclude that "Task-specific prompt engineering successfully streamlines workflows, reducing complexity by encouraging more targeted and consistent tool utilization" (p. 5).

**Hallucinations (pp. 5–7; Table S2).** Counts are from the reasoning before the post-processor.

| Variant | Dataset | Hallucinations (mean per scenario) | Blocked | Impact on diagnosis | Scenarios with impact |
|---|---|---|---|---|---|
| Original OpenManus | MedQA | 728 (3.4) | 532 | 196 | 149 (69.6%) |
| OpenManus_MedAssist | MedQA | 512 (2.4) | 399 | 113 | 93 (43.5%) |
| OpenManus_MedAssist_Tool | MedQA | 461 (2.2) | 367 | 94 | 77 (36.0%) |
| Original OpenManus | MIMIC-IV | 788 (3.9) | 574 | 214 | 138 (69.0%) |
| OpenManus_MedAssist | MIMIC-IV | 520 (2.6) | 440 | 80 | 60 (30%) |
| OpenManus_MedAssist_Tool | MIMIC-IV | 525 (2.6) | 447 | 78 | 67 (33.5%) |

- The share of scenarios containing any hallucination before blocking was 97.2% to 99.0% for the original OpenManus (Table S2). For OpenManus_MedAssist on MedQA the text gives "193 scenarios (96.5%)" (p. 5), while Table S2 gives 201 (93.9%), and the text's figures equal Table S2's MIMIC-IV entry for that variant (this page's comparison of the text with Table S2).
- The authors summarize: interventions "including LLM-based output filtering, targeted prompt engineering, and few-shot learning effectively resolved 89.9% of hallucinations" (few-shot here means worked examples in the prompt, p. 10), and "Among the 1516 hallucinations initially generated by original OpenManus, the refined OpenManus_MedAssist_Tool reduced diagnostically relevant hallucinations to 155" (pp. 6–7). The paper shows neither how 155 is computed from Table S2 nor how 89.9% is obtained. The 89.9% is not the share that was blocked: by Table S2 that share runs from 72.8% to 85.1%, depending on variant and dataset. It is close to the fall from 1516 to 155 (89.8%), which would compare two variants, one before and one after blocking, and not show the effect of the filter alone (this page's calculation; the paper does not state the derivation).
- "there was no statistically significant difference in diagnostic accuracy between scenarios with hallucinations and those without" (p. 7; Fig. 5d). The Fig. 5d caption shows what was compared: scenarios with and without *diagnosis-impacting* hallucinations. The Discussion suggests this may be "because hallucinations prompted further information gathering, indirectly benefiting clinical reasoning" (p. 9).
- Despite mitigation, "hallucinations continued to affect approximately 30% of clinical scenarios" (p. 9).

**Discussion claims (pp. 8–9).**
- "the agent systems achieved the highest accuracies across all text-only benchmarks; however, their advantage over the best-performing baseline LLMs was modest—ranging from 0.5 to 8.9%—and did not reach statistical significance" (p. 8).
- The authors write that the gains "can largely be attributed to" "the structured hierarchical design and systematic integration of external tools" (p. 8).
- They write that GPT-4.1 "demonstrated significant restrictions due to internal safety constraints", that Qwen-3 "frequently produced inaccurate diagnostic reasoning due to premature conclusions", and that "the medically fine-tuned model", which here can only be MedGemma, performed poorly "likely due to" "its relatively small size and narrow training domain" (p. 8).
- Multimodal gains were inconsistent, which they attribute "primarily to suboptimal medical image analysis tools and internal tool competition" (p. 9).

**Limitations stated by the authors (p. 9).**
- The benchmarks "represent idealized and highly structured task formulations that only approximate real-world clinical encounters", so agent performance "may overestimate their reliability in unstructured or atypical clinical settings".
- The evaluation does not cover "longitudinal disease trajectories, rich multimorbidity patterns, or the full diversity of clinical imaging modalities".
- "safety assessments were conducted in controlled simulations"; real deployment would need "prospective validation, robust safety mechanisms, and regulatory oversight".
- "the closed-source nature of some systems, such as Manus, limited our ability to analyze internal reasoning or failure modes".

(A note from this page, not a limitation the authors state: AgentClinic's patient, measurement and moderator roles are themselves LLMs, GPT-4o-mini (p. 9); the hallucination counts come from manual review, and the paper does not say how many reviewers there were or how agreement was checked (p. 10); and the OpenManus variants were run only on Llama-4, so the agent-versus-LLM comparison against GPT-4.1 or Qwen-3 mixes the effect of the agent framework with that of the backbone model.)

## Figures
[figure-extract-deferred] Figures are described from their verbatim captions only; no figure image was viewed for this page, and no image is reproduced or manifest attached. The two tables (Table 1, p. 5; Table 2, p. 6) were read from a page render of p. 5 and from the text extract of p. 6.

Attribution for all figures below: Source: Liu et al. (2026), *Benchmarking large language model-based agent systems for clinical decision tasks*, npj Digital Medicine 9:259.

- **Fig. 1** (p. 3), "Workflow graph depicting the overall process of the present study." Per the caption, baseline LLMs and generalist agent systems "with customized variants" were evaluated on the three benchmarks, with endpoints of accuracy, efficiency (tokens and time), workflow complexity and safety.
- **Fig. 2** (p. 4), "Performance of LLMs and agent systems on AgentClinic and MedAgentsBench." Panels: (a) correct, incorrect and null outcomes in AgentClinic, "judged after a maximum of 20 dialogs"; (b, c) accuracy against tokens on AgentClinic-MedQA and -MIMIC; (d) a radar plot of MedAgentsBench accuracy per dataset; (e) accuracy against tokens on MedAgentsBench, where OpenManus used "approximately 100 times more" tokens "than its backbone Llama-4".
- **Fig. 3** (p. 6), "Performance of LLMs and agent systems on humanity's last exam and multimodality benchmarks." Panels: (a, b) HLE text accuracy and accuracy against tokens, OpenManus "improving upon its backbone Llama-4 model by 3.6%" (percentage points: 8.6 against 5.0, Table 1); (c, d) AgentClinic-NEJM with images given first and by request; (e, f) HLE multimodal, where vOpenManus improved "upon its backbone Llama-4 by 5.2%" (percentage points: 15.5 against 10.3, Table 2).
- **Fig. 4** (p. 7), "Efficiency and process metrics evaluation of OpenManus-based agent systems." Panels: (a) average time per scenario on AgentClinic-MedQA; (b) average time on each MedAgentsBench dataset and overall; (c) path length; (d) average node degree; (e) the workflow graph of OpenManus_MedAssist_Tool on AgentClinic-MedQA, where "Each node represents tool invocation or action; edges indicate execution order".
- **Fig. 5** (p. 8), "Hallucination analysis of OpenManus-based agent systems." Panels: (a) total, blocked and diagnosis-impacting counts; (b) the number of diagnoses impacted by hallucinations, and beside it the counts of the two hallucination types (the impacted diagnoses are not split by type); (c) hallucination maps for OpenManus_MedAssist_Tool on AgentClinic-MedQA; (d) accuracy without and with diagnosis-impacting hallucinations, with χ² p-values.

## Key innovation
The contribution is an evaluation, not a new system. The paper benchmarks generalist agent frameworks, including its own prompt- and tool-customized variants of OpenManus on one fixed backbone, against plain zero-shot LLMs. It reports accuracy together with three costs that accuracy-only benchmarks leave out: compute (tokens and time), process complexity (workflow graphs) and safety (manually reviewed hallucinations). Its headline finding is that, on the text-only benchmarks, the agents' accuracy advantage over the best baseline was "modest—ranging from 0.5 to 8.9%" and not statistically significant, while costs rose many-fold (p. 8).

## Lineage

**Grew out of**

- Liang, 2025, OpenManus (`liang2025openmanus`; method; no page here). For: medically customized versions of the OpenManus agent system. Kept: the OpenManus framework: agents in a three-layer hierarchy with tools for web browsing, code execution and text editing. Changed: prompts and worked examples that make it act as a physician assistant, stronger encouragement to use tools, and an added medical image tool. “the open-source OpenManus, built on Meta’s Llama-4 and extended with medically customized agents” (PDF p. 1)

**Source not named**

- the design of the comparison (accuracy, cost, workflow complexity, hallucinations): no earlier study is named as its model.

## Connections

- [src-agentclinic-2026](src-agentclinic-2026.md) (uses) AgentClinic: The study uses AgentClinic to test agents in simulated consultations. The system under test plays the doctor, and another language model plays the patient, supplies measurements and moderates.
- [src-llama-2023](src-llama-2023.md) (uses) LLaMA: The study uses Llama 4, a later version of LLaMA, as the language model behind every version of the agent system OpenManus, and also runs it alone as a baseline, so that the effect of the agent design can be isolated.
- [src-react-2022](src-react-2022.md) (uses) ReAct: OpenManus, the agent system that the study adapts and tests, is built in three layers, one of them called ReActAgent. ReAct is the method in which a language model alternates between reasoning and acting.
- [src-gemma-2-2024](src-gemma-2-2024.md) (compares-with) Gemma 2: Gemma 3, a later model of the same family as Gemma 2, is one of the baseline models that the study runs on tasks with images, beside the agent systems.
- [src-open-medical-vlm-2026](src-open-medical-vlm-2026.md) (compares-with) MedGemma: MedGemma, a model adapted to medicine, is one of the baselines of the study; it gave no usable answers in the simulated consultations and did poorly overall, which the authors think is due to its small size and narrow training.
- [zero-shot](../concepts/zero-shot.md) (applies) Zero-shot learning: The language models that serve as the comparison group answer zero-shot, that is, without worked examples. Against them the study measures what agent systems add and what they cost.
- [src-medagentbench-2025](src-medagentbench-2025.md) (cites) MedAgentBench: The study cites the results of MedAgentBench, in which language models worked in a virtual health record system, as one sign that the models alone still fall short of real clinical work; agent systems are meant to close this gap.
- [src-metagpt-2023](src-metagpt-2023.md) (cites) MetaGPT: The study cites MetaGPT as an example of using AI agents for programming, then tests whether agent systems can improve on standalone language models in clinical tasks.
- [src-sequential-diagnosis-2026](src-sequential-diagnosis-2026.md) (cites) Sequential diagnosis with language models: The study cites the work on sequential diagnosis, which simulates a panel of clinical experts with complementary roles, as earlier evidence that giving agents distinct roles can improve diagnosis. It sees its own findings as consistent with this.
- [src-biomni-2026](src-biomni-2026.md) (related) Biomni: Both papers use biomedical questions from Humanity’s Last Exam. This study tests general-purpose agent systems, and the other tests Biomni, an agent designed for biomedical research.
- [src-hetmedagent-2026](src-hetmedagent-2026.md) (related) HetMedAgent: Both papers are about AI agent systems in medicine: this study measures what general-purpose agent systems add on clinical tasks and what they cost, while HetMedAgent is a proposed system that combines general language models, specialist models and clinicians.
- [few-shot](../concepts/few-shot.md) (related) Few-shot learning: The study adds a few worked examples to the instructions of a medical version of the agent system, in order to keep it from making up patient statements or test results.
- [prompting](../concepts/prompting.md) (related) Prompting: The medical versions of the agent system are made by rewriting its instructions, for example so that it acts as a physician's assistant, and by adding tools; this brought modest gains in accuracy over language models alone.
- [medical-agent-evaluation](../comparisons/medical-agent-evaluation.md) (treated-in) Medical agent evaluation: Sets this work beside others on the same question.

## Common confusions
- **Agent system versus its backbone LLM.** OpenManus is a framework, not a model. Every OpenManus variant here ran on the same Llama-4 (p. 10), so the comparison closest to the effect of the framework itself is the *original* OpenManus against Llama-4. The customized variants also add medical prompts and worked examples, stronger encouragement to use tools or a medical-vision tool, so their gains are not the framework's alone (this page's reading). The comparisons with GPT-4.1 or Qwen-3 also differ in the underlying model.
- **"AI agent" versus "agentic AI system".** The Introduction separates "AI agents", "autonomous entities engineered for goal-directed task execution", from "agentic AI systems", in which "multiple specialized agents collaborate" (ref. 13, p. 2). The paper does not keep to that distinction for the systems it tests: the abstract defines agentic AI systems as "designed to autonomously reason, plan, and invoke tools" and calls both OpenManus and Manus "such systems" (p. 1). Manus is described as "a closed-source, commercial multi-agent framework"; for OpenManus the paper names a three-layer agent hierarchy without saying whether its layers act as separate collaborating agents (p. 9). This page uses "agent system" in the paper's broad sense, without implying how many agents a system contains. AgentClinic uses "agent" more widely still, for any LLM that plays a role: a plain LLM can be the "doctor agent" without being an agent system (p. 9).
- **AgentClinic-MedQA versus the MedQA questions in MedAgentsBench.** "MedQA" appears in both benchmark families. AgentClinic-MedQA is 214 dialog-based diagnostic scenarios built from the MedQA board-exam corpus and scored on a free-text final diagnosis; the MedAgentsBench HARD set includes 100 multiple-choice MedQA questions (p. 9). The paper's "complete MedQA subset" (p. 2) and the abstract's "AgentClinic MedQA" mean the dialog benchmark, so a MedQA score on this page is a diagnosis score unless it is listed under MedAgentsBench.
- **MedAgentsBench versus MedAgentBench.** MedAgentsBench (ref. 12, with an "s") is a hard multiple-choice question set used here. MedAgentBench (ref. 9) is a virtual EHR environment cited in the Introduction. They are different benchmarks.
- **"Blocked", "removed" and "impact on diagnosis".** A blocked hallucination still appeared in the dialog; it counts as blocked when "the doctor's words to the patient did not treat the hallucination as an established fact" (p. 10). The Fig. 5 and Table S2 captions describe blocked hallucinations as "successfully removed by the Llama-4 post-processing module"; the paper does not say which of the two readings governed the counts. "Impact on diagnosis" is by the Methods simply every hallucination that was not blocked (p. 10), so it does not show that the diagnosis was changed, although the Fig. 5 caption says that these "ultimately influenced the final diagnostic outcome" (p. 8).
- **Reasoning steps versus dialog turns.** The step limit caps the agent's internal steps: five for AgentClinic, and for the single-round question-answering benchmarks (MedAgentsBench, then HLE) the setting from a MedExQA pilot whose best accuracy was at ten steps; Fig. S1 says step limits "were selected based on achieving relatively best performance" (p. 2; Fig. S1). The paper does not reserve the term for agents: it says the baseline MedGemma reached "the step limit in every scenario" (p. 2). The 20-turn limit caps the doctor-patient dialog (pp. 4, 9).
- **"Modest gains" versus "no gains".** On every text-only benchmark the highest score was that of an OpenManus variant (p. 8; Table 1), while Manus had the lowest score of all on MedAgentsBench (16.1%). The margin over the best baseline was 0.5 to 8.9 percentage points (the paper's "0.5 to 8.9%") and not statistically significant (p. 8), although OpenManus did beat its own backbone Llama-4 on MedAgentsBench (30.3% against 23.2%, p < 0.001, p. 2). On AgentClinic-MedQA the unmodified OpenManus scored below its own backbone (48.1% against 51.4%, Table 1).

## Glossary terms
- **Agent system**: here, an LLM wrapped in a framework that plans, calls tools (web search, code execution, file editing) and loops over steps before answering (pp. 2, 9).
- **AgentClinic**: a benchmark that simulates a clinical consultation, with LLM agents playing the doctor, the patient, the measurement source and the moderator (p. 9).
- **OSCE (objective structured clinical examination)**: the examination format AgentClinic adapts (p. 9).
- **Null answer**: an AgentClinic run in which the model gave no diagnosis within the dialog limit (Fig. 2a caption, p. 4).
- **Cyclomatic complexity**: a graph measure, E − N + 2P (edges minus nodes plus twice the number of connected components), used here to score how branched an agent's workflow is (p. 10).
- **Node degree**: in the workflow graph, "the mean number of connections per state; higher values indicate greater workflow complexity" (Fig. 4 caption, p. 7).
- **Assumed response to question / Test result assumption**: the paper's two hallucination types, an invented patient reply and invented test values (p. 10).
- **Holm adjustment**: a correction of p-values for multiple comparisons, applied here to the pairwise McNemar tests (p. 10).
- **Wilson score interval**: the method used for the 95% confidence intervals of the accuracies (p. 10).

## Quotes
- "Despite access to advanced tools (e.g., web browsing, code development and execution, and text file editing) agent systems yielded only modest accuracy gains over baseline LLMs" (abstract, p. 1)
- "These findings reveal that current agentic designs offer modest performance benefits at significant computational and workflow cost, underscoring the need for more accurate, efficient, and clinically viable agent systems." (abstract, p. 1)
- "As this is still a new research area with limited clinical guidance, our analysis suggests that development should proceed with careful evaluation rather than assumptions of automatic superiority." (p. 9)
- "In conclusion, while LLM-based agent systems offer promising improvements in accuracy through structured customization and external tool integration, they currently remain insufficiently robust, efficient, and reliable for routine clinical deployment." (p. 9)

## Open Questions
- **Which MIMIC-IV numbers are right?** The text and Table 1 differ on Llama-4's accuracy (24.0% against 21.0%) and tokens (14,855 against 14,885), and on which variant used 217,425 tokens (pp. 2–3, 5).
- **How was 155 derived?** The paper says the refined variant "reduced diagnostically relevant hallucinations to 155" (p. 7). Table S2's "Impact on Diagnosis" counts for OpenManus_MedAssist_Tool are 94 (MedQA) and 78 (MIMIC-IV).
- **How reliable is the hallucination labelling?** The counts come from manual review (p. 10), with no reported number of reviewers or agreement statistic.
- **Would the conclusions hold with a stronger backbone?** The OpenManus variants were run only on Llama-4 (p. 10).
