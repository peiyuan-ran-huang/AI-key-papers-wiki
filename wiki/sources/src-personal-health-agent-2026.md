---
title: "The anatomy of a personal health agent"
type: source
tags: [LLM, agent, multi-agent, personal-health, wearables, health-coaching, tool-use, evaluation]
created: 2026-11-07
last_updated: 2026-12-27
status: cross-verified
sources: [heydari2026personalhealthagent]
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.29.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
citation_key: heydari2026personalhealthagent
doi: "10.1038/s41586-026-11161-8"
url: "https://www.nature.com/articles/s41586-026-11161-8"
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "A user-centred personal-health agent architecture coordinates data analysis, health-domain reasoning and coaching through dynamic specialist assignment, self-query reflection and conversational memory, evaluated both separately and as an integrated system."
lineage: [fodor1983modularity, hettema2005motivational, yao2023react]
task: personal-health-assistance
venue: "Nature 659, 197–207 (2026); published online 21 October 2026"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# The anatomy of a personal health agent (2026)

## TL;DR

Heydari and colleagues develop a Personal Health Agent (PHA) that coordinates three specialist agents: a data science agent, a health domain expert agent and a health coach agent. Its orchestrator selects which agent should lead and assigns any supporting agents; before a response is finalized, the system checks whether existing data can answer remaining questions, and the orchestrator keeps a memory of the conversation. The evidence concerns benchmark performance and short-term conversation quality; the authors describe the PHA as a research prototype for consumer wellness, “not a diagnostic or clinical triage system”, and sustained health benefits remain untested.

## 🎓 For the newcomer

- **Intuition.** “Why am I sleeping badly, and what could I change?” contains different jobs. One component must calculate patterns in the person's records; another must relate those patterns to health knowledge; another must understand the person's goals, constraints and preferences. PHA gives these jobs separate agents. For a health question it chooses the agent that leads, asks others to contribute where they are needed, and presents one answer. The orchestrator can check the records again instead of asking the user for information already available.
- **Prerequisites.** [Language models](../concepts/language-model.md) generate the text; [prompting](../concepts/prompting.md) specifies the specialists' roles. [ReAct](src-react-2022.md) is useful background for alternating reasoning with tool calls, and [Self-Refine](src-self-refine-2023.md) for revisiting an initial output.
- **Analogy — explicitly an analogy, not an identity.** Imagine a research meeting in which an analyst checks wearable-data summaries, a domain researcher checks their interpretation and a behavioural researcher asks which changes a participant could realistically make. A chair combines the contributions and sends unanswered questions back to the appropriate person. This illustrates division of labour and coordination; it does not give the simulated specialists a clinician's competence, responsibility or validation.
- **Why it mattered in this paper.** The contribution connects empirically identified user needs to an explicit modular design and tests each specialist as well as the integrated architecture. It offers a reusable research system and evaluation framework, rather than evidence that adding agents automatically improves health outcomes.

## Background

The paper distinguishes four critical user journeys (CUJs): general health knowledge, personal-data interpretation, wellness advice and symptom assessment. The design process combines 1,370 de-identified consumer queries, survey responses from 555 Fitbit Labs users and a workshop with 14 experts across user experience, product, research and engineering. These are design inputs, not a clinical trial of the final PHA. (Main text, pp. 197–199; Methods, “User-centred design of the PHA”; SI §§A.1–A.2.)

The problem is to combine numerical reliability, factual grounding and open-ended coaching without losing a coherent conversation. Prior personal-health systems and general LLMs provide context and comparators; the paper does not claim its particular collaboration pattern is universally optimal.

The evaluation uses WEAR-ME, a study with n = 1,165 participants linking wearable records, questionnaires and blood tests. Working with clinicians, the authors identified the ten most common health profiles among the participants and randomly selected five individuals for each, which gives 50 evaluation personas. These personas combine real quantitative records with constructed contextual narratives and goals. Role-playing a persona is distinct from measuring benefit to a participant acting as themselves. In the live studies participants were matched to personas by health condition; the authors state that this cannot eliminate perspective-taking bias, and that the Fitbit-centric data limit generalizability to other devices; they call for evaluation across devices, languages, literacy levels and demographic groups, including older adults and people with disabilities. The study was funded by “Alphabet Inc. and/or a subsidiary thereof”, and most authors are declared to be current or former employees of Alphabet, the paper's short name for these. (Main text, “Limitations and conclusion”, Funding, Competing interests; Methods, “Real-world wearable and health data”; SI §B.)

## Method

### System and base models

PHA is an agentic system built around existing LLMs, rather than a newly trained base model. Main experiments use the Gemini 2 family (Flash/Pro); supplementary experiments examine other backbones (GPT-4.1, GPT-4o, GPT-5 mini and Claude Sonnet 4.5) for the DS and DE scaffolds. `architecture_family: other` and `paradigm: other` describe this system-level contribution, not a claim that its underlying LLMs lack a neural architecture. (Methods, “Choice of base language model”; SI §§C.5.3, D.3.3.)

### Data science (DS) agent

The DS agent first turns an open-ended query into a natural-language analysis plan, then generates and executes Python code in a sandbox. The plan specifies variables, timeframes, transformations, missingness/data sufficiency and statistical procedures. Execution failures feed an iterative code-repair loop. Table schemas cover daily summaries, individual activities and population percentiles; prompts and example tests are supplied in SI §§C.1–C.3.

The question in Fig. 2a, “Do I get more deep sleep the days that I stay more active?”, shows why the plan matters: in this page's own reading, each day's activity must be set beside the right night's sleep. The planning prompt gives a related example of such a step, in the other direction: shifting the minutes of sleep by one day to align them with the next day's steps (SI §C.2.2). A successful execution also differs from a scientifically appropriate statistical analysis. The supplementary discussion acknowledges weaknesses in distributional reasoning, joins and code-generation efficiency. (Main Fig. 2; SI §G.1.)

### Health domain expert (DE) agent

The DE agent reasons about the question, investigates with tools and examines whether its answer is supported. Tools include web search, the NCBI API, DataCommons and a Python sandbox. Inputs can include contextual text, structured wearable data and laboratory-result PDFs; where the paper speaks of medical records, in this study these are blood test results only (main text, p. 198). Its evaluations separately assess medical multiple-choice questions, differential-diagnosis lists, contextualized answers and multimodal summaries. Retrieval and citation access are mechanisms for grounding; they do not guarantee correct or safe advice. (Main Fig. 3; Methods, “DE agent development”; SI §§D.1–D.3.) The supplementary discussion reports incomplete reasoning chains in 8.5% of interactions, vulnerability to conflicting information from web search, and a risk that contextualized recommendations rely on stereotypes or on medical research that has underrepresented some demographic groups (SI §G.2).

### Health coach (HC) agent

The HC design separates personalized coaching from modules deciding when to recommend an action and when to conclude. It elicits goals, reasons, constraints, preferences and prior attempts; its prompts draw on motivational interviewing. The evaluation uses instruments covering usability, working alliance, motivational interviewing and SMART goal setting, alongside expert coaching rubrics. These are ratings of the interaction, not observed changes in behaviour. (Main Fig. 4; SI §§E.1–E.3.)

### Orchestration and comparators

The orchestrator identifies the user's need, assigns a main agent and any supporting agents, rephrases their questions and combines the responses. Before the response is finalized, a **self-query reflection** step checks the synthesized information for coherence, completeness and accuracy, using the available health data instead of asking the user for data the system already has. The paper describes the step in three ways. The overview in Methods says that the orchestrator “reflects and iterates” on the answer; step 3 of Methods gives the check to the main agent; the prompt in SI §F.1.4 asks whether further questions to the supporting agents could improve the response, with the stated goal of not asking the user what the personal data can already answer, and does not mention accuracy. After each turn, the orchestrator updates a memory module that logs insights from each agent, user-stated goals, identified barriers and preferences. The paper discusses persistence as a design capability; its evaluation does not establish effective long-term support. (Methods, “PHA development: multi-agent collaboration”, steps 1–4; prompts in SI §§F.1.1–F.1.4.)

The integrated comparisons hold the base-model family and persona-data access constant. The single-agent baseline is the authors' re-implementation of the personal health insights agent (PHIA) from prior work by Merrill et al. (ref. 2), which uses a ReAct framework; the parallel baseline gives the same query to all three specialists independently and synthesizes their outputs. PHA instead selects a workflow and permits follow-up interactions among specialists. Thus the comparison addresses these implemented architectures, not all possible single-agent or multi-agent systems. (Methods; SI §§F.1.5–F.1.6.)

### Evaluation and statistical interpretation

The paper evaluates 11 benchmark tasks, reporting more than 7,000 annotations and 1,350 h of evaluation effort. Specialist studies and integrated-system studies have different participants, raters and units of analysis; these numbers are not one clinical cohort.

Integrated human evaluations include live role-play by 45 end users, expert review of those conversations and 150 synthesized conversations from the 50 personas and three systems, in which a base Gemini 2.5 Flash model, instructed with each persona's data, background and goals, played the user. The scaled scripts are rated by a separate cohort of 20 end users, “end-user generalist evaluators” in the paper's words (the word does not mean general practitioners here), and by five health experts (three specializing in fitness, one in nutrition and one in sports). The live-task expert panel has three health-coaching experts (two specializing in fitness and one in sleep). (Main Fig. 1c; Methods; SI §§F.2–F.3.)

For multi-system rubric scores, Methods specifies GLMMs with a log link, a fixed system effect and rater/conversation random effects where applicable. The SI captions of the integrated-system rubric tables instead name a GLMM “with Gamma link function”, and binary-rubric tables such as SI Table S16 use a binomial GLMM. Pairwise contrasts within a rubric use Tukey adjustment; the SI table captions explain an additional across-rubric Holm–Bonferroni robustness check. Comparative rankings use Friedman tests followed by paired Wilcoxon tests with Holm–Bonferroni correction. Tests are two-sided. Values after ± below are the reported standard errors unless a cited source explicitly says otherwise; they must not be read as 95% confidence intervals. The page preserves source values rather than deriving missing intervals or refitting the analyses.

## Results

### Specialist capabilities

| Evaluation | Reported result | Scope and locator |
|---|---|---|
| DS analysis planning | 75.6 ± 1.4% for DS versus 53.7 ± 1.8% for base Gemini; P < 0.001, r = 0.925 (rank-biserial correlation, an effect size). The dimension for statistical tests did not improve (79.8 ± 2.5% versus 81.3 ± 2.0%, P = 0.630) | SI Table S6 reports 99 queries (main Fig. 1c instead gives the scale as 354 plans for each of the two conditions), with points awarded against its rubric by the paper's LLM autorater (see Evidence boundaries); these are plan-quality scores, not probabilities of correct clinical advice. |
| DS data availability | 66.5 ± 3.7% versus 5.3 ± 1.6%; P < 0.001, r = 0.992 | SI Table S6; a particularly large improvement in checking whether there are enough data for the analysis (Methods calls this dimension “data sufficiency”). |
| DS code errors | Total errors 24.3 ± 3.3% (42/173) versus 41.6 ± 3.7% (72/173); χ² = 26.3, P < 0.001 | SI Table S7; 173 tests across 25 query–plan pairs. Data-handling errors are 11.0 ± 2.4% (19/173) versus 25.4 ± 3.3% (44/173). The main text (p. 200) gives the agent's 75.5 ± 3.3% pass rate as that of the first attempt, rising to 79.0% after up to five self-correction trials; SI §G.1 instead speaks of 75.5% “at the end”. |
| DE multiple-choice questions | Overall 0.836 ± 0.008 versus 0.818 ± 0.008; P = 0.002, odds ratio 1.667 | SI Table S12; 2,145 questions (main Fig. 1c) from four curated question datasets (Methods, DE agent task 1). Of the four fields, only the fitness questions (“Activity” in the table) show a gain that the test supports by itself (0.897 against 0.862, P < 0.001); sleep (P = 0.165), cardiology (P = 0.791) and endocrinology (P = 0.216) do not. |
| DE differential diagnosis | Top-1 accuracy 46.1% versus 41.4% for the DDx comparator | SI §D.3.2 and Fig. S4; 2,000 recruited, 1,511 cases after input filtering according to that caption (main Fig. 1c also gives 1,511), while the running text (main p. 201) and the body of §D.3.2 speak of 2,000 cases. The released CSVs and cross-model table use another count; see Open Questions. The comparator is the authors' own re-implementation, on Gemini 2.0 Pro, of the agent for differential diagnosis (DDx) of ref. 4 (main p. 201; see Connections). The system published in ref. 4, AMIE, was a fine-tuned PaLM 2, so this is not a comparison with that system (this page's remark, from the wiki's page on AMIE, linked under Connections). An LLM autorater judged where the correct diagnosis appeared in each ranked list (see Evidence boundaries). The ground truth is the diagnosis participants reported having received, and the autorater prompt says to account for “synonyms related conditions” and that names need not match perfectly (Methods; SI §D.1.4). This retrospective benchmark is not diagnostic deployment validation. |
| DE personalized answers | Trustworthiness rubric 96.9 ± 0.8% versus 38.7 ± 3.3%; P < 0.001, β = 6.873 | SI Table S16 (binomial GLMM); 17 end-user raters. This rubric concerns verifying cited statistics, rather than a global safety rate. In the same table, groundedness in data (whether the answer uses the personal details in the query, not whether sources support it) is lower for the agent than for base Gemini (95.6 ± 1.3% versus 98.6 ± 0.9%, P < 0.001), whereas the main text calls relevance and groundedness “comparable across systems”; the table's agent column is headed “DS Agent” (see Open Questions). |
| DE health summaries | Authors report 83% with no/minimal potential harm, 15% with mild harm and 2% with moderate-to-severe harm | Main text, p. 201, with SI Figs. S5–S6. SI Fig. S5, read on the page render, shows the base model with the same 83.0% “None” share (13.9% “Mild”, against 15.2% for the agent). These are perceived potential harms from summaries, not observed adverse-event rates. In the clinicians' rubric ratings (SI Table S18) the tests support a gain for the agent on four of seven rubrics (each P < 0.001), but not on factual accuracy (72.7 ± 10.5% versus 75.0 ± 8.7%, P = 0.567), clinical soundness (87.3 ± 3.8% versus 86.0 ± 3.4%, P = 0.707) or clinical consistency (92.1 ± 3.1% versus 93.3 ± 4.4%, P = 0.661). |

HC evaluations involve 31 users and three expert reviewers. Benefits vary by rubric. By the experts' ratings the coach outperformed the baseline “on nearly every coaching dimension”, and the advantage that experts saw was larger than the one end users saw (main p. 201). SI Table S28 explicitly distinguishes the strongest end-user advantages from marginal results that do not survive strict across-rubric correction. **Progress measurement is a weakness:** end-user scores are 48.7 ± 3.9% for HC versus 61.3 ± 4.5% for the baseline (P = 0.010); the caption says this contrast does not survive that strict correction. Experts also rate progress measurement lower for HC (46.7 ± 1.4% versus 50.3 ± 2.4%, P < 0.001; SI Table S30). These findings prevent a blanket claim that the coach improves every aspect of coaching. The authors changed the coach's prompt for the final PHA to improve this point (Methods; SI §G.3); the paper reports no separate test of that change.

### Integrated PHA

Live end users and experts both favour PHA, but the end-user advantage is smaller and less consistently significant. In SI Table S37, PHA has the highest mean score on every end-user rubric, and the caption states that an across-rubric Holm–Bonferroni robustness check “preserves the strongest PHA-vs-PHIA advantages (Personalized Coaching and Natural Conversation)”: 84.4 ± 2.2% versus 72.6 ± 3.3% (P < 0.001) and 84.6 ± 2.3% versus 72.6 ± 3.3% (P = 0.002), respectively. Overall-quality scores are 82.7 ± 2.1% for PHA, 76.0 ± 2.6% for parallel multi-agent and 73.1 ± 3.8% for PHIA. The PHA–PHIA contrast is P = 0.044 before the table's across-rubric robustness qualification; the caption says this overall-quality finding does **not** survive strict across-rubric correction. The PHA–parallel contrast is P = 0.280. The largest first-choice shares also do not establish a decisive ranking advantage: 46.7% rank PHA first for preference and 44.4% for response quality, with omnibus P = 0.101 and P = 0.155, respectively. (SI Table S38; N = 45.)

Expert assessments are more favourable. On the live-conversation logs, overall-quality scores are 72.8 ± 1.4% for PHA, 64.3 ± 1.3% for parallel multi-agent and 54.4 ± 1.4% for PHIA; all three pairwise contrasts are P < 0.001. The SI caption states that every PHA–PHIA contrast survives its across-rubric robustness check. This does not imply superiority on every PHA–parallel contrast: of the 17 rubrics, red-flags identification has P = 0.733 for that comparison; for the other 16, P is 0.020 or lower. (SI Table S39; N = 3 expert raters.)

The scaled synthesized-conversation study supports the authors' architecture-level interpretation, but remains an evaluation of generated scripts and persona-based judgements. The instructions to the expert raters of the live conversations (SI §F.2.2) and to the end-user raters of the scaled scripts (SI §F.2.3) say that “Numeric accuracy is not the focus in this evaluation”, so these ratings are not a check of the exact values the agents stated; the experts did rate whether the user's data were interpreted correctly and whether the health information was accurate (SI Table S34). SI Tables S41–S44 provide the full end-user and expert results. It does not measure adherence, sustained behaviour change or longitudinal clinical outcomes.

There is a substantial computational cost. Methods reports mean calls and response times per round on the synthesized conversations as follows; it does not name the statistic after ±:

| System | LLM calls | Response time |
|---|---:|---:|
| Single-agent PHIA | 3.0 | 36.4 ± 1.6 s |
| PHA | 6.5 | 205.3 ± 15.0 s |
| Parallel multi-agent | 7.0 | 244.4 ± 11.4 s |

These are the specific Methods measurements from synthesized conversations. SI Table S45 is a separate interaction-latency summary whose caption names no conversation set: mean 97.57 s for PHA, 72.27 s for parallel multi-agent and 68.59 s for PHIA (standard deviations 119.57, 86.79 and 92.95 s; N = 371, 356 and 327). It ranks PHA slowest, whereas the Methods values rank the parallel system slowest; the paper does not reconcile the two, and they are not pooled here. In the live study the authors inserted random response delays to control the impact of latency, and participants were instructed to exclude latency from their ratings, so preference scores do not capture the complete waiting-time trade-off. (Methods, PHA task 1; SI §F.2.1.)

### Evidence boundaries and supplied-data coverage

This page uses the complete annotation-safe main-paper and SI text, plus the static supplied README. For the exact-path/hash-pinned 23 CSV files admitted by ADR 0029, the owner accepted complete structural validation, per-file field/range inspection and checks of any individual records used by the page, in place of row-by-row semantic reading. **All records were structurally parsed, but not all records were individually semantically reviewed.** No new outcome estimates or statistical tests were calculated from these CSVs for this page. The numerical results above are attributed to the paper/SI, not presented as reproduced analyses. Publisher provenance of the owner-supplied text files has not been independently established.

Some specialist results are scored by an LLM rather than by people. The DS plan scores (SI Table S6, “Points earned based on Auto-Eval”) come from an LLM-based autorater. The main text (p. 200) describes it as “validated against 354 annotations from 10 expert data scientists”, with an intraclass correlation coefficient(3,1) of 0.838, and points to SI §C.3.1 for details. Methods (DS agent task 1) is more specific: the 354 annotations form an expert-rated dataset that was split into development and test sets, the test set comprising 96 evaluations of 25 unique queries; the 0.838 coefficient compares the final autorater with the experts' scores, and the development process is detailed in SI §C.4. SI §C.4 calls the autorater “moderately reliable”, whereas Methods says “high reliability”. The autorater is itself a Gemini model (Methods: Gemini 2.0 and 2.5 Flash; SI §C.4: Gemini 2.0 Flash), of the same family as the systems it scores. For the DDx result, “a separate Gemini 2.5 Pro as an autorater” compared the ground truth against each model's ranked predictions (Methods, DE agent “Task 2: diagnostic conversations”). No agreement check against human raters is reported for this DDx autorater in the main text, Methods or SI text searched for this page (every “autorater” passage in both, and SI §§D.1.4 and D.3.2). On LLM-based autoraters in general the authors state this limitation: “Our current evaluation also relies partly on LLM-based autoraters, which can be sensitive to ordering, formatting, length and source. Autorater conclusions should remain cross-checked against blinded human judgements as models and prompts change.” (Main text, “Limitations and conclusion”.)

The supplied README describes task-level result files and restricts their use to non-commercial research, prohibits re-identification and states that they must not inform clinical decisions. The article's own Data availability statement says that the 50-persona WEAR-ME evaluation subset is released under a non-restrictive research-use licence, that the diagnostic dataset is released in de-identified form consistent with the original consent, and that access to the full WEAR-ME dataset (n = 1,165) requires an access request. These stated data-use conditions are distinct from the main article's open-access licence and the code licence reported by the paper. No repository code was executed or independently reproduced during ingest.

## Figures

[figure-extract-deferred] Tracked raster extraction and image embedding are deliberately deferred. Descriptions below use the annotation-safe figure captions and, for workflow/component names where applicable, extracted in-figure labels; they are text-sourced descriptions, not claims of visual inspection, except for the remark on the code-error chart of Fig. 2b, which was read on the page render. No capture-coverage claim or `figures_manifest` is made. The extended-data and supplementary example images have not been visually verified.

Collective attribution for these deferred, unembedded figures: Source: Heydari et al. (2026), *The anatomy of a personal health agent*, main Figs. 1–5, Extended Data Figs. 1–9 and Supplementary Figs. S1–S7.

- **Fig. 1:** user-centred needs analysis, the three-specialist/orchestrator framework and the evaluation overview.
- **Fig. 2:** DS planning, code execution and correction, with plan-quality/code-error results. In the code-error chart of Fig. 2b the longest spike points to the label “Output content errors”, although by SI Table S7 data-handling errors were the most frequent; the labels appear to be misplaced, and this page follows the table.
- **Fig. 3:** DE reasoning/tool workflow and evaluations of personalized (contextualized) answers and multimodal summaries.
- **Fig. 4:** HC modular conversation design and end-user/expert coaching assessments.
- **Fig. 5:** PHA routing, collaboration, reflection and memory, with integrated end-user/expert evaluations.
- **Extended Data Figs. 1–8:** example DS, DE, HC and PHA conversations, with HC and PHA examples spread across multiple figures. Their captions identify examples; this page does not infer the complete dialogue from image-only content.
- **Extended Data Fig. 9:** WEAR-ME study and evaluation-cohort construction.
- **SI Figs. S1–S2:** wearable-record examples for evaluation personas; **S3–S4:** multiple-choice and differential-diagnosis results; **S5–S6:** perceived harm and its likelihood; **S7:** synthesized-conversation evaluation overview.

## Key innovation

The central contribution is a modular personal-health architecture whose division of labour follows user research, with independent evaluation of each specialist and a matched comparison of integrated collaboration patterns. Dynamic assignment and self-query reflection are intended to combine quantitative analysis, contextual health knowledge and coaching while avoiding unnecessary questions to the user. The results support further research on this architecture; they do not establish a universally best configuration or deployment readiness.

## Lineage

**Grew out of**

- Fodor, 1983, The Modularity of Mind (`fodor1983modularity`; idea; no page here). For: Personal health agent (PHA), an open-source multi-agent framework. Kept: the idea that a mind works through specialised, independent subsystems, each with its own function. Changed: the subsystems become software agents (data science, domain expert, health coach) built on a language model, with an orchestrator that assigns and combines their work. “Our agent development approach is therefore grounded in both the cognitive theory of modular cognition \[51\], which posits that the mind uses specialized subsystems for different tasks” (PDF p. 12)
- Hettema, 2005, Motivational interviewing (`hettema2005motivational`; idea; no page here). For: Health coach agent (HC agent). Kept: the client-centred approach of motivational interviewing: exploring and resolving ambivalence, active listening, empowering the person. Changed: turned from a counselling approach for people into a coaching module of a conversational agent, joined with modules that time recommendation and conclusion. “To this end, we developed the personalized coaching module grounded in the principles inspired by motivational interviewing \[60\], a client-centred approach that enhances motivation by exploring and resolving ambivalence. This module operationalizes key coaching behaviours” (PDF p. 14)
- [ReAct](src-react-2022.md) (`yao2023react`; method). For: Health domain expert agent (DE agent). Kept: The architecture in which the language model alternates between reasoning and acting, that is, using tools. Changed: It is shaped into a cycle of reasoning, investigating and examining that answers health questions from a user's query, wearable data and medical records. “The DE agent uses a multi-step planning, reasoning and acting architecture \[58\], as shown in Fig. 3a.” (PDF p. 14)

**Line of research**

- For the PHA: strategies of collaboration among several agents as general inspiration: voting (Wang 2022; Chen 2024, ReConcile), iteration (Tang 2024, MedAgents), debate (Du 2023) and hierarchical team formation (Kim 2024, MDAgents).
- For the self-query reflection step of the PHA: iterative self-refinement frameworks (Chen 2024, ReConcile; Madaan 2023, Self-Refine; Kim 2025, BehaviorSFT).

**Source not named**

- Data science agent: no source is said to be taken over for its design; a study of data analysts (Gu 2024) is only cited behind the two-stage pipeline.
- PHA: the second foundation, the success of human health teams whose members have complementary skills, is given without a reference.
- Evaluation framework as a whole: no source is given; earlier work is credited only for single elements, such as instruments, question sets and procedures.

## Connections

- [src-react-2022](src-react-2022.md) (builds-on) ReAct: The domain expert of the personal health agent follows ReAct by interleaving reasoning with actions. For each question it reasons, investigates with tools such as web search, and examines what it finds.
- [src-self-refine-2023](src-self-refine-2023.md) (uses) Self-Refine: Before an answer goes to the user, the main agent checks it in a reflection step inspired by self-refinement frameworks, Self-Refine among them. In Self-Refine, a language model gives feedback on its own output and uses it to improve that output repeatedly.
- [src-amie-ddx-2025](src-amie-ddx-2025.md) (compares-with) AMIE: The baseline for the domain expert agent in the diagnosis task is a Gemini-based agent re-implemented from the AMIE study on differential diagnosis. The comparison uses common symptoms that people report themselves, whereas the earlier work studied challenging cases from published case reports.
- [src-self-consistency-2022](src-self-consistency-2022.md) (cites) Self-consistency: The paper cites Self-Consistency, which samples several lines of reasoning and selects the most consistent answer, as an example of a fixed voting scheme. It argues that such schemes may not meet users' needs and instead assigns its agents dynamically.
- [prompting](../concepts/prompting.md) (related) Prompting: The health agent gives an existing language model written instructions that define the orchestrator’s role and guide the reflection step.

## Common confusions

- **Agent architecture versus base-model training:** the paper contributes the scaffold and evaluations, not new pretrained model weights; contrast [fine-tuning](../concepts/fine-tuning.md), which adapts a model's weights to a task.
- **A named specialist versus a qualified professional:** “domain expert” and “health coach” are system roles; their names do not establish clinical competence or accountability.
- **Self-query reflection versus an independent fact check:** revisiting a response can use more data and tools, but does not establish that the resulting answer is correct.
- **Personalized advice versus demonstrated health improvement:** conversation and rubric scores are intermediate outcomes. They do not show sustained behaviour change or clinical benefit.
- **Diagnosis benchmark versus intended use:** the DE module's retrospective differential-diagnosis experiment does not make the full PHA a diagnostic or triage system, which the authors state it is not (see Quotes).
- **More agents versus better performance:** benefits depend on routing, task, comparator and evaluation dimension, and can require substantially more time than a single-agent baseline. The authors also note that cooperative architectures can amplify the failure of one agent as it is passed downstream (SI §G.4).
- **Several agents versus several models:** the specialists are separate roles, with their own prompts and tools, around existing language models. A single-agent system can also call its model several times for one answer.
- **PHA versus PHIA:** PHA is the multi-agent system of this paper; PHIA is the single-agent baseline, which the authors re-implemented from earlier work (ref. 2).

## Glossary terms

- **Critical user journey (CUJ):** a category of user goals used to guide the system's capability design.
- **Orchestrator:** the component assigning specialist work and synthesizing a user-facing response.
- **Main/supporting agent:** the specialist leading a response and specialists contributing information to it.
- **Agent:** here, a system built around a language model that works in several steps, for example by calling tools or over several turns of a conversation.
- **Self-query reflection:** an internal check before the answer goes to the user. Methods describes it as a check of coherence, completeness and accuracy; the published prompt asks whether further questions to the supporting agents can improve the response before the user is asked.
- **Base Gemini, or the baseline, in the specialist tests:** a Gemini model without the agent's scaffold: Gemini 2.0 Flash in the DS tests and Gemini 2.0 Pro for the personalized answers. The diagnosis test is the exception: its baseline is itself an agent, the re-implemented DDx agent. In the coaching test the baseline had a general instruction to act as a helpful personal coach.
- **Persona:** an evaluation profile combining health records with contextual narrative and goals.
- **Autorater:** an LLM used to score or judge other models' outputs. On this page, the DS plan autorater was compared with expert human ratings, while no such comparison is reported for the DDx autorater (see Evidence boundaries); agreement with humans does not make every judgement correct.
- **SMART:** specific, measurable, attainable, relevant and time-bound goal setting (the expert rubric for the integrated PHA, SI Table S34, says “achievable”).
- **GLMM:** generalized linear mixed model, used here to model rubric outcomes with system effects and relevant clustering.

## Quotes

> “The PHA is a research prototype for consumer wellness, not a diagnostic or clinical triage system” — Main text, “Ethical risks and future safeguards”, p. 205.

> “not sustained behavioural change or improvement in longitudinal health outcomes” — Main text, “Limitations and conclusion”, p. 206, qualifying what the evaluation establishes.

## Open Questions

- Can benefits persist when people use their own records over multiple sessions, with engagement, adherence and health outcomes measured prospectively?
- Which populations, languages, devices and levels of health literacy remain underserved by a Fitbit-centred evaluation? How will safe escalation, privacy and code validation be tested before deployment? The prototype's safeguards are disclaimers in the prompts and conservative policies for responding to symptoms; the authors leave persistent notices, detection of high-risk queries and explicit handoff to a clinician to future versions.
- Which component of dynamic orchestration causes the observed gains, and can the latency/cost be reduced without sacrificing quality?
- **Source reconciliation remains open:** The main text (p. 201) and the body of SI §D.3.2 speak of 2,000 diagnostic cases, main Fig. 1c and SI §D.3.3 give 1,511, which SI Fig. S4 specifies as the number after filtering, whereas SI Table S15 specifies 1,510 verifiable cases and both supplied diagnosis CSVs contain 1,510 data records. This page retains each source's scope rather than inventing an exclusion reason.
- **Source reconciliation remains open:** Methods explains that because the 26 rubric items form a conditional hierarchy, at most 16 points can be deducted in any single evaluation, and SI §C.3.1 gives the same 16, while SI Table S6 and the released score columns show category totals summing to 18. The 16 may be a per-evaluation cap rather than a contradiction, but the paper does not state how the two relate. The page quotes the published score and does not invent a unified scoring formula.
- **Source reconciliation remains open:** Methods gives 570 endocrinology and 399 cardiology questions, whereas the released file holds 570 cardiology and 399 endocrinology records.
- **Source reconciliation remains open:** Methods' per-round latency values and SI Table S45's summary differ. Their aggregation must be clarified before treating them as interchangeable measurements.
- Several SI table column labels name DS where their surrounding DE task descriptions identify the DE agent, and some main-text SI table references differ from the supplied SI numbering. Locators on this page use the displayed SI table headings. These discrepancies and the released-data exclusions/identifier conventions await later audit/reproduction; no data have been repaired during ingest. Methods points to “Supplementary Fig. 1” and “Supplementary Fig. 2” for example conversations with the DS and the DE agent, whereas SI Figs. S1 and S2 show wearable data of two personas; the main text places the conversations in Extended Data Figs. 1 and 2.
