---
title: "The anatomy of a personal health agent"
type: source
tags: [LLM, agent, multi-agent, personal-health, wearables, health-coaching, tool-use, evaluation]
created: 2026-11-07
last_updated: 2026-12-11
status: cross-verified
sources: [heydari2026personalhealthagent]
audit_scope: facts-and-teaching
audited_on: 2026-12-08
audited_by: paper-audit-v0.22.1
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-08
citation_key: heydari2026personalhealthagent
doi: "10.1038/s41586-026-11161-8"
url: "https://www.nature.com/articles/s41586-026-11161-8"
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "A user-centred personal-health agent architecture coordinates data analysis, health-domain reasoning and coaching through dynamic specialist assignment, self-query reflection and conversational memory, evaluated both separately and as an integrated system."
lineage: []
task: personal-health-assistance
venue: "Nature 659, 197–207 (2026); published online 21 October 2026"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# The anatomy of a personal health agent (2026)

## TL;DR

Heydari and colleagues develop a Personal Health Agent (PHA) that coordinates three specialist agents: a data science agent, a health domain expert agent and a health coach agent. Its orchestrator selects which agent should lead and assigns any supporting agents; before a response is finalized, the system checks whether existing data can answer remaining questions, and the orchestrator keeps a memory of the conversation. The evidence concerns benchmark performance and short-term conversation quality; the authors describe the PHA as a research prototype for consumer wellness, “not a diagnostic or clinical triage system”, and sustained health benefits remain untested.

## 🎓 For the newcomer

- **Intuition.** “Why am I sleeping badly, and what could I change?” contains different jobs. One component must calculate patterns in the person's records; another must relate those patterns to health knowledge; another must understand the person's goals, constraints and preferences. PHA gives these jobs separate agents and makes them exchange information before presenting one answer. The orchestrator can check the records again instead of asking the user for information already available.
- **Prerequisites.** [Language models](../concepts/language-model.md) generate the text; [prompting](../concepts/prompting.md) specifies the specialists' roles. [ReAct](src-react-2022.md) is useful background for alternating reasoning with tool calls, and [Self-Refine](src-self-refine-2023.md) for revisiting an initial output. These links explain ingredients and related ideas, rather than asserting individual lineage relationships.
- **Analogy — explicitly an analogy, not an identity.** Imagine a research meeting in which an analyst checks wearable-data summaries, a domain researcher checks their interpretation and a behavioural researcher asks which changes a participant could realistically make. A chair combines the contributions and sends unanswered questions back to the appropriate person. This illustrates division of labour and coordination; it does not give the simulated specialists a clinician's competence, responsibility or validation.
- **Why it mattered in this paper.** The contribution connects empirically identified user needs to an explicit modular design and tests each specialist as well as the integrated architecture. It offers a reusable research system and evaluation framework, rather than evidence that adding agents automatically improves health outcomes.

## Background

The paper distinguishes four critical user journeys (CUJs): general health knowledge, personal-data interpretation, wellness advice and symptom assessment. The design process combines 1,370 de-identified consumer queries, survey responses from 555 Fitbit Labs users and a workshop with 14 experts across user experience, product, research and engineering. These are design inputs, not a clinical trial of the final PHA. (Main text, pp. 197–199; Methods, “User-centred design of the PHA”; SI §§A.1–A.2.)

The problem is to combine numerical reliability, factual grounding and open-ended coaching without losing a coherent conversation. Prior personal-health systems and general LLMs provide context and comparators; the paper does not claim its particular collaboration pattern is universally optimal.

The evaluation uses WEAR-ME, a study with n = 1,165 participants linking wearable records, questionnaires and blood tests. Clinicians helped define ten health-profile categories, with five individuals selected per category for 50 evaluation personas. These personas combine real quantitative records with constructed contextual narratives and goals. Role-playing a persona is distinct from measuring benefit to a participant acting as themselves. (Methods, “Real-world wearable and health data”; SI §B.)

## Method

### System and base models

PHA is an agentic system built around existing LLMs, rather than a newly trained base model. Main experiments use the Gemini 2 family (Flash/Pro); supplementary experiments examine other backbones for the DS and DE scaffolds. `architecture_family: other` and `paradigm: other` describe this system-level contribution, not a claim that its underlying LLMs lack a neural architecture. (Methods, “Choice of base language model”; SI §§C.5.3, D.3.3.)

### Data science (DS) agent

The DS agent first turns an open-ended query into a natural-language analysis plan, then generates and executes Python code in a sandbox. The plan specifies variables, timeframes, transformations, missingness/data sufficiency and statistical procedures. Execution failures feed an iterative code-repair loop. Table schemas cover daily summaries, individual activities and population percentiles; prompts and example tests are supplied in SI §§C.1–C.3.

For example, aligning last night's sleep with today's activity requires the correct temporal transformation, not merely finding two similarly named columns. A successful execution also differs from a scientifically appropriate statistical analysis. The supplementary discussion acknowledges weaknesses in distributional reasoning, joins and code-generation efficiency. (Main Fig. 2; SI §G.1.)

### Health domain expert (DE) agent

The DE agent reasons about the question, investigates with tools and examines whether its answer is supported. Tools include web search, the NCBI API, DataCommons and a Python sandbox. Inputs can include contextual text, structured wearable data and laboratory-result PDFs. Its evaluations separately assess medical multiple-choice questions, differential-diagnosis lists, contextualized answers and multimodal summaries. Retrieval and citation access are mechanisms for grounding; they do not guarantee correct or safe advice. (Main Fig. 3; Methods, “DE agent development”; SI §§D.1–D.3.) The supplementary discussion reports incomplete reasoning chains in 8.5% of interactions, vulnerability to conflicting information from web search, and a risk that contextualized recommendations rely on stereotypes or on medical research that has underrepresented some demographic groups (SI §G.2).

### Health coach (HC) agent

The HC design separates personalized coaching from modules deciding when to recommend an action and when to conclude. It elicits goals, reasons, constraints, preferences and prior attempts; its prompts draw on motivational interviewing. The evaluation uses instruments covering usability, working alliance, motivational interviewing and SMART goal setting, alongside expert coaching rubrics. These are ratings of the interaction, not observed changes in behaviour. (Main Fig. 4; SI §§E.1–E.3.)

### Orchestration and comparators

The orchestrator identifies the user's need, assigns a main agent and any supporting agents, rephrases their questions and combines the responses. Before the response is finalized, a **self-query reflection** step checks the synthesized information for coherence, completeness and accuracy, using the available health data instead of asking the user for data the system already has. Methods assigns this step to the main agent; the SI prompt describes it as a step PHA conducts after the main and supporting agents respond (SI §F.1.4). After each turn, the orchestrator updates a memory module that logs insights from each agent, user-stated goals, identified barriers and preferences. The paper discusses persistence as a design capability; its evaluation does not establish effective long-term support. (Methods, “PHA development: multi-agent collaboration”, steps 1–4; prompts in SI §§F.1.1–F.1.4.)

The integrated comparisons hold the base-model family and persona-data access constant. The single-agent baseline is the authors' re-implementation of the personal health insights agent (PHIA) from prior work by Merrill et al. (ref. 2), which uses a ReAct framework; the parallel baseline gives the same query to all three specialists independently and synthesizes their outputs. PHA instead selects a workflow and permits follow-up interactions among specialists. Thus the comparison addresses these implemented architectures, not all possible single-agent or multi-agent systems. (Methods; SI §§F.1.5–F.1.6.)

### Evaluation and statistical interpretation

The paper evaluates 11 benchmark tasks, reporting more than 7,000 annotations and 1,350 h of evaluation effort. Specialist studies and integrated-system studies have different participants, raters and units of analysis; these numbers are not one clinical cohort.

Integrated human evaluations include live role-play by 45 end users, expert review of those conversations and 150 synthesized conversations from the 50 personas and three systems, in which a base Gemini 2.5 Flash model, instructed with each persona's data, background and goals, played the user. The scaled scripts are rated by a separate cohort of 20 generalists and five health experts (three specializing in fitness, one in nutrition and one in sports). The live-task expert panel has three health-coaching experts (two specializing in fitness and one in sleep). (Main Fig. 1c; Methods; SI §§F.2–F.3.)

For multi-system rubric scores, Methods specifies GLMMs with a log link, a fixed system effect and rater/conversation random effects where applicable. The SI captions of the integrated-system rubric tables instead name a GLMM “with Gamma link function”, and binary-rubric tables such as SI Table S16 use a binomial GLMM. Pairwise contrasts within a rubric use Tukey adjustment; the SI table captions explain an additional across-rubric Holm–Bonferroni robustness check. Comparative rankings use Friedman tests followed by paired Wilcoxon tests with Holm–Bonferroni correction. Tests are two-sided. Values after ± below are the reported standard errors unless a cited source explicitly says otherwise; they must not be read as 95% confidence intervals. The page preserves source values rather than deriving missing intervals or refitting the analyses.

## Results

### Specialist capabilities

| Evaluation | Reported result | Scope and locator |
|---|---|---|
| DS analysis planning | 75.6 ± 1.4% for DS versus 53.7 ± 1.8% for base Gemini; P < 0.001, r = 0.925 | SI Table S6 reports 99 queries, with points awarded against its rubric by the paper's LLM autorater (see Evidence boundaries); these are plan-quality scores, not probabilities of correct clinical advice. |
| DS data availability | 66.5 ± 3.7% versus 5.3 ± 1.6%; P < 0.001, r = 0.992 | SI Table S6; a particularly large improvement in identifying sufficient available data. |
| DS code errors | Total errors 24.3 ± 3.3% (42/173) versus 41.6 ± 3.7% (72/173); χ² = 26.3, P < 0.001 | SI Table S7; 173 tests across 25 query–plan pairs. Data-handling errors are 11.0 ± 2.4% (19/173) versus 25.4 ± 3.3% (44/173). |
| DE multiple-choice questions | Overall 0.836 ± 0.008 versus 0.818 ± 0.008; P = 0.002, odds ratio 1.667 | SI Table S12; 2,145 questions (main Fig. 1c) from four curated question datasets (Methods, DE agent task 1). Gains are not equally supported in every dataset. |
| DE differential diagnosis | Top-1 accuracy 46.1% versus 41.4% for the DDx comparator | SI §D.3.2 and Fig. S4; 2,000 recruited, 1,511 cases after input filtering according to that caption. The released CSVs and cross-model table use another count; see Open Questions. The comparator is the authors' re-implementation of a Gemini 2.0 Pro-based DDx agent from ref. 4 (main p. 201; see Connections), and an LLM autorater judged where the correct diagnosis appeared in each ranked list (see Evidence boundaries). The ground truth is the diagnosis participants reported having received, and the autorater prompt lets synonyms and related conditions count as correct (Methods; SI §D.1.4). This retrospective benchmark is not diagnostic deployment validation. |
| DE personalized answers | Trustworthiness rubric 96.9 ± 0.8% versus 38.7 ± 3.3%; P < 0.001, β = 6.873 | SI Table S16 (binomial GLMM); 17 end-user raters. This rubric concerns verifying cited statistics, rather than a global safety rate. In the same table, groundedness in data is lower for the agent than for base Gemini (95.6 ± 1.3% versus 98.6 ± 0.9%, P < 0.001), whereas the main text calls relevance and groundedness “comparable across systems”; the table's agent column is headed “DS Agent” (see Open Questions). |
| DE health summaries | Authors report 83% with no/minimal potential harm, 15% with mild harm and 2% with moderate-to-severe harm | Main text, p. 201, with SI Figs. S5–S6. SI Fig. S5, read on the page render, shows the base model with the same 83.0% “None” share (13.9% “Mild”, against 15.2% for the agent). These are perceived potential harms from summaries, not observed adverse-event rates. |

HC evaluations involve 31 users and three expert reviewers. Benefits vary by rubric. SI Table S28 explicitly distinguishes the strongest end-user advantages from marginal results that do not survive strict across-rubric correction. **Progress measurement is a weakness:** end-user scores are 48.7 ± 3.9% for HC versus 61.3 ± 4.5% for the baseline (P = 0.010); the caption says this contrast does not survive that strict correction. Experts also rate progress measurement lower for HC (46.7 ± 1.4% versus 50.3 ± 2.4%, P < 0.001; SI Table S30). These findings prevent a blanket claim that the coach improves every aspect of coaching.

### Integrated PHA

Live end users and experts both favour PHA, but the end-user advantage is smaller and less consistently significant. In SI Table S37, PHA has the highest mean score on every end-user rubric, and the caption states that an across-rubric Holm–Bonferroni robustness check “preserves the strongest PHA-vs-PHIA advantages (Personalized Coaching and Natural Conversation)”: 84.4 ± 2.2% versus 72.6 ± 3.3% (P < 0.001) and 84.6 ± 2.3% versus 72.6 ± 3.3% (P = 0.002), respectively. Overall-quality scores are 82.7 ± 2.1% for PHA, 76.0 ± 2.6% for parallel multi-agent and 73.1 ± 3.8% for PHIA. The PHA–PHIA contrast is P = 0.044 before the table's across-rubric robustness qualification; the caption says this overall-quality finding does **not** survive strict across-rubric correction. The PHA–parallel contrast is P = 0.280. The largest first-choice shares also do not establish a decisive ranking advantage: 46.7% rank PHA first for preference and 44.4% for response quality, with omnibus P = 0.101 and P = 0.155, respectively. (SI Table S38; N = 45.)

Expert assessments are more favourable. On the live-conversation logs, overall-quality scores are 72.8 ± 1.4% for PHA, 64.3 ± 1.3% for parallel multi-agent and 54.4 ± 1.4% for PHIA; all three pairwise contrasts are P < 0.001. The SI caption states that every PHA–PHIA contrast survives its across-rubric robustness check. This does not imply superiority on every PHA–parallel contrast: for example, red-flags identification has P = 0.733 for that comparison. (SI Table S39; N = 3 expert raters.)

The scaled synthesized-conversation study supports the authors' architecture-level interpretation, but remains an evaluation of generated scripts and persona-based judgements. Expert raters of the live and scaled conversations were told that “Numeric accuracy is not the focus in this evaluation” (SI §§F.2.2–F.2.3), so their ratings are not a check of the values the agents stated. SI Tables S41–S44 provide the full generalist and expert results. It does not measure adherence, sustained behaviour change or longitudinal clinical outcomes.

There is a substantial computational cost. Methods reports mean calls and response times per round on the synthesized conversations as follows; it does not name the statistic after ±:

| System | LLM calls | Response time |
|---|---:|---:|
| Single-agent PHIA | 3.0 | 36.4 ± 1.6 s |
| PHA | 6.5 | 205.3 ± 15.0 s |
| Parallel multi-agent | 7.0 | 244.4 ± 11.4 s |

These are the specific Methods measurements from synthesized conversations. SI Table S45 is a separate interaction-latency summary whose caption names no conversation set: mean 97.57 s for PHA, 72.27 s for parallel multi-agent and 68.59 s for PHIA (standard deviations 119.57, 86.79 and 92.95 s; N = 371, 356 and 327). It ranks PHA slowest, whereas the Methods values rank the parallel system slowest; the paper does not reconcile the two, and they are not pooled here. In the live study the authors inserted random response delays to control the impact of latency, and participants were instructed to exclude latency from their ratings, so preference scores do not capture the complete waiting-time trade-off. (Methods, PHA task 1; SI §F.2.1.)

### Evidence boundaries and supplied-data coverage

This page uses the complete annotation-safe main-paper and SI text, plus the static supplied README. For the exact-path/hash-pinned 23 CSV files admitted by ADR 0029, the owner accepted complete structural validation, per-file field/range inspection and checks of any individual records used by the page, in place of row-by-row semantic reading. **All records were structurally parsed, but not all records were individually semantically reviewed.** No new outcome estimates or statistical tests were calculated from these CSVs for this page. The numerical results above are attributed to the paper/SI, not presented as reproduced analyses. Publisher provenance of the owner-supplied text files has not been independently established.

Some specialist results are scored by an LLM rather than by people. The DS plan scores (SI Table S6, “Points earned based on Auto-Eval”) come from an LLM-based autorater. The main text (p. 200) describes it as “validated against 354 annotations from 10 expert data scientists”, with an intraclass correlation coefficient(3,1) of 0.838, and points to SI §C.3.1 for details. Methods (DS agent task 1) is more specific: the 354 annotations form an expert-rated dataset that was split into development and test sets, the test set comprising 96 evaluations of 25 unique queries; the 0.838 coefficient compares the final autorater with the experts' scores, and the development process is detailed in SI §C.4. SI §C.4 calls the autorater “moderately reliable”, whereas Methods says “high reliability”. For the DDx result, “a separate Gemini 2.5 Pro as an autorater” compared the ground truth against each model's ranked predictions (Methods, DE agent “Task 2: diagnostic conversations”). No agreement check against human raters is reported for this DDx autorater in the main text, Methods or SI text searched for this page (every “autorater” passage in both, and SI §§D.1.4 and D.3.2). The authors state this as a limitation: “Our current evaluation also relies partly on LLM-based autoraters, which can be sensitive to ordering, formatting, length and source. Autorater conclusions should remain cross-checked against blinded human judgements as models and prompts change.” (Main text, “Limitations and conclusion”.)

The supplied README describes task-level result files and restricts their use to non-commercial research, prohibits re-identification and states that they must not inform clinical decisions. The article's own Data availability statement says that the 50-persona WEAR-ME evaluation subset is released under a non-restrictive research-use licence, that the diagnostic dataset is released in de-identified form consistent with the original consent, and that access to the full WEAR-ME dataset (n = 1,165) requires an access request. These stated data-use conditions are distinct from the main article's open-access licence and the code licence reported by the paper. No repository code was executed or independently reproduced during ingest.

## Figures

[figure-extract-deferred] Tracked raster extraction and image embedding are deliberately deferred. Descriptions below use the annotation-safe figure captions and, for workflow/component names where applicable, extracted in-figure labels; they are text-sourced descriptions, not claims of visual inspection. No capture-coverage claim or `figures_manifest` is made. The extended-data and supplementary example images have not been visually verified.

Collective attribution for these deferred, unembedded figures: Source: Heydari et al. (2026), *The anatomy of a personal health agent*, main Figs. 1–5, Extended Data Figs. 1–9 and Supplementary Figs. S1–S7.

- **Fig. 1:** user-centred needs analysis, the three-specialist/orchestrator framework and the evaluation overview.
- **Fig. 2:** DS planning, code execution and correction, with plan-quality/code-error results.
- **Fig. 3:** DE reasoning/tool workflow and evaluations of personalized (contextualized) answers and multimodal summaries.
- **Fig. 4:** HC modular conversation design and end-user/expert coaching assessments.
- **Fig. 5:** PHA routing, collaboration, reflection and memory, with integrated end-user/expert evaluations.
- **Extended Data Figs. 1–8:** example DS, DE, HC and PHA conversations, with HC and PHA examples spread across multiple figures. Their captions identify examples; this page does not infer the complete dialogue from image-only content.
- **Extended Data Fig. 9:** WEAR-ME study and evaluation-cohort construction.
- **SI Figs. S1–S2:** wearable-record examples for evaluation personas; **S3–S4:** MCQ and differential-diagnosis results; **S5–S6:** perceived harm and its likelihood; **S7:** synthesized-conversation evaluation overview.

## Key innovation

The central contribution is a modular personal-health architecture whose division of labour follows user research, with independent evaluation of each specialist and a matched comparison of integrated collaboration patterns. Dynamic assignment and self-query reflection are intended to combine quantitative analysis, contextual health knowledge and coaching while avoiding unnecessary questions to the user. The results support further research on this architecture; they do not establish a universally best configuration or deployment readiness.

## Lineage

`lineage: []` records that this page found no passage in which the paper names one individual work as what its architecture builds on. Where its derivation language names a cited source, the object is a bundle of works, a theory or an approach; other derivation sentences name the authors' own design inputs, such as user research and coaching-expert input. The passages below are quoted because they carry citations; they are not an exhaustive list of derivation sentences.

1. The introduction says, “Because many requests span these roles, we drew inspiration from multi-agent collaboration strategies, such as voting<sup>23,24</sup>, iteration<sup>25</sup>, debate<sup>26</sup> and hierarchical team formation<sup>27</sup>, and built the multi-agent personal health agent (PHA) with an orchestrator to assign work and synthesize the outputs of the agents” (main p. 198). Refs. 23–27 are Wang et al. (self-consistency), **ReConcile** (Chen et al.), **MedAgents** (Tang et al.), multiagent debate (Du et al.) and **MDAgents** (Kim et al.). They are cited as examples of collaboration strategies: each strategy is named as a class (voting, iteration, debate, hierarchical team formation) with its references as instances, so this is a collective claim.
2. Methods describes self-query reflection as “Inspired by iterative self-refinement frameworks” with refs. 24, 64 and 65: ReConcile (Chen et al.), **Self-Refine** (Madaan et al.) and **BehaviorSFT** (Kim et al.). This is also a collective claim. Ref. 65 in the supplied article is BehaviorSFT, not Reflexion.
3. Methods says the development approach is “grounded in both the cognitive theory of modular cognition<sup>51</sup>, which posits that the mind uses specialized subsystems for different tasks, and the empirical success of human health teams”, and continues, “Inspired by this, we deconstructed the problem space” (main PDF p. 12).
4. In “PHA development: multi-agent collaboration”, Methods says, “Theoretically, we drew from the concept of modular cognition, which posits that the mind comprises specialized, independent subsystems for different cognitive functions<sup>51</sup>. We applied this by treating each agent as a distinct cognitive module” (main PDF p. 15).

Neither collective claim is expanded into individual lineage keys. Ref. 51 is Fodor, *The Modularity of Mind* (1983). Passages 3 and 4 name their object as a theory or concept (“modular cognition”), paired in passage 3 with an uncited second ground, rather than as a named artifact or method that the paper extends; no key is recorded for ref. 51. The owner ruled on 2026-12-11 that neither passage emits a key for ref. 51 (`_meta/decisions/0024` § Applied case, 2026-12-11 (second)). The introduction's earlier “Building on these multifaceted developments and the integrated nature of personal health journeys” names no per-work ancestor. The health-coach module is described as “grounded in the principles inspired by motivational interviewing<sup>60</sup>, a client-centred approach” (Methods, HC agent); that names an approach, not a work proposing an artifact the paper extends, so no key is recorded for ref. 60. The owner ruled on 2026-12-11 that this sentence emits no key for ref. 60 (`_meta/decisions/0024` § Applied case, 2026-12-11 (second)). Two single-work citations sit in evaluation protocols rather than in the architecture: the DS code-generation task formatted each plan as a function header and doc string “following previous work<sup>71</sup>” (Chen et al.), and the DE personalized-response evaluation states, “Inspired by a previous article<sup>76</sup>, our evaluations used precise Boolean rubric questions” (Mallinar et al.). Neither describes what PHA itself is built on, so neither is recorded as a lineage key. The owner ruled on 2026-12-11 that the ref. 76 sentence emits no key for ref. 76 (`_meta/decisions/0024` § Applied case, 2026-12-11 (second)).

Gemini is the base-model ingredient; WEAR-ME is evaluation data; PHIA and the parallel system are comparators. None of those roles alone establishes a per-work derivation relationship under the vault's emission criterion. No subsequent descendant is asserted by this page.

## Connections

- [src-react-2022](src-react-2022.md) (uses) — the paper cites ReAct (ref. 58) for the DE agent's “multi-step planning, reasoning and acting architecture” and for the ReAct framework of the single-agent PHIA baseline (Methods; SI §F.1.5). The link records use of the method, not an individual lineage assertion.
- [src-self-refine-2023](src-self-refine-2023.md) (collective-inspiration) — one member of the self-refinement bundle explicitly cited for PHA's reflection step.
- [src-amie-ddx-2025](src-amie-ddx-2025.md) (comparator-source) — the article cites McDuff et al. (ref. 4; *Nature*, 2025). It is the source of the DDx comparator, “a Gemini-based state-of-the-art DDx agent” that the authors re-implemented (Methods, DE agent “Task 2: diagnostic conversations”); SI §D.1.4 notes that this agent “included the prompts presented in McDuff et al., 2023 as well” (the SI dates the work 2023; the main reference list gives the 2025 *Nature* article). It is also cited as previous work that “often dealt with complex case studies”, whereas this paper used common self-reported symptoms. The linked page describes AMIE as a PaLM 2-based model fine-tuned for diagnostic reasoning; the 46.1% versus 41.4% comparison above is against the authors' Gemini-based re-implementation, on this paper's own consumer cases.
- [src-self-consistency-2022](src-self-consistency-2022.md) (contrasts-with) — Wang et al.'s self-consistency paper is cited as ref. 23, a voting example in the introduction's collective inspiration bundle, and as ref. 61 in Methods' design principle that the system needs “a chain of agents for deeper reflection rather than simply a set of parallel agents for straight response, for example, voting”.
- [prompting](../concepts/prompting.md) (uses) — specialist roles, routing and reflection are specified through prompts around existing LLMs.

No contradiction was identified in the compared trusted ReAct and Self-Refine method descriptions. This limited comparison does not claim a new audit of the trusted corpus.

## Common confusions

- **Agent architecture versus base-model training:** the paper contributes the scaffold and evaluations, not new pretrained model weights; contrast [fine-tuning](../concepts/fine-tuning.md), which adapts a model's weights to a task.
- **A named specialist versus a qualified professional:** “domain expert” and “health coach” are system roles; their names do not establish clinical competence or accountability.
- **Self-query reflection versus an independent fact check:** revisiting a response can use more data and tools, but does not establish that the resulting answer is correct.
- **Personalized advice versus demonstrated health improvement:** conversation and rubric scores are intermediate outcomes. They do not show sustained behaviour change or clinical benefit.
- **Diagnosis benchmark versus intended use:** the DE module's retrospective differential-diagnosis experiment does not make the full PHA a diagnostic or triage system, which the authors state it is not (see Quotes).
- **More agents versus better performance:** benefits depend on routing, task, comparator and evaluation dimension, and can require substantially more time than a single-agent baseline.

## Glossary terms

- **Critical user journey (CUJ):** a category of user goals used to guide the system's capability design.
- **Orchestrator:** the component assigning specialist work and synthesizing a user-facing response.
- **Main/supporting agent:** the specialist leading a response and specialists contributing information to it.
- **Self-query reflection:** an internal check asking whether further specialist queries can improve the response before asking the user.
- **Persona:** an evaluation profile combining health records with contextual narrative and goals.
- **Autorater:** an LLM used to score or judge other models' outputs. On this page, the DS plan autorater was compared with expert human ratings, while no such comparison is reported for the DDx autorater (see Evidence boundaries); agreement with humans does not make every judgement correct.
- **SMART:** specific, measurable, achievable, relevant and time-bound goal setting.
- **GLMM:** generalized linear mixed model, used here to model rubric outcomes with system effects and relevant clustering.

## Quotes

> “The PHA is a research prototype for consumer wellness, not a diagnostic or clinical triage system” — Main text, “Ethical risks and future safeguards”, p. 205.

> “not sustained behavioural change or improvement in longitudinal health outcomes” — Main text, “Limitations and conclusion”, p. 206, qualifying what the evaluation establishes.

## Open Questions

- Can benefits persist when people use their own records over multiple sessions, with engagement, adherence and health outcomes measured prospectively?
- Which populations, languages, devices and levels of health literacy remain underserved by a Fitbit-centred evaluation? How will safe escalation, privacy and code validation be tested before deployment?
- Which component of dynamic orchestration causes the observed gains, and can the latency/cost be reduced without sacrificing quality?
- **Source reconciliation remains open:** SI Fig. S4 specifies 1,511 filtered diagnostic cases, whereas SI Table S15 specifies 1,510 verifiable cases and both supplied diagnosis CSVs contain 1,510 data records. This page retains each source's scope rather than inventing an exclusion reason.
- **Source reconciliation remains open:** Methods explains that because the 26 rubric items form a conditional hierarchy, at most 16 points can be deducted in any single evaluation, while SI Table S6 and the released score columns show category totals summing to 18. The 16 may be a per-evaluation cap rather than a contradiction, but the paper does not state how the two relate. The page quotes the published score and does not invent a unified scoring formula.
- **Source reconciliation remains open:** Methods' per-round latency values and SI Table S45's summary differ. Their aggregation must be clarified before treating them as interchangeable measurements.
- Several SI table column labels name DS where their surrounding DE task descriptions identify the DE agent, and some main-text SI table references differ from the supplied SI numbering. Locators on this page use the displayed SI table headings. These discrepancies and the released-data exclusions/identifier conventions await later audit/reproduction; no data have been repaired during ingest. Methods points to “Supplementary Fig. 2” for example DE-agent conversations, whereas SI Fig. S2 is a persona wearable-data example; the DS example conversations are in Extended Data Fig. 1.
