---
title: "ReAct: Synergizing reasoning and acting in language models"
type: source
tags: [ReAct, LLM, agent, reasoning, tool-use, prompting, in-context-learning, decision-making, NLP]
created: 2026-07-01
last_updated: 2026-12-28
status: cross-verified
sources: [yao2023react]
citation_key: yao2023react
arxiv_id: "2210.03629"
year: 2023
category: agent
architecture_family: other
paradigm: other
key_innovation: "A prompting paradigm that interleaves free-form natural-language reasoning traces ('thoughts') with task-specific actions in a single frozen-LLM trajectory, so reasoning helps the model induce, track, and update action plans and handle exceptions (reason-to-act) while actions query external environments — e.g. a Wikipedia API — to inject fresh information and ground/correct the reasoning (act-to-reason); a general few-shot recipe that reduces chain-of-thought hallucination on knowledge tasks and beats imitation/RL agents on ALFWorld and WebShop with only one or two in-context examples."
lineage: [huang2022monologue, wei2022chain]
task: reasoning-and-acting
venue: "ICLR 2023 (arXiv:2210.03629; in-hand v3, 10 Mar 2023, ICLR camera-ready; cs.CL)"
audit_scope: facts-and-teaching
audited_on: 2026-07-07
audited_by: paper-audit-v0.8.0
cross_model_verified_by: codex(gpt-5.5)
cross_model_verified_on: 2026-07-07
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-07-07, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# ReAct: Synergizing Reasoning and Acting in Language Models (2023)

## TL;DR
ReAct prompts a frozen large language model to interleave **reasoning traces** ("thoughts") with **task actions** in a single trajectory, so that reasoning guides what to do next and the results of actions feed back into the reasoning. With only a handful of in-context examples, this reduces the hallucination that plagues pure chain-of-thought on knowledge tasks (by letting the model retrieve facts from a Wikipedia API) and outperforms imitation- and reinforcement-learning agents on two interactive benchmarks (ALFWorld and WebShop), while producing human-interpretable, editable decision traces.

## 🎓 For the newcomer

- **Intuition.** A language model prompted for **chain-of-thought** reasons entirely "in its head": it writes out steps but never checks anything against the world, so it can confidently state wrong facts (hallucinate). A language model prompted only to **act** (issue commands, call an API) has no place to plan, track progress, or recover from surprises. ReAct's trick is embarrassingly simple: let the model write both — free-form **thoughts** *and* **actions** — in the same stream. A thought like *"I need to find the hotel first, then look up its number of rooms"* is just text the model generates; it changes nothing in the world but reorganises the model's plan. An action like `search[Mystere Cirque du Soleil]` queries an external source and returns an **observation** the model then reasons about. Thoughts steer actions; observations correct thoughts.
- **Prerequisites.** [Large language models](../concepts/language-model.md) and [in-context learning](../concepts/in-context-learning.md); [prompting](../concepts/prompting.md) and [few-shot prompting](../concepts/few-shot.md); [chain-of-thought prompting](src-cot-2022.md) (the reasoning-only method ReAct extends); [self-consistency](src-self-consistency-2022.md) (the CoT-SC baseline ReAct combines with).
- **Analogy (this is an analogy, not an identity).** ReAct's reason ↔ act ↔ observe loop is close to how an epidemiologist actually runs a **systematic review** or an evidence-grounded analysis: you don't answer a clinical question from memory (that risks mis-citing a study — the model's "hallucination"); instead you *reason* about what evidence you need, run a *specific* PubMed/database query (an "action"), *read* what comes back (an "observation"), then reason about whether it answers the question or the search needs refining — grounding each conclusion in retrieved evidence rather than recall. Pure chain-of-thought is like writing the discussion section from memory alone; pure "acting" is like running database queries with no hypothesis about what you are looking for; ReAct interleaves the two.
- **Why it mattered.** ReAct is a foundational template for the modern **LLM agent**: the "think, then act, then observe, then think again" loop that underlies most tool-using and web-browsing agents built after it. It showed that *grounding reasoning in external tools* fixes a core failure of chain-of-thought (hallucination) and that a *general prompting recipe* — not a bespoke trained policy — can beat purpose-built imitation/RL agents on interactive tasks, all while producing traces a human can read and even **edit** mid-run to steer the agent.

## Background
By 2022 two capabilities of large language models had been studied largely in isolation. On the **reasoning** side, [chain-of-thought (CoT) prompting](src-cot-2022.md) (Wei et al., 2022) showed that prompting a model to emit intermediate reasoning steps improves arithmetic, commonsense, and symbolic reasoning. But CoT reasoning is, in the authors' words, "a static black box": the model reasons only from its own internal representations, is **not grounded in the external world**, and therefore cannot update its knowledge or reason "reactively" — leading to fact hallucination and error propagation. On the **acting** side, a separate line of work used pre-trained LMs to plan and act in interactive environments (e.g. SayCan, Ahn et al., 2022; WebGPT, Nakano et al., 2021; [Language Models as Zero-Shot Planners](src-zero-shot-planners-2022.md), Huang et al., 2022a), typically predicting domain-specific actions via language priors, but **without** using the LM to reason abstractly about high-level goals or to maintain a working memory to support acting. The closest prior work, Inner Monologue (Huang et al., 2022b), added environment feedback into a closed loop but its "inner monologue" was limited to observations of environment state and goal-completion status. No prior study had combined reasoning and acting synergistically for general task solving. ReAct fills exactly that gap.

## Method
**General agent setup.** Consider an agent interacting with an environment. At time step $`t`$ it receives an observation $`o_t \in \mathcal{O}`$ and takes an action $`a_t \in \mathcal{A}`$ following a policy $`\pi(a_t \mid c_t)`$, where the context $`c_t = (o_1, a_1, \dots, o_{t-1}, a_{t-1}, o_t)`$ is the full history. Learning $`\pi`$ is hard when the mapping $`c_t \mapsto a_t`$ is highly implicit and requires extensive computation (e.g. a QA agent must reason over its whole trajectory before answering).

**The core idea.** ReAct augments the agent's action space to $`\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}`$, where $`\mathcal{L}`$ is the **space of language**. An action $`\hat{a}_t \in \mathcal{L}`$ in the language space — called a **thought** or **reasoning trace** — does *not* affect the external environment and therefore yields *no* observation feedback. Instead, a thought composes useful information by reasoning over the current context $`c_t`$ and updates the context $`c_{t+1} = (c_t, \hat{a}_t)`$ to support future reasoning or acting. Useful thoughts can decompose goals and create plans, inject relevant commonsense, extract key parts of observations, track progress and transition plans, and handle exceptions.

**Realising it with a frozen LLM.** Because $`\mathcal{L}`$ is unlimited, learning directly in $`\hat{\mathcal{A}}`$ is hard and requires strong language priors. The main setup therefore uses a **frozen** large language model — **PaLM-540B** (Chowdhery et al., 2022) — **prompted with few-shot in-context examples** to generate both domain-specific actions and free-form thoughts. Each in-context example is a human-written trajectory of thoughts, actions, and observations solving a task instance. Two regimes of thought density are used:
- **Dense thoughts** for reasoning-heavy tasks (Figure 1(1)): thoughts and actions are alternated, so the trajectory is a sequence of thought → action → observation steps.
- **Sparse thoughts** for decision-making tasks with many actions (Figure 1(2)): thoughts appear only at the most relevant positions, and the language model itself decides the asynchronous occurrence of thoughts and actions.

**Why the combination helps (four properties the authors claim).** (A) **Intuitive and easy to design** — annotators just type their thoughts on top of the actions they take; no ad-hoc format, thought design, or example selection is used. (B) **General and flexible** — the flexible thought space works across QA, fact verification, text games, and web navigation. (C) **Performant and robust** — strong generalisation from one to six in-context examples, and further gains when fine-tuning is enabled. (D) **Human-aligned and controllable** — a human can inspect the reasoning and even **edit a thought mid-trajectory** to correct the agent's behaviour on the go.

**Knowledge-task instantiation (HotpotQA, FEVER).** A simple Wikipedia web API supplies three actions: `search[entity]` (returns the first 5 sentences of the entity's wiki page, or suggests the top-5 similar entities if it does not exist), `lookup[string]` (returns the next sentence containing `string`, simulating Ctrl+F), and `finish[answer]` (ends the task). This action space is deliberately weaker than state-of-the-art retrievers — the point is to force the model to retrieve via explicit reasoning, mimicking how a human browses Wikipedia. ReAct uses 6 (HotpotQA) and 3 (FEVER) manually composed dense-thought exemplars.

**Combining internal and external knowledge.** Because ReAct is more grounded/factual while CoT is better at *structuring* reasoning (but can hallucinate facts), the paper lets the model back off between the two: **ReAct → CoT-SC** (when ReAct fails to return an answer within a step budget — 7 steps for HotpotQA, 5 for FEVER — fall back to CoT with self-consistency) and **CoT-SC → ReAct** (when the majority answer among $`n`$ self-consistency samples occurs fewer than $`n/2`$ times, i.e. internal knowledge might not confidently support the task, fall back to ReAct).

**Fine-tuning.** Because annotating reasoning traces at scale is costly, ReAct also uses a bootstrapping approach (similar to STaR, Zelikman et al., 2022): 3,000 trajectories with correct answers generated by ReAct are used to fine-tune smaller models (PaLM-8B/62B) to decode full trajectories (thoughts, actions, observations) conditioned on the input question/claim.

## Results
All numbers below are transcribed verbatim from the paper and were **visually verified against the rendered PDF** (Tables 1–5), because the `-layout` text extraction row-displaces the tabular columns.

**Knowledge tasks — PaLM-540B prompting (Table 1).** HotpotQA is scored by exact match (EM); FEVER by accuracy (Acc).

| Prompt method | HotpotQA (EM) | Fever (Acc) |
|---|---|---|
| Standard | 28.7 | 57.1 |
| CoT (Wei et al., 2022) | 29.4 | 56.3 |
| CoT-SC (Wang et al., 2022a) | 33.4 | 60.4 |
| Act | 25.7 | 58.9 |
| ReAct | 27.4 | 60.9 |
| CoT-SC → ReAct | 34.2 | **64.6** |
| ReAct → CoT-SC | **35.1** | 62.0 |
| Supervised SoTA | 67.5 | 89.5 |

Bold marks the best prompting result per column: **ReAct → CoT-SC** is best on HotpotQA (35.1 EM) and **CoT-SC → ReAct** is best on FEVER (64.6 Acc). ReAct alone beats Act on both tasks (value of reasoning to guide acting), outperforms CoT on FEVER (60.9 vs. 56.3) and slightly lags CoT on HotpotQA (27.4 vs. 29.4). All prompting methods remain far below the supervised state of the art (67.5 / 89.5). (Table footnote: HotpotQA EM is 27.1, 28.9, 33.8 for Standard, CoT, CoT-SC as reproduced in Wang et al., 2022b — a separate reproduction, not the main-table figures. Supervised SoTA references: Zhu et al., 2021; Lewis et al., 2020.)

**ReAct vs. CoT failure analysis (Table 2).** On 50 correct + 50 incorrect HotpotQA trajectories each from ReAct and CoT (200 total), manually labelled:

| Mode | Type (definition) | ReAct | CoT |
|---|---|---|---|
| Success | True positive (correct reasoning trace and facts) | 94% | 86% |
| Success | False positive (hallucinated reasoning trace or facts) | 6% | 14% |
| Failure | Reasoning error (wrong reasoning trace, incl. failing to recover from repetitive steps) | 47% | 16% |
| Failure | Search result error (search returned empty / uninformative) | 23% | – |
| Failure | Hallucination (hallucinated reasoning trace or facts) | 0% | 56% |
| Failure | Label ambiguity (right prediction, did not match the label precisely) | 29% | 28% |

Key reads: hallucination is CoT's *major* failure mode (56%) and drives its higher false-positive rate (14% vs. ReAct's 6%); ReAct almost never hallucinates (0%) but its structural constraint raises its reasoning-error rate (47% vs. 16%) — often a specific pattern where the model repetitively re-emits prior thoughts/actions — and it can be derailed by non-informative searches (23% of its errors). This is framed as a factuality-vs-flexibility trade-off, motivating the ReAct+CoT-SC combinations.

**Sample efficiency (Figure 2, qualitative).** Both ReAct+CoT-SC combinations consistently and significantly outperform CoT-SC across the number of samples, reaching 21-sample CoT-SC performance using merely 3–5 samples.

**Fine-tuning / scaling (Figure 3, qualitative).** With prompting only, ReAct is the *worst* of the four methods on PaLM-8/62B (hard to learn both reasoning and acting from few examples). But after fine-tuning on just 3,000 examples, ReAct becomes the *best*: PaLM-8B fine-tuned ReAct outperforms all PaLM-62B prompting methods, and PaLM-62B fine-tuned ReAct outperforms all PaLM-540B prompting methods. Fine-tuning Standard/CoT is markedly worse than fine-tuning ReAct/Act (memorising facts vs. learning to act to retrieve them).

**Decision-making — ALFWorld (Table 3).** ALFWorld (Shridhar et al., 2020b) is a text game with 6 task types; evaluated on 134 unseen games. ReAct uses 3 annotated trajectories per task type (6 prompts per type via permutations of 2 of the 3); the baseline BUTLER is an imitation-learning agent trained on $`10^5`$ expert trajectories per task type. Overall ("All") success rates:

| Method | All success rate (%) |
|---|---|
| Act (best of 6) | 45 |
| ReAct (avg) | 57 |
| ReAct (best of 6) | **71** |
| ReAct-IM (avg) | 48 |
| ReAct-IM (best of 6) | 53 |
| BUTLERg (best of 8) | 22 |
| BUTLER (best of 8) | 37 |

Best ReAct (71%) beats best Act (45%) and BUTLER (37%); even ReAct's *worst* single trial (48%, reported in text) beats the best trial of both. ReAct's advantage over Act is consistent across all six controlled trials, with relative gains from 33% to 90% (averaging 62%). The **ReAct-IM** ablation replaces ReAct's flexible thoughts with dense Inner-Monologue-style external-feedback thoughts; ReAct beats it 71 vs. 53 overall, with consistent advantages on five of six task types — evidence that flexible *internal* reasoning (goal decomposition, commonsense about where objects are), not just reacting to feedback, is what helps.

**Decision-making — WebShop (Table 4).** WebShop (Yao et al., 2022) is an online-shopping environment with 1.18M real products and 12k human instructions; evaluated on 500 test instructions by average **Score** (% of desired attributes covered) and **success rate (SR)** (% of episodes satisfying all requirements). Baselines: imitation learning (IL, 1,012 human trajectories) and IL+RL (+10,587 training instructions).

| Method | Score | SR |
|---|---|---|
| Act | 62.3 | 30.1 |
| ReAct | **66.6** | **40.0** |
| IL | 59.9 | 29.1 |
| IL+RL | 62.4 | 28.7 |
| Human Expert | 82.1 | 59.6 |

One-shot Act already matches IL/IL+RL; adding sparse reasoning (ReAct) gives a further absolute +10% success rate over the previous best. All methods remain far below expert humans (82.1 / 59.6). Across both benchmarks the abstract summarises ReAct as beating imitation and reinforcement-learning methods "by an absolute success rate of 34% and 10% respectively" (ALFWorld: 71 vs. BUTLER 37 ⇒ 34; WebShop: 40.0 vs. ~29–30 ⇒ ≈10), prompted with only one or two in-context examples.

**Generality across LLMs (Appendix A.1, Table 5).** ReAct prompting with GPT-3 (text-davinci-002, greedy) vs. PaLM-540B: HotpotQA exact match 30.8 vs. 29.4 (on a random 500-question subset); ALFWorld success rate 78.4% vs. 70.9% (all 134 games) — GPT-3 consistently outperforms PaLM-540B here, showing the recipe is not model-specific.

**Human-in-the-loop control (Appendix A.3, Figure 5).** By editing just two thoughts of a failing ALFWorld ReAct trajectory (removing one hallucinating thought, adding a hint), a human can redirect the agent to succeed — turning "typing tens of actions" into "only editing a couple of thoughts", a controllability impossible for Act-only or classic RL policies.

## Figures
*Figures deferred (text-first), consistent with the `agent`-batch precedent ([CoT](src-cot-2022.md), [Self-Consistency](src-self-consistency-2022.md), [ToT](src-tot-2023.md), [Self-Refine](src-self-refine-2023.md), [Zero-Shot Planners](src-zero-shot-planners-2022.md), [Plan-and-Solve](src-plan-and-solve-2023.md), [RAP](src-rap-2023.md)).* The paper has **5 figures**: **Fig 1** (the central schematic — side-by-side trajectories of 4 prompting styles: (a) Standard, (b) CoT/Reason-only, (c) Act-only, (d) ReAct/Reason+Act — on a HotpotQA question, plus (a) Act-only vs (b) ReAct on an ALFWorld game; example trajectories, no transcribable metrics); **Fig 2** (line plot of HotpotQA EM / FEVER Acc vs number of CoT-SC samples for the ReAct+CoT-SC combinations vs CoT/CoT-SC — per-point values figure-only, summarised qualitatively in `## Results`); **Fig 3** (grouped-bar scaling chart: prompting vs fine-tuning for Standard/CoT/Act/ReAct on PaLM-8B/62B/540B on HotpotQA — its per-point EM bars are figure-only, captured as a qualitative ranking in `## Results`); **Fig 4** (an example HotpotQA trajectory where the gold label is outdated and only ReAct retrieves the up-to-date answer — example, no metrics); **Fig 5** (the human-in-the-loop thought-editing example on ALFWorld — example, no metrics). All quantitative results live in the inline **Tables 1–5** (`## Results`), each visually confirmed against the rendered PDF. Figs 2–3 hold figure-only per-point values (Fig 2's sample-count curves; Fig 3's 8B/62B/540B × prompt/finetune EM bars) that appear in no table — their bar/curve heights are eyeballed, not verbatim-transcribable, and are captured relationally in `## Results` (e.g. the fine-tuned-ReAct ranking), so no verbatim-transcribable number is lost by deferral. No `figures_manifest` (figures not extracted this pass).

## Key innovation
The single idea: **augment the action space with language itself** ($`\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}`$), so that "thinking" becomes just another kind of action the model emits, interleaved with environment-affecting actions in one trajectory. This closes the loop that CoT and action-only prompting each leave open — reasoning without grounding (CoT hallucinates) and acting without planning (Act cannot decompose goals or recover). It requires **no new architecture and no training** in its core form (few-shot prompting of a frozen LLM), yet unifies knowledge-intensive reasoning and interactive decision-making under one prompt format, and yields traces that are interpretable and human-editable. ReAct is the canonical "reason–act–observe" agent loop.

## Lineage

**Grew out of**

- Huang, 2022, Inner Monologue: embodied reasoning through planning with language models (`huang2022monologue`; idea; no page here). For: ReAct, a prompt-based paradigm that interleaves reasoning traces and actions. Kept: The closed loop: a language model acts in an environment, gets feedback, and verbal thoughts in between motivate the next action. Changed: The thoughts are no longer injected feedback on the state of the environment but free, sparse reasoning by the model itself (goals, plans, common sense). “To our knowledge, Inner Monologue is the first work that demonstrates such a closed-loop system, which ReAct builds on.” (PDF p. 9)
- [Chain-of-thought prompting](src-cot-2022.md) (`wei2022chain`; idea). For: ReAct, a prompt-based paradigm that interleaves reasoning traces and actions. Kept: Prompting a large language model with a few examples so that it writes out its reasoning steps. Changed: The reasoning steps alternate with actions and the observations they return, instead of running from the question to the answer inside the model. “this 'chain-of-thought' reasoning is a static black box, in that the model uses its own internal representations to generate thoughts and is not grounded in the external world” (PDF p. 2)

**Line of research**

- Acting with language models: pre-trained language models that plan and act in interactive environments by predicting actions (Ahn 2022, SayCan; Nakano 2021, WebGPT; Yao 2020, CALM; Huang 2022a, zero-shot planners).

**Led to**

- [LATS](src-lats-2023.md) (method)
- [Personal health agent](src-personal-health-agent-2026.md) (method)
- [Super-agent design](src-dsh-superagent-2026.md) (method)

## Connections

- [src-cot-2022](src-cot-2022.md) (builds-on) Chain-of-thought prompting: ReAct also prompts a language model to write out its reasoning in steps, but alternates these steps with actions that bring in outside information. Chain-of-thought prompting alone serves as its reasoning-only baseline.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: The authors test ReAct with GPT-3 as well as PaLM to see whether the prompting method works across different language models.
- [src-self-consistency-2022](src-self-consistency-2022.md) (uses) Self-consistency: ReAct switches to self-consistency if it cannot answer within the allotted steps. The combined method switches from self-consistency to ReAct if too few sampled reasoning paths agree on the most common answer.
- [src-rag-2020](src-rag-2020.md) (compares-with) RAG: The table of results for question answering and fact checking sets ReAct beside the best supervised systems, with RAG as one of the two sources cited. The paper says that all prompting methods are still far from them.
- [src-zero-shot-planners-2022](src-zero-shot-planners-2022.md) (compares-with) Language models as zero-shot planners: ReAct sets itself apart from earlier work such as this study of zero-shot planners, in which a language model proposes actions or plans. The model there, it says, does not reason about high-level goals or keep a working memory.
- [src-hugginggpt-2023](src-hugginggpt-2023.md) (contrasts-with) HuggingGPT: Both let a language model act through something outside itself. ReAct takes turns between a thought, an action and its result; HuggingGPT first splits a request into a list of tasks and then assigns a fitting AI model to each.
- [src-rap-2023](src-rap-2023.md) (contrasts-with) RAP: Both let a language model reason in steps. ReAct acts on something outside the model and reasons on with what comes back, whereas RAP has the same model predict the outcome of each step and search for a good path.
- [few-shot](../concepts/few-shot.md) (applies) Few-shot learning: The authors test ReAct in a few-shot setting by giving the language model a handful of examples in its prompt before asking it to solve a new task.
- [in-context-learning](../concepts/in-context-learning.md) (applies) In-context learning: ReAct is taught by examples in the prompt: a language model that is not trained further sees a few solved tasks and then produces thoughts and actions for a new task in the same way.
- [language-model](../concepts/language-model.md) (applies) Language model: ReAct is a method for large language models: the same model writes the reasoning in words and the actions that the task needs, in turn.
- [prompting](../concepts/prompting.md) (applies) Prompting: ReAct is itself a way of prompting: people write example solutions made of thoughts, actions and observations, and these examples are put into the prompt of the language model.
- [tool-use](../concepts/tool-use.md) (applies) Tool use: In the paper's method, a language model takes actions that reach sources outside itself. It can, for example, query Wikipedia through a program interface and use what it retrieves to support its reasoning.
- [llm-agent-lineage](../lineages/llm-agent-lineage.md) (treated-in) Lineage of language-model agents: Shows the descent of this work among related ones.
- [src-dsh-superagent-2026](src-dsh-superagent-2026.md) (led-to) Super-agent design: A later paper whose core contribution grew out of this one.
- [src-lats-2023](src-lats-2023.md) (led-to) LATS: A later paper whose core contribution grew out of this one.
- [src-personal-health-agent-2026](src-personal-health-agent-2026.md) (led-to) Personal health agent: A later paper whose core contribution grew out of this one.
- [src-autogen-2023](src-autogen-2023.md) (later-work) AutoGen: A later paper that takes something from this work into its own.
- [src-biomni-2026](src-biomni-2026.md) (later-work) Biomni: A later paper that sets itself beside this work.
- [src-camel-2023](src-camel-2023.md) (later-work) CAMEL: A later paper that mentions this work.
- [src-clinical-agent-benchmark-2026](src-clinical-agent-benchmark-2026.md) (later-work) Benchmark of agent systems for clinical decisions: A later paper that takes something from this work into its own.
- [src-deepevidence-2026](src-deepevidence-2026.md) (later-work) DeepEvidence: A later paper that takes something from this work into its own.
- [src-gpt-4v-2023](src-gpt-4v-2023.md) (later-work) GPT-4V: A later paper that takes something from this work into its own.
- [src-marrvel-mcp-2026](src-marrvel-mcp-2026.md) (later-work) MARRVEL-MCP: A later paper that sets itself beside this work.
- [src-memgpt-2023](src-memgpt-2023.md) (later-work) MemGPT: A later paper that sets itself beside this work.
- [src-metagpt-2023](src-metagpt-2023.md) (later-work) MetaGPT: A later paper that takes something from this work into its own.
- [src-paper2agent-2026](src-paper2agent-2026.md) (later-work) Paper2Agent: A later paper that mentions this work.
- [src-reflexion-2023](src-reflexion-2023.md) (later-work) Reflexion: A later paper that takes something from this work into its own.
- [src-robin-2025](src-robin-2025.md) (later-work) Robin: A later paper that takes something from this work into its own.
- [src-scbasecount-2026](src-scbasecount-2026.md) (later-work) scBaseCount: A later paper that takes something from this work into its own.
- [src-toolformer-2023](src-toolformer-2023.md) (later-work) Toolformer: A later paper that sets itself beside this work.
- [src-toolgen-2024](src-toolgen-2024.md) (later-work) ToolGen: A later paper that takes something from this work into its own.

## Common confusions
- **ReAct vs. CoT.** CoT ([src-cot-2022](src-cot-2022.md)) is reasoning-*only*: a static internal chain with no external grounding, so it can hallucinate facts. ReAct interleaves thoughts with grounded actions/observations. (ReAct's critique of CoT is *scoped to knowledge-intensive tasks* — it does not claim CoT is bad at, e.g., arithmetic; the two are complementary, and ReAct's best knowledge-task results actually *combine* them.)
- **ReAct vs. Act-only.** "Act" is the ReAct ablation with all thoughts removed (loosely like WebGPT's interaction style but here few-shot-prompted, not RL-trained). Act can issue API calls but cannot plan, decompose goals, or recover from surprises — which is exactly what the thoughts add.
- **ReAct vs. ReAct-IM (Inner Monologue style).** Both interleave language with actions, but ReAct-IM's "thoughts" are restricted to observing environment state and tracking goal completion; ReAct's thoughts are flexible/sparse and include goal decomposition, next-subgoal selection, and commonsense — hence 71 vs. 53 on ALFWorld.
- **"ReAct is a new model/architecture."** No — in its core form it is a *prompting method* over a frozen LLM (PaLM-540B; also GPT-3). There is no new architecture; the optional fine-tuning experiments train existing PaLM-8/62B on ReAct trajectories.
- **ReAct's "actions" vs. modern tool/function calling.** ReAct's actions are hand-designed, task-specific text commands (`search[]`, `lookup[]`, `finish[]`, ALFWorld moves) parsed by the environment — a conceptual ancestor of, but not identical to, today's structured function-calling APIs.

## Glossary terms
- **Thought / reasoning trace** — a language-space action $`\hat{a}_t \in \mathcal{L}`$ that does not change the environment (no observation feedback) and only updates the agent's context to support later reasoning/acting.
- **Augmented action space** $`\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}`$ — the ordinary action space unioned with the space of language (thoughts).
- **Dense vs. sparse thoughts** — thought-per-step interleaving (reasoning tasks) vs. thoughts only at a few relevant positions with the LM deciding when (decision tasks).
- **`search[]` / `lookup[]` / `finish[]`** — the three-action Wikipedia API used for HotpotQA/FEVER.
- **CoT-SC (self-consistency)** — sample many CoT trajectories (here 21, temperature 0.7) and take the majority answer; used as baseline and fallback.
- **ALFWorld / WebShop** — text-game (household tasks) and online-shopping interactive benchmarks.
- **HotpotQA / FEVER** — multi-hop question answering / fact verification benchmarks (question-only setup here).
- **BUTLER** — the ALFWorld imitation-learning baseline agent.
- **ReAct-IM** — the Inner-Monologue-style ablation of ReAct.

## Quotes
- "The idea of ReAct is simple: we augment the agent's action space to $`\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}`$, where $`\mathcal{L}`$ is the space of language." (§2, p. 3)
- "reasoning traces help the model induce, track, and update action plans as well as handle exceptions, while actions allow it to interface with and gather additional information from external sources such as knowledge bases or environments." (Abstract, p. 1)
- "Hallucination is a serious problem for CoT, resulting in much higher false positive rate than ReAct (14% vs. 6%) in success mode, and make up its major failure mode (56%)." (§3.3, p. 6)
- "To our knowledge, ReAct is the first demonstration of combined reasoning and action using an LLM applied to an interactive environment within a closed-loop system." (§4, p. 8)

## Open Questions
- **Prompting context limit.** Complex tasks with large action spaces need more demonstrations to learn well, which can exceed the in-context length limit — the main scalability bottleneck of the pure prompting form.
- **Decoding.** ReAct's repetitive-thought failure pattern (a frequent reasoning-error mode where the model regenerates its prior thoughts/actions and fails to break the loop) is attributed partly to sub-optimal greedy decoding; better decoding (e.g. beam search) is left to future work (footnote 4). (The higher *overall* reasoning-error rate vs. CoT is attributed to ReAct's structural interleaving constraint, not to decoding — see `## Results`.)
- **Better/more fine-tuning data.** Initial fine-tuning is promising; learning from more high-quality human annotations is flagged as the way to close the large gap to supervised SoTA.
- **Scaling + RL.** Multi-task training and combining ReAct with complementary paradigms like reinforcement learning are proposed as routes to stronger agents.
- **Vault follow-ups.** How do the pages [Reflexion](src-reflexion-2023.md) and [LATS](src-lats-2023.md) **use** this loop? (See [llm-agent-lineage](../lineages/llm-agent-lineage.md).)

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-07-01 — **Ingested** from `raw/papers/src-react-2022.pdf` → `draft` (category `agent`, architecture `other`, paradigm `other`). The 9th `agent`-batch (batch 2) page and the canonical "reason–act–observe" LLM-agent paradigm — interleaving free-form reasoning traces ("thoughts") with grounded actions over a **frozen** LLM. `citation_key` `yao2023react` (first author Shunyu Yao, Princeton; \*work during Google internship; verified from the PDF p.1 byline + arXiv API 7-author list); `arxiv_id` 2210.03629 (in-hand v3, ICLR camera-ready, verified from the PDF margin + title match); **year `2023`** — deliberate preprint-vs-venue divergence: slug `src-react-2022` = arXiv v1 (Oct 2022) but `citation_key`/`year` = ICLR-2023 venue ("Published as a conference paper at ICLR 2023" stamped on p.1), per devlin2019bert / dosovitskiy2021vit / he2020moco precedent. `lineage: [wei2022chain, wang2023selfconsistency, huang2022zeroshot]`. Figures deferred (text-first, agent-batch precedent) — the 5 figures are schematic trajectories (Fig 1/4/5) + plots whose numbers are tabulated or figure-only-qualitative (Fig 2/3), so no transcribable quantitative content is lost. Tier-1 light review 8/8 pass; Tables 1–5 all VISUALLY CONFIRMED against the rendered PDF pp.5,6,8 (Table 1 had the classic `-layout` row-displacement, resolved via the render).
- 2026-07-01 — **Gate 1+2 → `audit-passed`** (audit-id 1032p45r; report `_meta/audit-reports/2026-07-01-1032-src-react-2022.md`). Gate 1: 7 fresh-spawn Opus rounds R1–R7 → 0 Critical / 0 Major / 8 Minor (all fixed in FIX-1, independently re-verified ALL-CLEAR). Gate 2: genuine GPT-5 (`codex exec -m gpt-5.5`) verified=40 mismatch=0 extraction-suspect=13 not-in-source=0 → CLEAN; the 13 math-glyph / `-layout` extraction-suspects blind-adjudicated against the PDF render → all resolved-in-favour (reconciliation invariant 13==13).
- 2026-07-01 — **Gate 3 → `ai-verified`** (gate3-id 1042p45r; report `_meta/audit-reports/2026-07-01-1042-src-react-2022-gate3.md`). 3 blind Opus lenses (teaching / links-lineage / coherence) → 0 Critical / 0 Major / 3 Minor (all fixed in Gate-3 FIX-1: Mystere action-token accent, double-pipe `## Lineage` wikilinks, RAP "self-simulated" world model). `ai-verified` = the AI-trust terminal reached by AI audit alone (§0; `canonical` is the optional later human-review layer).
- 2026-07-05 — **[edit]** `## Lineage`'s "Led to" paragraph called Reflexion and LATS "direct descendants not yet ingested" — stale, since both reached `ai-verified` on 2026-07-01. Added `[[src-reflexion-2023|Reflexion]]` / `[[src-lats-2023|LATS]]` wikilinks and noted both are now `ai-verified`. The parallel `## Open Questions` "Vault follow-ups" bullet carried the same stale framing ("to be resolved when those pages are ingested") — a QC `--sub` counterfactual caught this as a self-contradiction with the just-fixed Lineage paragraph; reworded to "now-`ai-verified`" + wikilinks, matching the src-camel-2023.md / src-autoresearch-2026.md precedent of fixing both sections. No fact/number/citation changed; `last_updated` 2026-07-01 → 2026-07-05. Non-cosmetic edit to an `ai-verified` page → `stale-reverify` entry appended to `pending-verification-queue.md` (editor-requeue duty, §6).

</details>

