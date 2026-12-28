---
title: 'CAMEL: Communicative agents for "Mind" exploration of large language model society'
type: source
tags: [camel, agent, multi-agent, role-playing, inception-prompting, cooperative-AI, communicative-agents, instruction-following, LLM, synthetic-data]
created: 2026-07-01
last_updated: 2026-12-28
status: cross-verified
sources: [li2023camel]
citation_key: li2023camel
arxiv_id: "2303.17760"
year: 2023
category: agent
architecture_family: other
paradigm: other
key_innovation: "Role-playing with inception prompting — a cooperative multi-agent framework where two chat LLMs are each given a carefully engineered system prompt assigning complementary roles (an instruction-giving 'AI user' and a task-executing 'AI assistant'), so that from a short human idea and a choice of roles they autonomously converse toward task completion; the same set-up doubles as a scalable engine for generating instruction-following conversational data and for studying the cooperative behaviours of a 'society' of agents."
lineage: []
task: multi-agent-cooperation
venue: "NeurIPS 2023 (37th Conference on Neural Information Processing Systems; stamped on p.1 footer). arXiv preprint 2303.17760 (v1 Mar 2023; in-hand PDF v2, 2 Nov 2023, cs.AI). Open-source library at github.com/camel-ai/camel (project site camel-ai.org)."
audit_scope: facts-and-teaching
audited_on: 2026-12-28
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-28
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# CAMEL: Communicative Agents for "Mind" Exploration of Large Language Model Society (2023)

## TL;DR
CAMEL is a **cooperative multi-agent framework** in which two chat LLMs role-play complementary parts — an **AI user** that keeps giving instructions and an **AI assistant** that keeps solving them — and converse autonomously to complete a task that was specified from a short human **idea** and the roles a person chose. The mechanism meant to keep the two agents on task is **inception prompting**: a set of carefully engineered prompts (one for the task specifier, and the system prompts of the assistant and the user) that assign roles, enforce a strict turn-taking protocol, and set termination conditions, all given once at the start, so that the agents then run on their own. Beyond the framework, the paper uses its framework to generate four datasets — two conversational (**AI Society, Code**) and two single-turn problem-solution (**Math, Science**) — then shows these datasets progressively improve a fine-tuned LLaMA-7B, and demonstrates that multi-agent CAMEL solutions beat `gpt-3.5-turbo` single-shot solutions in both human and GPT-4 evaluations. The library is open-sourced at github.com/camel-ai/camel.

## 🎓 For the newcomer

- **Intuition.** A normal chatbot needs a human to keep steering it — you type an instruction, read the reply, type the next instruction, and so on. Writing those instructions well often needs expertise you may not have. CAMEL's question is: *what if we let two chatbots prompt each other instead of a human?* One agent is told, in effect, that it is the **user** and must keep giving instructions; the other that it is the **assistant** and must keep producing solutions. From a single seed idea (e.g. "develop a trading bot for the stock market"), a **task-specifier** agent first fleshes the idea into a concrete task, and then the user and assistant agents talk back and forth — instruction, solution, next instruction, next solution — until the user agent judges the task done or a stopping rule ends the chat, with **no human in the loop after the start**. The whole trick lives in the *wording* of the agents' opening instructions; the authors call it **inception prompting** because the roles and rules are implanted at the very beginning and the conversation then unfolds automatically.
- **Prerequisites.** [Large language models](../concepts/language-model.md) and chat LLMs (CAMEL's agents are `gpt-3.5-turbo`); [prompting](../concepts/prompting.md) and [in-context learning](../concepts/in-context-learning.md) (the whole framework is steered by system prompts, not by retraining); [instruction tuning](../concepts/instruction-tuning.md) (training a model further on instructions and answers, which is what the generated data is used for); and the idea of **synthetic / model-generated training data**. Prompting methods it cites for context: [Chain-of-Thought](src-cot-2022.md) and [ReAct](src-react-2022.md).
- **Analogy (this is an analogy, not an identity).** Think of a **simulation study** in epidemiology: rather than wait for real patients, you specify a *data-generating process* and let it mass-produce synthetic datasets to study how a method behaves. CAMEL's role-playing set-up is that data-generating process for *conversations*: instead of paying humans to write instruction-following dialogues, it constrains two agents into fixed roles and lets them generate the dialogues automatically and at scale. A second, looser parallel is the **standardised-patient** exercise in clinical training — two people hold fixed complementary roles (one presents the case, one responds) while an examiner can step in to critique, mirroring CAMEL's fixed AI **user** / AI **assistant** pair plus its optional **critic** — except that in CAMEL the user and assistant roles are LLMs (and the critic may be an LLM or a human). (Both are analogies for the *setup and data-generation*, not claims that CAMEL literally implements a statistical simulation or a clinical exam. The first breaks down because a simulation study knows the true values, while the generated conversations come with no known right answer; the second because a standardised patient plays a case written beforehand, while both chatbots make up their messages as they go.)
- **Why it mattered.** The paper (first posted in March 2023) shows two LLM agents **cooperating through role-play** after a person has given only the idea and the roles, and it uses such conversations for two purposes at once: a **task-solving method** and a **scalable source of synthetic data**. It assigns the roles **through system prompts** and describes the failures it met in autonomous agent chat (role flipping, repeated instructions, flake replies, infinite loops) with prompt wording meant to prevent them. The paper open-sources its library (camel-ai) for building communicative-agent systems.

## Background
Chat-based LLMs had produced remarkable progress in complex task-solving, but — the paper stresses — their success **relies heavily on human input to guide the conversation**. Users must supply precise, well-crafted prompts based on their intentions and the model's feedback; doing so can be challenging, time-consuming, and sometimes impossible, and often demands deep domain expertise (the paper's running example: a person with no trading expertise trying to prompt a chatbot to build a trading application). This motivates the paper's central question: *can we replace human intervention with an autonomous communicative agent that can steer the conversation toward task completion with minimal human supervision?*

The **Related Work** situates CAMEL against three lines: (1) **communicative agents** — communication between agents, and with agents, especially in natural language, in competitive vs cooperative settings, and the sub-field of **cooperative AI**; (2) **instructional LLMs and prompt engineering** — InstructGPT's observation that LLMs may not align with user intent (motivating RLHF and instruction fine-tuning), prompting methods such as Chain-of-Thought, zero-shot-CoT and ReAct, and the challenge of building instruction datasets (hand-crafted, crowdsourced, or model-generated as in Self-Instruct and Unnatural Instructions); and (3) **AI alignment** — ensuring AI systems adhere to their designers' intended goals and values; the paper says that its role-playing experiments "probe the alignment of LLMs". In their preliminary analysis the authors observed four recurring failure modes when a "society of agents" is asked to cooperate autonomously: **role flipping, the assistant repeating instructions, flake replies, and infinite loops of messages** — the problems inception prompting is engineered to prevent.

## Method

**Role-playing framework.** The paper studies communicative agents under **cooperative** settings, focusing on the **assistant–user** scenario. A role-playing session is instantiated from (a) a preliminary **idea** and (b) a **role assignment**, both provided by humans. A dedicated **task-specifier** agent then brainstorms the idea into a concrete, well-defined task (its motivation: conversational agents need a concrete task prompt, which a non-expert may find hard to write — so the task specifier acts as "an enhanced imagination module"). After task specification, an **AI assistant** role and an **AI user** role are assigned via **system messages** — the assistant system prompt is denoted $`\mathcal{P}_A`$ and the user system prompt $`\mathcal{P}_U`$. Letting $`\mathcal{F}_1, \mathcal{F}_2`$ denote two large-scale auto-regressive language models, the agents are obtained by conditioning each model on its system prompt: the assistant $`\mathcal{A} \leftarrow \mathcal{F}_1^{\mathcal{P}_A}`$ and the user $`\mathcal{U} \leftarrow \mathcal{F}_2^{\mathcal{P}_U}`$. In the running example the assistant is a *Python Programmer* and the user is a *Stock Trader*; the AI user acts as a **task planner** (interactive planning of feasible steps) and the AI assistant as a **task executor** ("offering solutions, executing planned steps, and providing responses to the AI user").

**Conversation toward task-solving.** The two agents then collaborate in an **instruction-following** manner. Denote the user's instruction message at time $`t`$ by $`\mathcal{I}_t`$ and the assistant's solution by $`\mathcal{S}_t`$. The conversation set up to time $`t`$ is

```math
\mathcal{M}_t = \{(\mathcal{I}_0, \mathcal{S}_0), \dots, (\mathcal{I}_t, \mathcal{S}_t)\} = \{(\mathcal{I}_i, \mathcal{S}_i)\}\big|_{i=0}^{t} \quad (1)
```

At step $`t{+}1`$ the user takes the history and issues a new instruction, which (with the history) is passed to the assistant, which returns a solution:

```math
\mathcal{I}_{t+1} = \mathcal{U}(\mathcal{M}_t) \quad (2) \qquad \mathcal{S}_{t+1} = \mathcal{A}(\mathcal{M}_t, \mathcal{I}_{t+1}) \quad (3)
```

and the message set is updated:

```math
\mathcal{M}_{t+1} \leftarrow \mathcal{M}_t \cup (\mathcal{I}_{t+1}, \mathcal{S}_{t+1}) \quad (4)
```

The paper notes that this formulation can easily be extended to human–AI communication and, via **message-passing graphs**, to communication among an arbitrary number of agents (the experiments use two).

**Critic-in-the-loop.** To improve controllability, above all when the person has clear goals or strong preferences, the framework can add a **critic** agent that selects among proposals or gives feedback to the role-playing agents, enabling **tree-search-like decision-making**. The critic may be an AI agent or a human (details and case studies in the appendix).

**Inception Prompting.** Because prompt engineering is central, the framework's prompting is concentrated entirely at the **start** — once the conversation begins, the agents prompt each other automatically in a loop until termination; hence "inception" prompting. The inception prompt has three parts: the **task-specifier prompt** $`\mathcal{P}_T`$, the **assistant system prompt** $`\mathcal{P}_A`$, and the **user system prompt** $`\mathcal{P}_U`$. $`\mathcal{P}_A`$ and $`\mathcal{P}_U`$ are largely **symmetrical** and encode the assigned task and roles, communication protocol, termination conditions, and constraints to avoid unwanted behaviours. Key engineered chunks (AI Society scenario) and the failure mode each targets:

- **"Never forget you are a `<ASSISTANT_ROLE>` and I am a `<USER_ROLE>`."** — assigns the role and tells each agent the other's role.
- **"Never flip roles! Never instruct me!"** — meant to prevent **role flipping** (the assistant taking control and instructing the user).
- **"You must decline my instruction honestly if you cannot perform … due to physical, moral, legal reasons or your capability and explain the reasons."** — prohibits producing harmful, false, illegal, or misleading content.
- **"Unless I say the task is completed, you should always start with: `Solution: <YOUR_SOLUTION>` … specific, and provide preferable implementations and examples for task-solving."** — encourages a **consistent response format**, meant to prevent vague **flake replies** (e.g. "I will do something").
- **"Always end `<YOUR_SOLUTION>` with: `Next request.`"** — keeps the conversation going by requesting the next instruction.
- On the **user** side: instructions must come in exactly **two formats** — *(1) Instruct with a necessary input* / *(2) Instruct without any input* — which mirrors the standard instruction-following data structure (so the generated pairs are easy to reuse for fine-tuning); and the user must, when finished, reply with the single end-of-task token **`<CAMEL_TASK_DONE>`** (here "token" is an agreed code word that ends the conversation; in "token limit" below it is the unit in which a model counts text), which is meant to prevent the **infinite loop** in which agents might keep thanking each other or saying goodbye.

**Data generation at scale.** For large-scale study the roles and ideas are themselves generated by prompting LLMs rather than by humans: an **assistant-role generation** prompt, a **user-role generation** prompt, and a **task-generation** prompt (Figure 3). This lets the framework produce the datasets described in `## Results`.

## Results

Experiments used **two `gpt-3.5-turbo` agents** with inception prompts, focused on the **AI Society** setting.

**Datasets generated.**
- **AI Society**: 50 assistant roles × 50 user roles × 10 tasks per role-combination → **25,000 conversations**.
- **Code**: generated across **20 programming languages** and **50 domains**.
- **Math**: **50K** problem-solution pairs (GPT-4 generates 25 topics × 25 subtopics per topic × 80 problems per (topic, subtopic) pair).
- **Science**: **20K** problem-solution pairs each for **Physics, Biology, and Chemistry** (25 topics × 25 subtopics × 32 problems per (topic, subtopic) pair per subject) (Table 4).
- **Misalignment** (a **fifth** dataset, not used for fine-tuning): a simulation of possible malicious applications, generated to **demonstrate the potential risks** of an unaligned autonomous agent system, not to improve a model. (The paper's worked example of misuse, the "evil mind", has a hacker work with an AGI agent to "take control of the world"; the paper does not say whether it belongs to this dataset.) (See `## Open Questions` for the paper's acknowledged misuse limitation.)

**Termination conditions** (to keep data clean and costs bounded): *User No Instruct* (user fails to instruct for 3 rounds → end); *Assistant Instruct* (assistant instructs the user → role reversal → end); *End of Task Token* (`<CAMEL_TASK_DONE>` → end); *Assistant & User Token Limit* (`gpt-3.5-turbo` token limit reached → end); *Maximum Number of Messages* (capped at **40 messages** — a cost safeguard, since cost grows **quadratically** with conversation length).

**Agent evaluation (Table 1).** From the AI Society and Code datasets, 100 tasks each were randomly selected. GPT-4 summarised each multi-turn CAMEL conversation into a single consolidated solution (also making the solution's origin undetectable by format, for fairness), which was compared against a `gpt-3.5-turbo` **single-shot** solution to the same task (one direct answer without a conversation; not "one-shot" prompting, which gives the model one worked example), by human evaluators and by a GPT-4 evaluator. A total of **453 human responses** were collected (human evaluation done only for AI Society, "as assessing code is generally harder for humans (without running the code)").

| Dataset | Evaluation type | Draw | `gpt-3.5-turbo` wins | CAMEL agents win |
|---|---|---|---|---|
| AI Society | Human evaluation | 13.3% | 10.4% | **76.3%** |
| AI Society | GPT-4 evaluation | 4.0% | 23.0% | **73.0%** |
| Code | GPT-4 evaluation | 0.0% | 24.0% | **76.0%** |

The CAMEL multi-agent solution outperforms the single-shot solution "by a big margin". The paper calls the human and GPT-4 evaluations "highly aligned" but gives no measure of agreement; what is similar in the table is the share of CAMEL wins on AI Society.

**Emergence of knowledge (Table 2).** "Emergence" here means better answers after training on a further dataset, at one and the same model size; on the page on [chain-of-thought prompting](src-cot-2022.md) the word means an ability that appears only in large models (this comparison is the page's own, not the paper's). A **LLaMA-7B** model was **progressively fine-tuned** on the datasets in order — AI Society → Code → Math → Science — and, at each stage, a GPT-4 evaluator compared the model **before (Model 1)** vs **after (Model 2)** adding the next dataset, over questions that `gpt-3.5-turbo` was prompted to write (**20 AI Society + 20 code + 20 math + 60 science** = 120 test tasks; the paper does not say whether they were checked against the training data; each domain row's Draw + Model 1 wins + Model 2 wins sums to that domain's task count). Each block below is one Model 1 → Model 2 comparison:

*Block 1 — Model 1 = LLaMA-7B (base) vs Model 2 = +AI Society:*

| Test domain | Draw | Model 1 wins | Model 2 wins |
|---|---|---|---|
| AI Society | 0 | 6 | 14 |
| Code | 0 | 0 | 20 |
| Math | 9 | 5 | 6 |
| Science | 0 | 13 | 47 |

*Block 2 — Model 1 = +AI Society vs Model 2 = +AI Society +Code:*

| Test domain | Draw | Model 1 wins | Model 2 wins |
|---|---|---|---|
| AI Society | 4 | 8 | 8 |
| Code | 1 | 9 | 10 |
| Math | 5 | 8 | 7 |
| Science | 1 | 19 | 40 |

*Block 3 — Model 1 = +AI Society +Code vs Model 2 = +AI Society +Code +Math:*

| Test domain | Draw | Model 1 wins | Model 2 wins |
|---|---|---|---|
| AI Society | 5 | 6 | 9 |
| Code | 1 | 9 | 10 |
| Math | 1 | 3 | 16 |
| Science | 3 | 8 | 49 |

*Block 4 — Model 1 = +AI Society +Code +Math vs Model 2 = +AI Society +Code +Math +Science:*

| Test domain | Draw | Model 1 wins | Model 2 wins |
|---|---|---|---|
| AI Society | 3 | 1 | 16 |
| Code | 1 | 8 | 11 |
| Math | 10 | 5 | 5 |
| Science | 9 | 2 | 49 |

*Block 5 — Model 1 = LLaMA-7B (base) vs Model 2 = +AI Society +Code +Math +Science (all):*

| Test domain | Draw | Model 1 wins | Model 2 wins |
|---|---|---|---|
| AI Society | 0 | 0 | 20 |
| Code | 0 | 0 | 20 |
| Math | 0 | 0 | 20 |
| Science | 0 | 0 | 60 |

The paper's summary is that Model 2 "almost always performs better than Model 1, especially on the added dataset". Block 2 is the weak spot: after adding Code, the model wins 10 to 9 on Code, ties 8 to 8 on AI Society and loses 7 to 8 on Math. The paper also reports gains on other domains in some cases (e.g. training on Code improves Science because the Code dataset contains scientific-domain problems). The paper notes the draws differ in *kind*: the 9 Math draws in Block 1 (base vs +AI Society) reflect *equally bad* solutions, whereas the 10 Math draws in Block 4 reflect *equally good* ones.

**HumanEval(+) (Table 3).** The final **CAMEL-7B** (LLaMA-7B fine-tuned on all four datasets) was benchmarked on two tests of **writing code**, HumanEval and HumanEval+ (in %; background, not from the paper: a program is run against tests, no person judges it, and `pass@k` is the chance that at least one of k attempts passes):

| Model | HumanEval `k=1` | HumanEval `k=100` | HumanEval+ `k=1` | HumanEval+ `k=100` |
|---|---|---|---|---|
| `gpt-3.5-turbo` | 69.4 | 94.0 | 61.7 | 89.8 |
| LLaMA-7B | 10.5 | 36.5 | – | – |
| Vicuna-7B | 11.0 | 42.9 | 9.9 | 34.7 |
| **CAMEL-7B** | **14.0** | **57.9** | **12.2** | **50.0** |

CAMEL-7B surpasses both LLaMA-7B and Vicuna-7B "by a big margin", though it remains well below `gpt-3.5-turbo`.

**Supporting results (appendix).**
- **vs Zero-shot-CoT (Table 8).** Compared with `gpt-3.5-turbo` equipped with zero-shot-CoT, CAMEL wins under GPT-4 evaluation: Draw **4.0%**, Zero-CoT wins **28.0%**, CAMEL agent wins **68.0%**.
- **Inception-prompt ablation (Table 9).** Removing the communication-protocol / response-alignment chunks of the AI Society inception prompt hurts: original vs ablated inception prompt, GPT-4 evaluation — Draw **0.0%**, ablated wins **25.0%**, original wins **75.0%** ; the paper takes this as showing how much well-designed inception prompts matter.
- **Non-LLaMA transfer (Table 6).** Fine-tuning **FlanT5** on AI Society data beats base FlanT5 (Draw 1, Model 1 wins 0, Model 2 wins 19 of 20) and even beats LLaMA-7B fine-tuned on AI Society (Draw 2, FlanT5 wins 10, LLaMA-7B wins 8).
- **OpenLLM / lm-evaluation-harness (Table 7).** On the Eleuther AI harness (ARC-C, HellaSwag, MMLU, TruthfulQA), CAMEL-13B (role-play datasets) averages **58.0** vs LLaMA-13B's **56.1** (Δ +1.9), and CAMEL\*-33B (role-play + ShareGPT + Alpaca) averages **64.0**, above LLaMA-33B's 61.7 and just below LLaMA-65B's **64.2** (the paper's text speaks of "consistent improvement" over both). The 13B gain comes from MMLU and TruthfulQA; on ARC-C and HellaSwag, CAMEL-13B scores slightly lower than LLaMA-13B.

**Training details (Appendix K).** LLaMA-7B fine-tuned for **3 epochs**, per-GPU train batch 4, eval batch 16, gradient-accumulation 8, learning rate **2e-5**, weight decay 0, warmup ratio 0.04, cosine scheduler, BF16/TF32/gradient-checkpointing enabled; trained on **4× A100-80GB GPUs**. Code under **Apache 2.0**; datasets under **CC BY-NC 4.0** (non-commercial use only). The paper intends CAMEL "solely for research use" and advises the same for any model trained on the datasets.

## Figures
No figure images are stored for this page. The paper has **20 figures**. The main results live in Tables 1–9, transcribed above in part: `## Results` gives Table 7's benchmark **averages** for all five model rows but not its per-benchmark ARC-C / HellaSwag / MMLU / TruthfulQA cells. Among the figures, **Figs 8–9** carry the fullest transcribable numbers — their termination-reason percentages are transcribed in the Figs 8–10 entry below (Fig 10's bars carry no value labels, so their heights can only be read off the axis) — but they are not the only figures carrying numbers: **Fig. 6** carries its meta-data counts and **Fig. 7** its count of four challenges, both transcribed in their entries below. The figures are:
- **Fig. 1** — the **CAMEL role-playing framework** schematic: Human Input (idea + role assignment) → Task Specifier → the AI User ↔ AI Assistant role-playing session, illustrated with the trading-bot example (Python Programmer + Stock Trader). Structural/schematic — the single most important figure for understanding the method.
- **Figs. 2, 4, 20** — **inception-prompt templates** (Fig. 2: AI Society task-specifier / assistant / user system prompts; Fig. 4: the Code-scenario prompts; Fig. 20: the ablated AI Society prompts). Text boxes; the content of Fig. 2 is described in `## Method`, the ablation of Fig. 20 in `## Results`; the prompts of Fig. 4 add a programming language and a domain.
- **Figs. 3, 5** — **data-generation prompts** (Fig. 3, AI Society: assistant-role, user-role, task-generation; Fig. 5, Code: language-generation, domain-generation, task-generation). Text boxes.
- **Fig. 6** — generated **meta-data** summary (50 assistant + 50 user roles for AI Society; 20 programming languages + 50 domains for Code).
- **Fig. 7** — worked **examples of the four challenges** (role flipping, assistant repeats instruction, flake replies, infinite conversation). Qualitative dialogue snippets.
- **Figs. 8–10** — distributions over the generated data. **Fig. 8** (two **donut charts**): conversation-termination reasons — *AI Society* is dominated by **Assistant Instruct 52.4%**, then End of Task Token 34.3%, User No Instruct 7.3%, Max Number of Msgs 5.9%; *Code* by **Token Limit 46.7%**, then End of Task Token 22.9%, User No Instruct 17.8%, Max Number of Msgs 8.1%, Assistant Instruct 4.5%. **Fig. 9** (two **donut charts**, an ablation on AI Society): *Prompt V2* (the original prompt without the "Solution" / "Next request" format) → End of Task Token 59.5%, User No Instruct 25.4%, Assistant Instruct 12.9%, Max Msgs 2.1%; *Prompt V1 + Task Planner* (the original prompt plus a step that splits the task into subtasks beforehand; not the AI user) → End of Task Token 56.7%, Assistant Instruct 26.9%, User No Instruct 11.5%, Max Msgs 5.0% — both ablations raise *End of Task Token* and cut *Assistant Instruct* relative to the original prompt. **Fig. 10** (a **bar chart**): flake-message counts rise from the original Prompt V1 (fewest) to Prompt V2 to Prompt V1 + Task Planner (most); the bars carry no value labels; read off the axis they are roughly 57,000, 68,000 and 105,000.
- **Figs. 11–14** — **information-cartography** maps (Nomic Atlas) of AI Society and Code instructions/tasks, illustrating topic diversity.
- **Figs. 15–16** — **embodied-agent** system prompt and an image-generation example.
- **Figs. 17–19** — the **critic agent**: its system prompt, the critic tree-search schematic, and a critic-in-the-loop worked example.

*(Attribution for all figures: Li et al. (2023), "CAMEL: Communicative Agents for 'Mind' Exploration of Large Language Model Society".)*

## Key innovation
Two intertwined ideas:
1. **Role-playing via inception prompting** — reducing autonomous multi-agent cooperation to *prompt design*. Two chat LLMs are turned into complementary cooperating agents purely by their system prompts (an instruction-giving AI user and a task-executing AI assistant), so that a human idea and a choice of roles suffice to drive a whole task-solving conversation. The concrete engineering — role-locking ("never flip roles"), a fixed response format, one-instruction-at-a-time, and the `<CAMEL_TASK_DONE>` end token — is meant to make unsupervised agent chat stay on task and end, against the observed role-flipping / flake / infinite-loop failure modes. It does not remove them: in the AI Society data 52.4% of the conversations ended because the assistant began to instruct the user, and 34.3% with the end-of-task token (Fig. 8).
2. **Role-playing as a scalable synthetic-data engine** — the same framework is used to collect two large conversational datasets (AI Society, Code) and two single-turn problem-solution datasets (Math, Science), which measurably improve a fine-tuned open model (LLaMA-7B); the conversations also let the authors *study* the behaviours and capabilities of a "society" of agents. The same method thus serves both as a task-solver and as a data generator.

## Lineage

**No parent**: The paper names only parts that it uses or joins.

**Source not named**

- The role-playing framework: presented as novel, no earlier multi-agent design is named as its source.
- Inception prompting: no source for the prompts or the technique.
- The instruction-following data structure of the messages: called 'typical', without a reference.
- Generating the Math and Science data by prompting GPT4: no source.

**Led to**

- [MetaGPT](src-metagpt-2023.md) (idea)

## Connections

- [src-alphago-2016](src-alphago-2016.md) (uses) AlphaGo: CAMEL cites AlphaGo for the tree-search idea it draws on when designing a critic that can choose among the agents’ proposals or give them feedback.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: CAMEL runs its agents on gpt-3.5-turbo, a later version of GPT-3, and uses prompts to guide them through tasks.
- [src-llama-2023](src-llama-2023.md) (uses) LLaMA: CAMEL fine-tunes LLaMA on progressively larger sets of examples generated with its framework to study what the model learns from those examples.
- [src-t5-2019](src-t5-2019.md) (uses) T5: The paper also tries its generated data on a model that is not based on LLaMA: FlanT5, a later version of T5, was trained further on the AI Society data and gained knowledge about AI Society tasks.
- [src-vicuna-2023](src-vicuna-2023.md) (compares-with) Vicuna: CAMEL-7B, the LLaMA model that the paper trained further, scored higher than Vicuna-7B on two tests of writing code; the authors call the margin big. The paper also adopted the prompt of Vicuna’s evaluation, and several of the example questions from which its own test questions were generated.
- [src-generative-agents-2023](src-generative-agents-2023.md) (contrasts-with) Generative agents: Both papers describe societies of agents. CAMEL’s agents work together to complete tasks, while the agents in Generative Agents simulate believable human behaviour.
- [src-cot-2022](src-cot-2022.md) (cites) Chain-of-thought prompting: CAMEL cites chain-of-thought as a prompting method designed to help language models reason. It separately describes zero-shot chain-of-thought, which asks a model to think step by step.
- [src-react-2022](src-react-2022.md) (cites) ReAct: CAMEL names ReAct as an example of prior prompting methods designed to help language models reason and make decisions.
- [src-memgpt-2023](src-memgpt-2023.md) (related) MemGPT: CAMEL ends an agent conversation when either agent reaches a limit on the amount of text. MemGPT manages an agent’s memory to support longer conversations within the model’s limited capacity for text.
- [instruction-tuning](../concepts/instruction-tuning.md) (related) Instruction tuning: CAMEL fine-tunes a language model on pairs of instructions and solutions generated with its framework, then tests the resulting model.
- [src-metagpt-2023](src-metagpt-2023.md) (led-to) MetaGPT: A later paper whose core contribution grew out of this one.
- [src-aris-2026](src-aris-2026.md) (later-work) ARIS: A later paper that sets itself beside this work.
- [src-autogen-2023](src-autogen-2023.md) (later-work) AutoGen: A later paper that sets itself beside this work.

## Common confusions
- **Role-playing (CAMEL) vs single-agent prompting (CoT/ReAct).** CoT and ReAct prompt *one* model, to reason step by step (CoT) or to alternate reasoning with actions (ReAct); CAMEL splits the work across *two* agents with fixed complementary roles that prompt each other. CAMEL's "inception prompting" is a **multi-agent** prompt design, not a chain-of-thought variant.
- **Agents that write vs agents that act.** In the main experiments the two agents only write messages to each other: they are "simulated in a sandbox without actually interacting with the real world or executing actions with external tools" (Appendix N). "Task executor" therefore means that the assistant writes the solution, for example code, not that it runs it. Tools appear only in the embodied-agent demonstration of that appendix (Figs. 15–16); the "embodied" agent shown there acts by running code that calls an image generator and has no robot body. The paper also observes that the agents sometimes lose the thread when they need information that they cannot reach, such as files or dates.
- **CAMEL's two uses of role-playing.** The framework is used both to **solve tasks** (the agent-evaluation experiments) and to **generate training data** (the AI Society and Code conversations; the Math and Science pairs were generated and solved by GPT-4). These are distinct applications of the same mechanism; the "CAMEL-7B" model is the *product of* the generated data, not the role-playing system itself.
- **CAMEL "AI Society" vs [Generative Agents](src-generative-agents-2023.md).** CAMEL's "AI Society" is a **dataset + role-generation scheme** for cooperative task-solving; Generative Agents' "society" is a **behavioural simulation** of believable human agents. Both study a "society of agents" but with different aims.
- **Task specifier vs critic.** The **task specifier** runs *once* at the start (idea → concrete task); the **critic** is an *optional in-loop* agent that filters/steers proposals during the conversation. They are different roles.
- **CAMEL vs CAMEL\*.** In the OpenLLM benchmark (Table 7), **CAMEL** = LLaMA fine-tuned on the role-play datasets only; **CAMEL\*** = additionally fine-tuned on ShareGPT and Alpaca. The two are not interchangeable.

## Glossary terms
- **Role-playing framework** — CAMEL's core: two agents assigned complementary roles (AI user, AI assistant) that converse to solve a task.
- **Inception prompting** — the technique of implanting roles, protocol, and termination rules in the prompts once at the start, after which the two agents prompt each other automatically.
- **Task specifier** — an agent that turns a vague human idea into a concrete, well-defined task before role-playing begins.
- **AI user / AI assistant** — the instruction-giving planner role and the instruction-following executor role, respectively.
- **Critic-in-the-loop** — an optional agent (AI or human) that selects among or gives feedback on proposals, enabling tree-search-like decision-making.
- **Role flipping** — a failure mode where the assistant starts instructing and the user starts following; the prompt line "Never flip roles! Never instruct me!" is meant to prevent it.
- **Flake reply** — a non-progressing response of the form "I will …"; the fixed `Solution:` format is meant to prevent it.
- **`<CAMEL_TASK_DONE>`** — the end-of-task token the user emits to terminate the conversation; meant to prevent endless thank-you/goodbye loops.
- **Communicative agents** — agents that solve tasks by communicating (here, in natural language); the paper notes this communication can occur in **competitive** or **cooperative** settings.
- **Cooperative AI** — systems designed to work together (with humans and other agents) toward common goals; CAMEL studies the cooperative setting.

## Quotes
- "we propose a novel cooperative agent framework named **role-playing** to automate cooperation between communicative agents. Specifically, our proposed approach involves using role-playing with **inception prompting** to autonomously guide the communicative agents toward task completion." (§1 Introduction)
- "Once the conversation phase commences, the AI assistant and AI user prompt each other automatically in a loop until termination. As such, we refer to our technique as **Inception Prompting**." (§3.2)
- "We introduce an end-of-task token, namely, `<CAMEL_TASK_DONE>` … Without doing so, the agents might fall into a chatting loop where they keep on saying 'thank you' to each other or 'goodbye' indefinitely." (§3.2)

## Open Questions
- CAMEL fixes the number of role-playing agents at **two**; the framework claims easy extension to $`>2`$ agents via message-passing graphs, but the experiments don't evaluate it — how well does autonomous cooperation scale to larger societies? (Later frameworks like [AutoGen](src-autogen-2023.md)/[MetaGPT](src-metagpt-2023.md) are the natural comparison.)
- The comparisons of solutions (Tables 1, 2, 8 and 9) rest on GPT-4-as-judge and, in Table 1, also on human preference votes, which the paper itself flags as possibly biased or unreliable — it notes **human evaluators in particular may prefer longer answers**. How much of CAMEL's win rate is solution *quality* vs *verbosity/structure*?
- The generated datasets are model-produced (`gpt-3.5-turbo`/GPT-4), and the paper warns that its data and its trained model may contain or produce false information. What is the ceiling of "self-generated instruction data → fine-tune → improvement" before it saturates or degrades?
- **Misuse risk (the first risk the paper names).** Autonomous role-playing agents can be turned to malicious ends: the paper's **Misalignment** dataset simulates malicious applications, a worked example (the "evil mind") has a hacker work with an AGI agent to "take control of the world", and the authors caution that existing LLMs, "not fully tuned to be harmless", can easily be exploited by malicious users. The `decline … physical/moral/legal` prompt chunk (see `## Method`) is a **mitigation, not a guarantee** — how robust is it, and how should autonomous multi-agent systems be safeguarded? (The paper also notes its study only "touches the tip of the iceberg", that thorough evaluation needs domain experts, and that competitive/adversarial multi-agent settings are left to future work.)

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-07-01 — **[ingest]** created as `draft` from `raw/papers/src-camel-2023.pdf`; identifiers verified (arXiv 2303.17760 v2, cs.AI, 2 Nov 2023; v1 Mar 2023; citation_key `li2023camel`; first author Guohao Li, KAUST; NeurIPS 2023, year 2023, no preprint-vs-venue divergence). Text-first figure convention (agent batch); Tables 1–9 + Figs 8–9 render-verified against the PDF images. Tier-1 light review 8/8.
- 2026-07-01 — **[Gate 1+2]** `draft → audit-passed` (audit-id `79403d7`; report `_meta/audit-reports/2026-07-01-2339-src-camel-2023.md`). Gate 1 = 7 blind fresh-spawn Opus theme-rounds R1–R7 → initial **0 Critical / 3 Major / ~11 Minor** (needs-fix); FIX-1 applied → residual **0C/0M** (the 3 Majors were framing/coverage — a false "figure-deferral loses no number" claim, a donut-vs-bar chart-type error, and the omitted 5th **Misalignment** dataset + the paper's own misuse-risk limitation [V-round confirmed]; **zero source numbers were wrong**). Gate 2 = genuine GPT-5 (`codex exec -m gpt-5.5`, smoke MODEL=GPT-5) → verified=172 / mismatch=0 / extraction-suspect=47 → **CLEAN**; the 47 extraction-suspects (15 math-glyph: calligraphic 𝒫/ℱ/𝒜/𝒰/ℐ/𝒮/ℳ + Eqs 1–4; 20 Table-2 + 12 Table-7 `pdftotext -layout` column displacements) were blind-adjudicated by 3 context-less Opus witnesses against the PDF renders (pp.4–5, 9–10, 67) → **all 47 resolved-in-favour, 0 confirmed-mismatch**. Zero source numbers altered.
- 2026-07-01 — **[Gate 3]** `audit-passed → ai-verified` (gate3-id `5e026b6`; report `_meta/audit-reports/2026-07-01-2352-src-camel-2023-gate3.md`). 3 blind fresh-spawn Opus lenses (teaching-accuracy / links-lineage / cross-page-coherence) → **0 Critical / 0 Major / 3 Minor**; FIX-4 applied (2 prose fixes: the standardised-patient analogy corrected — the critic may be a human, and its agenda-direction over-mapping removed; the TL;DR made the two-conversational / two-single-turn dataset split explicit). All 11 wikilinks resolve; `lineage: []` defensible; the Mem0 reciprocal backlink verified real; coherent with all 4 trusted siblings; no `## Knowledge Conflict`. Out-of-lane follow-up for the s2→main merge: the `instruction-tuning` concept page's stale draft-caveat despite its `ai-verified` status.
- 2026-07-04 — **[edit]** Item 5c (deferred hand-off, `/auto-run` "execute handoff_2026-07-04_022853.md" [translated from Chinese]): `## Lineage`'s "Led to" bullet and `## Open Questions`' first bullet both referred to AutoGen/MetaGPT as "registered in this vault's queue but not yet ingested" / "once ingested" — stale, since both are now `ai-verified` on `main` (AutoGen + MetaGPT, `last_updated: 2026-07-03`). Removed the stale parenthetical, added typed `[[wiki/sources/src-autogen-2023|AutoGen]]` and `[[wiki/sources/src-metagpt-2023|MetaGPT]]` wikilinks in `## Lineage`, and reworded the Open Questions aside to reflect their `ai-verified` status. No fact, number, or citation changed. `last_updated` bumped to 2026-07-04. Non-cosmetic edit to an `ai-verified` page → stale-reverify entry appended to `pending-verification-queue.md` per the editor-requeue duty (§6).

</details>

