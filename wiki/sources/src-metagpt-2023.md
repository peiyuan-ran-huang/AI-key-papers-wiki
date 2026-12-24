---
title: "MetaGPT: Meta programming for a multi-agent collaborative framework"
type: source
tags: [metagpt, agent, multi-agent, SOP, role-specialization, code-generation, software-engineering, executable-feedback, LLM, meta-programming]
created: 2026-07-03
last_updated: 2026-12-24
status: cross-verified
sources: [hong2024metagpt]
citation_key: hong2024metagpt
arxiv_id: "2308.00352"
year: 2024
category: agent
architecture_family: other
paradigm: other
key_innovation: "Encode human Standardized Operating Procedures (SOPs) into the prompts of a role-specialized multi-agent LLM system — an assembly line of five agents (Product Manager, Architect, Project Manager, Engineer, QA Engineer) that communicate through structured documents/diagrams over a shared publish–subscribe message pool, plus an executable-feedback loop that runs and debugs generated code during runtime — so as to curb the cascading hallucinations of naively chained LLMs and reach state-of-the-art code-generation on HumanEval and MBPP."
lineage: [li2023camel]
task: multi-agent-software-development
venue: "ICLR 2024 (Published as a conference paper at ICLR 2024; stamped on every page). arXiv preprint 2308.00352 (v1 1 Aug 2023; in-hand PDF v7, 1 Nov 2024, cs.AI). Open-source framework at github.com/geekan/MetaGPT."
audit_scope: facts-and-teaching
audited_on: 2026-07-03
audited_by: paper-audit-v0.8.0
cross_model_verified_by: codex(gpt-5.5)
cross_model_verified_on: 2026-07-03
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-07-03, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework (2024)

## TL;DR
MetaGPT is a **multi-agent framework** for LLM-based software development that encodes human **Standardized Operating Procedures (SOPs)** into the agents' prompts. It models a software company as an **assembly line** of five role-specialized agents — **Product Manager, Architect, Project Manager, Engineer, and QA Engineer** — who pass **structured intermediate outputs** (requirement documents, design diagrams, task lists, code, tests) to one another instead of chatting in free natural language, and who coordinate through a **shared publish–subscribe message pool**. An **executable-feedback** loop lets the Engineer run and debug its own code during runtime (up to 3 retries). The paper argues this discipline curbs the *cascading hallucinations* that plague naively chained LLMs, and reports **state-of-the-art** code generation — **85.9% Pass@1 on HumanEval and 87.7% Pass@1 on MBPP** — plus a **100% task completion rate** on a new, harder software benchmark (SoftwareDev). The framework is open-sourced at github.com/geekan/MetaGPT.

## 🎓 For the newcomer

- **Intuition.** If you ask a single chatbot to "build me an app", it often produces plausible-looking but broken code, and if you instead wire several chatbots together to "discuss" the task, small mistakes early on snowball into nonsense (the paper calls this *cascading hallucinations* — and mocks the failure mode with agents that greet each other "Hi, hello and how are you?" instead of working). MetaGPT's idea is to borrow how **real software companies** avoid this: a **standard operating procedure (SOP)**. Give each agent a **narrow job title** (product manager, architect, engineer, tester), make each one produce a **specific structured document** rather than chit-chat (a requirements doc, a design diagram, a task list, code, unit tests), and pass those documents down an **assembly line** in a fixed order. Because every handover is a well-formatted artifact instead of loose conversation, there is far less room for ambiguity and drift. One extra trick: after the Engineer writes code, it actually **runs the code**, reads the error messages, and fixes itself before moving on (**executable feedback**).
- **Prerequisites.** [Large language models](../concepts/language-model.md) and chat LLMs (MetaGPT's agents are driven by GPT-4); [prompting](../concepts/prompting.md) and [in-context learning](../concepts/in-context-learning.md) (the whole system is steered by role/profile prompts, not by retraining); the idea of an **LLM agent** that can take actions (here: use tools, write files, execute code) — MetaGPT's per-agent behaviour follows the reasoning-and-acting loop of [ReAct](src-react-2022.md); and, for context, the **multi-agent LLM** line it belongs to, e.g. [CAMEL](src-camel-2023.md) and [Generative Agents](src-generative-agents-2023.md). The benchmarks it uses — HumanEval and MBPP — are standard *code-generation* test sets (does the generated function pass hidden unit tests?).
- **Analogy (this is an analogy, not an identity).** Think of how a well-run **epidemiology study** avoids analytical chaos. Instead of one person improvising, the team agrees a **statistical analysis plan (SAP)** and standardized instruments (case report forms, a codebook) *up front*; then the data manager, the analyst, and the senior author each produce a **standardized intermediate deliverable** that the next person hands off to, and those structured, pre-agreed handovers cut down the "researcher degrees of freedom" and miscommunication that a free-for-all would invite. MetaGPT's SOP-driven assembly line is that discipline applied to LLM agents: fixed roles, fixed structured outputs, fixed order. Its **executable-feedback** loop is the counterpart of **running your sanity checks and re-running the analysis until the derived variables pass validation** before you report anything. (Both are analogies for the *workflow discipline*, not a claim that MetaGPT implements a statistical study or that agents are people.)
- **Why it mattered.** MetaGPT (arXiv Aug 2023, ICLR 2024) was one of the influential demonstrations that **structure — not just more agents or more chatter — is what makes LLM multi-agent systems reliable** on a hard, end-to-end task (building a whole small program). By reframing multi-agent collaboration as **role specialization + structured communication + an SOP workflow**, and by adding a runtime **code-execution feedback** loop, it pushed code-generation benchmarks to a new state-of-the-art and became one of the most widely used open-source agent frameworks. It sits alongside contemporaneous 2023 frameworks (AutoGen, CAMEL, ChatDev) in the multi-agent-LLM research line, and is frequently cited as the exemplar of the "simulated software company" pattern.

## Background
Autonomous agents built on LLMs promised to replicate human workflows, but the paper argues that existing LLM multi-agent systems "tend to oversimplify the complexities" and struggle to achieve coherent, accurate problem-solving — because naively chaining LLMs produces **logic inconsistencies due to cascading hallucinations**. Prior role-play / multi-agent frameworks communicate in **unconstrained natural language**, which the paper likens to the *telephone game* ("Chinese whispers"): after several rounds, the original information is distorted.

The paper's remedy is drawn from human organizational practice. Across domains, people rely on **Standardized Operating Procedures (SOPs)** — well-documented, role-defined procedures with standards for intermediate outputs — that support task decomposition and coordination (e.g., a Product Manager writing a Product Requirements Document to a standardized structure). MetaGPT injects such SOPs into an LLM multi-agent system.

The **Related Work** situates MetaGPT against (1) **automatic programming**, a line reaching back to Waldinger & Lee's 1969 "PROW" and now dominated by LLM-based agents (ReAct, Reflexion) and tool-use methods (Toolformer, ToolLLM); and (2) **LLM-based multi-agent frameworks** that integrate discussion among agents (multi-agent debate, Stable-Alignment) or study social phenomena (Generative Agents' "town" of 25 agents; the Natural Language-Based Society of Mind). The work most closely aligned is **CAMEL** (Li et al., 2023) — a role-play framework of communicating agents — and **ChatDev** (Qian et al., 2023), which uses multiple agents for software development; MetaGPT's claim is that these prior systems "have not fully tapped into effective workflows with structured output formats." The paper also frames itself in the tradition of **meta-programming** ("programming to program"), distinct from meta-learning ("learning to learn"), invoking Schmidhuber's self-referential systems and earlier code models (CodeBERT, CodeLlama, WizardCoder).

## Method

MetaGPT is a meta-programming framework for LLM-based multi-agent systems with three pillars: **agents in SOPs** (role specialization + workflow), a **communication protocol** (structured interfaces + a publish–subscribe message pool), and **executable feedback** (runtime self-correction).

**Agents in Standard Operating Procedures.**
- **Specialization of roles.** MetaGPT defines **five roles**: **Product Manager, Architect, Project Manager, Engineer, and QA Engineer**. Each agent's **profile** specifies its name, profile, goal, and constraints, plus role-specific context and skills (e.g., a Product Manager can use web-search tools; an Engineer can execute code). All agents follow the **ReAct-style** behaviour of Yao et al. (2022), and each **monitors the environment** — the shared message pool — for observations that trigger or assist its actions.
- **Workflow across agents.** Following an SOP, agents work in a **sequential (assembly-line) manner**: upon receiving user requirements, the **Product Manager** produces a **PRD** with User Stories and a Requirement Pool; the **Architect** translates it into system-design components (**File Lists, Data Structures, Interface Definitions**, plus a **sequence flow diagram**); the **Project Manager** distributes tasks; **Engineers** implement the designated classes and functions; the **QA Engineer** writes test cases to enforce code quality; and MetaGPT emits the final software solution.

**Communication protocol.**
- **Structured communication interfaces.** Instead of free dialogue, each role has a **schema and format** for its outputs. Agents "communicate through documents and diagrams (structured outputs) rather than dialogue" — the documents carry all necessary information, "preventing irrelevant or missing content" and cutting the ambiguity that unconstrained natural language introduces.
- **Publish–subscribe (shared message pool) mechanism.** All agents **publish** their structured messages into a **global shared message pool** and can **retrieve** any message from it directly, rather than passing information one-to-one (which complicates the communication topology). To avoid **information overload**, agents **subscribe** based on their role profiles, extracting only role-relevant information; an agent activates its action only once all its **prerequisite dependencies** are received (e.g., the Architect subscribes to the Product Manager's PRD).

**Iterative programming with executable feedback.** Because early implementations "overlooked certain errors during the review process, due to LLM hallucinations", MetaGPT adds a runtime self-correction loop: after generating initial code, the **Engineer** writes and executes **unit test cases**, receives the results, and — if unsatisfactory — **debugs** the code using its own historical execution/debugging memory before resuming. This iterative testing "continues until the test is passed or a maximum of **3 retries** is reached."

**Evaluation metrics.** For HumanEval and MBPP the paper uses the unbiased **Pass@k** of Chen et al. (2021a):

```math
\text{Pass@}k = \mathbb{E}_{\text{Problems}}\left[\,1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\,\right]
```

where, per problem, $`n`$ generated samples contain $`c`$ correct ones. For its own **SoftwareDev** benchmark the paper defines task-oriented metrics: **(A) Executability** (1 = failure/non-functional, 2 = runnable but imperfect, 3 = nearly perfect, 4 = flawless); **(B) Cost** (running time, token usage, expenses); **(C) Code Statistics** (code files, lines of code per file, total lines); **(D) Productivity** (= token usage ÷ lines of code — the lower, the better); and **(E) Human Revision Cost** (number of manual code corrections; each typically ≤ 3 lines).

## Results

**Setup.** Two public benchmarks — **HumanEval** (164 handwritten programming tasks) and **MBPP** (427 Python tasks) — plus a self-generated benchmark, **SoftwareDev** (**70** representative software-development tasks; **7** randomly selected for the head-to-head comparisons; **11** detailed in Table 8). MetaGPT collaborates with **GPT-4** as the backend.

**Main code-generation result (Figure 4).** MetaGPT achieves a new **state-of-the-art (SoTA)** with **85.9% Pass@1 on HumanEval and 87.7% Pass@1 on MBPP** — outperforming all preceding approaches shown, including GPT-4 (67.0 on HumanEval), Codex+CodeT (65.8 / 67.7), and PaLM Coder, CodeGeeX, CodeGen, Incoder, and AlphaCode. Without the executable-feedback mechanism, MetaGPT scores **81.7% / 82.3%**. The paper also reports a **100% task completion rate** in its experiments.

**SoftwareDev head-to-head (Table 1).** On the challenging SoftwareDev dataset, MetaGPT outperforms **ChatDev** on nearly all metrics (columns: ChatDev / MetaGPT w/o Feedback / MetaGPT):

| Statistical Index | ChatDev | MetaGPT w/o Feedback | MetaGPT |
|---|---|---|---|
| (A) Executability | 2.25 | 3.67 | **3.75** |
| (B) Cost#1: Running Times (s) | 762 | **503** | 541 |
| (B) Cost#2: Token Usage | **19,292** | 24,613 | 31,255 |
| (C) Code Statistic#1: Code Files | 1.9 | 4.6 | **5.1** |
| (C) Code Statistic#2: Lines of Code per File | 40.8 | 42.3 | **49.3** |
| (C) Code Statistic#3: Total Code Lines | 77.5 | 194.6 | **251.4** |
| (D) Productivity | 248.9 | 126.5 | **124.3** |
| (E) Human Revision Cost | 2.5 | 2.25 | **0.83** |

MetaGPT's executability (3.75) is "very close to 4 (flawless)". Although MetaGPT uses more tokens than ChatDev (24,613 or 31,255 vs 19,292), it needs only **126.5 / 124.3 tokens per line of code** versus ChatDev's **248.9** (i.e., higher productivity). (Bold marks the best value per row.)

**Capabilities (Table 2).** MetaGPT supports the full set of tabulated software-engineering capabilities — PRD generation, technical design generation, API-interface generation, code generation, precompilation execution, role-based task management, and code review — a broader set than AutoGPT, LangChain, AgentVerse, or ChatDev.

**Ablations.**
- **Roles (Table 3).** Adding roles beyond a lone Engineer consistently improves results: from **1 role-agent → executability 1.0** (with 10 human revisions) up to **4 role-agents → executability 4.0** (with 2.5 revisions), at a modest expense increase (≈ \$0.915 → \$1.385 per run). "When we exclude certain roles, unworkable codes are generated."
- **Executable feedback (Figure 4, Table 1).** Adding executable feedback improves **Pass@1 by +4.2% on HumanEval and +5.4% on MBPP** (81.7 → 85.9 and 82.3 → 87.7), raises SoftwareDev feasibility (executability **3.67 → 3.75**), and cuts human-revision cost (**2.25 → 0.83**).

**Additional results (Appendix C).** On a larger SoftwareDev slice, MetaGPT averages an executability score of **3.9**, versus **ChatDev's 2.1** and **1.0** for AutoGPT / LangChain / AgentVerse (which "[fail] to generate executable code") (Table 4). Backend comparison (Table 5) shows GPT-4 yields the best executability among tested LLMs (GPT-4 > GPT-3.5 > Deepseek Coder 33B). Detailed and high-level instruction prompts both work, with detailed prompts giving slightly better software (Table 6). GPT-4 is markedly more sensitive to prompt/parser/post-processing settings than GPT-3.5-Turbo on HumanEval (Table 7).

## Figures
Figures are handled **text-first** (consistent with the multi-agent `agent`-batch precedent — see [CAMEL](src-camel-2023.md) / [MemGPT](src-memgpt-2023.md); no figure-extraction manifest is attached). *(Docling extraction was attempted and failed with a native `std::bad_alloc` on the image-heavy pages 19/28/29 — the known image-heavy failure mode; the figures below are described from the visual PDF renders and the paper's verbatim captions instead.)* The paper has **12 figures**. The only figure carrying transcribable numbers is **Figure 4** (the Pass@1 bar chart), whose values are transcribed in `## Results` above.

- **Fig. 1** — *The software development SOPs between MetaGPT and real-world human teams.* A side-by-side schematic mapping a human team's "Human Developing SOP" (Planning → Requirement Analysis → Architectural Design → System Design → Coding → Testing → Acceptance Check) onto MetaGPT's five role-agents along a "Meta Programming" axis (Define → Design → Plan&Code → Test), illustrated with a one-line "Flappy Bird game" request handed off to a satisfied "boss". The single best figure for the SOP-mapping idea.
- **Fig. 2** — *The communication protocol (left) and iterative programming with executable feedback (right).* **Left**: a **Shared Message Pool** in which agents publish structured messages (fields such as `content`, `cause_by`, `sent_from`, `send_to`) and **subscribe** by role; a Tools row (web-search / debugging / diagram tools). **Right**: an **Agent Profile** (Name "Alex", Profile "Engineer", Goal, Constraint "PEP8 …") and the **Iterative Programming** loop — write code → Execution (✓/✗) → Debug → Executable Feedback — with Memory / Memory Retrieval and a History Message store (PRD, System Design, Code).
- **Fig. 3** — *A diagram showing the software development process in MetaGPT, emphasizing its significant dependence on SOPs.* A full worked trace of a "2048 sliding tile number puzzle game" flowing through Product Manager (Action: WritePRD — goals, user stories, competitive analysis + quadrant chart, requirement pool), Architect (WriteDesign — program-call-flow / class diagrams, file list), Project Manager (WriteTasks — task list, logic analysis), Engineer (WriteCode — `game.py`), and QA Engineer (WriteCodeReview), with "Anything Unclear?" handoffs; the detailed demonstration is Appendix B.
- **Fig. 4** — *Pass rates on the MBPP and HumanEval with a single attempt.* Grouped bar chart of Pass@1 across baselines up to MetaGPT (HumanEval 85.9 / MBPP 87.7; w/o Feedback 81.7 / 82.3). **Numbers transcribed in `## Results`.**
- **Fig. 5** — *Demo softwares developed by MetaGPT.* A montage of screenshots of diverse generated applications (mini-games, data-analysis and image-processing tools, dashboards) — qualitative capability showcase, no numbers.
- **Figs. 6–12** (appendices) — qualitative illustrations: **Fig. 6** the **AgentStore** platform UI (Appendix A.2, multi-agent economies); **Figs. 7–10** the step-by-step artifacts of the Appendix-B worked example that builds a Python GUI "**Drawing App**" from a one-line request — the product manager's **quadrant chart** (Fig. 7), the architect's **data-structure / interface** diagram (Fig. 8) and **program call flow** (Fig. 9), and the finished **Drawing App** (Fig. 10); **Figs. 11–12** the architect's **system interface design** and **program call flow** for a larger "recommendation engine development" example (Appendix C). None carry transcribable numeric results.

*(Attribution for all figures: Hong et al. (2024), "MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework".)*

## Key innovation
The idea MetaGPT is remembered for is **encoding human SOPs into an LLM multi-agent system** — turning "more agents" into a *disciplined organization*:
1. **Role specialization + assembly-line workflow.** Five agents with distinct profiles (Product Manager, Architect, Project Manager, Engineer, QA Engineer) decompose software development into an ordered pipeline, each producing a standardized intermediate deliverable — the multi-agent counterpart of an org chart with defined responsibilities.
2. **Structured communication over a shared message pool.** Agents exchange **documents and diagrams** (schemas per role) rather than free dialogue, via a **publish–subscribe** pool with role-based subscription — reducing the ambiguity, information loss, and topology blow-up of one-to-one natural-language chat, and directly attacking *cascading hallucinations*.
3. **Executable feedback.** A runtime self-correction loop in which the Engineer runs and debugs its own code against unit tests (≤ 3 retries) — the component that yields the +4.2% / +5.4% Pass@1 gains and pushes SoftwareDev executability toward flawless.

## Lineage

**Grew out of**

- [CAMEL](src-camel-2023.md) (`li2023camel`; idea). For: MetaGPT, a meta-programming framework for multi-agent collaboration based on LLMs. Kept: language-model agents that play different roles and communicate with each other to write programs. Changed: the agents follow standard operating procedures and hand over structured documents, through a shared message pool, instead of free dialogue one to one. “The research most closely aligned with our work by Li et al. (2023) proposes a straightforward role-play framework for programming that involves communication between agents playing different roles.” (PDF p. 3)

**Line of research**

- Standard operating procedures from human teamwork and software development (the idea on which the framework is designed): Belbin 2012, Agile Manifesto 2001, DeMarco & Lister 2013; a second passage adds Wooldridge & Jennings 1998.

**Source not named**

- Executable feedback mechanism: only earlier non-executable review is named, no source.
- Message sharing (shared message pool with subscription): no source given.

## Connections

- [src-camel-2023](src-camel-2023.md) (builds-on) CAMEL: MetaGPT calls CAMEL, in which agents with different roles talk to each other to write programs, the research closest to its own. It keeps such roles, but requires its agents to hand over structured outputs such as requirements documents and flowcharts.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: MetaGPT tested GPT-3.5 as the language model behind its agents.
- [src-react-2022](src-react-2022.md) (uses) ReAct: Each agent of MetaGPT works in the manner of ReAct, in which a language model writes down reasoning and actions in turn. In MetaGPT several agents with defined roles, such as product manager and engineer, work this way.
- [src-bert-2018](src-bert-2018.md) (compares-with) BERT: The paper counts CodeBERT, a version of BERT for program code, among earlier efforts at programs that write programs. It sets MetaGPT apart from them by its organized group of specialized agents.
- [src-generative-agents-2023](src-generative-agents-2023.md) (compares-with) Generative agents: MetaGPT likens its simulated software company to the simulated town of Generative Agents. It counts that work among the frameworks whose agents communicate in unconstrained natural language, while its own agents communicate in a structured form.
- [src-llama-2023](src-llama-2023.md) (compares-with) LLaMA: The paper counts CodeLlama, a version of LLaMA for program code, among recent projects on programs that write programs. It sets MetaGPT apart from them by its organized group of specialized agents.
- [src-reflexion-2023](src-reflexion-2023.md) (compares-with) Reflexion: MetaGPT groups Reflexion with earlier work on code review and self-reflection without running code. MetaGPT's engineer writes and runs tests and receives the results.
- [src-cot-2022](src-cot-2022.md) (cites) Chain-of-thought prompting: MetaGPT uses chain-of-thought as a comparison: other agent systems could take in written working procedures to improve their performance, much as chains of thought are injected into language models.
- [src-toolformer-2023](src-toolformer-2023.md) (cites) Toolformer: MetaGPT names Toolformer as an example of a language model that learns to use external tools. In MetaGPT itself tools belong to the roles: the product manager can search the web and the engineer can run code.
- [src-aris-2026](src-aris-2026.md) (later-work) ARIS: A later paper that sets itself beside this work.
- [src-autogen-2023](src-autogen-2023.md) (later-work) AutoGen: A later paper that sets itself beside this work.
- [src-clinical-agent-benchmark-2026](src-clinical-agent-benchmark-2026.md) (later-work) Benchmark of agent systems for clinical decisions: A later paper that mentions this work.
- [src-hetmedagent-2026](src-hetmedagent-2026.md) (later-work) HetMedAgent: A later paper that sets itself beside this work.

## Common confusions
- **Multi-agent structure (MetaGPT) vs single-agent prompting (CoT/ReAct).** CoT and ReAct improve *one* agent's reasoning/acting; MetaGPT is an *organization* of five role-agents with an SOP workflow. MetaGPT *uses* ReAct-style behaviour inside each agent — it is not a CoT/ReAct variant.
- **"MetaGPT" the framework vs the GPT-4 backend.** MetaGPT does **not** train a model. It is a prompting/orchestration framework wrapping a **frozen** LLM (GPT-4 in the main experiments); the results are the framework's, not a new model's.
- **Meta-programming vs meta-learning.** The paper's "meta-programming" means *"programming to program"* (agents that automate the software-writing process). It is explicitly distinguished from *meta-learning* / "learning to learn".
- **MetaGPT vs ChatDev (and CAMEL).** All are 2023 multi-agent software/role-play systems. MetaGPT's differentiators are **structured (document/diagram) communication** and an **executable-feedback** loop; ChatDev and CAMEL rely more on natural-language dialogue between agents. (In this paper "Li et al., 2023" = CAMEL; "Qian et al., 2023" = ChatDev.)
- **Executable feedback vs self-reflection (Reflexion).** Executable feedback debugs against *real test execution and error traces*; verbal self-reflection (Reflexion) critiques without necessarily running the code. The paper positions executable feedback as the more reliable of the two for code.
- **The three SoftwareDev sizes.** SoftwareDev has **70** tasks total; **7** are used in the main head-to-head comparison (Table 1), and **11** are detailed in Table 8 — these are not contradictory, just different reporting scopes.

## Glossary terms
- **Standardized Operating Procedure (SOP)** — a documented, role-defined procedure with standards for intermediate outputs; MetaGPT encodes SOPs into agent prompts to structure collaboration.
- **Meta-programming** — here, "programming to program": automating the software-writing process with a group of specialized LLM agents (distinct from meta-learning).
- **Role specialization** — assigning each agent a narrow job (Product Manager, Architect, Project Manager, Engineer, QA Engineer) with its own profile, goal, constraints, and tools.
- **Structured communication interface** — a per-role schema/format so agents exchange documents and diagrams rather than free-form dialogue.
- **Shared message pool** — a global store where agents publish structured messages that any agent can retrieve directly (avoiding one-to-one message passing).
- **Publish–subscribe (subscription) mechanism** — agents publish to the pool and subscribe only to role-relevant messages, activating once their prerequisite dependencies arrive; mitigates information overload.
- **Executable feedback** — a runtime loop in which the Engineer runs and debugs its own generated code against unit tests (≤ 3 retries) before proceeding.
- **SoftwareDev** — the paper's self-generated benchmark of 70 software-development tasks, evaluated by executability, cost, code statistics, productivity, and human-revision cost.
- **Executability (1–4)** — MetaGPT's SoftwareDev metric: 1 = non-functional, 2 = runnable but imperfect, 3 = nearly perfect, 4 = flawless.
- **Productivity** — token usage ÷ total lines of code (lower is better).
- **Cascading hallucinations** — the compounding of small LLM errors when agents are naively chained; the failure mode MetaGPT's structure targets.

## Quotes
- "Here we introduce MetaGPT, an innovative meta-programming framework incorporating efficient human workflows into LLM-based multi-agent collaborations. MetaGPT encodes Standardized Operating Procedures (SOPs) into prompt sequences for more streamlined workflows …" (Abstract)
- "Notably, in code generation benchmarks, MetaGPT achieves a new state-of-the-art (SoTA) with 85.9% and 87.7% in Pass@1." (§1 Introduction)
- "Unlike ChatDev …, agents in MetaGPT communicate through documents and diagrams (structured outputs) rather than dialogue. These documents contain all necessary information, preventing irrelevant or missing content." (§3.2)
- "This iterative testing process continues until the test is passed or a maximum of 3 retries is reached." (§3.3)

## Open Questions
- **How much of the gain is the SOP vs the executable feedback?** The two are introduced together; Table 1 / Figure 4 show executable feedback alone adds +4.2% / +5.4% Pass@1, but the marginal contribution of *each* SOP element (role specialization vs structured communication vs the workflow) is only partly ablated (roles in Table 3). Which structural ingredient matters most?
- **Does it generalize beyond the five-role software SOP?** MetaGPT hard-codes a software-company SOP and five roles. The paper's own limitation notes it "cannot fully cater to specific scenarios, such as UI and front-end" (no such agents / multimodal tools yet). How well does the SOP recipe transfer to non-software domains or to tasks without a clean, standardized human workflow?
- **Human-control / interruptibility.** The paper flags that a key user-side limitation is the difficulty of **interrupting** a running agent or setting **checkpoints** — an open usability/safety gap for autonomous multi-agent execution.
- **Self-improvement is only an outlook.** Appendix A describes a *self-referential* mechanism that lets agents revise their own constraint prompts from past-project feedback, but it is an early experiment that "only modif[ies] constraints in the specialization of roles" (not the communication protocol), and each project is otherwise run independently. How far can a "software team that learns across projects" be pushed?
- **Ethics.** The paper raises **unemployment / skill-obsolescence**, transparency/accountability, and privacy as concerns of natural-language programming — open governance questions for widely deployed autonomous coding agents.
