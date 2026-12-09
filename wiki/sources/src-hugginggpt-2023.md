---
title: "HuggingGPT: Solving AI tasks with ChatGPT and its friends in Hugging Face"
type: source
tags: [HuggingGPT, LLM, agent, tool-use, task-planning, model-selection, multimodal, orchestration, in-context-learning, NLP]
created: 2026-07-01
last_updated: 2026-11-01
status: cross-verified
sources: [shen2023hugginggpt]
citation_key: shen2023hugginggpt
arxiv_id: "2303.17580"
year: 2023
category: agent
architecture_family: other
paradigm: other
key_innovation: "An LLM-powered agent that uses a frozen LLM (ChatGPT) as a central controller/'brain' to orchestrate the many expert models on the Hugging Face hub, with natural-language model descriptions as the interface: given a user request the LLM runs a four-stage pipeline — task planning (parse the request into a JSON list of interdependent subtasks), model selection (in-context single-choice pick of a Hugging Face model per subtask, filtered by task type and ranked by downloads), task execution (run the models on hybrid local/cloud endpoints, resolving <resource>-task_id dependencies), and response generation (summarize all results in natural language) — solving multimodal (language/vision/speech) tasks by coordinating existing models with no new training."
lineage: []
task: multimodal-task-orchestration
venue: "NeurIPS 2023; arXiv:2303.17580 (v4, 3 Dec 2023; cs.CL)"
audit_scope: facts-and-teaching
audited_on: 2026-11-01
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-01
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it was edited, or had a problem recorded, after it passed, and until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# HuggingGPT: Solving AI Tasks with ChatGPT and its Friends in Hugging Face (2023)

## TL;DR
**HuggingGPT** uses a frozen large language model (the paper's example controller is **ChatGPT**; its experiments run three OpenAI GPT models, `gpt-3.5-turbo`, `text-davinci-003` and `gpt-4`, via the OpenAI API, §4.1) as a **central controller** that coordinates numerous specialist "expert models" hosted on the **Hugging Face** hub to solve complex, multimodal AI tasks. The key idea is **"language as a generic interface"**: every expert model comes with a natural-language description, so the LLM can read those descriptions and decide which models to call. Given a user request, HuggingGPT runs a **four-stage pipeline**: **(1) Task planning** — the LLM parses the request into a structured JSON list of subtasks with dependencies and execution order (`{"task", "id", "dep", "args"}`); **(2) Model selection** — for each subtask the LLM picks one Hugging Face model as a single-choice in-context problem (candidates filtered by task type and ranked by download count, top-K passed in the prompt); **(3) Task execution** — the selected models run on **hybrid endpoints** (local + cloud), with a `<resource>-task_id` symbol wiring one task's output into another's input; **(4) Response generation** — the LLM integrates all model outputs into a friendly natural-language summary. Nothing is trained — the whole system is prompting over a frozen LLM plus off-the-shelf models. The paper's headline *quantitative* evidence is on **task planning** (treated as the proxy for "the capability of LLMs as a controller"): across single/sequential/graph task categories, **GPT-3.5 markedly outperforms open-source LLMs (Alpaca-7b, Vicuna-7b)**, and on a human-annotated set **GPT-4 outperforms GPT-3.5** but, in the paper's words, "there still remains a substantial gap when compared with human annotations". *External context, not claimed in this 2023 paper:* HuggingGPT (released as the **JARVIS** project) went on to be widely regarded as an influential early demonstration of the **"LLM-as-controller / agent"** paradigm.

## 🎓 For the newcomer

- **Intuition** — A single AI model is a specialist: one does object detection, another transcribes speech, another generates images. A large language model like ChatGPT is a generalist at *language* but can't see or hear. HuggingGPT's idea is to make the LLM a **project manager** rather than a doer: you give it a messy request ("describe this picture out loud, and count the objects"), and it **breaks the job into steps, hires the right specialist model for each step from a big public catalogue (Hugging Face), runs them in the right order, passes each result to the next step, and finally writes up the answer for you** — all by reading and writing natural language, and without training anything new. The clever part is that the LLM picks tools mainly by reading their **written descriptions** (the candidate list for each step is first narrowed by task type and download popularity), so you can plug in new expert models just by adding their description to the catalogue.
- **Prerequisites** — [language model](../concepts/language-model.md) (predicts the next token) and [prompting](../concepts/prompting.md) / [in-context learning](../concepts/in-context-learning.md) (steering a *frozen* LLM by what you put in its prompt, no weight updates); [few-shot](../concepts/few-shot.md) demonstrations (the task-planning prompt includes worked examples); [GPT-3](src-gpt-3-2020.md) (the paper cites it among its LLM references and for in-context learning; *the page's own reading* is that this in-context ability is what makes the controller possible). The idea of an LLM calling *external* tools/models is the **tool-use** line ([Toolformer](src-toolformer-2023.md), cited as the "pioneering work to introduce external API tags"; now `cross-verified` in this vault). "Expert models" here are ordinary task-specific ML models (object detectors, captioners, text-to-speech, etc.) hosted on the Hugging Face model hub.
- **Analogy** *(analogies — they illuminate, they are not identities)* —
  - **HuggingGPT ↔ a senior analyst orchestrating a toolbox of validated procedures.** In health-data work, a complex question ("characterise this cohort, model survival, and summarise the drivers") is decomposed by an experienced analyst into sub-analyses, each routed to the *right* procedure (a Cox model here, an NLP phenotype extractor there), run in dependency order (you can't model survival before you've built the cohort), and then written up. HuggingGPT does the embodied-in-an-LLM version: the "task planning" stage is the analysis-plan decomposition, "model selection" is choosing the right tool from a **registry of tools with documented purposes** (the Hugging Face model descriptions ↔ a data-dictionary / method-catalogue), and the `<resource>-task_id` dependency wiring is exactly a **pipeline DAG** (like a `targets`/`drake` R pipeline or a Snakemake/Nextflow workflow, where each step's output feeds the next). *(Disanalogy to flag: a `targets` pipeline is a **deterministic** dependency graph the human author fixes; HuggingGPT's plan is generated on the fly by a **prompted, fallible LLM** that can hallucinate a wrong plan, pick an unsuitable model, or produce malformed JSON — these three examples are the page's; the paper's §5 states the related limitations more generally: it "cannot ensure that the generated plan will always be feasible and optimal" (limitation 1), and the LLM "possibly fails to conform to instructions or give incorrect answers during the prediction, leading to exceptions in the program workflow" (limitation 4, instability). A statistical procedure carries formal guarantees; a Hugging Face model does not.)*
  - **"Language as a generic interface" ↔ a shared metadata standard that lets heterogeneous tools interoperate.** Because every expert model is described in the *same* natural-language form, the controller can mix vision, speech, and language models without bespoke glue — much as a common variable-metadata standard (e.g., a CDISC/OMOP-style schema) lets tools built by different teams be composed. *(Framing analogy: the "standard" here is just free-text descriptions read by an LLM, not a formally specified schema.)*
- **Why it mattered** — *Within this paper:* it showed a **frozen LLM plus a public model hub** could autonomously plan, route, execute, and summarise **multimodal** tasks (language, vision, speech) that no single model could do — and it turned the question of how capable an LLM is as a controller into a **measurable task-planning benchmark**. The paper releases its code as **Microsoft's JARVIS** project (`github.com/microsoft/JARVIS`, printed on the paper's first page). *External context, not claimed in this 2023 paper:* HuggingGPT went on to be widely regarded as an influential early example of the **LLM-as-controller / autonomous-agent** paradigm that this vault's `agent` batch collects (alongside the tool-use line [Toolformer](src-toolformer-2023.md) and reasoning-agent lines).

## Background

By early 2023, LLMs ([GPT-3](src-gpt-3-2020.md), GPT-4, PaLM, LLaMA) were strong at language but had three gaps the paper highlights: (1) as **text-in/text-out** models they cannot natively process vision or speech; (2) in real-world scenarios "some complex tasks are usually composed of multiple sub-tasks", needing several models to cooperate — beyond a single LLM; (3) "for some challenging tasks", LLMs do well in zero-shot or few-shot settings "but they are still weaker than some experts (e.g., fine-tuned models)". The paper's thesis: to handle complicated AI tasks, an LLM should **coordinate external expert models**, using **language as the interface** — each model is summarised in words, those descriptions go into the prompt, and the LLM plans/schedules/composes the models like a "brain."

The paper situates itself against two contemporary branches (§2 Related Works): **unified multimodal models** (Flamingo, BLIP-2, Kosmos-1) that bake perception into one model, and the **tool/model-augmented LLM** line — [Toolformer](src-toolformer-2023.md) ("pioneering work to introduce external API tags"), Visual ChatGPT, ViperGPT, Visual Programming. HuggingGPT differs by (i) using the LLM as a **controller routing to a whole hub of experts**, (ii) covering **any modality/domain** via LLM-orchestrated cooperation, and (iii) assigning tasks to models **based on their descriptions**: "By providing only the model descriptions", it can integrate new expert models "without altering any structure or prompt settings".

## Method

HuggingGPT is a **collaborative system** = one frozen **LLM controller** + many **expert models** from ML communities (Hugging Face). Its workflow has **four stages** (Figure 2). The full prompt design is given in the paper's Table 1 (with injectable slots like `{{ Demonstrations }}`, `{{ Candidate Models }}` filled before the LLM call).

**Stage 1 — Task planning (§3.1).** The LLM parses the user request into a list of structured subtasks. Two techniques:
- **Specification-based instruction** — tasks follow a strict JSON template with four slots: `"task"` (task name), `"id"` (unique identifier), `"dep"` (ids of prerequisite tasks whose outputs this task needs), `"args"` (arguments — `text` / `image` / `audio` / `video`). The tag `<resource>-task_id` refers to a resource produced by the dependency task with that id. Tasks must be chosen from an available task list.
- **Demonstration-based parsing** — the prompt includes several worked `(request → parsed task list)` demonstrations so the LLM learns the dependency/ordering conventions; chat logs can be appended for multi-turn dialogue.

**Stage 2 — Model selection (§3.2).** For each parsed task, the LLM picks the most suitable Hugging Face model as a **single-choice in-context problem**: candidate models (each shown as `{"model_id", "metadata", "description"}`) are placed in the prompt and the LLM outputs `{"id", "reason"}`. Because all relevant models can't fit in the context window, HuggingGPT first **filters candidates by task type**, then **ranks them by number of downloads** (as a popularity/quality proxy) and keeps the **top-K** as candidates.

**Stage 3 — Task execution (§3.3).** Selected models are run (inference), and results returned to the LLM. **Resource dependency** is handled by the `<resource>-task_id` symbol: at planning time a dependent task's arg is set to `<resource>-task_id`; at execution time HuggingGPT dynamically substitutes the actual output of the prerequisite task. Tasks with no unmet dependencies run **in parallel**. Models run on **hybrid endpoints** — a **local** inference endpoint (fast, stable, but fewer models) is given **higher priority**; only if a model is not deployed locally does HuggingGPT fall back to the **cloud** (Hugging Face) endpoint (A.1.3).

**Stage 4 — Response generation (§3.4).** The LLM integrates everything (planned tasks, selected models, structured inference results such as bounding boxes with detection probabilities or answer distributions) into a **concise natural-language summary** that directly answers the request in the first person.

**No training anywhere.** The whole system is prompting over a frozen LLM plus off-the-shelf expert models. Experimental settings (§4.1): LLMs = `gpt-3.5-turbo`, `text-davinci-003`, `gpt-4` (OpenAI API); **decoding temperature 0**; `logit_bias` **0.2** on format tokens (e.g. `{`, `}`) to stabilise JSON output.

## Results

The paper's quantitative focus is **task planning**, argued to be the pivotal stage and thus the proxy for "the capability of LLMs as a controller" in HuggingGPT. The evaluation is simplified "by only considering the task type, without its associated arguments" (§4.3), so a plan's `args` (including any `<resource>-task_id` reference) are not graded. Tasks are grouped into **three categories** with different metrics (Table 2): **Single Task** (one task; metrics Accuracy, F1), **Sequential Task** (a chain of subtasks; metrics F1, normalized **Edit Distance** ED), **Graph Task** (a directed acyclic graph of subtasks; metric **GPT-4 Score** — GPT-4 as a critic judging plan correctness Yes/No + rationale, following Vicuna, plus Precision/Recall/F1). LLMs compared: **Alpaca-7b, Vicuna-7b** (open-source) and **GPT-3.5** (with **GPT-4** added on the human set). *(All numbers below are verbatim; the source tables were `-layout`-displaced in extraction and were visually confirmed against the rendered PDF pp. 7–10.)*

**Task planning on the GPT-4-annotated dataset (Tables 3–5).**

*Table 3 — Single task* (Acc↑ / Pre↑ / Recall↑ / F1↑):

| LLM | Acc | Pre | Recall | F1 |
|---|---|---|---|---|
| Alpaca-7b | 6.48 | 35.60 | 6.64 | 4.88 |
| Vicuna-7b | 23.86 | 45.51 | 26.51 | 29.44 |
| GPT-3.5 | 52.62 | 62.12 | 52.62 | 54.45 |

*Table 4 — Sequential task* (ED↓ / Pre↑ / Recall↑ / F1↑):

| LLM | ED | Pre | Recall | F1 |
|---|---|---|---|---|
| Alpaca-7b | 0.83 | 22.27 | 23.35 | 22.80 |
| Vicuna-7b | 0.80 | 19.15 | 28.45 | 22.89 |
| GPT-3.5 | 0.54 | 61.09 | 45.15 | 51.92 |

*Table 5 — Graph task* (GPT-4 Score↑ / Pre↑ / Recall↑ / F1↑):

| LLM | GPT-4 Score | Pre | Recall | F1 |
|---|---|---|---|---|
| Alpaca-7b | 13.14 | 16.18 | 28.33 | 20.59 |
| Vicuna-7b | 19.17 | 13.97 | 28.08 | 18.66 |
| GPT-3.5 | 50.48 | 54.90 | 49.23 | 51.91 |

Reading: **GPT-3.5 outperforms Alpaca-7b and Vicuna-7b across all three task types**, with an especially large lead on the more complex sequential and graph tasks.

**Task planning on the human-annotated dataset (Table 6)** (Sequential: Acc↑ / ED↓; Graph: Acc↑ / F1↑):

| LLM | Seq Acc | Seq ED | Graph Acc | Graph F1 |
|---|---|---|---|---|
| Alpaca-7b | 0 | 0.96 | 4.17 | 4.17 |
| Vicuna-7b | 7.45 | 0.89 | 10.12 | 7.84 |
| GPT-3.5 | 18.18 | 0.76 | 20.83 | 16.45 |
| GPT-4 | 41.36 | 0.61 | 58.33 | 49.28 |

Reading: **GPT-4 is the best planner**, but the paper notes a **"substantial gap when compared with human annotations"** — even GPT-4's plans fall short of human-labelled ones.

**Ablation — variety of demonstrations (Table 7).** Increasing the number of distinct task types shown in the few-shot demonstrations (2 → 6 → 10) **moderately improves** planning. E.g. GPT-4 Single-task Acc rises 65.59 → 66.83 → 67.52; Graph F1 rises 53.96 → 64.34 → 66.90. **Number of demonstrations (Figure 3)**: the paper finds that "adding some demonstrations can slightly improve model performance but this improvement will be limited when the number is over 4 demonstrations" (per-shot values are figure-only, summarised qualitatively here).

**Human evaluation (Table 8).** 3 human experts over **130 diverse requests**, metrics passing rate / rationality / success rate:

| LLM | Plan Passing | Plan Rationality | Model-Sel Passing | Model-Sel Rationality | Response Success |
|---|---|---|---|---|---|
| Alpaca-13b | 51.04 | 32.17 | – | – | 6.92 |
| Vicuna-13b | 79.41 | 58.41 | – | – | 15.64 |
| GPT-3.5 | 91.22 | 78.47 | 93.89 | 84.29 | 63.08 |

(The paper does not explain the "–" entries, which fill the model-selection columns of the Alpaca-13b and Vicuna-13b rows.) The human study agrees with the objective results — **GPT-3.5 dominates the open-source LLMs across the stages where they were compared.**

**Datasets (A.2).** GPT-4-annotated evaluation set = **3,497 user requests** total (single 1,450 / sequential 1,917 / graph 130); human-annotated set = **46 examples** (24 sequential + 22 graph). HuggingGPT supports **24 AI tasks** across language, vision, and speech (A.1.4).

**Limitations (§5).** The paper states four: **(1) Planning** quality is bounded by the LLM's capability (no guarantee the plan is feasible/optimal); **(2) Efficiency** — the multi-stage workflow requires **multiple LLM interactions per request**, raising latency; **(3) Token length** — long model-description lists strain the context window; **(4) Instability** — the LLM can disobey the format or produce wrong outputs, causing workflow exceptions.

## Figures

*Figures deferred (text-first), consistent with the `agent`-batch precedent ([CoT](src-cot-2022.md), [Self-Consistency](src-self-consistency-2022.md), [ToT](src-tot-2023.md), [Self-Refine](src-self-refine-2023.md), [Zero-Shot Planners](src-zero-shot-planners-2022.md), [Plan-and-Solve](src-plan-and-solve-2023.md)).* The main paper has **3 figures**: **Fig 1** (whose caption opens "Language serves as an interface for LLMs (e.g., ChatGPT) to connect numerous AI models (e.g., those in Hugging Face) for solving complicated AI tasks" — an LLM controller connecting to Hugging Face models across a describe-and-count example); **Fig 2** (the four-stage workflow overview, walked through on the pose-detection → pose-conditioned image → speech example, with the `[T1]…[T6]` task graph and `<resource>` dependencies); **Fig 3** (the number-of-demonstrations ablation — three line charts of planning performance vs number of shots for single/sequential/graph tasks, showing the improvement is limited beyond 4 demonstrations). Fig 3's per-shot values are **figure-only** (no table) and are summarised qualitatively in `## Results`; the *variety*-of-demonstrations ablation is fully in Table 7. All main quantitative results live in the inline Tables 3–8 (`## Results`), each visually confirmed against the rendered PDF. The appendix additionally contains a further prompt-template table (Table 10, the GPT-4-Score prompt) and many qualitative case-study screenshots; the main prompt-design table is Table 1 in the body (§3), which gives the prompts for the task planning, model selection and response generation stages (§4.1); task execution (Stage 3) runs the selected expert models. No `figures_manifest` (figures not extracted this pass).

## Key innovation

**An LLM as a controller that orchestrates a whole hub of expert models through natural-language descriptions.** Three linked ideas: (1) **language as a generic interface** — because each expert model is summarised in words, a frozen LLM can *read* the catalogue and decide what to call, so new models integrate with no retraining or prompt-structure change; (2) a **four-stage controller pipeline** (task planning → model selection → task execution → response generation) that turns a vague multimodal request into a scheduled, dependency-aware plan over off-the-shelf models; (3) a **task-planning benchmark** (single/sequential/graph categories with F1 / Edit-Distance / GPT-4-Score metrics) that the paper uses to measure "the capability of LLMs as a controller" (§4.3). The system needs **no training** — it composes ChatGPT with the Hugging Face hub — and is released as the JARVIS project. The paper is careful to report that even the best controller (GPT-4) leaves "a substantial gap when compared with human annotations", and lists concrete limitations (efficiency, token length, instability).

## Lineage

**Builds on:** none. `lineage: []` records that the paper makes no per-work derivation claim (CLAUDE.md §2); the two works this section formerly listed as builds-on links are kept below with the roles the paper actually gives them:
- **[GPT-3](src-gpt-3-2020.md)** (Brown et al., 2020, cited [1]) — cited only inside collective citation groups ("Large language models (LLMs) [1, 2, 3, 4, 5, 6]" and "in-context learning [1, 7, 8]", §1; "large language models (LLMs) [1, 2, 3, 4, 5, 19, 6]", §2) and as one example in a list ("exemplified by models such as GPT-3 [1], GPT-4 [20], PaLM [3], and LLaMa [6]", §2). No sentence predicates HuggingGPT's own design on it, and the controllers the paper runs (`gpt-3.5-turbo`, `text-davinci-003` and `gpt-4` through the OpenAI API, §4.1) are off-the-shelf models it uses, the ingredient class of `_meta/decisions/0021`. Key `brown2020gpt3` withdrawn 2026-10-08.
- **[Toolformer](src-toolformer-2023.md)** (Schick et al., 2023, cited [24]) — described by the paper as "the pioneering work to introduce external API tags within text sequences, facilitating the ability of LLMs to access external tools" (§2), followed by "numerous works have expanded LLMs to encompass the visual modality", a derivation whose subject is other works, not this paper. The paper then sets itself apart from both branches it surveys: "Distinct from these approaches, HuggingGPT advances towards more general AI capabilities" (§2). Toolformer is related work the paper contrasts itself with; key `schick2023toolformer` withdrawn 2026-10-08. (Toolformer is `cross-verified` in this vault.)

**Situates among / led to** *(external context, not a dependency claim):*
- Contemporary tool/model-augmented LLM work — Visual ChatGPT, ViperGPT, Visual Programming (LLM + vision tools) — and unified multimodal models (Flamingo, BLIP-2, Kosmos-1), which the paper contrasts itself against.
- Released as **Microsoft JARVIS** (`github.com/microsoft/JARVIS`); widely regarded as an influential early **LLM-as-controller / autonomous-agent** system in the line this vault's `agent` batch collects.

## Connections

- [src-gpt-3-2020](src-gpt-3-2020.md) (relates-to) — **GPT-3**: the paper cites GPT-3 among its LLM references and for in-context learning (§1); *the page's own reading* is that this in-context-learning capability is what lets a frozen LLM act as a planning/selection controller.
- [src-toolformer-2023](src-toolformer-2023.md) (contrasts-with) — **Toolformer**: cited by the paper as "the pioneering work to introduce external API tags within text sequences" (§2); the paper then sets HuggingGPT apart from the approaches it surveys there, Toolformer included, routing user requests to a whole hub of expert models through a prompted LLM controller. The two also differ in how tool use is acquired (see Common confusions).
- [src-plan-and-solve-2023](src-plan-and-solve-2023.md) (relates-to) — **Plan-and-Solve**: both put "planning" at the centre, but the senses differ — Plan-and-Solve's plan is a *reasoning* decomposition inside one prompt for a text answer, whereas HuggingGPT's plan is a *task graph over external models* to execute; HuggingGPT is a system/agent, PS is a prompting method.
- [src-zero-shot-planners-2022](src-zero-shot-planners-2022.md) (relates-to) — **Zero-Shot Planners**: another "LLM as planner" agent line — there the plan is grounded into an embodied environment's admissible actions; here it is grounded into Hugging Face model calls.
- [src-cot-2022](src-cot-2022.md) (relates-to) — **chain-of-thought**: cited among the prompting techniques that unlock LLM reasoning; HuggingGPT's task planning uses few-shot demonstrations rather than explicit CoT chains.
- [in-context-learning](../concepts/in-context-learning.md) (relates-to) — **in-context learning**: model selection and task planning are both framed as in-context problems (single-choice model pick; demonstration-based parsing) over a frozen LLM.

## Common confusions

- **HuggingGPT is a *system/agent*, not a new neural model.** It trains nothing and introduces no new architecture — it is a *framework* that prompts a frozen LLM (ChatGPT) to orchestrate existing Hugging Face models. (Hence `architecture_family: other`, `paradigm: other`.)
- **The LLM does not *do* the vision/speech work — it *routes* it.** The controller plans and selects; the actual object detection, captioning, text-to-speech, etc. are done by the **expert models** it calls. The LLM's job is planning, selection, and summarisation.
- **"Model selection" is choosing a Hugging Face model, not model training or architecture search.** It is a single-choice, in-context pick among candidate models (filtered by task type, ranked by downloads, top-K in the prompt) — no fine-tuning, no NAS.
- **Prompted tool use ≠ learned tool use.** HuggingGPT's controller gets its tool use from prompts alone: task planning uses demonstration-based parsing (§3.1) and model selection is an in-context single-choice problem (§3.2), with no training step. *Vault context from [src-toolformer-2023](src-toolformer-2023.md), not stated in this paper:* Toolformer, which the paper cites as "the pioneering work to introduce external API tags within text sequences", instead teaches a language model (GPT-J) to insert API calls by self-supervised fine-tuning. The two sit on opposite sides of the prompted-versus-fine-tuned divide, so HuggingGPT is not a scaled-up Toolformer.
- **The quantitative results measure *task planning*, not end-to-end task success.** Tables 3–7 evaluate the LLM's *plan* against GPT-4- or human-labelled plans, and the paper simplifies its task-planning evaluation "by only considering the task type, without its associated arguments" (§4.3), so a plan's `args` (including its `<resource>-task_id` wiring) are not graded. End-to-end quality is assessed only by the human study (Table 8, "success rate") and qualitative case studies.
- **"GPT-4 Score" is a metric, not a model comparison.** It is GPT-4 used *as a critic* to judge whether a plan is correct (Yes/No + rationale, following Vicuna) — the paper flags it is "not always correct although it has shown a high correlation." (For graph tasks GPT-4-as-critic scores plans produced by *all* the LLMs.)
- **The `GPT-3` link does not name the controllers.** The paper's controllers are "the gpt-3.5-turbo, text-davinci-003 and gpt-4 variants of the GPT models", used through the OpenAI API (§4.1). Beyond its general remark that LLMs such as ChatGPT build on large-scale pre-training and "reinforcement learning from human feedback" (§1), the paper says nothing about how these variants relate to the GPT-3 model of Brown et al. (2020). The `[[src-gpt-3-2020|GPT-3]]` link is a related-work link (the paper cites GPT-3 only as background), not a `lineage:` key.
- **"GPT-3.5" in the result tables ≠ one named model id.** The paper runs "the gpt-3.5-turbo, text-davinci-003 and gpt-4 variants of the GPT models" (§4.1) but labels its result rows only "GPT-3.5" and "GPT-4", and it does not say which of `gpt-3.5-turbo` and `text-davinci-003` produced the "GPT-3.5" rows. Other vault pages give these labels fixed referents (e.g. [Self-Refine](src-self-refine-2023.md) uses GPT-3.5 for `text-davinci-003` and ChatGPT for `gpt-3.5-turbo`), so a "GPT-3.5" number here should not be read as either id.
- **Global planning ≠ iterative, step-by-step agent planning.** HuggingGPT "adopts a global planning strategy to obtain the entire task queue within one query" (Appendix B, with Table 12), whereas the agents the paper compares it with (AutoGPT, AgentGPT, BabyAGI) "adopt step-by-step thinking, which iteratively generates the next task by using LLMs". The paper finds it "difficult to judge which one is better": iterative planning combined with reflexion (the paper's term for the "reflexion module" AutoGPT employs "for each task generation" to "check whether the current predicted task is appropriate or not"; the page's note: the paper uses the word only in this Appendix B passage and gives it no citation, so it does not say whether it has the [Reflexion](src-reflexion-2023.md) method in mind) "requires a huge amount of LLM queries" and can "enter an endless loop" after one wrong step, while global planning "can always produce a solution for each user request within one query" but "still cannot guarantee the correctness of each step or the optimality of the entire plan". The page's own reading, not a statement the paper makes: since the plan comes from one query, the "multiple interactions with LLMs throughout the whole workflow" that §5 lists under efficiency arise across the stages of one pipeline run rather than from repeated replanning.

## Glossary terms

- **HuggingGPT** — an LLM-powered agent that uses a frozen LLM (ChatGPT) as a controller to orchestrate expert models on the Hugging Face hub via a four-stage pipeline; released as the JARVIS project.
- **LLM as controller ("brain")** — using the language model to plan, schedule, select, and compose *other* models, rather than to perform the task itself.
- **Language as a generic interface** — the design principle that expert models are represented by natural-language descriptions, so a text-only LLM can read them and decide which to invoke.
- **Task planning** — Stage 1: parsing a user request into a structured JSON list of subtasks (`task` / `id` / `dep` / `args`) with dependencies and execution order.
- **Model selection (in-context task-model assignment)** — Stage 2: a single-choice, in-context pick of one Hugging Face model per subtask, with candidates filtered by task type and ranked by download count (top-K in the prompt).
- **Resource dependency (`<resource>-task_id`)** — the symbol wiring a prerequisite task's output into a dependent task's input; substituted with the real output at execution time.
- **Hybrid endpoint** — running expert models on a fast local endpoint (higher priority, fewer models) with fallback to the Hugging Face cloud endpoint (more models).
- **GPT-4 Score** — an evaluation metric using GPT-4 as a critic to judge whether a planned task list is correct (Yes/No + rationale), following Vicuna's LLM-as-judge method.
- **Edit Distance (ED)** — the normalized edit distance between a predicted and reference task *sequence*, used to score sequential-task planning (lower is better).

## Quotes

- "we advocate that LLMs could act as a controller to manage existing AI models to solve complicated AI tasks, with language serving as a generic interface to empower this." (Abstract)
- "we present HuggingGPT, an LLM-powered agent that leverages LLMs (e.g., ChatGPT) to connect various AI models in machine learning communities (e.g., Hugging Face) to solve AI tasks." (Abstract)
- "the LLM acts as a brain: on one hand, it disassembles tasks based on user requests, and on the other hand, assigns suitable models to the tasks according to the model description." (§1 Introduction)
- "By providing only the model descriptions, HuggingGPT can continuously and conveniently integrate diverse expert models from AI communities, without altering any structure or prompt settings." (§2 Related Works)
- "Planning in HuggingGPT heavily relies on the capability of LLM. Consequently, we cannot ensure that the generated plan will always be feasible and optimal." (§5 Limitations)

## Open Questions

- **How much of the result is "GPT-3.5/4 are good planners" vs "the framework"?** The quantitative story is dominated by controller quality (open-source LLMs plan poorly; GPT-4 > GPT-3.5 > human gap). How much does the four-stage *design* contribute beyond the raw LLM's planning ability, and would a weaker LLM with a better scaffold close the gap?
- **Model selection by download count.** The paper ranks candidate models by Hugging Face downloads and keeps the top-K, justifying the ranking with a hedge: "To some extent, we think the downloads can reflect the popularity and quality of the model" (§3.2, footnote 2). *This page's own question, not one the paper raises:* how often does a download ranking pick a worse-but-more-downloaded model, and how sensitive are the results to K?
- **End-to-end evaluation is thin.** Only the 130-request human study and qualitative case studies assess whether the *final answer* is right; the objective tables score *plans*, not outcomes. A fuller end-to-end benchmark (did the executed pipeline actually solve the task?) is left open.
- **Efficiency / instability at scale.** Every request costs multiple LLM calls, and malformed JSON or wrong plans cause workflow exceptions. How does the paradigm scale (latency, cost, failure rate) as the model hub and task complexity grow?
- **Relevance to the owner's domain (bridge note):** The transferable pattern is **"an LLM as an orchestrator that decomposes a request, selects the right tool from a described registry, wires outputs to inputs as a dependency graph, and summarises."** In health-data work this maps onto **LLM-assisted analysis pipelines** — e.g. an agent that, given a research question, drafts a plan, picks the appropriate analytic step (cohort build → phenotype extraction → survival model → report) from a **catalogue of documented, validated procedures**, and runs them in dependency order. **Caveat (this paper's own lesson):** the LLM planner is fallible (instability, no optimality guarantee) and even GPT-4 trails human planners — so any such pipeline needs the analytic steps to be **validated procedures with guarantees** (not arbitrary models) and a **human check on the generated plan**, exactly the discipline the vault's data-analysis rules require. *This page adds, as its own inference rather than a limitation the paper states:* ranking candidate models by downloads may favour popular over best-suited models; the paper's own hedge is "To some extent, we think the downloads can reflect the popularity and quality of the model" (§3.2, footnote 2). A candidate `wiki/concepts/` bridge page: "LLM-as-controller / agentic tool-orchestration (from HuggingGPT to analysis-pipeline agents)."

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- 2026-07-01 — **[ingest]** created from `raw/papers/src-hugginggpt-2023.pdf` (paper-ingest v0.2.0): 13-section source page + `## 🎓 For the newcomer` tutor layer. citation_key `shen2023hugginggpt` (first author Yongliang Shen, Zhejiang University / MSRA intern); arxiv_id 2303.17580 (v4, 3 Dec 2023) + NeurIPS 2023 (in-source p.1 footer). All 6 result tables (`-layout`-displaced in extraction) reconstructed and visually confirmed against the rendered PDF pp.7–10. Tier-1 review 8/8. status: draft. [/auto-run run-20260701-025644-f9f0]
- 2026-07-01 — **[audit → audit-passed]** Gate 1 = 7 fresh-spawn Opus theme-rounds R1–R7 (+ V-round) → 0 Critical / 0 Major / 5 Minor; Gate 2 = genuine cross-model codex/GPT-5 (`codex exec -m gpt-5.5`, smoke MODEL=GPT-5 Codex) → verified 66 / mismatch 0 / extraction-suspect 0 → **VERDICT CLEAN**. Verdict **passed** (audit-id e2617348; report `_meta/audit-reports/2026-07-01-0510-src-hugginggpt-2023.md`). FIX-1 applied the 5 Minor (lineage key `toolformer2023`→`schick2023toolformer`; JARVIS in-source/external boundary; TL;DR "widely regarded as" hedge; "across the stages where they were compared"; Table 10 appendix vs Table 1 main-body) — all prose/frontmatter-key, no source number touched. Wrote the 5 AI-audit fields; stripped the `__ingest_review` scaffold.
- 2026-07-01 — **[Gate 3 → ai-verified]** 3 blind fresh-spawn Opus lenses (teaching-accuracy / links-lineage / cross-page-coherence) → 0 Critical / 0 Major / 2 Minor. Gate-3 FIX-1 fixed both Minor (gpt-4 no longer grouped as a "GPT-3-line descendant" — a separate later base model — in Common confusions + Lineage; "chooses tools purely from descriptions" → "mainly … candidates first narrowed by task type + download popularity"). No `## Knowledge Conflict` needed (coherent with all trusted pages). Verdict **passed** (gate3-id 793ef2bf; report `_meta/audit-reports/2026-07-01-0533-src-hugginggpt-2023-gate3.md`). Promoted **audit-passed → ai-verified** — the AI-trust terminal reached by AI audit alone (§0); `canonical` = optional later human review. The 7th `agent`-batch page to ai-verified. [/auto-run]
- 2026-07-05 — **[edit]** `## 🎓 For the newcomer`, `## Lineage`, and `## Connections` all carried a stale "forward link — Toolformer... not yet ingested"-style caveat — Toolformer reached `ai-verified` on 2026-07-01. Removed all three caveats (the `[[src-toolformer-2023|Toolformer]]` wikilinks already resolved). No fact/number/citation changed; `last_updated` 2026-07-01 → 2026-07-05. Non-cosmetic edit to an `ai-verified` page → `stale-reverify` entry appended to `pending-verification-queue.md` (editor-requeue duty, §6).

</details>

