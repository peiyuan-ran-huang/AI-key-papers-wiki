---
title: "Self-Refine: Iterative refinement with self-feedback"
type: source
tags: [self-refine, LLM, NLP, prompting, in-context-learning, feedback, iterative-refinement, test-time, code-generation, reasoning, GPT-4]
created: 2026-06-26
last_updated: 2026-12-27
status: cross-verified
sources: [madaan2023selfrefine]
citation_key: madaan2023selfrefine
arxiv_id: "2303.17651"
year: 2023
category: agent
architecture_family: other
paradigm: other
key_innovation: "Showing that a single frozen LLM can iteratively improve its own output at test time by alternating two prompted steps — generating natural-language FEEDBACK on its own output, then REFINING the output given that feedback — with no additional training, supervised data, or reinforcement learning, using the same model as generator, feedback-provider, and refiner; ∼20% average absolute gains across 7 diverse tasks (up to 49.2% on one)."
lineage: [welleck2022selfcorrect]
task: iterative-self-refinement
venue: "NeurIPS 2023 (arXiv:2303.17651)"
audit_scope: facts-and-teaching
audited_on: 2026-06-26
audited_by: paper-audit-v0.7.0
cross_model_verified_by: codex(gpt-5.5)
cross_model_verified_on: 2026-06-26
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-06-26, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Self-Refine: Iterative Refinement with Self-Feedback (2023)

## TL;DR
**Self-Refine** is a training-free, **test-time** method that lets a single language model improve its own output by *critiquing itself and revising*, in a loop. Given an initial output from a model **M**, Self-Refine asks **the same M** to (1) write **natural-language feedback** on that output (the **FEEDBACK** step), then (2) **rewrite** the output using that feedback (the **REFINE** step) — repeating until M decides it is good enough or a fixed budget (here, **up to 4 iterations**) runs out. The same frozen model plays all three roles — **generator, feedback-provider, and refiner** — steered only by **few-shot prompts**; there is **no extra training, no supervised refinement data, and no reinforcement learning**. Across **7 diverse tasks** (dialogue, code optimization, code readability, math reasoning, sentiment reversal, and two new tasks — acronym generation and constrained generation) and three strong base LLMs (**GPT-3.5 / ChatGPT / GPT-4**), Self-Refine outputs are preferred by humans and automatic metrics over conventional one-step generation, improving by **∼20% absolute on average** (range ≈ 5–40%, up to **49.2%** on GPT-4 Dialogue Response). The headline message: even a state-of-the-art LLM like GPT-4 can be **further improved at test time** by feeding its own feedback back to itself.

## 🎓 For the newcomer

- **Intuition** — A language model writes its answer in one pass, left to right, and then stops — it never goes back to check or improve it, even when it easily could. **Self-Refine adds a "second look".** After the model produces a first draft, you ask *the very same model* two more things: "What is wrong with this, specifically?" (it writes itself a critique) and then "Now rewrite it using that critique." Repeat a few times. Nothing about the model is changed or retrained — you are just **using the model three times in a row** (draft → critique → revise) instead of once. The surprising finding is that this simple loop makes the output meaningfully better on many tasks, because a model that cannot produce the perfect answer on the first try can often *recognise* what is wrong and *fix it* when explicitly asked.
- **Prerequisites** — [language model](../concepts/language-model.md) (predicts the next token); [prompting](../concepts/prompting.md), [in-context learning](../concepts/in-context-learning.md) and [few-shot](../concepts/few-shot.md) prompting (steering a frozen model by putting a few input–output examples in its prompt, **no weight updates** — [GPT-3, Brown et al. 2020](src-gpt-3-2020.md)); the idea of **test-time / inference-time** methods (improving outputs by *how you call* the model, not by training it). Useful contrasts: [chain-of-thought](src-cot-2022.md) and [self-consistency](src-self-consistency-2022.md) (other test-time prompting methods), and **RLHF / [PPO](src-ppo-2017.md)** (which improves a model by *changing its weights* with a learned reward — exactly what Self-Refine avoids).
- **Analogy** *(analogies — they illuminate, they are not identities)* —
  - **Self-Refine ↔ a researcher self-revising a manuscript against a checklist.** You write a first draft, then re-read it against your own internal checklist ("is each claim supported? is the figure legible?"), write yourself concrete margin notes (the *feedback*), and revise accordingly — looping until it reads well. Self-Refine formalizes this *draft → self-critique → revise* loop for an LLM. *(Disanalogy to flag: a manuscript is usually also seen by **external** co-authors and reviewers; Self-Refine's critic is the **same model** that wrote the draft, so it shares the author's blind spots — the paper shows this starkly in Math Reasoning, where the model's own feedback is "everything looks good" for 94% of ChatGPT-feedback instances and so the loop barely helps.)*
  - **The FEEDBACK step ↔ a structured code review.** A good code-review comment is *specific* ("this `for` loop sums 1..n in O(n); use the closed-form `n(n+1)/2`") rather than *generic* ("make it faster"). The paper finds the same: **specific, actionable** feedback drives the gains, and replacing it with generic feedback (or none) erodes them. *(This is an empirical claim the paper tests — see the FEEDBACK ablation.)*
  - **Iterating to diminishing returns ↔ successive rounds of revision.** The first revision fixes the most; later rounds help less. The paper's iteration curves show exactly this: most of the gain is in the first one or two FEEDBACK–REFINE rounds, then it flattens.
- **Why it mattered** — *Within this paper:* it showed that **test-time self-correction works** for strong instruction-following LLMs with nothing but prompting — a single frozen model can be its own critic and editor, lifting quality by ∼20% absolute on average across very different tasks, **without** the training data, reward models, or RL that prior refinement methods needed. *External context, not claimed in this 2023 paper:* Self-Refine became one of the canonical **"LLM self-improvement / self-critique at inference time"** methods, a building block for agentic loops; it is one of the inference-time techniques (alongside [CoT](src-cot-2022.md), [self-consistency](src-self-consistency-2022.md), and [Tree of Thoughts](src-tot-2023.md)) that [ToT](src-tot-2023.md) groups together — ToT explicitly lists "self-refinement" as a special case of its more general search.

## Background

By 2023, strong LLMs (GPT-3.5, GPT-4) could produce fluent first-pass outputs but still fell short on tasks with **multifaceted objectives** (e.g. dialogue response generation) or **hard-to-define goals** (e.g. making code more readable). The standard fix — **iterative refinement** — typically meant *training a refinement model on domain-specific data*, or relying on **external supervision / reward models** that need large training sets or expensive human annotation (the paper cites Reid & Neubig 2022; Schick et al. 2022a; Welleck et al. 2022; Madaan et al. 2021; Ouyang et al. 2022 for these). Those requirements limit how broadly refinement can be applied.

Self-Refine starts from a different observation, grounded in the human-problem-solving literature (Simon 1962; Flower & Hayes 1981; Amabile 1983): **iterative self-refinement** — make a draft, then improve it using *your own* feedback — is a basic human skill. The paper's running examples are an email ("Send me the data ASAP" → a polite rephrasing) and code ("quick and dirty" → refactored). The claim: LLMs can do this *without additional training*, using only **few-shot prompting** ([Brown et al. 2020](src-gpt-3-2020.md)) to elicit both the feedback and the revision.

## Method

Self-Refine relies on **one** language model **M** and **three prompts** — `p_gen` (initial generation), `p_fb` (feedback), `p_refine` (refinement) — and requires **no training**. It alternates two generative steps, FEEDBACK and REFINE, until a stopping condition is met.

**Initial generation.** Given input $`x`$, a generation prompt $`p_{gen}`$, and model $`M`$:

```math
y_0 = M(p_{gen}\,\|\,x) \qquad (1)
```

where $`\|`$ denotes concatenation; $`p_{gen}`$ is a task-specific few-shot prompt (or instruction) containing input–output pairs $`\langle x^{(k)}, y^{(k)}\rangle`$.

**FEEDBACK.** The *same* model $`M`$ critiques its own output $`y_t`$, using a feedback prompt $`p_{fb}`$:

```math
fb_t = M(p_{fb}\,\|\,x\,\|\,y_t) \qquad (2)
```

$`p_{fb}`$ provides few-shot examples as input–output–feedback triples $`\langle x^{(k)}, y^{(k)}, fb^{(k)}\rangle`$. The model is prompted to write feedback that is **actionable** ("contain a concrete action that would likely improve the output") and **specific** ("identify concrete phrases in the output to change"). Feedback may be **multi-aspect** (e.g. for code: efficiency, readability, overall quality).

**REFINE.** The same $`M`$ rewrites its most recent output given the feedback:

```math
y_{t+1} = M(p_{refine}\,\|\,x\,\|\,y_t\,\|\,fb_t) \qquad (3)
```

$`p_{refine}`$ provides input–output–feedback–refined quadruples. To let the model **learn from previous iterations**, the history of all prior outputs and feedback is retained in the prompt, so Equation (3) is instantiated as:

```math
y_{t+1} = M(p_{refine}\,\|\,x\,\|\,y_0\,\|\,fb_0\,\|\dots\|\,y_t\,\|\,fb_t) \qquad (4)
```

**Iterating / stopping.** FEEDBACK and REFINE alternate (Algorithm 1) until `stop(fb_t, t)` fires — either a **specified timestep** or a **stopping indicator** (e.g. a scalar stop score) extracted from the feedback; the model can be prompted to emit this indicator in $`p_{fb}`$, determined per task. The last refinement $`y_t`$ is returned.

**Instantiation.** Iterations run **up to a maximum of 4**. For consistency, **both** FEEDBACK and REFINE were implemented as **few-shot prompts** even for instruction-following models (ChatGPT, GPT-4). **Greedy decoding with temperature 0.7** for all setups. The only supervision is what is present in the few-shot examples.

## Results

**Tasks & datasets** (Table 4) — 7 tasks: **Sentiment Reversal** (Zhang et al. 2015; 1000 review passages), **Dialogue Response Generation** (Mehri & Eskenazi 2020; 372 conversations), **Code Optimization** (Madaan et al. 2023; 1000 programs), **Code Readability Improvement** (Puri et al. 2021; 300 programs), **Math Reasoning** (GSM8K, Cobbe et al. 2021; 1319 questions), and two **new** tasks introduced here — **Acronym Generation** (250 acronyms) and **Constrained Generation** (a harder version of Lin et al. 2020's CommonGen with **20–30 keyword constraints** instead of 3–5; 200 samples).

**Base LLMs** — three strong models across all tasks: **GPT-3.5** (`text-davinci-003`), **ChatGPT** (`gpt-3.5-turbo`), **GPT-4**; for code tasks also **CODEX** (`code-davinci-002`). In all tasks, GPT-3.5 or GPT-4 was the previous state-of-the-art.

**Metrics** — (i) **task-specific** where available (Math: % solve rate; Code Optimization: % programs optimized; Constrained Generation: coverage %); (ii) **human-pref** (blind human A/B preference) for tasks without automated metrics; (iii) **GPT-4-pref** (GPT-4 as a preference proxy), which correlated with human preference at **82%** (Sentiment Reversal), **68%** (Acronym Generation), **71%** (Dialogue Response Generation).

**Main results (Table 1)** — Base vs +Self-Refine (absolute gain in parentheses), per base model. *(Table 1 was transcribed from the visual PDF render — the `pdftotext -layout` extract interleaved its per-task rows.)*

| Task | GPT-3.5 (Base → +SR) | ChatGPT (Base → +SR) | GPT-4 (Base → +SR) |
|---|---|---|---|
| Sentiment Reversal | 8.8 → 30.4 (↑21.6) | 11.4 → 43.2 (↑31.8) | 3.8 → 36.2 (↑32.4) |
| Dialogue Response | 36.4 → 63.6 (↑27.2) | 40.1 → 59.9 (↑19.8) | 25.4 → 74.6 (↑49.2) |
| Code Optimization | 14.8 → 23.0 (↑8.2) | 23.9 → 27.5 (↑3.6) | 27.3 → 36.0 (↑8.7) |
| Code Readability | 37.4 → 51.3 (↑13.9) | 27.7 → 63.1 (↑35.4) | 27.4 → 56.2 (↑28.8) |
| Math Reasoning | 64.1 → 64.1 (0) | 74.8 → 75.0 (↑0.2) | 92.9 → 93.1 (↑0.2) |
| Acronym Generation | 41.6 → 56.4 (↑14.8) | 27.2 → 37.2 (↑10.0) | 30.4 → 56.0 (↑25.6) |
| Constrained Generation | 28.0 → 37.0 (↑9.0) | 44.0 → 67.0 (↑23.0) | 15.0 → 45.0 (↑30.0) |

Self-Refine **consistently improves** over the base model across all model sizes and beats the previous SoTA on all tasks. Gains are largest on **preference-based** tasks (Dialogue, Sentiment, Acronym) and on **Constrained Generation** (more chances to miss a constraint on the first attempt → more to fix). **Math Reasoning is the exception** (≈0 gain): the bottleneck is *detecting* the error, not fixing it — a consistent-looking chain deceives the model into "everything looks good" (true for **94%** of ChatGPT feedback instances). With an **external** source that flags whether the current math answer is wrong, gains rise by **5%+** (Appendix H.1). Stronger base models (GPT-4) generally end up best after Self-Refine even when their *base* score was lower, suggesting the method helps a strong model "unlock" latent ability not expressed in single-pass generation. Code-based tasks show similar trends with **CODEX**, where Self-Refine improves the initial generation by **up to 13% absolute** (Appendix F).

**Ablations & analyses.**
- **Feedback quality matters (Table 2).** Replacing specific/actionable feedback with **generic** feedback, or **no** feedback, lowers scores: Code Optimization 27.5 → 26.0 → 24.8; Sentiment Reversal 43.2 → 31.2 → **0** (task fails without feedback); Acronym Generation 56.4 → 54.0 → 48.0. (Code Opt + Sentiment with ChatGPT; Acronym with GPT-3.5.)
- **Iterations help, with diminishing returns (Figure 4).** Averaged over the three models: Code Optimization $`y_0\to y_3`$ = 22.0 → 27.0 → 27.9 → 28.8; Sentiment Reversal = 33.9 → 34.9 → 36.1 → 36.8; Constrained Generation = 29.0 → 40.3 → 46.7 → 49.7. Most of the gain is in the early iterations; quality need not increase *monotonically* (e.g. multi-aspect Acronym Generation), which Self-Refine mitigates by scoring multiple quality aspects.
- **Refinement ≠ just sampling more (Figure 6 / Appendix H).** Compared to ChatGPT generating **k = 4** initial samples (no feedback/refine), Self-Refine's single refined output is still preferred by humans in a **1-vs-k** evaluation — the gain comes from *feedback-guided refinement*, not from more samples.
- **Weaker models struggle.** Instantiated with **Vicuna-13B**, the loop largely fails: it could not reliably produce feedback in the required format and, even given oracle/hard-coded feedback, often repeated its output or hallucinated — the paper hypothesizes that a model trained on conversations does not generalise to test-time few-shot tasks as well as instruction-tuned models.
- **Qualitative analysis (70 samples: 35 success + 35 failure, Code Optimization + Math).** Feedback was predominantly actionable. Among **failures**, 33% were feedback pinpointing the wrong location, **61%** feedback suggesting an inappropriate fix, and only **6%** the refiner mis-implementing good feedback — i.e. *feedback*, not the refiner, is the main failure point. Among **successes**, the refiner made precise fixes from accurate feedback in 61% of cases and could rectify issues even when feedback was *partially* incorrect in 33% (some resilience to sub-optimal feedback).
- **Beyond benchmarks.** A real-world **website-generation** use case (iteratively refining HTML/CSS/JS from a high-level goal) is explored in Appendix I.

## Figures

*Figures deferred (text-first), consistent with the `agent`-batch precedent ([CoT](src-cot-2022.md), [self-consistency](src-self-consistency-2022.md), [ToT](src-tot-2023.md)).* The paper's **main-body** figures are a method schematic (Fig 1), worked dialogue/code examples (Fig 2), the algorithm box (Fig 3), the iteration-improvement charts (Fig 4 — whose numeric endpoints are transcribed verbatim in `## Results`), and a code before/after example (Fig 5). The **main quantitative results — Tables 1–2 and Figure 4 — are fully transcribed** in `## Results`. The paper additionally has many **appendix** figures (≈35 figures in total: website-generation layouts, per-task charts, and prompt listings), some of which carry *supplementary* numbers **not** reproduced here — e.g. **Fig 6** (1-vs-k preference rates), **Fig 14** (GSM-8k solve-rate across iterations), and **Fig 11** (code-readability metric curves). So deferral loses no *main-result* number, but it does omit these supplementary appendix-figure data. No `figures_manifest`.

## Key innovation

A **single frozen LLM, used three ways at test time, refines its own output with no training.** The conceptual leap is that **the same model** can serve as generator, **self-critic**, and editor: it writes natural-language **feedback on its own output** and then **uses that feedback to revise**, looping until satisfied. Unlike prior refinement work, there is **no supervised refinement data, no separately-trained refiner per domain, and no reinforcement learning / reward model** — only few-shot prompts. The empirically load-bearing detail is that the self-feedback must be **specific and actionable** (generic feedback barely helps). The paper's stated **main limitation** (§6) is that the base model needs **sufficient few-shot / instruction-following ability** to produce and act on its own feedback in-context (weaker models such as Vicuna-13B fail); a second key practical bottleneck is that the method is bounded by the model's ability to *recognise* its own errors in the first place (vivid in Math Reasoning, where the loop barely helps).

## Lineage

**Grew out of**

- Welleck, 2022, Self-Correction (`welleck2022selfcorrect`; idea; no page here). For: Self-Refine, iterative refinement in which one language model writes, criticises and improves its own output. Kept: The idea of repeatedly refining a first output of a language model until it is better. Changed: No separate correcting model is trained for each task: the same model is told by instructions and a few examples to write explicit feedback and to improve its text. “The closest work to ours may be Self-Correction (Welleck et al., 2022); however, Self-Correction has several disadvantages compared to SELF-REFINE” (PDF p. 15)

**Line of research**

- Human problem-solving and writing as repeated drafting and revising: Simon 1962, Flower and Hayes 1981, Amabile 1983.
- Refinement models trained on data of one domain (what the paper wants to do without): Reid and Neubig 2022, Schick et al. 2022, Welleck et al. 2022.

**Source not named**

- A single model as writer, critic and refiner: the paper calls itself the only method that does this and names no earlier method as its source; as its motive it gives how humans revise their own drafts (Simon 1962, Flower and Hayes 1981, Amabile 1983).

**Led to**

- [ARIS](src-aris-2026.md) (idea)

## Connections

- [src-cot-2022](src-cot-2022.md) (uses) Chain-of-thought prompting: Self-Refine uses chain-of-thought-style feedback. For example, the model explains its reasons before giving an acronym a score.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: Self-Refine uses GPT-3’s few-shot prompting technique. Worked examples show an already trained model how to critique and revise its draft without further training.
- [src-instructgpt-2022](src-instructgpt-2022.md) (uses) InstructGPT: For the task of making program code easier to read, the paper uses text-davinci-003, which it identifies as an InstructGPT model, both for the model that critiques the code and for the one that revises it.
- [src-vicuna-2023](src-vicuna-2023.md) (uses) Vicuna: The paper tries Self-Refine with Vicuna-13B, a less powerful language model. Vicuna-13B can produce a first draft and has difficulty refining it.
- [src-constitutional-ai-2022](src-constitutional-ai-2022.md) (compares-with) Constitutional AI: Self-Refine uses one model to critique and revise its own output without additional training, whereas Constitutional AI trains on automatically generated pairs of critiques and revisions.
- [src-reflexion-2023](src-reflexion-2023.md) (compares-with) Reflexion: The paper sets itself beside Reflexion, a concurrent work: Reflexion reflects in free form on whether a step was done correctly and looks for the next best plan, while Self-Refine corrects an output with structured feedback on several aspects.
- [src-self-consistency-2022](src-self-consistency-2022.md) (contrasts-with) Self-consistency: Both aim to improve a language model's answers without further training. Self-consistency samples several lines of reasoning and picks the most consistent answer, while Self-Refine improves one draft step by step using the model's own feedback.
- [src-aris-2026](src-aris-2026.md) (led-to) ARIS: A later paper whose core contribution grew out of this one.
- [src-gpt-4v-2023](src-gpt-4v-2023.md) (later-work) GPT-4V: A later paper that takes something from this work into its own.
- [src-lats-2023](src-lats-2023.md) (later-work) LATS: A later paper that takes something from this work into its own.
- [src-personal-health-agent-2026](src-personal-health-agent-2026.md) (later-work) Personal health agent: A later paper that takes something from this work into its own.
- [src-tot-2023](src-tot-2023.md) (later-work) Tree of Thoughts: A later paper that sets itself beside this work.

## Common confusions

- **Self-Refine does not train or fine-tune anything.** No supervised refinement data, no reward model, no RL, no separate "corrector" network — it is purely test-time prompting of one frozen model. (Contrast Welleck et al. 2022's *Self-Correction*, which trains a separate refiner per task; on GSM8K with the same GPT-3 base, Self-Correction reached 45.9% vs Self-Refine's 55.7%, ↑9.8 — Appendix B.)
- **The same model fills all three roles.** Generator, feedback-provider, and refiner are the *one* base LLM with three different prompts — not an ensemble of specialised models, and not a separate "critic model".
- **Self-feedback ≠ an external verifier.** Because the critic is the same model, it shares the generator's blind spots; this is why Math Reasoning barely improves (the model can't tell its own reasoning is wrong) and why an *external* error signal adds 5%+ there. Self-Refine's strength is on tasks where the model *can* recognise its own shortcomings.
- **"Greedy decoding with a temperature of 0.7"** is the paper's stated setting verbatim — read it as the configuration reported, not as a contradiction to resolve here.
- **Feedback must be specific & actionable.** Generic feedback ("make it better") gives only part of the benefit and can erode it entirely (Sentiment Reversal collapses to 0 without real feedback) — the feedback *content*, not merely "another pass", drives the gains.
- **Self-Refine vs Reflexion (concurrent).** Reflexion gives free-form reflection over a *planning/ReAct* trajectory; Self-Refine gives structured, **multi-aspect** feedback for *generation* tasks, including ones with no step-by-step plan (e.g. open-ended dialogue).
- **It is bounded by the base model's competence.** Weak models (Vicuna-13B) can't reliably produce well-formatted feedback or follow refine prompts, so the loop fails — the method needs sufficient few-shot / instruction-following ability. *(The paper labels this its **main** limitation, §6.)*
- **The paper's other stated limitations (§6).** All experiments are **English-only** (the gains may not transfer to other languages); the base models (GPT-3.5 / ChatGPT / GPT-4 / CODEX) are **closed-source, under-documented, and not free**, which constrains reproducibility; and the authors note the approach does **not guard against misuse** — prompting techniques could steer a model toward more toxic or harmful text.

## Glossary terms

- **FEEDBACK step** — the model critiquing its own output with a feedback prompt $`p_{fb}`$ (Eq. 2), producing **actionable** (concrete suggested action) and **specific** (names concrete phrases to change) natural-language feedback, possibly multi-aspect.
- **REFINE step** — the model rewriting its output given the feedback and (Eq. 4) the full history of prior outputs/feedback, via $`p_{refine}`$.
- **Iterative self-refinement** — the FEEDBACK↔REFINE loop, run up to 4 iterations or until a stopping indicator fires.
- **Self-feedback** — feedback generated by *the same* LLM that produced the output (as opposed to human, compiler, reward-model, or external-model feedback).
- **Stopping condition `stop(fb_t, t)`** — halts the loop at a specified timestep or when a scalar stop-score extracted from the feedback indicates no further refinement is needed.

## Quotes

- "The main idea is to generate an initial output using an LLM; then, the same LLM provides feedback for its output and uses it to refine itself, iteratively." (Abstract)
- "SELF-REFINE does not require any supervised training data, additional training, or reinforcement learning, and instead uses a single LLM as the generator, refiner and the feedback provider." (Abstract)
- "ours is the only method that generates feedback using an LLM on its own output, for the purpose of refining with the same LLM." (§5 Related work)
- "even state-of-the-art LLMs like GPT-4 can be further improved at test-time using our simple, standalone approach." (Abstract)

## Open Questions

- **The evaluator is the bottleneck.** Self-Refine's ceiling is the model's ability to *recognise* its own errors; Math Reasoning shows the failure mode (94% "everything looks good") and that an external checker buys 5%+. Which tasks have *self-detectable* errors, and can a model be calibrated to know when its own feedback is untrustworthy?
- **Feedback quality, not iteration count, is the lever.** The ablations show specific/actionable feedback is what matters and that more samples ≠ refinement. What makes self-feedback specific-and-actionable for a given task, and can that be elicited reliably rather than prompt-engineered per task?
- **Why does it fail on weaker models?** Vicuna-13B can't sustain the loop. Is the threshold about instruction-following, format-following, or genuine error-recognition — and where exactly does the capability switch on as models scale?
- **Single-model self-critique vs external critique.** Because the critic shares the generator's biases, a confident Self-Refine pass is not a *validated* one. When correctness must be trusted, how much does an *independent* critic (a different model, a tool, retrieval) add over self-feedback?
- **Relevance to the owner's domain (bridge note):** Self-Refine is, structurally, a *draft → self-critique-against-criteria → revise* loop. For LLM-assisted research writing or code (e.g. drafting an analysis script, a methods paragraph, or a figure caption, then having the model critique it against an explicit rubric — STROBE items, a statistical-reporting checklist — and revise), a Self-Refine-style loop could raise first-draft quality cheaply. **Caveat (the paper's own finding):** self-feedback shares the model's blind spots and can be confidently wrong (the Math "everything looks good" failure), so for anything where correctness matters — a p-value, a citation, a clinical claim — the critique step needs an *external* check (a second model, a real reference lookup, a re-run), not just the model grading itself. A candidate `wiki/concepts/` bridge page: "LLM self-critique at inference time (Self-Refine / Reflexion) and when self-feedback can be trusted."

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-26 — **Ingested** from `raw/papers/src-self-refine-2023.pdf` → `draft` (category `agent`, architecture `other`, paradigm `other`). The fourth `agent`-batch (batch 2) page, immediate successor to [Tree of Thoughts](src-tot-2023.md) and a peer/concurrent of [CoT](src-cot-2022.md) / [Self-Consistency](src-self-consistency-2022.md) / ToT; `citation_key` `madaan2023selfrefine` (first author Aman Madaan, CMU LTI; `arxiv_id` 2303.17651 verified from the PDF p.1 margin + arXiv abs title-match); `year` `2023` (arXiv 2303.17651 and the NeurIPS 2023 venue are both 2023; in-hand PDF marked "Preprint. Under review."). `lineage: [brown2020gpt3]` — Self-Refine is entirely few-shot-prompt-driven over a frozen LM, so only the few-shot-prompting parent is in lineage. Figures deferred (text-first) — every result number lives in the verbatim-transcribed Tables 1/2/4 + Figure 4. Tier-1 light review 8/8 pass (Table 1 `-layout` row-interleaving displacement reconstructed and visually confirmed against PDF p.5).
- 2026-06-26 — **`draft → audit-passed`** (Gate 1+2 substantive adversarial + genuine cross-model; audit-id `b54607fb`; report `_meta/audit-reports/2026-06-26-2205-src-self-refine-2023.md`). Gate 1 = 7 fresh-spawn Opus theme-rounds R1–R7 + V-round → **0 Critical / 3 Major / ~8 Minor** → first-pass **needs-fix**. The 3 Major: **M1** the Table-1 Acronym Generation row blanked the ChatGPT (27.2→37.2) + GPT-4 (30.4→56.0) cells at ingest — V-round (PDF p.5 re-render) confirmed a real **data omission**; **M2** `## Figures` "no quantitative content is lost by deferral" overclaim (Self-Refine has numeric appendix Figs 6/14/11); **M3** `## Key innovation` mislabelled error-recognition as the §6 "main limitation" (the actual main limitation = sufficient few-shot/instruction-following ability, src §6 L551). Per the "foolproof" [translated from Chinese] mandate **FIX-1** applied 9 edits (the 3 Major + 6 Minors: fill the Acronym cells with the verified source values; narrow the figures claim; reword the main-limitation; add the 3 other §6 limitations [English-only, closed-source, misuse]; un-mark Reflexion-concurrent as in-paper [App B]; scope 94% to ChatGPT feedback; 2-segment Connections wikilinks; clarify ≈35 figures; soften "ToT ref [20]"). A blind fresh-spawn Opus re-verify of all 6 change-clusters returned **all-faithful**, with M1 **triple-independently confirmed** (ingest visual read + Gate-2 codex + the CI Table 13 found by the re-verify); a "foolproof" [translated from Chinese] quote-fidelity deep-check confirmed all 4 `## Quotes` verbatim (no FIX-2). Gate 2 = genuine cross-model GPT-5 (`codex exec -m gpt-5.5`, smoke `MODEL=GPT-5 Codex`) over a bounded 49-item checklist → **`verified=48 mismatch=0 extraction-suspect=0 not-in-source=1` → CLEAN** (the 1 NOT-IN-SOURCE = the NeurIPS-2023 venue, DBLP-verified external metadata absent from the preprint PDF text; the `-layout`-displaced Table 1 confirmed by internal consistency, no adjudication needed). Final verdict **passed** (0C/0M residual).
- 2026-06-26 — **`audit-passed → ai-verified`** (Gate 3 teaching/coherence/lineage; gate3-id `2dabc61e`; report `_meta/audit-reports/2026-06-26-2223-src-self-refine-2023-gate3.md`). 3 fresh-spawn Opus lenses (teaching-accuracy / links-lineage / cross-page-coherence) all **pass**, 0 Critical / 0 Major residual. The 1 Gate-3 Major (Lens A): a self-authored code-review analogy said a 1..n summation loop is "O(n²)" — wrong (it is O(n); the paper's Fig 2(d) calls it "brute force", never O(n²)) — **FIX-1** corrected it to "sums 1..n in O(n)" (a teaching-example fix; no source number/attribution touched). Two Minors assessed and left (an iteration-count phrasing already mitigated in-text; a PPO "learned reward" note accurate under the page's RLHF framing). The highest-risk reciprocal claim — that [ToT](src-tot-2023.md) subsumes "self-refinement" as a special case and cites Self-Refine — was independently confirmed on the ToT page in 3 locations. No contradiction with any trusted page (no `## Knowledge Conflict` block). Five AI-audit fields preserved; `ai-verified` is the autonomous loop's ceiling reached by AI audit alone (§0; `canonical` = an optional later human-review step).

</details>

