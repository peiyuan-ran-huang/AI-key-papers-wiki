---
title: "Prompting"
type: concept
tags: [prompting, NLP, language-model, zero-shot, few-shot, in-context-learning, transfer-learning]
created: 2026-06-23
last_updated: 2026-07-15
status: cross-verified
sources: [brown2020gpt3, radford2019gpt2, raffel2020t5]
audit_scope: facts-and-teaching
audited_on: 2026-07-21
audited_by: paper-audit-v0.10.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-07-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-07-21, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Prompting

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages (the `/paper-query` "compound the answer back" design); it cleared the non-source audit path (source-grounding gate + Gate 3). Every claim is grounded in the three `sources:` pages. A terminology caveat is declared up front and in *Open questions*: none of the three papers uses the word **"prompting"** as its own vocabulary — the [GPT-3](../sources/src-gpt-3-2020.md) page records "prompting" explicitly as a **post-2020 term, not the paper's own**. This page therefore uses "prompting" as the standing umbrella name for a family of techniques the sources describe under their own labels (natural-language task specification, in-context demonstrations, task-name prefixes).

## TL;DR
Prompting is steering a model's behaviour through the **input text** rather than through weight updates: you describe the task — and optionally show a few worked examples — inside the model's input, and it produces the answer. [GPT-2](../sources/src-gpt-2-2019.md) showed a frozen language model performs tasks **zero-shot** when the task is specified in natural language (e.g. appending `TL;DR:` to induce a summary), "without any parameter or architecture modification"; [GPT-3](../sources/src-gpt-3-2020.md) generalised this to a zero-/one-/few-shot spectrum (an instruction plus zero, one, or a handful of in-context demonstrations) with **no gradient updates**; and [T5](../sources/src-t5-2019.md) uses an explicit **task-name prefix** in the input text (e.g. `"translate English to German: …"`) — though T5, unlike the GPT line, still **fine-tunes** its weights, so its prefix is an input-format convention rather than a no-weight-update prompt.

## 🎓 For the newcomer

- **Intuition.** The usual way to make a model do a task is to *change the model*: collect labelled examples and update its weights ([fine-tuning](fine-tuning.md)). Prompting is the opposite idea — leave the model as-is and *change the input*. You write the task into the text the model reads: sometimes just a plain-language description ("Translate to French:"), sometimes a short tag the model has learnt to react to (GPT-2's `TL;DR:`), sometimes an instruction plus a few worked examples pasted in ([GPT-3](../sources/src-gpt-3-2020.md)'s few-shot setting). The model then continues the pattern in a single forward pass. The problem it addresses is the cost and rigidity of per-task training: if one frozen model can be re-aimed at a new task just by rewriting its input, you no longer need a new labelled dataset and a new round of weight updates for every task.

- **Prerequisites** (each links to an existing or being-created vault page): [language model](language-model.md) (a model trained to predict the next token, which is what "reads" the prompt); [in-context-learning](in-context-learning.md) (the closely-related capability — performing a task by conditioning on instructions/examples in the context, no weight changes); [zero-shot](zero-shot.md) and [few-shot](few-shot.md) (the settings prompts are evaluated in); [fine-tuning](fine-tuning.md) (the weight-updating alternative prompting is defined against); [GPT-2](../sources/src-gpt-2-2019.md), [GPT-3](../sources/src-gpt-3-2020.md), and [T5](../sources/src-t5-2019.md) (the three source papers that ground this page).

- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). Prompting is like steering an **already-fitted statistical model with the *query* you pose to it** rather than re-estimating its coefficients. The [GPT-2](../sources/src-gpt-2-2019.md) page makes this parallel itself: specifying a task in natural language is *analogous to* "asking different estimands of a single rich joint model, instead of building a bespoke model for each question." A few-shot prompt then resembles **briefing an experienced analyst with a couple of worked exemplars at the top of the worksheet** — the training (the analyst's expertise; the model's pre-training) already happened, and the examples merely *specify* what you now want. The contrast class, fine-tuning, is like **re-fitting the model's coefficients** on the new task's data. (Analogy only: a Transformer's forward pass is not a regression prediction and there is no estimand or likelihood being maximised at prompt time — it is a structural parallel between "use vs re-fit," not a statistical procedure.)

- **Why it matters.** Prompting is the interface that turned a single large pre-trained model into a general-purpose, re-aimable system. [GPT-2](../sources/src-gpt-2-2019.md) established that the *task itself* can be communicated in the input text rather than baked into a fine-tuned set of weights; [GPT-3](../sources/src-gpt-3-2020.md) showed this works strongly at scale across more than two dozen NLP datasets, with **no gradient updates** — establishing prompting / in-context learning as a systematic way to use and measure a large model (the GPT-3 page calls the resulting zero-/one-/few-shot evaluation protocol exactly what is "now simply called *prompting*"). [T5](../sources/src-t5-2019.md)'s task-prefix format is a sibling idea — phrase every task as text-in/text-out with a short task name — that became one of the dominant ways to build and (later) prompt models. *(The breadth of later prompting practice — instruction-following chat models, chain-of-thought, etc. — is post-2020 context beyond these three sources; see Open questions.)*

## What prompting is — steering via the input, not the weights
The defining move across all three papers is that the task is conveyed through the **text the model is given**. The [GPT-2](../sources/src-gpt-2-2019.md) page frames a single task as estimating $`p(\text{output}\mid\text{input})`$ and a general system as modelling $`p(\text{output}\mid\text{input}, \text{task})`$ — where, crucially, **language itself can specify the task, input, and output as one sequence of symbols** (the GPT-2 page gives the example sequence `(translate to french, english text, french text)`). That is the conceptual root of prompting: the task descriptor lives in the input alongside the data.

How the descriptor is written varies:
- A **natural-language description or tag** — [GPT-2](../sources/src-gpt-2-2019.md) appends `TL;DR:` after an article to induce summarisation, or frames translation as `english = french` example pairs.
- An **instruction plus optional in-context demonstrations** — [GPT-3](../sources/src-gpt-3-2020.md)'s zero-/one-/few-shot prompts.
- An **explicit task-name prefix** — [T5](../sources/src-t5-2019.md)'s `"translate English to German: …"` or `"cola sentence: …"` input strings.

The critical contrast — preserved with the sources' own force — is that for the GPT line **no weights change at prompt time**: [GPT-3](../sources/src-gpt-3-2020.md) is applied "without any gradient updates or fine-tuning, with tasks and few-shot demonstrations specified purely via text interaction"; [GPT-2](../sources/src-gpt-2-2019.md) performs tasks "without any parameter or architecture modification." [T5](../sources/src-t5-2019.md) is the deliberate exception that sharpens the definition: T5 *does* fine-tune (it trains all parameters on each downstream task), so its task prefix is an **input-format convention**, not a no-weight-update prompt — see *Common confusions*.

## How the vault's sources use it

- **[GPT-2](../sources/src-gpt-2-2019.md) — zero-shot task specification in natural language.** GPT-2's headline claim is that a sufficiently large, diversely-trained language model performs downstream tasks **zero-shot** — the task is specified in the input and the frozen model responds, with no fine-tuning and no architecture change. Because the web naturally contains demonstrations of tasks (translations in bilingual text, Q&A pairs, summaries after "TL;DR"), an LM trained only to predict the next token implicitly learns to *do* those tasks when prompted for them. Concretely: appending `TL;DR:` invokes summarisation behaviour (removing that hint drops the aggregate ROUGE metric by 6.4 points — evidence the natural-language hint *invokes* task-specific behaviour); a translation prompt is seeded with example `english = french` pairs. The GPT-2 page flags that the paper itself **never uses the term "few-shot"** and frames its results as zero-shot — though its translation seeding with example pairs is noted there as a structural precursor to few-shot prompting.

- **[GPT-3](../sources/src-gpt-3-2020.md) — the zero-/one-/few-shot prompting spectrum.** GPT-3 generalises GPT-2's idea into three in-context settings, all *without* weight updates and all contrasted with fine-tuning:
  - **Zero-shot** — instruction only (most convenient, but "the most challenging setting", sometimes "unfairly hard" even for humans).
  - **One-shot** — instruction + a single demonstration (singled out because it "most closely matches the way in which some tasks are communicated to humans").
  - **Few-shot** — instruction + K demonstrations in the context window ("typically set … in the range of 10 to 100", bounded by the context length $`n_{ctx} = 2048`$).

  GPT-3's central empirical finding is that this prompting ability is **emergent with scale**: the gap between zero-, one-, and few-shot performance "often grows with model capacity", so larger models are more proficient in-context learners. The GPT-3 page is explicit that "prompting" is a **post-2020 term, not the paper's own vocabulary** — the paper's own vocabulary is its zero-/one-/few-shot settings and the term "in-context learning."

- **[T5](../sources/src-t5-2019.md) — the explicit task-name prefix.** T5 casts **every** task into a unified text-to-text form: feed text prefixed with the task name, generate text. Its examples are exactly task-prefix prompts — `"translate English to German: That is good."` → `"Das ist gut."`; an MNLI example becomes `"mnli premise: … hypothesis: …"` → `"entailment"`. This is the cleanest illustration in the vault of a *task-prefix prompt*. The crucial qualification (preserved at full force): T5 reaches its results by **fine-tuning** (it found that fine-tuning *all* parameters beats parameter-efficient alternatives), so its prefix specifies the task in the input but is paired with weight updates — it is not the GPT line's frozen-model, no-gradient-update prompting.

## Common confusions
- **Prompting vs [fine-tuning](fine-tuning.md).** Prompting steers a (typically frozen) model through its input text; fine-tuning updates the model's weights on task-specific data. The [GPT-3](../sources/src-gpt-3-2020.md) page is built around this contrast — GPT-3 is applied with "no gradient updates or fine-tuning."
- **Prompting vs [in-context-learning](in-context-learning.md).** Closely related but not identical framings: *prompting* names how the task is specified in the input (instruction, tag, prefix, or worked examples); *in-context learning* is the model's capability of performing the task by conditioning on that context within a forward pass, with no weight updates. They are easily conflated because few-shot prompting and in-context learning describe the same GPT-3 phenomenon from two angles (input-side vs capability-side). For the capability framing, see the [in-context-learning](in-context-learning.md) page.
- **T5's task prefix is *not* a no-weight-update prompt.** Unlike [GPT-2](../sources/src-gpt-2-2019.md)/[GPT-3](../sources/src-gpt-3-2020.md), [T5](../sources/src-t5-2019.md) *fine-tunes* its weights for each downstream task; the `"translate English to German: …"` prefix is the input format of a fine-tuned model, not a frozen-model prompt. Do not read T5's prefixes as evidence that T5 performs tasks without weight updates.
- **GPT-2's "zero-shot" ≠ GPT-3's "few-shot".** GPT-2's results are zero-shot (task specified by a prompt, no labelled examples for most tasks); the term "few-shot" belongs to [GPT-3](../sources/src-gpt-3-2020.md), which places a handful of demonstrations in the prompt. The [GPT-2](../sources/src-gpt-2-2019.md) page warns explicitly against attributing "few-shot" to GPT-2.
- **GPT-3's "few-shot" means *no gradient updates*.** Demonstrations are just text in the prompt; this differs from classical few-shot learning (e.g. MAML), which adapts *weights* on a few examples — a confusion noted on the [GPT-3](../sources/src-gpt-3-2020.md) and [in-context-learning](in-context-learning.md) pages.
- **"Prompting" is a later label.** None of the three papers calls the technique "prompting"; the GPT-3 page records the word as a post-2020 term. Treat "prompting" here as the umbrella name, and the per-paper terms (zero-shot task specification, in-context demonstrations, task prefix) as the grounded vocabulary.

## Connections
- [src-gpt-2-2019](../sources/src-gpt-2-2019.md) (introduces) — zero-shot task specification in natural language (the `TL;DR:` hint, `english = french` seeding); task as part of the input sequence $`p(\text{output}\mid\text{input},\text{task})`$.
- [src-gpt-3-2020](../sources/src-gpt-3-2020.md) (builds-on) — the zero-/one-/few-shot prompting spectrum (instruction + K in-context demonstrations, no gradient updates); prompting works better with scale.
- [src-t5-2019](../sources/src-t5-2019.md) (see-also) — the explicit task-name prefix in a unified text-to-text format (paired with fine-tuning, not a frozen-model prompt).
- [in-context-learning](in-context-learning.md) (see-also) — the capability-side framing of few-shot prompting (conditioning on context, no weight updates).
- [zero-shot](zero-shot.md) (see-also) and [few-shot](few-shot.md) (see-also) — the settings in which prompts are evaluated.
- [fine-tuning](fine-tuning.md) (contrasts-with) — the weight-updating alternative to steering a model via its input.
- [instruction-tuning](instruction-tuning.md) (contrasts-with) — adapting a model to follow instructions by *updating* its weights (the [in-context-learning](in-context-learning.md) page draws this contrast; not directly grounded by these three sources — see Open questions).

## Open questions (declared gaps — not grounded in the three `sources:`)
- **The word "prompting" itself.** None of the three papers uses "prompting" as its own term; the [GPT-3](../sources/src-gpt-3-2020.md) page marks it as post-2020. When and by whom "prompting" became the standard name is **not answerable** from these sources.
- **Prompt engineering and prompt sensitivity.** How prompt wording, example selection, and ordering affect results — and systematic methods for designing prompts — are not treated by these three pages.
- **Instruction tuning** ([instruction-tuning](instruction-tuning.md)) — adapting models to follow natural-language instructions via weight updates (FLAN/InstructGPT-style) — is *not* defined or contrasted by these three sources; the vault's instruction-tuning contrast is drawn from other pages (e.g. LLaVA), not grounded here.
- **Chain-of-thought and other advanced prompting** (reasoning-step prompts, retrieval-augmented prompts, tool-use prompts) are post-2020 developments absent from all three sources.
- **Multimodal prompting** (prompting with images, e.g. interleaved image-text few-shot prompts) is not grounded by these three text-only sources; the vault treats it elsewhere (e.g. on the [in-context-learning](in-context-learning.md) and vision-language pages), not here.
- **Mechanism.** *Why* a frozen model can be steered by its input — and whether few-shot prompting *learns* a task or *recognises* one seen in pre-training — is left open even by [GPT-3](../sources/src-gpt-3-2020.md) itself (§5), and no mechanistic account is grounded by these pages.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- 2026-06-23 — page created at `status: draft` (`/auto-run` item 3). Resolves the [prompting](prompting.md) forward-reference from in-context-learning. Source-grounded in brown2020gpt3, radford2019gpt2, raffel2020t5; verbatim blockquotes omitted (paraphrase + wikilink). Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run audit log.
- 2026-06-25 — promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path (`paper-audit` v0.7.0, ADR 0010). Source-grounding gate **passed** (grounding-id `f215af25bbfa`) + Gate-3 teaching/coherence **passed** (gate3-id `a3bc34b76e27`); cross-model **inherited as `provenance-chain`** from the cited `ai-verified` source pages (no genuine GPT pass — honest-labeling). Audited by the Phase-3 ultracode Workflow `wf_4b5448e6-98e`. Report: `_meta/audit-reports/2026-06-25-prompting-nonsource-audit.md`.

</details>

