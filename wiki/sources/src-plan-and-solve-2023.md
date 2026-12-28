---
title: "Plan-and-Solve Prompting: Improving zero-shot chain-of-thought reasoning by large language models"
type: source
tags: [plan-and-solve, prompting, zero-shot, chain-of-thought, reasoning, LLM, GPT-3, NLP, in-context-learning, math-reasoning]
created: 2026-07-01
last_updated: 2026-12-28
status: cross-verified
sources: [wang2023plansolve]
citation_key: wang2023plansolve
arxiv_id: "2305.04091"
year: 2023
category: agent
architecture_family: other
paradigm: other
key_innovation: "A zero-shot prompting method — Plan-and-Solve (PS), and the more detailed PS+ — that improves on Zero-shot-CoT's 'Let's think step by step' by instructing a frozen LLM to first devise a plan decomposing the task into subtasks and then carry it out, and (in PS+) to 'extract relevant variables and their corresponding numerals' and 'calculate intermediate results'; on GPT-3 (text-davinci-003) with no demonstrations and no training, it consistently beats Zero-shot-CoT across 10 reasoning datasets and approaches 8-shot manual CoT on arithmetic, by reducing calculation and missing-step errors."
lineage: [kojima2022zeroshotcot]
task: zero-shot-reasoning
venue: "ACL 2023; arXiv:2305.04091 (v3, 26 May 2023; cs.CL)"
audit_scope: facts-and-teaching
audited_on: 2026-07-01
audited_by: paper-audit-v0.7.0
cross_model_verified_by: codex(gpt-5.6-sol)
cross_model_verified_on: 2026-08-26
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-07-01, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models (2023)

## TL;DR
**Zero-shot chain-of-thought (Zero-shot-CoT)** — appending "*Let's think step by step*" to a question — makes a large language model show its reasoning, but it still makes three kinds of mistakes (from an error study of 100 GSM8K problems): **calculation errors (7%)**, **missing-step errors (12%)**, and **semantic-misunderstanding errors (27%)**. This paper proposes a better *zero-shot* trigger sentence. **Plan-and-Solve (PS) prompting** replaces "Let's think step by step" with "*Let's first understand the problem and devise a plan to solve the problem. Then, let's carry out the plan and solve the problem step by step.*" — asking the model to **plan before executing**, which targets missing-step errors. **PS+ prompting** adds more detailed instructions — "*extract relevant variables and their corresponding numerals*" and "*calculate intermediate results (pay attention to calculation and commonsense)*" — which targets calculation errors. Both are still **zero-shot** (no demonstration examples, no training); only the trigger sentence changes. On **GPT-3 (text-davinci-003, 175B)** across **10 datasets** in three reasoning families (arithmetic, commonsense, symbolic), **PS+ consistently beats Zero-shot-CoT by a large margin**, matches or exceeds **Zero-shot Program-of-Thought (PoT)** on arithmetic, and reaches an arithmetic average (**76.7%**) close to **8-shot manual CoT (77.6%)** — despite using no hand-crafted examples. The lesson: a more *detailed, structured instruction* in the prompt elicits a higher-quality reasoning process from a frozen LLM.

## 🎓 For the newcomer

- **Intuition** — You have a powerful language model that can "reason out loud" if you ask it to. The simplest way (from a prior paper) is to tack on "*Let's think step by step*." That helps, but the model still trips up: it does arithmetic wrong, skips a necessary step, or misreads the question. This paper's idea is almost embarrassingly simple: **change the sentence you tack on.** Instead of "think step by step," tell the model to *first make a plan, then follow it* — and, in the stronger version, to *explicitly write down the relevant quantities and compute intermediate results carefully*. That's it. No new training, no examples of solved problems — just a more detailed instruction. And it measurably reduces the "skipped a step" and "bad arithmetic" errors, closing much of the gap to methods that *do* hand the model worked examples.
- **Prerequisites** — [language model](../concepts/language-model.md) (predicts the next token); [prompting](../concepts/prompting.md) and [zero-shot](../concepts/zero-shot.md) / [few-shot](../concepts/few-shot.md) and [in-context learning](../concepts/in-context-learning.md) (steering a *frozen* model by what you put in its prompt, with **no weight updates**); [chain-of-thought (CoT) prompting, Wei et al. 2022](src-cot-2022.md) (few-shot: show worked step-by-step examples) and its zero-shot cousin **Zero-shot-CoT** ("Let's think step by step", Kojima et al. 2022) — the method this paper directly improves; [self-consistency](src-self-consistency-2022.md) (sample many reasoning chains, majority-vote the answer — used here as an add-on). The backbone model is [GPT-3](src-gpt-3-2020.md) (the `text-davinci-003` API engine).
- **Analogy** *(analogies — they illuminate, they are not identities)* —
  - **PS/PS+ prompting ↔ a pre-specified analysis plan / structured SOP.** In health-data work, forcing yourself to *write the analysis plan before touching the data* — list the variables, state the steps, then execute — reduces avoidable errors (a forgotten covariate, a mis-ordered step), much as a pre-registered protocol or a STROBE/CONSORT checklist does. PS prompting does the embodied-in-a-sentence version: it makes the model "devise a plan, then carry it out." PS+'s "extract relevant variables and their corresponding numerals" is the model-facing analogue of **explicitly enumerating your analytic variables and their values in a data dictionary before running anything**. *(Disanalogy to flag: a pre-registered protocol is a human governance device with statistical/audit force; PS+ is just a prompt string whose benefit is measured empirically on benchmarks — it neither guarantees nor audits correctness, and the paper shows semantic-misunderstanding errors largely remain.)*
  - **The three error types ↔ an error taxonomy in a QC audit.** Splitting failures into "calculation / missing-step / semantic" and showing which prompt reduces which is like a **root-cause error taxonomy** in a data-QC audit: you categorise the mistakes, then target an intervention at a specific category (PS+ cuts calculation + missing-step; semantic stays). *(This is a framing analogy; the paper's categories are theirs, hand-assigned on a 100-problem sample.)*
- **Why it mattered** — *Within this paper:* it showed that a **carefully-worded zero-shot instruction alone** — no demonstrations, no fine-tuning, no reward model — can close most of the gap to few-shot manual CoT on arithmetic reasoning, and it did so by *diagnosing* Zero-shot-CoT's specific failure modes and writing a trigger sentence aimed at them. *External context, not claimed in this 2023 paper:* "Plan-and-Solve" became a frequently-cited zero-shot reasoning baseline in the CoT-prompting literature, and the *plan-then-execute* decomposition it embodies recurs (in a heavier, agentic form) across the later LLM-planning/agent work this vault's `agent` batch collects.

## Background

By 2022–2023, large language models ([GPT-3](src-gpt-3-2020.md), PaLM, LaMDA) had shown strong performance across NLP tasks, but **multi-step reasoning** (arithmetic word problems, commonsense, symbolic manipulation) remained hard. Two prompting ideas addressed this over a **frozen** model (no fine-tuning — LLMs are typically served as an API with no parameter access):
- **Few-shot chain-of-thought (CoT)** ([Wei et al. 2022](src-cot-2022.md)): prepend a few **hand-crafted** worked examples, each showing intermediate reasoning steps, so the model generates its own steps before the answer. Effective, but it needs manually-written demonstrations per task.
- **Zero-shot-CoT** (Kojima et al. 2022): drop the examples entirely and just append the trigger "*Let's think step by step*" — surprisingly competitive with few-shot CoT, and needs no demonstrations.

This paper starts from a **diagnosis of Zero-shot-CoT**: on a sample of GSM8K arithmetic problems, its errors fall into three buckets — **calculation errors** (arithmetic mistakes), **missing-step errors** (a needed intermediate step is skipped, especially in long problems), and **semantic-misunderstanding errors** (misreading the problem). The paper asks whether a *better zero-shot trigger sentence* — one that makes the model **plan first** and **track intermediate quantities** — can reduce the first two error types, keeping the no-demonstration, no-training advantage of Zero-shot-CoT.

## Method

The setup uses a single **frozen** LLM (GPT-3, `text-davinci-003`, 175B) with **greedy decoding** (temperature 0 = argmax, one output chain by default) — no weight updates anywhere. Like Zero-shot-CoT, the method has **two prompting stages**:

**Step 1 — reasoning generation (§2.1).** Convert the input into a prompt `Q: [X]. A: [T]`, where `[X]` is the problem statement and `[T]` is the trigger instruction. The paper's contribution is what goes in `[T]`:
- **Plan-and-Solve (PS)** replaces Zero-shot-CoT's "Let's think step by step" with:
  > "*Let's first understand the problem and devise a plan to solve the problem. Then, let's carry out the plan and solve the problem step by step.*"

  The two components are **(1) devise a plan** that divides the task into subtasks, and **(2) carry out the plan** — aimed at the *missing-step* errors.
- **PS+** extends PS with more detailed instructions to also attack *calculation* errors: "*extract relevant variables and their corresponding numerals*" (so the model does not ignore relevant information) and "*calculate intermediate results (pay attention to calculation and commonsense)*". The full PS+ trigger (Table 5, prompt 6) is:
  > "*Let's first understand the problem, extract relevant variables and their corresponding numerals, and make a plan. Then, let's carry out the plan, calculate intermediate variables (pay attention to correct numerical calculation and commonsense), solve the problem step by step, and show the answer.*"

**Step 2 — answer extraction (§2.2).** As in Zero-shot-CoT, a second prompt appends the Step-1 output plus an extraction instruction ("*Therefore, the answer (arabic numerals) is*") to pull the final answer out of the generated reasoning text into a scorable form.

**What is and isn't changed.** No demonstration examples are ever added (this stays *zero-shot*), no gradients or parameters change, and the decoding is greedy by default. **Only the trigger sentence `[T]` differs** from Zero-shot-CoT. An optional add-on applies **[self-consistency](src-self-consistency-2022.md)** (sample N=10 chains at temperature 0.7, majority-vote the answer).

## Results

**Model & protocol.** GPT-3 175B via the `text-davinci-003` engine, greedy decoding (temperature 0), accuracy as the metric, following Manual-CoT's evaluation. Baselines: **Zero-shot-CoT** (Kojima et al. 2022), **Zero-shot-PoT** (Program-of-Thought, Chen et al. 2022 — the LLM writes a Python program executed by an interpreter; mainly `code-davinci-002`), **Manual-CoT** (Wei et al. 2022 — 8 hand-crafted examples), and **Auto-CoT** (Zhang et al. 2022 — auto-selected examples). Few-shot demos use 8 examples for MultiArith/GSM8K/AddSub/SingleEq/SVAMP, 4 for AQuA and Last Letters, 7 for CSQA, 6 for StrategyQA.

**Datasets (Table 1) — 10 across three reasoning families** (# samples · avg words · answer type):
- **Arithmetic (6):** GSM8K (1319 · 46.9 · Number), SVAMP (1000 · 31.8 · Number), MultiArith (600 · 31.8 · Number), AddSub (395 · 31.5 · Number), AQuA (254 · 51.9 · Option), SingleEq (508 · 27.4 · Number).
- **Commonsense (2):** CSQA / CommonsenseQA (1221 · 27.8 · Option), StrategyQA (2290 · 9.6 · Yes/No).
- **Symbolic (2):** Last Letter Concatenation (500 · 15.0 · String), Coin Flip (500 · 37.0 · Yes/No).

**Main arithmetic results — Table 2 (accuracy on 6 math datasets, text-davinci-003).**

| Setting | Method | MultiArith | GSM8K | AddSub | AQuA | SingleEq | SVAMP | Average |
|---|---|---|---|---|---|---|---|---|
| Zero-Shot | CoT | 83.8 | 56.4 | 85.3 | 38.9 | 88.1 | 69.9 | 70.4 |
| Zero-Shot | PoT | 92.2 | 57.0 | 85.1 | 43.9 | 91.7 | 70.8 | 73.5 |
| Zero-Shot | **PS** (ours) | 87.2 | 58.2 | 88.1 | 42.5 | 89.2 | 72.0 | 72.9 |
| Zero-Shot | **PS+** (ours) | 91.8 | 59.3 | 92.2 | 46.0 | 94.7 | 75.7 | **76.7** |
| Few-Shot | Manual-CoT | 93.6 | 58.4 | 91.6 | 48.4 | 93.5 | 80.3 | 77.6 |
| Few-Shot | Auto-CoT | 95.5 | 57.1 | 90.8 | 41.7 | 92.1 | 78.1 | 75.9 |

Key readings: (i) **PS+ beats Zero-shot-CoT on every arithmetic dataset** — by ≥5% on all except GSM8K (a 2.9% gain, which the paper suggests *could* be due to GSM8K's greater linguistic complexity). (ii) **PS also beats Zero-shot-CoT** across the board (avg **72.9%**, i.e. 2.5% over CoT's 70.4%). (iii) **PS+ vs PoT**: PS+ wins on 5 of 6 arithmetic datasets (loses only MultiArith); PS wins on 3. (iv) **Zero-shot PS+ (76.7%) approaches 8-shot Manual-CoT (77.6%)** and exceeds Auto-CoT (75.9%) on the arithmetic average — with **no demonstrations** (the paper calls this an "unfair comparison" — it does not state which side the unfairness favours — illustrating that zero-shot prompting *can* rival few-shot CoT).

**Commonsense — Table 3.** Only PS+ is shown (PoT excluded — it does not apply). PS+ beats Zero-shot-CoT on both: **CommonsenseQA 71.9% vs 65.2%**, **StrategyQA 65.4% vs 63.8%**; but underperforms Few-Shot Manual-CoT (78.3 / 71.2).

**Symbolic — Table 4.** **Last Letters: PS+ 75.2%** > Manual-CoT 70.6% > Zero-shot-CoT **64.8%**. **Coin Flip: PS+ 99.6%**, just under Manual-CoT 100.0%, well above Zero-shot-CoT 96.8%. *(Source-internal note: §4.1 prose reports the Last-Letters Zero-shot-CoT number as "65.2%", but Table 4 lists **64.8%**; the page transcribes the table value and flags the discrepancy.)*

**Self-consistency (SC) — Figure 4 (GSM8K, SVAMP; temperature 0.7, N=10).** With SC, PS+ reaches **GSM8K 73.7% / SVAMP 84.4%**, up from **59.3% / 76.3%** without SC, and stays above Zero-shot-CoT+SC (**70.7% / 81.7%**). *(Source-internal note: the §4.2 prose states PS+ "without SC (58.7% and 75.7%)", while Figure 4's bars read 59.3% / 76.3%; the page transcribes the figure values and flags the small discrepancy.)*

**Prompt ablation — Table 5 (trigger-sentence comparison, GSM8K / SVAMP).** 1: "Let's think step by step" (Zero-shot-CoT) 56.4 / 69.9; 2: PoT code prompt (code-davinci-002) 57.0 / 70.8; 3: "Extract variables… then solve the problem step by step" (no plan) 50.5 / 69.5 — *worse than prompt 1*, because it lacks the plan instruction; 4: "extract variables… calculate intermediate variables… solve the problem step by step" 54.8 / 70.8; 5: PS 58.2 / 72.0; 6: PS+ (full) 59.3 / 75.7. Adding plan-design + intermediate-calculation instructions is what helps.

**Error analysis — Table 6 (error-type distribution on 100 GSM8K examples).** Zero-shot-CoT 7% calc / 12% missing / 27% semantic; Zero-shot-PS 7% / 10% / 26%; **Zero-shot-PS+ 5% / 7% / 27%**. PS+ achieves the fewest calculation and missing-step errors; **semantic-misunderstanding errors stay ~unchanged** (a stated limitation). Of the 100 problems, Zero-Shot-CoT answered 46 incorrectly, PS 43, PS+ 39. A separate check found **90 of 100 PS predictions contained a plan**, and a correlation analysis (Figure 5) found variable-definition and plan existence **negatively correlated** with calculation and missing-step errors.

## Figures

*Figures deferred (text-first), consistent with the `agent`-batch precedent ([CoT](src-cot-2022.md), [Self-Consistency](src-self-consistency-2022.md), [ToT](src-tot-2023.md), [Self-Refine](src-self-refine-2023.md), [Zero-Shot Planners](src-zero-shot-planners-2022.md)).* The paper has **5 figures**: **Fig 1** (error analysis of the 46 incorrectly-answered GSM8K problems — the 7% / 12% / 27% calculation / missing-step / semantic split, also in Table 6); **Fig 2** (worked example: GPT-3 with (a) Zero-shot-CoT, (b) PS, (c) answer-extraction prompting — the prompt strings are transcribed in `## Method`); **Fig 3** (worked example contrasting (a) PS vs (b) PS+ on the "Grace weighs 125 pounds…" problem — **PS reaches 497 (wrong); PS+ reaches 623 (correct)**, illustrating PS+ fixing a calculation error); **Fig 4** (self-consistency bar chart — its *self-consistency* values are **not in any table**, so they are transcribed verbatim in `## Results`; the two Zero-shot-CoT without-SC bars do also appear in Table 2); **Fig 5** (a correlation matrix between generated-reasoning features (variable/plan/solution existence) and the three error types — its exact entries are a secondary analysis and are summarised qualitatively in `## Results`, not transcribed). No transcribable *main-result* number is lost by deferral: all accuracy numbers live in the inline Tables 2–6 and the Figure-4 transcription. No `figures_manifest`.

## Key innovation

**A better zero-shot reasoning trigger, derived by diagnosing the previous one's failures.** Two linked ideas: (1) *diagnostic* — Zero-shot-CoT's errors decompose into calculation / missing-step / semantic types, and different prompt instructions can target different types; (2) *methodological* — replacing "Let's think step by step" with a **plan-then-execute** instruction (PS), and further adding **"extract relevant variables and their corresponding numerals" + "calculate intermediate results"** (PS+), reduces missing-step and calculation errors — **with no demonstrations, no fine-tuning, and greedy decoding**. The headline demonstration is that a zero-shot prompt can *approach* few-shot manual CoT on arithmetic (76.7% vs 77.6%) purely by writing a more detailed, structured instruction. The paper is careful to report the **residual semantic-misunderstanding errors** (which the method does *not* fix) rather than a single headline, and to show via an ablation (Table 5) that the *plan* component is load-bearing (a variables-only prompt without a plan is *worse* than plain Zero-shot-CoT).

## Lineage

**Grew out of**

- Kojima, 2022, Large language models are zero-shot reasoners (Zero-shot-CoT) (`kojima2022zeroshotcot`; method; no page here). For: Plan-and-Solve (PS) prompting. Kept: Prompting without examples by one trigger sentence after the question, in two steps: reasoning, then extraction of the answer. Changed: The trigger sentence asks the model first to devise a plan and then to carry it out; PS+ adds detailed instructions. “simply replace 'Let’s think step by step' of Zero-shot-CoT with 'Let’s first understand the problem and devise a plan to solve the problem. Then, let’s carry out the plan and solve the problem step by step' (see Figure 2 (b)).” (PDF p. 2)

**Source not named**

- Devising a plan before solving (the first component of PS prompting): no source; works on planning are only listed in Related Work.

## Connections

- [src-cot-2022](src-cot-2022.md) (uses) Chain-of-thought prompting: Plan-and-Solve takes two of its test tasks, joining last letters and following coin flips, from the chain-of-thought paper. It is also compared with that paper's prompting by hand-made worked examples, which Plan-and-Solve does without.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: Plan-and-Solve uses GPT-3, a language model open to the public through a programming interface, as the model that receives its prompts.
- [src-self-consistency-2022](src-self-consistency-2022.md) (uses) Self-consistency: The paper combines PS+, its more detailed Plan-and-Solve prompt, with self-consistency. The model works out the same problem several times and chooses the answer that appears most often.
- [llm-reasoning](../concepts/llm-reasoning.md) (applies) Reasoning in large language models: The paper gets a language model to reason in steps through the wording of its instruction, without worked examples. The model first plans smaller subtasks and then carries them out.
- [prompting](../concepts/prompting.md) (applies) Prompting: Plan-and-Solve consists of a change in the prompt: in place of the sentence “Let’s think step by step”, the model is asked first to make a plan for the task and then to carry it out.

## Common confusions

- **"Plan-and-Solve" is a *prompting* method, not a planning agent.** The "plan" is a **reasoning plan the model writes in its own text output** ("devise a plan… carry out the plan"), inside a single prompt, to answer a text question. It is **not** an agent that takes actions in an environment (contrast [Zero-Shot Planners](src-zero-shot-planners-2022.md), where a "plan" is a sequence of *admissible environment actions*).
- **PS vs PS+.** **PS** = the plan-then-execute trigger (targets *missing-step* errors). **PS+** = PS *plus* "extract relevant variables and their corresponding numerals" and "calculate intermediate results" (additionally targets *calculation* errors). PS+ is the stronger variant used in most comparisons.
- **Still zero-shot — the change is only the trigger sentence.** No worked examples are added and no parameters change; "zero-shot" here means **no demonstrations / no training** on the task. The only difference from Zero-shot-CoT is the wording of the appended instruction (Table 5 isolates exactly this).
- **The *plan* instruction is what matters, not just "extract variables".** Ablation prompt 3 (extract variables + solve, but **no plan**) scores *below* plain Zero-shot-CoT (50.5% vs 56.4% on GSM8K) — adding variable-extraction *without* the plan instruction hurts. The gains come from combining plan design with intermediate-result instructions (prompts 5–6).
- **It does not fix semantic-misunderstanding errors.** PS+ reduces calculation and missing-step errors but leaves semantic-misunderstanding errors roughly unchanged (Table 6: 27% → 27%) — a limitation the paper states explicitly.
- **Greedy by default; self-consistency is a separate add-on.** The main tables use greedy decoding (1 chain). The self-consistency results (Figure 4) are an *additional* experiment (10 sampled chains, majority vote) — not the default method.

## Glossary terms

- **Plan-and-Solve (PS) prompting** — a zero-shot trigger instructing the LLM to first devise a plan decomposing the task into subtasks, then carry it out step by step ("Let's first understand the problem and devise a plan… Then, let's carry out the plan and solve the problem step by step").
- **PS+ prompting** — PS extended with detailed instructions to "extract relevant variables and their corresponding numerals" and "calculate intermediate results (pay attention to calculation and commonsense)", targeting calculation errors.
- **Zero-shot-CoT** — the predecessor trigger "Let's think step by step" (Kojima et al. 2022): elicits step-by-step reasoning from a frozen LLM with no demonstration examples.
- **The three error types** — the failure taxonomy of Zero-shot-CoT on GSM8K: **calculation errors** (arithmetic mistakes), **missing-step errors** (a needed intermediate step skipped), **semantic-misunderstanding errors** (misreading the problem).
- **Program-of-Thought (PoT)** — a baseline where the LLM writes a Python program (mainly with `code-davinci-002`) executed by an interpreter to compute the answer, separating computation from reasoning.
- **Answer-extraction prompting** — the Step-2 prompt ("Therefore, the answer (arabic numerals) is") that pulls the final answer out of the generated reasoning text into a scorable form.
- **text-davinci-003** — the GPT-3 (175B) API engine used as the backbone; greedy decoding at temperature 0. *(Strictly an instruction-tuned GPT-3.5-series / InstructGPT-lineage descendant of the Brown et al. 2020 GPT-3, not the raw 2020 model — the paper calls it "GPT-3" and this page follows that usage; the frozen-model, no-weight-update framing holds either way.)*

## Quotes

- "To address the issue of Zero-shot-CoT caused by missing reasoning steps, we propose Plan-and-Solve (PS) Prompting. It consists of two components: first, devising a plan to divide the entire task into smaller subtasks, and then carrying out the subtasks according to the plan." (§1 Introduction)
- "we simply replace 'Let's think step by step' of Zero-shot-CoT with 'Let's first understand the problem and devise a plan to solve the problem. Then, let's carry out the plan and solve the problem step by step'." (§1 Introduction)
- "the experimental results over GPT-3 show that our proposed zero-shot prompting consistently outperforms Zero-shot-CoT across all datasets by a large margin, is comparable to or exceeds Zero-shot-Program-of-Thought Prompting, and has comparable performance with 8-shot CoT prompting on the math reasoning problem." (Abstract)
- "the proposed plan-and-solve prompting can help address the calculation errors and missing-reasoning-step errors, but the semantic misunderstanding errors still remain." (§7 Limitations)

## Open Questions

- **Is the benefit specific to `text-davinci-003`, or does it generalise — and at what manual cost?** The paper's §7 limitations note both that **designing the trigger prompt takes manual effort** ("we need to carefully design the prompts") and that GPT-3 models are **"sensitive to the expressions in prompts"**, and it evaluates only one backbone. How much of the PS+ gain survives on other/smaller/newer models (where the pre-trained instruction-following ability differs), and how much prompt-engineering effort must be re-spent per model?
- **Why does variable-extraction *without* a plan hurt (prompt 3 < Zero-shot-CoT)?** The plan instruction seems to be the load-bearing component; the mechanism by which "extract variables" alone degrades performance is asserted (no plan) but not deeply explained.
- **Semantic-misunderstanding errors are untouched.** PS+ leaves the largest error category (~27%) roughly unchanged. The paper defers "how to address semantic misunderstanding errors by prompting" to future work — what prompt structure, if any, targets *comprehension* rather than execution?
- **Relevance to the owner's domain (bridge note):** The transferable idea is that **an explicit "plan-then-execute, and enumerate your variables" instruction reduces a specific, categorisable class of execution errors** — structurally the same discipline as a **pre-specified statistical analysis plan / data dictionary** that forces you to list variables and steps before running an analysis. If one uses an LLM to *assist* an analysis or code-generation task (e.g. drafting a data-cleaning pipeline), a PS+-style prompt ("first list the variables and their definitions, devise the cleaning plan, then execute step by step, paying attention to edge cases") is a plausible way to cut "skipped-a-step" and "miscalculated" errors. **Caveat (this paper's own lesson):** it does *not* fix *semantic* errors — i.e. it will not stop the model from **misunderstanding the research question or the variable semantics** — so, exactly as in the paper, the comprehension/validity check still needs a human or an external rule, not a better trigger sentence. A candidate `wiki/concepts/` bridge page: "structured 'plan-then-execute' prompting to reduce execution errors (from Plan-and-Solve to analysis-plan discipline)."

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-07-01 — **Ingested** from `raw/papers/src-plan-and-solve-2023.pdf` → `draft` (category `agent`, architecture `other`, paradigm `other`). The sixth `agent`-batch (batch 2) page and the second "planning" entry, immediate successor to [Zero-Shot Planners](src-zero-shot-planners-2022.md); a zero-shot prompting descendant of [CoT](src-cot-2022.md) over the frozen [GPT-3](src-gpt-3-2020.md) backbone, using [self-consistency](src-self-consistency-2022.md) as an optional add-on. `citation_key` `wang2023plansolve` (first author Lei Wang, Singapore Management University; `arxiv_id` 2305.04091 verified from the PDF + arXiv abs title-match); `year` `2023`; `venue` **"ACL 2023"** (confirmed first-party from the arXiv Comments field via WebFetch — not over-asserted to "Long Papers"). `lineage: [wei2022chain, brown2020gpt3]` — CoT is the paradigm PS/PS+ extend into a zero-shot plan-structured trigger; GPT-3 (`text-davinci-003`) is the frozen backbone. Figures deferred (text-first, per the agent-batch precedent) — the paper's 5 figures carry no lost *main-result* content: Figure 4's self-consistency values (the only figure-only numbers) are transcribed verbatim in `## Results`. Tier-1 light review 8/8 pass (both Table 1 and the headline Table 2 had `-layout` last-column/row displacement → reconstructed and cross-validated against Table 5 + prose averages, then visually confirmed via PDF render pp.4–6).
- 2026-07-01 — **`draft → audit-passed`** (Gate 1+2 substantive adversarial + genuine cross-model; audit-id `0428p42p`; report `_meta/audit-reports/2026-07-01-0428-src-plan-and-solve-2023.md`). Gate 1 = 7 fresh-spawn Opus theme-rounds R1–R7 + V-round → **0 Critical / 0 Major / ~10 Minor** → first-pass **passed** on substance (R1/R7 independently re-rendered PDF pp.4–6 and confirmed the Table-1 + Table-2 `-layout` reconstructions). FIX-1 = 7 prose/metadata edits (zero source numbers touched): removed an unsupported "in PS+'s favour" gloss on the "unfair comparison"; restored the paper's "could be due to" hedge on the GSM8K gain; surfaced the §7 prompt-design-effort limitation; tightened the Fig-4 "not in any table" claim; fixed the self-consistency External-bucket + `builds-on`→`relates-to` typing; corrected `venue` from arXiv-only to "ACL 2023". Gate 2 = genuine cross-model GPT-5 (`codex exec -m gpt-5.5`, smoke `MODEL=GPT-5`) → **`verified=38 mismatch=0 extraction-suspect=2 not-in-source=0` → CLEAN**. The 2 EXTRACTION-SUSPECT (Table-1 sizes + answer-types, `-layout`-displaced) were **blind-adjudicated** by a context-less Opus witness against the PDF p.5 render → legibility-clear, **resolved-in-favour** (reconciliation invariant satisfied). Final verdict **passed** (0C/0M residual).
- 2026-07-01 — **`audit-passed → ai-verified`** (Gate 3 teaching/coherence/lineage; gate3-id `0448p42p`; report `_meta/audit-reports/2026-07-01-0448-src-plan-and-solve-2023-gate3.md`). 3 fresh-spawn Opus lenses (teaching-accuracy / links-lineage / cross-page-coherence) → **0 Critical / 0 Major residual**. Lens C's 1 Major-borderline (the `## Lineage` + `## Glossary` mentions tied `text-davinci-003` to "Brown et al., 2020" without the InstructGPT-lineage caveat the sibling [CoT](src-cot-2022.md) page carries) + Lens A's 1 Minor (a PoT-scope imprecision in `## TL;DR`) were fixed in **FIX-1** (3 prose-only edits, no source number touched). Lens A's 2nd Minor — a quotation it believed was a paraphrase — was **adjudicated a false positive and rejected**: source re-verification showed "*calculate intermediate results (pay attention to calculation and commonsense)*" is **verbatim from §2.1** (extract L93–96), a different sentence from the Table-5 full trigger quoted in `## Method`; altering it would have violated the academic-integrity ABSOLUTE rule. Lens B returned 0 findings (all `[[links]]`, the lineage array, and typed Connections verbs resolve/correct). No contradiction with any trusted page (no `## Knowledge Conflict` block). Five AI-audit fields preserved; `ai-verified` is the autonomous loop's ceiling reached by AI audit alone (§0; `canonical` = an optional later human-review step).

</details>

