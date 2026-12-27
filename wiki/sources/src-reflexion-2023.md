---
title: "Reflexion: Language agents with verbal reinforcement learning"
type: source
tags: [Reflexion, LLM, agent, RL, self-reflection, memory, reasoning, decision-making, code-generation, prompting, NLP]
created: 2026-07-01
last_updated: 2026-12-27
status: cross-verified
sources: [shinn2023reflexion]
citation_key: shinn2023reflexion
arxiv_id: "2303.11366"
year: 2023
category: agent
architecture_family: other
paradigm: other
key_innovation: "Verbal reinforcement learning — instead of updating model weights, a Reflexion agent converts sparse scalar/binary task feedback into a natural-language self-reflection, stores it in an episodic memory buffer, and prepends that reflective text to a frozen LLM's context on the next trial, so the agent learns from its own mistakes across attempts; realised as three modular models (Actor, Evaluator, Self-Reflection) and shown to lift a ReAct/CoT agent on sequential decision-making (ALFWorld +22% absolute), reasoning (HotPotQA +20%), and code generation (91% pass@1 on HumanEval Python, above GPT-4's 80%)."
lineage: [brooks2022icpi]
task: language-agent-self-improvement
venue: "arXiv:2303.11366 (in-hand v4, 10 Oct 2023, cs.AI; footer 'Preprint. Under review.' — no publication venue is stamped in the source)"
audit_scope: facts-and-teaching
audited_on: 2026-07-01
audited_by: paper-audit-v0.7.1
cross_model_verified_by: codex(gpt-5.5)
cross_model_verified_on: 2026-07-01
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-07-01, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Reflexion: Language Agents with Verbal Reinforcement Learning (2023)

## TL;DR
Reflexion lets a language-model agent improve across repeated attempts at a task **without any weight updates**. After a failed trial, the agent converts the environment's sparse feedback — a success/fail bit or a scalar score — into a written **self-reflection** (a few sentences diagnosing what went wrong and what to try next) and stores it in an **episodic memory** that is prepended to its context on the next trial. This "verbal reinforcement" turns a scalar reward into an actionable, human-readable "semantic gradient". Built from three modular pieces — an **Actor** that acts, an **Evaluator** that scores, and a **Self-Reflection** model that writes the lessons — Reflexion improves a ReAct/CoT agent on sequential decision-making (ALFWorld, +22% absolute), reasoning (HotPotQA, +20%), and code generation, reaching **91% pass@1 on HumanEval, above GPT-4's 80%**.

## 🎓 For the newcomer

- **Intuition.** An LLM agent that fails a task normally gets, at best, a bare "fail" signal — not enough to know *why* it failed or *what to change*. Traditional reinforcement learning would use that signal to nudge millions of weights over many episodes (slow, expensive, and it fine-tunes a giant model). Reflexion's trick is to keep the model **frozen** and let it **talk to itself**: after a failed attempt the model writes a short paragraph — *"I looked for the mug before the desklamp; next time I should find the desklamp first"* — and that paragraph is pasted into its prompt on the next try. The scalar "fail" has become a sentence of concrete advice. Because the advice accumulates in a small **memory buffer**, the agent gets steadily better over a handful of tries, the way a person reflects on a mistake before attempting the same problem again.
- **Prerequisites.** [Large language models](../concepts/language-model.md) and [in-context learning](../concepts/in-context-learning.md); [prompting](../concepts/prompting.md) and [few-shot prompting](../concepts/few-shot.md); [ReAct](src-react-2022.md) (the reason–act–observe agent Reflexion uses as its **Actor**) and [chain-of-thought prompting](src-cot-2022.md) (the other Actor, and the prompt used to generate unit tests); [Self-Refine](src-self-refine-2023.md) (a concurrent single-generation self-improvement method Reflexion contrasts with); and the reinforcement-learning notions of a **policy** (what action to take in a state), a **reward** (a score for how well you did), and **credit assignment** (figuring out *which* earlier action caused the bad outcome).
- **Analogy (this is an analogy, not an identity).** Reflexion's loop is close to a clinician's **audit-and-feedback / morbidity-and-mortality (M&M) review**. A bare outcome — "the case went badly" (≈ the scalar reward) — is not itself actionable; what actually changes future practice is writing up *why* it went wrong and *what to do differently* (the self-reflection), keeping those write-ups in a personal case-log (the episodic memory), and re-reading them before the next similar case. Ordinary gradient-based RL is more like silently re-tuning your instincts over hundreds of cases without ever articulating a lesson — powerful, but opaque and slow; Reflexion makes the "lesson learned" **explicit, written, and re-readable**. (The analogy is loose: the reflection is generated by the agent itself — its own Self-Reflection component, not an independent external reviewer — and there is no formal guarantee of success.)
- **Why it mattered.** Reflexion is one of the canonical **self-improving LLM-agent** patterns. It showed that a frozen model can "learn" from trial and error purely through language — no fine-tuning, no gradient — by turning feedback into memory. That made iterative self-correction cheap, lightweight, and interpretable, and the "reflect on the failure, retry with the lesson in context" loop became a standard building block of later agent frameworks. It also produced an attention-grabbing result: beating GPT-4's HumanEval score by *wrapping* GPT-4 in the loop rather than training anything new.

## Background
By early 2023, LLM-based agents — [ReAct](src-react-2022.md) [30], SayCan [1], Toolformer [22], [HuggingGPT](src-hugginggpt-2023.md) [23], generative agents [19], and WebGPT [17] — could generate text and `actions` that call APIs and execute in an environment. But because they rely on massive models, they were "taught" almost entirely through **in-context examples**: the usual way to improve a policy, reinforcement learning with gradient descent, requires substantial compute, time, and training samples plus expensive fine-tuning. The paper's question is whether an agent can learn from its **own** trial-and-error quickly, *without* weight updates.

Generating a *useful* reflection is itself hard: it requires understanding where the model made its mistake (the **credit assignment problem** [25], Sutton & Barto) and the ability to summarise an actionable insight. Reflexion explores three ways to get the feedback signal — simple binary environment feedback, pre-defined heuristics for common failure cases, and self-evaluation (LLM binary classification for decision-making, or self-written unit tests for programming) — and in every case the signal is amplified into a natural-language experience summary stored in long-term memory.

Related self-improvement work was close but partial. **Self-Refine** [15] (Madaan et al., 2023) iteratively refines a *single* generation via self-feedback but is "limited to single-generation reasoning tasks"; Pryzant et al. [21] do a similar prompt-optimisation but also single-generation; Paul et al. [20] fine-tune a *critic* model for intermediate feedback; Xie et al. [27] use self-evaluation-guided stochastic beam search; Kim et al. [10] use a retry pattern with *no* evaluation step; Goodman [9] does a qualitative optimisation step. On the programming side, **AlphaCode** [14] scores generations on hidden tests, **CodeT** [5] uses self-generated unit tests, **Self-Debugging** [7] and **CodeRL** [12] debug against an execution environment — but AlphaCode/Self-Debugging/CodeRL "rely upon ground truth test cases that invalidate pass@1 eligibility" and none use self-reflection to bridge error identification and code improvement; CodeT avoids hidden tests but has no self-learning step. Reflexion's self-positioning tables (§2) frame it as the *only* listed reasoning/decision-making method combining self-refinement, hidden constraints, decision-making, binary reward **and memory**, and the *only* programming method combining test execution, debugging, self-generated tests, multiple languages **and self-reflection**.

## Method

**Three modular models.** Reflexion is built from three distinct models (§3):
- The **Actor** $`M_a`$ is an LLM prompted to generate the text and actions conditioned on the state observations. Analogous to policy-based RL, it samples an action/generation $`a_t`$ from the current policy $`\pi_\theta`$ at time $`t`$ and receives an observation $`o_t`$. The authors instantiate the Actor with **Chain-of-Thought** [26] and **ReAct** [30]. A **memory** component $`mem`$ supplies additional context (an adaptation inspired by Brooks et al.'s *in-context policy iteration* [3]).
- The **Evaluator** $`M_e`$ takes a generated trajectory and computes a reward score reflecting its performance. Because value/reward functions over *semantic* spaces are hard to define, several variants are used: **exact-match (EM) grading** for reasoning, **pre-defined heuristic functions** for decision-making, and (a variant) **an LLM itself as the Evaluator** for decision-making and programming.
- The **Self-Reflection** model $`M_{sr}`$, an LLM, is the heart of the method: given a sparse reward (e.g. a binary success/fail), the current trajectory, and the persistent memory $`mem`$, it generates a nuanced, specific **verbal self-reflection** — far more informative than a scalar — which is stored in $`mem`$. For instance, from a failure it can infer that a specific action $`a_i`$ led to subsequent incorrect actions $`a_{i+1}, a_{i+2}`$, verbally state that it should have taken a different action $`a'_i`$ (yielding $`a'_{i+1}, a'_{i+2}`$), and store that experience for later trials.

**The policy and the loop (Algorithm 1).** The policy is $`\pi_\theta(a_i\mid s_i)`$ with $`\theta=\{M_a, mem\}`$ — i.e. the "policy" is the **Actor LLM together with its memory**, not a set of trainable weights. The Reflexion process is an iterative optimisation:
1. First trial: the Actor produces trajectory $`\tau_0`$; the Evaluator produces a scalar $`r_t = M_e(\tau_0)`$; the Self-Reflection model produces $`sr_0`$ from the set $`\{\tau_0, r_0\}`$; set $`mem \leftarrow [sr_0]`$; $`t=0`$.
2. Loop while the Evaluator does not deem $`\tau_t`$ correct *and* $`t < \text{max trials}`$: generate $`\tau_t = [a_0, o_0, \dots, a_i, o_i]`$ using $`\pi_\theta`$; evaluate $`\tau_t`$ using $`M_e`$; generate self-reflection $`sr_t`$ using $`M_{sr}`$; append $`sr_t`$ to $`mem`$; increment $`t`$.

The scalar $`r_t`$ "is only a scalar reward for trial $`t`$"; the Self-Reflection step is what amplifies it into a form an LLM can act on. Memory is bounded by a maximum number of stored experiences $`\Omega`$ (**usually set to 1–3**) to stay within the LLM's context limit.

**Short- vs long-term memory.** The **trajectory history** is short-term memory; the **Self-Reflection outputs** are long-term memory. At inference the Actor conditions on both — context that is specific to the moment but also "influenced by lessons learned over several trials" — which the paper calls a key advantage of Reflexion over other LLM action-choice works.

**Advantages and disadvantages (vs traditional RL).** Reflexion is (1) lightweight, requiring no LLM fine-tuning; (2) able to give more nuanced feedback (e.g. targeted action changes) than scalar/vector rewards, which are hard to do accurate credit assignment with; (3) a more explicit, interpretable episodic memory over prior experiences; and (4) a more explicit source of hints for future actions. Its disadvantages: it relies on the LLM's self-evaluation (or heuristic) ability, and it has **no formal guarantee of success**.

## Results
All numbers below are transcribed verbatim from the paper. **Tables 1–5 were visually verified against the rendered PDF** (pp.7, 8, 12), because the `-layout` text extraction row-displaces their columns.

**Headline.** Across all three task families, Reflexion improves over strong baselines by an **absolute 22% on ALFWorld** (in 12 iterative learning steps), **20% on HotPotQA**, and **as much as 11% on HumanEval** (§1). The abstract's flagship number: **91% pass@1 on HumanEval, surpassing the previous state-of-the-art GPT-4 that achieves 80%.**

**Decision-making — ALFWorld (§4.1).** ALFWorld is a suite of text-based environments (built on TextWorld [8]) with 6 task types; following Yao et al. [30], the agent runs in **134 environments**, using **ReAct** as the action generator and **GPT-3** as the LLM with the same 2 domain-specific few-shot trajectories as ReAct. Two self-evaluation techniques are used: LLM natural-language classification and a hand-written **heuristic** (self-reflect if the agent repeats the same action + response for **more than 3 cycles**, *or* if it takes **more than 30 actions** in one environment). Memory is truncated to the **last 3 self-reflections**. *Result:* **ReAct + Reflexion completes 130 out of 134 tasks**, and keeps learning over **12 consecutive trials**; the ReAct-only baseline's performance increase halts between trials 6 and 7 and converges at a **22% hallucination rate** with no sign of long-term recovery.

**Reasoning — HotPotQA (§4.2).** HotPotQA [28] is a Wikipedia-based dataset of **113k question-answer pairs** requiring multi-hop reasoning over supporting documents. Two setups: **Reflexion + CoT** for reasoning-only ($`Q\to A`$ and $`Q, C_{gt}\to A`$, where $`C_{gt}`$ is the ground-truth context, 6-shot), and **Reflexion + ReAct** for holistic QA (Wikipedia-API retrieval, 2-shot); self-reflection is 2-shot; grading is exact-match with temperature 0.7 and memory size 3. *Result:* Reflexion outperforms all baselines by significant margins; the ReAct-only, CoT-only, and CoT(GT)-only baselines **fail to probabilistically improve on any tasks** across trials. The CoT(GT) agent (given ground truth) still cannot correctly infer **39% of questions**, but Reflexion helps the agent correct its mistakes *without* access to the ground-truth answer, improving accuracy by **14%**. An ablation on 100 questions (Fig 4) shows **self-reflection adds an 8% absolute boost over episodic-memory (EPM)** learning alone — evidence that refinement-only approaches are weaker than self-reflection-guided refinement.

**Programming — HumanEval / MBPP / LeetcodeHardGym (§4.3).** Python and Rust code writing on MBPP [2], HumanEval [6], and the paper's new **LeetcodeHardGym** (40 Leetcode "hard"-rated questions released *after October 8, 2022*, GPT-4's pre-training cutoff, across 19 programming languages). Rust versions use **MultiPL-E** [4] to translate Python benchmarks (MultiPL-E covers 18 other languages). Because the agent uses **self-generated unit tests** (CoT-prompted, filtered for a valid AST, sampling up to **6 tests**) rather than ground-truth tests, Reflexion is **eligible for pass@1 reporting**; the max memory here is **1 experience**.

*Table 1 — Pass@1 accuracy (base strategy = a single code-generation sample; instruction-based models are zero-shot):*

| Benchmark + Language | Prev SOTA Pass@1 | SOTA Pass@1 | Reflexion Pass@1 |
|---|---|---|---|
| HumanEval (PY) | 65.8 (CodeT [5] + GPT-3.5) | 80.1 (GPT-4) | **91.0** |
| HumanEval (RS) | – | 60.0 (GPT-4) | **68.0** |
| MBPP (PY) | 67.7 (CodeT [5] + Codex [6]) | **80.1 (GPT-4)** | 77.1 |
| MBPP (RS) | – | 70.9 (GPT-4) | **75.4** |
| Leetcode Hard (PY) | – | 7.5 (GPT-4) | **15.0** |

Reflexion sets a new SOTA on every benchmark for Python and Rust **except MBPP Python** (where GPT-4's 80.1 beats Reflexion's 77.1 — bold marks the winner).

*Table 2 — Overall accuracy and test-generation quality* (TP: unit tests pass, solution pass; FN: unit tests fail, solution pass; FP: unit tests pass, solution fail; TN: unit tests fail, solution fail). For Rust, HumanEval = the hardest 50 problems translated with MultiPL-E:

| Benchmark + Language | Base | Reflexion | TP | FN | FP | TN |
|---|---|---|---|---|---|---|
| HumanEval (PY) | 0.80 | **0.91** | 0.99 | 0.40 | 0.01 | 0.60 |
| MBPP (PY) | **0.80** | 0.77 | 0.84 | 0.59 | 0.16 | 0.41 |
| HumanEval (RS) | 0.60 | **0.68** | 0.87 | 0.37 | 0.13 | 0.63 |
| MBPP (RS) | 0.71 | **0.75** | 0.84 | 0.51 | 0.16 | 0.49 |

The MBPP-Python shortfall is traced to **flaky self-generated tests**: the false-positive test-execution rate — $`P(\text{not pass@1 generation correct}\mid \text{tests pass})`$ — is **16.3% for MBPP Python** versus a mere **1.4% for HumanEval Python**, so MBPP's invalid test suites cause premature invalid submissions. (In the analysis text the paper states the two baseline pass@1 accuracies as "82% and 80%" for HumanEval / MBPP Python — slightly higher than Table 2's Base column of 0.80 / 0.80; both figures are reported as the paper gives them.) The paper notes **false negatives are preferred over false positives**: a FN (tests fail on correct code) can be recovered by self-reflection keeping the original code, whereas a FP (tests pass on wrong code) triggers a premature wrong submission.

*Table 3 — Ablation of the two components* (GPT-4 base model, HumanEval Rust, 50 hardest problems):

| Approach | Test Generation | Self-reflection | Pass@1 (Acc) |
|---|---|---|---|
| Base model | False | False | 0.60 |
| Test generation omission | False | True | 0.52 |
| Self-reflection omission | True | False | 0.60 |
| **Reflexion** | True | True | **0.68** |

Omitting **test generation** *hurts* (0.52 vs 0.60 baseline): without unit tests the agent cannot tell whether its current implementation is correct, so it never returns early and makes harmful edits. Omitting **self-reflection** does *not* improve over baseline (0.60): test generation + compilation catch syntax/logic errors, but the code fixes do not reflect those indications — evidence that "blind trial and error debugging techniques without self-reflection" is ineffective on hard tasks.

*Table 4 — Weak-model check* (starchat-beta [13] on HumanEval Python, avg/std over 8 trials): Baseline 0.26 (std 0.00481), Reflexion 0.26 (std 0.00305). On a weak model Reflexion gives **no improvement** — "the ability to specify self-corrections is an emergent quality of stronger, larger models" (Appendix A).

*Table 5 — Reflexion across models* (100 HotPotQA, baseline → Reflexion accuracy): CoT(GT)+text-davinci-003 0.60→**0.77**; CoT(GT)+gpt-3.5-turbo 0.57→**0.71**; CoT(GT)+gpt-4 0.68→**0.80**; ReAct+text-davinci-003 0.30→**0.55**; ReAct+gpt-3.5-turbo 0.26→**0.38**; ReAct+gpt-4 0.39→**0.51** — Reflexion improves every model/agent combination.

**Where Reflexion fails — WebShop (Appendix B.1).** A 2-shot ReAct + Reflexion agent tested on **100 WebShop [29] environments** shows no improvement after only **4 trials** (the runs are terminated early), and the agent stops producing helpful self-reflections. The paper concludes Reflexion "is unable to solve tasks that require a significant amount of diversity and exploration" — WebShop's e-commerce search needs very diverse, creative behaviour to escape local minima.

## Figures
*Figures deferred (text-first), consistent with the `agent`-batch precedent ([CoT](src-cot-2022.md), [Self-Consistency](src-self-consistency-2022.md), [ToT](src-tot-2023.md), [Self-Refine](src-self-refine-2023.md), [Zero-Shot Planners](src-zero-shot-planners-2022.md), [Plan-and-Solve](src-plan-and-solve-2023.md), [RAP](src-rap-2023.md), [ReAct](src-react-2022.md)).* The paper has **7 figures**: **Fig 1** (a multi-panel schematic showing a Reflexion agent solving one decision-making, one programming, and one reasoning example, annotated with the evaluation types — binary reward, rule/LM-heuristic, self-generated unit tests — and the reflection/next-trajectory rows; example trajectories, no transcribable metrics); **Fig 2** ((a) the block diagram of Reflexion — Actor/Evaluator/Self-Reflection/Environment/Memory — and (b) the reinforcement algorithm, i.e. Algorithm 1, transcribed in `## Method`); **Fig 3** ((a) ALFWorld cumulative-solved curves across 134 tasks for Heuristic vs GPT self-evaluation; (b) classification of ALFWorld failures — the 22% ReAct-only hallucination rate is quoted in `## Results`; curve values are figure-only); **Fig 4** (HotPotQA curves — (a) Reflexion ReAct vs Reflexion CoT, (b) Reflexion CoT(GT) reasoning-only, (c) the episodic-memory ablation; per-point values figure-only, summarised qualitatively); **Fig 5** (an ALFWorld example trajectory that fails via inefficient planning, then succeeds after the reflection — example, no metrics); **Fig 6** (WebShop curves — ReAct + Reflexion fails to significantly outperform ReAct over 100 requests; figure-only); **Fig 7** (a HotPotQA example where self-reflection fixes the search strategy across two trials — example, no metrics). All quantitative results live in the inline **Tables 1–5** (`## Results`), each visually confirmed against the rendered PDF; the figure curves (Figs 3/4/6) hold only figure-only per-point values that appear in no table and are captured relationally in `## Results`, so no verbatim-transcribable number is lost by deferral. No `figures_manifest` (figures not extracted this pass).

## Key innovation
The single idea: **replace the numeric gradient of reinforcement learning with a linguistic one.** A Reflexion agent converts sparse feedback into a written self-reflection and accumulates those reflections in an episodic memory that conditions a **frozen** LLM on later trials — "reinforcing" the agent "not by updating weights, but instead through linguistic feedback". The paper frames this as parameterising "a policy as an agent's memory encoding paired with a choice of LLM parameters": learning lives in the *text of the memory*, not in the weights. This makes self-correction lightweight (no fine-tuning), able to carry nuanced targeted feedback (rather than a scalar), interpretable (the memory is human-readable), and a source of explicit hints — at the cost of relying on the LLM's own self-evaluation and offering no formal success guarantee. A secondary contribution is the **LeetcodeHardGym** benchmark (40 post-GPT-4-cutoff "hard" Leetcode problems, 19 languages).

## Lineage

**Grew out of**

- Brooks, 2022, In-context policy iteration (`brooks2022icpi`; idea; no page here). For: Reflexion framework. Kept: improving a policy through what stands in the context of the model instead of through its weights. Changed: the context is filled with the agent's own verbal reflections on failed trials, kept in a memory. “In addition, we also add a memory component mem that provides additional context to this agent. This adaption was inspired by Brooks et al. \[3\], who suggest a policy iteration approach using in-context learning.” (PDF p. 4)

**Source not named**

- LeetcodeHardGym: the paper names no earlier environment from which its design was taken.
- Self-reflection: the paper calls it an emergent property of language models and names no single source for it.

**Led to**

- [LATS](src-lats-2023.md) (method)
- [ARIS](src-aris-2026.md) (idea)

## Connections

- [src-cot-2022](src-cot-2022.md) (uses) Chain-of-thought prompting: Reflexion uses chain-of-thought prompting to work through reasoning step by step and to generate tests for code. The paper also compares Reflexion with chain-of-thought prompting alone.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: In its experiments with household tasks in a text-based environment, Reflexion runs its agents on GPT-3 as the language model.
- [src-react-2022](src-react-2022.md) (uses) ReAct: Reflexion uses ReAct, which lets a language model alternate between reasoning and acting, as one of the actors that generate its actions. ReAct without self-reflection is the baseline it is compared with.
- [src-self-refine-2023](src-self-refine-2023.md) (compares-with) Self-Refine: Reflexion describes Self-Refine as revising an individual response through repeated feedback from the model itself. Reflexion keeps the model’s written reflections across attempts so they can guide later decisions.
- [in-context-learning](../concepts/in-context-learning.md) (applies) In-context learning: Reflexion improves an agent without changing the weights of its language model: lessons from failed trials are written as text and added to the context that the model reads in the next trial.
- [language-model](../concepts/language-model.md) (applies) Language model: Reflexion is a method for agents built on large language models: one model acts, and a language model also writes the verbal reflections from which the agent learns in later trials.
- [few-shot](../concepts/few-shot.md) (related) Few-shot learning: Reflexion gives its language models a few worked examples in the prompt, both for solving the tasks and for writing the self-reflections.
- [prompting](../concepts/prompting.md) (related) Prompting: Reflexion prompts its actor to produce text and actions. Its prompts for ReAct and for writing self-reflections include worked examples.
- [llm-agent-lineage](../lineages/llm-agent-lineage.md) (treated-in) Lineage of language-model agents: Shows the descent of this work among related ones.
- [src-aris-2026](src-aris-2026.md) (led-to) ARIS: A later paper whose core contribution grew out of this one.
- [src-lats-2023](src-lats-2023.md) (led-to) LATS: A later paper whose core contribution grew out of this one.
- [src-ai-research-automation-2026](src-ai-research-automation-2026.md) (later-work) The AI Scientist: A later paper that takes something from this work into its own.
- [src-gpt-4v-2023](src-gpt-4v-2023.md) (later-work) GPT-4V: A later paper that takes something from this work into its own.
- [src-metagpt-2023](src-metagpt-2023.md) (later-work) MetaGPT: A later paper that sets itself beside this work.
- [src-toolgen-2024](src-toolgen-2024.md) (later-work) ToolGen: A later paper that sets itself beside this work.
- [src-tot-2023](src-tot-2023.md) (later-work) Tree of Thoughts: A later paper that mentions this work.

## Common confusions
- **Reflexion vs. Self-Refine.** Both use an LLM's self-feedback, but Self-Refine ([src-self-refine-2023](src-self-refine-2023.md)) refines *one* generation in place and is "limited to single-generation reasoning tasks"; Reflexion adds a **persistent episodic memory** of reflections that carries across *whole trials* and works on multi-step decision-making, coding, and reasoning.
- **"Verbal reinforcement learning" is not gradient RL.** No weights are updated. The "policy" is the frozen LLM **plus its memory text** ($`\theta = \{M_a, mem\}`$); "learning" is the growth of the written reflections in the memory buffer. (This is why the page's `paradigm` is `other`, not `reinforcement-learning` — the RL vocabulary is conceptual, the mechanism is in-context.)
- **Reflexion vs. ReAct.** ReAct ([src-react-2022](src-react-2022.md)) is the *inner* loop — one trajectory of reason→act→observe. Reflexion is the *outer* loop across trials that adds an Evaluator and a Self-Reflection model plus memory. Reflexion **uses ReAct as its Actor**, so they compose rather than compete.
- **"Reflexion beats GPT-4 (91% vs 80%)."** This is GPT-4 *wrapped in the Reflexion loop* versus GPT-4 answering once — not a new, stronger base model. On a *weak* base model (starchat-beta) Reflexion gives no gain at all (Table 4).
- **pass@1 eligibility.** Reflexion's unit tests are **self-generated** (not ground-truth), so it is pass@1-eligible; AlphaCode/Self-Debugging/CodeRL rely on ground-truth test cases that "invalidate pass@1 eligibility".
- **False positive vs. false negative (code gen).** FN = tests fail on correct code (recoverable — reflection can keep the original code); FP = tests pass on wrong code (harmful — triggers a premature invalid submission). Reflexion *prefers* FNs; the MBPP-Python failure is driven by a high FP rate (16.3%).

## Glossary terms
- **Verbal reinforcement (learning)** — the *paradigm*: reinforcing a **frozen** agent through linguistic feedback rather than weight updates, by converting a sparse scalar/binary reward into a natural-language lesson stored in memory for later trials.
- **Self-reflection ($`sr_t`$)** — the *component / output*: the natural-language summary of what went wrong and how to improve, written by the Self-Reflection model $`M_{sr}`$ and stored in the episodic memory $`mem`$.
- **Semantic gradient** — the paper's metaphor for a self-reflection: a text signal that gives the agent "a concrete direction to improve upon", playing the role a numeric gradient plays in weight-based learning.
- **Actor $`M_a`$ / Evaluator $`M_e`$ / Self-Reflection $`M_{sr}`$** — the three modular components (generate actions / score trajectory / write the reflection). The **Actor** and **Self-Reflection** models are LLMs; the **Evaluator** is *not* necessarily an LLM — it is exact-match (EM) grading for reasoning, a hand-written heuristic for decision-making, or (as one variant) an LLM.
- **Episodic memory ($`mem`$, bound $`\Omega`$)** — the buffer of past self-reflections (long-term memory), bounded to usually 1–3 experiences to fit the context window; distinct from the trajectory history (short-term memory).
- **Credit assignment problem** — determining which earlier action caused a later failure; what a good reflection must solve.
- **pass@1** — the fraction of problems solved by the *single* first generation; "eligible" only when no ground-truth tests are used.
- **LeetcodeHardGym** — the paper's new RL gym of 40 post-Oct-2022 "hard" Leetcode problems in 19 programming languages.
- **ALFWorld / HotPotQA / HumanEval / MBPP** — the decision-making text-game / multi-hop-QA / Python-function / Python-programming benchmarks used.
- **MultiPL-E** — a compiler suite translating Python benchmarks to 18 other languages (used here for Rust).
- **EPM (episodic memory ablation)** — a Reflexion variant that adds only the most recent trajectory (no self-reflection); the baseline the +8% self-reflection boost is measured against. *(Naming caution: "episodic memory" appears in two senses on this page — the general **memory buffer $`mem`$** above that stores self-reflections, versus this specific **ablation** that keeps only the last trajectory and drops the reflection step.)*
- **TP / FN / FP / TN (code gen)** — the four outcomes of (unit tests pass/fail) × (solution correct/incorrect).

## Quotes
- "We propose Reflexion, a novel framework to reinforce language agents not by updating weights, but instead through linguistic feedback." (Abstract, p. 1)
- "This self-reflective feedback acts as a 'semantic' gradient signal by providing the agent with a concrete direction to improve upon, helping it learn from prior mistakes to perform better on the task." (§1, p. 2)
- "For example, Reflexion achieves a 91% pass@1 accuracy on the HumanEval coding benchmark, surpassing the previous state-of-the-art GPT-4 that achieves 80%." (Abstract, p. 1)
- "We found that the ability to specify self-corrections is an emergent quality of stronger, larger models." (Appendix A, p. 12)

## Open Questions
- **Local minima.** Reflexion is policy optimisation via natural language and "may still succumb to non-optimal local minima solutions" — the WebShop failure (needs high diversity/exploration to escape) is the concrete example.
- **Memory structure.** Long-term memory is a **sliding window with maximum capacity** ($`\Omega`$); the authors encourage extending it with richer structures — vector-embedding databases or traditional SQL databases.
- **Code-generation limits.** Test-driven self-evaluation struggles with non-deterministic generators, impure/API-calling functions, hardware-dependent outputs, and parallel/concurrent behaviour that is hard to specify with input-output tests.
- **Future RL techniques.** The conclusion proposes importing well-studied RL ideas — **value learning in natural language** and **off-policy exploration** — into the verbal-reinforcement setting.
- **Safety / reproducibility.** The paper advises running autonomous code-writing experiments in **isolated execution environments**, since the generated code is executed without prior validation.
- **Vault follow-up.** How does **LATS** (`src-lats-2023`) extend this reasoning–acting–planning line with explicit tree search?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-07-01 — **Ingested** from `raw/papers/src-reflexion-2023.pdf` → `draft` (category `agent`, architecture `other`, paradigm `other`). First paper of the worktree parallel-ingest lane s1 (branch `ingest-s1-p46-50`, base HEAD 13c0969). `citation_key` `shinn2023reflexion` (first author Noah Shinn, Northeastern University; verified from the PDF p.1 byline + arXiv title-match); `arxiv_id` 2303.11366 (PDF margin "arXiv:2303.11366v4 [cs.AI] 10 Oct 2023"); **year `2023`** (arXiv v4; footer "Preprint. Under review." — no venue stamped, so NeurIPS-2023 NOT asserted, faithful-to-source per the mae2021 / dit2023 no-venue precedent). `lineage: [yao2023react, wei2022chain]` (ReAct + CoT used *as* Actors; Self-Refine reclassified **concurrent**, not an ancestor — see the Gate-1+2 entry). Figures deferred (text-first, agent-batch precedent) — the 7 figures are schematics (Fig 1/2/5/7) + curves whose numbers are tabulated or figure-only (Fig 3/4/6), so no transcribable quantitative content is lost. Tier-1 light review 8/8 pass; Tables 1–5 all VISUALLY CONFIRMED against the rendered PDF pp.7,8,12 (all 5 `-layout`-column-displaced, resolved via the render).
- 2026-07-01 — **Gate 1+2 → `audit-passed`** (audit-id 1753p46r; report `_meta/audit-reports/2026-07-01-1753-src-reflexion-2023.md`). Gate 1: 7 fresh-spawn Opus rounds R1–R7 → 0 Critical / 3 Major / several Minor (needs-fix → FIX-1 → passed; FIX-1 independently re-verified **ALL-CLEAR 10/10 faithful, 0 refuted** by a blind fresh-spawn Opus refuter). The 3 Majors were prose/lineage/glossary only, touching ZERO source numbers: (a) the glossary mislabelled the Evaluator as an LLM (paper §3/§4.1: EM-grading for reasoning / heuristic for decision-making / LLM only a variant); (b) Self-Refine was mis-framed as a *prior* ancestor Reflexion "generalises" — it is **concurrent** (trusted Self-Refine page + arXiv 2303.11366 precedes 2303.17651, both March 2023; Reflexion cites it only in Related Work §2); (c) a broken `[[src-toolformer-2023]]` wikilink (p48, not yet ingested) → plain text. Gate 2: genuine GPT-5 (`codex exec -m gpt-5.5`) verified=43 mismatch=0 extraction-suspect=5 not-in-source=6 → CLEAN; the 5 `-layout` table suspects (T1–T5) blind-adjudicated against the PDF render → all resolved-in-favour (reconciliation 5==5). codex A6/A7/A14 independently corroborate FIX-B/F/D.
- 2026-07-01 — **Gate 3 → `ai-verified`** (gate3-id 1804p46r; report `_meta/audit-reports/2026-07-01-1804-src-reflexion-2023-gate3.md`). 3 blind fresh-spawn Opus lenses (A teaching-accuracy / B links-lineage / C cross-page-coherence, each blind to the others + to any prior verdict) → **0 Critical / 0 Major**. Lens A (teaching): tutor layer accurate — no weight-update implication, Evaluator correctly *not* always-an-LLM, both "episodic memory" senses disambiguated, the M&M analogy flagged + apt; **2 Minor FIXED** — (A1) analogy caveat "generated by the *same* model that acted" → "by the agent itself — its own Self-Reflection component, not an independent external reviewer" (removes a small tension with the page's own "three distinct models" framing); (A2) Intuition single-bracket `[reinforcement learning]` → plain text (no `reinforcement-learning` concept page exists, so a wikilink would break; Glob-confirmed). Lens B (links/lineage): **0 findings** — all 13 wikilinks resolve, `lineage: [yao2023react, wei2022chain]` both `ai-verified` genuine ancestors, Self-Refine correctly `contrasts-with` (not builds-on), no double-pipe rendering bug, Toolformer/LATS correctly plain-text forward-references. Lens C (coherence): **0 Critical / 0 Major** — Self-Refine concurrent-contrast consistent on both pages (arXiv 2303.11366 precedes 2303.17651), ReAct reciprocity + shared numbers (134 envs / 6 task types) consistent, ToT/CoT/HuggingGPT coherent, no `## Knowledge Conflict` needed; 2 no-fix Minors — C1 the paper's "limited to single-generation reasoning tasks" phrasing is an *attributed faithful quote* (both pages agree; no fix), C2 the `ai-verified` ReAct page's "Reflexion not yet ingested" forward-reference is now stale but is a normal cross-link backfill **deferred to a later main-branch maintenance pass** (out-of-lane to edit p45 here). Gate-3 FIX-1 = 2 prose-only edits → Gate-1+2 CLEAN verdicts remain valid. `ai-verified` = the AI-trust terminal reached by AI audit alone (§0; `canonical` = the optional later human-review layer).

</details>

