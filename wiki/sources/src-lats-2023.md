---
title: "Language Agent Tree Search unifies reasoning, acting, and planning in language models"
type: source
tags: [LATS, LLM, agent, MCTS, tree-search, planning, reasoning, search, self-reflection, tool-use, decision-making, in-context-learning, RL, NLP]
created: 2026-07-01
last_updated: 2026-12-28
status: cross-verified
sources: [zhou2024lats]
citation_key: zhou2024lats
arxiv_id: "2310.04406"
year: 2024
category: agent
architecture_family: other
paradigm: other
key_innovation: "Adapts Monte Carlo Tree Search (MCTS) to language-model agents by repurposing one frozen LM as agent, value function, and reflection generator, so that reasoning + acting steps become a deliberate tree search — the first framework to unify reasoning, acting, and planning, adding lookahead search and external environment feedback (and self-reflection memory) on top of ReAct, all with no training."
task: reasoning-acting-and-planning
venue: "ICML 2024 (arXiv:2310.04406; in-hand v3, 6 Jun 2024; PMLR 235; cs.AI)"
lineage: [wang2023selfconsistency, yao2023react, hao2023rap, shinn2023reflexion, yao2023tree]
audit_scope: facts-and-teaching
audited_on: 2026-07-01
audited_by: paper-audit-v0.7.1
cross_model_verified_by: codex(gpt-5.5)
cross_model_verified_on: 2026-07-01
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-07-01, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models (2024)

## TL;DR
LATS turns a frozen language model into a **deliberate, search-based agent** by adapting **Monte Carlo Tree Search (MCTS)** — the planning algorithm behind AlphaGo — to language tasks. Instead of committing to one greedy reasoning-and-acting trajectory (as [ReAct](src-react-2022.md) does), LATS grows a *tree* of possible trajectories: at each step it samples several candidate actions, executes them in the real environment to get feedback, and uses the **same LM** to score how promising each resulting state is *after* seeing that feedback (its key difference from Tree-of-Thoughts), then expands the most promising branch; when a trajectory fails it generates a **verbal self-reflection** (borrowed from [Reflexion](src-reflexion-2023.md)) that is stored in memory and fed back to guide later trials. The paper frames prior methods as each having only *some* of {reasoning, acting, planning, self-reflection, external memory}; LATS is the first to combine **all** of them. Empirically it sets a then-state-of-the-art **92.7% Pass@1 on HumanEval with GPT-4**, roughly **doubles ReAct's HotPotQA exact-match** and reaches an average score of **75.9 on WebShop** (both with GPT-3.5) — a gradient-free result competitive with gradient-based fine-tuning — all without any weight updates. The cost is more LM calls, though LATS keeps the same asymptotic sample complexity as other tree-search methods and expands fewer nodes on success.

## 🎓 For the newcomer

**Intuition.** Imagine solving a hard problem by thinking out loud *and* being allowed to try things in the world (search the web, run code) *and* being able to back up and try a different approach when a path fails. Earlier LM "agents" mostly walked forward in a single line: think, act, observe, think, act… and if that line went wrong, it stayed wrong. LATS gives the agent a **map with branches**. It sketches several next moves, guesses which branch looks most promising (using the LM itself as the judge) while still occasionally exploring less-tried branches, walks down a chosen branch, and if it hits a dead end it writes itself a short note ("last time I failed because…") and explores a different branch. The machinery for choosing which branch to explore is MCTS, the same "try promising moves, learn from the outcome, revise your estimates" search that powers strong game-playing programs.

**Prerequisites.** A [language model](../concepts/language-model.md) that is used *frozen* (no training); [prompting](../concepts/prompting.md) and [in-context learning](../concepts/in-context-learning.md) (the LM is steered purely by text in its context, including [few-shot](../concepts/few-shot.md) examples); the [ReAct](src-react-2022.md) idea of interleaving reasoning "thoughts" with environment "actions"; the [Tree-of-Thoughts](src-tot-2023.md) idea of searching over a tree of reasoning states; and [Reflexion](src-reflexion-2023.md)'s idea of turning failure into a natural-language lesson stored in memory.

**Analogy** *(analogy — not a formal equivalence).* Think of how a careful epidemiologist might approach an unfamiliar analysis: rather than running one pipeline end-to-end and trusting it, they sketch a few plausible analytic paths, form a quick judgement about which looks most defensible, pursue that one, check it against the data, and — if a sensitivity check fails — note *why* and revise the plan before trying again. LATS automates that "branch, judge, test, reflect, revise" loop, with the LM playing all the roles (planner, judge, and note-taker) and MCTS deciding which branch is worth the next unit of effort. The analogy is only about the *search-and-revise workflow*; LATS has no statistical model of the data-generating process.

**Why it mattered.** LATS is a landmark in the "LM agent" line because it showed that **inference-time search** — spending more compute to explore alternatives, rather than training a better model — can turn a general frozen LM into a much stronger problem-solver across programming, question-answering, web navigation, and math, and it gave a clean conceptual map (reasoning × acting × planning × reflection × memory) for comparing agent designs. It is an early, influential instance of the increasingly central idea of **"System-2", deliberate, test-time-compute** approaches for language models (the paper itself uses the "System-2" framing).

## Background
By 2023, several complementary lines of LM prompting existed but each was partial:
- **Reasoning:** [chain-of-thought (CoT)](src-cot-2022.md) and variants generate intermediate reasoning "thoughts" but decode a single chain autoregressively, so they suffer error propagation and cannot consider alternatives.
- **Search-guided reasoning:** [Tree-of-Thoughts (ToT)](src-tot-2023.md) searches a tree of thoughts with DFS/BFS guided by an LM-generated heuristic; [RAP](src-rap-2023.md) uses MCTS with rollouts *simulated by an LM acting as a world model*. Both rely solely on the LM's internal knowledge and cannot use external feedback.
- **Acting:** [ReAct](src-react-2022.md) interleaves reasoning with actions in an external environment (e.g., a Wikipedia API), but is "reflexive" — it does not plan ahead or consider alternative choices at each step.
- **Self-improvement:** Self-Refine and [Reflexion](src-reflexion-2023.md) improve outputs via self-generated feedback (Reflexion persisting its reflections across trials in episodic memory), but neither explores a search space of alternatives at each step.

The paper summarises this in **Table 1** as a capability matrix over {Reasoning, Acting, Planning, Self-Reflection, External Memory}, and observes that no prior method checks all five — in particular, no method combines **acting** (external decision-making) with **planning** (search). LATS's key insight is to adapt MCTS — successful in model-based RL and games such as Go (the [AlphaGo](src-alphago-2016.md) / AlphaZero lineage) — to language agents, exploiting the fact that most LM tasks let you *revert to an earlier state* simply by resetting the context, which removes MCTS's usual need for a learned environment model.

## Method

**Setup.** Given an input `x` and a frozen pretrained LM `p_θ`, the agent must produce an output `y` (an answer, for reasoning; a completed task, for decision-making). LATS follows the ReAct instantiation: the action space `Â = A ∪ Z` combines permissible environment actions `A` with the language space of reasoning traces `Z`. For tasks **with** environment feedback it uses ReAct as the base prompting framework; for reasoning-only tasks **without** feedback it uses CoT.

**The tree.** Each node is a state `s = [x, a_{1..i}, o_{1..i}]` — the input plus the action sequence and observation sequence so far. The central technical contribution is *adapting MCTS to language agents*: LATS repurposes the **same LM** `p_θ` as three things — the **agent** (action generator), the **state evaluator** (value function), and the **feedback/reflection generator** — and, unlike standard MCTS or RAP, uses **real environment interaction** rather than an internal world model simulated by the LM itself (RAP's world model is the LM prompted to predict state transitions, not a separately trained model; the paper calls these "internal dynamics models").

**Six operations** (Figure 2), performed in succession until the task succeeds or a budget of `k` trajectories is reached:
1. **Selection** — from the root `s_0`, descend to a leaf by picking at each level the child with the highest **UCT** (Upper Confidence bounds applied to Trees) score:

```math
\text{UCT}(s) = V(s) + w\sqrt{\tfrac{\ln N(p)}{N(s)}} \quad (1)
```

where `N(s)` is the visit count, `V(s)` the value (expected return) of `s`'s subtree, `w` the exploration weight, and `p` the parent of `s`.

2. **Expansion** — sample `n` actions from `p_θ` at the selected node; the environment returns an observation for each, giving `n` new child nodes (stored in an external long-term memory structure).
3. **Evaluation** — assign each new child a scalar value. Because LATS does no training, it proposes a value function combining (1) a **self-generated LM score** (prompt `p_θ` to reason about the state and end with a correctness score) and (2) a **self-consistency score** (actions sampled more often at a state are treated as more reliable):

```math
V(s) = \lambda\,\text{LM}(s) + (1-\lambda)\,\text{SC}(s) \quad (2)
```

Its key distinction from ToT is that this value is obtained **after** the environmental feedback.

4. **Simulation** — expand the selected node down to a terminal state, prioritising highest-value nodes; the terminal state gives objective feedback on trajectory correctness. Success ends the search; partial/failure triggers the last two operations.
5. **Backpropagation** — update values along the trajectory from root `s_0` to terminal `s_l`: `N(s_i) = N(s_{i-1}) + 1` and `V(s_i) = [V(s_{i-1}) N(s_{i-1}) + r] / N(s_i)`, where `r` is the reward. These feed back into the UCT selection of Eq. 1.
6. **Reflection** — on an unsuccessful terminal node, prompt `p_θ` with the trajectory and final reward to produce a **verbal self-reflection** summarising the errors and proposing better alternatives (following [Reflexion](src-reflexion-2023.md)). Both the failed trajectory and its reflection are stored in memory and injected as extra context in later iterations, giving a "semantic gradient signal" richer than a scalar value — learning from trial and error **without** gradient-based optimisation.

The full pseudocode is Algorithm 1 (Appendix A). Default settings: `n = 5` sampled nodes and exploration weight `w = 1`; the self-consistency weight is `λ = 0.5` for HotPotQA and Game of 24, and `λ = 0.8` for Programming and WebShop.

The paper lists five conceptual advantages: **generality** (one framework for reasoning and decision-making), **deliberation** (principled MCTS + LM value function), **adaptability** (uses external feedback and self-reflection), **flexibility** (state design and tree dimensions are tunable), and **modularity** (agent, reflection generator, and value function can be swapped independently).

## Results
Evaluated on four domains (all with the paper's own hyperparameters; numbers below are verbatim from the paper's tables, visually verified against the rendered PDF because the text-extraction layer displaces table columns).

**Programming — Pass@1 (Tables 4, 5).**
- **HumanEval, GPT-4:** LATS (ReAct) **92.7** — a then-state-of-the-art — vs Reflexion 91.0, base LM 80.1.
- **HumanEval, GPT-3.5:** LATS (ReAct) **83.8** vs RAP 63.1, Reflexion 68.1, ReAct 56.9, ToT 54.4, CoT 46.9.
- **MBPP, GPT-3.5:** LATS (ReAct) **81.1** vs RAP 71.4, Reflexion 70.0, ReAct 67.0, ToT 65.8, CoT 54.9.
- Setup: `k = 8` iterations, `n = 5` solutions/expansion, and an LM-generated synthetic test suite (the main text §5.2 sets the number of generated tests at 4; Appendix D.2 refines this per model — **6 internal tests for GPT-3.5, 4 for GPT-4**). All 164 HumanEval problems used for LATS (some baselines use 161; the paper reports both and finds minimal difference).

**HotPotQA — exact match (Tables 2, 3; GPT-3.5, `n = 5`, `k = 50`).**
- Reasoning-based (Table 2): LATS (CoT) **0.62** vs RAP 0.60, ToT 0.55, CoT-SC 0.38, CoT 0.34, base LM 0.32.
- Acting-based (Table 3): LATS (CoT + ReAct) **0.71**, LATS (n=10) 0.65, LATS (ReAct) 0.63, LATS (n=3) 0.58, vs RAP (ReAct) 0.54, Reflexion 0.51, ToT (ReAct) 0.39, ReAct (best of k) 0.38, ReAct 0.32. (LATS ReAct 0.63 vs ReAct 0.32 ≈ the "doubles ReAct" claim.)

**WebShop — average score / success rate (Table 6; GPT-3.5, 50 instructions, `n = 5`, `k = 30`).**
- **LATS (ReAct): 75.9 / 38.0**, vs ReAct 53.8 / 28.0, ReAct (best of k) 59.1 / 32.0, Reflexion 64.2 / 35.0 (prompting methods); IL 59.9 / 29.1, IL+RL 62.4 / 28.7, Fine-tuning 67.5 / 45.0 (RL-based training); Expert 82.1 / 59.6 (human).
- LATS's score (75.9) is **+22.1 over ReAct** and exceeds every RL-training row, supporting the "gradient-free ≈ gradient-based fine-tuning" claim. (Note: LATS's *success rate* 38.0 is below Fine-tuning's 45.0 and the human expert's 59.6 — the parity claim is about the average score.)

**Game of 24 — success rate (Table 7; GPT-3.5, `n = 5`, `k = 30`).** LATS (CoT) **0.44** vs RAP 0.40, ToT 0.20, Reflexion 0.12, CoT 0.08.

**Ablations (Table 8; HotPotQA EM, ReAct base, `n = 5`, `k = 50`).** LATS (ReAct) 0.63 → removing self-reflection 0.58 (−0.05), the DFS variant 0.42 (−0.21, removes selection + backpropagation), removing the LM value heuristic 0.37. Removing the evaluation operation entirely causes a "dramatic 0.26 drop" (Appendix C). The paper notes LATS's 0.05 self-reflection gain is smaller than Reflexion's 0.19 gain over ReAct, suggesting overlap between what search and what reflection each fix.

**Cost (Tables 9, 10; HotPotQA).** LATS has the **same asymptotic sample complexity** `O(kn)` as ToT and RAP, but the lowest token consumption on success (173,290 vs RAP 176,500, ToT 210,215) and the fewest expanded nodes at every `k` — on average **3.55 fewer nodes than RAP and 12.12 fewer than ToT** — while achieving the highest accuracy.

## Figures
*Figure extraction (Docling sidecar) is deferred for this page; the figure descriptions below were verified against the rendered PDF pages (all four figures plus every result table were viewed during authoring/audit). Pixel-level figure capture can be backfilled later. All figures: Source: Zhou et al. (2024), Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models.*

- **Figure 1 — Overview of LATS.** *Source: Zhou et al. (2024), Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models, Fig 1.* A high-level schematic: LATS as a unified framework that couples an **external environment** with an **MCTS-based search algorithm** to improve reasoning and decision-making.
- **Figure 2 — The six operations.** *Source: Zhou et al. (2024), Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models, Fig 2.* Visualises one MCTS episode over the state tree: a node is **selected** (root → leaf), **expanded** into children, **evaluated** (state → LM → scalar Value), **simulated** to a terminal Output node, its value **backpropagated** up the path, and — on failure — a **reflection** generated (Output-trajectory → LM → Reflection) and combined with the state for future trials. (Verified visually; grounds the Method section.)
- **Figure 3 — Performance over iterations on HumanEval (GPT-3.5).** *Source: Zhou et al. (2024), Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models, Fig 3.* Shows LATS scaling better with more sampled trajectories `k` than Reflexion (verified against the page-16 render, where the LATS curve rises above and steeper than the Reflexion curve).
- **Figure 4 — Example HotPotQA trajectories, ReAct (left) vs LATS (right).** *Source: Zhou et al. (2024), Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models, Fig 4.* A qualitative example: LATS samples more actions and avoids repeating earlier mistakes by using the LM to evaluate states and steer the search toward promising branches.

## Key innovation
Adapting **Monte Carlo Tree Search to language-model agents** by using a *single frozen LM* simultaneously as the agent (action proposer), the value function (state evaluator, scored *after* environment feedback and blended with a self-consistency term), and the reflection generator — turning ReAct's single greedy trajectory into a deliberate tree search with real environment feedback and self-reflection memory, and thereby becoming — by the paper's own claim ("to the best of our knowledge") — the **first framework to unify reasoning, acting, and planning** in one method, all at inference time with no training.

## Lineage

**Grew out of**

- [Self-consistency](src-self-consistency-2022.md) (`wang2023selfconsistency`; method). For: a novel value function that guides the search. Kept: what is sampled several times is more likely to be right. Changed: applied to actions sampled at one state, and turned into one of two terms of a score for that state, in place of a vote over final answers. “we introduce an additional heuristic based on self-consistency (Wang et al., 2022), in which actions sampled multiple times at the same state tend to be more accurate” (PDF p. 5)
- [ReAct](src-react-2022.md) (`yao2023react`; method). For: LATS. Kept: the joint space of reasoning traces and actions, with observations coming back from an environment. Changed: the single line of thoughts and actions becomes a search over many possible ones, held in a tree. “LATS synergizes LM reasoning, acting, and planning strategies by expanding ReAct (Yao et al., 2023b) into a search over a combinatorial space of possible reasoning and acting steps” (PDF p. 2)
- [RAP](src-rap-2023.md) (`hao2023rap`; method). For: Language Agent Tree Search (LATS), a unified framework for reasoning, acting and planning with language models. Kept: Planning with a language model by Monte Carlo Tree Search (MCTS), a method that tries out many possible sequences of steps and follows the promising ones. Changed: The steps are tried out in the real task environment, so that the language model no longer has to act as a "world model" that predicts what would happen. “While RAP also adopts MCTS, it is constrained to tasks where the LM can become a world model and accurately predict states.” (PDF p. 4)
- [Reflexion](src-reflexion-2023.md) (`shinn2023reflexion`; method). For: Language Agent Tree Search (LATS), a unified framework for reasoning, acting and planning with language models. Kept: After a failed attempt the language model writes down what went wrong, and later attempts read this note. Changed: The notes also inform the part of the system that rates the branches of the search, not only the next attempt. “we leverage self-reflection to further refine the decision-making process (Shinn et al., 2023; Madaan et al., 2023)” (place not located)
- [Tree of Thoughts](src-tot-2023.md) (`yao2023tree`; idea). For: a novel value function that guides the search. Kept: the language model itself is prompted to reason about a state and to score it. Changed: the score is given after the feedback of the environment has come in, and it is joined with a self-consistency score. “Inspired by ToT, we repurpose pθ into a value function by prompting it to reason about a given state.” (PDF p. 5)

## Connections

- [src-rap-2023](src-rap-2023.md) (builds-on) RAP: Like RAP, LATS guides a language model with Monte Carlo Tree Search, a method for searching through possible steps. RAP needs the language model to predict states as a world model; LATS interacts with an environment instead.
- [src-react-2022](src-react-2022.md) (builds-on) ReAct: In ReAct a language model follows one path of thoughts and actions and reads what its environment answers. LATS expands this into a search over many possible paths and keeps ReAct's joint space of thoughts and actions.
- [src-reflexion-2023](src-reflexion-2023.md) (builds-on) Reflexion: LATS takes up self-reflection, for which it cites Reflexion: after a failed attempt the language model writes down its errors and better alternatives. LATS gives these notes to later attempts and also to the function that rates the branches of its search.
- [src-self-consistency-2022](src-self-consistency-2022.md) (builds-on) Self-consistency: One of the two parts of the score that guides LATS is based on self-consistency, which takes a majority vote over several sampled chains of reasoning. LATS applies the idea to actions: those sampled repeatedly in the same state tend to be more accurate.
- [src-tot-2023](src-tot-2023.md) (builds-on) Tree of Thoughts: Inspired by Tree of Thoughts, LATS prompts the language model to reason about a given state and to judge it, and uses this judgement to steer the search. Unlike Tree of Thoughts, it asks for the judgement only after the environment has given feedback.
- [src-cot-2022](src-cot-2022.md) (uses) Chain-of-thought prompting: For tasks without environmental feedback, LATS uses chain-of-thought prompting inside its search. The prompt asks the model to work through intermediate steps before giving an answer.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: LATS lets a language model judge how promising a step is from its prompt alone, an ability for which it cites GPT-3, instead of training a separate model for it. Some of its experiments run on GPT-3.5, a later version of GPT-3.
- [src-self-refine-2023](src-self-refine-2023.md) (uses) Self-Refine: LATS draws on Self-Refine for its reflection step, in which the language model describes its errors and proposes better alternatives.
- [in-context-learning](../concepts/in-context-learning.md) (applies) In-context learning: LATS relies on the ability of language models to learn from the text put before them. Failed attempts and reflections on them are added to this text, so that the acting model and its scoring of states improve without additional training.
- [llm-reasoning](../concepts/llm-reasoning.md) (applies) Reasoning in large language models: The paper's method joins reasoning with acting and planning in one framework. The language model proposes several possible next steps, and a search procedure builds the best path from them instead of following a single one.
- [prompting](../concepts/prompting.md) (applies) Prompting: In LATS the same language model plays several roles, each called up by a prompt: it proposes the next step, judges a state and reflects on a failed attempt. The paper names the design of these prompts as part of its own work.
- [src-alphago-2016](src-alphago-2016.md) (cites) AlphaGo: LATS adapts Monte Carlo Tree Search to agents driven by a language model. It names the game of Go, with AlphaGo as the reference, as one example of a decision problem on which this kind of search has proved successful.
- [few-shot](../concepts/few-shot.md) (related) Few-shot learning: In the question-answering experiment, LATS and the other methods receive the same number of worked examples in their prompts.
- [llm-agent-lineage](../lineages/llm-agent-lineage.md) (treated-in) Lineage of language-model agents: Shows the descent of this work among related ones.

## Common confusions
- **LATS vs ReAct.** ReAct walks one greedy think-act-observe line; LATS grows a *tree* of such lines and uses MCTS to decide which to explore. LATS *contains* ReAct as its base prompting step.
- **LATS vs RAP.** Both marry MCTS to an LM. The difference: RAP prompts the LM to act as a **world model** and simulates state transitions internally; LATS takes the **real** environment's observations and adds a self-reflection memory. RAP is closer to classical model-based planning; LATS is model-free w.r.t. the environment.
- **LATS vs ToT.** ToT also searches a tree of LM-generated states and repurposes the LM as the state evaluator, but it explores *reasoning-only* thoughts (BFS/DFS) and scores states from the LM's internal judgment alone. LATS adds *acting* in a real environment, uses MCTS, and — its stated key distinction from ToT — scores each state **after** receiving environment feedback. (LATS's own "No LM Heuristic"/DFS ablations are essentially the ToT-style variant.)
- **"Reinforcement learning"?** LATS uses MCTS (an algorithm heavily used *in* RL) and the vocabulary of value functions, returns, and backpropagation, but it performs **no gradient updates and trains nothing** — the LM stays frozen. "Learning from trial and error" here means accumulating natural-language reflections in context, not updating weights. (This is why the page's `paradigm` is `other`, not `reinforcement-learning`.)
- **"Backpropagation".** In LATS this is the *MCTS* backpropagation step (propagating a trajectory's reward up the tree to update node values) — **not** neural-network backpropagation of gradients.
- **Value function is the same LM.** The "value function" is not a separately trained network; it is the same frozen LM prompted to output a correctness score, blended with a self-consistency term.
- **Self-reflection vs self-consistency.** Both appear in LATS but are different: *self-reflection* is a verbal post-failure lesson stored in memory (from Reflexion); *self-consistency* is the agreement-among-samples term inside the value function (from Wang et al.).

## Glossary terms
- **MCTS (Monte Carlo Tree Search)** — a search algorithm that repeatedly selects, expands, evaluates/simulates, and backpropagates over a decision tree, balancing exploration and exploitation; here adapted to LM agents.
- **UCT (Upper Confidence bounds applied to Trees)** — the selection rule (Eq. 1) that trades off a node's estimated value against how little it has been visited.
- **Value function `V(s)`** — LATS's training-free node-scoring function, `λ·LM(s) + (1−λ)·SC(s)`.
- **Self-consistency score `SC(s)`** — reliability signal from how often the same action is sampled at a state.
- **Reflection** — a verbal self-critique generated after a failed trajectory and stored in memory as extra context.
- **Reversion property** — the fact that many LM tasks let you reset to an earlier state by resetting the context, removing MCTS's usual need for a learned environment model.
- **Pass@1** — fraction of problems solved by a single generated program that passes all tests.
- **Exact match (EM)** — fraction of answers matching the gold answer exactly (HotPotQA metric).

## Quotes
> "In this paper, we introduce Language Agent Tree Search (LATS) — the first general framework that synergizes the capabilities of LMs in reasoning, acting, and planning." (Abstract)

> "Notably, LATS achieves state-of-the-art pass@1 accuracy (92.7%) for programming on HumanEval with GPT-4 and demonstrates gradient-free performance (average score of 75.9) comparable to gradient-based fine-tuning for web navigation on WebShop with GPT-3.5." (Abstract)

> "Notably, LATS doubles the performance of ReAct on HotPotQA and raises the average score by 22.1 on WebShop with GPT-3.5. When used with GPT-4, LATS achieves a 92.7 Pass@1 rate on HumanEval, setting the state of the art." (§1; inline citations omitted)

> "Our main technical contribution is adapting MCTS to language agents. LATS repurposes `p_θ` as an agent, state evaluator, and feedback generator, leveraging the useful language representations of modern LMs to facilitate planning." (§4.2)

## Open Questions
- How much of the gain is search vs reflection vs the LM value function on *each* task? The ablations disentangle them on HotPotQA (search dominant, reflection +0.05, value function critical) but the balance likely shifts by domain.
- The computational-cost limitation (many more LM calls than ReAct/Reflexion) is real; how practical is LATS as base-model reasoning improves and inference gets cheaper?
- The "reversion property" assumption (being able to reset to earlier states) holds for the studied benchmarks but not all real environments — how far does LATS generalise beyond resettable tasks?
- For an epidemiology/health-data setting: could a LATS-style "branch, self-evaluate, test against data, reflect, revise" loop be adapted to *analysis-plan search* (exploring alternative cohort definitions or model specifications), and what would play the role of the environment's objective feedback?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-07-01 — [ingest] draft created (paper-ingest). Identifiers verified (arXiv 2310.04406v3, a1 Andy Zhou UIUC+Lapis Labs, ICML 2024/PMLR 235); citation_key zhou2024lats, year 2024 (venue year; slug src-lats-2023 = arXiv v1 Oct 2023 year, per react/vit precedent). 13-section page; every result table `-layout`-displaced in the extract → all numbers visually verified against rendered PDF pp.2/3/5/6/7/8/9. Tier-1 8/8 pass. Figure extraction deferred.
- 2026-07-01 — [paper-audit gate1+2] **passed (b1bf2c57)** — report `_meta/audit-reports/2026-07-01-1958-src-lats-2023.md`. 7 fresh-spawn opus D-rounds (R1–R7) 0 Critical / 0 Major / 10 Minor; genuine Gate-2 cross-model codex(gpt-5.5)/GPT-5 verified=67, 1 mismatch (generated-test count under-qualification) + 1 extraction-suspect (UCT √ formula, blind-adjudicated resolved-in-favour, reconciliation 1==1). FIX-1 applied (11 edits, all 10 Minor + the mismatch) → blind fresh-spawn opus refuter re-verify **0 refuted / 6 upheld**.
- 2026-07-01 — [promote] draft → audit-passed. Wrote the 5 AI-audit fields (audit_scope=facts-and-teaching / audited_on / audited_by=paper-audit-v0.7.1 / cross_model_verified_by=codex(gpt-5.5) / cross_model_verified_on); stripped the `## __ingest_review` block; index.md + log.md synced.
- 2026-07-01 — [paper-audit gate3] **passed (776ef91f)** — report `_meta/audit-reports/2026-07-01-2115-src-lats-2023-gate3.md`. 3 blind fresh-spawn opus lenses (A teaching / B links-lineage / C cross-page-coherence, each blind to the others + to any prior verdict) → **0 Critical / 0 Major / 4 Minor**. All 33 wikilinks + 8 lineage keys resolve to ai-verified pages; no contradiction with any trusted page (## Knowledge Conflict correctly absent). FIX-2 applied (4 prose/link-form polish edits: TL;DR score-after-feedback ordering; UCT-exploration nod; two-part `[[target|verb]]` Connections form; Reflexion cross-trial-memory wording) — no source number/fact touched.
- 2026-07-01 — [promote] audit-passed → ai-verified. The 5 AI-audit fields PRESERVED; `last_updated` 2026-07-01; index.md row audit-passed→ai-verified. **ai-verified = the AI-trust terminal reached by AI audit alone (§0; canonical = optional later human review).** p47 (LATS, MCTS-adapted-to-LM-agents) COMPLETE — the 2nd paper of worktree lane s1. Full §0 triple+cross-model pipeline: Gate-1 0C/0M/10Minor → FIX-1 + blind refuter 0-refuted/6-upheld; Gate-2 genuine GPT-5 verified=67 (1 mismatch fixed, 1 extraction-suspect resolved-in-favour); Gate-3 3 blind lenses 0C/0M/4Minor → FIX-2.

</details>

