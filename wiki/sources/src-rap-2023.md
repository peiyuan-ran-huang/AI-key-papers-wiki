---
title: "Reasoning with language model is planning with world model (RAP)"
type: source
tags: [RAP, LLM, agent, reasoning, planning, MCTS, world-model, tree-search, self-evaluation, NLP]
created: 2026-07-01
last_updated: 2026-12-24
status: cross-verified
sources: [hao2023rap]
citation_key: hao2023rap
arxiv_id: "2305.14992"
year: 2023
category: agent
architecture_family: other
paradigm: other
key_innovation: "A reasoning-as-planning framework (RAP) that repurposes a single frozen LLM as both a world model (predicting the next reasoning state after an action) and a reasoning agent (proposing actions), and guides it with Monte-Carlo Tree Search (MCTS) over a reward function (action likelihood / confidence of the state / LLM self-evaluation / task-specific heuristics) — turning the usual left-to-right chain-of-thought into deliberate look-ahead planning that explores a reasoning tree, balances exploration vs exploitation, and returns a high-reward trace; with a frozen LLaMA-33B it surpasses Chain-of-Thought with GPT-4 on Blocksworld plan generation by a stated 33% relative improvement."
lineage: [kocsis2006uct, coulom2006mcts]
task: "llm-reasoning (plan generation, math reasoning, logical inference)"
venue: "arXiv:2305.14992 (v2, 23 Oct 2023; cs.CL); no publication venue stated in the source PDF"
audit_scope: facts-and-teaching
audited_on: 2026-07-01
audited_by: paper-audit-v0.7.0
cross_model_verified_by: codex(gpt-5.5)
cross_model_verified_on: 2026-07-01
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-07-01, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Reasoning with Language Model is Planning with World Model (RAP) (2023)

## TL;DR
**RAP (Reasoning via Planning)** reframes multi-step LLM reasoning as **planning with a world model**. It takes a *single frozen* LLM (mainly **LLaMA-33B**) and **repurposes it in two roles at once**: as a **world model** that predicts "if I take reasoning step *a* from state *s*, what is the next state *s′*?", and as a **reasoning agent** that proposes candidate actions. Reasoning is then cast as a **Markov decision process** (state / action / reward) and solved with **Monte Carlo Tree Search (MCTS)**, which builds a reasoning **tree**, looks ahead by simulating future states, back-propagates rewards, and returns a high-reward reasoning trace — with an explicit balance between **exploration** (untried steps) and **exploitation** (high-value steps). The step-quality **reward** is assembled from up to four signals: **action likelihood** (log-prob of the proposed step), **confidence of the state** (agreement across sampled answers), **LLM self-evaluation** (the next-token probability of "Yes" to "Is this reasoning step correct?"), and **task-specific heuristics** (e.g. how many goal conditions a Blocksworld state meets). For tasks needing only a final answer (math), **RAP-Aggregation** aggregates the answers of multiple traces into one final answer. Nothing is trained — RAP is inference-time planning over a frozen LLM via prompting. Across **plan generation** (Blocksworld), **math reasoning** (GSM8K), and **logical reasoning** (PrOntoQA) it consistently beats Chain-of-Thought and its variants; most strikingly, **RAP with LLaMA-33B surpasses Chain-of-Thought with GPT-4 on Blocksworld plan generation**, which the paper states as a **33% relative improvement**.

## 🎓 For the newcomer

- **Intuition** — Ordinary chain-of-thought prompting makes an LLM write a reasoning chain **left-to-right, in one go** — like blurting out the first line of thinking that comes to mind and committing to it. That is brittle: one wrong early step derails everything, and the model can't easily back up and try another route. RAP gives the LLM the habit of **deliberate planning** instead. Think of how a person plans: *"if I do this, the situation becomes that; then my options are… let me imagine a few moves ahead and pick the branch that looks best."* RAP makes the same LLM play **two parts**: a **"world model"** that imagines *what state results from a step*, and an **"agent"** that *proposes steps*. A search procedure (**MCTS** — the same tree-search family that powers game-playing engines) then grows a **tree of possible reasoning paths**, scores each step with a **reward**, looks ahead, and keeps refining — exploring alternatives when the first idea stalls, and homing in on promising ones. The payoff: on a step-by-step planning task like this, a small open model (LLaMA-33B) planning carefully can out-plan a much stronger model (GPT-4) that only reasons in a straight line.
- **Prerequisites** — [language model](../concepts/language-model.md) (predicts the next token) and [prompting](../concepts/prompting.md) / [in-context learning](../concepts/in-context-learning.md) (steering a *frozen* LLM by what you put in its prompt — RAP trains nothing); [few-shot](../concepts/few-shot.md) demonstrations (RAP's action-proposal and state-prediction prompts include worked examples); [Chain-of-Thought](src-cot-2022.md) (the linear-reasoning baseline RAP generalises into a tree). Two ideas the paper borrows from decision-making and are explained inline: a **Markov decision process (MDP)** — the *state → action → reward → next-state* formalism — and **Monte Carlo Tree Search (MCTS)** — a planning algorithm that grows a search tree by four repeated phases (selection / expansion / simulation / back-propagation) and uses a **UCT** (UCB applied to trees) rule to trade off exploration vs exploitation. Baselines/comparisons include [GPT-3](src-gpt-3-2020.md)-lineage models and GPT-4.
- **Analogy** *(analogies — they illuminate, they are not identities)* —
  - **RAP ↔ a decision-analytic model of a clinical pathway.** In health-economic modelling you don't reason about a treatment strategy in one straight line — you build a **Markov decision model / decision tree**: *states* are health states, *actions* are interventions, a **transition model** says which state follows an action, a **utility/reward** scores each state, and you **roll out** many possible trajectories (microsimulation / probabilistic sensitivity analysis) to find the best strategy. RAP is the LLM-embodied version of exactly this loop: state = the current reasoning situation, action = a reasoning step, **world model = the transition model** ("what state results"), **reward = the utility**, and **MCTS rollouts = the trajectory simulation** that explores and scores branches. *(Disanalogy to flag: a health-economic model's transition probabilities and utilities are **estimated from data with quantified uncertainty and formal guarantees**; RAP's "world model" is a **prompted, fallible LLM** guessing the next state — it can be confidently wrong — and its rewards are **heuristic LLM self-judgments**, not calibrated probabilities. RAP also plans only inside the LLM's imagination; it never touches a real environment.)*
  - **"Confidence-of-state" reward ↔ using replicate agreement as a reliability proxy.** RAP scores a predicted state by drawing **multiple sample answers** and taking the **proportion of the most frequent answer** as a confidence reward — much as an analyst might use **inter-rater / replicate / bootstrap agreement** as a proxy for how trustworthy a measurement is. *(Framing analogy: high self-agreement is a **heuristic** signal of consistency, not a guarantee of correctness — an LLM can be consistently wrong, just as replicates can agree on a biased estimate.)*
- **Why it mattered** — *Within this paper:* it reframed "LLM reasoning" as **planning with a world model**, unified **state, action, reward, and planning** into one framework applicable to very different tasks (embodied plan generation, math, logic), and demonstrated that **inference-time search over a frozen LLM** — no fine-tuning — can let a smaller model (LLaMA-33B) **out-plan GPT-4** on Blocksworld. It also gave a clean recipe for **turning an LLM into its own world model** by prompting. *External context, not claimed in this 2023 paper:* RAP became an influential entry in the **"LLM reasoning as deliberate search/planning"** line this vault's `agent` batch collects — a world-model-and-MCTS cousin of the **concurrent** [Tree of Thoughts](src-tot-2023.md) (which RAP argues makes it "more principled") — and its code was released as the **`llm-reasoners`** library (`github.com/Ber666/llm-reasoners`, printed on the paper's first page).

## Background

By 2023, LLMs ([GPT-3](src-gpt-3-2020.md), PaLM, GPT-4) reasoned well with **[Chain-of-Thought](src-cot-2022.md)** and its variants ([Self-Consistency](src-self-consistency-2022.md), least-to-most prompting), yet still failed at tasks humans find easy. The paper's motivating example: on **Blocksworld** plan generation, **GPT-3 achieves only 1% success versus 78% for humans** (Valmeekam et al., 2022). The authors diagnose the cause as a **missing internal world model**: humans plan by **mentally simulating** actions and their effects on the world's state, exploring alternatives and refining — whereas an LLM "instinctively generates a reasoning trace in an autoregressive manner." They identify three concrete limitations of current LLM reasoning: **(1)** no internal world model to simulate world state (block configurations, intermediate variable values); **(2)** no reward mechanism to assess and guide reasoning toward the goal; **(3)** the resulting inability to **balance exploration vs exploitation** while searching the vast reasoning space.

RAP's thesis is that these are exactly the pieces classical **planning** supplies. So RAP (i) **repurposes the LLM itself as a world model** via prompting, (ii) defines **rewards** over reasoning steps, and (iii) plugs in a **principled planning algorithm (MCTS)** to search the reasoning tree. In the related-work framing (§2), RAP is positioned against (a) chain-based methods (CoT, Self-Consistency, least-to-most) that generate chains without an explicit world model; and (b) contemporaneous **search-guided** reasoning — notably **concurrent** work by Yao et al., 2023 ([Tree of Thoughts](src-tot-2023.md)) that applies heuristic depth-/breadth-first search — from which RAP differs by **formally introducing a world model and unifying reward and state** into "a more principled framework." Classical code-based LLM planning (e.g. LLM+P translating to PDDL) is noted as **narrow-domain**, whereas RAP handles open-domain reasoning (math, logic).

## Method

RAP has four ingredients (§3): a **world model** (§3.1), a **reward design** (§3.2), **MCTS planning** (§3.3), and optional **RAP-Aggregation** (§3.4). Everything runs on **one frozen LLM** driven by different prompts; nothing is trained.

**The MDP view.** Reasoning is cast as a **Markov decision process**. Given the current state `s_t` (with initial state `s₀`), the LLM **as agent** samples an action from `p(a | s_t, c)` (where `c` is a prompt, e.g. in-context demonstrations); the LLM **as world model** then predicts the next state from a transition distribution `p(s_{t+1} | s_t, a_t, c′)`. Iterating yields a reasoning trace of interleaved states and actions `(s₀, a₀, s₁, …, a_{T−1}, s_T)`. This differs from Chain-of-Thought, whose intermediate steps are **only a sequence of actions** with no explicit predicted world state. The whole trace is **simulated inside the LLM** — RAP never interacts with a real external environment.

**§3.1 — Language model as world model.** State and action are instantiated per task: in **Blocksworld** a *state* is the configuration of blocks (in natural language) and an *action* is a block move (e.g. "pickup the orange block"); in **math reasoning** a *state* is the values of intermediate variables and an *action* is a sub-question that drives a new value; in **logical reasoning** a *state* is the fact currently in focus and an *action* is choosing a rule for the next one-hop deduction. The world model predicts the next state by prompting the same LLM (e.g. describing the new block configuration, or answering the sub-question).

**§3.2 — Reward design.** A reward `r_t = r(s_t, a_t)` assesses each reasoning step. RAP introduces several composable rewards:
- **Likelihood of the action** — the log-probability of the generated action given the in-context demonstration and current state; reflects the LLM's "instinct[ive]" preference and acts as a prior for exploration.
- **Confidence of the state** — draw **multiple sample answers** from the world model and use the **proportion of the most frequent answer** as confidence (higher = more consistent with the LLM's world knowledge → more reliable step). Used mainly in math reasoning.
- **Self-evaluation by the LLM** — ask the LLM "Is this reasoning step correct?" and use the **next-word probability of the token "Yes"** as a reward; lets the model criticise itself.
- **Task-specific heuristics** — e.g. in Blocksworld, compare the predicted state with the goal and reward by the number of conditions met (a **super-large reward** is assigned once all goal conditions are met, so that plan is selected as the solution).

In math reasoning the paper combines the LLM self-evaluation `r_{t,1}` and state confidence `r_{t,2}` with a **weighted geometric mean** `r_t = r_{t,1}^α · r_{t,2}^{1−α}`.

**§3.3 — Planning with MCTS.** With a world model and rewards, RAP runs **Monte Carlo Tree Search**: each **node is a state**, each **edge an action** (and the transition to the next state). MCTS maintains a state-action value `Q(s, a)` estimating the expected future reward of taking `a` in `s`, and repeats four phases (Figure 3) until a computational budget (number of iterations) is hit:
1. **Selection** — descend from the root, at each level choosing a child by the **UCT** rule, balancing exploitation (high `Q`) and exploration (uncertainty). Equation (1): `a* = argmax_{a∈A(s)} [ Q(s, a) + w · √( ln N(s) / N(c(s, a)) ) ]`, where `N(s)` is how many times node `s` was visited, `c(s, a)` is the child of applying `a` in `s`, and `w` weights exploration vs exploitation (less-visited children get a higher second term).
2. **Expansion** — at the selected leaf, use the LLM (as agent) to **sample `d` candidate actions** and the LLM (as world model) to predict each next state, adding `d` child nodes (skipped if the leaf is terminal).
3. **Simulation** — estimate future rewards by **rolling out** from the current node using the world model until a terminal state; the roll-out policy picks the action of **largest local reward** `a′ = argmax_a r(s, a)` (Algorithm 1's formal form; the §3.3 prose describes this as taking the "max" local reward), discarding the computationally costly reward components (e.g. multi-sample state confidence) for a lightweight reward during simulation.
4. **Back-propagation** — from the reached terminal, back-propagate rewards along the path to **update `Q(s, a)`** for each state-action pair (aggregating rewards of future steps). For math/logic, `Q` uses the **maximum of average future rewards** — Equation (2): `Q*(s_t, a_t) = max_{s_t,a_t,r_t,…,s_l,a_l,r_l,s_{l+1}} avg(r_t, …, r_l)`.

After a set number of iterations, RAP selects the final trace from the tree. The paper notes several selection strategies (highest-`Q` root-to-terminal path; the iteration's highest-reward path; the most-visited leaf's path) and observes the **highest-reward-iteration** strategy "often yields the best results." Appendix A gives the full pseudocode (**Algorithm 1, RAP-MCTS**), and Appendix E describes an **adaptive prompting** trick (pre-computing demonstration intermediate states and truncating the trace as the tree deepens) used for the full Blocksworld experiment.

**§3.4 — RAP-Aggregation.** For tasks where only the **final answer** matters (math reasoning), RAP can produce multiple traces/answers from different MCTS iterations and **aggregate** them into one answer. RAP-Aggregation is **not** applied to plan generation or logical inference, which require a **complete reasoning trace** as output.

**Settings (§4, Appendix B).** Base LLM = **LLaMA-33B** by default (both RAP and baselines), sampling **temperature 0.8**, generation cut off at max length **2048** or a newline. The full Blocksworld analysis (§5.1) uses the larger **Llama-2 70B**. GPT-4 is used as a CoT baseline where resources allow. All experiments ran on **4 × NVIDIA A5000 (24 GB)** GPUs. All prompts are listed in Appendix C.

## Results

RAP is evaluated on three task families. *(All numbers below are verbatim; several source tables were `-layout`-displaced in text extraction and were **visually confirmed against the rendered PDF** pp. 5–9.)*

**Plan generation — Blocksworld, LLaMA-33B (Table 1).** Test cases are grouped by minimum actions required: **30 cases within 2 steps, 57 within 4 steps, 114 within 6 steps** (≤5 blocks each); the baseline prompts the LLM with **4 test cases + solutions**.

| Method | 2-step | 4-step | 6-step |
|---|---|---|---|
| CoT | 0.17 | 0.02 | 0.00 |
| CoT - pass@10 | 0.23 | 0.07 | 0.00 |
| CoT (GPT-4) | 0.50 | 0.63 | 0.40 |
| RAP(10) | 1.00 | 0.86 | 0.26 |
| **RAP(20)** | **1.00** | **0.88** | **0.42** |

`RAP(10)`/`RAP(20)` = MCTS iteration number 10/20; "pass@10" = 10 plans sampled, solved if any is correct (all other settings, incl. RAP, evaluate a **single** plan). CoT with LLaMA-33B "can only generate successful plans for a few 2-step cases, and completely fails on harder problems"; RAP "nearly [solves] all problems within 4 steps," achieving an **average success rate of 64%** across the 2/4/6-step problems. The 6-step search space "can be as large as **5⁶**," yet RAP finds a successful plan **42% of the time within 20 iterations**. Headline: **LLaMA-33B with RAP surpasses GPT-4 with CoT by a stated 33% relative improvement** (the paper's own figure; reported verbatim).

**Math reasoning — GSM8K, LLaMA-33B (Table 2).** 4-shot demonstrations for all methods.

| Method | Accuracy (%) |
|---|---|
| Chain-of-Thought | 29.4 |
| + SC(10) | 46.8 |
| Least-to-Most | 25.5 |
| + SC(10) | 42.5 |
| RAP(1) | 40.0 |
| RAP(10) | 48.6 |
| **+ aggr** | **51.6** |

RAP (single reward-selected trace) outperforms both CoT and least-to-most **with** Self-Consistency; **RAP-Aggregation** ("+ aggr") adds a further **~3%** to reach **51.6**. *(A minor paper-internal inconsistency: the running text states RAP "answers 48.8% of the problems correctly," whereas Table 2 lists RAP(10) = 48.6; both are transcribed here as printed — see `## Common confusions`.)*

**Logical reasoning — PrOntoQA, LLaMA-33B (Table 3).** Settings: "true" ontology, "random" rule ordering, examples mixing 3/4/5 reasoning hops, **500 examples**, **20 MCTS iterations** and **20 self-consistency samples**; both the final-answer (Prediction) accuracy and full-Proof accuracy are scored.

| Method | Pred Acc | Proof Acc |
|---|---|---|
| CoT | 87.8 | 64.8 |
| CoT + SC | 89.8 | — |
| **RAP (Ours)** | **94.2** | **78.8** |

RAP reaches **94.2%** prediction and **78.8%** proof accuracy — surpassing the CoT baseline by **14%** proof accuracy (78.8 − 64.8) and the SC-CoT baseline by **4.4%** prediction accuracy (94.2 − 89.8).

**Complex problems — full Blocksworld, Llama-2 70B (§5.1, Table 4).** The full Blocksworld dataset has **602 test cases**, grouped by minimum actions; two settings — **Easy** (demonstrations share the test case's minimum action count) and **Hard** (demonstrations drawn irrespective of it). RAP(10) with the adaptive-prompting technique (Appendix E):

| Setting | Method | 2-step | 4-step | 6-step | 8-step | 10-step | 12-step | All |
|---|---|---|---|---|---|---|---|---|
| Easy | CoT | 0.49 | 0.18 | 0.06 | 0.01 | 0.01 | 0.00 | 0.08 |
| Easy | RAP(10) | 1.00 | 0.99 | 0.75 | 0.61 | 0.32 | 0.32 | 0.65 |
| Hard | CoT | 0.22 | 0.14 | 0.02 | 0.02 | 0.00 | 0.00 | 0.05 |
| Hard | RAP(10) | 0.67 | 0.76 | 0.74 | 0.48 | 0.17 | 0.09 | 0.51 |

RAP maintains a "relatively high success rate" as CoT drops sharply on ≥6-step problems, supporting the claim that RAP is a **general** framework that improves reasoning "regardless of [the base LLM's] intrinsic capabilities."

**GSM8K over iterations (Figure 5).** Across all numbers of iterations/samples, **RAP-Aggregation consistently outperforms** the baselines — the advantage is largest when few iterations/samples are allowed (RAP finds reliable reasoning paths sooner under the reward's guidance).

**Reward-choice ablations (§5.2, Appendix F).**
- **Table 5 — Blocksworld** (R1 = action likelihood, R2 = task-specific, R3 = self-evaluation): the main-experiment setting `R1+R2` (row 1) scores **0.88**; adding self-evaluation (`R1+R2+R3`) slightly improves to **0.91**; single-reward baselines are much lower — `R1` only 0.46, `R2` only 0.21, `R3` only 0.14, and no reward 0.02.
- **Table 6 — GSM8K (first 300 examples)** (here R1 = state-transition **confidence**, R2 = action likelihood, R3 = self-evaluation): confidence + self-evaluation (`R1+R3`, row 1) gives RAP(1)/RAP(10)/+aggr = **0.410 / 0.450 / 0.503**; confidence alone (`R1`, row 2) = 0.350 / 0.447 / 0.490; confidence + action-likelihood (`R1+R2`, row 3) = 0.373 / 0.423 / 0.443. Takeaway: combining rewards helps, but **which** reward helps depends on the task — action likelihood is essential for plan generation but can hurt math with more iterations, while self-evaluation is the most broadly useful.

## Figures

*Figures deferred (text-first), consistent with the `agent`-batch precedent ([CoT](src-cot-2022.md), [Self-Consistency](src-self-consistency-2022.md), [ToT](src-tot-2023.md), [Self-Refine](src-self-refine-2023.md), [Zero-Shot Planners](src-zero-shot-planners-2022.md), [Plan-and-Solve](src-plan-and-solve-2023.md)).* The paper has **5 figures**: **Fig 1** (RAP overview — contrasting a linear Chain-of-Thought chain with RAP's world-model-plus-planning loop); **Fig 2** (how RAP instantiates state/action across the three tasks — Blocksworld plan generation, GSM8K math, PrOntoQA logic — each shown as a small reasoning tree with per-node rewards `r`); **Fig 3** (the four MCTS phases — selection / expansion / simulation / back-propagation — drawn over a Blocksworld tree); **Fig 4** (a case study comparing CoT's failed Blocksworld trace with RAP's successful one, with the explicit world states RAP predicts at each step); **Fig 5** (a line chart of GSM8K accuracy vs number of sampled paths/iterations for least-to-most, CoT, RAP, and RAP-aggr). Fig 5's per-point values are **figure-only** (no table) and are summarised qualitatively in `## Results`. All main quantitative results live in the inline **Tables 1–6** (`## Results`), each visually confirmed against the rendered PDF; the appendix also gives **Algorithm 1** (RAP-MCTS pseudocode) and the full prompt templates (Appendix C). No `figures_manifest` (figures not extracted this pass).

## Key innovation

**Reasoning recast as planning with a self-supplied world model.** Three linked ideas: **(1)** repurpose **one frozen LLM as both a world model and a reasoning agent** — by prompting, the same model both *proposes* reasoning steps and *predicts the world state* that each step produces, so reasoning becomes a simulatable **MDP**; **(2)** define a **composable reward** over reasoning steps (action likelihood, confidence of the state, LLM self-evaluation, task heuristics) that turns "is this a good step?" into a numeric signal a planner can optimise; **(3)** run **MCTS** to search the reasoning tree with **look-ahead and back-propagation**, giving deliberate, exploration/exploitation-balanced reasoning in place of one-shot autoregressive chains, plus **RAP-Aggregation** to ensemble traces when only a final answer is needed. It requires **no training** — pure inference-time planning over a frozen LLM — and yet lets **LLaMA-33B out-plan GPT-4** on Blocksworld, generalising across embodied planning, math, and logic.

## Lineage

**Grew out of**

- Kocsis, 2006, Bandit based Monte-Carlo planning (UCT) (`kocsis2006uct`; method; no page here). For: Reasoning via Planning (RAP), an LLM reasoning framework that uses the LLM as world model and agent and plans with Monte Carlo Tree Search. Kept: Monte Carlo Tree Search, a planning method that explores a tree of possible steps, with its rule (UCT) for balancing new paths against paths that already look good. Changed: The search is adapted to the reasoning of a language model: the possible next steps are sampled from the language model, because they cannot all be listed. “We adopt Monte Carlo Tree Search (MCTS) (Kocsis and Szepesvári, 2006; Coulom, 2007), a powerful planning algorithm” (PDF p. 4)
- Coulom, 2007, Efficient selectivity and backup operators in Monte-Carlo tree search (`coulom2006mcts`; method; no page here). For: Reasoning via Planning (RAP). Kept: the tree search with its four phases (selection, expansion, simulation, back-propagation). Changed: the tree holds reasoning steps; actions are sampled from a language model, next states are predicted by the same model, and first visits are ranked by light local rewards. “We adopt Monte Carlo Tree Search (MCTS) (Kocsis and Szepesvári, 2006; Coulom, 2007), a powerful planning algorithm that strategically explores the space of reasoning trees and strikes a proper balance between exploration and exploitation to find high-reward reasoning traces efficiently.” (PDF p. 4)

**Line of research**

- internal world model of humans, mental models: Johnson-Laird 1983 and 2010; Gentner and Stevens 2014.

**Source not named**

- the language model used as its own world model: no source named for this step.
- reward design (likelihood of the action, confidence of the state, self-evaluation): no source named.

**Led to**

- [LATS](src-lats-2023.md) (method)

## Connections

- [src-llama-2023](src-llama-2023.md) (uses) LLaMA: LLaMA is by default the language model that RAP prompts, both for its own method and for the methods it is compared with. Llama 2, a later version, is used for the harder planning problems.
- [src-cot-2022](src-cot-2022.md) (compares-with) Chain-of-thought prompting: Chain-of-thought prompting, which has a model write out intermediate reasoning steps, is the main method RAP is compared with. RAP adds a predicted state of the world to the steps and searches a tree of possible steps.
- [src-self-consistency-2022](src-self-consistency-2022.md) (compares-with) Self-consistency: Self-consistency, which samples several reasoning chains and takes the answer most of them give, is added to the baselines in the experiments. RAP instead searches a tree of reasoning steps, guided by rewards.
- [src-tot-2023](src-tot-2023.md) (compares-with) Tree of Thoughts: The paper names Tree of Thoughts as concurrent work that searches for better reasoning paths, either following one path to its end or trying several side by side. It says that, unlike RAP, Tree of Thoughts does not formally introduce a world model, a model that predicts the state after each step.
- [src-world-models-2018](src-world-models-2018.md) (compares-with) World Models: RAP cites the paper World Models for what a world model is: it predicts the next state after an action. Earlier work of this kind learns the model and trains a rule for choosing actions inside it; RAP uses a general language model as world model.
- [src-plan-and-solve-2023](src-plan-and-solve-2023.md) (contrasts-with) Plan-and-Solve Prompting: Both speak of planning before a language model answers. Plan-and-Solve prompts the model to divide the task into subtasks and carry them out; RAP searches a tree of possible steps and predicts where each would lead.
- [src-self-refine-2023](src-self-refine-2023.md) (contrasts-with) Self-Refine: In both, a language model judges its own output. Self-Refine uses the feedback to rewrite the output again and again; RAP turns the judgement of a reasoning step into a reward that guides its search.
- [src-zero-shot-planners-2022](src-zero-shot-planners-2022.md) (contrasts-with) Language models as zero-shot planners: Both let a language model make plans without further training. Zero-Shot Planners translates the plan of the model into actions that the environment admits; RAP lets the model predict the outcome of each step and searches for a good sequence.
- [src-alphago-2016](src-alphago-2016.md) (related) AlphaGo: Both look ahead with Monte Carlo tree search, a method that explores promising branches of a tree of possible steps. AlphaGo searches moves in the game of Go with trained networks; RAP searches reasoning steps with a language model.
- [in-context-learning](../concepts/in-context-learning.md) (related) In-context learning: RAP can give the model worked examples when asking it to propose possible next steps. A separate prompt asks the same model to predict what follows a chosen step.
- [llm-agent-lineage](../lineages/llm-agent-lineage.md) (treated-in) Lineage of language-model agents: Shows the descent of this work among related ones.
- [src-lats-2023](src-lats-2023.md) (led-to) LATS: A later paper whose core contribution grew out of this one.

## Common confusions

- **RAP is a *reasoning/planning framework*, not a new neural model.** It introduces no architecture and trains nothing — it is **inference-time search** (MCTS) over a **frozen** LLM driven by prompts. (Hence `architecture_family: other`, `paradigm: other`.)
- **RAP borrows RL/planning machinery but is *not* reinforcement learning.** It uses MDP language (state/action/reward), a `Q` value function, MCTS, and UCT — the same toolkit as AlphaZero — but **no policy or value network is trained**. The `Q` values are computed *at inference* from MCTS rollouts of a frozen model; there is no gradient update, no self-play training. Calling RAP "RL" overstates it.
- **"World model" here = the LLM predicting the next reasoning state, not a separate learned simulator.** RAP repurposes the *same* LLM (via a different prompt) to predict `s_{t+1}` — it does not train a dynamics model as in model-based RL (Dreamer/MuZero). The world model can hallucinate a wrong next state.
- **The two roles are one model.** "World model" and "reasoning agent" are the **same frozen LLM** prompted differently — not two models, and not a fine-tuned pair.
- **RAP-Aggregation ≠ always on.** It is applied **only** to tasks needing just a final answer (math reasoning). Plan generation and logical inference need a **complete trace**, so RAP-Aggregation is **not** used there.
- **The reward labels R1/R2 differ between the two ablation tables (R3 = self-evaluation in both).** In **Table 5** (Blocksworld) R1 = action likelihood, R2 = task-specific, R3 = self-evaluation; in **Table 6** (GSM8K) R1 = state-transition **confidence**, R2 = action likelihood, R3 = self-evaluation. So R3 is self-evaluation in both tables, but R1 and R2 denote different rewards — don't read the R1/R2 columns as the same rewards across tables.
- **Table 2's RAP number: 48.6 vs the prose's "48.8%".** Table 2 lists RAP(10) = **48.6** (and RAP(1) = 40.0, +aggr = 51.6); the running text says RAP "answers 48.8% of the problems correctly." This is a small **internal inconsistency in the paper**; the wiki transcribes both as printed and treats the **table value (48.6)** as the tabulated figure — it does **not** silently pick one or "correct" the source (academic-integrity: numbers are copied verbatim).
- **"RAP(10)" vs "RAP(1)" vs "+aggr" are MCTS-iteration / aggregation settings, not model sizes.** The superscript/parenthetical is the number of MCTS iterations (or samples); "+ aggr" is RAP-Aggregation layered on top.

## Glossary terms

- **RAP (Reasoning via Planning)** — a framework that solves multi-step LLM reasoning as **planning**: repurpose a frozen LLM as both a world model and a reasoning agent, define rewards over reasoning steps, and search the reasoning tree with MCTS.
- **World model (in RAP)** — the LLM, prompted to **predict the next reasoning state** `s_{t+1}` given the current state `s_t` and an action `a_t`; the transition function of the reasoning MDP.
- **Reasoning agent (in RAP)** — the same LLM, prompted to **propose actions** (reasoning steps) from the current state.
- **State / action (task-instantiated)** — Blocksworld: block configuration / a block move; math: intermediate-variable values / a sub-question; logic: the focused fact / a rule choice.
- **Reward (RAP)** — a step-quality signal composed from **action likelihood**, **confidence of the state**, **LLM self-evaluation** ("Is this reasoning step correct?" → P("Yes")), and **task-specific heuristics**.
- **MCTS (Monte Carlo Tree Search)** — the planning algorithm RAP uses: iterate **selection → expansion → simulation → back-propagation** to grow a reasoning tree and update state-action values `Q(s, a)`.
- **UCT (Upper Confidence bounds applied to Trees)** — the selection rule (Eq. 1) balancing exploitation (`Q`) and exploration (visit-count uncertainty), weighted by `w`.
- **RAP-Aggregation** — aggregating the answers of multiple MCTS traces into one final answer; used only when a single final answer is required (math), not for plan generation or logic.
- **Blocksworld / GSM8K / PrOntoQA** — the plan-generation / math-reasoning / logical-reasoning benchmarks used for evaluation.

## Quotes

- "we propose a new LLM reasoning framework, Reasoning via Planning (RAP). RAP repurposes the LLM as both a world model and a reasoning agent, and incorporates a principled planning algorithm based on Monte Carlo Tree Search for strategic exploration in the vast reasoning space." (Abstract)
- "RAP with LLaMA-33B even surpasses CoT with GPT-4, achieving 33% relative improvement in a plan generation setting." (Abstract)
- "The deficiency stems from the key fact that LLMs lack an internal world model to predict the world state … and simulate long-term outcomes of actions." (Abstract)
- "Note that the full reasoning trace is simulated by the LLM itself (as a reasoning agent with an internal world model) without interacting with the external real environment. This resembles humans contemplating a possible plan in their minds." (§3.1)
- "In this work, we mainly focus on utilizing frozen LLMs, whose abilities might be bounded by the pre-training." (Limitations)

## Open Questions

- **How much is the world model actually "modelling"?** RAP's world model is the same frozen LLM prompted to describe the next state. When it predicts an unfaithful state (a hallucinated block configuration or wrong intermediate value), the whole search is misled. How often does the world-model step err, and how much of RAP's gain is robust planning vs simply the base LLM being a decent next-state predictor on these tasks?
- **Cost of search.** MCTS runs many LLM calls per problem (expansion samples `d` actions, simulation rolls out to terminal, over 10–20 iterations). The paper reports success rates but not a like-for-like **compute/latency** comparison against CoT / Self-Consistency at matched budget. Is RAP's advantage preserved when baselines are given the same number of LLM calls?
- **Reward engineering & generality.** The reward is hand-composed per task (action likelihood, confidence, self-evaluation, task heuristics) and the ablations show **which reward helps depends on the task** (action likelihood essential for Blocksworld, can hurt math). How much task-specific reward tuning does a *new* domain require, and can the reward be made task-agnostic?
- **Ceiling set by the frozen LLM.** The paper itself flags that frozen-LLM abilities are bounded by pre-training and leaves **fine-tuning the LLM to be a better world model / reasoner** (and combining external tools) to future work. Would a lightly fine-tuned world model close the remaining gaps (e.g. 6-step Blocksworld, hard full-Blocksworld)?
- **Relevance to the owner's domain (bridge note):** The transferable pattern is **"turn one-shot generation into deliberate, look-ahead search: define a state, a transition model, and a reward, then plan."** In health-data/decision work this is exactly the shape of **decision-analytic modelling** (Markov decision models, decision trees, microsimulation) — and RAP hints at an **agentic** version where an LLM proposes analysis/decision steps, "simulates" their consequences, and scores branches before committing. **Caveat (this paper's own lesson):** RAP's world model is a *fallible prompted LLM* with no calibrated uncertainty and its rewards are heuristic self-judgments — so any such use in a rigorous setting needs the "transition model" and "reward" to be **data-grounded, validated, and uncertainty-quantified** (a real decision model), with the LLM confined to *proposing* structure that a human and formal methods then check — the same discipline the vault's data-analysis rules require. A candidate `wiki/concepts/` bridge page: "LLM reasoning as search/planning (world models, MCTS, and the reasoning-as-MDP view)."

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-07-01 — **Ingested** from `raw/papers/src-rap-2023.pdf` → `draft` (category `agent`, architecture `other`, paradigm `other`). The 8th `agent`-batch (batch 2) page and a keystone of the "LLM reasoning as deliberate search/planning" line — a world-model + MCTS reframing of multi-step reasoning, sibling to the **concurrent** [Tree of Thoughts](src-tot-2023.md) and a generalisation of [Chain-of-Thought](src-cot-2022.md) that reuses [Self-Consistency](src-self-consistency-2022.md)'s sample-and-aggregate. `citation_key` `hao2023rap` (first author Shibo Hao, UC San Diego, *equal-contribution with Yi Gu; verified from the PDF p.1 byline); `arxiv_id` 2305.14992 (in-hand v2, verified from the PDF margin + title-match); `year` `2023`; `venue` **arXiv-only** (no publication venue stated in the source PDF — EMNLP-Findings NOT asserted). `lineage: [wei2022chain, wang2023selfconsistency]`; ToT deliberately excluded from lineage (concurrent, not ancestor). Figures deferred (text-first, per the agent-batch precedent) — the 5 figures are conceptual diagrams carrying no main-result number absent from the inline tables (Fig 5's per-point values are figure-only → summarised qualitatively). Tier-1 light review 8/8 pass; Tables 1–6 + Eq 1/2 + the geometric-mean reward all VISUALLY CONFIRMED against the rendered PDF pp.5–9 (Table 2 GSM8K + Table 4 full-Blocksworld had heavy `-layout` displacement → render-reconstructed).
- 2026-07-01 — **`draft → audit-passed`** (Gate 1+2 substantive adversarial + genuine cross-model; audit-id `0635p44r`; report `_meta/audit-reports/2026-07-01-0635-src-rap-2023.md`). Gate 1 = 7 fresh-spawn Opus theme-rounds R1–R7 → **0 Critical / 0 Major / 6 Minor** → first-pass **passed** (no V-round needed; the model-version trap — LLaMA-33B default vs Llama-2 70B full-Blocksworld — and ToT-concurrency both passed). FIX-1 = the 6 Minor + an R4 attribution flag, 9 prose/frontmatter-key edits (zero source numbers touched): standardised the reward name to the paper's "confidence of the state"; restored the verbatim self-evaluation quote "Is this reasoning step correct?"; corrected the Common-confusions headline (R3 = self-evaluation in **both** ablation tables, only R1/R2 differ); scoped the 🎓 GPT-4 comparison to Blocksworld plan generation; clarified that the paper's "also known as self-consistency" glosses the baselines' general ensembling, not RAP-Aggregation as a named method; added external-context markers + an Algorithm-1-vs-§3.3 argmax note. FIX-1 was independently re-verified adversarially (blind Opus, source-grounded) → ALL-CLEAR. Gate 2 = genuine cross-model GPT-5 (`codex exec -m gpt-5.5`, smoke `MODEL=GPT-5`) → **`verified=51 mismatch=0 extraction-suspect=3 not-in-source=0` → CLEAN**; the 3 EXTRACTION-SUSPECT (math-glyph loss: the 5⁶ superscript, the Eq-1 √, the geometric-mean sub/superscripts) were **blind-adjudicated** against the PDF render → all resolved-in-favour (reconciliation invariant satisfied). Final verdict **passed** (0C/0M residual).
- 2026-07-01 — **`audit-passed → ai-verified`** (Gate 3 teaching/coherence/lineage; gate3-id `0653p44r`; report `_meta/audit-reports/2026-07-01-0653-src-rap-2023-gate3.md`). 3 fresh-spawn blind Opus lenses (teaching-accuracy / links-lineage / cross-page-coherence) → **0 Critical / 0 Major residual**. Lens A re-confirmed the tutor layer (GPT-4-scoping to Blocksworld plan-gen, reward definitions, frozen/no-training, analogy honesty); its 2 actionable Minors were fixed in FIX-1 (attributed "more principled" to RAP's own §2 claim; "UCB/UCT"→"UCT (UCB applied to trees)"), 1 TL;DR-gloss Minor left as an intentional simplification. Lens B returned 0 findings (all 12 links + lineage + Connections verbs resolve/correct; ToT a sibling; AlphaZero/MuZero-not-AlphaGo precise). Lens C found no contradiction with any trusted page (ToT-concurrency bidirectionally consistent; `## Knowledge Conflict` correctly absent); its 1 Minor — the AlphaZero citation year (2017 here vs 2018 on the AlphaGo page) — was adjudicated a **no-change**: RAP's own reference cites Silver et al. 2017 (arXiv:1712.01815), so the page faithfully reports RAP's own citation (academic-integrity ABSOLUTE). Five AI-audit fields preserved; `ai-verified` is the autonomous loop's ceiling reached by AI audit alone (§0; `canonical` = an optional later human-review step).

</details>

