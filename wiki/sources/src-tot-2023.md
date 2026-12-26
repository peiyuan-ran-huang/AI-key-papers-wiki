---
title: "Tree of thoughts: deliberate problem solving with large language models (ToT)"
type: source
tags: [tree-of-thoughts, LLM, NLP, prompting, reasoning, search, planning, chain-of-thought, in-context-learning, deliberate-reasoning, problem-solving, BFS, DFS]
created: 2026-06-26
last_updated: 2026-12-26
status: cross-verified
sources: [yao2023tree]
citation_key: yao2023tree
arxiv_id: "2305.10601"
year: 2023
category: agent
architecture_family: other
paradigm: other
key_innovation: "Generalizing chain-of-thought prompting into a deliberate tree search over 'thoughts' (coherent intermediate language steps): at each state the LM generates multiple candidate thoughts, the LM itself heuristically self-evaluates how promising each partial solution is, and classical search (BFS / DFS) explores the resulting tree with lookahead and backtracking — a training-free, inference-only framework that lifts GPT-4 on Game of 24 from 4% (chain-of-thought) to 74%."
lineage: [newell1959gps, newell1972problem, wang2023selfconsistency, wei2022chain]
task: deliberate-problem-solving
venue: "NeurIPS 2023 (arXiv:2305.10601)"
audit_scope: facts-and-teaching
audited_on: 2026-07-07
audited_by: paper-audit-v0.8.0
cross_model_verified_by: codex(gpt-5.5)
cross_model_verified_on: 2026-07-07
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-07-07, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Tree of Thoughts: Deliberate Problem Solving with Large Language Models (2023)

## TL;DR
**Tree of Thoughts (ToT)** is a training-free **inference framework** that lets a language model solve problems by *deliberate search* instead of one left-to-right pass. It generalizes [chain-of-thought (CoT)](src-cot-2022.md) prompting: where CoT writes a single chain of intermediate steps, ToT treats problem-solving as exploring a **tree** whose nodes are partial solutions and whose units are **"thoughts"** — coherent chunks of language (a word, an equation, a paragraph-plan) that each move one step toward an answer. A ToT instance answers four design questions: (1) how to **decompose** a problem into thought steps, (2) how to **generate** candidate thoughts at each state, (3) how to **evaluate** states (crucially, by using *the LM itself* to reason about how promising a partial solution is — a "sure/likely/impossible" or 1–10 self-judgement), and (4) what **search algorithm** (breadth-first or depth-first search) to run over the tree, with **lookahead and backtracking**. On three tasks invented to be hard for GPT-4 — **Game of 24, Creative Writing, and 5×5 Mini Crosswords** — ToT sharply outperforms standard and CoT prompting; the headline result is **Game of 24, where GPT-4 + CoT solves 4% of tasks but GPT-4 + ToT solves 74%**. No fine-tuning, no extra training, no learned value model — only prompting an off-the-shelf LM, plus a classical search loop around it.

## 🎓 For the newcomer

- **Intuition** — A normal language model answers by generating text one token at a time, left to right, never reconsidering. That is fine for easy questions but brittle for anything needing planning or trial-and-error: one bad early commitment dooms the whole answer. [Chain-of-thought](src-cot-2022.md) helped by making the model *show its work* in a single chain of steps — but it is still one straight line, with no branching, no looking ahead, and no going back. **Tree of Thoughts adds exactly those three things.** Instead of one chain, the model explores a *tree* of possible partial solutions. At each point it (1) proposes several different next "thoughts" rather than just one, (2) **rates how promising each one looks** — and here is the clever part: it asks *the same model* to judge "can this partial solution still reach the goal? sure / likely / impossible", and (3) uses a classic search procedure (try the most promising branches first; if a branch dead-ends, **backtrack** and try another). So the model gets a slow, deliberate "second mode" of thinking layered on top of its fast, automatic text generation. Nothing about the model is retrained — ToT is purely a smarter *way of using* the model at answer time.
- **Prerequisites** — [chain-of-thought prompting](src-cot-2022.md) (the single-chain method ToT generalizes); [self-consistency / CoT-SC](src-self-consistency-2022.md) (sample many *full* reasoning chains and majority-vote on the final answer — ToT subsumes this as a special case with no per-step branching or evaluation); [language model](../concepts/language-model.md) (predicts the next token); [prompting](../concepts/prompting.md), [in-context learning](../concepts/in-context-learning.md) and [few-shot](../concepts/few-shot.md) / [zero-shot](../concepts/zero-shot.md) (steering a frozen model through its input, **no weight updates**); and the classical-AI ideas of **search over a tree** — *breadth-first search (BFS)* explores level by level, *depth-first search (DFS)* dives down one branch and backtracks; *heuristic* search uses a cheap "how good is this state?" estimate to decide where to look next.
- **Analogy** *(analogies — they illuminate, they are not identities)* —
  - **ToT ↔ a clinician's differential-diagnosis workup.** Faced with an ambiguous case, a clinician does not commit to the first diagnosis that comes to mind. They **generate several candidate explanations** (the branches/thoughts), order cheap tests to **rate how plausible each is** (the state evaluator), **drop the implausible ones** (pruning), and if a line of reasoning dead-ends, **backtrack** to reconsider earlier branches. ToT formalizes this exact *generate → evaluate → prune → backtrack* loop for an LM. *(Disanalogy to flag: a clinician's tests bring in genuinely external evidence; ToT's "evaluator" is the **same model** reasoning about its own partial solutions, so it can be confidently wrong in a correlated way — e.g. the paper finds GPT-4 sometimes prunes a crossword state that is actually solvable because it doesn't recognise a rare word.)*
  - **The LM state-evaluator ↔ a screening / triage heuristic.** ToT's value judgement only needs to be *approximately* helpful — promote good states, eliminate clearly-bad ones, and keep the rest as a "maybe" — exactly like a triage score that need not be a perfect prognosis, just good enough to decide who to look at first. The paper says valuations "do not need to be perfect, and only need to be approximately helpful for decision making."
  - **Exploring a tree of thoughts ↔ a multiverse / specification-curve analysis.** Rather than committing to one analytic path, an epidemiologist can run **many defensible specifications** and reason across them. ToT likewise refuses to commit to one left-to-right chain and instead explores alternatives. *(Disanalogy: a multiverse analysis **reports the whole distribution** of results for transparency, whereas ToT **searches and prunes toward a single best answer** — its goal is to *find* a good path, not to display all of them.)*
  - **System 1 / System 2 (the paper's own framing).** ToT explicitly borrows Kahneman's *Thinking, Fast and Slow* dual-process picture: an LM's token-by-token generation is like fast, automatic **"System 1"**; ToT adds a slow, deliberate **"System 2"** that maintains alternatives and plans. (This is the authors' framing, not just an analogy of mine.)
- **Why it mattered** — *Within this paper:* it showed that wrapping a frozen LM in a **classical search loop with LM-based self-evaluation** unlocks problem-solving that single-pass prompting falls far short of (4% → 74% on Game of 24, where even best-of-100 CoT reaches only 49%), and that the LM can serve as a *third kind* of search heuristic — neither hand-programmed (like Deep Blue) nor learned from data (like AlphaGo), but **deliberated in language**. *External context, not claimed in this 2023 paper:* ToT became one of the canonical "**LLM reasoning as search**" methods, the conceptual bridge from single-chain prompting ([CoT](src-cot-2022.md), [self-consistency](src-self-consistency-2022.md)) toward search- and agent-style reasoning systems (e.g. [Language Agent Tree Search](src-lats-2023.md), [MCTS-over-thoughts (RAP)](src-rap-2023.md)), both now vault pages.

## Background
By 2023, scaled-up language models — GPT [25, 26, 1, 23] and PaLM [5] — could perform a wide range of reasoning tasks, but, the authors observe, "underlying all this progress is still the original autoregressive mechanism for generating text, which makes token-level decisions one by one and in a left-to-right fashion." The paper asks whether that simple mechanism is "sufficient for a LM to be built toward a general problem solver."

The motivation is drawn from **human cognition** and **classical AI**:
- **Dual-process theory.** Research on "dual process" models distinguishes a fast, automatic, unconscious mode (**"System 1"**) from a slow, deliberate, conscious mode (**"System 2"**) [30, 31, 16, 15]. An LM's associative token-level choices resemble System 1; the paper proposes augmenting them with a System-2 planning process that "(1) maintains and explores diverse alternatives for current choices instead of just picking one, and (2) evaluates its current status and actively looks ahead or backtracks to make more global decisions."
- **Classical problem-solving as search.** Returning to Newell, Shaw, and Simon's 1950s work [21, 22], the paper recalls that human problem-solving was characterized as **search through a combinatorial problem space, represented as a tree** — nodes are partial solutions, branches are operators that modify them, and heuristics guide which branch to take.

The paper formalizes the existing LM methods it builds on and compares against (notation: $`p_\theta`$ is a pre-trained LM with parameters $`\theta`$; lowercase $`x, y, z, s`$ are language sequences):
- **Input–output (IO) prompting**: $`y \sim p_\theta^{IO}(y\mid x)`$ — wrap input $`x`$ with instructions and/or few-shot examples and read off the output directly.
- **[Chain-of-thought (CoT)](src-cot-2022.md) prompting** [38]: introduce a chain of thoughts $`z_1, \dots, z_n`$ to bridge $`x`$ and $`y`$, each $`z_i`$ a coherent intermediate step, sampled as one continuous sequence $`[z_{1\cdots n}, y] \sim p_\theta^{CoT}(z_{1\cdots n}, y\mid x)`$. The decomposition of thoughts is "left ambiguous."
- **[Self-consistency with CoT (CoT-SC)](src-self-consistency-2022.md)** [36]: sample $`k`$ i.i.d. CoT chains and return the **most frequent** output. It improves on CoT, but "within each chain there is no local exploration of different thought steps, and the 'most frequent' heuristic only applies when the output space is limited."

These two shortcomings — **no local exploration of alternatives within a thought process** (the branches), and **no planning / lookahead / backtracking** (the heuristic-guided search) — are exactly what ToT addresses.

## Method
ToT frames any problem as a **search over a tree** where each **node is a state** $`s = [x, z_{1\cdots i}]`$ — the input plus the sequence of thoughts so far (a *partial solution*). A **thought** $`z_i`$ is "a coherent language sequence that serves as an intermediate step toward problem solving." A concrete ToT instantiation answers **four questions**:

**1. Thought decomposition.** Unlike CoT (which samples thoughts without explicit decomposition), ToT uses problem structure to design thought steps. A thought should be "small" enough that the LM can generate promising, diverse candidates, yet "big" enough that the LM can evaluate its prospect. (Per Table 1: a thought is a few words for Crosswords, a line of equation for Game of 24, or a whole writing-plan paragraph for Creative Writing.)

**2. Thought generator $`G(p_\theta, s, k)`$.** Two strategies to generate $`k`$ candidate next-thoughts from a state $`s`$:
- **(a) Sample** $`k`$ i.i.d. thoughts from a CoT prompt: $`z^{(j)} \sim p_\theta^{CoT}(z_{i+1}\mid s)`$. Better when the thought space is rich (e.g. each thought is a paragraph), so i.i.d. samples give diversity. *(Used for Creative Writing, Figure 4.)*
- **(b) Propose** thoughts sequentially with a "propose prompt": $`[z^{(1)}, \dots, z^{(k)}] \sim p_\theta^{propose}(z_{i+1}^{(1\cdots k)}\mid s)`$. Better when the thought space is constrained (a word or a line), so proposing in one context avoids duplication. *(Used for Game of 24, Figure 2, and Crosswords, Figure 6.)*

**3. State evaluator $`V(p_\theta, S)`$.** Given a frontier of states, the evaluator estimates progress toward the solution — a **heuristic for search**. The novelty: rather than a programmed heuristic (e.g. Deep Blue [3]) or a learned one (e.g. AlphaGo [29]), ToT proposes a **third alternative — use the LM to deliberately reason about states.** Two strategies:
- **(a) Value each state independently**: $`V(p_\theta, S)(s) \sim p_\theta^{value}(v\mid s)`$, producing a scalar (e.g. 1–10) or a classification (e.g. **sure/likely/impossible**) turned into a value — via "few lookahead simulations … plus commonsense." Valuations "do not need to be perfect, and only need to be approximately helpful for decision making."
- **(b) Vote across states**: $`V(p_\theta, S)(s) = \mathbb{1}[s = s^*]`$, where a "good" state $`s^*`$ is voted out by comparing states in a vote prompt — natural when success is hard to value directly (e.g. passage coherency). "Similar in spirit to a 'step-wise' self-consistency strategy."

**4. Search algorithm.** ToT plugs in a search procedure over the tree (leaving advanced ones like A\* [11] and MCTS [2] for future work):
- **Breadth-first search (BFS, Algorithm 1)** — maintains the **$`b`$ most promising states per step**. Used for Game of 24 and Creative Writing, where tree depth is limited ($`T \le 3`$). At each step $`t`$: expand the kept states into all candidate next-states $`S_t' = \{[s, z] \mid s \in S_{t-1}, z \in G(p_\theta, s, k)\}`$, score them with $`V`$, and keep the top $`b`$: $`S_t = \arg\max_{S \subset S_t', |S|=b} \sum_{s\in S} V_t(s)`$.
- **Depth-first search (DFS, Algorithm 2)** — explores the most promising state first until the output is reached ($`t > T`$) or the evaluator deems the state impossible ($`V(p_\theta, \{s\})(s) \le v_{th}`$ for a value threshold $`v_{th}`$), in which case the subtree is **pruned** (trading exploration for exploitation); DFS then **backtracks** to the parent.

**Conceptual benefits.** ToT is (1) **General** — IO, CoT, CoT-SC, and self-refinement "can be seen as" special cases of ToT (trees of limited depth/breadth; Figure 1); (2) **Modular** — base LM, thought decomposition, generation, evaluation, and search vary independently; (3) **Adaptable** — to different problem properties, LM capabilities, resource constraints; (4) **Convenient** — "no extra training is needed, just a pre-trained LM is sufficient."

**Common experimental setup.** Unless stated otherwise, experiments use a **Chat Completion mode GPT-4** with **sampling temperature 0.7** (experiments done between **May 5–16, 2023**).

## Results
*All numbers below are transcribed verbatim from the source (v2, the NeurIPS-2023 camera-ready). Success rates in %. Table 3's values were cross-checked against the visual PDF render because the `-layout` text extraction displaced its row labels (the underlying numbers are unchanged).*

### Game of 24 (Table 2)
A mathematical reasoning game: use 4 numbers and basic arithmetic (+ − * /) to make 24. **Data:** scraped from 4nums.com (1,362 games sorted easy→hard by human solving time); a hard subset indexed **901–1,000** is used, with **success rate reported across 100 games**. Success = a valid equation equal to 24 using each input number exactly once. **ToT setup:** decompose into **3 steps** (one equation each), a single "propose prompt", **BFS with $`b = 5`$**, evaluate each candidate as **sure/maybe/impossible**, sampling the value **3 times** per thought.

| Method | Success |
|---|---|
| IO prompt | 7.3% |
| CoT prompt | 4.0% |
| CoT-SC (k=100) | 9.0% |
| **ToT (ours) (b=1)** | **45%** |
| **ToT (ours) (b=5)** | **74%** |
| IO + Refine (k=10) | 27% |
| IO (best of 100) | 33% |
| CoT (best of 100) | 49% |

IO, CoT, and CoT-SC "perform badly," at 7.3%, 4.0%, and 9.0%. ToT with $`b=1`$ already reaches **45%**; $`b=5`$ reaches **74%**. Even **best-of-100 CoT (49%)** stays "much worse than exploring more nodes in ToT ($`b>1`$)." **Error analysis (Figure 3b):** "around **60% of CoT samples already failed the task after generating the first step**" (the first three words, e.g. "4 + 9") — highlighting the brittleness of direct left-to-right decoding. The "IO + Refine" baseline is an iterative-refine approach (≤10 iterations, with groundtruth correctness feedback) reaching 27%.

### Creative Writing
Input: 4 random sentences; output: a coherent 4-paragraph passage **ending in the 4 input sentences** respectively. **Data:** 100 inputs from randomwordgenerator.com (no groundtruth). **Evaluation:** a GPT-4 zero-shot **1–10 coherency score** (sample 5 scores, average; the 5 scores are usually consistent, SD ≈ **0.56** on average) and **blind human pairwise** comparison over 100 inputs. **ToT setup:** depth 2 (one intermediate thought step), **$`b=1`$**; the LM generates **$`k=5`$ plans** and votes (5 votes) for the best, then generates **$`k=5`$ passages** from the best plan and votes for the best.

- **GPT-4 coherency scores (Figure 5a):** ToT **7.56** > CoT **6.93** > IO **6.19** (averaged over 100 tasks).
- **Human comparison (Figure 5b):** humans prefer **ToT over CoT in 41 / 100** passage pairs, **CoT over ToT in 21**, and find **38** "similarly coherent."
- **Iterative-refine** is effective here: it improves **IO coherency 6.19 → 7.67** and **ToT coherency 7.56 → 7.91** — suggesting refinement is "a third approach to thought generation in the ToT framework" (new thoughts from refining old ones).

### Mini Crosswords (Table 3)
A harder, deeper search: solve **5×5 mini crosswords** (the goal being to test the LM as a general problem solver, not to beat specialized crossword pipelines [34]). **Data:** scraped from GooBix (156 games of 5×5); **20 test games** at indices 1, 6, …, 91, 96, and **5 prompting games** (136, 141, 146, 151, 156). Output = a 5×5 = 25-letter board. **Three success levels:** correct **letters** (25/game), **words** (10/game), and **games**. **ToT setup:** **DFS** (Algorithm 2), thoughts constrained not to change filled words (so ≤ 10 intermediate steps); propose prompt sampled 5 times with a confidence level; states translated into letter constraints and pruned if any remaining clue is deemed "impossible"; **DFS limited to 100 steps**.

| Method | Letter | Word | Game |
|---|---|---|---|
| IO | 38.7 | 14 | 0 |
| CoT | 40.6 | 15.6 | 1 |
| **ToT (ours)** | **78** | **60** | **20** |
| +best state | 82.4 | 67.5 | 35 |
| −prune | 65.4 | 41.5 | 5 |
| −backtrack | 54.6 | 20 | 5 |

IO and CoT reach a word-level success **below 16%**; **ToT** reaches **60% word-level** and **solves 4/20 games** (= 20% game-level). Ablations: outputting from the **oracle best DFS state ("+best state")** raises game success to **7/20 (35%)**; **ablating pruning ("−prune")** generally hurts (1/20 games); **ablating backtracking ("−backtrack")** — a greedy $`b=1`$ search allowing overwrites for ≤20 steps — drops word success to **20%**, confirming backtracking matters. The paper notes the state evaluator is imperfect: it can prune a state that is actually solvable because GPT-4 doesn't recognise rare/obsolete words (e.g. "agend").

### Appendix B — additional experiments
- **B.1 New tasks, zero-shot ToT-BFS (Table 4, GPT-4):** ToT improves over CoT on GSM8K and StrategyQA, but only slightly (GPT-4+CoT is already strong on these, and "StrategyQA's bottleneck is external knowledge, not reasoning"). GSM8K / StrategyQA: **IO 51 / 73, CoT 86 / 82, ToT 90 / 83.**
- **B.2 Weaker LM, GPT-3.5-turbo (Tables 5–6):** "ToT > CoT > IO" still holds. *Game of 24 (GPT-4 / GPT-3.5):* IO 7.3% / 6%, CoT 4.0% / 3%, **ToT 74% / 19%** (the GPT-3.5 Game-of-24 run "changed 1-shot proposal prompt to 3-shot to make it work"). *Creative Writing (GPT-4 / GPT-3.5):* IO 6.19 / 4.47, CoT 6.93 / 5.16, ToT 7.56 / 6.62. On Game of 24, mixing models gives **GPT-4 generation + GPT-3.5 evaluation = 64%** vs **GPT-3.5 generation + GPT-4 evaluation = 31%**, suggesting the bottleneck is **thought generation**.
- **B.3 Cost and efficiency (Tables 7–8):** ToT needs far more computation. On Game of 24, ToT uses ~**5.5k** completion tokens per problem — close to 100 CoT trials (~**6.7k** tokens) — but outperforms best-of-100 CoT; per-case cost ≈ **\$0.74** (ToT) vs \$0.13 (IO best-of-100) / \$0.47 (CoT best-of-100). On Creative Writing, ToT costs ≈ **\$0.32**/case (~5× IO/CoT). Running the main Game-of-24 + Creative-Writing ToT experiments cost about **0.74×100 + 0.32×100 = \$106**; Crosswords' DFS experiments are "also within 100 dollars." (Note: the paper's **Table 8 caption mistakenly reads "Cost analysis on Game of 24" but its content is Creative Writing** — confirmed by the body text; transcribed here as the data, not the caption, indicates.)

## Figures
*Figures pending optional backfill.* The paper has 6 figures + 8 tables. **No transcribable quantitative content is lost by deferral** — every result number lives in the inline tables above:
- **Figure 1** — schematic comparing IO / CoT / CoT-SC / ToT problem-solving (a conceptual diagram of rectangles-as-thoughts; no numbers).
- **Figure 2** — ToT in Game of 24: example (a) thought-generation "propose prompt" and (b) "value prompt" valuation (worked trajectory, no metrics beyond the example).
- **Figure 3** — Game of 24 (a) scale analysis (success vs nodes visited, the curve through the $`b=1\cdots5`$ points whose endpoint values are in Table 2) and (b) error analysis (the "~60% of CoT fail at step 1" bar chart, captured in `## Results`).
- **Figure 4** — a worked Creative-Writing deliberate-search step (5 plans → 5 votes → "The best choice is 2"); illustrative, no metrics.
- **Figure 5** — Creative Writing results: (a) GPT-4 coherency box-plots and (b) the human-comparison bars (21 / 38 / 41) — all values captured in `## Results`.
- **Figure 6** — Mini Crosswords: (a) DFS proposal/priority-queue and (b) state evaluation/pruning; illustrative, no metrics.

## Key innovation
Two linked ideas ToT is remembered for:
1. **Reframing LM inference as deliberate tree search** — generalizing the single CoT chain into a tree of partial solutions explored with classical BFS/DFS plus **lookahead and backtracking**, so the model can branch, plan, and recover from bad early steps. (IO, CoT, CoT-SC, and self-refinement all fall out as special cases — limited-depth/breadth trees.)
2. **Using the LM itself as the search heuristic** — a *third* kind of heuristic beyond programmed (Deep Blue) and learned (AlphaGo): the LM "deliberately reason[s] about states" to self-evaluate the promise of partial solutions ("sure/likely/impossible", 1–10, or a comparative vote). This LM self-evaluation is what makes the search heuristic flexible and training-free, and is the conceptual heart of the 4% → 74% Game-of-24 jump.

## Lineage

**Grew out of**

- Newell, 1959, Report on a general problem solving program (`newell1959gps`; idea; no page here). For: Tree of Thoughts (ToT), a framework for language model inference that searches over a tree of intermediate thoughts. Kept: Problem solving seen as search through a space of partial solutions, represented as a tree and guided by heuristics. Changed: The nodes hold thoughts written by a language model, and the same model proposes the branches and judges them. “drawing inspiration from the planning processes explored by Newell, Shaw, and Simon starting in the 1950s \[21, 22\].” (PDF p. 2)
- Newell, 1972, Human problem solving (`newell1972problem`; idea; no page here). For: Tree of Thoughts (ToT), a framework for language model inference that searches over a tree of intermediate thoughts. Kept: People solve problems by searching a tree of partial solutions, guided by heuristics. Changed: A language model produces and judges the partial solutions, written as text. “drawing inspiration from the planning processes explored by Newell, Shaw, and Simon starting in the 1950s \[21, 22\].” (PDF p. 2)
- [Self-consistency](src-self-consistency-2022.md) (`wang2023selfconsistency`; idea). For: Tree of Thoughts (ToT), a framework for language model inference that searches over a tree of intermediate thoughts. Kept: The language model is asked several times, and a vote among its answers decides. Changed: In one of its two ways of judging partial solutions, the vote is taken at each step, on which of them to pursue, and no longer only on the final answers of complete chains of thought. “This is similar in spirit to a 'step-wise' self-consistency strategy, i.e. cast 'which state to explore' as a multi-choice QA, and use LM samples to vote for it.” (PDF p. 4)
- [Chain-of-thought prompting](src-cot-2022.md) (`wei2022chain`; method). For: Tree of Thoughts (ToT), a framework for language model inference that searches over a tree of intermediate thoughts. Kept: Intermediate steps written in language (thoughts) between the question and the answer. Changed: One chain becomes a tree: the steps are cut up explicitly, several candidates are produced for each step, judged by the model, and searched with lookahead and backtracking. “which generalizes over the popular 'Chain of Thought' approach to prompting language models, and enables exploration over coherent units of text ('thoughts')” (PDF p. 1)

**Undecided**

- Xie, 2023, Decomposition enhances reasoning via self-evaluation guided decoding. For: The paper calls this work very relevant and says that, similar to its own method, it searches a tree of steps that the language model itself evaluates; it names the difference that thoughts are represented as code there. Against: The paper only compares the two methods, naming a likeness and a difference, calls the other work recent, does not say that it took anything from it, and describes guiding a search by the model's own evaluation as novel.

**Line of research**

- Planning with language models: the approach 'extends existing planning formulations', said after seven works cited together (Huang 2022 zero-shot planners, Zhang 2023, Wang 2023 describe-explain-plan-select, Huang 2022 inner monologue, Wang 2023 plan-and-solve, Yao 2022 ReAct, Yang 2023).
- Dual-process psychology: the wish for a slow, deliberate 'System 2' beside the fast one, for which four works are cited together (Sloman 1996, Stanovich 1999, Kahneman and Frederick 2002, Kahneman 2011).

**Source not named**

- Breadth-first and depth-first search, named in the introduction as part of the framework: no work cited.
- The three new problems: described as the paper's own, with websites as raw material; no earlier benchmark named.

**Led to**

- [LATS](src-lats-2023.md) (idea)

## Connections

- [src-cot-2022](src-cot-2022.md) (builds-on) Chain-of-thought prompting: ToT generalises chain-of-thought prompting. It keeps the idea of intermediate steps written in language, but explores a tree of such steps instead of a single chain; the model judges the steps itself and can look ahead or go back.
- [src-self-consistency-2022](src-self-consistency-2022.md) (builds-on) Self-consistency: Tree of Thoughts names self-consistency among the methods that inspired it and compares itself with it. One of its ways to choose the next step, a vote among repeated samples of the model, resembles self-consistency applied at each step.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: The authors also ran Tree of Thoughts with GPT-3.5-turbo, a later version of GPT-3, on creative writing and on a number game, to see how the method works with other language models.
- [src-alphago-2016](src-alphago-2016.md) (compares-with) AlphaGo: Tree of Thoughts proposes having a language model reason about possible steps as an alternative to the learned guidance AlphaGo uses in its search.
- [src-rap-2023](src-rap-2023.md) (compares-with) RAP: ToT’s authors describe RAP as a similar approach that plans using the language model’s internal representation of the world. They say RAP tackles simpler tasks and its design makes it harder to swap search methods.
- [src-self-refine-2023](src-self-refine-2023.md) (compares-with) Self-Refine: The ToT authors describe self-refinement, in which a model improves its own output, as a special case of ToT: a tree of limited depth and breadth. They cite Self-Refine, with two other works, for letting models give feedback on their own candidates.
- [language-model](../concepts/language-model.md) (applies) Language model: Tree of Thoughts works with an already trained language model. The framework uses the model itself to judge how promising the options are when deciding what to explore next.
- [prompting](../concepts/prompting.md) (applies) Prompting: ToT generalises one way of prompting, chain of thought, into a search: some prompts make the language model produce candidate next steps, others make it give each partial solution a value or vote for the best.
- [src-reflexion-2023](src-reflexion-2023.md) (cites) Reflexion: Tree of Thoughts cites Reflexion as one of the works that introduced self-reflection, in which a language model gives feedback on its own candidate answers.
- [few-shot](../concepts/few-shot.md) (related) Few-shot learning: The paper gives the model several examples in a standard input-output prompt and a single example in the prompt that asks it to propose next steps.
- [in-context-learning](../concepts/in-context-learning.md) (related) In-context learning: ToT works with a pretrained model. Its prompt for proposing next steps gives the model an example to work from.
- [zero-shot](../concepts/zero-shot.md) (related) Zero-shot learning: ToT asks the model to vote for the most promising choice with a prompt that contains no worked examples. The authors also try a simple zero-shot version of ToT on two further tasks, GSM8K and StrategyQA.
- [llm-agent-lineage](../lineages/llm-agent-lineage.md) (treated-in) Lineage of language-model agents: Shows the descent of this work among related ones.
- [src-lats-2023](src-lats-2023.md) (led-to) LATS: A later paper whose core contribution grew out of this one.

## Common confusions
- **`architecture_family: other`, `paradigm: other`, `category: agent` — disclosed classification judgments.** ToT introduces **no architecture** of its own and does **no training** — it is an inference-time *search/decoding framework* over an existing frozen LM. This page therefore files it **`other` / `other`**, following its siblings [CoT](src-cot-2022.md) and [self-consistency](src-self-consistency-2022.md) (both `other`/`other` inference-time methods whose contribution is a *procedure*). The considered alternative was **`architecture_family: transformer`** (the evaluated models, GPT-4 and GPT-3.5, are language models; the paper does not name their architecture). **`category: agent`** places it in the vault's reasoning/agent batch — a batch-organisational choice, **not** a claim that ToT is an autonomous agent (it is a reasoning framework; agentic/acting methods like ReAct are separate).
- **ToT vs CoT vs CoT-SC.** [CoT](src-cot-2022.md) = one chain of thoughts, no branching. [CoT-SC](src-self-consistency-2022.md) = many independent chains, majority-vote the *final answer*, no within-chain exploration. **ToT** = a *tree* with branching, **per-step self-evaluation**, and **search with backtracking**. CoT and CoT-SC are limited-depth/breadth special cases of ToT.
- **"Thought" is a semantic unit, not a token.** A ToT thought is a *coherent chunk of language* (a word, an equation line, a paragraph-plan) chosen 'small' enough to sample diverse candidates yet 'big' enough to evaluate — deliberately above the token level, unlike the autoregressive per-token decoding it replaces.
- **The state evaluator is the LM, not a trained value network.** ToT's heuristic is the LM reasoning about its own partial solutions in language — explicitly a *third* option beyond programmed (Deep Blue) and learned (AlphaGo) heuristics. It is **approximate**, can be wrong (it sometimes prunes solvable crossword states), and needs no training.
- **BFS vs DFS in ToT.** BFS keeps the $`b`$ best states per level (used where the tree is shallow, $`T\le3`$: Game of 24, Creative Writing). DFS dives into the most promising state, prunes/backtracks on a low value (used for the deeper Crosswords search). Both are simple, plug-in backends; A\*/MCTS are left as future work.
- **Breadth $`b`$ vs size $`k`$ (two different small integers).** $`k`$ is how many candidate thoughts the generator $`G(p_\theta, s, k)`$ *produces* at a state; $`b`$ is how many states BFS *keeps* per step. They are independent: Creative Writing generates $`k=5`$ plans/passages but keeps only $`b=1`$; Game of 24 keeps $`b=5`$. Don't conflate "how many were proposed" with "how many survived."
- **Game of 24 "74%" is ToT with $`b=5`$, GPT-4.** The headline 4% → 74% compares GPT-4+CoT (4.0%) with GPT-4+ToT($`b=5`$) (74%); ToT($`b=1`$) is 45%. With GPT-3.5, ToT on Game of 24 is only 19% (Appendix B.2). Don't read 74% as model-independent.
- **ToT costs much more compute.** Each ToT solve uses many LM calls (generation + evaluation + search) — ~5.5k completion tokens on Game of 24, ~5× IO/CoT on Creative Writing, ~\$106 for the two main experiment sets. The gain is real but **not free**; the paper frames cost/performance as a tunable trade-off (beam size, vote count, few-shot vs zero-shot, GPT-3.5 vs GPT-4).
- **Table 8's caption is a paper typo.** Its caption says "Cost analysis on Game of 24," but the table reports **Creative Writing** costs (the body text and the numbers confirm). Faithfully noted in `## Results`.
- **Year 2023, no preprint-vs-venue divergence.** arXiv v1 (May 2023) and the NeurIPS 2023 camera-ready (the in-hand v2, Dec 2023) are both 2023, so the slug, `citation_key`, and `year` all use 2023 (unlike e.g. [ResNet](src-resnet-2015.md) 2015/2016). The `citation_key` shortword "tree" parallels [CoT](src-cot-2022.md)'s "chain."

## Glossary terms
- **Tree of Thoughts (ToT)** — an inference framework that solves problems by searching a tree of *thoughts* (partial-solution states), with LM-based thought generation, LM-based state evaluation, and classical search (BFS/DFS) with lookahead/backtracking.
- **Thought** — a coherent language sequence that is one intermediate step toward a solution; the semantic unit of the tree (a word, an equation, a paragraph-plan).
- **State $`s = [x, z_{1\cdots i}]`$** — a node of the tree: the input plus the thoughts generated so far (a partial solution).
- **Thought generator $`G(p_\theta, s, k)`$** — produces $`k`$ candidate next-thoughts from a state, either by i.i.d. CoT-prompt sampling or by a sequential "propose prompt."
- **State evaluator $`V(p_\theta, S)`$** — the LM-based heuristic rating states' promise, either by valuing each state independently (scalar / "sure/likely/impossible") or by voting across states.
- **BFS (Algorithm 1)** — breadth-first search keeping the $`b`$ most promising states per step.
- **DFS (Algorithm 2)** — depth-first search exploring the most promising state first, pruning impossible states (below value threshold $`v_{th}`$) and backtracking.
- **Lookahead / backtracking** — exploring future steps to value a state, and returning to a parent state when a branch is pruned or dead-ends.
- **Propose prompt / value prompt / vote prompt** — the three prompt types: propose generates candidate thoughts; value scores one state; vote compares states.
- **System 1 / System 2** — Kahneman's fast-automatic vs slow-deliberate cognition; ToT casts autoregressive generation as System 1 and the search loop as System 2.

## Quotes
- "We introduce a new framework for language model inference, 'Tree of Thoughts' (ToT), which generalizes over the popular 'Chain of Thought' approach to prompting language models, and enables exploration over coherent units of text ('thoughts') that serve as intermediate steps toward problem solving." (Abstract)
- "In Game of 24, while GPT-4 with chain-of-thought prompting only solved 4% of tasks, our method achieved a success rate of 74%." (Abstract)
- "ToT frames any problem as a search over a tree, where each node is a state $`s = [x, z_{1\cdots i}]`$ representing a partial solution with the input and the sequence of thoughts so far." (Section 3)
- "We propose a third alternative, by using the LM to deliberately reason about states. When applicable, such a deliberate heuristic can be more flexible than programmed rules, and more sample-efficient than learned models." (Section 3)
- "Such valuations do not need to be perfect, and only need to be approximately helpful for decision making." (Section 3)
- "The associative 'System 1' of LMs can be beneficially augmented by a 'System 2' based on searching a tree of possible paths to the solution to a problem." (Conclusion)

## Open Questions
- **When is the search worth the cost?** ToT can be 5–100× the generated tokens of CoT. The paper itself says deliberate search "might not be necessary for many existing tasks that GPT-4 already excels at" (§6, citing Appendix B.1: ToT barely beats CoT on GSM8K/StrategyQA). For which problem profiles does the accuracy gain justify the compute, and can a method *decide automatically* whether a problem needs ToT vs CoT?
- **The evaluator is the weak link.** ToT's heuristic is the same LM judging its own partial solutions, so it shares the model's blind spots (it prunes solvable crossword states it can't recognise). How much of ToT's headroom is lost to evaluator errors, and would a separate, differently-grounded evaluator (retrieval, a tool, a different model) help — as the "+best state" oracle gap (4/20 → 7/20 games) hints?
- **Generation vs evaluation bottleneck.** Appendix B.2 finds Game-of-24's bottleneck is *thought generation* (GPT-4 gen + GPT-3.5 eval = 64% ≫ GPT-3.5 gen + GPT-4 eval = 31%). Does this generalise — is it usually cheaper to use a strong generator + weak evaluator? That has direct cost implications for deploying ToT-style reasoning.
- **Beyond toy tasks and beyond BFS/DFS.** The three tasks are "relatively simple" search problems (deliberately invented to challenge GPT-4, but simple next to real multi-step tasks); A\*/MCTS and fine-tuning an LM for ToT-style high-level decisions are left as future work. How far does the framework scale to real multi-step tasks (coding, data analysis), and what do better search backends buy?
- **Relevance to the owner's domain (bridge note):** ToT is, structurally, *heuristic tree search with a language-model heuristic* — the same generate → score → prune → backtrack loop as a clinical differential-diagnosis workup or a branch-and-bound over analytic specifications. For LLM-assisted research tasks that are genuinely *search* problems (e.g. exploring candidate confounder sets, building/verifying a multi-step analysis plan, or systematically enumerating study-design options against eligibility criteria), a ToT-style "propose several next steps → have the model rate each → keep the promising ones → backtrack on dead-ends" could be more reliable than a single chain. **Caveat (same as the evaluator weakness above):** the model rating its own steps shares its biases, so — exactly as with [self-consistency](src-self-consistency-2022.md)'s triangulation caveat — a confident ToT search is not a *validated* one; the self-evaluation heuristic needs an external check wherever correctness must be trusted. A candidate `wiki/concepts/` bridge page: "LLM reasoning as heuristic search (ToT / RAP / LATS) and where the self-evaluation heuristic can be trusted."

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- 2026-06-26 — **Ingested** from `raw/papers/src-tot-2023.pdf` → `draft` (category `agent`, architecture `other`, paradigm `other`). The third `agent`-batch (batch 2) page, immediate successor to [Self-Consistency](src-self-consistency-2022.md) and a generalization of [CoT](src-cot-2022.md); `citation_key` `yao2023tree` (first author Shunyu Yao, Princeton; `arxiv_id` 2305.10601 verified from the PDF margin + arXiv abs title-match); `year` `2023` with no preprint-vs-venue divergence (arXiv v1 May 2023 and the NeurIPS 2023 camera-ready are both 2023). Figures deferred (text-first) — every result number lives in the verbatim-transcribed Tables 1–8. Tier-1 light review 8/8 pass (Table 3 `-layout` row-label displacement reconstructed and **visually confirmed** against the PDF p.7 render; the Table-8 "Game of 24" caption-typo whose content is Creative Writing flagged).
- 2026-06-26 — **`draft → audit-passed`** (Gate 1+2 substantive adversarial + genuine cross-model; audit-id `a2a70cff`; report `_meta/audit-reports/2026-06-26-1134-src-tot-2023.md`). Gate 1 = 7 fresh-spawn Opus theme-rounds R1–R7 + V-round → 0 Critical / 1 Major / ~13 Minor → **passed** at first pass (§6 calculus). The **Major**: `## Connections` described the Game-of-24 propose prompt as "few-shot"; the paper uses a **one-shot** propose prompt (§4.1 "only has one example"; Appendix B.2 "1-shot proposal prompt"), V-round-confirmed. Per the "foolproof" [translated from Chinese] mandate **FIX-1** applied 13 prose-only edits (the Major + 12 Minors: the general "sure/likely/impossible" §3 vs Game-of-24 "sure/maybe/impossible" §4.1 scoping; truncated/paraphrased quotes restored to verbatim; the paper's "can be seen as" hedge; the Appendix-B caveats; a new breadth-$`b`$-vs-size-$`k`$ Common-confusions bullet), and a blind edit-integrity re-verification returned **13/13 faithful**. A supplementary "foolproof" [translated from Chinese] deep-check then caught **2 further Minors that both Gate 1 and that re-verify had missed** (hidden by spaced slashes) → **FIX-2**: a general-context "sure / maybe / impossible" → "sure / likely / impossible" inconsistency (Intuition), and a paraphrase-presented-as-quote misquote ("promote good states … keep the rest as maybe" de-quoted to match the paper's actual §4.1 wording). Gate 2 = genuine cross-model GPT-5 (`codex exec -m gpt-5.5`, smoke `MODEL=GPT-5 Codex`) over a bounded 54-item checklist → **`verified=54 mismatch=0 extraction-suspect=0` → CLEAN** (the `-layout`-displaced Table 3 confirmed by internal consistency; no adjudication needed).
- 2026-06-26 — **`audit-passed → ai-verified`** (Gate 3 teaching/coherence/lineage; gate3-id `2b788d2e`; report `_meta/audit-reports/2026-06-26-1158-src-tot-2023-gate3.md`). 3 fresh-spawn Opus lenses (teaching-accuracy / links-lineage / cross-page-coherence) all **pass**, 0 Critical / 0 Major; the 1 Gate-3 Minor was the word "shallow" mischaracterizing [CoT-SC](src-self-consistency-2022.md) as a "shallow special case" — but CoT-SC samples **full** depth-$`n`$ chains, so its real limitation vs ToT is the absence of within-chain branching / per-step evaluation (src §2). Per the "foolproof" [translated from Chinese] mandate **FIX-3** corrected it at 3 page locations (→ "many full chains, no per-step branching or evaluation, majority-voted"; src §2-grounded), keeping the one correct "shallow" (the actual tree depth $`T\le3`$ for Game of 24 / Creative Writing); a blind source-only re-verification returned **all 4 sub-claims faithful** and independently confirmed "shallow" was the less-accurate word (the opposite failure mode to the CoT sibling's Gate-3-overreach — FIX-3 only adopts the paper's own characterization). No contradiction with any trusted page (no `## Knowledge Conflict` block). Five AI-audit fields preserved; `ai-verified` is the autonomous loop's ceiling reached by AI audit alone (§0; `canonical` = an optional later human-review step).
- 2026-07-05 — **[edit]** `## Lineage` "Led to" called LATS and RAP "queued in this vault's `agent` batch" / "not vault pages" — stale on both counts: [LATS](src-lats-2023.md) is `ai-verified` since 2026-07-01, and (caught by inline QC re-review after the initial fix only linked LATS) [RAP](src-rap-2023.md) is *also* an `ai-verified` vault page since 2026-07-01. Reworded both to resolved wikilinks. A second inline-QC pass then caught the identical stale pattern duplicated in `## 🎓 For the newcomer`'s "Why it mattered" ("Language Agent Tree Search, MCTS-over-thoughts... queued in this vault's `agent` batch") — mirrors the src-react-2022.md precedent (same stale claim recurring across Lineage + Open Questions); reworded to matching resolved wikilinks. No fact/number/citation changed. Non-cosmetic per §6 editor-requeue duty → `stale-reverify` entry appended to `pending-verification-queue.md`.

</details>

