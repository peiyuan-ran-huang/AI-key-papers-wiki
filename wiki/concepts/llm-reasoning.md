---
title: "Reasoning in large language models: one chain, many attempts, training with rewards"
type: concept
tags: [LLM, reasoning, chain-of-thought, prompting, search, MCTS, verification, RL, NLP]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [wei2022chain, wang2023plansolve, wang2023selfconsistency, yao2023tree, hao2023rap, zhou2024lats, lightman2024verify, guo2025deepseekr1]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Reasoning in large language models: one chain, many attempts, training with rewards

> **Status: `cross-verified`.** A `concept` page synthesised from the eight source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*.

## TL;DR

This page asks how a language model is made to work through a problem in steps. The eight papers cited here do it in three ways. *The grouping is this page's reading.*

- **One chain.** The prompt, the text given to the model, gets it to write its steps before its answer. Only this text changes.
- **Many attempts.** The model tries several times, and something picks the result: a majority vote, a search through partial solutions, or a second model that was trained to judge the work. The model that writes the solutions stays fixed.
- **Training with rewards.** The model itself is changed. In the basic form it practises on questions whose answers can be checked, and attempts that score well become more likely.

Each way costs something: a large model, many generated solutions, human labels, or a long training run. And a readable chain of steps is not proof. It can contain errors, and the chain-of-thought paper leaves open whether the network is really reasoning.

## 🎓 For the newcomer

- **Intuition.** Ask someone for the result of a long calculation and allow only one number as the reply. Many people will get it wrong. Let them write the steps down and it becomes easier. Let them try several times, compare the results and go back when a path fails, and it becomes easier still. Or let them practise for a long time with an answer key. The three groups on this page follow these three ideas.
- **Prerequisites.** A [language model](language-model.md) predicts how a text continues. Its input text is the **prompt** ([prompting](prompting.md)). A prompt with a few worked examples is a [few-shot](few-shot.md) prompt; a prompt with an instruction and no examples is a [zero-shot](zero-shot.md) prompt. The model's **weights** (or **parameters**) are the numbers that training has set. A model is **frozen** when these numbers are no longer changed. **Pretraining** is the first, long training on a large body of text. [Fine-tuning](fine-tuning.md) means training such a model further. A **token** is a small piece of text, such as a word or a part of a word. A **benchmark** is a fixed set of test problems. In model names, "B" stands for billion parameters. *(The short explanations of weights, pretraining, token and benchmark here, and of commonsense tasks below, are general background, not taken from the cited pages.)*
- **Analogy** *(an illustration, not an identity)*. Think of an analyst who has to estimate one effect from one data set. *One chain:* you ask the analyst to write down every step before reporting the estimate. *Many attempts:* the same analyst repeats the work many times and you take the most frequent result; or the analyst drops a weak line of work and returns to an earlier decision; or a trained reviewer marks every step and you keep the best-marked version. *Training with rewards:* the analyst practises on simulated data, where the true effect is known, and is scored only on the final estimate.
  The analogy breaks in at least three places. The model's repeated attempts differ because of random sampling; an analyst who repeats a fixed analysis gets the same result. All attempts come from one model, so they can share the same mistake; that is weaker than agreement between studies with different designs. And in real data the true effect is usually unknown, so there is no answer key to practise with.
- **Why it matters.** The written steps look like an argument, and it is tempting to trust them as one. To judge such a text, a reader needs to know how it was produced, what was checked (the steps, or only the final answer), and what the papers do not claim.

## The three groups at a glance

| Group | Work | What it adds | What decides the final answer |
|---|---|---|---|
| One chain | [Chain-of-thought prompting](../sources/src-cot-2022.md) | worked examples that show the steps | the single chain that the model writes |
| One chain | [Plan-and-Solve](../sources/src-plan-and-solve-2023.md) | an instruction to plan first, without examples | the single chain that the model writes |
| Many attempts | [Self-consistency](../sources/src-self-consistency-2022.md) | many chains for one question | a majority vote |
| Many attempts | [Tree of Thoughts](../sources/src-tot-2023.md), [RAP](../sources/src-rap-2023.md), [LATS](../sources/src-lats-2023.md) | a search through a tree of partial solutions | the search, guided by scores from the same model, in some tasks together with a task rule or outside feedback |
| Many attempts | [Let's Verify Step by Step](../sources/src-lets-verify-step-by-step-2023.md) | a second model, trained to judge each step | the highest score from that second model |
| Training with rewards | [DeepSeek-R1](../sources/src-deepseek-r1-2025.md) | training that rewards correct final answers; the final model also learns from example responses and from learned rewards | the trained model |

*This grouping, and the wording of its columns, is this page's reading. The works overlap: self-consistency uses chain-of-thought prompts, for example.*

## One chain: ask for the steps

**With worked examples.** In [chain-of-thought prompting](../sources/src-cot-2022.md) (Wei et al., 2022), the prompt contains a few solved problems. Each one shows the question, then the steps, then the answer. The model then writes its own steps before its answer to a new question. The paper calls these steps a chain of thought: "a series of intermediate natural language reasoning steps that lead to the final output." No model was fine-tuned.

One result shows how large the effect can be. On GSM8K, a benchmark of math word problems, the model PaLM 540B answered 17.9% correctly when the examples showed only answers. With eight examples that showed the steps, it answered 56.9% correctly.

The paper sets limits to this effect, among them:

- **Model size.** For its arithmetic tasks, the paper says that the method "only yields performance gains when used with models of ∼100B parameters". It lowered the performance of most models smaller than about 10B parameters. Models in between gave mixed results. For commonsense tasks (questions that call for everyday knowledge) the paper names no number and speaks only of "sufficient scale". Size is no guarantee: on CSQA, a commonsense data set, GPT-3 175B fell from 79.5% without the steps to 73.5% with them.
- **Difficulty.** On the easiest part of one arithmetic benchmark (MAWPS), whose problems need one step, the gains were "negative or very small".

The position of the steps matters too. In the paper's table for this test (LaMDA 137B, arithmetic problems), steps written *after* the answer performed "about the same as the baseline", that is, as examples without steps. The authors take this as a sign that the steps are useful "for reasons beyond just activating knowledge".

**Without worked examples.** Someone has to write the worked examples. A method by Kojima et al. (2022), called Zero-shot-CoT, only adds the sentence "Let's think step by step" to the question. *(It is described here from the Plan-and-Solve page.)* [Plan-and-Solve](../sources/src-plan-and-solve-2023.md) (Wang et al., 2023) replaces that sentence: the model is told to make a plan first and then to carry it out. A longer version, PS+, also tells the model to extract the relevant variables and to calculate intermediate results.

The paper tested this with one model, GPT-3 (version text-davinci-003). The average accuracy over six arithmetic data sets was 70.4% for Zero-shot-CoT, 72.9% for Plan-and-Solve, 76.7% for PS+, and 77.6% for chain-of-thought prompting with a few hand-written examples. On two commonsense data sets PS+ stayed further behind the hand-written examples (71.9% against 78.3%, and 65.4% against 71.2%). On the two symbolic data sets it was ahead on one (Last Letter Concatenation, 75.2% against 70.6%) and just behind on the other (Coin Flip, 99.6% against 100.0%). The authors also sorted the errors on 100 GSM8K problems:

| Type of error | Zero-shot-CoT | PS+ |
|---|---|---|
| Calculation error | 7% | 5% |
| Missing step | 12% | 7% |
| Misunderstood question | 27% | 27% |

In this sample the better instruction went with fewer slips in the work, but not with fewer misunderstood questions. The authors name this as a limitation.

## Many attempts: vote, search or judge

### A majority vote

In the chain-of-thought paper the chain is written by *greedy decoding*: at each point the model takes the most probable next token. This gives one chain per question. [Self-consistency](../sources/src-self-consistency-2022.md) (Wang et al., 2023) adds chance to the writing, so that the same question gives many different chains. It then takes the final answer that occurs most often. The authors' hypothesis is that correct chains, even if they differ, "tend to have greater agreement in their final answer than incorrect processes."

The main experiments sampled 40 chains per question. For PaLM 540B on GSM8K, accuracy rose from 56.5% with one greedy chain to 74.4% with the vote. *(The 56.9% above is the chain-of-thought paper's own figure for the same model and benchmark.)* The gain depends on the model: for the much smaller UL2 20B it was from 4.1% to 7.3%.

- The vote works only where answers can be counted. The method "can be applied only to problems where the final answer is from a fixed answer set".
- The share of chains that agree was "highly correlated with accuracy". Low agreement can therefore serve as a warning sign.
- High agreement is weaker evidence. The source page points out that all chains come from one model and share its blind spots.

### A search through partial solutions

In a vote, every chain runs to its end and nothing is checked on the way. A search works on *unfinished* solutions. The model proposes several next steps, each partial solution gets a score, and the search goes on where the score is good. If a path fails, some of these searches can return to an earlier point. The result is a tree: each branch is a different way to continue.

- **[Tree of Thoughts](../sources/src-tot-2023.md)** (Yao et al., 2023). The model proposes the steps and also judges the partial solutions, for example as "sure", "likely" or "impossible". The authors say that these judgements "only need to be approximately helpful for decision making." They can be wrong: in the paper's crossword test the model could drop a partial solution that was still solvable, because it did not recognise a rare word. A simple search rule then decides which branch comes next. *Breadth-first* search works level by level; here it keeps only the few most promising partial solutions at each level. *Depth-first* search follows the most promising one and goes back when it looks impossible.
- **[RAP](../sources/src-rap-2023.md)** (Hao et al., 2023). The same model plays two parts. One part proposes a step. The other predicts the situation after that step; the paper calls this part a *world model*. Its prediction can be wrong too. A step gets a reward, a score built from signals such as the model's own answer to "Is this reasoning step correct?" or the agreement between several sampled answers. In Blocksworld, the first RAP row in the table below, the main reward was a different one: how likely the model found the step, plus a rule written for this task that counts how many conditions of the goal are met. The search method is **Monte Carlo Tree Search**: it follows a branch to an end, uses the result to update the scores of the earlier steps, and divides its effort between branches that look good and branches that were rarely tried.
- **[LATS](../sources/src-lats-2023.md)** (Zhou et al., 2024). It also uses Monte Carlo Tree Search. But where the task allows it, the model acts in a real environment, for example by a web search or by running code, and each new point in the tree (the question, the steps and the feedback so far) is scored *after* the feedback has arrived. When an attempt is finished, the method also gets feedback on whether it succeeded. A success ends the search. After a failure the model writes a short note on what went wrong, and later attempts can read it.

Nothing is trained in these three methods. Each paper reports gains in its own tests:

| Paper | Test and model | One chain | Search |
|---|---|---|---|
| Tree of Thoughts | Game of 24 (make 24 from four numbers), 100 hard games, GPT-4 | 4.0% solved (9.0% with a vote over 100 chains; 49% if the best of 100 chains counts) | 74% solved (five partial solutions kept per step; 45% with one) |
| Tree of Thoughts | GSM8K, GPT-4; an additional test in the appendix, without worked examples | 86% correct | 90% correct |
| RAP | Blocksworld (plan how to move blocks), the 114 problems of the six-step group, LLaMA-33B | 0% solved | 42% solved (20 search rounds) |
| RAP | GSM8K, LLaMA-33B | 29.4% correct (46.8% with a vote over 10 chains) | 48.6% correct (10 search rounds; 51.6% when their results are combined) |
| LATS | HotPotQA (question answering), GPT-3.5, reasoning only, without acting in an outside environment | 0.34 of answers match exactly (0.38 with a vote) | 0.62 of answers match exactly (up to 50 attempts) |

*Read each row on its own. The models, test sets and search budgets differ between the papers, so the rows do not show which method is best. Within a row, the search also uses many more model calls than the single chain. For RAP on GSM8K the paper's table gives 48.6% and its text 48.8%.* The LATS paper compares several of these methods in one set-up, with GPT-3.5. On Game of 24 it reports success rates of 0.08 for one chain, 0.20 for Tree of Thoughts, 0.40 for RAP and 0.44 for LATS. The figure for Tree of Thoughts is far below the 74% in the table because the model differs: that paper itself reports 19% with GPT-3.5. In the HotPotQA test of the table, Tree of Thoughts reached 0.55 and RAP 0.60, against 0.62 for LATS. One chain and a vote, as described above, use no feedback on whether an answer is right. The LATS source page describes such feedback for the method in general, but it does not say how it worked in this reasoning-only test.

The second row is a useful warning. Where one chain already did well, the search added little. The Tree of Thoughts authors say themselves that such a search "might not be necessary for many existing tasks that GPT-4 already excels at".

### A trained judge

[Let's Verify Step by Step](../sources/src-lets-verify-step-by-step-2023.md) (Lightman et al., 2024) keeps the model that writes the solutions fixed and trains a second model to judge them. The paper calls this second model a reward model; the source page also calls it a verifier. It can learn from two kinds of labels:

- **Outcome supervision:** one label for the whole solution. In the main comparison it says whether the final answer is right.
- **Process supervision:** a label for each step. In the main experiment people gave these labels. After exclusions, about 800,000 of them were in the training data.

For each problem the first model (built from base GPT-4, with extra training in mathematics) wrote 1,860 solutions, and the judge chose one. On 500 held-out problems from the MATH benchmark, the chosen solution had the right final answer in 78.2% of cases with the step-trained judge and in 72.4% with the outcome-trained judge. A majority vote reached 69.6%. Some test problems may have been in the pretraining text, which limits what the absolute figures mean.

The two large judges had different training data. The authors therefore call this "not ideal for making an apples-to-apples comparison of outcome and process supervision". In a smaller experiment, where the judges learned from identical solutions, step labels again gave the better judge. There the step labels came from the large step-trained model, not from people.

A judge of this kind makes mistakes too. The paper shows an example in which it accepts a faulty counting argument.

## Training with rewards

In the first two groups the model that writes the solutions is not changed by the method. [DeepSeek-R1](../sources/src-deepseek-r1-2025.md) (Guo et al., 2025) changes it. Two of the paper's models matter here.

**DeepSeek-R1-Zero** starts from a pretrained model, DeepSeek-V3 Base. The training is *reinforcement learning*: the model learns from scores for its own attempts, not from example solutions.

1. The model writes 16 attempts for a question.
2. A rule scores each attempt. It checks whether the final answer is right (for example, whether the result matches or the program passes its tests) and whether the format is right.
3. The weights are updated, so that attempts which scored better than the others for that question become more likely.

The reward does not grade the steps in between. During training, the average share of correct single attempts on AIME 2024, a mathematics benchmark, rose from 15.6% to 77.9%, and the responses became longer. *(The permitted length was doubled partway through training; the source page advises care with changes near that point.)*

**DeepSeek-R1**, the final model, starts from the same base model. Its training also uses example responses and, for general requests, rewards from learned models of helpfulness and safety. It scores higher than R1-Zero on the benchmark IF-Eval (83.3 against 46.6), but not on every benchmark: on GPQA Diamond, for example, R1-Zero scored 75.8 and R1 scored 71.5. The authors cannot rule out that rephrased test questions were in the training data, so results on benchmarks released before 2024 may be too good.

Three of the limits that the paper reports:

- **The reward must be reliable.** The method depends on it. For complex tasks that no reliable reward model can evaluate, such as writing, it "remains an open challenge".
- **The starting model matters.** DeepSeek-V3 Base had already seen much mathematics and code. Early attempts with two smaller models “consistently failed to yield meaningful improvements” on AIME, although the paper also reports gains on AIME for another small model, Qwen2-Math-7B, over the version of that model that had been trained to follow instructions.
- **Step rewards and search did not work here.** The authors also tried learned rewards for single steps and an iterative search, and report both attempts as unsuccessful. *This page's reading:* that is a result for this project, and it does not show that the methods of the second group fail elsewhere.

## What each approach costs

| Approach | Before use | For each question |
|---|---|---|
| Chain-of-thought prompting | someone writes the worked examples | one longer answer, from a large model that is "costly to serve in real-world applications" |
| Plan-and-Solve | careful wording of the instruction | one longer answer, and a second prompt that extracts the result |
| Self-consistency | as for chain-of-thought prompting | many chains (40 in the main experiments); the authors suggest 5 or 10 in practice, because in most cases the gain levels off quickly |
| Tree of Thoughts | prompts for proposing and judging steps | on Game of 24, about 5,500 generated tokens per problem, close to the 6,700 of 100 separate chains; $0.74 against $0.47 per problem in 2023 |
| RAP, LATS | prompts, and for RAP a reward suited to the task | many model calls; in the LATS paper's own comparison on HotPotQA, a successful run used 173,290 tokens with LATS, 176,500 with RAP and 210,215 with Tree of Thoughts |
| Let's Verify Step by Step | about 800,000 human step labels in the training data (1,085,590 were collected before exclusions) and the training of the judge | 1,860 solutions per problem in the main result |
| DeepSeek-R1-Zero and DeepSeek-R1 | together about 147,000 hours of computing on H800 graphics processors (101,000 for R1-Zero, 41,000 for R1 and 5,000 for making example data), or $294,000 at an assumed $2 per hour; this leaves out the pretraining of the base model and preparatory experiments with a smaller model | long answers; the authors also name overthinking on simple questions |

*The rows use different units and different tasks, so they cannot be ranked. This page's reading of the pattern: the methods that leave the model unchanged (prompting, voting and search) move the cost to the moment of answering, and training moves much of it to an earlier stage. The trained judge is costly at both.*

## Does the written chain show how the model works?

Two questions are easily mixed up. *The distinction is this page's reading.*

**Is the written chain correct?** Not always.

- In the chain-of-thought paper, the authors examined chains by LaMDA 137B on GSM8K, where this model gave the right answer to 14.3% of the questions. They drew 50 random chains that ended in a right answer. Nearly all were correct; the main text counts two exceptions, the appendix one. Of 50 random chains that ended in a wrong answer, 46% were "almost correct, barring minor mistakes" and 54% had major errors.
- The self-consistency paper shows a right final answer whose intermediate figures were "not exactly correct". A vote cannot notice this, because it counts only final answers.
- A judge trained on single steps is aimed at this question. DeepSeek-R1-Zero's reward is not: it can reward a response without grading any step.

**Is the written chain how the model reached its answer?** The chain-of-thought paper claims less than one might expect. It says that a chain gives a view of the model's behaviour "suggesting how it might have arrived at a particular answer", but that a full account of the computations behind an answer "remains an open question". Its limitations section leaves a further, broader question open:

> "Although chain of thought emulates the thought processes of human reasoners, this does not answer whether the neural network is actually 'reasoning,' which we leave as an open question." (Section 6, Limitations)

*This page's reading:* the chain-of-thought paper states this second question as open, and none of the other seven source pages settles it. A chain is best used as a text to be checked, not as a report of what happened inside the model.

## Common confusions

- **"Reward" means different things here.** In RAP, a reward is a score that guides a search; nothing is trained. In Let's Verify Step by Step, a reward model is trained and then ranks finished solutions. Of the generator, the model that writes these solutions, the authors write: “We do not attempt to improve the generator with reinforcement learning (RL).” In DeepSeek-R1, the reward changes the weights of the model that writes the answers.
- **Prompting and voting.** Chain-of-thought prompting changes what goes into the model. Self-consistency changes how the answer is read out. The two are used together.
- **"Plan" in Plan-and-Solve.** The plan is part of the text that the model writes. It is not a search through a tree.
- **Accuracy with many attempts is not accuracy with one.** The 78.2% above needed 1,860 solutions per problem. Nor are all figures for many attempts alike. A vote or a trained judge picks one answer without an answer key. A "best of 100" figure, as this page reads it, asks only whether a right answer is among the attempts.

## Connections

- [src-cot-2022](../sources/src-cot-2022.md) (grounded-in) Chain-of-thought prompting: The paper shows that large language models solve reasoning problems better when the few worked examples in the input also show the steps in between. The authors leave open whether the network is really reasoning.
- [src-deepseek-r1-2025](../sources/src-deepseek-r1-2025.md) (grounded-in) DeepSeek-R1: The paper is the source for changing the model itself: DeepSeek-R1-Zero is trained with rewards for correct final answers, and nothing is prescribed about how it should reason on the way there.
- [src-lats-2023](../sources/src-lats-2023.md) (grounded-in) LATS: The paper combines search with action: the model can act in an outside environment, and what it gets back, together with its own notes on failed attempts, guides the further search.
- [src-lets-verify-step-by-step-2023](../sources/src-lets-verify-step-by-step-2023.md) (grounded-in) Let's Verify Step by Step: The paper trains a second model that ranks finished solutions, so that the best one can be chosen. It ranked more reliably after learning from feedback on every step than from feedback on the final result alone.
- [src-plan-and-solve-2023](../sources/src-plan-and-solve-2023.md) (grounded-in) Plan-and-Solve Prompting: The paper is the source for an instruction that needs no worked examples: the model is told first to make a plan that divides the task into smaller ones, and then to carry it out step by step.
- [src-rap-2023](../sources/src-rap-2023.md) (grounded-in) RAP: In the paper the same language model plays two parts: it proposes the next step, and it predicts the situation after that step. A search guided by scores then looks for a good path.
- [src-self-consistency-2022](../sources/src-self-consistency-2022.md) (grounded-in) Self-consistency: The paper is the source for answering by agreement: the model writes many different solutions to the same question, and the answer on which they agree most is taken, not that of a single solution.
- [src-tot-2023](../sources/src-tot-2023.md) (grounded-in) Tree of Thoughts: The paper is the source for searching through partial solutions arranged as a tree: the model proposes several next steps, judges how promising they are, and can go back when a path fails.
- [few-shot](few-shot.md) (related) Few-shot learning: A few worked examples in the input can show the steps of a solution and not only its result. A large language model then tends to write such steps for a new question as well.
- [fine-tuning](fine-tuning.md) (related) Fine-tuning: Some ways to better reasoning leave the language model as it is and work through its input or through many attempts. Others train it further, as fine-tuning does, for example with rewards for correct answers.
- [preference-optimisation](preference-optimisation.md) (related) Preference optimisation: Reasoning training can reward answers that pass a correctness check. Preference optimisation can reward answers judged more suitable, for example by learning from comparisons.
- [prompting](prompting.md) (related) Prompting: Prompting is the simplest way to get a language model to reason in steps: only the text given to the model changes, for example by showing solved problems or by asking for a plan.
- [tool-use](tool-use.md) (related) Tool use: Reasoning in steps and the use of outside programs can be combined: the model works out a step, lets a web search or a program carry it out, and goes on with the result.
- [zero-shot](zero-shot.md) (related) Zero-shot learning: Reasoning in steps can also be asked for zero-shot, that is, by an instruction without any worked examples, such as the request to think step by step or to make a plan first.

## Open questions (declared gaps)

- **Which approach is best for a given problem?** The papers use different models, tests and budgets. The cited pages do not support a ranking.
- **Does it carry over to health research?** The tests above are mostly mathematics, puzzles, planning and question answering. This page draws no conclusion about clinical or epidemiological questions. The authors of Let's Verify Step by Step leave open how far step labels help beyond mathematics.
- **What came later?** The newest paper here is from 2025. Later reasoning models are not covered.
