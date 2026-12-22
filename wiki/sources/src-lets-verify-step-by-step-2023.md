---
title: "Let's Verify Step by Step"
type: source
tags: [NLP, reasoning, verification, reward-modeling, active-learning]
created: 2026-11-29
last_updated: 2026-12-20
status: cross-verified
sources: [lightman2024verify]
citation_key: lightman2024verify
arxiv_id: "2305.20050"
url: "https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html"
year: 2024
venue: ICLR 2024
category: nlp
architecture_family: transformer
paradigm: supervised
task: mathematical-reasoning
key_innovation: "Human judgments of individual reasoning steps trained a verifier that selected correct MATH answers more often than a verifier trained on final answers."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 2bad8316 + Claude FIX-1, FIX-2, FIX-3, FIX-4): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all two chunks CLEAN, report _meta/audit-reports/2026-12-17-1825-src-lets-verify-step-by-step-2023.md
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Let's Verify Step by Step (2024)

## TL;DR

Lightman and colleagues trained a model to judge individual steps in a written math solution. Given 1860 candidate solutions per problem from a fixed generator, this verifier selected a correct final answer for 78.2% of a held-out set of 500 MATH problems. A verifier trained on final answers reached 72.4%, and majority voting reached 69.6% (Figure 3, Appendix C). The large verifiers had different training data. A separate experiment compared the types of feedback on identical samples using a model as the labeler.

## 🎓 For the newcomer

- **Intuition.** Suppose two worked solutions arrive at the right answer. One contains a mistake that a later mistake cancels. An answer key gives both full credit. Someone marking the work line by line can point to the first step that goes wrong. The researchers taught a second model to make that judgment, then used it to choose among solutions.
- **Prerequisites.** A [language model](../concepts/language-model.md) can sample several continuations for one problem. [Fine-tuning](../concepts/fine-tuning.md) teaches the verifier to predict a label from a worked example.
- **Analogy (epidemiology).** An analyst might reproduce a published risk ratio despite choosing the wrong cohort and making an offsetting error in the event count. Checking eligibility, follow-up and event counts in order reveals where two analyses first diverge. In the paper, the assessors checked mathematical steps. The study did not evaluate epidemiologic analyses.
- **Why it mattered.** The final test still graded the answer alone. Under that test, the step-trained verifier's lead over the answer-trained verifier and majority voting widened as the pool of candidates grew (Section 3). The two large verifiers had different training sets, so the authors call them "not ideal for making an apples-to-apples comparison of outcome and process supervision" (Section 2). In a small-scale experiment where the kind of supervision was the only difference between reward models trained on identical datasets, process supervision outperformed both forms of outcome supervision at all data collection scales (Section 4.1, Figure 4a).

## Background

A correct final number is an imperfect training label for a sound argument. A wrong number establishes that something went wrong but gives little guidance about where. Uesato and colleagues had compared process and outcome feedback on grade-school math. Lightman and colleagues revisited that comparison with a more capable base model, more human feedback and the harder MATH dataset (Sections 1 and 7.1).

## Method

**Generate, rank, then grade.** At each scale the researchers fixed one generator. The large models started from base GPT-4 and received additional math pretraining. The generator learned to put each step on a separate line. At evaluation it sampled $`N`$ solutions per problem. A reward model ranked them, and an automatic grader checked the final answer of the highest-ranked solution. The measured outcome was the fraction of problems solved (Sections 2.1–2.3).

**What the verifier learned.** For the outcome-supervised reward model (ORM), each token in a solution received the same correctness target during training. Its prediction at the final token scored the complete solution. For the process-supervised reward model (PRM), a labeler judged a step in the context of the preceding work. In the main collection phase, labeling ended at the first negative step. Labelers saw the reference final answer and could accept different valid paths. The PRM predicted a positive, neutral or negative label after each step. At selection time the authors counted neutral as positive and multiplied the step scores. A low score at one step therefore reduced the score for the entire solution. This product also slightly favored shorter solutions (Sections 2.4–2.6, Appendices D–F).

**Where the labels came from.** The unfiltered PRM800K collection contained 1,085,590 step-level labels over 101,599 solution samples. After exclusions for quality control and unfinished tasks, the training data contained about 800,000 labels over 75,000 solutions (Appendix B). The researchers preferentially sent human labelers wrong-answer solutions the current PRM found convincing. The large ORM instead trained on 100 uniformly sampled solutions per problem. Its training set was an order of magnitude larger and did not overlap the PRM training set (Section 3).

**A controlled comparison.** The small-model experiment reused identical sampled solutions for three kinds of feedback. The large PRM supplied either step labels through the first predicted error or a whole-solution label requiring every step to pass. The third condition checked only the final answer. For the synthetic labels, a step counted as incorrect when the large PRM assigned the negative class greater than 20% probability (Section 4.1, Appendix H).

## Results

| Evaluation | ORM | PRM | Majority voting |
|---|---:|---:|---:|
| MATH, 500 held-out problems, best-of-1860 (Figure 3) | 72.4% | 78.2% | 69.6% |
| Recent AP and AMC exams, 100 samples per problem (Table 1, aggregate) | 63.8% | 72.9% | 61.3% |

The 500 MATH problems were selected uniformly at random from the original test split. The researchers used the other 4,500 original test problems for training, alongside the 7,500 original training problems (Appendix C). They attempted to remove overlap with MATH during construction of the math pretraining corpus, but possible pretraining contamination limits interpretation of the absolute scores (Section 6.3).

**The external-test denominator is inconsistent within the proceedings paper.** Section 5 gives 224 STEM questions. Table 1 lists 45 AP Calculus, 60 AP Chemistry, 45 AP Physics and 84 AMC10/12 problems, with 234 in the aggregate row. The percentages above are the published table entries. The paper leaves the discrepancy unresolved.

On matched small-model training sets, step supervision produced better best-of-500 selection than either form of outcome supervision across the tested data sizes. The large PRM's whole-solution label also gave a stronger outcome baseline than the automatic answer check in the test-time search comparison (Figure 4). In a separate small-model experiment, selecting convincing samples for labeling was about 2.6 times as data efficient as uniform labeling, estimated from fitted slopes. This was a synthetic-label experiment. The study did not measure an equivalent reduction in human annotation hours (Section 4.2).

## Figures

[figure-extract-deferred] Descriptions follow the proceedings captions and their surrounding text. The numeric MATH comparison comes from the table **inside** Figure 3. Source for all six figures: Lightman et al. (2024), *Let's Verify Step by Step*.

- **Figure 1** shows the interface for labeling the steps of a solution. **Figure 2** gives two solutions to one problem and illustrates the PRM assigning a low score where one goes wrong.
- **Figure 3** compares PRM selection, ORM selection and majority voting as the number of candidate solutions increases. **Figure 4** separates the small-model training-data comparison from the test-time search comparison.
- **Figure 5** compares the difficulty and subject distributions of the held-out MATH subset and the original test set. **Figure 6** compares the verifiers across difficulty groups defined by the generator's pass rate.

## Key innovation

Training a verifier to locate the first bad step gave it a way to distinguish convincing solutions that an answer-only label could treat alike. The small-model experiment examined how much was gained by screening out answers reached by faulty reasoning and how much more was gained by locating the fault within the solution (Sections 4.1 and 6.1).

## Lineage

**Uesato et al. (2022) and Lewkowycz et al. (2022), with no key recorded.** Section 2 opens: "We perform a comparison of outcome and process supervision, following a similar methodology to Uesato et al. (2022)." Section 7.1 calls that study "work closely related to our own" and says: "While our core methodology is very similar, there are three main details that differ." The differences it lists are a more capable model, the more challenging MATH dataset and a much larger quantity of process supervision data. Appendix A says of the paper's math pretraining dataset: "Similar to Lewkowycz et al. (2022) we construct a large-scale dataset of high-quality math-relevant tokens for use in a lightweight pretraining stage, before finetuning on comparably smaller datasets like MATH and PRM800K. This dataset, which we call MathMix, has two main differences compared to the one used to train Minerva. First, it is smaller and more aggressively filtered to high-quality math problem-solving content, and second, it does not explicitly mix in general language data." The owner ruled on 2026-12-20 that these sentences give neither work a `lineage` key. The ground put to the owner, for all the works ruled this way together, was that each is cited as a part, a comparator, data, a class of methods or an evaluation design. On this page's reading, Uesato et al. (2022) is cited for an evaluation design and Lewkowycz et al. (2022) for data. The ruling decides only the sentences recorded for it (`_meta/decisions/0024` § Applied case, 2026-12-20 (second)). Cobbe et al. (2021) supplied the token-level verifier procedure for the ORM comparison arm (Appendix E). GPT-4 supplies the starting weights of the large-scale models; the small-scale base models are similar in design to GPT-4 but were pretrained with roughly 200 times less compute (Section 2.2). MATH supplies the problems (Section 2).

**Led to.** The authors released PRM800K so others could study step supervision with their labels. They identify using the verifier to fine-tune the generator with reinforcement learning as a future experiment (Section 2.1 and the reproducibility statement).

## Connections

- [Chain-of-thought prompting](src-cot-2022.md) elicits intermediate work. Here that written work gives a labeler something to assess.
- [Self-consistency](src-self-consistency-2022.md) pools votes across sampled final answers. It supplies a comparison for the trained verifier's ranking in Figure 3.
- [InstructGPT](src-instructgpt-2022.md) illustrates another use of a reward model, namely updating a policy with reinforcement learning. Lightman and colleagues hold the generator fixed during their ranking experiments.

## Common confusions

- **Selecting a solution and generating one are different tasks.** Best-of-$`N`$ accuracy credits the chosen candidate. The reported 78.2% required a pool of 1860 solutions for each problem.
- **Outcome feedback can come from different graders.** Both a final-answer check and a synthetic grader inspecting every step can produce one label for a whole solution. The experiment varied both the source and the granularity of feedback.
- **A high step score can still miss an error.** In Appendix I, Problem 9, a solution undercounts the ways to exchange two balls of the same color. The verifier accepts the faulty counting argument. The appendix examples illustrate failure modes and do not estimate their prevalence.
- **Supervising a reward model is not rewarding a policy.** Here, "outcome supervision" and "process supervision" mean the supervision given to the reward model; the authors "do not discuss any supervision the generator would receive from the reward model if trained with RL" (Section 2.1). In [DeepSeek-R1](src-deepseek-r1-2025.md), by contrast, the DeepSeek-R1-Zero model is trained through reinforcement learning with a rule-based reward for accuracy and format; that reward trains the policy itself and does not grade intermediate steps.

## Glossary terms

- **Process supervision.** In this paper, feedback given to the reward model on individual reasoning steps, conditioned on what precedes each step.
- **Outcome supervision.** In this paper, one correctness label for an entire solution, given to the reward model.
- **Best-of-$`N`$ search.** Generate $`N`$ candidates and select the one with the highest verifier score.
- **Convincing wrong-answer solution.** A solution with an incorrect final answer that receives a high score from the current verifier.
- **Credit assignment.** Determining which part of a sequence was responsible for its success or failure.

## Quotes

> “We do not attempt to improve the generator with reinforcement learning (RL).” (Section 2.1, p. 2)

> “We selected these 500 test problems uniformly at random.” (Appendix C, p. 13)

## Open Questions

- How well does step supervision work when an intermediate step is difficult for a human to verify or when several reasoning paths are defensible? The authors leave generalization beyond mathematics open (Section 6.2).
- Would iteratively retraining the model that selects examples improve labeling efficiency? The authors observed instability and found no improvement over their small-model selection procedure (Section 4.2).
