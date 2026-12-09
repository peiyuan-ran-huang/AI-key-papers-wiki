---
title: "Let's Verify Step by Step"
type: source
tags: [NLP, reasoning, verification, reward-modeling, active-learning]
created: 2026-11-29
last_updated: 2026-11-29
status: draft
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
lineage: [uesato2022solving]
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Let's Verify Step by Step (2024)

## TL;DR

Lightman and colleagues trained a model to judge individual steps in a written math solution. Given 1860 candidate solutions per problem from a fixed generator, this verifier selected a correct final answer for 78.2% of a held-out set of 500 MATH problems. A verifier trained on final answers reached 72.4%, and majority voting reached 69.6% (Figure 3, Appendix C). The large verifiers had different training data. A separate experiment compared the types of feedback on identical samples using a model as the labeler.

## 🎓 For the newcomer

- **Intuition.** Suppose two worked solutions arrive at the right answer. One contains a mistake that a later mistake cancels. An answer key gives both full credit. Someone marking the work line by line can point to the first step that goes wrong. The researchers taught a second model to make that judgment, then used it to choose among solutions.
- **Prerequisites.** A [language model](../concepts/language-model.md) can sample several continuations for one problem. [Fine-tuning](../concepts/fine-tuning.md) teaches the verifier to predict a label from a worked example.
- **Analogy (epidemiology).** An analyst might reproduce a published risk ratio despite choosing the wrong cohort and making an offsetting error in the event count. Checking eligibility, follow-up and event counts in order reveals where two analyses first diverge. In the paper, the assessors checked mathematical steps. The study did not evaluate epidemiologic analyses.
- **Why it mattered.** The final test still graded the answer alone. Giving the verifier more precise feedback during training improved its ability to choose a solution under that same test, including when a larger pool contained more plausible mistakes (Sections 2.1 and 3).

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

**Builds on.** Uesato et al. (2022) supplied the experimental comparison between process and outcome feedback. Section 2 explicitly follows that methodology and Section 7.1 identifies the changes in model capability, supervision scale and benchmark. Cobbe et al. (2021) supplied the token-level verifier procedure for the ORM comparison arm (Appendix E). GPT-4 supplies starting weights and MATH supplies the problems (Section 2).

**Led to.** The authors released PRM800K so others could study step supervision with their labels. They identify using the verifier to fine-tune the generator with reinforcement learning as a future experiment (Section 2.1 and the reproducibility statement).

## Connections

- [Chain-of-thought prompting](src-cot-2022.md) elicits intermediate work. Here that written work gives a labeler something to assess.
- [Self-consistency](src-self-consistency-2022.md) pools votes across sampled final answers. It supplies a comparison for the trained verifier's ranking in Figure 3.
- [InstructGPT](src-instructgpt-2022.md) illustrates another use of a reward model, namely updating a policy with reinforcement learning. Lightman and colleagues hold the generator fixed during their ranking experiments.

## Common confusions

- **Selecting a solution and generating one are different tasks.** Best-of-$`N`$ accuracy credits the chosen candidate. The reported 78.2% required a pool of 1860 solutions for each problem.
- **Outcome feedback can come from different graders.** Both a final-answer check and a synthetic grader inspecting every step can produce one label for a whole solution. The experiment varied both the source and the granularity of feedback.
- **A high step score can still miss an error.** In Appendix I, Problem 9, a solution undercounts the ways to exchange two balls of the same color. The verifier accepts the faulty counting argument. The appendix examples illustrate failure modes and do not estimate their prevalence.

## Glossary terms

- **Process supervision.** Feedback on individual reasoning steps, conditioned on what precedes each step.
- **Outcome supervision.** One correctness label for an entire solution.
- **Best-of-$`N`$ search.** Generate $`N`$ candidates and select the one with the highest verifier score.
- **Convincing wrong-answer solution.** A solution with an incorrect final answer that receives a high score from the current verifier.
- **Credit assignment.** Determining which part of a sequence was responsible for its success or failure.

## Quotes

> “We do not attempt to improve the generator with reinforcement learning (RL).” (Section 2.1, p. 2)

> “We selected these 500 test problems uniformly at random.” (Appendix C, p. 13)

## Open Questions

- How well does step supervision work when an intermediate step is difficult for a human to verify or when several reasoning paths are defensible? The authors leave generalization beyond mathematics open (Section 6.2).
- Would iteratively retraining the model that selects examples improve labeling efficiency? The authors observed instability and found no improvement over their small-model selection procedure (Section 4.2).

