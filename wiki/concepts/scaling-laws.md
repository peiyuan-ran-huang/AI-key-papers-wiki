---
title: "Scaling laws: how to split a computing budget between model size and data"
type: concept
tags: [NLP, LLM, scaling-laws, power-law, compute-optimal, pretraining, transformer]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [kaplan2020scaling, hoffmann2022chinchilla, brown2020gpt3, touvron2023llama]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Scaling laws: how to split a computing budget between model size and data

> **Status: `cross-verified`.** A `concept` page synthesised from the four source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*.

## TL;DR

A **scaling law** is a fitted curve. It says how the loss of a language model, a measure of its prediction error, falls when the model, its training text or the computing work grows. Two papers used such curves to ask the same question: with a fixed amount of computing, how large should the model be, and how much text should it read? They gave different answers.

- **Kaplan et al. (2020):** put most of any extra computing into a larger model. With ten times the computing, the model grows about 5 times and the text about 2 times.
- **Hoffmann et al. (2022), the Chinchilla paper:** let both grow equally. When the model doubles, the text doubles too.
- **Why they differ:** the second paper points to how the runs of the first were set up: one training plan for all models, and mostly smaller models. It does not say how much each point accounts for.
- **What the curves leave open:** they describe the error in predicting text, and do not say directly how well a model does a task, or what it costs to use.

## 🎓 For the newcomer

- **Intuition.** Training a language model uses up computing. The amount depends mainly on two things multiplied together: how large the model is, and how much text it reads. With a fixed budget, a larger model must therefore read less text. Too small a model cannot learn enough; too little text leaves a large model undertrained. Somewhere between lies the best split, and a scaling law is a way to find it from small, cheap runs.
- **Terms used below** *(short explanations, here and in brackets further down; general background unless a paper is named)*.
  - **Parameters**: the numbers inside a model that training sets. Their count is the *size* of the model.
  - **Token**: a word or a piece of a word. The amount of training text is counted in tokens.
  - **Loss**: how badly the model predicts the next token from the tokens before it, averaged over a text. Lower is better. It is the average negative log-likelihood (*cross-entropy*), not the percentage of wrong predictions. The laws here were fitted to models of this next-token kind; [language-model](language-model.md) also describes another kind.
  - **Compute**: the number of arithmetic operations used in training. Both papers use the approximation *compute ≈ 6 × parameters × tokens*; Hoffmann et al. count the operations in more detail for their main analysis, with little difference. The unit *FLOPs* (floating-point operations) counts single operations.
  - **Learning rate**: a factor that sets how large the correction to the parameters is at each training step. A **learning-rate schedule** plans how this factor changes during the run, usually ending low.
  - **Inference**: using the finished model (not statistical inference). **Compute-optimal**: giving the lowest loss for a given training budget. **Benchmark**: a fixed set of tests on which models are compared.
  - **Power law**: a relation in which doubling one quantity always multiplies the other by the same factor. On a chart with logarithmic axes it is a straight line. Its **exponent** says how steep the line is.
- **Analogy: a cohort study with a fixed budget** *(adapted from the Chinchilla source page; an illustration, not an identity)*. You can recruit more participants (more text) or measure each one in more detail (a larger model). Spending nearly all on one side wastes money. A few small pilot studies could show how precision changes with each, and you would plan the large study from them. The analogy ends here: for a study, statistical theory helps to choose the split. The scaling curves are only fitted, and no theory says where they stop holding.
- **Why it matters** *(this page's reading)*. The number of parameters alone says little about how well a model was trained. These papers show why the amount of text and the compute belong beside it.

## What is measured: loss falls along a power law

[Kaplan et al.](../sources/src-scaling-laws-2020.md) trained many language models built on the [Transformer](../sources/src-transformer-2017.md) architecture. The models had from 768 parameters up to 1.5 billion, embeddings not counted (see below). The collections of web text held from 22 million to 23 billion tokens; this is the size of the collection, not the amount that a run reads. They let one factor grow while the others were not the bottleneck, and fitted a power law to each.

| What grows | Condition given by the paper | Exponent | Loss after one doubling |
|---|---|---|---|
| parameters | trained to convergence on enough text | 0.076 | × 0.95 |
| tokens in the text collection | large model, limited text, training stopped early | 0.095 | × 0.94 |
| compute | enough text, a model of the best size, a small enough batch | 0.050 | × 0.97 |

*(Loss falls, so one doubling multiplies it by 2 to the power of minus the exponent. The factor 0.95 is the paper's own example; the other two are this page's arithmetic. "Convergence" is the point where further training hardly helps. "Stopped early" belongs to the experiments with limited text. A "batch" is the group of texts read before each correction.)*

So the gain is regular but small: twice the parameters lower the loss by about 5%. The fits held over about eight orders of magnitude (factors of ten) of compute, six of parameters, and over two of tokens in the collection. The shape of the model mattered little: with the number of parameters held fixed, the loss varied by only a few percent over a wide range of shapes (many thin layers or fewer wide ones).

Two cautions come from the authors. The constants in the formulas depend on the vocabulary (the set of tokens that the model knows) and on how the text is cut into tokens, and so "do not have a fundamental meaning". And the paper says: "At present we do not have a solid theoretical understanding for any of our proposed scaling laws."

## The first answer: mostly a larger model

Kaplan et al. then asked how to spend a fixed amount of compute. In their fits, the best model size grew as compute to the power 0.73, and the text as compute to the power 0.27. Larger models needed less text to reach the same loss; this is what "sample-efficient" means below. The abstract draws the conclusion:

> "Larger models are significantly more sample-efficient, such that optimally compute-efficient training involves training very large models on a relatively modest amount of data and stopping significantly before convergence."

Missing the best size somewhat was cheap: by the paper's estimate, models between 0.6 and 2.2 times that size can be trained with a 20% larger compute budget. The authors add that the estimate should not be trusted for very large models.

## The second answer: both equally

[Hoffmann et al.](../sources/src-chinchilla-2022.md) asked the question again with over 400 language models. They estimated the best split in three ways. The exponents below say how the best size and the best amount of text grow with compute; they are not the exponents of the loss in the first table.

| Way of estimating | Exponent for model size | Exponent for tokens |
|---|---|---|
| 1. fix the model sizes, vary the tokens | 0.50 | 0.50 |
| 2. fix the compute, vary the model size | 0.49 | 0.51 |
| 3. fit one formula to all final losses | 0.46 | 0.54 |
| Kaplan et al., for comparison | 0.73 | 0.27 |

The abstract states the rule:

> "for compute-optimal training, the model size and the number of training tokens should be scaled equally: for every doubling of model size the number of training tokens should also be doubled"

**An example.** Suppose the compute grows ten times. Under the first rule, the Chinchilla paper calculates, the model grows about 5.5 times and the text 1.8 times (Kaplan et al. themselves say 5 and 2). Under equal exponents, each grows about 3.2 times *(this page's arithmetic: the square root of ten)*.

**The tests.** The authors then tried the rule.

- *A small test.* For a budget of 10²¹ FLOPs, the older rule predicts a best size of 4.68 billion parameters, and the first of the three ways predicts 2.86 billion. They trained a model near each size, and the smaller one did better.
- *A large test.* An earlier model, Gopher, has 280 billion parameters and had read 300 billion tokens. For the same compute, the authors predicted a best size "somewhere between 40 and 70 billion parameters". They trained **Chinchilla** with 70 billion parameters on 1.4 trillion tokens. On MMLU, a benchmark of 57 tasks, Chinchilla reached an average accuracy of 67.6% and Gopher 60.0%, each with five worked examples in the input. Chinchilla was better on 51 tasks, equal on 2 and worse on 4, one of them econometrics.

The large test compares two models only, and they differ in more than the split. Among other things, Chinchilla used another optimiser (the procedure that makes the corrections), a changed way of cutting text into tokens, and a slightly different mix of texts.

## Why did the second paper reach another answer?

The Chinchilla paper says that it differs from the earlier study in "several important ways". Its source page reports two of them as the explanation.

1. **The training plan did not fit the short runs.** By the paper's account, Kaplan et al. used the same number of tokens and the same learning-rate schedule for all models. Hoffmann et al. found that the final loss is best when the schedule approximately matches the number of tokens, whatever the size of the model. If the schedule is made for 130 billion tokens, the loss read off much earlier is higher than it would be with a plan made for that shorter run. So training on less text looked worse than it is. The paper says that this "eventually contributes to the conclusion that model size should increase faster than training data size as compute budget increases". *(The source page does not explain this last step further.)* Kaplan et al. themselves report that results *at convergence* were largely independent of the schedule, and that they did not try higher learning rates for runs that stopped before it.
2. **The models were smaller.** The paper says that most runs of Kaplan et al. were "significantly smaller", many below 100 million parameters. Most of its own had more than 500 million, and they went up to 16 billion. The source page adds why the range matters: the paper also reports some curvature where a pure power law would be straight.

*An illustration of the first reason (this page's own):* a runner follows a plan for a marathon in twenty weeks. A time trial in week four shows less than the runner could reach with a plan made for four weeks.

The paper does not say how much of the difference either reason explains.

**The two papers do not count in the same way.** *Putting these points together is this page's reading; no cited page says how much they matter for the two answers.*

- **Model size.** Kaplan et al. leave out the parameters of the embeddings, the tables that turn tokens into numbers. Hoffmann et al. count them and call their contribution small for large models. The Chinchilla paper does not remark on the difference between the two counts.
- **Compute.** The compute exponents of Kaplan et al. given above (0.050, 0.73 and 0.27) belong to an *adjusted* compute: what the training would have needed with very small batches. For unadjusted compute, a figure in the same paper gives 0.88 instead of 0.73.
- **Loss.** Kaplan et al. fit the loss on test text, which is kept out of the training. Hoffmann et al. use the smoothed training loss, measured on the text being learned from, as an estimate of it, which they justify because each run used fewer tokens than their whole collection holds.

## Two models that relate to these laws

**[GPT-3](../sources/src-gpt-3-2020.md) (Brown et al., 2020)** follows the recipe of Kaplan et al.: it trains "much larger models on many fewer tokens than is typical". Its eight sizes, from 125 million to 175 billion parameters, all read 300 billion tokens. The loss continued along the power law for two more orders of magnitude of compute, "with only small deviations from the predicted curve". The Chinchilla paper later lists GPT-3 among the large models trained on about 300 billion tokens, and calls the large models of its time "significantly undertrained". For a model of 175 billion parameters it projects trillions of tokens. Its estimates range from 3.7 to 12.0 trillion, depending on the method, and the authors note "significant uncertainty" in extrapolating so far.

**[LLaMA](../sources/src-llama-2023.md) (Touvron et al., 2023)** has a training approach "inspired by the Chinchilla scaling laws", but asks another question. The laws look for the best model for a training budget. The LLaMA paper objects that this aim "disregards the inference budget, which becomes critical when serving a language model at scale". Training is paid once, use is paid each time. A smaller model trained for longer may cost more to train and less to run. The authors write that a model with 7 billion parameters keeps improving even after one trillion tokens. (Their own model of that size read one trillion, so their training curve does not show this.)

- On the seven common-sense benchmarks for which the paper's table has a GPT-3 score, without examples in the input, LLaMA with 13 billion parameters scored above GPT-3 with 175 billion on five and below it on two.
- LLaMA with 65 billion parameters scored above Chinchilla on all five common-sense benchmarks for which the paper's table has a Chinchilla score. On MMLU it was behind: 63.4 against 67.5. The authors offer as a possible explanation that their training text held fewer books and academic papers. *(The LLaMA paper gives 67.5 for Chinchilla; the 67.6 above is from the results table of the Chinchilla paper, whose abstract also says 67.5.)*
- Where the paper states a source, the scores of other models come from other publications; for the common-sense table they do. The conditions were therefore not necessarily the same.

| Model | Parameters (billion) | Tokens (billion) | Tokens per parameter |
|---|---|---|---|
| GPT-3 | 175 | 300 | 1.7 |
| Gopher | 280 | 300 | 1.1 |
| Chinchilla | 70 | 1400 | 20 |
| LLaMA-65B | 65.2 | 1400 | 21 |
| LLaMA-13B | 13.0 | 1000 | 77 |

*(The last column is this page's arithmetic. It shows how differently the budget was split; it does not rank the models.)*

## What the laws do not tell

- **Loss is not ability.** Kaplan et al. write that it remains to be seen whether a lower loss "translates into improvement on relevant language tasks". GPT-3 shows both sides *(this page's reading)*. Its average over 42 benchmarks rose with size, though the authors warn that it is not "a rigorous or meaningful benchmark in itself". With worked examples in the input, adding and subtracting two-digit numbers succeeded only half the time with 13 billion parameters, but with 175 billion in 100.0% (adding) and 98.9% (subtracting) of the problems. On WiC, a test in which two sentences are compared, even the largest model was at chance level (49.4%).
- **The curves may bend.** Kaplan et al. calculate that two of their own laws must contradict each other at a very large scale, with a highly uncertain position. Hoffmann et al. assume a power law between compute and the best model size, but see signs of bending at high compute: "This suggests that we may still be overestimating the optimal size of large models."
- **The best split is hardly tested at large scale.** Hoffmann et al. have only two comparable runs at large scale, and none at the scales between these and their smaller runs. In the second way of estimating, the largest budget was 3 × 10²¹ FLOPs; Gopher used about 190 times as much *(this page's arithmetic from 5.76 × 10²³)*.
- **When text runs short.** In all runs behind the Chinchilla analysis, the model went through the text collection less than once, so the fits do not cover text that is read again. The large Chinchilla run itself did read parts of its text more than once. Kaplan et al. did train on limited text: to avoid overfitting, a model 8 times as large needed roughly 5 times as much text. They add that this does not typically give the most compute-efficient training.

## Common confusions

- **"Chinchilla shows that large models are worse."** No. It shows that a smaller model with more text did better *for the same compute*. With a larger budget, the best size grows too.
- **"A larger model needs less text."** For the *same loss*, yes, in the fits of Kaplan et al. For the *best use of a growing budget*, both papers let the text grow along with the model; they differ in how fast.
- **"Compute-optimal means cheapest."** It means the lowest loss for a given training budget. Chinchilla and Gopher were trained with about the same compute. The smaller model saves later, when it is used; the Chinchilla paper names this benefit itself, but its rule does not count it.
- **"The rule is 20 tokens per parameter."** This figure fits the projections of the first method at certain sizes. For a model of 175 billion parameters, the third method projects 12.0 trillion tokens, about 69 for each parameter *(this page's arithmetic)*. The ratio stays the same at every budget only if the two exponents are equal; under the third method it rises slowly.
- **"Kaplan et al. were simply wrong."** The account of the Chinchilla paper is narrower. It replaces the split and points to how the earlier runs were set up; it too assumes a power law, here between compute and the best model size.

## What the cited pages do not answer

- **How much does each reason explain?** The Chinchilla paper gives no shares for the differences that it names.
- **Do the laws hold for clinical text or for other kinds of data?** No cited page reports a scaling fit on health data. Hoffmann et al. repeated their second method on two other sets of text: the exponents for size and tokens were 0.50 and 0.50 on C4 (the data set of the earlier T5 paper), and 0.53 and 0.47 on program code from GitHub. Beyond text, Hoffmann et al. expect a similar trade-off and Kaplan et al. conjecture similar relations; neither shows them. Kaplan et al. add that they do not know which of their results depend on the structure of natural language.
- **What is the best size when use counts too?** The LLaMA paper raises the question; its source page reports no fitted law for it.
- **What does later work say?** This page rests on four papers from 2020 to 2023.

## Connections

- [src-chinchilla-2022](../sources/src-chinchilla-2022.md) (grounded-in) Chinchilla: As the training budget grows, Chinchilla's scaling rule grows model size and training data in step. With the same training budget as Gopher, Chinchilla achieved better results with a smaller model.
- [src-gpt-3-2020](../sources/src-gpt-3-2020.md) (grounded-in) GPT-3: The paper is the source for a very large model that followed the first law: it was trained on fewer pieces of text than was usual for its size, and its prediction error kept falling almost as the curve had foretold.
- [src-llama-2023](../sources/src-llama-2023.md) (grounded-in) LLaMA: The paper is the source for a limit of the laws: they look for the best model for a training budget and leave out what it costs to use the model. Its authors therefore train on more text than is usual.
- [src-scaling-laws-2020](../sources/src-scaling-laws-2020.md) (grounded-in) Scaling laws for neural language models: The paper is the source for the first law: prediction error falls in a regular way as model, text and computing grow. Its advice is to train very large models on a modest amount of text.
- [in-context-learning](in-context-learning.md) (related) In-context learning: As language models grow, tests of in-context learning can track whether better text prediction goes together with better performance on tasks presented in the input.
- [language-model](language-model.md) (related) Language model: Scaling laws for language models describe how the loss from predicting the next piece of text changes with model size, training data, and computing effort.
- [self-supervised-learning](self-supervised-learning.md) (related) Self-supervised learning: In self-supervised learning the data supply their own answers, for example the next word of a text. No one has to label anything, so training texts can be made very large, and it is this growth that the scaling laws describe.
- [transformer-lineage](../lineages/transformer-lineage.md) (related) Transformer lineage: Scaling laws say how large a model should be for a given amount of computing. The family tree of the Transformer shows models built with such rules in mind, among them LLaMA, whose way of training was inspired by the second of these laws.
