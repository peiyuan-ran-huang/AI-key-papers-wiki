---
title: "Mixture of experts: a model that uses only part of itself for each input"
type: concept
tags: [MoE, LLM, NLP, LSTM, conditional-computation, sparsity, gating, scaling]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [shazeer2017moe, kimiteam2026k3, chen2026attnres, guo2025deepseekr1, brown2020gpt3, hinton2015distilling, liao2025ehrr1]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Mixture of experts: a model that uses only part of itself for each input

> **Status: `cross-verified`.** A `concept` page synthesised from the seven source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*.

## TL;DR

In an ordinary neural network, every parameter takes part in the work on every input. A **mixture of experts** (MoE) breaks this link. It holds many small sub-networks, called **experts**, and a small extra network, the **gate** or **router**, that picks a few of them for each input. The others are not computed.

- **Two sizes.** Such a model has a *total* number of parameters and a much smaller number that is *activated* for one token (a piece of text). Kimi K3, for example, has 2.78 trillion in total and 104.2 billion activated.
- **What it can bring.** In a study of 2017, language models with far more parameters and nearly the same number of calculations per word predicted text better, up to a point.
- **What it does not save.** All the parameters still have to be stored, and counted calculations are not the whole cost.
- **What can go wrong.** Left alone, the gate tends to send everything to the same few experts. Extra measures have to keep the load even.
- **Few sources.** Only one of the seven cited papers, that of 2017, is mainly about the mixture-of-experts layer itself. The figures for newer models are those of their developers.

## 🎓 For the newcomer

- **Intuition.** What a network has learned is stored in its parameters, so a larger network can store more. But if every parameter is used every time, a larger network also needs more work for every input. The way out is to let the network grow and to use only the part that suits the input at hand.
- **Terms used below** *(short explanations; general background unless a paper is named)*.
  - **Parameters**: the numbers inside a model that training sets.
  - **Token**: a word or a piece of a word. A language model reads and writes text token by token ([tokenization](tokenization.md)).
  - **Layer**: one processing step of a network. Its output is the input of the next.
  - **Feed-forward network**: a simple network in which numbers pass from input to output through one or more layers, without a memory of earlier inputs.
  - **LSTM**: an older kind of network that reads a text in order and carries a memory along. The models of the 2017 study were of this kind.
  - **Perplexity**: a measure of how badly a [language model](language-model.md) predicts text. Lower is better.
  - **Batch**: the group of examples that is processed together. Graphics processors (**GPUs**) work efficiently only when batches are large.
- **Analogy: a journal and its reviewers** *(an illustration, not an identity)*. A journal keeps a pool of 900 reviewers. An editor reads each manuscript, sends it to two of them, and weighs the two reports. The pool can grow without more work per manuscript. It also shows the main danger: an editor who always asks the same few people overloads them, while the others gain little experience. The analogy ends in four places. An editor weighs the reports after reading them, but the gate sets its weights from the input, before any expert has answered; it does not judge the answers. No one assigns a subject to an expert. The gate and the experts learn at the same time. And the choice is made anew for each token and in each MoE layer, not once for a whole text.
- **Why it matters.** If the size of a mixture of experts is given as one number, that number can mislead *(this page's reading)*.

## How the layer works

The description follows [Shazeer et al. (2017)](../sources/src-moe-2017.md). The idea itself is older: the paper dates it to "more than two decades ago" and names Jacobs et al. (1991) and Jordan and Jacobs (1994). In most of the earlier work that it reviews, the mixture was the whole model. Eigen et al. (2013) had already used mixtures as parts of a deep model, and the paper says that it builds on this use. By its own account it adds two things: the choice is made anew at each position in the text, and most experts are left out of the computation.

```math
y = \sum_{i=1}^{n} G(x)_i \, E_i(x)
```

Here $`x`$ is the input, $`E_i(x)`$ is the answer of expert $`i`$, $`G(x)_i`$ is the weight that the gate gives to this expert, and $`y`$ is the output of the layer. The output is thus a weighted sum of answers. The saving comes from weights that are zero: "Wherever `G(x)_i = 0`, we need not compute `E_i(x)`."

The gate makes most weights zero in three steps:

1. It computes a score for every expert from the input.
2. It keeps the $`k`$ highest scores and drops the rest.
3. It turns the scores that are left into positive weights that add up to 1, with the [softmax](softmax.md) function *(what softmax does is general mathematics)*.

An example *(invented for this page)*: four experts get the scores 2, 1, 0 and −1, and $`k`$ is 2. The first two are kept. The softmax turns their scores 2 and 1 into the weights 0.73 and 0.27. If these two experts answer 10 and 20, the layer gives 0.73 × 10 + 0.27 × 20 = 12.7. Experts three and four are never computed.

In the paper, the experts are feed-forward networks of the same shape, each with its own parameters. The gate and the experts are trained together, by the ordinary training method (*back-propagation*). Some random noise is added to the scores before the choice. The paper gives its purpose: the noise makes it possible to train with the second of the two penalties described below.

## Total and activated parameters

These are the figures that the cited pages give for four models. The shares in the last column are this page's arithmetic.

| Model | Experts that can be chosen, per MoE layer | Chosen for each token | Always active | Total parameters | Activated | Activated share |
|---|---|---|---|---|---|---|
| Main model of the [Attention Residuals](../sources/src-attnres-2026.md) report (2026) | 256 | 8 | 1 | 48 billion | 3 billion | 6% |
| [DeepSeek-R1](../sources/src-deepseek-r1-2025.md) (2025) | not given | not given | not given | 671 billion | 37 billion | 6% |
| Kimi K2, as given in the K3 report | 384 | 8 | 1 | 1.04 trillion | 32.6 billion | 3% |
| [Kimi K3](../sources/src-kimi-k3-2026.md) (2026) | 896 | 16 | 2 | 2.78 trillion | 104.2 billion | 4% |

*("Not given": the cited source page does not state it; the paper may.)*

Three points help to read such figures.

- **The share of experts is not the share of parameters.** Kimi K3 chooses 16 of 896 experts, about 2%, but activates about 4% of its parameters. Its two *shared* experts work for every token. Other parts, such as those for attention, are not experts at all. *(That these parts explain the difference is this page's reading.)*
- **A dense model has only one size.** *Dense* means that all parameters are used every time. [GPT-3](../sources/src-gpt-3-2020.md), with 175 billion parameters, is such a model. Its authors call it ten times larger "than any previous non-sparse language model". The word "non-sparse" matters. By this paper's account, mixtures of experts had already reached 100 billion parameters (the study of 2017 reports up to 137 billion, see below), but in them "only a small fraction of the parameters are actually used on each forward pass" (one run of the model on an input).
- **Counting rules differ.** Some counts leave out the embeddings, the tables that turn tokens into numbers. One table of the Attention Residuals report does so for its activated parameters. This page therefore does not rank the models by them.

## What more parameters brought in the 2017 study

The authors kept the number of calculations per word nearly constant and varied the number of experts. They trained language models on a collection of news sentences with about 829 million words. The models had one MoE layer between two LSTM layers, and each word was processed by exactly four experts. The table shows selected rows of the paper's comparison.

| Model | Experts | Parameters (million) | Calculations per word (million) | Perplexity |
|---|---|---|---|---|
| 4xLSTM-512, no experts | – | 8.4 | 8.4 | 46.0 |
| MoE-4 | 4 | 8.4 | 8.4 | 45.0 |
| MoE-32 | 32 | 37.8 | 8.4 | 39.7 |
| MoE-256 | 256 | 272.9 | 8.6 | 35.7 |
| MoE-1024-h | 1024 | 1079.0 | 8.5 | 34.6 |
| MoE-4096-h | 4096 | 4303.4 | 8.9 | 34.1 |

*(Perplexity on test text after ten passes through the training text. Parameters without the embedding and the final softmax layer. "Calculations" are multiply-and-add steps when the model is applied to one word, without the final softmax layer. The first model is one of four without sparsity that the authors matched for calculations; the four lay between 44.7 and 46.1. For the two largest models, a setting against overfitting, the [dropout](dropout.md) rate, was also higher. An "h" marks a gate in two stages: it first picks groups of experts, then experts within them.)*

From the first row to the last, the parameters grow about 500 times and the calculations by about 6% *(this page's arithmetic)*. The paper describes the largest model as having "an impressive 24% lower perplexity on the test set" than the matched models. With only four experts, all of them always active, there was no such gain.

The authors repeated the test on a collection of about 100 billion words.

- **The gain went on.** Perplexity improved up to 65,536 experts with 68 billion parameters. It was then 39% below the matched model without experts.
- **Then it stopped.** With 131,072 experts and 137 billion parameters it was slightly worse again (29.2 against 28.9, after one pass through the text). The paper says "possibly a result of too much sparsity". It did not test this explanation.
- **More text made size more useful.** The advantage of the larger models was greater after 100 billion words than after 10 billion.

The paper concludes that it is "the first to demonstrate major wins from conditional computation in deep networks". This is its own claim. *Conditional computation* is the general name for networks in which only a part is active for each example.

## What it does not save

- **Memory.** An expert that is not chosen still has to be stored. In the 2017 study, most models for the large collection were trained on 32 GPUs. The two largest needed 64 and 128, "so as to have enough memory for all the parameters". The Kimi K3 report says that the weights of the experts "dominate the model's parameter memory".
- **Work outside the experts.** In the 2017 models with experts, the experts accounted for 37% to 46% of all floating-point operations (single calculations). The rest fell to the other parts of the work.
- **Speed in practice.** The number of calculations does not show how well the machines are used. On the large collection, the matched model without experts reached 1.23 trillion calculations per second on each GPU. The models with experts reached 0.83 with 32 experts, 1.07 to 1.14 with 256 to 4,096, 0.96 with 16,384, 0.72 with 65,536 and 0.30 with 131,072. The authors call 0.72 "respectable" and 0.30 very low. As the likely reason for the last value they name that they did not enlarge the batch in proportion to the number of GPUs. *(These calculations are counted by another rule than those in the table above: they include the steps that correct the parameters and the training of the final softmax layer, and a multiply-and-add step counts twice.)*
- **Large batches.** If each example goes to 4 of 256 experts, an expert sees on average only 1 in 64 examples of a batch. Small batches waste the speed of a GPU. One of the paper's answers was to give every GPU its own copy of the ordinary layers and of the gate, and a share of the examples, but to keep only one copy of each expert. This copy receives its examples from all GPUs together.

One comparison in the paper needs its conditions. One MoE model beat the best published result on the smaller collection with "only 6% of the computation". This holds for calculations per word, and with ten passes through the text for both: 34.1 against 34.7. The published model had reached 30.6 after 100 passes. A larger MoE model reached 28.0 after ten passes, but with nearly as many calculations per word as the published model (142.7 against 151 million).

## When experts go unused

The authors of the 2017 paper describe the problem:

> "We have observed that the gating network tends to converge to a state where it always produces large weights for the same few experts. This imbalance is self-reinforcing, as the favored experts are trained more rapidly and thus are selected even more by the gating network."

**The answer of 2017: two penalties.** Training normally makes the prediction error small. The authors added two terms that grow when the experts are used unevenly. One looks at the sum of the weights that each expert receives. The other looks at the number of examples it receives. The first alone is not enough, the paper argues: one expert may get few examples with large weights, and another many examples with small weights. That causes memory and performance problems when the work is spread over many machines.

They tested this on the model with 256 experts, with ten passes through the training text:

| Penalties | Perplexity | Load of the busiest expert, compared with the average |
|---|---|---|
| none | 39.8 | 17.80 times |
| one or both, in five settings | 35.6 to 35.7 | 1.07 to 1.47 times |

So, in this test, an even load went along with better predictions. Which of the two penalties was used made little difference to the predictions: all settings with at least one of them gave very similar quality. It did matter for the load. With the first penalty alone, the busiest expert still received 1.47 times the average, the highest value of the five settings.

**The answer of Kimi K3: shift the scores.** K3 adds no penalty. It takes over an earlier method in which each expert has a number that is added to its score, only for the choice. It changes how this number is set during training: from the distribution of the scores, so that each expert gets its planned share of tokens. When the finished model is used, the numbers stay fixed. The report calls this *Quantile Balancing*. A small drawing in the report shows the effect: eight tokens go to four experts, first with loads of 4, 3, 1 and 0, and after the correction with 2 each. For the way in which it computes this in practice, the report says: "we observe no measurable residual load imbalance". Its source page gives no figure for how much this step alone improves the model.

K3's layer is a changed form of an earlier design called *LatentMoE*, which is not the layer of 2017. With so many experts and so few of them active, another problem appeared. In the original LatentMoE design, the numbers inside the part with the chosen experts grew out of control ("exploding internal activations in the routed branch"). K3 therefore adds a rescaling step ([normalization](normalization.md)) and a function that limits large values.

## How the two designs differ

| | Shazeer et al. (2017), language models | Kimi K3 (2026) |
|---|---|---|
| Place in the network | one layer between two LSTM layers | the feed-forward part of its layers, except for one dense layer |
| Experts per MoE layer | from 4 up to 131,072 | 896 to choose from, and 2 shared |
| How the gate scores | softmax over the highest scores, with noise | sigmoid scores (each expert is scored by itself) |
| How the load is kept even | two penalties during training | a shift of each score, set from the distribution of scores |

*(The K3 report does not cite the 2017 paper, so the comparison is this page's reading. The sigmoid scores of K3 are taken from the report itself, §2.3.3. The explanation of "sigmoid" in brackets is general background.)*

K3 has another means to make many experts affordable, and it comes from LatentMoE. The experts to choose from work with a shorter list of numbers for each token than the main path of the model: 3,584 instead of 7,168.

## Do experts become specialists?

Yes, by the account of the 2017 paper, but its examples are patterns of words, not fields such as medical specialities *(this page's reading)*. The authors looked at a translation model from English to French and report that "the experts indeed become highly specialized by syntax and/or semantics". They show three of 2,048 experts as examples. One of them was chosen most strongly for words about speed, such as "rapidly growing". It had not been given this subject; the choice was learned *(this page's reading)*. The gate of this model was a variant of the one described above: it gives every expert the same number of examples.

[Hinton et al. (2015)](../sources/src-knowledge-distillation-2015.md) had taken another way for images. They started from a trained general model, used its predictions to divide the classes of images into groups, and then trained a separate specialist model for each group. The general model also decided which specialists to ask. They compared this with the mixtures of experts of 1991. There, they argue, the gate learns who should handle an example while the experts are still learning, and this makes the training hard to spread over many machines. Specialists with fixed subjects can be trained independently and at the same time. The layer of 2017 came later; how its authors spread the work is described above.

## Common confusions

- **"A mixture of experts is an ensemble."** An ensemble runs all its members and averages them. Here, experts that are not chosen are never computed.
- **"Kimi K3 needs as much computing per token as a dense model with 2.8 trillion parameters."** No. About 104 billion parameters are used for a token, and the computing follows this number *(the second half is general background, not from the report)*. The 2.8 trillion are the size of the whole model, all experts included.
- **"Then most of the model is useless."** The choice is made anew for each token and in each MoE layer. Parameters that are idle for one token may be used for the next *(this page's reading)*.
- **"The experts are models for different fields."** They are small parts of one layer. The Kimi K3 report uses the same word for something else as well: in a later stage of training, an "expert" is a whole model that is trained for one field of tasks at one level of effort, and there are nine of them.
- **"Two models with the same total are equally large."** Compare totals with totals and activated counts with activated counts, and look at what was counted.

## What the cited pages do not answer

- **How much does the design contribute to today's models?** The 2017 study varied the number of experts while the calculations stayed nearly the same. The cited pages on newer models report no such test. The Attention Residuals report changes another part and leaves the choice of experts as it was. The DeepSeek-R1 paper is about training with rewards. The Kimi K3 report gives a gain for its whole recipe and does not say what share of it comes from the experts.
- **How many experts are best?** The 2017 study found a limit for its own models and texts. No cited page gives a general rule.
- **Does the design help with health data?** No cited page tests this. DeepSeek-R1 was one of the models compared with [EHR-R1](../sources/src-ehr-r1-2025.md), a language model for health records, but such a comparison does not show what the experts contribute. The authors of EHR-R1 say that their specialised model "may attenuate general-purpose capabilities". They name "mixture-of-experts routing" as one of several possible remedies for future work.
- **How did the design develop after 2017?** This page rests on few papers and does not trace it. Works that the Kimi K3 report names, such as DeepSeekMoE, are not covered.

## Connections

- [src-attnres-2026](../sources/src-attnres-2026.md) (grounded-in) Attention Residuals: The report gives an example of a model that uses a few selected experts and a shared expert. It activates only a small share of all its adjustable settings for each input.
- [src-deepseek-r1-2025](../sources/src-deepseek-r1-2025.md) (grounded-in) DeepSeek-R1: The paper is the source for another example of the two sizes: the model on which DeepSeek-R1 rests is a mixture of experts and activates only a small part of its parameters for each piece of text.
- [src-ehr-r1-2025](../sources/src-ehr-r1-2025.md) (grounded-in) EHR-R1: The paper is the source for an outlook on health data: its authors warn that a model specialised in health records may lose general abilities, and name routing between experts as one possible remedy for future work.
- [src-gpt-3-2020](../sources/src-gpt-3-2020.md) (grounded-in) GPT-3: The paper is the source for the counterpart: a language model made larger in the plain way, so that computing grows along with the parameters. It notes that mixtures of experts use only a small fraction of their parameters at a time.
- [src-kimi-k3-2026](../sources/src-kimi-k3-2026.md) (grounded-in) Kimi K3: Kimi K3 activates only a few of its experts for each piece of text. It gives each expert its own adjustment to the selection score and uses no extra routing penalty.
- [src-knowledge-distillation-2015](../sources/src-knowledge-distillation-2015.md) (grounded-in) Knowledge distillation (the 2015 paper): The paper is the source for another way to get specialists: a general model is trained first, separate models are then trained independently on groups of classes, and the general model decides which of them to ask.
- [src-moe-2017](../sources/src-moe-2017.md) (grounded-in) Mixture-of-experts layer: A trained gate picks a few subnetworks for each input. Because the gate tends to favour the same ones, an extra training penalty encourages it to spread the work more evenly.
- [language-model](language-model.md) (related) Language model: Some large language models use mixtures of experts to activate only part of the network for each piece of text. Text prediction is one way to evaluate these models.
- [normalization](normalization.md) (related) Normalisation: Normalisation brings the numbers inside a network back to a common scale. A very large mixture of experts can need such a step, because the numbers in the part with the chosen experts may otherwise grow out of control.
- [scaling-laws](scaling-laws.md) (related) Scaling laws: Scaling laws ask how a computing budget is best split between a larger model and more text. A mixture of experts loosens the tie between size and computing, because only a few of its parts work on each input.
- [softmax](softmax.md) (related) Softmax: Softmax turns a row of scores into positive weights that add up to one. In the classic design the gate uses it to weigh the answers of the few experts it has chosen.
