---
title: "Softmax"
type: concept
tags: [softmax, attention, CNN, NLP, image-classification]
created: 2026-06-23
last_updated: 2026-12-24
status: cross-verified
sources: [vaswani2017attention, krizhevsky2012imagenet]
audit_scope: facts-and-teaching
audited_on: 2026-11-04
audited_by: paper-audit-v0.10.1
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-11-04
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Softmax

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages. The claims are drawn from the two `sources:` pages ([the Transformer](../sources/src-transformer-2017.md) and [AlexNet](../sources/src-alexnet-2012.md)) **with one declared class of exception — the general mathematics of the function itself**. Neither source defines softmax in isolation (both treat it as a standard known function), so **four** things are stated here as **general background, NOT source-grounded** (the complete list, established by sweep, not sampling): (i) the definition in words — exponentiate each score, divide by the sum of the exponentials; (ii) its closed form $`\sigma(z)_i = e^{z_i}/\sum_j e^{z_j}`$; (iii) the property that the largest score receives the largest probability while every score keeps some weight; and (iv) that the transform is fixed. (i)–(iii) are flagged locally at their main statements; (iv) appears only in passing, in the Analogy, under this note's cover, as do (i) and (iii) in the TL;DR, and (i)–(ii) are restated in *Open questions*. Everything about how the two sources **use** softmax — every number, benchmark, and the scaled dot-product attention formula — **is** grounded. Softmax is a standard mathematical function used pervasively in the field; this page is deliberately concise and grounds the function in how those two sources actually *use* it, not in a general treatment.

## TL;DR
Softmax turns a vector of real-valued scores into a probability distribution — every output is positive and the outputs sum to 1 — by exponentiating each score and dividing by the sum of the exponentials. The vault's sources use it in two characteristic roles: as the **final classification layer** (AlexNet's 1000-way output over ImageNet classes) and **inside attention** (the Transformer's scaled dot-product attention, $`\text{softmax}(QK^\top/\sqrt{d_k})V`$, where it converts query–key similarities into the weights of a weighted average).

## 🎓 For the newcomer
- **Intuition.** A neural network often produces a list of raw scores — one per class at its final layer, or one per position inside an attention step — and those scores can be any real numbers, positive or negative. Softmax converts that list into a set of *probabilities*: it makes every value positive (by exponentiating) and forces the whole set to add up to 1 (by dividing each by the total). The largest score becomes the largest probability, but every real-valued score still contributes something *(general background, not stated by either source — see the status note above)*; a position receives *exactly* zero weight only when its score is $`-\infty`$, which is what the Transformer's masking does (see *Common confusions*). It is the standard way to ask a network "of these options, how much weight does each one get?" — whether the options are the 1000 ImageNet categories or the positions a query may attend to.
- **Prerequisites.** [attention](attention.md) (where softmax produces the attention weights); [embedding-space](embedding-space.md) (the scores being normalised are computed from vectors). Helpful background: what a probability distribution is (non-negative values summing to 1).
- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). Softmax is like turning a set of un-normalised likelihoods into posterior weights that sum to 1: each raw score is exponentiated and then divided by the total, so the outputs behave like relative weights across mutually exclusive options — much as you might normalise a set of model weights so they sum to 1 before taking a weighted average. (Analogy only: softmax has no prior, no estimand, and the exponentiation is a fixed transform, not a statistical inference — it is a structural parallel to "normalise scores into weights that sum to one," not a Bayesian procedure.)
- **Why it matters.** Softmax is the join point between a network's internal real-valued scores and a usable probability distribution. In this vault it appears at two load-bearing places: it is the **output** that lets a classifier report class probabilities (AlexNet), and it is the **gate inside attention** that lets the Transformer decide how much each position contributes — so it is foundational to both the image classifiers and the attention-based models that the wiki covers.

## What it is
Neither source devotes a section to defining softmax in isolation — both treat it as a standard, known function — so this page describes it only as far as the sources' usage makes explicit. By its standard mathematical definition (general background, not spelled out in either source), softmax maps a vector of real-valued scores to a probability distribution: it exponentiates each score (making it positive) and normalises by the sum of the exponentials (so the results sum to 1). The result is interpretable as a probability over a fixed set of options — the class labels of a classifier, or the positions a query attends over. The mathematical closed-form definition of the function itself is not written out in either source page (declared in *Open questions*).

## How the vault's sources use it

- **[AlexNet](../sources/src-alexnet-2012.md) — softmax as the final classification layer.** AlexNet's eight learned layers (five convolutional, three fully-connected) end in a **1000-way softmax**, and, as the AlexNet page puts it, the network maximizes the multinomial logistic regression objective. The softmax converts the final layer's activations into a probability distribution over the 1000 ImageNet classes. Two practices on the AlexNet page are downstream of this softmax output: the model's **top-5** error counts a test image as wrong only when its correct label is not among the five labels the model deems most probable (i.e., the five highest softmax outputs), and at test time the network **averages its softmax predictions** over ten image patches (the four corners + centre, plus their horizontal reflections). So softmax is both the training-time objective layer and the quantity that is averaged at inference.

- **[the Transformer](../sources/src-transformer-2017.md) — softmax inside attention.** The Transformer's scaled dot-product attention is, for matrices $`Q, K, V`$:

```math
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

Here softmax converts the matrix of scaled query–key similarities into **attention weights** — a distribution over positions — which then weight the value vectors $`V`$ in a weighted average. The Transformer page records two design points that turn specifically on softmax's behaviour. First, the $`1/\sqrt{d_k}`$ scaling is the paper's modification to ordinary dot-product attention, and its rationale is recorded there as a **conjecture, not an established mechanism**, with the authors' hedge preserved: "**We suspect that** for large values of $`d_k`$, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients" (§3.2.1) — so they are rescaled before the softmax. The conjecture is not free-standing — it explains an effect §3.2.1 reports as **observed**, that additive attention outperforms unscaled dot-product attention at larger $`d_k`$ — and the paper reports no experiment testing whether the scaling closes that gap. Second, the decoder's **masked** self-attention sets the scores for future positions to $`-\infty`$ *before* the softmax, so those positions receive zero weight — which, **combined with offsetting the output embeddings by one position**, preserves the auto-regressive property that "predictions for position $`i`$ can depend only on the known outputs at positions less than $`i`$." A separate use on the Transformer page is the model's output layer: a pre-softmax linear transformation shares its weight matrix with the token embedding layers (§3.4).

The common thread across both: softmax is the step that converts arbitrary real-valued scores into a normalised set of weights — class probabilities in AlexNet, attention weights in the Transformer.

## Common confusions
- **Softmax (the normalising function) vs the scores fed into it.** In attention, softmax is applied to the *scaled* similarities $`QK^\top/\sqrt{d_k}`$, not the raw dot products; the $`1/\sqrt{d_k}`$ rescaling is the authors' response to what they **suspect** large dot products do to softmax's gradients ([the Transformer](../sources/src-transformer-2017.md)). The function and its input are distinct things.
- **Masking happens before softmax, not after.** The Transformer's decoder sets masked positions to $`-\infty`$ *before* the softmax, which then assigns them zero weight — masking is an input to softmax, not a post-hoc edit of its output.
- **Softmax as an output layer vs softmax inside attention.** AlexNet's 1000-way softmax is the model's *final* layer producing class probabilities; the Transformer's softmax is an *internal* step inside every attention computation producing position weights. Same function, two structurally different roles — both appear in this vault.

## Connections

- [src-alexnet-2012](../sources/src-alexnet-2012.md) (grounded-in) AlexNet: The paper shows softmax as the last step of an image classifier: it turns the output of the final layer into a distribution over the classes. At test time, the predictions for several patches of an image are averaged.
- [src-transformer-2017](../sources/src-transformer-2017.md) (grounded-in) Transformer: The paper shows softmax inside attention, where it turns the comparison of a query with all keys into weights. Connections that are not allowed are blocked beforehand by setting their scores to minus infinity.
- [attention](attention.md) (part-of) Attention: In standard attention, softmax turns scores for the allowed entries into positive weights that add up to one. Attention uses those weights to combine the information from the entries.
- [normalization](normalization.md) (contrasts-with) Normalisation: Both rescale a list of numbers, but for different ends. Softmax turns scores into positive weights that add up to one; the normalisation layers of a network bring numbers to a common scale so that the next calculation receives them steadily.

## Open questions (declared gaps — not grounded in the two `sources:`)
- **The closed-form definition of softmax.** Neither source page writes out the explicit formula $`\sigma(z)_i = e^{z_i}/\sum_j e^{z_j}`$; both treat softmax as a standard known function. A formal boxed definition is therefore not grounded by these two pages.
- **Temperature, log-softmax, and numerical-stability tricks** (e.g. subtracting the max before exponentiating) are standard in practice but are not discussed on either source page — not grounded here.
- **The softmax–cross-entropy pairing.** AlexNet's page states it maximises the multinomial logistic regression objective but does not, on the page, lay out the softmax + cross-entropy loss derivation; the precise loss formulation is not grounded by these sources.
- **Relation to the sigmoid / logistic function** (softmax as a multi-class generalisation of the logistic) is a common framing but is not stated on either source page.
- **Softmax usage elsewhere in the vault** (e.g. in the GAN/diffusion pages or on other pages about Transformer models) is not grounded by *these two* pages.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-23 — page created at `status: draft` (`/auto-run` item 3). Resolves the [softmax](softmax.md) forward-reference from contrastive-learning, cross-attention. Source-grounded in vaswani2017attention, krizhevsky2012imagenet; verbatim blockquotes omitted (paraphrase + wikilink). Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run audit log.
- 2026-06-25 — promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path (`paper-audit` v0.7.0, ADR 0010). Source-grounding gate **passed** (grounding-id `0c684ebfccbd`) + Gate-3 teaching/coherence **passed** (gate3-id `e8d04ef35a64`); cross-model **inherited as `provenance-chain`** from the cited `ai-verified` source pages (no genuine GPT pass — honest-labeling). Audited by the Phase-3 ultracode Workflow `wf_4b5448e6-98e`. Report: `_meta/audit-reports/2026-06-25-softmax-nonsource-audit.md`.

</details>

