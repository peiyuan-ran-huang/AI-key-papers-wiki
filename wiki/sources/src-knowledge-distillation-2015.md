---
title: "Distilling the Knowledge in a Neural Network"
type: source
tags: [CV, ASR, distillation, model-compression, soft-targets, ensembles]
created: 2026-11-28
last_updated: 2026-11-28
status: draft
sources: [hinton2015distilling]
citation_key: hinton2015distilling
arxiv_id: "1503.02531"
year: 2015
category: cv
architecture_family: other
paradigm: supervised
venue: arXiv preprint, v1
key_innovation: "Train a student on the teacher's class probabilities using the same elevated softmax temperature during transfer."
lineage: [bucila2006compression]
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Distilling the Knowledge in a Neural Network (2015)

## TL;DR

Hinton, Vinyals and Dean train a single model to match a stronger model's class probabilities. An elevated softmax temperature makes the relative probabilities of less likely classes matter more during training. In the speech experiment, one distilled acoustic model recovers most of a ten-model ensemble's frame-accuracy gain and matches its reported word error rate at the printed precision (Sections 1–4.1, Table 1).

## 🎓 For the newcomer

- **Intuition.** A digit label tells the student which class is correct. A teacher's probabilities also tell it which other digits this particular image resembles. The student practices reproducing that distribution during training and predicts on its own after deployment (Sections 1–2).
- **Prerequisites.** [Softmax](../concepts/softmax.md) converts scores into probabilities. [Dropout](../concepts/dropout.md) is how the authors regularized their large MNIST teacher.
- **Analogy.** Imagine fitting a short clinical risk score to the probabilities for several diagnoses from a panel of risk models. Those probabilities carry more of the panel's ranking than a single diagnosis code does. This analogy describes the transfer of predictions, without assuming that the probabilities are calibrated or that they identify causal effects.
- **Why it mattered.** The method gives a way to spend the compute needed for an ensemble during training and deploy one network. It also shows how to blend the teacher's predictions with the observed labels when those labels are available (Sections 2 and 4.1).

## Background

The paper separates learning from substantial data and compute from serving predictions within a deployment budget. Sections 1–2 credit Bucilă, Caruana and Niculescu-Mizil's model compression [1] with transferring an ensemble's learned function into a smaller network. Hinton et al. discuss squared-error logit matching as the motivating comparison and study how probability matching changes with temperature.

The source is the nine-page arXiv v1 preprint dated 9 March 2015. Section and page locators refer to the supplied PDF. The arXiv record lists this version's full text and TeX source. No separate scholarly supplement was identified on the arXiv or Google Research records.

## Method

**Soft targets (Sections 1–2, pp. 2–3).** For student logit $`z_i`$ in class $`i`$, compute $`q_i=\exp(z_i/T)\big/\sum_j\exp(z_j/T)`$ (Eq. 1). The teacher generates soft targets $`p_i`$ with an elevated $`T`$ and the student uses that same $`T`$ when matching them. The deployed student uses $`T=1`$. The transfer inputs can come from the original training set or a separate set, including unlabeled inputs. For an ensemble, Section 1 describes arithmetic or geometric averaging of the predictive distributions.

**Training objective (Section 2, p. 3).** The soft-target loss is cross-entropy between the teacher's probabilities and the student's probabilities at the shared elevated $`T`$. Where true labels are available, the paper adds a weighted hard-label cross-entropy from the same student logits at $`T=1`$. It multiplies the soft contribution by $`T^2`$ when combining the two to keep their relative gradient contributions roughly stable as $`T`$ varies.

**Relation to matching logits (Section 2.1, p. 3).** The soft-target gradient is $`\partial C/\partial z_i=(q_i-p_i)/T`$ (Eq. 2). For temperature high relative to the logit magnitudes (Eq. 3), and with the teacher logits $`v_i`$ and student logits $`z_i`$ each centered within the transfer example, $`\partial C/\partial z_i\approx (z_i-v_i)/(NT^2)`$ (Eq. 4), where $`N`$ is the number of classes. Squared-error matching of those centered logits follows in this limit. The paper notes that lower temperatures put less weight on matching logits far below the mean.

**Separately trained specialists (Sections 5.1–5.5 and 7, pp. 5–8).** JFT contains 100 million labeled images with 15,000 labels in the paper's account. The procedure in Section 5.3 clusters the columns of the covariance matrix of generalist predictions with online K-means. Each specialist starts from the generalist's weights. Half of its training examples come from its class subset and half are sampled from the rest. Classes outside its subset share a dustbin class. The authors describe increasing the dustbin logit by the log of the oversampling ratio to correct the biased sampling. The generalist's top $`n`$ classes determine the active specialists by class overlap ($`n=1`$ in the experiments). For an image, the system fits a full distribution $`q`$ by minimizing $`\mathrm{KL}(p^g,q)+\sum_{m\in A_k}\mathrm{KL}(p^m,q)`$ (Eq. 5). Each specialist term compares distributions after summing the appropriate masses in $`q`$ into that specialist's dustbin. The authors parameterize $`q`$ with a $`T=1`$ softmax and optimize its logits by gradient descent for each image (p. 7). Section 7 summarizes subset definition in terms of a confusion matrix, while Section 5.3 explicitly describes how the reported grouping was obtained.

## Results

**MNIST (Section 3, pp. 3–4).** The teacher used all 60,000 training cases, two hidden layers of 1200 rectified linear units, dropout, weight constraints and image jitter of up to two pixels in any direction. The teacher made **67 test errors**. The unregularized two-layer model with 800 units per layer made **146**, and its counterpart trained to additionally match soft targets at $`T=20`$ made **74**. The transfer set lacked translated images. For a student with 300 or more units in each layer, temperatures above 8 gave similar results. For 30 units per layer, the reported better range was 2.5 to 4.

With all digit-3 examples removed from the transfer set, the student made **206 test errors**, including **133** among **1010** test threes. The authors increased the 3 bias by **3.5** to optimize performance on that test set and obtained **109** errors, with **14** on threes and **98.6%** of threes correct. With only 7s and 8s in the transfer set, the reported **47.3%** test error fell to **13.2%** after reducing their biases by **7.6** to optimize test performance. The adjusted numbers describe test-tuned demonstrations.

**Speech recognition (Section 4, pp. 4–5).** The acoustic model had 8 hidden layers with 2560 rectified linear units each, 14,000 HMM state labels and about 85M parameters. About 2000 hours of English speech yielded about 700M training examples. Ten models used the same architecture and training procedure, with different random initializations. The authors tried $`T`$ values of 1, 2, 5 and 10, printed **2** in bold as the best value used for Table 1, and used a relative hard-target cross-entropy weight of 0.5.

| System (Table 1, p. 5) | Test frame accuracy | WER |
|---|---:|---:|
| Baseline | 58.9% | 10.9% |
| 10xEnsemble | 61.1% | 10.7% |
| Distilled Single model | 60.8% | 10.7% |

The authors report that the distilled model transfers **more than 80%** of the ensemble's frame-accuracy gain. Section 4 calls the baseline WER a development-set result. Section 4.1 refers to WER on a **23K-word test set**. The table gives its values without separate WER split labels, so the split descriptions are retained as printed.

**JFT specialists (Sections 5.3–5.5, pp. 6–7).** The ensemble includes the generalist and **61** specialists, each covering **300** classes plus its dustbin. Table 2 illustrates the covariance-derived clusters with examples of celebrations, bridges and car models. For Table 3, the caption identifies the JFT development set, while the column headers and discussion use test terminology. Conditional accuracy restricts both examples and predictions to specialist classes. The text reports a **4.4%** relative top-1 improvement overall. Table 4 describes the JFT test set and bins examples by how many specialists cover their correct class.

| System (Table 3, p. 7) | Conditional test accuracy | Test accuracy |
|---|---:|---:|
| Baseline | 43.1% | 25.0% |
| + 61 Specialist models | 45.9% | 26.1% |

| Specialists covering the correct class (Table 4, p. 7) | Test examples | Change in top-1 correct | Relative accuracy change |
|---|---:|---:|---:|
| 0 | 350037 | 0 | 0.0% |
| 1 | 141993 | +1421 | +3.4% |
| 2 | 67161 | +1572 | +7.4% |
| 3 | 38801 | +1124 | +8.8% |
| 4 | 26298 | +835 | +10.5% |
| 5 | 16474 | +561 | +11.1% |
| 6 | 10682 | +362 | +11.3% |
| 7 | 7376 | +232 | +12.8% |
| 8 | 4703 | +182 | +13.6% |
| 9 | 4706 | +208 | +16.6% |
| 10 or more | 9082 | +324 | +14.1% |

**Data restriction (Section 6, Table 5, pp. 7–8).** The 3% runs used about 20M examples. The hard-target run used early stopping, while the soft-target run converged to **57.0%** test frame accuracy without it. The teacher supplying those soft targets was trained on the full training set.

| System & training set (Table 5, p. 8) | Train frame accuracy | Test frame accuracy |
|---|---:|---:|
| Baseline (100% of training set) | 63.4% | 58.9% |
| Baseline (3% of training set) | 67.3% | 44.5% |
| Soft Targets (3% of training set) | 65.4% | 57.0% |

## Figures


## Key innovation

The paper treats the teacher's distribution on each transfer example as additional supervision. Adjusting temperature changes which class distinctions the student is encouraged to preserve. The hard-label objective allows it to learn from observed labels at the same time (Sections 1–2.1).

## Lineage

- bucila2006compression (builds-on) — *Model Compression* (Bucilă, Caruana and Niculescu-Mizil, 2006), the work [1] the authors explicitly credit for the compression strategy they develop further (Abstract and Section 1). [Author-hosted paper](https://www.cs.cornell.edu/~caruana/compression.kdd06.pdf)

## Connections

- **Uses** [Softmax](../concepts/softmax.md) for the temperature-dependent output distribution (Eq. 1).
- **Uses** [Dropout](../concepts/dropout.md) in the MNIST teacher (Section 3).
- **Related architecture.** Section 5.1 cites [AlexNet](src-alexnet-2012.md) as reference [7] when describing the JFT generalist as a deep CNN.
- **Compare with** [Sparsely gated mixture of experts](src-moe-2017.md) for learned routing. Hinton et al. compare their specialists with an earlier mixture model [6] in Section 7.

## Common confusions

- **Hard labels and soft targets.** A hard label selects one class. A soft target is the teacher's full distribution and can give positive probability to multiple classes (Sections 1–2).
- **Temperature and logit matching.** The approximation to squared-error logit matching requires high temperature and teacher and student logits each centered within the transfer case (Section 2.1). See [Softmax](../concepts/softmax.md) for the role of class scores.
- **Ensemble size and student size.** In the speech experiment, the student has the same size as one ensemble member. Deploying one network replaces averaging predictions from ten networks (Sections 4.1 and 8).
- **Ensembling specialists and distilling them.** Tables 3–4 evaluate inference with specialists. Section 8 states that distilling the specialists' knowledge into the generalist had yet to be demonstrated.

## Glossary terms

- **Transfer set** — inputs on which a student learns to match the teacher, with labels optional.
- **Soft targets** — teacher probabilities over classes for a transfer input.
- **Temperature** — positive softmax divisor $`T`$. A higher $`T`$ softens probabilities.
- **Dustbin class** — pooled output for all classes outside a specialist's subset.
- **Frame accuracy** — correct acoustic-state classification by frame. **Word error rate (WER)** evaluates the decoded transcript instead.

## Quotes

> “a learned mapping from input vectors to output vectors” (Section 1, pp. 1–2).

> “the same high temperature is used when training the distilled model” (Section 2, p. 3).

## Open Questions

- Do full-output specialists regularized by generalist soft targets overfit less than the dustbin models? Section 6.1 describes this as ongoing work.
- Can the generalist recover the specialist ensemble's JFT gains after distillation? Section 8 leaves this open.
- How well would the missing-class MNIST results hold if the bias adjustment were chosen on a separate validation split? Section 3 reports test-set tuning.

