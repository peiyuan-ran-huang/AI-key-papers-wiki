---
title: "Distilling the Knowledge in a Neural Network"
type: source
tags: [CV, ASR, knowledge-distillation, model-compression, soft-targets, ensembles]
created: 2026-11-28
last_updated: 2026-12-28
status: cross-verified
sources: [hinton2015distilling]
citation_key: hinton2015distilling
arxiv_id: "1503.02531"
year: 2015
category: cv
architecture_family: other
paradigm: supervised
task: image-classification; speech-recognition
venue: NIPS 2014 Deep Learning Workshop; arXiv preprint, v1
key_innovation: "Train a student on the teacher's class probabilities using the same elevated softmax temperature during transfer."
lineage: [bucilua2006compression]
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Distilling the Knowledge in a Neural Network (2015)

## TL;DR

Hinton, Vinyals and Dean train a single model to match a stronger model's class probabilities, a transfer they call “distillation”. An elevated softmax temperature makes the relative probabilities of less likely classes matter more during training. In the speech experiment, one distilled acoustic model recovers most of a ten-model ensemble's frame-accuracy gain and matches its reported word error rate at the printed precision (Sections 1–4.1, Table 1).

## 🎓 For the newcomer

- **Intuition.** A digit label tells the student which class is correct. A teacher's probabilities also tell it which other digits this particular image resembles. The student practices reproducing that distribution during training and predicts on its own after deployment (Sections 1–2). This page says teacher and student, the common names today. The paper calls the first the cumbersome model and the second the small or distilled model.
- **Prerequisites.** [Softmax](../concepts/softmax.md) converts scores into probabilities. [Dropout](../concepts/dropout.md), together with weight constraints, regularized the authors' large MNIST teacher, whose input images were also jittered (Section 3).
- **Analogy.** Imagine fitting a short clinical risk score to the probabilities for several diagnoses from a panel of risk models. Those probabilities carry more of the panel's ranking than a single diagnosis code does. This analogy describes the transfer of predictions, without assuming that the probabilities are calibrated or that they identify causal effects.
- **Why it mattered.** The method gives a way to spend the compute needed for an ensemble during training and deploy one network. It also shows how to blend the teacher's predictions with the observed labels when those labels are available (Sections 2 and 4.1).

## Background

The paper separates learning from substantial data and compute from serving predictions within a deployment budget. The Abstract and Section 1 credit Bucilă, Caruana and Niculescu-Mizil's model compression [1] with transferring an ensemble's learned function into a smaller network. In that earlier work the small model is trained to reproduce the large model's logits, the inputs to its final softmax, by minimizing the squared difference between the two sets (Section 1). Hinton et al. instead raise the softmax temperature and match the resulting probabilities. They show that logit matching is a special case of this approach (Sections 1 and 2.1).

The source is the nine-page arXiv v1 preprint dated 9 March 2015. Section and page locators refer to the supplied PDF. The arXiv record lists this version's full text and TeX source, and its comment reads “NIPS 2014 Deep Learning Workshop”. Google Research lists the paper under the NIPS Deep Learning and Representation Learning Workshop (2015). No separate scholarly supplement was identified on the arXiv or Google Research records.

## Method

**Soft targets (Sections 1–2, pp. 2–3).** For student logit $`z_i`$ in class $`i`$, compute $`q_i=\exp(z_i/T)\big/\sum_j\exp(z_j/T)`$ (Eq. 1). The teacher generates soft targets $`p_i`$ with an elevated $`T`$ and the student uses that same $`T`$ when matching them. The deployed student uses $`T=1`$. The transfer inputs can come from the original training set or a separate set, including unlabeled inputs. For an ensemble, Section 1 describes arithmetic or geometric averaging of the predictive distributions.

**Training objective (Section 2, p. 3).** The soft-target loss is cross-entropy between the teacher's probabilities and the student's probabilities at the shared elevated $`T`$. Where true labels are available, the paper adds a weighted hard-label cross-entropy from the same student logits at $`T=1`$. The authors found that the best results generally came from a considerably lower weight on this hard-label term. The paper multiplies the soft contribution by $`T^2`$ when combining the two to keep their relative gradient contributions roughly stable as $`T`$ varies.

**Relation to matching logits (Section 2.1, p. 3).** The soft-target gradient is $`\partial C/\partial z_i=(q_i-p_i)/T`$ (Eq. 2). For temperature high relative to the logit magnitudes (Eq. 3), and with the teacher logits $`v_i`$ and student logits $`z_i`$ each centered within the transfer example, $`\partial C/\partial z_i\approx (z_i-v_i)/(NT^2)`$ (Eq. 4), where $`N`$ is the number of classes. Squared-error matching of those centered logits follows in this limit. The paper notes that lower temperatures put less weight on matching logits far below the mean.

**Separately trained specialists (Sections 5.1–5.5 and 7, pp. 5–8).** JFT contains 100 million labeled images with 15,000 labels in the paper's account. The procedure in Section 5.3 clusters the columns of the covariance matrix of generalist predictions with online K-means. Each specialist starts from the generalist's weights. Half of its training examples come from its class subset and half are sampled from the rest. Classes outside its subset share a dustbin class. The authors describe increasing the dustbin logit by the log of the oversampling ratio to correct the biased sampling. The generalist's top $`n`$ classes determine the active specialists by class overlap ($`n=1`$ in the experiments). For an image, the system fits a full distribution $`q`$ by minimizing $`\mathrm{KL}(p^g,q)+\sum_{m\in A_k}\mathrm{KL}(p^m,q)`$ (Eq. 5). Each specialist term compares distributions after summing the appropriate masses in $`q`$ into that specialist's dustbin. The authors parameterize $`q`$ with a $`T=1`$ softmax and optimize its logits by gradient descent for each image (p. 7). Section 7 summarizes subset definition in terms of a confusion matrix, while Section 5.3 explicitly describes how the reported grouping was obtained. The authors name overfitting as the main problem with specialists of this kind (Section 5). Section 6.1 adds that making a specialist a lot smaller does not solve it, because the helpful transfer from modeling the other classes would be lost.

## Results

**MNIST (Section 3, pp. 3–4).** The teacher used all 60,000 training cases, two hidden layers of 1200 rectified linear units, dropout, weight constraints and image jitter of up to two pixels in any direction. The teacher made **67 test errors**. The unregularized two-layer model with 800 units per layer made **146**, and its counterpart trained to additionally match soft targets at $`T=20`$ made **74**. The transfer set lacked translated images. For a student with 300 or more units in each layer, temperatures above 8 gave similar results. For 30 units per layer, the reported better range was 2.5 to 4.

With all digit-3 examples removed from the transfer set, the student made **206 test errors**, including **133** among **1010** test threes. The authors increased the 3 bias by **3.5** to optimize performance on that test set and obtained **109** errors, with **14** on threes and **98.6%** of threes correct. With only 7s and 8s in the transfer set, the reported **47.3%** test error fell to **13.2%** after reducing their biases by **7.6** to optimize test performance. The adjusted numbers describe test-tuned demonstrations.

**Speech recognition (Section 4, pp. 4–5).** The acoustic model had 8 hidden layers with 2560 rectified linear units each, 14,000 HMM state labels and about 85M parameters. About 2000 hours of English speech yielded about 700M training examples. Ten models used the same architecture and training procedure, with different random initializations. The authors tried $`T`$ values of 1, 2, 5 and 10, printed **2** in bold as the best value used for Table 1, and used a relative hard-target cross-entropy weight of 0.5.

| System (Table 1, p. 5) | Test frame accuracy | WER |
|---|---:|---:|
| Baseline | 58.9% | 10.9% |
| 10xEnsemble | 61.1% | 10.7% |
| Distilled Single model | 60.8% | 10.7% |

The authors report that the distilled model transfers **more than 80%** of the ensemble's frame-accuracy gain. Section 4 gives the baseline frame accuracy of 58.9% and the baseline WER of 10.9% as development-set results, while Tables 1 and 5 head the same frame accuracy as test accuracy. Section 4.1 refers to WER on a **23K-word test set**, and Table 1 prints no split label for WER, so the split descriptions are retained as printed. Section 4.1 also says that the ensemble improves WER less than frame accuracy, because the training objective differs from WER, and that the distilled model keeps this WER improvement.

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

**Data restriction (Section 6, Table 5, pp. 7–8).** This experiment returns to the speech data and the baseline acoustic model of Section 4. The 3% runs used about 20M examples. The hard-target run used early stopping, while the soft-target run converged to **57.0%** test frame accuracy without it. The teacher supplying those soft targets was trained on the full training set.

| System & training set (Table 5, p. 8) | Train frame accuracy | Test frame accuracy |
|---|---:|---:|
| Baseline (100% of training set) | 63.4% | 58.9% |
| Baseline (3% of training set) | 67.3% | 44.5% |
| Soft Targets (3% of training set) | 65.4% | 57.0% |

## Figures

The paper has no numbered figures.

## Key innovation

Distillation, as the paper names its method, treats the teacher's distribution on each transfer example as additional supervision. Adjusting temperature changes which class distinctions the student is encouraged to preserve. The hard-label objective allows it to learn from observed labels at the same time (Sections 1–2.1).

## Lineage

**Grew out of**

- Bucila, 2006, Model compression (`bucilua2006compression`; method; no page here). For: distillation (raising the temperature of the softmax to get soft targets). Kept: Training a small model to reproduce the outputs of a large model or an ensemble on a transfer set. Changed: Instead of matching the logits with a squared difference, the softmax of both models is run at a raised temperature and the small model matches the soft probabilities. “Caruana and his collaborators \[1\] have shown that it is possible to compress the knowledge in an ensemble into a single model which is much easier to deploy and we develop this approach further using a different compression technique.” (PDF p. 1)

**Source not named**

- Ensemble of a generalist and specialists: no source; only a resemblance to mixtures of experts is stated.

**Led to**

- [DeiT](src-deit-2020.md) (method)
- [DINO](src-dino-2021.md) (method)
- [DINOv2](src-dinov2-2023.md) (method)
- [Gemma 2](src-gemma-2-2024.md) (method)
- [DeepSeek-R1](src-deepseek-r1-2025.md) (method)

## Connections

- [src-moe-2017](src-moe-2017.md) (contrasts-with) Mixture-of-experts layer: The distillation paper trains its specialists independently on groups of categories set in advance. In the mixture-of-experts layer, a selector is trained alongside the experts and chooses which ones handle each input.
- [mixture-of-experts](../concepts/mixture-of-experts.md) (contrasts-with) Mixture of experts: The paper sets its group of specialist models apart from a mixture of experts. The specialists can be trained in parallel, whereas in a mixture of experts the training data of each expert depend on all the others.
- [softmax](../concepts/softmax.md) (applies) Softmax: Distillation works through the softmax, the output step that turns a network's scores into class probabilities. A higher temperature in it makes these probabilities softer, and the small model is trained to match them.
- [src-alexnet-2012](src-alexnet-2012.md) (cites) AlexNet: The network on which the paper tries its specialist models is a deep convolutional network for which it cites AlexNet. The specialists start from this network after it has been trained.
- [dropout](../concepts/dropout.md) (related) Dropout: The paper uses dropout when training the large network and describes it as a way of training many models that share weights.
- [src-deepseek-r1-2025](src-deepseek-r1-2025.md) (led-to) DeepSeek-R1: A later paper whose core contribution grew out of this one.
- [src-deit-2020](src-deit-2020.md) (led-to) DeiT: A later paper whose core contribution grew out of this one.
- [src-dino-2021](src-dino-2021.md) (led-to) DINO: A later paper whose core contribution grew out of this one.
- [src-dinov2-2023](src-dinov2-2023.md) (led-to) DINOv2: A later paper whose core contribution grew out of this one.
- [src-gemma-2-2024](src-gemma-2-2024.md) (led-to) Gemma 2: A later paper whose core contribution grew out of this one.
- [src-bge-m3-2024](src-bge-m3-2024.md) (later-work) BGE-M3: A later paper that takes something from this work into its own.
- [src-biomni-2026](src-biomni-2026.md) (later-work) Biomni: A later paper that takes something from this work into its own.
- [src-blip-2022](src-blip-2022.md) (later-work) BLIP: A later paper that sets itself beside this work.
- [src-computable-patient-journeys-2026](src-computable-patient-journeys-2026.md) (later-work) Computable patient journeys: A later paper that takes something from this work into its own.
- [src-e5-2022](src-e5-2022.md) (later-work) E5: A later paper that takes something from this work into its own.
- [src-mobilenet-2017](src-mobilenet-2017.md) (later-work) MobileNets: A later paper that takes something from this work into its own.
- [src-open-medical-vlm-2026](src-open-medical-vlm-2026.md) (later-work) MedGemma: A later paper that takes something from this work into its own.

## Common confusions

- **Hard labels and soft targets.** A hard label selects one class. A soft target is the teacher's full distribution and can give positive probability to multiple classes (Sections 1–2).
- **Temperature and logit matching.** The approximation to squared-error logit matching requires high temperature and teacher and student logits each centered within the transfer case (Section 2.1). See [Softmax](../concepts/softmax.md) for the role of class scores.
- **Ensemble size and student size.** In the speech experiment, the student has the same size as one ensemble member. Deploying one network replaces averaging predictions from ten networks (Sections 4.1 and 8).
- **Ensembling specialists and distilling them.** Tables 3–4 evaluate inference with specialists. Section 8 states that distilling the specialists' knowledge into the generalist had yet to be demonstrated.
- **Specialist ensembles and mixtures of experts.** In a mixture of experts, a gating network learns which expert should handle each example while the experts themselves are learning. The paper says that this makes training hard to parallelize. Its own specialists get their class subsets first and are then trained independently, so they can be trained rapidly and in parallel, and the generalist's predictions decide which of them run (Abstract and Section 7). [Sparsely gated mixture of experts](src-moe-2017.md) is a later example of learned gating.
- **Distillation here and self-distillation.** The teacher in this paper is trained before the student learns from it. [DINO](src-dino-2021.md), a later method, has no teacher trained beforehand and builds one from past versions of the student during training.

## Glossary terms

- **Distillation** — the paper's name for transferring knowledge from a large model, or an ensemble, to a small model by training the small one on the large one's soft targets at the same raised temperature.
- **Teacher and student** — common names, used on this page, for the paper's cumbersome model and its small or distilled model.
- **Logit** — the score computed for each class before the final softmax turns the scores into probabilities.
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
