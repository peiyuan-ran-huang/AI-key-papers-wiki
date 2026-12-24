---
title: "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture"
type: source
tags: [I-JEPA, JEPA, ViT, CV, SSL, masked-image-modeling, pretraining]
created: 2026-11-28
last_updated: 2026-12-24
status: cross-verified
sources: [assran2023ijepa]
citation_key: assran2023ijepa
doi: "10.1109/CVPR52729.2023.01499"
year: 2023
category: vit-ssl
architecture_family: transformer
paradigm: self-supervised
task: visual representation learning
venue: "CVPR 2023"
key_innovation: "Predict learned patch representations for multiple large target blocks from a single spatially distributed context, using a moving-average target encoder."
lineage: [he2021mae, lecun2022path]
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest ae261aad + Claude FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all six chunks CLEAN, report _meta/audit-reports/2026-12-17-0507-src-ijepa-2023.md
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (2023)

## TL;DR

I-JEPA learns visual features by showing an encoder part of an image and asking a predictor to estimate the learned features of several hidden regions. It needs no hand-crafted view augmentations during pretraining. The masking recipe pairs relatively large target blocks with a context spread across the image. The reported frozen-feature results include image classification, object counting, and depth prediction.

## 🎓 For the newcomer

- **Intuition.** Suppose part of a photo is hidden. There are many ways to fill in the exact pixels, yet the visible regions can give clues about which object or object part belongs there. I-JEPA learns what clues to retain by predicting feature vectors for the hidden regions at given locations.
- **Prerequisites.** [Self-supervised learning](../concepts/self-supervised-learning.md) supplies the training signal from the image itself. A [Vision Transformer](src-vit-2020.md) encodes images as sequences of patches. [View augmentation](../concepts/data-augmentation.md) supplies a different kind of training signal in methods that align multiple transformed views.
- **Analogy.** In an epidemiologic dataset, imagine withholding one domain from each participant's record and training a model to predict a learned summary of that domain from the fields still visible. The summary can keep shared structure while omitting individual measurements. This is an analogy for the training objective. It makes no claim about missing-data mechanisms or causal effects.
- **Why it mattered.** The experiments showed that one image can supply the context and targets for learning representations that transfer to both classification and spatial tasks. The pixel-prediction ablation shows how changing the pretraining target affects a later linear probe in the compared runs (§9).

## Background

**Edition.** Assran et al., CVPR 2023, pp. 15619–15629. This page follows the CVF open-access accepted paper and the separate six-page CVF supplement (§§A–E). [CVF proceedings](https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html) · [IEEE publication](https://ieeexplore.ieee.org/abstract/document/10205476)

The paper distinguishes three families (§§1–2 and Fig. 2). Joint-embedding architectures learn similar embeddings for compatible inputs and dissimilar embeddings for incompatible ones, typically by aligning hand-crafted transformations of one image. Generative architectures reconstruct an input signal. A joint-embedding predictive architecture predicts the embedding of a compatible target, conditional on information such as its position. The paper names representation collapse as the main challenge of joint-embedding architectures and as a concern for the predictive kind too. Collapse means that the encoder gives a constant output whatever the input (§2).

[MAE](src-mae-2021.md) shows its encoder only the visible patches and reconstructs the pixels of the masked ones. The paper calls its own pair of encoder and predictor “reminiscent of” MAE, with one key difference: I-JEPA predicts in representation space (§3). The paper identifies data2vec and Context Autoencoders as its closest comparators and discusses DINO, MSN, and iBOT as methods based on joint-embedding architectures that rely on hand-crafted view augmentations (§4). I-JEPA uses a single masked context and learned targets drawn from the same image.

## Method

1. **Targets.** Feed the whole image $`y`$, split into $`N`$ non-overlapping patches, to the target encoder $`f_{\bar\theta}`$ and obtain patch representations $`s_y`$. Select the outputs indexed by each target mask $`B_i`$ to get $`s_y(i)=\{s_{y_j}\}_{j\in B_i}`$. The default is $`M=4`$ possibly overlapping target blocks, scale $`(0.15,0.2)`$, and aspect ratio $`(0.75,1.5)`$ (main §3, Fig. 4, and supplement Table 8). Supplement §A.1 prints the lower scale bound as “015”. The main text and Table 8 agree on $`0.15`$.
2. **Context.** Sample one block of unit aspect ratio with scale $`(0.85,1.0)`$ independently of the target blocks. Remove any region that overlaps a target. The context encoder $`f_\theta`$ processes only the surviving patches indexed by $`B_x`$ to produce $`s_x=\{s_{x_j}\}_{j\in B_x}`$ (§3, Fig. 4).
3. **Predictor.** Apply $`g_\phi`$ once per target block to $`s_x`$ and the target-position mask tokens $`\{m_j\}_{j\in B_i}`$. Each token combines a shared learned vector with a positional embedding. The predictor outputs estimates $`\hat s_y(i)`$ at the requested patch positions (§3).
4. **Loss and updates.** The displayed equation in §3 averages the block losses, each a sum of squared distances over the target patches.

```math
\frac{1}{M}\sum_{i=1}^{M}D(\hat{s}_y(i),s_y(i)) =\frac{1}{M}\sum_{i=1}^{M}\sum_{j\in B_i} \lVert\hat{s}_{y_j}-s_{y_j}\rVert_2^2.
```

Gradient optimization trains $`\theta`$ and $`\phi`$. The target weights $`\bar\theta`$ start at $`\theta`$ and are updated by an exponential moving average of $`\theta`$. The momentum increases linearly from $`0.996`$ to $`1.0`$ (supplement §A.1). Two statements in the paper bear on why the two encoders are kept different. The authors “leverage an asymmetric architecture between the x- and y-encoders to avoid representation collapse” (§2). They also say that a moving-average target encoder has proven essential for training joint-embedding architectures with Vision Transformers, and that they find the same for I-JEPA (§3). Supplement §B lists a momentum encoder among the architectural constraints that joint-embedding methods use to avoid collapse.

5. **Implementation and readouts.** The two encoders are standard ViTs. The default predictor has width 384 and the same number of attention heads as the context encoder. Its depth is 6 for ViT-B/16, 12 for ViT-L/16, ViT-H/16 and ViT-H/14, and 16 for ViT-G/16. AdamW uses a default batch size of 2048, a 15-epoch ramp from $`10^{-4}`$ to $`10^{-3}`$, cosine decay to $`10^{-6}`$, and weight decay that rises from 0.04 to 0.4 (§A.1). Global evaluation features come from average-pooled target-encoder patch outputs. The model is pretrained without a class token. For the transfer probes, §A.2 selects between the last layer and the concatenation of the last 4 layers, each average-pooled for I-JEPA, and tests a linear head with or without preceding batch normalization.

## Results

**ImageNet classification.** Table 1 uses a frozen encoder and a linear classifier trained with the full ImageNet-1K training set. Table 2 uses 1% of labels and reports fine-tuning or linear probing, whichever works best for each method. The ViT-H/16 marked 448 uses $`448\times448`$ pretraining images. The other I-JEPA models are trained at $`224\times224`$ (§5), so the step from ViT-H/14 to this model also changes the input resolution. The paper's tables separate methods without view augmentations (here data2vec, MAE, CAE and I-JEPA) from methods that use extra ones (here DINO, iBOT and MSN). Top-1 is accuracy in percent. The epochs below are pretraining epochs.

| Source and protocol | Method | Encoder | Epochs | Top-1 |
| --- | --- | --- | ---: | ---: |
| Table 1, full-label linear probe | MAE | ViT-H/14 | 1600 | 77.2 |
| Table 1, full-label linear probe | CAE | ViT-L/16 | 1600 | 78.1 |
| Table 1, full-label linear probe | I-JEPA | ViT-L/16 | 600 | 77.5 |
| Table 1, full-label linear probe | I-JEPA | ViT-H/14 | 300 | 79.3 |
| Table 1, full-label linear probe | I-JEPA | ViT-H/16 at 448 | 300 | 81.1 |
| Table 1, full-label linear probe | iBOT | ViT-L/16 | 250 | 81.0 |
| Table 2, 1% labels | data2vec | ViT-L/16 | 1600 | 73.3 |
| Table 2, 1% labels | MAE | ViT-H/14 | 1600 | 71.5 |
| Table 2, 1% labels | I-JEPA | ViT-L/16 | 600 | 69.4 |
| Table 2, 1% labels | I-JEPA | ViT-H/14 | 300 | 73.3 |
| Table 2, 1% labels | I-JEPA | ViT-H/16 at 448 | 300 | 77.3 |
| Table 2, 1% labels | MSN | ViT-B/4 | 300 | 75.7 |

Supplement §A.2 specifies a 50-epoch LARS protocol for the full-label I-JEPA linear probe and a 50-epoch AdamW protocol for I-JEPA ViT-L/H fine-tuning with 1% labels. The latter uses RandAugment. Supplement §D and Table 15 separately report full-dataset fine-tuning. I-JEPA ViT-H/16 at 448 scores 87.1 top-1 after 300 pretraining epochs. MAE ViT-H/14 at 448 scores 87.8 after 1600 pretraining epochs.

**Frozen-feature transfer.** Main Tables 3–4 list the following probe results. For Clevr/Count and Clevr/Dist, supplement §A.2 uses center crop and horizontal flipping to preserve the visible scene for counting and distance estimation.

| Method | Encoder | CIFAR100 | Places205 | iNat18 | Clevr/Count | Clevr/Dist |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| data2vec | ViT-L/16 | 81.6 | 54.6 | 28.1 | 85.3 | 71.3 |
| MAE | ViT-H/14 | 77.3 | 55.0 | 32.9 | 90.5 | 72.4 |
| I-JEPA | ViT-H/14 | 87.5 | 58.4 | 47.6 | 86.7 | 72.4 |
| DINO | ViT-B/8 | 84.9 | 57.9 | 55.9 | 86.6 | 53.4 |
| iBOT | ViT-L/16 | 88.3 | 60.4 | 57.3 | 85.7 | 62.8 |

The tested I-JEPA model scores above DINO on CIFAR100 and Places205, below DINO on iNat18, and below iBOT on all three classification probes. For the local tasks I-JEPA is above DINO and iBOT on both probes, with MAE ahead on counting and tied on distance.

**Compute and scaling.** The abstract reports that I-JEPA ViT-H/14 trains in under 72 hours on 16 A100 GPUs. The introduction reports less than 1200 GPU hours for the ViT-H/14 configuration. Section 7 reports about 7% slower iterations than MAE, owing to target encoding, and roughly $`5\times`$ fewer iterations to converge in the reported comparison. Main Table 5 gives separate transfer results for ImageNet-1K (IN1k) and ImageNet-22K (IN22k) pretraining:

| Pretraining set | Encoder | CIFAR100 | Place205 | INat18 | Clevr/Count | Clevr/Dist |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| IN1k | ViT-H/14 | 87.5 | 58.4 | 47.6 | 86.7 | 72.4 |
| IN22k | ViT-H/14 | 89.5 | 57.8 | 50.5 | 88.6 | 75.0 |
| IN22k | ViT-G/16 | 89.5 | 59.1 | 55.3 | 86.7 | 73.0 |

For ViT-H/14, the Table 5 caption specifies 300 IN1k epochs versus the equivalent of 900 IN1K epochs on IN22k. Place205 decreases in the larger-data comparison. On IN22k, ViT-G/16 improves Place205 and INat18 but scores below ViT-H/14 on both Clevr probes. Section 7 notes that ViT-G/16 uses larger input patches, which can be detrimental for the local prediction tasks. The caption's final sentence gives a 600-equivalent-epoch schedule for **ViT-H/16**, which is absent from the table's architecture column. That sentence supplies no unambiguous schedule for the **ViT-G/16** row.

**Masking and target ablations.** Main Table 6 freezes a ViT-B/16 after 300 pretraining epochs and fits a linear probe using 1% of ImageNet-1K labels.

| Mask | Target frequency | Average context ratio | Top-1 |
| --- | ---: | ---: | ---: |
| multi-block | 4 | 0.25 | 54.2 |
| rasterized | 3 | 0.25 | 15.5 |
| block | 1 | 0.4 | 20.2 |
| random | 1 | 0.4 | 17.6 |

Main Table 7 reports 66.9 top-1 for ViT-L/16 predicting target-encoder outputs after 500 pretraining epochs and 40.7 for ViT-L/16 predicting pixels after 800 epochs. Both are 1%-label linear probes. The two runs have different training budgets.

Supplement §C and Tables 8–10 use the same 1%-label linear protocol with a ViT-B/16 pretrained for 300 epochs. Scores below follow each table's row order.

- **Table 8, target scale.** $`(0.075,0.2)`$, $`(0.1,0.2)`$, $`(0.125,0.2)`$, $`(0.15,0.2)`$, $`(0.2,0.25)`$, and $`(0.2,0.3)`$ yield 19.2, 39.2, 42.4, 54.2, 38.9, and 33.6. There are 4 targets throughout, and context scale is $`(0.85,1.0)`$.
- **Table 9, context scale.** $`(0.40,1.0)`$, $`(0.65,1.0)`$, $`(0.75,1.0)`$, and $`(0.85,1.0)`$ yield 31.2, 47.1, 49.3, and 54.2, with 4 targets at scale $`(0.15,0.2)`$.
- **Table 10, target count.** 1, 2, 3, and 4 blocks yield 9.0, 22.0, 48.5, and 54.2 at target scale $`(0.15,0.2)`$ and context scale $`(0.85,1.0)`$.

**Supplementary design checks.**

- **Table 11, target masking location.** ViT-H/16, 300 epochs, 1%-label linear probe: masking the encoder output scores 67.3 and masking its input scores 56.1. The input-masked variant runs the target encoder separately for each target region.
- **Table 12, predictor depth.** ViT-L/16, 500 epochs, 1%-label linear probe: 6 layers score 64.0 and 12 layers score 66.9.
- **Table 13, weight decay.** ViT-L/16, 600 epochs: weight decay increasing from 0.04 to 0.4 gives 69.4 on ImageNet-1% fine-tuning and 77.8 on full-label linear evaluation. Fixed weight decay 0.05 gives 70.7 and 76.4, respectively. The main Table 1 reports 77.5 for the 600-epoch ViT-L/16 linear evaluation. The numbers are kept with their original tables.
- **Table 14, predictor width.** ViT-L/16, 600 epochs, fine-tuned with 1% labels: widths 384 and 1024 score 70.7 and 68.4, respectively. The default ViT-L/16 scores 69.4 with 1% labels in main Table 2 and in Table 13, so the 70.7 here differs from it. The paper does not explain the difference. The accompanying paragraph prints 386 channels for the narrow predictor, while the table, caption, and §A.1 specify 384.

## Figures

[figure-extract-deferred] Raster copies deferred. Descriptions are based on the figure captions and accompanying source text.

- **Fig. 1:** Full-label ImageNet linear-evaluation performance versus pretraining GPU hours. The caption links the reported efficiency to prediction in representation space.
- **Fig. 2:** Three ways to define self-supervised objectives. The panels show embedding agreement, reconstruction of the signal, and conditional prediction of its embedding.
- **Fig. 3:** I-JEPA's context encoder, position-conditioned predictor, and moving-average target encoder, with one context and multiple targets.
- **Fig. 4:** Examples of sampling target blocks, then removing their overlap from the sampled context.
- **Fig. 5:** ImageNet-1K 1% semi-supervised results versus pretraining GPU hours across I-JEPA, MAE, data2vec, and iBOT. The point for I-JEPA ViT-H/14 lies visibly further right here than in Fig. 1, and the paper does not explain the difference.
- **Fig. 6:** Samples produced by decoding a frozen predictor's output for a specified target region. The caption takes what the samples share as information in the prediction and what varies as information missing from it. The authors read the predictor as capturing positional uncertainty and object parts in the correct pose, and as discarding precise low-level details and background.
- **Supplement Figs. 7–8:** Samples decoded from average-pooled target-encoder features of I-JEPA (ViT-H/14, Fig. 7) and MSN (ViT-L/7, Fig. 8). The authors read the I-JEPA encoder as capturing objects and their poses while discarding low-level details and background. They report higher variability for MSN, in object pose, object scale and number of instances, in contrast to I-JEPA. These are qualitative readings of two different encoders.

Source: Assran et al. (2023), *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*, Figs. 1–6 (CVPR open-access accepted paper) and Figs. 7–8 (CVF supplement). The supplementary decoder is an RCDM generative diffusion model trained for 300,000 iterations to visualize the representations after pretraining (§8 and supplement §E).

## Key innovation

I-JEPA adapts joint-embedding prediction to images with position-conditioned predictions for several blocks from a single context. The target encoder sees the full image, and the target patch features are selected from its output. The context encoder sees only the remaining visible patches. Tables 6–12 show how the learned features in this setup depend on the target space, the masking geometry, and the predictor.

## Lineage

**Grew out of**

- [MAE](src-mae-2021.md) (`he2021mae`; idea). For: Image-based Joint-Embedding Predictive Architecture (I-JEPA), a non-generative approach for self-supervised learning from images. Kept: an encoder that sees only the visible patches of an image, and a light second network that fills in the hidden places. Changed: the hidden places are filled in as learned representations instead of pixels, so that the method is not generative. “Our encoder/predictor architec- ... ture is reminiscent of the generative masked autoencoders ... (MAE) \[35\] method. However, one key difference is that ... the I-JEPA method is non-generative and the predictions are ... made in representation space.” (PDF p. 3)
- LeCun, 2022, A path towards autonomous machine intelligence (`lecun2022path`; method; no page here). For: Image-based Joint-Embedding Predictive Architecture (I-JEPA). Kept: the joint-embedding predictive architecture: predicting the embedding of one signal from a compatible signal with a predictor conditioned on an additional variable, the loss being taken in embedding space. Changed: made concrete for images: the compatible signals are blocks of one image, chosen by masking, and the predictor is conditioned on the positions of the target blocks. “To that end, we introduce a joint-embedding predictive architecture \[47\] for images (I-JEPA).” (PDF p. 2)

**Line of research**

- Target encoder whose weights are a moving average of the context encoder's weights: reported as essential for joint-embedding training of Vision Transformers (DINO, Chen 2021 'An empirical study of training self-supervised vision transformers', iBOT); the update rule is credited in the appendix to six works (MSN, DINO, MoCo v2, BYOL, MoCo and one more).

**Source not named**

- Multi-block masking strategy: presented as proposed here; the paper names no source.

## Connections

- [src-mae-2021](src-mae-2021.md) (builds-on) MAE: Like MAE, I-JEPA shows its encoder only the visible patches of an image and lets a second network fill in the hidden places. The key difference: MAE fills in pixels, whereas I-JEPA predicts learned representations of them.
- [src-byol-2020](src-byol-2020.md) (uses) BYOL: I-JEPA credits BYOL, among other works, for giving its two encoders an unequal design, which keeps them from producing the same output for every image. BYOL is also a baseline in the test with few labelled images.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: I-JEPA builds its three networks from transformer layers. It credits their self-attention step, which relates the parts of an input to each other, to the Transformer paper.
- [src-vit-2020](src-vit-2020.md) (uses) ViT: All three networks of I-JEPA are Vision Transformers: the two encoders that turn image blocks into representations have the standard design, and the predictor is a narrower, lighter version of it.
- [src-dino-2021](src-dino-2021.md) (compares-with) DINO: I-JEPA is tested against DINO, which learns from several altered views of each image. I-JEPA learns from a single view without those alterations.
- [src-simclr-2020](src-simclr-2020.md) (compares-with) SimCLR: SimCLR v2 is a baseline that learns from extra, altered views of each image. I-JEPA learns without generating those extra views.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (applies) Self-supervised learning: I-JEPA is a method of self-supervised learning for images: the training signal comes from the image itself, because the model has to predict representations of several blocks of an image from one other block of the same image.
- [src-biomedical-world-models-2026](src-biomedical-world-models-2026.md) (later-work) World models for biomedicine: A later review that describes this work.
- [src-platonic-representation-jepa-2026](src-platonic-representation-jepa-2026.md) (later-work) Platonic Representation Hypothesis with JEPAs: A later paper that takes something from this work into its own.

## Common confusions

- **Joint-embedding, generative and joint-embedding predictive architectures.** In this paper DINO, MSN and iBOT belong to the joint-embedding family, which makes the embeddings of several views agree. MAE is generative and reconstructs the pixels of hidden patches. I-JEPA predicts the embeddings of hidden blocks from a visible block and their positions, so its target lies in representation space. The page on [src-platonic-representation-jepa-2026](src-platonic-representation-jepa-2026.md) uses “JEPA” in a wider sense that also covers methods aligning two views directly.
- **Predicting embeddings vs [contrastive learning](../concepts/contrastive-learning.md).** Supplement §B calls I-JEPA non-contrastive. Its loss is the squared distance between predicted and target embeddings, with no term that pushes apart the embeddings of other images or patches.
- **Masking the target-encoder input vs output.** The default gives the entire image to the target encoder and uses only the outputs at target locations. The context branch receives the context after overlap removal. Supplement Table 11 studies changing where target masking occurs.
- **Avoiding view augmentations vs avoiding all image transformations.** The paper's claim covers the extra hand-crafted views used in pretraining. The I-JEPA training task still uses masking. The transfer and fine-tuning recipes specify their own augmentations ([data-augmentation](../concepts/data-augmentation.md) and supplement §§A.2 and D).
- **Non-generative pretraining vs generative visualization.** The I-JEPA predictor estimates feature vectors. A separate diffusion model learns to decode the already-trained model's outputs for the figures (§8; supplement §E).
- **The two 1% protocols.** The main benchmark (Table 2) permits fine-tuning or linear probing. The studies of masking, prediction target and predictor depth (main Tables 6–7 and supplement Tables 8–12) use frozen-feature linear evaluation. The weight-decay and width studies report 1%-label fine-tuning.

## Glossary terms

- **Joint-embedding architecture (JEA)** — a model trained so that compatible inputs get similar embeddings and incompatible inputs dissimilar ones.
- **Joint-embedding predictive architecture (JEPA)** — a model that predicts the embedding of one signal from the embedding of a compatible one, given a conditioning variable such as position.
- **Representation collapse** — the failure in which an encoder gives a constant output regardless of the input.
- **Context block** — the sampled input region after dropping target-overlapping patches.
- **Target block** — a sampled image region whose embeddings are to be predicted. The targets are the target-encoder outputs at its patches.
- **Exponential moving average** — the update that mixes the preceding target-encoder weights with the current learned context-encoder weights.
- **Linear probe** — a fitted linear readout on frozen learned features.

## Quotes

“Our proposed I-JEPA provides an instantiation of this architecture in the context of images using masking” (main §2, p. 15621).

“predict the representations of various target blocks” (main §3, p. 15621).

## Open Questions

- How much of the transfer change in Table 5 is attributable to dataset composition, training exposure, and patch size under matched conditions?
- Which target sizes and context policies would transfer to image domains with smaller objects or different spatial structure?
- How much of the structure shown by RCDM sampling generalizes to quantitative localization tasks with controlled decoders?
