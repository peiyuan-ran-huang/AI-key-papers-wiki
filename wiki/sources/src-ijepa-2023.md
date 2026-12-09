---
title: "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture"
type: source
tags: [I-JEPA, JEPA, ViT, CV, SSL, masked-image-modeling, pretraining]
created: 2026-11-28
last_updated: 2026-11-28
status: draft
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
lineage: [lecun2022path]
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (2023)

## TL;DR

I-JEPA learns visual features by showing an encoder part of an image and asking a predictor to estimate the learned features of several hidden regions. The masking recipe pairs relatively large target blocks with a context spread across the image. The reported frozen-feature results include image classification, object counting, and depth prediction.

## 🎓 For the newcomer

- **Intuition.** Suppose part of a photo is hidden. There are many ways to fill in the exact pixels, yet the visible regions can give clues about which object or object part belongs there. I-JEPA learns what clues to retain by predicting feature vectors for the hidden regions at given locations.
- **Prerequisites.** [Self-supervised learning](../concepts/self-supervised-learning.md) supplies the training signal from the image itself. A [Vision Transformer](src-vit-2020.md) encodes images as sequences of patches. [View augmentation](../concepts/data-augmentation.md) supplies a different kind of training signal in methods that align multiple transformed views.
- **Analogy.** In an epidemiologic dataset, imagine withholding one domain from each participant's record and training a model to predict a learned summary of that domain from the fields still visible. The summary can keep shared structure while omitting individual measurements. This is an analogy for the training objective. It makes no claim about missing-data mechanisms or causal effects.
- **Why it mattered.** The experiments showed that one image can supply the context and targets for learning representations that transfer to both classification and spatial tasks. The pixel-prediction ablation shows how changing the pretraining target affects a later linear probe in the compared runs (§9).

## Background

**Edition.** Assran et al., CVPR 2023, pp. 15619–15629. This page follows the CVF open-access accepted paper and the separate six-page CVF supplement (§§A–E). [CVF proceedings](https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html) · [IEEE publication](https://ieeexplore.ieee.org/abstract/document/10205476)

The paper distinguishes three families (§§1–2 and Fig. 2). Joint-embedding architectures place compatible inputs close together in embedding space, often by aligning hand-crafted transformations of one image. Generative architectures reconstruct an input signal. A joint-embedding predictive architecture predicts the embedding of a compatible target, conditional on information such as its position.

[MAE](src-mae-2021.md) illustrates masked pixel reconstruction. The paper identifies data2vec and Context Autoencoders as its closest comparators and discusses DINO, MSN, and iBOT as methods using view augmentations (§4). I-JEPA uses a single masked context and learned targets drawn from the same image.

## Method

1. **Targets.** Feed the whole image $`y`$, split into $`N`$ non-overlapping patches, to the target encoder $`f_{\bar\theta}`$ and obtain patch representations $`s_y`$. Select the outputs indexed by each target mask $`B_i`$ to get $`s_y(i)=\{s_{y_j}\}_{j\in B_i}`$. The default is $`M=4`$ possibly overlapping target blocks, scale $`(0.15,0.2)`$, and aspect ratio $`(0.75,1.5)`$ (main §3, Fig. 4, and supplement Table 8). Supplement §A.1 prints the lower scale bound as “015”. The main text and Table 8 agree on $`0.15`$.
2. **Context.** Sample one block of unit aspect ratio with scale $`(0.85,1.0)`$ independently of the target blocks. Remove any region that overlaps a target. The context encoder $`f_\theta`$ processes only the surviving patches indexed by $`B_x`$ to produce $`s_x=\{s_{x_j}\}_{j\in B_x}`$ (§3, Fig. 4).
3. **Predictor.** Apply $`g_\phi`$ once per target block to $`s_x`$ and the target-position mask tokens $`\{m_j\}_{j\in B_i}`$. Each token combines a shared learned vector with a positional embedding. The predictor outputs estimates $`\hat s_y(i)`$ at the requested patch positions (§3).
4. **Loss and updates.** The displayed equation in §3 averages the block losses, each a sum of squared distances over the target patches.

```math
\frac{1}{M}\sum_{i=1}^{M}D(\hat{s}_y(i),s_y(i))
=\frac{1}{M}\sum_{i=1}^{M}\sum_{j\in B_i}
\lVert\hat{s}_{y_j}-s_{y_j}\rVert_2^2.
```

Gradient optimization trains $`\theta`$ and $`\phi`$. The target weights $`\bar\theta`$ start at $`\theta`$ and are updated by an exponential moving average of $`\theta`$. The momentum increases linearly from $`0.996`$ to $`1.0`$ (supplement §A.1).

5. **Implementation and readouts.** The two encoders are standard ViTs. The default predictor has width 384 and the same number of attention heads as the context encoder. Its depth is 6 for ViT-B/16, 12 for ViT-L/16, ViT-H/16 and ViT-H/14, and 16 for ViT-G/16. AdamW uses a default batch size of 2048, a 15-epoch ramp from $`10^{-4}`$ to $`10^{-3}`$, cosine decay to $`10^{-6}`$, and weight decay that rises from 0.04 to 0.4 (§A.1). Global evaluation features come from average-pooled target-encoder patch outputs. The model is pretrained without a class token. For the transfer probes, §A.2 selects between the last layer and the concatenation of the last 4 layers, each average-pooled for I-JEPA, and tests a linear head with or without preceding batch normalization.

## Results

**ImageNet classification.** Table 1 uses a frozen encoder and a linear classifier trained with the full ImageNet-1K training set. Table 2 uses 1% of labels and reports fine-tuning or linear probing, whichever works best for each method. The ViT-H/16 marked 448 uses $`448\times448`$ pretraining images. Top-1 is accuracy in percent. The epochs below are pretraining epochs.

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

For ViT-H/14, the Table 5 caption specifies 300 IN1k epochs versus the equivalent of 900 IN1K epochs on IN22k. Place205 decreases in the larger-data comparison. On IN22k, ViT-G/16 improves Place205 and INat18 but scores below ViT-H/14 on both Clevr probes. The caption's final sentence gives a 600-equivalent-epoch schedule for **ViT-H/16**, which is absent from the table's architecture column. That sentence supplies no unambiguous schedule for the **ViT-G/16** row.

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
- **Table 14, predictor width.** ViT-L/16, 600 epochs, fine-tuned with 1% labels: widths 384 and 1024 score 70.7 and 68.4, respectively. The accompanying paragraph prints 386 channels for the narrow predictor, while the table, caption, and §A.1 specify 384.

## Figures

[figure-extract-deferred] Raster copies deferred. Descriptions are based on the figure captions and accompanying source text.

- **Fig. 1:** Full-label ImageNet linear-evaluation performance versus pretraining GPU hours. The caption links the reported efficiency to prediction in representation space.
- **Fig. 2:** Three ways to define self-supervised objectives. The panels show embedding agreement, reconstruction of the signal, and conditional prediction of its embedding.
- **Fig. 3:** I-JEPA's context encoder, position-conditioned predictor, and moving-average target encoder, with one context and multiple targets.
- **Fig. 4:** Examples of sampling target blocks, then removing their overlap from the sampled context.
- **Fig. 5:** ImageNet-1K 1% semi-supervised results versus pretraining GPU hours across I-JEPA, MAE, data2vec, and iBOT.
- **Fig. 6:** Samples produced by decoding a frozen predictor's output for a specified target region. The caption uses features shared by the samples to illustrate what the predictor retains.
- **Supplement Figs. 7–8:** Samples decoded from average-pooled target-encoder features of I-JEPA and MSN, respectively. The paper interprets sample variability qualitatively, including differences in object pose and instance count.

Source: Assran et al. (2023), CVPR open-access accepted paper, Figs. 1–6, and CVF supplement, Figs. 7–8. The supplementary decoder is an RCDM generative diffusion model trained for 300,000 iterations to visualize the representations after pretraining (§8 and supplement §E).

## Key innovation

I-JEPA adapts joint-embedding prediction to images with position-conditioned predictions for several blocks from a single context. The target encoder sees the full image before selecting target patch features. The context encoder sees only the remaining visible patches. Tables 6–12 show how the learned features in this setup depend on the target space, the masking geometry, and the predictor.

## Lineage

**Builds on** — Yann LeCun's 2022 proposal (ref. [47], bibliographic key **lecun2022path**). Sections 1–2 cite the general JEPA design and describe I-JEPA as its image-masking instantiation. [*A Path Towards Autonomous Machine Intelligence*, v0.9.2](https://openreview.net/pdf/315d43ba26f55357a84cec9a7ed15a6610094f79.pdf)

The paper implements the encoders and predictor with ViTs (ref. [28]). Sections 2–4 use MAE, data2vec and Context Autoencoders to explain architectural similarities and compare pretraining objectives. Supplement §A.1 credits the prior moving-average and schedule practice collectively.

## Connections

- **Instantiates** [ViT](src-vit-2020.md) for both encoders and the narrower predictor.
- **Compares with** [MAE](src-mae-2021.md) for training efficiency, frozen-feature transfer, and full-ImageNet fine-tuning, and [DINO](src-dino-2021.md) for the transfer probes.
- **Related mechanism** [BYOL](src-byol-2020.md) appears among the moving-average references and the 1%-label baselines. I-JEPA conditions on target positions within an image.
- **Example of** [self-supervised learning](../concepts/self-supervised-learning.md) with supervision obtained from target-block embeddings.

## Common confusions

- **Masking the target-encoder input vs output.** The default gives the entire image to the target encoder and uses only the outputs at target locations. The context branch receives the context after overlap removal. Supplement Table 11 studies changing where target masking occurs.
- **Avoiding view augmentations vs avoiding all image transformations.** The paper's claim covers the extra hand-crafted views used in pretraining. The I-JEPA training task still uses masking. The transfer and fine-tuning recipes specify their own augmentations ([data-augmentation](../concepts/data-augmentation.md) and supplement §§A.2 and D).
- **Non-generative pretraining vs generative visualization.** The I-JEPA predictor estimates feature vectors. A separate diffusion model learns to decode the already-trained model's outputs for the figures (§8; supplement §E).
- **The two 1% protocols.** The main benchmark (Table 2) permits fine-tuning or linear probing. The masking studies (main Tables 6–7 and supplement Tables 8–12) use frozen-feature linear evaluation. The weight-decay and width studies report 1%-label fine-tuning.

## Glossary terms

- **Joint-embedding prediction** — prediction of a target embedding given a compatible input embedding and a conditioning variable.
- **Context block** — the sampled input region after dropping target-overlapping patches.
- **Target block** — the patch outputs selected from the target encoder at locations specified by one mask.
- **Exponential moving average** — the update that mixes the preceding target-encoder weights with the current learned context-encoder weights.
- **Linear probe** — a fitted linear readout on frozen learned features.

## Quotes

“Our proposed I-JEPA provides an instantiation of this architecture in the context of images using masking” (main §2, p. 15621).

“predict the representations of various target blocks” (main §3, p. 15621).

## Open Questions

- How much of the transfer change in Table 5 is attributable to dataset composition, training exposure, and patch size under matched conditions?
- Which target sizes and context policies would transfer to image domains with smaller objects or different spatial structure?
- How much of the structure shown by RCDM sampling generalizes to quantitative localization tasks with controlled decoders?

