---
title: "Exploring Simple Siamese Representation Learning"
type: source
tags: [SSL, CV, CNN, self-supervised, representation-learning]
created: 2026-11-27
last_updated: 2026-11-27
status: draft
sources: [chen2021simsiam]
citation_key: chen2021simsiam
doi: "10.1109/CVPR46437.2021.01549"
year: 2021
venue: "CVPR 2021"
category: vit-ssl
architecture_family: cnn
paradigm: self-supervised
task: image-classification
key_innovation: "A shared encoder learns from two augmented views using a predictor and stop-gradient targets, with no negative pairs or momentum encoder."
lineage: []
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Exploring Simple Siamese Representation Learning (2021)

## TL;DR

SimSiam trains an image encoder to predict the representation of a second augmented view of the same image. In the authors' controlled comparison, stopping the gradient through the target prevented the encoder from mapping every image to the same vector, even with shared weights and no momentum encoder or negative pairs.

## 🎓 For the newcomer

- **Intuition.** Take two altered copies of a photo and turn each into a vector using the same network. Use one vector as the target and train a small prediction network to match it from the other copy. During that comparison, hold the target fixed for the update. Swap the roles for a second comparison. If the encoder learns to output the same vector for every photo, the copies match perfectly, but the vectors tell you nothing about which photo they came from. This is representation collapse.
- **Prerequisites.** [self-supervised-learning](../concepts/self-supervised-learning.md) explains how the existing data supplies the training target. [data-augmentation](../concepts/data-augmentation.md) explains how to generate two views. [contrastive-learning](../concepts/contrastive-learning.md) explains the role of negative pairs in related methods.
- **Analogy.** Think of a repeat-measurement agreement study. Scoring a prediction from one assay reading against a reference reading requires keeping that reference fixed while you score the prediction. Assigning everyone the same reading would give perfect agreement while erasing between-person variation. This is an analogy for a single matching update. SimSiam generates its own targets from transformed images and recomputes them as the encoder changes.
- **Why it mattered.** The experiment isolated a training rule that had been used alongside other design choices. It showed that a simple shared encoder could produce useful visual features in the tested setting without relying on negatives, a very large pre-training batch, or a momentum encoder (§§1, 4, 6).

## Background

Xinlei Chen and Kaiming He at Facebook AI Research studied Siamese networks for visual representation learning (CVF open-access CVPR 2021 paper, pp. 15750–15758, and separate CVF supplement, §§A–D). A Siamese design applies an encoder to two inputs with shared or related weights. A positive pair is formed by transforming the same image twice. Matching the two representations alone admits a constant-output solution. The paper compares three ways prior work addressed this problem. SimCLR contrasts views of different images, SwAV uses balanced online clustering, and BYOL matches positive views with a momentum encoder (§§1–2).

## Method

**Forward pass and gradient.** From image $`x`$, draw random views $`x_1`$ and $`x_2`$. With the shared encoder $`f`$ and predictor $`h`$, compute $`z_i=f(x_i)`$ and $`p_i=h(z_i)`$. The encoder includes a backbone and a projection multilayer perceptron (MLP). For the examples in the two directions, the paper defines negative cosine similarity (Eq. 1) and implements the symmetrized loss with stop-gradient (Eq. 4):

```math
\mathcal{D}(p_1,z_2)=-\frac{p_1}{\lVert p_1\rVert_2}\cdot\frac{z_2}{\lVert z_2\rVert_2}.
```

```math
\mathcal{L}=\frac{1}{2}\mathcal{D}(p_1,\operatorname{stopgrad}(z_2))+
\frac{1}{2}\mathcal{D}(p_2,\operatorname{stopgrad}(z_1)).
```

The loss is averaged across images and can reach a minimum of $`-1`$. Holding $`z_2`$ constant in the first term cuts that term's gradient through the $`x_2`$ branch, which still receives a gradient through $`p_2`$ in the second term. The encoder weights are shared and updated together with $`h`$ (Algorithm 1, §3).

**ImageNet training.** The default backbone is ResNet-50. The 3-layer projector has 2048-dimensional hidden layers and batch normalization (BN) on every fully connected layer, including the output, which has no ReLU. The 2-layer predictor uses a hidden layer of dimension 512 with BN and an output of dimension 2048 with neither BN nor ReLU. The default pre-training batch is 512. Stochastic gradient descent (SGD) uses base learning rate 0.05 scaled by batch size divided by 256, cosine decay, weight decay 0.0001, momentum 0.9, and BN synchronized across devices. Weight decay includes BN scales and biases. Random resized cropping, flipping, color jitter, grayscale and Gaussian blur supply the input views (§3, Supplement §A).

**Evaluation.** Pre-training uses the 1000-class ImageNet training images without their class labels. Linear evaluation fits a supervised classifier on frozen ResNet global-average-pooling features and evaluates it on a center $`224\times224`$ validation crop. The primary linear-classifier recipe uses LARS, base learning rate 0.02 with cosine decay for 90 epochs, batch size 4096, momentum 0.9 and weight decay 0. The large batch is part of this linear-classifier recipe. Transfer evaluation instead fine-tunes the detector or segmentation model end to end (§§3, 6.1, Supplement §A).

**Authors' hypothesis.** Section 5 introduces an EM-like alternating formulation with network parameters $`\theta`$ and a separate target $`\eta_x`$ for each image. With fixed targets, a network update can use SGD. With fixed network parameters, minimizing squared error over augmentations assigns $`\eta_x`$ the mean representation across augmentations (Eqs. 5–9). Replacing that expectation with one sampled view and taking one SGD step yields the proposed connection to SimSiam (Eqs. 10–11). The predictor might help approximate the missing average. Section 5.3 leaves the reason that the training avoids collapse as an empirical question.

## Results

**Collapse and predictor ablations.** At 100 epochs, toggling only stop-gradient gave ImageNet linear accuracy **67.7±0.1%** with it (mean±SD, 5 trials) and **0.1%** without it (Fig. 2). In the latter run the loss approached $`-1`$ and the normalized output's per-channel standard deviation approached zero. A chance-level score alone cannot diagnose collapse (§4.1 and note 5). Table 1 separates removing the predictor (0.1%, collapse), fixing it at random initialization (1.5%, failure to converge), and learning it at a constant rate (68.1% versus the cosine-decay baseline of 67.7%). The encoder learning-rate schedule is the same across Table 1.

**Other ablations.** At 100 epochs, pre-training batches of 64, 128, 256, 512 and 4096 give 66.1%, 67.3%, 68.1%, 68.1% and 64.0%, respectively (Table 2). Removing all BN layers *in the MLP heads* gives 34.6% without collapse. Hidden-only BN gives 67.4%, the default gives 68.1%, and adding BN to the predictor output makes training unstable (Table 3, §4.4). Replacing cosine similarity with cross-entropy gives 63.2% versus 68.1% without collapsing. The asymmetric loss gives 64.8%, or 67.3% with two sampled pairs per image, versus 68.1% for the symmetric version (§§4.5–4.6).

**ImageNet comparison.** Linear classification accuracy (%) with ResNet-50 and two $`224\times224`$ pre-training views. The comparator rows are the SimSiam authors' reproductions, and + marks the improved recipes documented in Supplement §C (Table 4, p. 15756).

| Method | Pre-training batch | 100 epochs | 200 epochs | 400 epochs | 800 epochs |
|---|---:|---:|---:|---:|---:|
| SimCLR (repro.+) | 4096 | 66.5 | 68.3 | 69.8 | 70.4 |
| MoCo v2 (repro.+) | 256 | 67.4 | 69.9 | 71.0 | 72.2 |
| BYOL (repro.) | 4096 | 66.5 | 70.6 | 73.2 | 74.3 |
| SwAV (repro.+) | 4096 | 66.5 | 69.1 | 70.7 | 71.8 |
| SimSiam | 256 | 68.1 | 70.0 | 70.8 | 71.3 |

SimSiam has the highest entry at 100 epochs in this table, while BYOL has the highest entry at 800 epochs. The reproduction changes include 3-layer instead of 2-layer projection heads for SimCLR and SwAV, and a symmetrized loss for MoCo v2. Supplement Table C.1 distinguishes original results from reproduced results.

**Downstream transfer.** Selected AP columns from Table 5 (p. 15756). The self-supervised rows use 200-epoch ImageNet pre-training. The VOC detection results use Faster R-CNN and average 5 trials. COCO detection and instance segmentation use Mask R-CNN with the $`1\times`$ schedule. The SimSiam optimal row uses a pre-training recipe with learning rate 0.5 and weight decay 1e-5. The authors also search the fine-tuning learning rate for each method.

| Pre-training | VOC 07 detection AP | VOC 07+12 detection AP | COCO detection AP | COCO mask AP |
|---|---:|---:|---:|---:|
| ImageNet supervised | 42.4 | 53.5 | 38.2 | 33.3 |
| MoCo v2 (repro.+) | 48.5 | 57.0 | 39.2 | 34.3 |
| SimSiam, base | 47.0 | 56.4 | 37.9 | 33.2 |
| SimSiam, optimal | 48.5 | 57.0 | 39.2 | 34.4 |

**Hypothesis experiments and supplement.** In §5.2, the 1-step setting is SimSiam and gives 68.1%. Holding cached targets fixed for 10 or 100 SGD steps, or for one epoch, gives 68.7%, 68.9% and 67.0%, respectively. A separate variant keeps a moving average of per-image targets with coefficient 0.8 and reaches 55.0% without a predictor. Supplement §B reports 65.3%, 67.2%, 67.5% and 68.1% for output dimensions 256, 512, 1024 and 2048, with the predictor hidden width always one quarter of the output width. In the 800-epoch CIFAR-10 comparison using the CIFAR ResNet-18 variant, the linear evaluation values are 91.8% for SimSiam and 91.1% for SimCLR (Supplement §D, Fig. D.1).

## Figures

[figure-extract-deferred] Descriptions use the printed captions. Benchmark values cited above use the printed tables, including the table panels in Figs. 2 and D.1.

- **Fig. 1 (p. 15750).** Shows a shared encoder, a predictor on the prediction side and stop-gradient on the target side.
- **Fig. 2 (p. 15752).** Compares training loss, normalized-output dispersion, kNN validation accuracy and final linear evaluation with and without stop-gradient.
- **Fig. 3 (p. 15757).** Compares the Siamese designs of SimCLR, BYOL, SwAV and SimSiam, with dashed lines showing gradient flow.
- **Fig. D.1 (Supplement §D).** Presents the CIFAR-10 kNN monitoring curve and linear evaluation with ResNet-18.

Source: Chen and He (2021), *Exploring Simple Siamese Representation Learning*, Figs. 1–3 and Supplement Fig. D.1.

## Key innovation

Use asymmetry in the backward pass while sharing the encoder in the forward pass. The predictor supplies the trainable side of each comparison and the target is held fixed for that term. The controlled ablation shows that, with the architecture held fixed, changing the gradient path changes whether the reported training run collapses (§§3, 4.1).

## Lineage

The paper situates SimSiam alongside [BYOL](src-byol-2020.md), [SimCLR](src-simclr-2020.md) and SwAV by describing the removal of a core component from each comparison (§§1, 6.2). The comparisons describe the design relationships. Section 3 explicitly follows BYOL for the symmetric loss, which Section 4.6 tests as an optional recipe component. It also uses the BYOL-style prediction head and the SimCLR-style projection head as components. These specific uses and comparisons leave the per-work idea-source field empty. The paper proposes testing other optimizers for the target subproblem as future work (§6.2).

## Connections

- [self-supervised-learning](../concepts/self-supervised-learning.md) (example-of) — the target is generated from another view of the input image.
- [src-byol-2020](src-byol-2020.md) (contrasts-with) — both train a predictor on positive views. BYOL updates a target encoder by moving average, while SimSiam uses the same encoder weights on both sides.
- [src-simclr-2020](src-simclr-2020.md) (contrasts-with) — both use two augmented views. SimCLR also uses negative views.
- [src-moco-2019](src-moco-2019.md) (contrasts-with) — the MoCo framework uses a queue of negatives and a momentum key encoder.
- [src-resnet-2015](src-resnet-2015.md) (uses) — the default experiments use a ResNet-50 backbone.

## Common confusions

- **Stop-gradient and a frozen encoder.** Stop-gradient freezes the target vector for one derivative. A shared encoder is still trained through the prediction path. Linear evaluation freezes the resulting encoder while fitting a separate supervised classifier.
- **SGD momentum and a momentum encoder.** Here SGD momentum affects parameter updates. A momentum encoder holds a separate set of weights updated by averaging. SimSiam uses SGD momentum in its training recipe.
- **Low loss and useful features.** The collapsed run reaches the loss minimum because its representations match for every view. Output dispersion and evaluation on held-out images address different aspects of representation quality.
- **A successful ablation and a universal guarantee.** Figure 2 isolates stop-gradient with the authors' settings. The alternating formulation in §5 describes a candidate optimization problem and leaves collapse avoidance open.

## Glossary terms

- **Siamese network** — two branches applying a shared or related mapping to paired inputs.
- **Stop-gradient** — an identity operation in the forward pass that blocks the gradient through its argument.
- **Projection head** — the MLP inside $`f`$ that maps backbone features to the space used for the pre-training comparison.
- **Prediction head** — the MLP $`h`$ that maps one projected view toward the other view's target.
- **Representation collapse** — outputs converge to the same vector across input examples.
- **Linear evaluation** — supervised training of a linear classifier on frozen representations.

## Quotes

- “the stop-gradient operation is critical” — §2, CVF p. 15751.
- “It does not explain why collapsing is prevented.” — §5.3, CVF p. 15756.

## Open Questions

- What properties of the optimizer, initialization and input transformations determine whether the fixed-target update avoids collapse (§5.3)?
- Can a different optimizer for the $`\eta`$ subproblem give useful smoother targets while preserving the simple shared-encoder setup (§6.2)?
- In a health-imaging transfer study, which paired transformations would preserve the clinical feature of interest? This is an application question prompted by the method. The paper reports natural-image experiments.

