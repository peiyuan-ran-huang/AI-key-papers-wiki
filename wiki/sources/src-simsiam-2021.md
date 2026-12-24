---
title: "Exploring Simple Siamese Representation Learning"
type: source
tags: [SSL, CV, CNN, self-supervised, representation-learning]
created: 2026-11-27
last_updated: 2026-12-24
status: cross-verified
sources: [chen2021simsiam]
citation_key: chen2021simsiam
doi: "10.1109/CVPR46437.2021.01549"
year: 2021
venue: "CVPR 2021"
category: vit-ssl
architecture_family: cnn
paradigm: self-supervised
task: image-representation-learning
key_innovation: "A shared encoder learns from two augmented views using a predictor and stop-gradient targets, with no negative pairs or momentum encoder."
lineage: [bromley1994siamese, caron2020swav, chen2020simclr, grill2020byol]
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 387da3d0 + Claude FIX-1): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all two chunks CLEAN, report _meta/audit-reports/2026-12-17-0058-src-simsiam-2021.md
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Exploring Simple Siamese Representation Learning (2021)

## TL;DR

SimSiam trains an image encoder to predict the representation of a second augmented view of the same image. In the authors' controlled comparison, stopping the gradient through the target prevented the encoder from mapping every image to the same vector, even with shared weights and no momentum encoder or negative pairs.

## 🎓 For the newcomer

- **Intuition.** Take two altered copies of a photo and turn each into a vector using the same network. Use one vector as the target and train a small prediction network to match it from the other copy. During that comparison, hold the target fixed for the update. Swap the roles for a second comparison. If the encoder learns to output the same vector for every photo, the copies match perfectly, but the vectors tell you nothing about which photo they came from. This is representation collapse.
- **Prerequisites.** [self-supervised-learning](../concepts/self-supervised-learning.md) explains how the existing data supplies the training target. [data-augmentation](../concepts/data-augmentation.md) explains how to generate two views. [contrastive-learning](../concepts/contrastive-learning.md) explains the role of negative pairs in related methods.
- **Analogy.** Think of a repeat-measurement agreement study. Scoring a prediction from one assay reading against a reference reading requires keeping that reference fixed while you score the prediction. Assigning everyone the same reading would give perfect agreement while erasing between-person variation. This is an analogy for a single matching update. SimSiam generates its own targets from transformed images and recomputes them as the encoder changes.
- **Why it mattered.** The experiment isolated a training rule that had been used alongside other design choices. It showed that a simple shared encoder could produce useful visual features in the tested setting without relying on negatives, a very large pre-training batch, or a momentum encoder (§§1, 4, 6).

## Background

Xinlei Chen and Kaiming He at Facebook AI Research studied Siamese networks for visual representation learning (CVF open-access CVPR 2021 paper, pp. 15750–15758, and separate CVF supplement, §§A–D). A Siamese design applies an encoder to two inputs with shared or related weights. A positive pair is formed by transforming the same image twice. Matching the two representations alone admits a constant-output solution. The paper compares three ways prior work addressed this problem. SimCLR contrasts views of different images, SwAV uses balanced online clustering, and BYOL matches positive views with a momentum encoder (§§1–2). On one point the paper disputes an earlier one. BYOL, it says, hypothesised that the momentum encoder is important to avoid collapse, and reported 0.3% accuracy without it. SimSiam's authors write that their "empirical study challenges the necessity of the momentum encoder for preventing collapsing" and that "the stop-gradient operation is critical" (§2). They add that a later version of the BYOL paper reports 66.9% accuracy after 300 epochs without the momentum encoder, with the predictor's learning rate raised tenfold (footnote 3).

## Method

**Forward pass and gradient.** From image $`x`$, draw random views $`x_1`$ and $`x_2`$. With the shared encoder $`f`$ and predictor $`h`$, compute $`z_i=f(x_i)`$ and $`p_i=h(z_i)`$. The encoder includes a backbone and a projection multilayer perceptron (MLP). For the examples in the two directions, the paper defines negative cosine similarity (Eq. 1) and implements the symmetrized loss with stop-gradient (Eq. 4):

```math
\mathcal{D}(p_1,z_2)=-\frac{p_1}{\lVert p_1\rVert_2}\cdot\frac{z_2}{\lVert z_2\rVert_2}.
```

```math
\mathcal{L}=\frac{1}{2}\mathcal{D}(p_1,\mathop{\mathrm{stopgrad}}\nolimits(z_2))+
\frac{1}{2}\mathcal{D}(p_2,\mathop{\mathrm{stopgrad}}\nolimits(z_1)).
```

The loss is averaged across images and can reach a minimum of $`-1`$. Holding $`z_2`$ constant in the first term cuts that term's gradient through the $`x_2`$ branch, which still receives a gradient through $`p_2`$ in the second term. The encoder weights are shared and updated together with $`h`$ (Algorithm 1, §3).

**ImageNet training.** The default backbone is ResNet-50. The 3-layer projector has 2048-dimensional hidden layers and batch normalization (BN) on every fully connected layer, including the output, which has no ReLU. The 2-layer predictor uses a hidden layer of dimension 512 with BN and an output of dimension 2048 with neither BN nor ReLU. The default pre-training batch is 512. Stochastic gradient descent (SGD) uses base learning rate 0.05 scaled by batch size divided by 256, cosine decay, weight decay 0.0001, momentum 0.9, and BN synchronized across devices. Weight decay includes BN scales and biases. Random resized cropping, flipping, color jitter, grayscale and Gaussian blur supply the input views (§3, Supplement §A).

**Evaluation.** Pre-training uses the 1000-class ImageNet training images without their class labels. Linear evaluation fits a supervised classifier on frozen ResNet global-average-pooling features and evaluates it on a center $`224\times224`$ validation crop. The primary linear-classifier recipe uses LARS, base learning rate 0.02 with cosine decay for 90 epochs, batch size 4096, momentum 0.9 and weight decay 0. The large batch is part of this linear-classifier recipe. Transfer evaluation instead fine-tunes the detector or segmentation model end to end (§§3, 6.1, Supplement §A).

**Authors' hypothesis.** Section 5 introduces an EM-like alternating formulation with network parameters $`\theta`$ and a separate target $`\eta_x`$ for each image. With fixed targets, a network update can use SGD. With fixed network parameters, minimizing squared error over augmentations assigns $`\eta_x`$ the mean representation across augmentations (Eqs. 5–9). Replacing that expectation with one sampled view and taking one SGD step yields the proposed connection to SimSiam (Eqs. 10–11). The derivation uses squared error “for the ease of analysis”, which is equivalent to cosine similarity when the vectors are $`\ell_2`$-normalized, and it leaves the predictor out. The authors add as an assumption that the predictor might help approximate the missing average. Section 5.3 says that the hypothesis “does not explain why collapsing is prevented”. It treats the non-collapsing behavior as an empirical observation and the reason for it as an open question, and suggests only briefly that the starting point of the alternating optimization may matter.

## Results

**Collapse and predictor ablations.** At 100 epochs, toggling only stop-gradient gave ImageNet linear accuracy **67.7±0.1%** with it (mean±SD, 5 trials) and **0.1%** without it (Fig. 2). In the latter run the loss approached $`-1`$ and the normalized output's per-channel standard deviation approached zero. A chance-level score alone cannot diagnose collapse (§4.1 and note 5). Table 1 separates removing the predictor (0.1%, collapse), fixing it at random initialization (1.5%, failure to converge), and learning it at a constant rate (68.1% versus the cosine-decay baseline of 67.7%). The encoder learning-rate schedule is the same across Table 1.

**Other ablations.** From §4.3 on, the authors keep the predictor's learning rate constant, so the reference value in these ablations is 68.1% and not the 67.7% of the cosine-decay baseline (§4.2). At 100 epochs, pre-training batches of 64, 128, 256, 512, 1024, 2048 and 4096 give 66.1%, 67.3%, 68.1%, 68.1%, 68.0%, 67.9% and 64.0%, respectively (Table 2). The authors call the differences between 256 and 2048 “at the level of random variations”. They attribute the lower result at 4096 to the standard SGD optimizer, which does not work well when the batch is too large (§4.3). Removing all BN layers *in the MLP heads* gives 34.6% without collapse, in a run that also uses a 10-epoch warmup. Hidden-only BN gives 67.4%, the default gives 68.1%, and adding BN to the predictor output makes training unstable (Table 3, §4.4). Replacing cosine similarity with cross-entropy gives 63.2% versus 68.1% without collapsing. The hyper-parameters were kept unchanged and “may be suboptimal for this variant”. The asymmetric loss gives 64.8%, or 67.3% with two sampled pairs per image, versus 68.1% for the symmetric version (§§4.5–4.6).

**ImageNet comparison.** Linear classification accuracy (%) with ResNet-50 and two $`224\times224`$ pre-training views. The comparator rows are the SimSiam authors' reproductions, and + marks the improved recipes documented in Supplement §C (Table 4, p. 15756).

| Method | Pre-training batch | 100 epochs | 200 epochs | 400 epochs | 800 epochs |
|---|---:|---:|---:|---:|---:|
| SimCLR (repro.+) | 4096 | 66.5 | 68.3 | 69.8 | 70.4 |
| MoCo v2 (repro.+) | 256 | 67.4 | 69.9 | 71.0 | 72.2 |
| BYOL (repro.) | 4096 | 66.5 | 70.6 | 73.2 | 74.3 |
| SwAV (repro.+) | 4096 | 66.5 | 69.1 | 70.7 | 71.8 |
| SimSiam | 256 | 68.1 | 70.0 | 70.8 | 71.3 |

SimSiam has the highest entry at 100 epochs in this table, while BYOL has the highest entry at 800 epochs. The authors note that SimSiam gains less from longer training (§6.1): at 800 epochs it is also below MoCo v2 and SwAV. The reproduction changes include 3-layer instead of 2-layer projection heads for SimCLR and SwAV, and a symmetrized loss for MoCo v2. Supplement Table C.1 distinguishes original results from reproduced results.

**Downstream transfer.** Selected rows and AP columns from Table 5 (p. 15756). The rows for training from scratch, SimCLR, BYOL and SwAV are left out here. The self-supervised rows use 200-epoch ImageNet pre-training. The VOC detection results use Faster R-CNN and average 5 trials. VOC 07 is fine-tuned on VOC 2007 trainval and VOC 07+12 on VOC 2007 trainval plus 2012 train. Both are evaluated on the VOC 2007 test set. COCO detection and instance segmentation use Mask R-CNN with the $`1\times`$ schedule, fine-tuned on COCO 2017 train and evaluated on COCO 2017 val. All these models use the C4 backbone. The SimSiam optimal row uses a pre-training recipe with learning rate 0.5 and weight decay 1e-5. The authors also search the fine-tuning learning rate for each method.

| Pre-training | VOC 07 detection AP | VOC 07+12 detection AP | COCO detection AP | COCO mask AP |
|---|---:|---:|---:|---:|
| ImageNet supervised | 42.4 | 53.5 | 38.2 | 33.3 |
| MoCo v2 (repro.+) | 48.5 | 57.0 | 39.2 | 34.3 |
| SimSiam, base | 47.0 | 56.4 | 37.9 | 33.2 |
| SimSiam, optimal | 48.5 | 57.0 | 39.2 | 34.4 |

**Hypothesis experiments and supplement.** In §5.2, the 1-step setting is SimSiam and gives 68.1%. Holding cached targets fixed for 10 or 100 SGD steps, or for one epoch, gives 68.7%, 68.9% and 67.0%, respectively. The two variants that score above SimSiam need extra pre-computation. A separate variant keeps a moving average of per-image targets with coefficient 0.8 and reaches 55.0% without a predictor. Supplement §B reports 65.3%, 67.2%, 67.5% and 68.1% for output dimensions 256, 512, 1024 and 2048, with the predictor hidden width always one quarter of the output width. In the 800-epoch CIFAR-10 comparison using the CIFAR ResNet-18 variant, the linear evaluation values are 91.8% for SimSiam and 91.1% for SimCLR (Supplement §D, Fig. D.1).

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

**Grew out of**

- Bromley, 1994, Signature verification using a "Siamese" time delay neural network (`bromley1994siamese`; method; no page here). For: SimSiam, a simple Siamese network method for unsupervised representation learning. Kept: The Siamese network: the same neural network, with shared weights, is applied to two or more inputs so that they can be compared. Changed: The two inputs are two altered views of one image, and a stop-gradient operation (one side is held fixed while the other learns) keeps the network from giving the same answer to everything. “these methods generally involve certain forms of Siamese networks \[4\]. Siamese networks are weight-sharing neural networks applied on two or more inputs.” (PDF p. 1)
- [SwAV](src-swav-2020.md) (`caron2020swav`; method). For: SimSiam, a simple Siamese network method for unsupervised representation learning. Kept: two views of one image, one encoder with directly shared weights, stop-gradient on the target branch. Changed: the online clustering (balanced assignment to prototypes) is removed; a predictor is added. “Unlike BYOL but like SimCLR and SwAV, our method directly shares the weights between the two branches, so it can also be thought of as 'SimCLR without negative pairs', and 'SwAV without online clustering” (PDF p. 1)
- [SimCLR](src-simclr-2020.md) (`chen2020simclr`; method). For: SimSiam, a simple Siamese network method for unsupervised representation learning. Kept: two views of one image, one encoder with directly shared weights, projection head. Changed: the negative pairs are removed; a predictor and a stop-gradient are added. “Unlike BYOL but like SimCLR and SwAV, our method directly shares the weights between the two branches, so it can also be thought of as 'SimCLR without negative pairs', and 'SwAV without online clustering” (PDF p. 1)
- [BYOL](src-byol-2020.md) (`grill2020byol`; method). For: SimSiam, a simple Siamese network method for unsupervised representation learning. Kept: two views of one image, a predictor that matches one branch to the other, positive pairs only, symmetrised loss. Changed: the momentum encoder is removed: both branches share their weights directly, and a stop-gradient alone prevents collapse. “our method can be thought of as 'BYOL without the momentum encoder'.” (PDF p. 1)

**Line of research**

- contrastive learning (learning from unlabelled images by comparing them) for unsupervised representation learning: eleven works cited together as background; one of them, SimCLR, is also named on its own (the paper describes SimSiam as "SimCLR without negatives", that is, without comparison with other images).

**Source not named**

- the stop-gradient operation as the means against collapse: presented as the discovery of the paper; it notes that a momentum encoder is always accompanied by one.

## Connections

- [src-byol-2020](src-byol-2020.md) (builds-on) BYOL: SimSiam keeps BYOL's extra prediction step and its matching of two views of an image in both directions. It drops BYOL's momentum encoder and instead passes both views through one and the same network.
- [src-simclr-2020](src-simclr-2020.md) (builds-on) SimCLR: The authors describe SimSiam as SimCLR without negative pairs: it keeps the directly shared weights and the projection head, no longer pushes different images apart, and adds a predictor and a stop-gradient.
- [src-swav-2020](src-swav-2020.md) (builds-on) SwAV: The authors describe SimSiam as SwAV without online clustering: like SwAV it shares weights between the two branches, but it drops the balanced sorting of images into groups that SwAV uses to avoid collapse.
- [src-batchnorm-2015](src-batchnorm-2015.md) (uses) Batch normalization: SimSiam uses batch normalization in its projection and prediction heads. It helps training when used appropriately, and the authors found no evidence that it keeps all image outputs from becoming alike.
- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (uses) Faster R-CNN: To test whether what SimSiam learned carries over to finding objects in pictures, its pre-trained network is fine-tuned inside the detector Faster R-CNN.
- [src-mask-rcnn-2020](src-mask-rcnn-2020.md) (uses) Mask R-CNN: To test whether what SimSiam learned carries over to other tasks, its pre-trained network is fine-tuned inside Mask R-CNN for finding objects and outlining them.
- [src-moco-2019](src-moco-2019.md) (uses) MoCo: SimSiam’s experiments use MoCo’s public code and compare results with MoCo v2. SimSiam trains without MoCo’s queue of examples from other images or its slowly updated second encoder.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: The image network inside SimSiam is a ResNet: the default backbone in its experiments is a ResNet-50, on which the projection and prediction heads are placed.
- [contrastive-learning](../concepts/contrastive-learning.md) (contrasts-with) Contrastive learning: Contrastive learning brings two views of the same image together and pushes different images apart (negative pairs), which keeps the outputs from all becoming alike. SimSiam uses no negative pairs and instead blocks the training signal on one side.
- [data-augmentation](../concepts/data-augmentation.md) (applies) Data augmentation: SimSiam makes its training signal from data augmentation: two random alterations of the same image are the two views whose outputs the network must match.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (applies) Self-supervised learning: SimSiam learns to represent images without labels: it is trained to make its outputs for two altered versions of the same picture agree.
- [src-barlow-twins-2021](src-barlow-twins-2021.md) (later-work) Barlow Twins: A later paper that takes something from this work into its own.
- [src-dino-2021](src-dino-2021.md) (later-work) DINO: A later paper that sets itself beside this work.
- [src-drifting-2026](src-drifting-2026.md) (later-work) Generative modeling via drifting: A later paper that takes something from this work into its own.
- [src-mae-2021](src-mae-2021.md) (later-work) MAE: A later paper that sets itself beside this work.

## Common confusions

- **Self-supervised versus contrastive.** SimSiam is self-supervised, and it is compared with contrastive methods such as [SimCLR](src-simclr-2020.md) and [MoCo](src-moco-2019.md). It is not a [contrastive](../concepts/contrastive-learning.md) method itself: its loss has no negative pairs, so nothing in it pushes different images apart. The paper calls its underlying optimization problem “different from the contrastive learning problem” (§6.2).
- **Stop-gradient and a frozen encoder.** Stop-gradient freezes the target vector for one derivative. A shared encoder is still trained through the prediction path. Linear evaluation then freezes the backbone and fits a separate supervised classifier on its pooled features, taken before the projection MLP. The paper counts that MLP as part of the encoder $`f`$, while SimCLR uses “encoder” for the part before the projection head only ([SimCLR](src-simclr-2020.md)).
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

- What properties of the optimizer and the initialization determine whether the fixed-target update avoids collapse (§5.3)? Section 5.3 does not discuss whether the input transformations also matter.
- Can a different optimizer for the $`\eta`$ subproblem give useful smoother targets while preserving the simple shared-encoder setup (§6.2)?
- In a health-imaging transfer study, which paired transformations would preserve the clinical feature of interest? This is an application question prompted by the method. The paper reports natural-image experiments.
