---
title: "A simple framework for contrastive learning of visual representations (SimCLR)"
type: source
tags: [SSL, CV, CNN, contrastive, self-supervised, data-augmentation, representation-learning]
created: 2026-06-21
last_updated: 2026-12-29
status: cross-verified
sources: [chen2020simclr]
citation_key: chen2020simclr
arxiv_id: "2002.05709"
year: 2020
category: vit-ssl
architecture_family: cnn
paradigm: contrastive
task: self-supervised-representation-learning
venue: "ICML 2020 (PMLR 119)"
key_innovation: "A simple contrastive self-supervised framework — composition of data augmentations + a learnable nonlinear projection head + a large-batch normalized temperature-scaled cross-entropy loss (NT-Xent) — that learns visual representations with no specialized architecture and no memory bank; a linear classifier on the features of a ResNet-50 (4×), four times as wide as the standard network, matches the top-1 accuracy of a supervised ResNet-50 of standard width (76.5% on ImageNet)."
lineage: [becker1992stereograms]
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# A Simple Framework for Contrastive Learning of Visual Representations (2020)

## TL;DR
SimCLR is a self-supervised method that learns image representations with **no labels** by teaching a network to recognise that two random augmentations (crops, colour distortion, blur) of the *same* image belong together, while pushing apart augmentations of *different* images. Stripping away the specialized architectures and memory banks of earlier contrastive methods, it shows that three simple ingredients — (1) the right *composition* of data augmentations, (2) a learnable *nonlinear projection head*, and (3) a large-batch *normalized temperature-scaled contrastive loss (NT-Xent)* — are enough for a linear classifier on the frozen features of a ResNet-50 (4×), a network four times as wide as the standard one and trained for 1000 epochs, to reach **76.5% ImageNet top-1**, which matches a supervised ResNet-50 of standard width, and for fine-tuning the same wide network on just **1% of labels** to reach **85.8% top-5**. At standard width the linear classifier reaches 69.3%.

## 🎓 For the newcomer

- **Intuition.** How do you learn good image features without any labels? SimCLR's answer: make the network agree with itself. Take an image, make two random distorted copies of it (crop + recolour + blur), and push their representations *together*; at the same time push them *away* from the copies of every *other* image in the same batch. With the right mix of distortions the network is pushed to rely on what is the same about an object across crops and colour shifts, and less on surface details. (Winning the game is not enough by itself: with only one kind of distortion the network can pick out the pairs almost perfectly, and yet it does not learn good features.) After training you throw away the small head used for the game and keep the backbone's features, which turn out to be excellent for downstream classification. The surprising headline is that nothing exotic is needed — a standard ResNet, strong augmentation, a two-layer head, and a big batch.

- **Prerequisites.**
  - [ResNet](src-resnet-2015.md) — the convolutional backbone SimCLR uses as its encoder `f(·)` (the framework allows any encoder; the paper uses ResNets: ResNet-50 by default, wider versions of it for the best results, and depths from 18 to 152 layers in the study of model size).
  - [contrastive-learning](../concepts/contrastive-learning.md) — the idea of learning by contrasting positive (matching) pairs against negative (non-matching) pairs.
  - [self-supervised-learning](../concepts/self-supervised-learning.md) — learning from a *pretext* task on unlabeled data, then transferring.
  - [data-augmentation](../concepts/data-augmentation.md) — random image transformations; in SimCLR they *define* the learning task, not just regularize it.
  - softmax cross-entropy and cosine similarity (the loss is a softmax over cosine similarities); [batch normalization](src-batchnorm-2015.md) (SimCLR uses a *global* variant — see Method).

- **Analogy (for an epidemiologist).** The NT-Xent loss is essentially **conditional logistic regression for a 1-to-many matched set**. Take one augmented image: the other version of the same photo plays the *case*, and the other `2(N−1)` augmented images in the batch are the *matched controls*; the model must assign the highest compatibility to the true match among the whole risk set. That has the same form as the conditional likelihood you maximize in matched case–control analysis, but it is an analogy only: there is no exposure, no outcome and no effect to estimate. Two further analogies, also not identities: (i) **choosing augmentations = choosing which nuisance variation to adjust away** — telling the model "a crop and a colour-shift of the same photo are the *same* thing" is like deciding two noisy measurements of one biomarker reflect the same underlying quantity; (ii) **a bigger batch = more negatives = more statistical power** — a larger control pool sharpens the contrast, like a bigger comparison group tightening an estimate.

- **Why it mattered.** With SimCLR (early 2020), a linear classifier on features learned without labels reached the ImageNet accuracy of a supervised ResNet-50 without a specially designed architecture, although only with a network four times as wide; at the same width it stayed behind (69.3% against 76.3%). The paper also studies *which* components matter (augmentation composition, the projection head, large-batch NT-Xent). *(The rest of this paragraph is background from outside the paper.)* Its design choices — especially the nonlinear projection head and the strong crop+colour augmentation — were adopted by later self-supervised methods: the contrastive MoCo v2 and the *negative-free* self-distillation/clustering methods BYOL, SimSiam, and SwAV. SimCLR stands for the *contrastive* branch of visual SSL; masked-image modeling ([MAE](src-mae-2021.md)) is another branch.

## Background
Learning visual representations without human supervision is a long-standing problem. The paper sorts most mainstream approaches into two families: **generative** approaches (model or generate pixels; the paper cites deep belief nets, VAEs and GANs), which are computationally expensive and may model detail unnecessary for representation learning; and **discriminative** approaches, which train on *pretext* tasks whose inputs and labels both come from the unlabeled data. Many early pretext tasks relied on hand-designed heuristics (relative patch prediction, jigsaw puzzles, colourization, rotation prediction), which can limit the generality of the learned features.

Contrastive learning in latent space — dating back to Hadsell et al. (2006), and developed through instance discrimination (Dosovitskiy et al., 2014; Wu et al., 2018), CPC (Oord et al., 2018; Hénaff et al., 2019), CMC (Tian et al., 2019), MoCo (He et al., 2019), PIRL (Misra & van der Maaten, 2019), and AMDIM/DIM (Hjelm et al., 2018; Bachman et al., 2019) — had recently shown strong promise but often required *specialized architectures* (e.g. constrained receptive fields for global-to-local prediction) or a *memory bank* of stored representations. SimCLR's stated goal is to simplify: keep neither, and instead systematically study what actually drives good contrastive representation learning. The consistency-under-transformation idea itself traces to Becker & Hinton (1992).

## Method

### The framework (four components)
SimCLR learns by **maximizing agreement between two differently-augmented views of the same example** via a contrastive loss in a latent space (Figure 2). It has four parts:

1. **A stochastic data-augmentation module** that turns any example into two correlated views $`\tilde{x}_i, \tilde{x}_j`$ (a *positive pair*). SimCLR sequentially applies three augmentations: **random crop + resize** (back to original size), **random colour distortion** (random changes of colour and, some of the time, conversion to greyscale), and **random Gaussian blur**. (Section 3 shows the crop+colour combination is the crucial one.)
2. **A base encoder** $`f(\cdot)`$ extracting representation vectors: $`h_i = f(\tilde{x}_i) = \text{ResNet}(\tilde{x}_i)`$, where $`h_i \in \mathbb{R}^d`$ is the output *after* the average-pooling layer. The framework allows any encoder; the paper uses ResNet.
3. **A small projection head** $`g(\cdot)`$ — an MLP with one hidden layer — mapping representations to the space where the loss is applied: $`z_i = g(h_i) = W^{(2)}\sigma(W^{(1)}h_i)`$ with $`\sigma`$ a ReLU. The loss is defined on the $`z`$'s, not the $`h`$'s. The paper describes this nonlinear projection head as "similar to Bachman et al. (2019)", so it does not present the head as its own invention.
4. **A contrastive loss** over a contrastive prediction task: given a set $`\{\tilde{x}_k\}`$ containing a positive pair $`\tilde{x}_i, \tilde{x}_j`$, identify $`\tilde{x}_j`$ among the others for a given $`\tilde{x}_i`$.

### The NT-Xent loss
For a minibatch of $`N`$ examples, the two augmentations give $`2N`$ points. **Negatives are not sampled explicitly**: given a positive pair, the other $`2(N-1)`$ augmented examples in the batch are treated as negatives. With cosine similarity $`\text{sim}(u,v) = u^\top v / (\lVert u\rVert\,\lVert v\rVert)`$, the loss for a positive pair $`(i,j)`$ is

```math
\ell_{i,j} = -\log \frac{\exp\!\big(\text{sim}(z_i, z_j)/\tau\big)}{\sum_{k=1}^{2N} \mathbb{1}_{[k\neq i]}\,\exp\!\big(\text{sim}(z_i, z_k)/\tau\big)}
```

where $`\mathbb{1}_{[k\neq i]} \in \{0,1\}`$ is an indicator equal to 1 **iff** $`k \neq i`$, and $`\tau`$ is a *temperature*. The final loss is averaged over **all** positive pairs in the batch — both $`(i,j)`$ and $`(j,i)`$. The authors term it **NT-Xent** (the normalized temperature-scaled cross-entropy loss); the form had appeared in prior work (Sohn, 2016; Wu et al., 2018; Oord et al., 2018). Algorithm 1 in the paper gives the full training loop and ends with "*return encoder network $`f(\cdot)`$, and throw away* $`g(\cdot)`$" — the projection head is discarded after pretraining.

### Training with large batches
To avoid a memory bank, SimCLR simply uses a large batch: $`N`$ from **256 to 8192**. At batch 8192 there are **16382** negative examples per positive pair (across both views). Because training with a large batch may be unstable with standard SGD/Momentum and linear LR scaling, they use the **LARS** optimizer for all batch sizes, on Cloud TPUs with **32 to 128 cores** (≈1.5 hours for a ResNet-50 at batch 4096 for 100 epochs on 128 TPU v3 cores).

**Global BN.** With data-parallel training, batch-norm statistics are normally aggregated per-device; since positive pairs sit on the same device, the model can exploit a *local information leakage* to cheat the prediction task without improving representations. SimCLR fixes this by aggregating BN mean/variance over **all** devices (alternatives noted: shuffling examples across devices, as in MoCo; or replacing BN with layer norm, as in CPC v2).

### Default setting
ResNet-50 encoder; a **2-layer MLP** projection head to a **128-dimensional** latent space; NT-Xent loss; **LARS** with learning rate **4.8** (= 0.3 × BatchSize/256) and weight decay $`10^{-6}`$; **batch size 4096** for **100 epochs** (the paper notes 100 epochs does *not* reach maximum performance — it is the fair, efficient setting for ablations; the state-of-the-art-comparison models in §6 are trained for **1000 epochs**); 10-epoch linear warmup; cosine decay without restarts. Default augmentation: random crop+resize (with flip), colour distortion, Gaussian blur. Pre-training is on **ImageNet ILSVRC-2012** (Russakovsky et al., 2015), apart from some extra runs on CIFAR-10 (App. B.9); evaluation uses the **linear evaluation protocol** (a linear classifier trained on the frozen encoder, test accuracy as a proxy for representation quality), plus semi-supervised fine-tuning and transfer learning.

## Results
All numbers are transcribed verbatim from the source (visually verified against the PDF render; `pdftotext` scrambles these multi-column tables).

**Headline.** Under linear evaluation, SimCLR with ResNet-50 (4×) reaches **76.5% top-1** — a **7% relative** improvement over the previous state-of-the-art (Hénaff et al., 2019), **matching a supervised ResNet-50** of standard width (24 against 375 million parameters). Fine-tuned on only **1%** of ImageNet labels it reaches **85.8% top-5** (a 10% relative improvement), **outperforming AlexNet with 100× fewer labels**.

### Linear evaluation on ImageNet (Table 6)
| Method | Architecture | Param (M) | Top-1 | Top-5 |
|---|---|---|---|---|
| *Methods using ResNet-50:* | | | | |
| Local Agg. | ResNet-50 | 24 | 60.2 | – |
| MoCo | ResNet-50 | 24 | 60.6 | – |
| PIRL | ResNet-50 | 24 | 63.6 | – |
| CPC v2 | ResNet-50 | 24 | 63.8 | 85.3 |
| **SimCLR (ours)** | ResNet-50 | 24 | **69.3** | **89.0** |
| *Methods using other architectures:* | | | | |
| Rotation | RevNet-50 (4×) | 86 | 55.4 | – |
| BigBiGAN | RevNet-50 (4×) | 86 | 61.3 | 81.9 |
| AMDIM | Custom-ResNet | 626 | 68.1 | – |
| CMC | ResNet-50 (2×) | 188 | 68.4 | 88.2 |
| MoCo | ResNet-50 (4×) | 375 | 68.6 | – |
| CPC v2 | ResNet-161 (∗) | 305 | 71.5 | 90.1 |
| **SimCLR (ours)** | ResNet-50 (2×) | 94 | 74.2 | 92.0 |
| **SimCLR (ours)** | ResNet-50 (4×) | 375 | **76.5** | **93.2** |

### Semi-supervised (fine-tuning on few labels, ImageNet top-5) (Table 7)
| Method | Architecture | 1% | 10% |
|---|---|---|---|
| Supervised baseline | ResNet-50 | 48.4 | 80.4 |
| *Label-propagation methods:* | | | |
| Pseudo-label | ResNet-50 | 51.6 | 82.4 |
| VAT+Entropy Min. | ResNet-50 | 47.0 | 83.4 |
| UDA (w. RandAug) | ResNet-50 | – | 88.5 |
| FixMatch (w. RandAug) | ResNet-50 | – | 89.1 |
| S4L (Rot+VAT+En. M.) | ResNet-50 (4×) | – | 91.2 |
| *Representation-learning only:* | | | |
| InstDisc | ResNet-50 | 39.2 | 77.4 |
| BigBiGAN | RevNet-50 (4×) | 55.2 | 78.8 |
| PIRL | ResNet-50 | 57.2 | 83.8 |
| CPC v2 | ResNet-161 (∗) | 77.9 | 91.2 |
| **SimCLR (ours)** | ResNet-50 | 75.5 | 87.8 |
| **SimCLR (ours)** | ResNet-50 (2×) | 83.0 | 91.2 |
| **SimCLR (ours)** | ResNet-50 (4×) | **85.8** | **92.6** |

(Top-1 versions of these few-label results appear in Appendix Table B.4: SimCLR ResNet-50 (4×) = **63.0%** top-1 @1%, **74.4%** @10%.)

### The four key findings (ablations)

**(1) Composition of augmentations is crucial — especially crop + colour.** Figure 5 (an augmentation-pair matrix — for this ablation each transformation is applied *asymmetrically* to one branch only, which the paper notes hurts absolute performance but should not *substantively* change the relative comparison) shows no single transformation suffices; composing two raises representation quality sharply, with **random crop + colour distortion** standing out. The paper's conjecture: most crops of one image share a similar colour distribution, so the network may "exploit this shortcut" and solve the task from colour statistics alone (Figure 6), unless colour distortion is composed in.

**(2) Contrastive learning needs *stronger* augmentation than supervised learning (Table 1, top-1, ResNet-50).** The SimCLR row is linear evaluation after 100 epochs of pretraining; the supervised models were trained for 90 epochs, and the paper notes that longer training improves them by about 0.5% under stronger augmentation. As colour-distortion strength rises, the *unsupervised* model improves while the *supervised* model flat-lines or degrades — augmentation that does not help supervised learning can still help contrastive learning considerably. "1 (+Blur)" (64.5) is the default policy; even AutoAugment does not beat simple strong crop+colour.
| | 1/8 | 1/4 | 1/2 | 1 | 1 (+Blur) | AutoAug |
|---|---|---|---|---|---|---|
| SimCLR | 59.6 | 61.0 | 62.6 | 63.2 | 64.5 | 61.1 |
| Supervised | 77.0 | 76.7 | 76.5 | 75.7 | 75.4 | 77.1 |

**(3) A nonlinear projection head helps — and you keep the layer *before* it.** Nonlinear projection beats linear (**+3%**) and beats no projection (**>10%**); and the representation $`h`$ *before* the head is **>10%** better than $`z=g(h)`$ *after* it. The conjecture: $`z`$ is trained to be invariant to augmentation, so $`g`$ can remove information that may be useful downstream, such as colour or orientation. An experiment supports the loss of information, not its use downstream: small networks trained to predict which transformation was applied (Table 3) do much better from $`h`$ than from $`g(h)`$ in three of four tests.
| Predict | Random guess | $`h`$ | $`g(h)`$ |
|---|---|---|---|
| Colour vs grayscale | 80 | 99.3 | 97.4 |
| Rotation | 25 | 67.6 | 25.6 |
| Orig. vs corrupted | 50 | 99.5 | 59.6 |
| Orig. vs Sobel-filtered | 50 | 96.6 | 56.3 |

**(4) NT-Xent (normalized embeddings + temperature) and large batches help.** NT-Xent beats margin and logistic losses even with semi-hard negative mining, that is, when those losses are computed on negatives that are close to the anchor but still farther from it than the positive (Table 4, top-1; all losses here use negatives from one of the two views only, which "slightly impairs performance"; this probably explains why NT-Xent stands at 63.9 here and at 64.5 in Table 1, though the paper does not say so); $`\ell_2`$ normalization and a well-chosen $`\tau`$ both matter (Table 5 — without normalization the contrastive task accuracy is *higher* but the representation is *worse*). And larger batch size + longer training help contrastive learning more than supervised learning, because both supply more negatives (Figure 9); with longer training the gaps between batch sizes shrink or disappear, provided that the batches are drawn anew at random.
| Loss | Margin | NT-Logi. | Margin (sh) | NT-Logi. (sh) | NT-Xent |
|---|---|---|---|---|---|
| Top-1 | 50.9 | 51.6 | 57.5 | 57.9 | 63.9 |

| $`\ell_2`$ norm? | $`\tau`$ | Entropy | Contrastive acc. | Top-1 |
|---|---|---|---|---|
| Yes | 0.05 | 1.0 | 90.5 | 59.7 |
| Yes | 0.1 | 4.5 | 87.8 | 64.4 |
| Yes | 0.5 | 8.2 | 68.2 | 60.7 |
| Yes | 1 | 8.3 | 59.1 | 58.0 |
| No | 10 | 0.5 | 91.7 | 57.2 |
| No | 100 | 0.5 | 92.1 | 57.0 |

**Bigger models help unsupervised learning *more* (Figure 7).** Depth and width both help, and the gap between supervised models and linear classifiers trained on the unsupervised ones *shrinks* as model size grows.

### Transfer learning across 12 datasets (Table 8, ResNet-50 (4×))
Transposed for readability (datasets as rows); values verbatim, without the bold type by which the paper marks the results that are not significantly worse than the best. **Metrics differ by dataset** (each follows the paper that introduced the dataset, App. B.8.1; the approach as a whole follows Kornblith et al., 2019): top-1 accuracy for Food, CIFAR-10, CIFAR-100, Birdsnap, SUN397, Cars, and DTD; mean per-class accuracy for Aircraft, Pets, Caltech-101, and Flowers; 11-point mAP for VOC2007 — so the rows are not all in the same metric. The paper's significance summary (permutation test; a result with $`p>0.05`$ against the best counts as not significantly worse): when **fine-tuned**, SimCLR **significantly outperforms** the supervised baseline on **5** datasets, the supervised baseline is superior on only **2** (Pets and Flowers), and they are **statistically tied** on the remaining **5** — i.e. on par with or better than supervised on **10 of 12** datasets. The authors caution that the test covers only the finite sample of test images, not how much results vary from one training run to the next; for VOC2007 it compares accuracy, not mAP. They also note that on Food, Cars and Aircraft fine-tuning gives only a small advantage over training from random initialization, and that on Birdsnap the two fine-tuned models and the one trained from random initialization do not differ significantly.
| Dataset | Linear: SimCLR | Linear: Supervised | Fine-tuned: SimCLR | Fine-tuned: Supervised | Fine-tuned: Random-init |
|---|---|---|---|---|---|
| Food | 76.9 | 75.2 | 89.4 | 88.7 | 88.3 |
| CIFAR-10 | 95.3 | 95.7 | 98.6 | 98.3 | 96.0 |
| CIFAR-100 | 80.2 | 81.2 | 89.0 | 88.7 | 81.9 |
| Birdsnap | 48.4 | 56.4 | 78.2 | 77.8 | 77.0 |
| SUN397 | 65.9 | 64.9 | 68.1 | 67.0 | 53.7 |
| Cars | 60.0 | 68.8 | 92.1 | 91.4 | 91.3 |
| Aircraft | 61.2 | 63.8 | 87.0 | 88.0 | 84.8 |
| VOC2007 | 84.2 | 83.8 | 86.6 | 86.5 | 69.4 |
| DTD | 78.9 | 78.7 | 77.8 | 78.8 | 64.1 |
| Pets | 89.2 | 92.3 | 92.1 | 93.2 | 82.7 |
| Caltech-101 | 93.9 | 94.1 | 94.1 | 94.2 | 72.5 |
| Flowers | 95.0 | 94.2 | 97.6 | 98.0 | 92.5 |

(Appendix B.8 reports the narrower **standard ResNet-50** transfer, Table B.5, where supervised retains a clear advantage — outperforming the self-supervised model on *all 12* datasets under linear evaluation and on *10 of 12* under fine-tuning (as printed; the values of Table B.5 give 9); the self-supervised ResNet-50 is 6.8% behind supervised on ImageNet (as printed; the paper's own 69.3% and 76.3% give 7.0) vs only 1.8% for ResNet-50 (4×), which, the authors suggest, may be why the transfer gap is smaller at larger scale.)

### Other reported details (appendix)
- **Broader augmentation** (Sobel, extra colour ops, motion blur) further raises linear eval to 70.0 / 74.4 / 76.8 for ResNet-50 (1×/2×/4×) (App. B.2). Fine-tuned on all ImageNet labels, the 4× model reaches 80.4% top-1 against 78.4% when trained from scratch; for the standard ResNet-50 the paper finds no improvement.
- **CIFAR-10 as the pretraining dataset** (so not the transfer from ImageNet of Table 8): 94.0% linear eval vs 95.1% supervised, same ResNet-50 with its first layers adapted to small images, batch size 1024, no blur (App. B.9).
- **Square-root LR scaling** helps small batches trained for fewer epochs (App. B.1); performance seems to saturate at batch 8192 while longer training keeps helping.

## Figures
All 17 figures from the paper are embedded — the 9 main-text figures (Figs 1–9) **and** all 8 appendix figures (Figs B.1–B.8); coverage is complete (no figures omitted). The descriptions below rest on the figures together with their labels and captions in the paper. Some of the stored pictures are cut at the edge: Figure 4 lacks the lower part of its second row with the labels (f) to (j); Figure B.6 lacks the numbers (50 to 70) and the label ("Linear eval") of its x-axes; Figure 1 lacks its y-axis label ("ImageNet Top-1 Accuracy (%)"), Figure 5 its x-axis label ("2nd transformation"), and in Figure 7 the x-axis label ("Number of Parameters (Millions)") is cut through; Figures B.3, B.4 and B.8 lack the captions of their panels (a) and (b); in Figures B.1 and B.2 the topmost number of the y-axis (90.0 and 72) is clipped. Figures 2, 3, 4, 6 and 7 also show a strip of the running page header, and Figures B.6 and B.7 a cut line of body text. For the complete figures see the paper. The result *tables* 1 and 3–8 are transcribed inline in **Results** above, not re-extracted as figure images; of the appendix tables only single values or a summary are given there (B.1, B.2, B.4, B.5), and B.3 and C.1 are not transcribed.

### Main figures

- **Figure 1 — ImageNet linear-probe accuracy vs model size (teaser).** ImageNet top-1 accuracy of linear classifiers trained on representations from many self-supervised methods, plotted against number of parameters (log-scaled x). SimCLR (bold red stars, joined by a dotted line) reaches 69.3% at ResNet-50 (24M), 74.2% at 2× width, and 76.5% at 4× width, each above the prior methods (MoCo, CPCv2, PIRL, CMC, AMDIM, BigBiGAN, Rotation, InstDisc, LA — blue dots; LA is Local Aggregation) of about the same size, and the 2× and 4× models above all of them; the grey cross marks a supervised ResNet-50.
  ![Figure 1 — SimCLR teaser: ImageNet top-1 vs number of parameters](../figures/src-simclr-2020/fig-01-page-1.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig 1 (p.1).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 2 — The SimCLR framework.** An input image $`x`$ is turned into two correlated views $`\tilde{x}_i,\tilde{x}_j`$ by two stochastic augmentations $`t,t'\sim\mathcal{T}`$; a base encoder $`f(\cdot)`$ maps each to a representation $`h`$; a projection head $`g(\cdot)`$ maps $`h`$ to $`z`$; training **maximizes agreement** between $`z_i`$ and $`z_j`$ via the contrastive loss. The representation kept for downstream use is $`h`$ (before the head), not $`z`$.
  ![Figure 2 — the four-component SimCLR framework diagram](../figures/src-simclr-2020/fig-02-page-2.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig 2 (p.2).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 3 — How random crops define the prediction tasks.** Two crops (dashed) of one image (solid): (a) **global-to-local** — a large crop B contains a smaller crop A, so predicting A from B is a global→local task; (b) **adjacent views** — two non-overlapping crops C and D give a neighbouring-view prediction. SimCLR's single random-crop augmentation subsumes both.
  ![Figure 3 — global/local and adjacent views from random cropping](../figures/src-simclr-2020/fig-03-page-3.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig 3 (p.3).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 4 — The studied augmentation operators.** One example image under each augmentation: (a) original, (b) crop+resize, (c) crop+resize (and flip), (d) colour distort (drop, i.e. grayscale), (e) colour distort (jitter), (f) rotate {90°,180°,270°}, (g) cutout, (h) Gaussian noise, (i) Gaussian blur, (j) Sobel filtering.
  ![Figure 4 — one image in its original form and under nine augmentations](../figures/src-simclr-2020/fig-04-page-4.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig 4 (p.4). Original image cc-by: Von.grzanka, as credited in the paper.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 5 — Augmentation-composition ablation (linear-eval top-1).** A 7×8 heatmap: rows = the first augmentation, columns = the second (the last column is the row average), each cell off the diagonal the top-1 accuracy when that *ordered pair* is applied, each cell on the diagonal the accuracy with one transformation alone (asymmetrically: both transforms act on one branch only, one after the other, while the other branch is only cropped and resized; the paper says that this hurts performance but should not substantively change the relative comparison). No single augmentation suffices; composing two raises quality sharply, and **crop + colour** stands out (the Crop×Color cells, 55.8–56.3, are the brightest off-diagonal).
  ![Figure 5 — augmentation-pair ablation matrix](../figures/src-simclr-2020/fig-05-page-4.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig 5 (p.4).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 6 — The colour-shortcut.** Histograms of pixel intensities for several crops of two images: (a) **without** colour distortion, the crops of one image share nearly identical colour histograms (so colour statistics alone can match them — a shortcut bypassing semantics); (b) **with** colour distortion, the histograms differ, so this shortcut is much harder to use.
  ![Figure 6 — pixel-intensity histograms with and without colour distortion](../figures/src-simclr-2020/fig-06-page-5.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig 6 (p.5).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 7 — Linear eval vs depth and width.** Top-1 vs number of parameters for ResNets of varying depth (18–152) and width (1×–4×): **blue dots** = SimCLR trained 100 epochs, **red stars** = SimCLR trained 1000 epochs, **green crosses** = supervised ResNets trained 90 epochs. Accuracy rises with model size, and the self-supervised-vs-supervised gap shrinks as the model grows.
  ![Figure 7 — linear evaluation across model depth and width](../figures/src-simclr-2020/fig-07-page-5.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig 7 (p.5).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 8 — The projection head.** Linear-eval top-1 for three head types — none/identity (green), linear (blue), nonlinear MLP (orange) — across projection output dimensionality (32–2048; without a head only at 2048). Nonlinear beats linear (+3%) and beats no projection (>10%); output dimension barely matters once a head is present.
  ![Figure 8 — linear eval vs projection-head type and output dimension](../figures/src-simclr-2020/fig-08-page-6.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig 8 (p.6).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 9 — Batch size and training length (top-1).** Linear-eval top-1 of ResNet-50 across training epochs (100–1000), bars coloured by batch size (256–8192, linear LR scaling). Larger batches and longer training both help; the batch-size advantage is largest at fewer epochs (more negatives per step matters more when training is short).
  ![Figure 9 — linear eval vs batch size and training epochs](../figures/src-simclr-2020/fig-09-page-7.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig 9 (p.7).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

### Appendix figures

- **Figure B.1 — Batch/epoch sweep (top-5).** The top-5 counterpart of Fig 9: linear-eval top-5 of ResNet-50 across epochs (100–1000) and batch sizes (256–8192).
  ![Figure B.1 — top-5 linear eval vs batch size and epochs](../figures/src-simclr-2020/fig-B1-page-13.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig B.1 (p.13).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure B.2 — Batch/epoch sweep with square-root LR scaling (top-1).** Linear-eval top-1 across longer training (50–3200 epochs) and a wider batch range (256–32768) using a *square-root* (not linear) learning-rate scaling; performance seems to saturate at batch 8192 while longer training keeps helping.
  ![Figure B.2 — top-1 linear eval with square-root LR scaling](../figures/src-simclr-2020/fig-B2-page-13.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig B.2 (p.13).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure B.3 — Eigenvalue spectrum of the (linear) projection.** Squared real eigenvalues of the linear projection matrix $`W\in\mathbb{R}^{2048\times2048}`$ (the case $`g(h)=Wh`$), ranked: (a) linear y-scale — a sharp drop to near-zero; (b) log y-scale — a long decaying tail, indicating the projection is effectively low-rank.
  ![Figure B.3 — squared-eigenvalue distribution of the linear projection](../figures/src-simclr-2020/fig-B3-page-15.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig B.3 (p.15).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure B.4 — t-SNE of $`h`$ vs $`z`$.** t-SNE of hidden vectors for a randomly selected 10 classes: (left) $`h`$ (before the projection head), (right) $`z=g(h)`$ (after). The paper's reading: the classes are better separated in $`h`$ than in $`z`$.
  ![Figure B.4 — t-SNE of representations h versus projections z](../figures/src-simclr-2020/fig-B4-page-15.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig B.4 (p.15).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure B.5 — Linear-eval vs fine-tuning correlation.** As training epochs vary (from Fig B.2): (left) fine-tuning on 1% labels vs linear-eval accuracy; (right) fine-tuning on 10% vs linear-eval. The two are nearly linearly correlated.
  ![Figure B.5 — fine-tuning vs linear-eval accuracy](../figures/src-simclr-2020/fig-B5-page-16.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig B.5 (p.16).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure B.6 — Architecture comparison, linear-eval vs fine-tuning.** Top-1 of different architectures (marker shape = depth 18–152; colour = width 1×–4×): (left) fine-tune 1% vs linear-eval, (right) fine-tune 10% vs linear-eval. Larger/wider models score higher on both axes.
  ![Figure B.6 — architectures under linear eval and fine-tuning](../figures/src-simclr-2020/fig-B6-page-16.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig B.6 (p.16).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure B.7 — CIFAR-10 batch/epoch sweep.** Linear-eval top-1 of a stem-adjusted ResNet-50 on CIFAR-10 across epochs (100–1000) and batch sizes (256–4096); each bar averaged over 3 runs (learning rate ∈ {0.5,1.0,1.5}, τ=0.5), error bars = standard deviation. The largest batch (4096) seems to cause a small degradation.
  ![Figure B.7 — CIFAR-10 linear eval vs batch size and epochs](../figures/src-simclr-2020/fig-B7-page-18.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig B.7 (p.18).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure B.8 — Optimal temperature on CIFAR-10.** Linear-eval top-1 of ResNet-50 on CIFAR-10 for three temperatures (τ ∈ {0.1,0.5,1.0}) across batch sizes (256–4096): (a) training epochs ≤ 300, (b) > 300. At convergence (>300 epochs) τ=0.5 is the best of the three, and this seems to hold for all batch sizes, while τ=0.1 improves as batch size grows (hinting the optimum shifts toward 0.1 at large batch).
  ![Figure B.8 — CIFAR-10 linear eval across temperatures and batch sizes](../figures/src-simclr-2020/fig-B8-page-19.png)
  *Source: Chen et al. (2020), "A Simple Framework for Contrastive Learning of Visual Representations", Fig B.8 (p.19).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
Not a new architecture or a new loss in isolation — the paper is explicit that "almost all individual components of our framework have appeared in previous work, although the specific instantiations may be different." The contribution is the **simplification and the empirical recipe**: showing that *composition of augmentations* (especially crop + colour) defines the contrastive task, that a *learnable nonlinear projection head* (kept only during pretraining) markedly improves the retained representation, that *random cropping with resizing* already yields the global-to-local and neighbouring-view tasks for which earlier methods needed specialized architectures, and that a *large batch* with the NT-Xent loss on normalized embeddings supplies enough negatives without a memory bank — together enough for a linear classifier on the features of a ResNet-50 (4×) to match a supervised ResNet-50 of standard width.

## Lineage

**Grew out of**

- Becker, 1992, Self-organizing neural network that discovers surfaces in random-dot stereograms (`becker1992stereograms`; idea; no page here). For: SimCLR, a simple framework for contrastive learning of visual representations. Kept: The idea that the representations of two slightly changed versions of the same image should agree. Changed: It is carried out with strong composed image changes, a deep network with a small extra head, and a contrastive loss. “The idea of making representations of an image agree with each other under small transformations dates back to Becker & Hinton (1992)” (PDF p. 8)

**Line of research**

- The approach as a whole: "Inspired by recent contrastive learning algorithms (see Section 7 for an overview)"; the abstract says that they are simplified by leaving out special architectures (Bachman et al. 2019, Henaff et al. 2019) and the memory bank (Wu et al. 2018, Tian et al. 2019, He et al. 2019, Misra and van der Maaten 2019).
- The contrastive loss (NT-Xent): used before by Sohn 2016, Wu et al. 2018 and Oord et al. 2018.

**Source not named**

- Composition of several image changes as the way to define the prediction task: most of the single changes have references (Gaussian blur, for example, has none), their systematic composition is presented as own work.

**Led to**

- [SimSiam](src-simsiam-2021.md) (method)
- [E5](src-e5-2022.md) (method)

## Connections

- [src-batchnorm-2015](src-batchnorm-2015.md) (uses) Batch normalization: SimCLR adapts batch normalisation by computing batch statistics across all devices. This prevents the model from exploiting statistics from a single device to improve its predictions without learning better image representations.
- [src-googlenet-2014](src-googlenet-2014.md) (uses) GoogLeNet: One of the image changes with which SimCLR makes two views of an image is the random cropping known from GoogLeNet (Inception): a patch of random size and shape is cut out and resized.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: SimCLR uses a ResNet to turn each altered view of an image into a representation. Its results suggest that a larger ResNet helps SimCLR more than it helps supervised training.
- [src-alexnet-2012](src-alexnet-2012.md) (compares-with) AlexNet: SimCLR measures itself against AlexNet: after learning from unlabelled images and fine-tuning with a small share of the labels, it classifies better than AlexNet, which was trained with labelled images.
- [src-moco-2019](src-moco-2019.md) (compares-with) MoCo: Both methods learn by comparing matching and non-matching views of unlabelled images. MoCo draws non-matching examples from a queue of representations made by a slowly changing encoder, while SimCLR draws them from the current batch.
- [src-word2vec-2013](src-word2vec-2013.md) (compares-with) Word2Vec: SimCLR also tries out the logistic loss, a training objective for which it cites Word2Vec, as an alternative to its own contrastive loss. Its own choice gave much better results.
- [contrastive-learning](../concepts/contrastive-learning.md) (applies) Contrastive learning: The method learns by contrast: it brings two altered versions of the same image into agreement and treats the other images processed at the same time as examples that do not match.
- [data-augmentation](../concepts/data-augmentation.md) (applies) Data augmentation: The method alters each image at random to obtain two related versions of it, from which the model learns. The authors find that combining random cropping with colour changes is crucial for good performance.
- [embedding-space](../concepts/embedding-space.md) (applies) Embedding space: The method turns images into learned lists of numbers and maps these into a separate space, where the training comparison takes place. After training, that last mapping is discarded and the representation before it is used for further tasks.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (applies) Self-supervised learning: The method trains an image model without human labels. The learning signal comes from the images themselves: the model must bring differently altered versions of the same image into agreement.
- [src-e5-2022](src-e5-2022.md) (led-to) E5: A later paper whose core contribution grew out of this one.
- [src-simsiam-2021](src-simsiam-2021.md) (led-to) SimSiam: A later paper whose core contribution grew out of this one.
- [src-barlow-twins-2021](src-barlow-twins-2021.md) (later-work) Barlow Twins: A later paper that sets itself beside this work.
- [src-byol-2020](src-byol-2020.md) (later-work) BYOL: A later paper that takes something from this work into its own.
- [src-clip-2021](src-clip-2021.md) (later-work) CLIP: A later paper that sets itself beside this work.
- [src-dino-2021](src-dino-2021.md) (later-work) DINO: A later paper that sets itself beside this work.
- [src-dinov2-2023](src-dinov2-2023.md) (later-work) DINOv2: A later paper that takes something from this work into its own.
- [src-drifting-2026](src-drifting-2026.md) (later-work) Generative modeling via drifting: A later paper that takes something from this work into its own.
- [src-ijepa-2023](src-ijepa-2023.md) (later-work) I-JEPA: A later paper that sets itself beside this work.
- [src-mae-2021](src-mae-2021.md) (later-work) MAE: A later paper that sets itself beside this work.
- [src-swav-2020](src-swav-2020.md) (later-work) SwAV: A later paper that takes something from this work into its own.

## Common confusions
- **Contrastive (SimCLR) vs masked-image modeling ([MAE](src-mae-2021.md)).** Both are self-supervised, but SimCLR *discriminates* between augmented views (needs negatives + strong augmentation); MAE *reconstructs* masked pixels (no negatives, little augmentation; MAE is a later work and not in this paper). Don't equate "self-supervised" with "contrastive" — SimCLR is contrastive, MAE is not.
- **SimCLR vs MoCo.** Same family (instance-level contrastive), different negative-sourcing: SimCLR = big batch + in-batch negatives + global BN; MoCo = momentum encoder + a queue. SimCLR is simpler but compute-hungry; MoCo decouples negative count from batch size. *(Background; the paper itself counts MoCo among the methods with a "memory bank", while MoCo's own paper keeps its queue of recent batches apart from a memory bank, which stores a feature for every image of the data set.)*
- **The projection head is for training only.** Downstream tasks use $`h`$ (before $`g`$), *not* $`z=g(h)`$. A common mistake is to keep/transfer the projected features — the paper shows $`h`$ is >10% better.
- **NT-Xent vs "InfoNCE".** NT-Xent is the normalized, temperature-scaled, cosine-similarity instantiation of the same softmax-over-negatives idea also called InfoNCE (a name that this paper does not use) or N-pair loss; SimCLR did not invent the form, which had been used before (cf. Sohn 2016; Wu et al. 2018; Oord et al. 2018); it gives the loss this name and studies what makes it work, normalization and temperature included.
- **Doing well at the matching game ≠ a good representation.** With a single augmentation the model can pick out the pairs almost perfectly, but its features are not good; without $`\ell_2`$ normalization the accuracy at the game is higher and the features are worse.
- **Self-supervised ≠ semi-supervised.** SimCLR's pretraining uses no labels (self-supervised; the paper also says "unsupervised"), and the 76.5% come from a linear classifier on frozen features. The results with 1% and 10% of the labels are *semi-supervised*: there the whole pretrained network is trained further on a few labelled images.
- **SimCLR is not a new network.** It is a *training framework*; the network is a vanilla ResNet. The "Sim" is for *simple*.

## Glossary terms
- **NT-Xent** — normalized temperature-scaled cross-entropy loss; softmax over cosine similarities of $`\ell_2`$-normalized projected embeddings, with temperature $`\tau`$.
- **Projection head $`g(\cdot)`$** — a small MLP mapping the representation $`h`$ to the contrastive space $`z`$; discarded after pretraining.
- **Positive / negative pair** — two augmentations of the *same* image (positive); augmentations of *different* images in the batch (negatives).
- **Linear evaluation protocol** (also called *linear probe*) — train a linear classifier on the frozen encoder; test accuracy proxies representation quality.
- **Global BN** — batch-norm statistics aggregated across all data-parallel devices (vs per-device), preventing an information-leakage shortcut.
- **LARS** — Layer-wise Adaptive Rate Scaling (the paper gives the short form only); the optimizer used to stabilize large-batch training.
- **Temperature $`\tau`$** — scales similarities before the softmax; controls how strongly hard negatives (other images that look very similar to the anchor) are weighted.

## Quotes
- "A linear classifier trained on self-supervised representations learned by SimCLR achieves 76.5% top-1 accuracy, which is a 7% relative improvement over previous state-of-the-art, matching the performance of a supervised ResNet-50." (Abstract)
- "When fine-tuned on only 1% of the labels, we achieve 85.8% top-5 accuracy, outperforming AlexNet with 100× fewer labels." (Abstract)
- "We note that almost all individual components of our framework have appeared in previous work… The superiority of our framework relative to previous work is not explained by any single design choice, but by their composition." (§7)
- "unsupervised contrastive learning benefits from stronger (color) data augmentation than supervised learning." (§3.2)

## Open Questions
- Why does linear-probe accuracy favour contrastive methods while fine-tuning/transfer can favour masked-image modeling (MAE)? The "right" metric for representation quality remains debated across the SSL literature.
- How much of SimCLR's gain is the large batch vs the augmentation/head choices? Other work depends less on the large batch: [MoCo](src-moco-2019.md), which appeared before SimCLR, takes its negatives from a queue, and [BYOL](src-byol-2020.md), which came after it, uses no negatives and, by its authors' tests, stays stable for batch sizes from 256 to 4096 — what is the minimal recipe?
- **Health-research bridge.** Contrastive self-supervised pretraining on large *unlabeled* medical-imaging corpora (radiology, pathology, retinal, dermatology) could cut the labeled-data burden that limits clinical CV — but SimCLR's reliance on *natural-image* augmentations (colour jitter, crops) may transfer poorly to modalities where colour/intensity is diagnostic. Which augmentations define a sensible "same patient/lesion" invariance in medical images is an open, domain-specific question (and connects to the owner's AI-method → health-application translation goal).

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-21 — **Ingested** from `raw/papers/src-simclr-2020.pdf` → `draft` (category `vit-ssl`, architecture `cnn`, paradigm `contrastive`).
- 2026-06-21 — **`draft → audit-passed`** (Gate 1+2 substantive adversarial + cross-model; audit-id `02c67266`; report `_meta/audit-reports/2026-06-21-1543-src-simclr-2020.md`).
- 2026-06-21 — **`audit-passed → ai-verified`** (Gate 3 teaching/coherence/lineage; gate3-id `82d1bfb4`).
- 2026-06-22 — **Figure backfill (17 of 17) + full re-audit; stays `ai-verified`.** Embedded all 17 figures (main Figs 1–9 + appendix Figs B.1–B.8) into `## Figures` + created `wiki/source-figures/src-simclr-2020/manifest.json` + `figures_manifest` frontmatter (poppler `pdftoppm` 200-DPI + Pillow Docling-defeat fallback; every crop independently re-viewed per paper-ingest Step 7 v0.2.0, 13 of 17 re-cropped across two passes to fix clipped axis-titles / panels / running-header inclusion). A non-cosmetic edit to an `ai-verified` page (editor-requeue duty, §6), so re-audited in full: **Gate 1+2 passed** (audit-id `a5a7deb5`; 0 Critical / 0 Major / 7 Minor — 6 fixed [frontmatter NT-Xent "contrastive"→"cross-entropy" term-consistency; restored dropped qualifiers "substantively" / "most" / "may" / "considerably"; a Table-8 per-dataset-metric note; the App-B.8 linear-vs-fine-tune asymmetry], 1 left advisory [TL;DR "matching ResNet-50" omits "4×", as the abstract itself does]; the R5 "(SimCLR paper groups MoCo under 'memory-bank' methods)" Major was **disconfirmed** — verified faithful to the SimCLR paper's own framing, cited in 4 places; R6 = 17/17 figures visually re-verified; Gate 2 codex(gpt-5.5)/MODEL=GPT-5 **CLEAN** verified, 0 mismatch, 2 EXTRACTION-SUSPECT [√BatchSize glyph-drop, W∈ℝ^{2048×2048} superscript-flatten] blind-adjudicated **resolved-in-favour** 2=2) + **Gate 3 passed** (gate3-id `ef0ed3c2`; 0/0/0). Refreshed `audited_on` + `cross_model_verified_on` → 2026-06-22 (5 AI fields preserved). Reports: `_meta/audit-reports/2026-06-22-1438-src-simclr-2020-reaudit.md`, `_meta/audit-reports/2026-06-22-1439-src-simclr-2020-gate3-reaudit.md`. (/auto-run item 3 — figure-backfill batch, drain 3/4.)

</details>

