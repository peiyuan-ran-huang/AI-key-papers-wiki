---
title: "Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning"
type: source
tags: [SSL, CV, CNN, image-representation, bootstrapping]
created: 2026-11-27
last_updated: 2026-12-24
status: cross-verified
sources: [grill2020byol]
citation_key: grill2020byol
url: "https://proceedings.neurips.cc/paper/2020/hash/f3ada80d5c4ee70142b17b8192b2958e-Abstract.html"
year: 2020
venue: "Advances in Neural Information Processing Systems 33 (NeurIPS 2020)"
category: vit-ssl
architecture_family: cnn
paradigm: self-supervised
task: image-representation-learning
key_innovation: "An online predictor learns to match a target network's projection of another view of the same image, with the target weights updated as a moving average of the online weights."
lineage: [becker1992stereograms, lillicrap2015ddpg, tarvainen2017meanteacher, caron2018deepcluster]
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 33dba080 + Claude FIX-1 and FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all two chunks CLEAN, report _meta/audit-reports/2026-12-17-0037-src-byol-2020.md
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning (2020)

## TL;DR

BYOL trains an image encoder by asking it to predict the features that a slowly updated copy of the network produces for another view of the same image. Pretraining uses no class labels or negative image pairs. The reported standard ImageNet linear evaluation gives **74.3%** top-1 with ResNet-50 (1×) and **79.6%** with ResNet-200 (2×) (§§1, 3.1 and 4, Table 1).

## 🎓 For the newcomer

- **Intuition** — Make two altered views of the same photo. The online network sees one view and tries to predict the feature vector that the target network produces from the other. Update the target slowly from the online network's weights. The task can reward retaining information that helps predict what the two views have in common (§§1 and 3).
- **Prerequisites** — [self-supervised-learning](../concepts/self-supervised-learning.md), [data-augmentation](../concepts/data-augmentation.md), [contrastive-learning](../concepts/contrastive-learning.md) and the [ResNet](src-resnet-2015.md) encoder.
- **Analogy** — A stream of effect estimates can fluctuate as each new batch of data arrives. An exponentially weighted average provides a steadier reference by blending the previous average with the latest estimate. BYOL uses that smoothing idea on network weights. This analogy describes the update only and gives no interpretation of the learned features as effect estimates (§3.1, Eq. 1).
- **Why it mattered** — The study gave a practical example of image pretraining with competitive ImageNet features and a loss built entirely from same-image pairs. Its ablations separate the value of slow targets, the predictor and the negative-pair term (§§4–5).

## Background

**Edition.** The page follows the NeurIPS proceedings paper by Grill et al. and the publisher's separate Supplemental PDF. Page references within the supplement use its printed pagination.

In the contrastive setup described in §§1–2, training brings different views of the same image together in representation space and separates views of different images. Sampling enough informative negatives may require large batches, memory banks or mining. Simply making two views agree in representation space also has a trivial solution. A network that maps every image to the same vector matches every target produced by the same constant mapping (§3).

The authors motivate iterative improvement with a fixed random target experiment. A linear classifier using the fixed random representation itself achieved 1.4% top-1. Learning to predict another view under that fixed target produced features that reached 18.8% top-1, before introducing a moving target (§3, Table 5a). The experiment establishes the possibility of improvement over a weak target in this setting.

Earlier bootstrapping methods discussed in §§1–2 used cluster assignments, pseudo-labels or a limited set of labels. The paper compares BYOL with Mean Teacher, where the weight-averaged teacher supplies a consistency target alongside a supervised classification loss. BYOL adds an online predictor and trains without that classification term. The authors report that the tested predictor-free variant collapses (§5, Table 5b).

## Method

### Two views and two networks

For an image $`x`$ sampled uniformly from $`\mathcal D`$, sample transformations $`t`$ and $`t'`$ from $`\mathcal T`$ and $`\mathcal T'`$ to form $`v=t(x)`$ and $`v'=t'(x)`$. On view $`v`$, the online encoder and projector produce $`y_\theta=f_\theta(v)`$ and $`z_\theta=g_\theta(y_\theta)`$. The online predictor $`q_\theta`$ maps $`z_\theta`$ toward the target projection $`z'_\xi=g_\xi(f_\xi(v'))`$. The target path in the loss uses its encoder and projector. The predictor is used only on the online path (§3.1, Fig. 2, Supplemental Algorithm 1).

With bars denoting $`\ell_2`$ normalization, the loss for this direction is the squared distance between the normalized prediction and target. In the notation of §3.1, Eq. (2):

```math
\mathcal L_{\theta,\xi}
=\left\|\overline{q_\theta(z_\theta)}-\overline{z'_\xi}\right\|_2^2
=2-2\frac{\langle q_\theta(z_\theta),z'_\xi\rangle}
{\|q_\theta(z_\theta)\|_2\|z'_\xi\|_2}.
```

Swap the two views to obtain the other direction $`\widetilde{\mathcal L}_{\theta,\xi}`$. Differentiate their sum with respect to $`\theta`$ only. Fig. 2 marks the stopped gradient into the target projection. After the online optimizer step, update the target weights by $`\xi\leftarrow\tau\xi+(1-\tau)\theta`$ (Eq. 1). At the endpoints, $`\tau=1`$ freezes the target weights and $`\tau=0`$ copies the new online weights. The schedules in the main setup gradually increase $`\tau`$ from $`\tau_\mathrm{base}=0.996`$ to one. For downstream use retain the online encoder $`f_\theta`$ and its representation $`y_\theta`$ (§3.1, Supplemental §§A–B).

### Implementation and augmentations

The base encoders are post-activation ResNet-50 (1×) v1. The final average-pool representation has dimension 2048 at 1× width. Each projection MLP has a 4096-unit linear layer, batch normalization, ReLU and a 256-unit final linear layer. The predictor uses the same MLP architecture. The projection MLP's final output has no batch normalization in the standard setup (Supplemental §A).

Both views use random crops resized to 224 × 224 and can undergo flipping, color jitter and grayscale conversion. Table 6 lists view-specific probabilities for Gaussian blur ($`1.0`$, $`0.1`$) and solarization ($`0.0`$, $`0.2`$) in $`\mathcal T`$ and $`\mathcal T'`$, respectively. The standard run uses LARS, 1000 epochs, a 10-epoch warm-up, cosine decay, base learning rate 0.2 scaled as $`0.2 \times \mathrm{BatchSize}/256`$, weight decay $`1.5\cdot10^{-6}`$ and a batch size of 4096 across 512 Cloud TPU v3 cores. The paper excludes biases and batch-normalization parameters from both LARS adaptation and weight decay (Supplemental §§A and C). Supplemental pp. 33–35 give JAX pseudocode for the two loss directions and the order of the online and target updates.

### Why a constant representation is still possible

The similarity objective admits collapsed solutions. The target weights are changed by the moving average, so the training dynamics differ from joint gradient descent on the similarity objective over both sets of weights (§3.2). To give intuition, the authors analyze an optimal predictor under a simplified squared-error objective without normalization or symmetrization. Its prediction is the conditional expectation $`\mathbb E[z'_\xi\mid z_\theta]`$ (Eq. 3). With the target held fixed, the online update follows, in expectation, the gradient of the expected sum of the target features' conditional variances given $`z_\theta`$ (Eq. 4, Supplemental §I). From this case the authors hypothesize that the collapsed solutions are unstable. They also report that “we did not observe convergence to such equilibria in our experiments” (p. 5). They further hypothesize that a slowly changing target helps keep the learned predictor near its optimum. This account and the ablations are evidence about the reported setup. The paper leaves the behavior of the full dynamics open (§§3.2 and 5, Supplemental pp. 30–31).

## Results

### ImageNet and classification transfer

**Standard linear evaluation.** After pretraining on the ILSVRC-2012 training images, fit a linear classifier on the frozen encoder and keep its batch statistics fixed. Hyperparameter selection uses a held-out subset of the training data. The public ILSVRC-2012 validation split serves as the reported test set (§4, Supplemental §D.1).

| Method | Encoder | Top-1 (%) | Top-5 (%) |
|---|---|---:|---:|
| SimCLR | ResNet-50 (1×) | 69.3 | 89.0 |
| InfoMin Aug. | ResNet-50 (1×) | 73.0 | 91.1 |
| BYOL | ResNet-50 (1×) | 74.3 | 91.6 |
| SimCLR | ResNet-50 (2×) | 74.2 | 92.0 |
| BYOL | ResNet-50 (2×) | 77.4 | 93.6 |
| SimCLR | ResNet-50 (4×) | 76.5 | 93.2 |
| BYOL | ResNet-50 (4×) | 78.6 | 94.2 |
| BYOL | ResNet-200 (2×) | 79.6 | 94.8 |

Source: proceedings Table 1a–b. The source reports that 74.3% remains below its stronger supervised ResNet-50 comparator of 78.9% (§4). For ResNet-200 (2×), Supplemental Table 9 prints 94.9 top-5 for the row whose top-1 is 79.6. The table above follows proceedings Table 1b. Supplemental Table 7 reports a separate modified protocol using the pretraining augmentations and logits regularization, with 74.8% top-1 for ResNet-50 (1×) and 80.0% for ResNet-200 (2×).

**Semi-supervised fine-tuning.** The fixed 1% and 10% labeled splits are from SimCLR. The encoder is initialized by pretraining, then fine-tuned with labels (Table 2a, Supplemental §D.1). The supplement's Fig. 4 uses separately constructed splits.

| ResNet-50 method | Top-1 at 1% | Top-1 at 10% | Top-5 at 1% | Top-5 at 10% |
|---|---:|---:|---:|---:|
| SimCLR | 48.3 | 65.6 | 75.5 | 87.8 |
| BYOL | 53.2 | 68.8 | 78.4 | 89.0 |

All scores are percentages. With all ImageNet labels, the fine-tuned BYOL ResNet-50 (1×) reaches 77.7 top-1 and 93.9 top-5 in Supplemental Table 8.

**Classification transfer.** Table 3 separates a frozen-encoder linear evaluation from end-to-end fine-tuning. For example, on CIFAR-100, BYOL and the SimCLR reproduction score 78.4 and 74.4 under linear evaluation, and 86.1 and 85.3 under fine-tuning. On SUN397 the corresponding pairs are 62.2 and 60.6, then 63.7 and 63.9. These examples use top-1 accuracy (Supplemental Table 10). Classifier selection and held-out testing follow Supplemental §§E.1–E.3. In a separate transfer experiment, pretraining on Places365-Standard gives BYOL 53.2 and the SimCLR reproduction 53.0 top-1 on Places365, compared with 51.0 for ImageNet-pretrained BYOL under the reported linear protocols (Supplemental §F, Table 13).

### Transfer beyond classification

| Pretraining | VOC2007 detection AP50 | VOC2012 segmentation mIoU |
|---|---:|---:|
| Supervised-IN | 74.4 | 74.4 |
| MoCo | 74.9 | 72.5 |
| SimCLR (repro) | 75.2 | 75.2 |
| BYOL | 77.5 | 76.3 |

The VOC2007 detection evaluation uses Faster R-CNN trained on trainval2007 and evaluated on test2007. The main text says that the authors fine-tune on trainval2007, while Supplemental §E.5 describes the R50-C4 representation as frozen. The paper does not reconcile the two. Segmentation uses an FCN-based model trained on train_aug2012 and evaluated on val2012 (§4, Table 4a, Supplemental §§E.4–E.5).

| Pretraining | pct. < 1.25 | pct. < 1.25² | pct. < 1.25³ | RMS error | Relative error |
|---|---:|---:|---:|---:|---:|
| Supervised-IN | 81.1 | 95.3 | 98.8 | 0.573 | 0.127 |
| SimCLR (repro) | 83.3 | 96.5 | 99.1 | 0.557 | 0.134 |
| BYOL | 84.6 | 96.7 | 99.1 | 0.541 | 0.129 |

NYU Depth v2, 654 test images (Table 4b, Supplemental §§E.6–E.7). The percentage columns use a threshold on the larger of the ground-truth-to-prediction depth ratio and its inverse. Lower RMS and relative errors are preferred. BYOL improves RMS over both comparators in Table 4b. The supervised baseline has lower relative error, and other methods in Supplemental Table 12 have lower RMS.

### Ablations and implementation variants

Unless a run is marked otherwise, the results in this subsection are ImageNet linear evaluations after 300 epochs of pretraining. This setup differs from the 1000-epoch main run in more than its length: the initial learning rate is 0.3, the weight decay $`10^{-6}`$ and the base decay rate $`\tau_\mathrm{base}=0.99`$ (§5, Supplemental §G). Its BYOL baseline scores 72.5 top-1, against 74.3 in the main run.

- **Target update rate.** Table 5a gives 18.8 ± 0.7 top-1 for a fixed random target, 69.8 for a moving average with $`\tau_\mathrm{base}=0.999`$, 72.5 at 0.99 and 68.4 at 0.9. A constant $`\tau=0`$ gives 0.3 in the corresponding stop-gradient variant. These are ImageNet linear evaluations after 300 pretraining epochs. The listed ± value is the half-range across three seeds, as described in §5.
- **Predictor and negatives.** Table 5b gives 72.5 with the predictor and moving-average target at $`\beta=0`$ (the setting without the negative-pair term). With that term still absent, removing the target or predictor gives 0.3 or 0.2, respectively, in the named rows. At the fixed temperature in that table, the corresponding full architecture at $`\beta=1`$ gives 70.9. Supplemental §§G.4–G.5 isolate stopped gradients from slow averaging and report that suitable temperature tuning with negatives can match BYOL. §5 puts both methods into one formula that extends InfoNCE, a contrastive loss: with a predictor, a target network and $`\beta=0`$ it gives BYOL's loss; with neither of the two and $`\beta=1`$ it gives SimCLR's, up to minor details.
- **Views and batch size.** Under the 300-epoch protocol, crop-only top-1 is 59.4 ± 0.3 for BYOL and 40.3 ± 0.3 for the SimCLR reproduction, compared with 72.5 and 67.9 under the full augmentations. At batch size 256 the respective top-1 scores are 71.8 and 64.3 ± 2.1 with the gradient accumulation protocol. At 64 both scores drop further (Supplemental Tables 16–17). In the separate 1000-epoch run with retuned hyperparameters, BYOL reaches 73.7% at batch size 512 (Supplemental §H).
- **Predictor speed and normalization.** Supplemental Table 21 reports 5.5 top-1 at the default predictor learning rate when $`\tau=0`$ and 66.6 at multiplier 10. The run using the slowly updated target gives 72.5 in that table. The paper does not explain why Table 5a gives 0.3 for $`\tau=0`$ where Supplemental Tables 19 and 21 give 5.5. A second experiment also removes the moving average and copies the online weights into the target ($`\tau=0`$). It replaces the learned predictor with the optimal linear predictor computed on each batch, and reaches 50.3% top-1 at 300 epochs with a projection size of 16 (Supplemental p. 30). The authors conclude that the target network can be removed without collapse when the predictor is kept near its optimum (§5, p. 9). In that passage the main paper prints slightly different scores, 52.5% for an optimal linear predictor and 66.5% for a raised predictor learning rate. Table 20 separately reports 72.5 top-1 with $`\ell_2`$ normalization in the loss and 67.4 with no normalization in the loss. These variants test particular mechanisms under specific training settings.

## Figures

[figure-extract-deferred] No images are reproduced. The descriptions below follow the printed captions.

Source: Grill et al. (2020), *Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning*, proceedings Figs. 1–3 and Supplemental Figs. 4–8.

- **Fig. 1, p. 1** — ImageNet linear evaluation with ResNet-50 and ResNet-200 (2×), alongside supervised and unsupervised baselines.
- **Fig. 2, p. 4** — Architecture and loss between the online prediction and stopped-gradient target projection. The caption identifies the online encoder as the part retained after training.
- **Fig. 3, p. 8** — Changes in ImageNet linear-evaluation accuracy at 300 epochs for BYOL and the SimCLR reproduction as batch sizes are reduced or image transformations are removed.
- **Fig. 4, Supplemental p. 18** — Semi-supervised performance on fractions of ImageNet labels using ResNet-50 (1×).
- **Fig. 5, Supplemental p. 19** — Semi-supervised performance across ResNet sizes after BYOL pretraining. The caption notes overfitting in large networks.
- **Fig. 6, Supplemental p. 20** — BYOL linear evaluation and fully supervised baselines across ResNet architectures. The authors use RandAugment for their supervised baselines in this figure.
- **Fig. 7, Supplemental p. 28** — Effect of normalization on the $`\ell_2`$ norm of network outputs.
- **Fig. 8, Supplemental p. 31** — Diagram of the BYOL neural architecture.

## Key innovation

The online branch bootstraps a visual representation from its past weights through an asymmetric prediction task. The learned predictor matches a target projection for another view of the same image, and the moving-average update lets the targets evolve with the representations (§3.1). This supports a training objective without a term that separates representations of unrelated images.

The authors state a limitation. BYOL “remains dependent on existing sets of augmentations that are specific to vision applications”, and suitable augmentations for audio, video or text may take significant effort and expertise to design (§6, p. 9). They also warn that vision datasets can be biased and that the learned representation could replicate these biases (Broader impact, p. 10).

## Lineage

**Grew out of**

- Becker, 1992, Self-organizing neural network that discovers surfaces in random-dot stereograms (`becker1992stereograms`; idea; no page here). For: Bootstrap Your Own Latent (BYOL). Kept: Learning a representation by predicting one view of the same thing from another. Changed: The prediction target is the representation given by a slowly moving copy of the network, and no negative examples are needed. “Many successful self-supervised learning approaches build upon the cross-view prediction framework introduced in \[63\].” (PDF p. 3)
- Lillicrap, 2015, Continuous control with deep reinforcement learning (DDPG) (`lillicrap2015ddpg`; method; no page here). For: Bootstrap Your Own Latent (BYOL). Kept: A target network whose weights are a slowly moving average of the trained network. Changed: Used to give targets for image representations instead of targets for values in reinforcement learning. “While most RL methods use fixed target networks, BYOL uses a weighted moving average of previous networks (as in \[54\]) in order to provide smoother changes in the target representation.” (PDF p. 3)
- Tarvainen, 2017, Mean teachers are better role models (Mean Teacher) (`tarvainen2017meanteacher`; method; no page here). For: Bootstrap Your Own Latent (BYOL). Kept: A student network trained to match the output of a teacher that is a moving average of the student. Changed: No labels and no classification loss, image augmentations instead of noise in the network, and an added predictor on the student side. “Removing the predictor in BYOL results in an unsupervised version of MT with no classification loss that uses image augmentations instead of the original architectural noise (e.g., dropout).” (PDF p. 9)
- Caron, 2018, Deep clustering for unsupervised learning of visual features (DeepCluster) (`caron2018deepcluster`; idea; no page here). For: Bootstrap Your Own Latent (BYOL), a self-supervised representation learning method without negative pairs: an online network with an added predictor learns to predict a target network's representation of another view, and the target is a moving average of the online network. Kept: The idea that a network learns from targets made by earlier versions of itself (bootstrapping) is kept. Changed: The targets are the network's own image representations themselves, no longer the numbers of the groups (clusters) into which the images were sorted. “It uses bootstrapping on previous versions of its representation to produce targets for the next representation;” (PDF p. 2)

**Line of research**

- Target networks in deep reinforcement learning (a slowly changing copy of the network gives stable training targets): Mnih et al. 2015, Mnih et al. 2016, Hessel et al. 2018, van Hasselt et al. 2018.

**Source not named**

- The additional predictor on top of the online network: no source given; presented as the paper's own step.

**Led to**

- [SimSiam](src-simsiam-2021.md) (method)
- [DINO](src-dino-2021.md) (method)

## Connections

- [src-batchnorm-2015](src-batchnorm-2015.md) (uses) Batch normalization: BYOL uses batch normalisation in its image encoder and in the two small networks behind it. According to the paper, nothing else in the training depends on the batch size, that is, on how many images are processed together.
- [src-dqn-2013](src-dqn-2013.md) (uses) DQN: BYOL draws on deep reinforcement learning for stable training targets. DQN holds earlier network parameters fixed during an update, and BYOL uses a slowly changing network to supply its targets.
- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (uses) Faster R-CNN: To test whether its learned image representation also helps in finding objects in pictures, BYOL places it in the object detector Faster R-CNN and compares the result with that of other training methods.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: BYOL uses ResNets to turn images into representations in both networks. It keeps the trained encoder after training and tests ResNets of different depths and widths.
- [src-simclr-2020](src-simclr-2020.md) (uses) SimCLR: BYOL adopts SimCLR’s image alterations and its design for a small network that shrinks image representations. BYOL also compares itself with SimCLR, which uses other images as negative examples.
- [src-moco-2019](src-moco-2019.md) (compares-with) MoCo: Both keep a second network that follows the trained one as a slow moving average. MoCo needs it to keep its store of negative examples consistent; BYOL uses it to produce the targets that the trained network has to predict.
- [contrastive-learning](../concepts/contrastive-learning.md) (contrasts-with) Contrastive learning: Contrastive methods pull views of the same image together and push views of different images apart. BYOL is an alternative that leaves out the second half: it works with views of the same image only and needs no such negative pairs.
- [data-augmentation](../concepts/data-augmentation.md) (applies) Data augmentation: Two random alterations of one picture, such as cropping, flipping and colour changes, give BYOL the two views that it compares in training. The authors say that the method depends on such alterations, which are specific to images.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (applies) Self-supervised learning: BYOL is a method of self-supervised learning: it learns from images without labels, because its training task comes from the image itself. From one altered view the network predicts the representation of another view of the same image.
- [src-dino-2021](src-dino-2021.md) (led-to) DINO: A later paper whose core contribution grew out of this one.
- [src-simsiam-2021](src-simsiam-2021.md) (led-to) SimSiam: A later paper whose core contribution grew out of this one.
- [src-barlow-twins-2021](src-barlow-twins-2021.md) (later-work) Barlow Twins: A later paper that takes something from this work into its own.
- [src-clip-2021](src-clip-2021.md) (later-work) CLIP: A later paper that sets itself beside this work.
- [src-ijepa-2023](src-ijepa-2023.md) (later-work) I-JEPA: A later paper that takes something from this work into its own.
- [src-mae-2021](src-mae-2021.md) (later-work) MAE: A later paper that sets itself beside this work.

## Common confusions

- **Self-supervised versus contrastive.** BYOL shares augmented views and an MLP projector with [SimCLR](src-simclr-2020.md), and a slowly updated network with [MoCo](src-moco-2019.md). Those two are [contrastive](../concepts/contrastive-learning.md) methods, which also separate views of different images. BYOL is self-supervised, and its loss has no negative pairs.
- **The symbol $`\tau`$.** Here $`\tau`$ is the decay rate of the target's moving average, which MoCo writes as $`m`$ for its momentum encoder. In MoCo and SimCLR, $`\tau`$ is the temperature, a number that scales the similarities inside the contrastive loss. This paper writes the temperature as $`\alpha`$ (§5).
- **Bootstrap in BYOL.** The paper uses the term for iteratively learning from prior versions of the network's own outputs (§1, footnote 4). The statistical bootstrap uses repeated resampling for inference.
- **Training versus evaluation labels.** BYOL pretraining uses no class labels. Its targets are the target network's projections of transformed views. ImageNet linear evaluation fits a supervised classifier on frozen features and semi-supervised evaluation fine-tunes with a labeled subset (§4, Supplemental §D.1).
- **Target averaging versus batch size.** The target moving average is over network parameters, not over the images in a batch. Batch size can still matter, mainly when it is small, because the batch-normalization layers depend on it (§5, footnote 7, Supplemental §G.2).
- **Collapse and the objective.** A constant representation can minimize the similarity loss. The predictor and target update change how training evolves. The reported ablations test that interaction empirically (§§3.2 and 5).
- **Normalization in the loss versus architecture.** Replacing $`\ell_2`$ normalization in the loss is a separate experiment from changing batch-normalization layers inside the networks (Supplemental §§A and G.6).

## Glossary terms

- **Online network** — the branch whose parameters are updated by backpropagating the prediction loss.
- **Target network** — the branch providing projections for regression, with weights updated by an exponential moving average.
- **Stop-gradient** — the operation treating the target projection as fixed during differentiation of the online loss.
- **Projector and predictor** — the projector transforms the encoder representation on each branch. The predictor maps the online projection toward the target projection of the other view.
- **Representation collapse** — a trivial loss solution such as a constant encoder output for all images.
- **Linear evaluation** — learning a linear classifier while keeping the pretrained encoder fixed.

## Quotes

- “BYOL learns its representation by predicting previous versions of its outputs, without using negative pairs.” (§6, p. 9)
- “Throughout this paper, the term bootstrap is used in its idiomatic sense rather than the statistical sense.” (§1, footnote 4, p. 2)

## Open Questions

- Under what assumptions does the account in §3.2 capture the dynamics with the normalized symmetric loss and a learned predictor?
- The authors propose automating the search for augmentations that suit other modalities (§6). For repeated clinical images, which transformations could preserve diagnostic content while varying acquisition conditions? This is a research question for applying the idea. The reported benchmarks concern general vision.
