---
title: "Emerging Properties in Self-Supervised Vision Transformers"
type: source
tags: [ViT, CV, SSL, self-distillation, pretraining, self-attention]
created: 2026-11-27
last_updated: 2026-12-27
status: cross-verified
sources: [caron2021dino]
citation_key: caron2021dino
url: "https://openaccess.thecvf.com/content/ICCV2021/html/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.html"
year: 2021
category: vit-ssl
architecture_family: transformer
paradigm: self-supervised
task: self-supervised-image-pretraining
venue: "ICCV 2021"
key_innovation: "DINO uses cross-view self-distillation from a momentum teacher with centered, sharpened targets to train a vision backbone on unlabeled images."
lineage: [hinton2015distilling, anil2018codistillation, he2020moco, dosovitskiy2021vit, grill2020byol, xie2020noisystudent]
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Emerging Properties in Self-Supervised Vision Transformers (2021)

## TL;DR

DINO trains a visual encoder on unlabeled images by asking a student to predict the outputs of a slowly updated teacher on other crops of the same image. With Vision Transformers, the resulting features support strong frozen-feature nearest-neighbor classification and retain spatial information visible in last-layer attention maps (Abstract, §§3–4).

## 🎓 For the newcomer

- **Intuition.** Show the teacher a wide crop of an image and the student a different crop, sometimes seeing only a part of the image. The student learns to match the teacher's pattern of output scores. The teacher updates more slowly and provides the next targets from a running average of recent student weights.
- **Prerequisites.** [self-supervised-learning](../concepts/self-supervised-learning.md) explains where the training target comes from. [Vision Transformer](src-vit-2020.md) explains image patches and the summary token. [self-attention](../concepts/self-attention.md) explains how the summary token can draw on other image tokens. [data-augmentation](../concepts/data-augmentation.md) explains how random changes to one image give the different views.
- **Analogy.** Think of two representations of the same patient record, one limited to a visit and one covering a longer interval. Training for agreement across views could encourage features shared by the two representations. This analogy illustrates the matching objective. The paper's experiments use images.
- **Why it mattered.** In the paper's experiments, simply comparing frozen DINO ViT features to labeled neighbors worked almost as well as training a linear classifier on them (§4.1). The authors saw this only when DINO was combined with a ViT. It did not appear with the other self-supervised methods they compared, nor with a ResNet-50. Attention maps also revealed aspects of object layout after pretraining that used unlabeled images (§4.2). These are different tests of what one representation can retain.

## Background

Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jegou, Julien Mairal, Piotr Bojanowski, and Armand Joulin investigated whether self-supervision gave vision Transformers distinctive feature properties. The CVF byline lists Facebook AI Research, Inria, and Sorbonne University. The authors compare DINO with contrastive, clustering, and representation-matching methods on matched and varied architectures (§§1–2, 4.1).

**Source edition.** CVF's ICCV 2021 open-access accepted paper, printed pp. 9650–9660, and its separate Supplementary Material, §§A–H. The local evidence files are the main paper and the supplement. The CVF record identifies the conference work. The reported results and page locators follow the supplied CVF PDFs.

## Method

**Target and matching objective.** Student $`g_{\theta_s}`$ and teacher $`g_{\theta_t}`$ have the same architecture and distinct parameters. Each maps a view $`x`$ through a backbone $`f`$ and projection head $`h`$, with $`g=h\circ f`$. Student probabilities are $`P_s(x)=\mathop{\mathrm{softmax}}\nolimits(g_{\theta_s}(x)/\tau_s)`$ across the $`K`$ output dimensions. The implemented teacher probability is $`P_t(x)=\mathop{\mathrm{softmax}}\nolimits((g_{\theta_t}(x)-c)/\tau_t)`$, using the running logit center $`c`$ and teacher temperature $`\tau_t`$ (Eq. 1 and Algorithm 1).

**Views and gradients.** With two global crops $`x_1^g,x_2^g`$ at $`224\times224`$ and smaller local crops at $`96\times96`$, the student sees all views in $`V`$ and the teacher sees the globals. For each teacher global view $`x`$, the student matches the target on every other view $`x'\in V`$, using $`H(P_t(x),P_s(x'))`$ in Eq. 3. Here $`H(a,b)=-\sum_i a_i\log b_i`$. Stop-gradient on the teacher makes the student loss update the student alone (§3.1, Fig. 2, Algorithm 1).

**Two moving averages.** The teacher starts from the student's parameters. The parameter update is $`\theta_t\leftarrow\lambda\theta_t+(1-\lambda)\theta_s`$, with $`\lambda`$ increasing from 0.996 to 1 on a cosine schedule. The authors compare this averaging to Polyak–Ruppert averaging, a form of model ensembling. They observe that the teacher performs better than the student throughout training and so gives it targets of higher quality (§3.1). The logit-center update is $`c\leftarrow mc+(1-m)B^{-1}\sum_{i=1}^B g_{\theta_t}(x_i)`$ in Eq. 4. Algorithm 1 subtracts its running center from raw teacher logits before softmax, and this page follows it. The prose of §3.1 prints the opposite sign, $`g_t(x)\leftarrow g_t(x)+c`$, and describes centering as adding a bias term. A lower teacher temperature sharpens the distribution. In the tested momentum-teacher setting, centering counteracts dominance by one output dimension and sharpening counteracts a uniform distribution (§3.1 and Supplement §D).

**Backbone and head.** The paper primarily studies ViT and also trains ResNet-50. The ViT uses the summary [CLS] token as input to the head. The default head has a three-layer MLP, an $`\ell_2`$-normalized bottleneck and a weight-normalized output layer. DINO's student and teacher share the head architecture. The setup described for ViT uses no batch normalization and no additional student predictor. Downstream evaluation uses backbone features (§§3.1–3.2 and Supplement §C).

**Training settings.** DINO is pretrained on ImageNet without labels, with the adamw optimizer and a batch size of 1024 over 16 GPUs for ViT-S/16. The learning rate is warmed up linearly for 10 epochs to $`0.0005\times\text{batchsize}/256`$ and then follows a cosine schedule. Weight decay follows a cosine schedule from 0.04 to 0.4. The student temperature $`\tau_s`$ is 0.1, and $`\tau_t`$ is warmed up linearly from 0.04 to 0.07 over the first 30 epochs (§3.2). The default output dimension $`K`$ is 65536 (Supplement §C).

**Evaluation.** In weighted $`k`$-nearest-neighbor classification, labeled training features vote for the query's label. The backbone stays frozen, and the supplement uses the final [CLS] representation with $`k=20`$ in the reported setup. Linear evaluation trains a supervised readout on frozen features. The ViT-S linear probe can concatenate class tokens across layers, while for ViT-B the reported protocol combines the final class token with average-pooled patch tokens. Fine-tuning adapts pretrained parameters for a downstream task (§3.2 and Supplement §F). The authors add k-NN because linear and fine-tuning evaluations are “sensitive to hyperparameters”: they saw large differences in accuracy between runs, for example when the learning rate changed (§3.2).

## Results

**ImageNet validation top-1 accuracy (%)**, selected main Table 2 rows. Parameter count is for the feature extractor. Throughput was measured on a V100 at 128 samples per forward pass. The ViT-S row in the same-architecture panel corresponds to ViT-S/16. In the authors' own ViT-S runs, DINO, SwAV and MoCo-v2 were pretrained for 800 epochs and BYOL for 300, because training BYOL on ViT-S for longer than 300 epochs gave worse performance (Supplement §D). That statement does not cover the ResNet-50 rows. Supplement Table 4 matches pretraining duration at 300 epochs.

| DINO backbone | Parameters (M) | Images/s | Linear | Weighted k-NN |
| --- | --- | --- | --- | --- |
| ResNet-50 | 23 | 1237 | 75.3 | 67.5 |
| ViT-S/16 | 21 | 1007 | 77.0 | 74.5 |
| ViT-B/16 | 85 | 312 | 78.2 | 76.1 |
| ViT-S/8 | 21 | 180 | 79.7 | 78.3 |
| ViT-B/8 | 85 | 63 | 80.1 | 77.4 |

With the same architecture and frozen features, training with labels still scores higher on ImageNet. In main Table 2, the supervised ViT-S reaches 79.8 on both measures and the supervised ResNet-50 79.3 on both. DINO ViT-B/8 reaches 80.1 linear, above both, but that table has no supervised model of the same architecture to compare it with.

**Which components mattered?** Main Table 7 uses ViT-S/16 trained for 300 epochs. Accuracy is ImageNet validation top-1 (%). The baseline uses momentum, multi-crop, centering and sharpening, cross-entropy and no predictor. The variants remove or replace a component or add a predictor. The Sinkhorn-Knopp variant replaces centering, and the MSE variant drops sharpening as part of changing the loss (Supplement §B).

| Configuration | k-NN | Linear |
| --- | --- | --- |
| Baseline | 72.8 | 76.1 |
| Student copy in place of momentum teacher | 0.1 | 0.1 |
| Sinkhorn-Knopp | 72.2 | 76.0 |
| Two global crops only | 67.9 | 72.5 |
| MSE | 52.6 | 62.4 |
| Additional student predictor | 71.8 | 75.6 |

A score of 0.1 marks a failed run. When the teacher is a copy of the current student, centering and sharpening do not prevent collapse, and other operations such as Sinkhorn-Knopp are needed (§5). A teacher taken from the previous epoch does not collapse, although it scores lower than the momentum teacher (Supplement §D). The supplement names more conditions under which training fails: a center rate of $`m=0.999`$, a teacher temperature above 0.06 that is not warmed up from a smaller value, and a projection head of three or four linear layers without the $`\ell_2`$ bottleneck (Supplement §§C–D).

**Retrieval and transfer.** On revisited Oxford, the DINO ViT-S/16 pretrained on ImageNet scored 41.8 and 13.7 mAP on the Medium and Hard splits. Pretraining the same architecture on Google Landmarks v2 gave 51.5 and 24.3 (Table 3). The supervised ViT-S/16 scored 33.5 and 8.9 on those splits. On the Hard split of revisited Paris it scored higher than the ImageNet-pretrained DINO ViT-S/16, 37.2 against 34.4. On the Copydays strong subset, at $`224\times224`$ with ViT-B/16, supervised pretraining gave 76.4 mAP and DINO 81.7 (Table 4). After downstream fine-tuning, Table 6 gives 81.5 ImageNet top-1 for DINO ViT-S/16 and 79.9 for the supervised counterpart.

**Spatial information.** On DAVIS 2017 at 480p, frozen DINO ViT-S/8 features gave 69.9 on $`(\mathcal J\&\mathcal F)_m`$ versus 66.0 for the ImageNet-supervised ViT-S/8. The protocol uses nearest-neighbor correspondences across frames (Table 5 and §4.2.2). STM, a supervised method, reaches 81.8 in the same table, which lists its training data as I/D/Y and that of DINO as INet. On PASCAL VOC12 validation images, Fig. 4 reports Jaccard similarities of 23.7 and 44.7 for supervised and DINO ViT-S/8 respectively. These probe thresholded last-layer attention and use the best head. Main Fig. 4 reports a 60% attention-mass threshold. Supplement §D describes an 80% threshold and repeats the ViT-S/16 random, supervised and DINO values from main Fig. 4. The source reports both thresholds, so the two descriptions are preserved separately. The supplementary comparisons support the authors' observation that spatial structure in ViT attention appears across several self-supervised recipes. With ViT-S/16, MoCo-v2, BYOL and SwAV score 46.3, 47.8 and 46.8 there, slightly above DINO's 45.9.

**Read the supplement alongside the headline table.** The ResNet-50 and ViT-S/16 weighted k-NN scores at 1% ImageNet labels are 47.2 and 61.3 in Supplement Table 1. Supplement Table 4 compares DINO with BYOL, MoCo-v2 and SwAV on both backbones after 300 epochs, with all numbers run by the authors. On ResNet-50, DINO and SwAV are close, at 74.5 and 74.1 linear and 65.6 and 65.4 k-NN. On ViT-S, DINO reaches 76.1 linear and 72.8 k-NN, against at most 71.8 (SwAV) and 66.6 (BYOL) for the others. On ViT-S only the training length is matched: main Table 7 shows that DINO and SwAV used multi-crop in these runs, and BYOL and MoCo-v2 did not. Supplement §E matches the crops as well, for ViT-S/16 at 300 epochs. With two global crops only, DINO reaches 72.5 linear and 67.9 k-NN, against at most 71.6 (MoCo-v2) and 66.6 (BYOL). With six local crops added for every method, DINO reaches 75.9 and 72.7, against at most 73.4 and 65.4 (both MoCo-v2). BYOL scores lower with multi-crop than without it. Supplement Fig. 2 gives 66.6 top-1 with a previous-epoch teacher and 72.8 with the momentum teacher in its k-NN comparison. For DeiT-S/16, Supplement Table 7 reports 76.1 top-1 in a linear evaluation after 300 epochs with two global and ten local crops, taking 72.6h with peak memory of 15.4G per GPU across two eight-GPU machines.

## Figures

The descriptions follow the captions and their associated sections.

- **Fig. 1 (p. 9650).** Last-layer [CLS] attention in a self-supervised ViT with $`8\times8`$ patches. Source: Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Fig. 1.
- **Fig. 2 (p. 9651).** Diagram of the two-view student and teacher, the stop-gradient, the momentum update and the cross-entropy. Source: Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Fig. 2.
- **Fig. 3 (p. 9656).** Attention of different final-layer heads for the [CLS] query of a DINO ViT-S/8. Color distinguishes heads. Source: Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Fig. 3.
- **Fig. 4 (p. 9656).** Thresholded attention masks and their agreement with PASCAL VOC12 masks. Source: Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Fig. 4.
- **Fig. 5 (p. 9657).** ImageNet k-NN accuracy versus throughput at different patch sizes after 300 epochs. Source: Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Fig. 5.
- **Fig. S1 (Supplement §C).** Projection head with and without the normalized bottleneck. Source: Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Supplementary Material, Fig. 1.
- **Fig. S2 (Supplement §D).** Teacher and student k-NN performance during training and a comparison of teacher updates. Source: Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Supplementary Material, Fig. 2.
- **Fig. S3 (Supplement §D).** Teacher entropy and teacher–student divergence as centering and sharpening are varied. Source: Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Supplementary Material, Fig. 3.
- **Fig. S4 (Supplement §G).** Last-layer [CLS] attention maps from several heads, DINO beside a supervised model, on images from the COCO validation set. Source: Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Supplementary Material, Fig. 4.
- **Fig. S5 (Supplement §H).** A two-dimensional visualization of per-class ImageNet features after PCA and t-SNE. Source: Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Supplementary Material, Fig. 5.

## Key innovation

DINO makes the cross-view agreement of centered, sharpened teacher probabilities the self-supervised task. The teacher is learned in the same run as the student. It receives only global crops, creating a local-to-global target when the student sees a local crop (§3.1). This setup also works with ResNet-50. The ViT experiments demonstrate strong nearest-neighbor classification and visible object-related attention (§4).

## Lineage

**Grew out of**

- [Knowledge distillation (the 2015 paper)](src-knowledge-distillation-2015.md) (`hinton2015distilling`; method). For: DINO, a simple self-supervised method that can be interpreted as knowledge distillation with no labels. Kept: a student network is trained to match the softened output distribution of a teacher network with a cross-entropy loss. Changed: no labels and no teacher trained beforehand: the teacher is built during training from past versions of the student. “Our work builds on this relation and extends knowledge distillation to the case where no labels are available.” (PDF p. 3)
- Anil, 2018, Large scale distributed neural network training through online distillation (codistillation) (`anil2018codistillation`; idea; no page here). For: DINO, a simple self-supervised method that can be interpreted as knowledge distillation with no labels. Kept: Two networks of the same design, a teacher and a student, and the student learns to match the teacher while both are still in training. Changed: The teacher does not learn from the student in turn; its weights are a slowly moving average of those of the student. “Finally, our work is also related to codistillation \[1\] where ... student and teacher have the same architecture and use distil- ... lation during training.” (PDF p. 3)
- [MoCo](src-moco-2019.md) (`he2020moco`; method). For: DINO, a simple self-supervised method that can be interpreted as knowledge distillation with no labels. Kept: the momentum encoder: a second network whose weights are a moving average of the first. Changed: it serves as the teacher whose output is predicted; there is no queue and no contrastive loss. “DINO, simplifies self-supervised training by directly predicting the output of a teacher network—built with a momentum encoder—by using a standard cross-entropy loss.” (PDF p. 2)
- [ViT](src-vit-2020.md) (`dosovitskiy2021vit`; method). For: Vision Transformers trained without labels by DINO (ViT-Small, ViT-Base), the models built to show the synergy between DINO and ViTs. Kept: the Vision Transformer architecture, unchanged: an image is cut into patches that are treated as a sequence. Changed: trained without labels by DINO instead of with labels; smaller patches are studied. “We show the synergy between DINO and ViTs by achieving 80.1% top-1 on ImageNet in linear evaluation with ViT-Base.” (PDF p. 1)
- [BYOL](src-byol-2020.md) (`grill2020byol`; method). For: DINO, a simple self-supervised method that can be interpreted as knowledge distillation with no labels. Kept: one network learns to match the output that a slowly averaged copy of itself gives for another view of the same image, without comparing different images. Changed: another loss (cross-entropy on softmax outputs), no extra predictor, so that both networks have the same architecture, and centering and sharpening of the teacher output against collapse. “Our approach takes its inspiration from BYOL but operates with a different similarity matching” (PDF p. 2)
- Xie, 2020, Self-training with noisy student improves ImageNet classification (`xie2020noisystudent`; idea; no page here). For: DINO, a simple self-supervised method that can be interpreted as knowledge distillation with no labels. Kept: the connection between self-training and knowledge distillation: the soft outputs of a teacher network can serve as training targets for images that have no labels. Changed: there are no labels at all, where self-training starts from a small set of labelled images; distillation itself becomes the self-supervised training objective. “Xie ... \[62\] have recently shown that distillation could be used to propagate soft pseudo-labels to unlabelled data in a self-training pipeline, drawing an essential connection between self-training and knowledge distillation.” (PDF p. 3)

**Line of research**

- Self-supervised training of image networks (SwAV, SimSiam, SimCLR, BYOL, MoCo): the overall structure of two networks that see different views of one image; DINO says that it shares it with these works. BYOL is also named on its own, as the work from which DINO takes its inspiration.

**Source not named**

- Centering and sharpening of the teacher output, the means against collapse named in the introduction: no source given.
- The use of small image patches with ViTs: offered as a finding of the study, no source given.

**Led to**

- [DINOv2](src-dinov2-2023.md) (method)

## Connections

- [src-byol-2020](src-byol-2020.md) (builds-on) BYOL: DINO takes its inspiration from BYOL, in which one network learns to predict the output of a second one that is a slow average of the first. DINO matches the outputs with another loss and has no extra predictor, so that both networks have the same architecture.
- [src-knowledge-distillation-2015](src-knowledge-distillation-2015.md) (builds-on) Knowledge distillation (the 2015 paper): DINO extends knowledge distillation, in which a smaller model learns from a trained model’s class probabilities, to training without labels. It builds its teacher during training from earlier versions of the student.
- [src-moco-2019](src-moco-2019.md) (builds-on) MoCo: DINO uses the momentum encoder of MoCo, a second network whose weights are a moving average of the first, as the teacher whose output the student has to predict. It has neither MoCo's queue of examples nor its contrastive loss.
- [src-vit-2020](src-vit-2020.md) (builds-on) ViT: The paper builds its label-free vision models by training Vision Transformers with DINO. It keeps the original architecture, which processes image patches as a sequence.
- [src-bert-2018](src-bert-2018.md) (uses) BERT: The success of self-supervised pretraining in language models such as BERT is a motive for DINO. As in BERT and ViT, an extra learnable token gathers information from the whole input; DINO attaches its output head there.
- [src-deit-2020](src-deit-2020.md) (uses) DeiT: DINO follows DeiT’s Vision Transformer implementation and tests its method on DeiT’s small architecture. It also follows DeiT’s protocol for further training on downstream tasks.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: Beside Vision Transformers, DINO is tried on the convolutional network ResNet-50, which shows that the method also works in the standard setting and does not depend on one kind of network.
- [src-swav-2020](src-swav-2020.md) (uses) SwAV: DINO takes multi-crop training from SwAV: small crops of an image are used beside large ones, and in DINO only the large ones pass through the teacher. Instead of SwAV's clustering, centering and sharpening the teacher output prevent trivial solutions.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: The Vision Transformer that DINO trains processes its input tokens with the standard Transformer described by Vaswani and colleagues.
- [src-barlow-twins-2021](src-barlow-twins-2021.md) (compares-with) Barlow Twins: Barlow Twins is one of the self-supervised methods with which DINO is compared. It makes the outputs for distorted versions of an image similar while reducing the redundancy between the components of the output; DINO lets a student predict a teacher's output.
- [src-simclr-2020](src-simclr-2020.md) (compares-with) SimCLR: SimCLR is one of the self-supervised methods with which DINO is compared. The paper says that both share the same overall structure; SimCLR trains with a contrastive loss, which DINO does not use.
- [src-simsiam-2021](src-simsiam-2021.md) (compares-with) SimSiam: DINO processes different views of the same image, omits SimSiam’s predictor and updates a teacher by averaging student weights over time. SimSiam processes its two views with the same encoder.
- [contrastive-learning](../concepts/contrastive-learning.md) (contrasts-with) Contrastive learning: DINO trains a network to predict the output of a teacher network and uses no contrastive loss. The contrastive approach that the paper discusses instead compares the features of a large number of images at the same time.
- [data-augmentation](../concepts/data-augmentation.md) (applies) Data augmentation: DINO uses colour changes, blurring and cropping to vary its training images. The student network sees all crops and the teacher sees only the larger views, and the paper identifies training with multiple crops as one ingredient in good nearest-neighbour classification performance.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: To test DINO on later tasks, the study trains the networks further and compares them with networks of the same architecture initially trained on labelled images.
- [src-dinov2-2023](src-dinov2-2023.md) (led-to) DINOv2: A later paper whose core contribution grew out of this one.
- [src-ijepa-2023](src-ijepa-2023.md) (later-work) I-JEPA: A later paper that sets itself beside this work.
- [src-mae-2021](src-mae-2021.md) (later-work) MAE: A later paper that sets itself beside this work.

## Common confusions

- **Self-supervised versus contrastive.** DINO is [self-supervised](../concepts/self-supervised-learning.md), and it is compared with contrastive methods such as [MoCo](src-moco-2019.md). It is not a [contrastive](../concepts/contrastive-learning.md) method itself: the authors state that they “do not have a queue nor a contrastive loss” (§3.1). Its loss compares only views of the same image (Eq. 3), and, with the momentum teacher in place, centering and sharpening keep the outputs from collapsing.
- **Self-distillation versus ordinary knowledge distillation.** Ordinary distillation starts from a teacher that is already trained, often to compress it into a smaller network. DINO has no such teacher. It builds one from past versions of the student, and both have the same architecture (§§2, 3.1).
- **Attention map versus trained segmentation output.** Main Fig. 4 thresholds existing attention maps and compares them to reference masks. The training objective matches outputs across views and has no mask targets.
- **Unlabeled pretraining versus labeled evaluation.** DINO learns its backbone from unlabeled images. ImageNet k-NN evaluation uses the labels of its stored neighbors, and the linear classifier uses labels during its own training.
- **Crop size versus patch size.** A crop defines the view passed into a network. A ViT patch defines the spatial unit of tokenization within that view. Shorter patch sides increase the token count, raise memory use and lower throughput (Table 1, §§4.1, 5).
- **Center versus teacher weights.** The center tracks the average of teacher logits. The momentum teacher tracks the student's weights. Each has its own rate, $`m`$ for the center and $`\lambda`$ for the teacher (Algorithm 1 and Eq. 4).
- **Momentum teacher versus SGD momentum.** “Momentum” here means a slow average of network weights, which the paper also calls a momentum encoder. It is not the momentum term of an optimizer. Symbols differ between papers: $`m`$ is the rate of the encoder average in [MoCo](src-moco-2019.md), and $`\tau`$ is the rate of the target average in [BYOL](src-byol-2020.md), where DINO uses $`\tau`$ for temperatures.

## Glossary terms

- **Self-distillation.** A training objective in which a model learns from targets produced by a teacher derived during training from the student.
- **Momentum teacher (or momentum encoder).** Teacher with weights updated by an exponential moving average of student weights.
- **Centering and sharpening.** Subtract a running teacher-output center, then apply a softmax with a low teacher temperature to concentrate the target distribution.
- **Collapse.** A representation that gives the same output across inputs, including a uniform target or one dominated by a single coordinate in this study.
- **Weighted k-NN.** A labeled prediction based on similarity-weighted votes of neighboring frozen features.
- **Multi-crop.** Sample several views at different sizes from one input image.

## Quotes

- “our teacher is dynamically built during training” — main §2, p. 9652.
- “only the global views are passed through the teacher” — main §3.1, p. 9652.

## Open Questions

- What teacher update rules improve on the momentum and previous-epoch alternatives compared in Supplement §D?
- Why does adding local crops to the BYOL configuration help early and then hurt in the experiments in Supplement §E?
- How far do the spatial properties of the features transfer to segmentation tasks with limited annotations (§6)?
