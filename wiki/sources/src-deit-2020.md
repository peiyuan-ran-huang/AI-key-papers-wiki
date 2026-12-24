---
title: "Training data-efficient image transformers & distillation through attention"
type: source
tags: [CV, ViT, supervised-learning, distillation, image-classification]
created: 2026-11-28
last_updated: 2026-12-24
status: cross-verified
sources: [touvron2021deit]
citation_key: touvron2021deit
url: https://proceedings.mlr.press/v139/touvron21a.html
year: 2021
venue: ICML 2021
category: cv
architecture_family: transformer
paradigm: supervised
task: image-classification
key_innovation: "Train a ViT on ImageNet-1k alone and add a learned token that receives its own teacher-supervised objective while sharing self-attention with the class and patch tokens."
lineage: [hinton2015distilling, dosovitskiy2021vit]
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 65266e44 + Claude FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all six chunks CLEAN, report _meta/audit-reports/2026-12-17-0420-src-deit-2020.md
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Training data-efficient image transformers & distillation through attention (2021)

## TL;DR

DeiT shows that a Vision Transformer trained on labeled ImageNet-1k with a tuned training recipe can reach 83.1% single-crop top-1 accuracy, after fine-tuning at 384 pixels, without external training data. A second learned token receives supervision from a teacher and exchanges information with the image patches and class token through self-attention. The strongest distilled configuration reports 85.2% top-1 after 1000 epochs and fine-tuning to 384 pixels (Table 5).

## 🎓 For the newcomer

- **Intuition.** Give the same image to a teacher and a student. The student's usual summary of the image learns from the dataset label, while a second summary learns from the teacher's decision. The summaries can exchange information while the student is learning. At prediction time the student can combine both summaries on its own.
- **Prerequisites.** [Self-attention](../concepts/self-attention.md) for information exchange between tokens, [the Vision Transformer (ViT)](src-vit-2020.md) for image patches as tokens and for the class token, [data augmentation](../concepts/data-augmentation.md) for varied views of the same training image, and [knowledge distillation](src-knowledge-distillation-2015.md) for learning from another model's outputs.
- **Analogy.** Think of a trainee reading a scan with two checklists, one trained from the recorded diagnosis and one by matching an experienced reader's judgments on the same view. The trainee can consult both checklists without the reader on duty. This illustrates the separate sources of supervision. The model's two learned vectors are internal summaries.
- **Why it mattered.** The paper gave a concrete ImageNet-only recipe for training the ViT family and showed how a convolutional teacher could supervise a Transformer student that would run as a stand-alone classifier.

## Background

The published ViT results motivating this paper used large external datasets such as JFT-300M. Section 1 quotes the conclusion of [the ViT paper](src-vit-2020.md) that vision transformers “do not generalize well when trained on insufficient amounts of data”. DeiT keeps the architecture and changes the training. It asks how far a ViT-style student can get on ImageNet-1k with improved supervised training and a different way to use a teacher. The analytical source is the ICML proceedings article, PMLR 139, pp. 10347–10357, together with its publisher companion PDF (Tables 8–10). The local basename retains the 2020 preprint debut. The title, venue and year here follow the 2021 proceedings edition.

## Method

**Image Transformer (§3, §5.1, Table 1).** A $`224\times224`$ RGB image is split into $`16\times16`$ patches. Linear patch embeddings, positional embeddings and a learned class token feed 12 Transformer layers. The Base, Small and Tiny models have embedding dimensions 768, 384 and 192, with 12, 6 and 3 attention heads respectively, each of dimension 64. DeiT-B shares the ViT-B backbone design and uses a linear pretraining classifier in place of the ViT MLP head. Higher-resolution fine-tuning keeps the patch size and interpolates the position embeddings for the new grid.

**Two axes of distillation (§4).** Let $`Z_t`$ and $`Z_s`$ be the teacher and student logits, $`y`$ the dataset label, $`\psi`$ the softmax, $`\tau`$ the distillation temperature and $`\lambda`$ the coefficient that balances the two losses. For the one-head classical soft-distillation setup, Eq. (2) prints

```math
\mathcal{L}_{\mathrm{global}}
=(1-\lambda)\mathcal{L}_{\mathrm{CE}}(\psi(Z_s),y)
+\lambda\tau^2\mathrm{KL}(\psi(Z_s/\tau),\psi(Z_t/\tau)).
```

Section 6 gives $`\tau=3.0`$ or $`\tau=1.0`$ and $`\lambda=0.1`$ as the typical values for this soft variant. The hard-label variant takes $`y_t=\arg\max_c Z_t(c)`$ and in Eq. (3) weights the cross-entropies to $`y`$ and $`y_t`$ by $`1/2`$ each. A teacher decision can change with the augmentation of the same image. Section 2 explains why that matters. A crop can cut the labelled object out of the picture, so the dataset label no longer fits, while the teacher's supervision takes the effect of the augmentation into account. Section 4 specifies label smoothing $`\varepsilon=0.1`$ when using true labels and leaves the teacher pseudo-labels unsmoothed. Table 3 separately marks the one-head soft and hard comparison rows as teacher-supervised without ground-truth supervision. That table label is preserved below with the objectives above attributed to §4.

**Distillation token and late fusion (§4, Fig. 2).** The token-based model appends a learned distillation token alongside the class and patch tokens. Both learned tokens participate in the same self-attention layers and update through backpropagation. The class head takes supervision from $`y`$ and the distillation head from the teacher's hard decision. At test time the default late-fusion rule adds their softmax outputs and predicts from the sum. For higher-resolution fine-tuning with distillation, §4 uses true labels and predictions from a teacher at the target resolution.

**ImageNet-1k training (§6, Supplement Table 9).** DeiT-B uses AdamW, batch size 1024, weight decay 0.05, 5 warmup epochs and cosine decay, with initial learning-rate scaling $`0.0005\times\mathrm{batchsize}/512`$. The recipe combines repeated augmentation, RandAugment, Mixup, CutMix, random erasing and stochastic depth. The default excludes dropout and gradient clipping. The paper ties this recipe to a need of the model. It says that transformers require more data than models with more built-in priors, such as convolutions, so it relies on extensive data augmentation, and almost all the augmentation methods it evaluated proved useful. It also calls transformers relatively sensitive to initialization, with some of the tested options not converging, and sensitive to the optimization hyper-parameters (§6). The 224→384 stage uses bicubic interpolation of patch positions before fine-tuning. The paper calls its repeated-augmentation schedule 300 epochs for comparison to runs without repeated augmentation, and §5.2 footnote 2 describes it as 100 epochs that are each three times longer. The paper builds this recipe on the timm library, whose own training procedure improved ViT-B from 77.91% to 79.35% top-1 on ImageNet-1k (§6, footnote 3).

## Results

**Distillation comparison (Table 3).** ImageNet-1k top-1 accuracy (%) after the 300-epoch pretraining schedule. The last three rows use the two-token architecture and differ in which head or heads supply the test-time scores. Supervision labels are as printed in Table 3.

| Training or readout | True label | Teacher | Ti 224 | S 224 | B 224 | B ↑384 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| No distillation | ✓ | ✗ | 72.2 | 79.8 | 81.8 | 83.1 |
| Usual distillation | ✗ | Soft | 72.2 | 79.8 | 81.8 | 83.2 |
| Hard distillation | ✗ | Hard | 74.3 | 80.9 | 83.0 | 84.0 |
| Class embedding | ✓ | Hard | 73.9 | 80.9 | 83.0 | 84.2 |
| Distillation embedding | ✓ | Hard | 74.6 | 81.1 | 83.1 | 84.4 |
| Class + distillation | ✓ | Hard | 74.5 | 81.2 | 83.4 | 84.5 |

Late fusion has the highest reported score in the S and B columns. At Ti 224 the distillation head alone reaches 74.6%, against 74.5% for fusion. In Table 2 the default RegNetY-16GF teacher reaches 82.9% and its DeiT-B student gets 83.0% at pretraining resolution and 84.0% after 384 fine-tuning. With the DeiT-B teacher (81.8%) the student instead gets 81.9% and 83.1%. Teacher accuracy alone does not account for this gap. The RegNetY-8GF teacher reaches 81.7%, almost the same as DeiT-B, and its student gets 82.7% and 83.8%. The Table 2 caption concludes that image transformers learn more from a convnet than from another transformer with comparable performance. The paper reports that RegNet teachers were trained with SGD and otherwise similar training. Table 4 gives the fraction of predictions that differ from the RegNetY teacher as 0.112 for the class head, 0.100 for the distillation head and 0.102 for their fusion. This measures prediction agreement. Section 5.2 says that the convnet is a better teacher probably because the transformer inherits its inductive bias through distillation. Inductive bias means the assumptions an architecture builds in, such as the locality of a convolution. The same section adds that whether the student inherits it is difficult to answer formally.

**Accuracy and throughput (Table 5, selected rows).** ImageNet top-1 uses the validation set. ImageNet Real and ImageNet V2 matched frequency are separate evaluations as listed in the table. Section 5.3 measures throughput on one 16 GB V100 at the largest fitting batch size, with timing averaged over 30 runs. The caption says that the reported results are from the corresponding papers. A footnote marks the RegNetY rows as the authors' own teachers, trained with SGD. The rows therefore do not share one training recipe.

| Model | Epochs | Input | Images/s | ImageNet | Real | V2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RegNetY-16GF | — | 224 | 334.7 | 82.9 | 88.1 | 72.4 |
| EfficientNet-B4 | — | 380 | 349.4 | 82.9 | 88.0 | 72.3 |
| EfficientNet-B7 | — | 600 | 55.1 | 84.3 | — | — |
| ViT-B/16 | 300 | 384 | 85.9 | 77.9 | 83.6 | — |
| DeiT-B | 300 | 224 | 292.3 | 81.8 | 86.7 | 71.5 |
| DeiT-B ↑384 | 300 | 384 | 85.9 | 83.1 | 87.7 | 72.4 |
| DeiT-B distilled | 300 | 224 | 290.9 | 83.4 | 88.3 | 73.2 |
| DeiT-B distilled ↑384 | 300 | 384 | 85.8 | 84.5 | 89.0 | 74.8 |
| DeiT-B distilled | 1000 | 224 | 290.9 | 84.2 | 88.7 | 73.9 |
| DeiT-B distilled ↑384 | 1000 | 384 | 85.8 | 85.2 | 89.3 | 75.2 |

Section 5.3 compares the models on the trade-off between accuracy and throughput. On that measure it describes DeiT without distillation as slightly below EfficientNet, and says that the distilled model outperforms EfficientNet. The highest ImageNet accuracy in Table 5 belongs to a convnet, KDforAA-B8, with 85.8% at 25.2 images/s. Section 5.2 separately reports 84.15% for ViT-B using JFT-300M pretraining and fine-tuning at 384, and 88.55% for ViT-H using JFT-300M and fine-tuning at 512. Supplement Table 10 uses fixed batch sizes and precision. At batch size 32 in FP32 it lists 303.9 images/s and 579.2 MB GPU memory for DeiT-B distilled, and 89.3 images/s and 1693.7 MB for its ↑384 counterpart. Section 6 reports 53 hours on one 8-GPU node or 37 hours on two nodes for a typical 300-epoch DeiT-B run, and 20 hours on 8 GPUs for the optional 25-epoch fine-tuning at 384.

**Transfer (Table 6, selected rows).** The models are pretrained on ImageNet and fine-tuned on the downstream benchmarks. Supplement Table 8 gives the train/evaluation sizes and class counts. For example, the ImageNet row gives 1,281,167 training images, 50,000 evaluation images under the table's “Test size” heading, and 1000 classes. The iNaturalist 2018 and 2019 rows give 437,513 / 24,426 / 8,142 and 265,240 / 3,003 / 1,010, respectively. Scores (%) from Table 6 follow.

| Model | CIFAR-10 | CIFAR-100 | Flowers | Cars | iNat-18 | iNat-19 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EfficientNet-B7 | 98.9 | 91.7 | 98.8 | 94.7 | — | — |
| DeiT-B | 99.1 | 90.8 | 98.4 | 92.1 | 73.2 | 77.7 |
| DeiT-B distilled ↑384 | 99.2 | 91.4 | 98.9 | 93.9 | 80.1 | 83.0 |

The ImageNet entry for the last row is 84.4 in Table 6. The corresponding model label in the 300-epoch block of Table 5 carries 84.5. Section 5.4 also reports a separate CIFAR-10 experiment with no ImageNet pretraining. After resizing the images to $`224\times224`$ and training for schedules up to 7200 epochs, top-1 is 98.0% for RegNetY-16GF, 97.5% for DeiT-B and 98.5% for distilled DeiT-B. The paper equates the 7200 epochs with 300 ImageNet epochs, so that the network is fed a comparable number of images in total. It calls the results not as good as with ImageNet pre-training (98.5% against 99.1%), which it expects because the network has seen a much lower diversity.

**Training ablations (Table 7).** The default yields $`81.8\pm0.2`$ at 224 and $`83.1\pm0.1`$ after fine-tuning at 384. Removing repeated augmentation yields 76.5 and 77.4. Replacing AdamW with SGD at pretraining yields 74.5 and 77.3, while replacing it only at fine-tuning yields 81.8 and 83.1. Removing Mixup and CutMix together yields 75.8 and 76.7. Two further removals collapse the scores, to 4.3 and 0.1 without random erasing and to 3.4 and 0.1 without stochastic depth. The caption says that these models did not train well, possibly because the hyper-parameters were not adapted. It also says that the hyper-parameters, fixed according to Supplement Table 9, may be suboptimal. The table therefore compares variants of one tested recipe.

## Figures

[figure-extract-deferred] Figure descriptions follow the captions in the proceedings PDF. Raster extraction is deferred.

- **Fig. 1.** Compares ImageNet top-1 accuracy with V100 throughput for models trained without external data. Source: Touvron et al. (2021), *Training data-efficient image transformers & distillation through attention*, Fig. 1.
- **Fig. 2.** Shows the learned distillation token interacting with class and patch tokens through self-attention and receiving supervision from the teacher's hard prediction. Source: Touvron et al. (2021), *Training data-efficient image transformers & distillation through attention*, Fig. 2.
- **Fig. 3.** Plots ImageNet-1k top-1 accuracy of DeiT-B against training epochs. The curves compare usual (soft) distillation, hard distillation and the distillation token, the last also after higher-resolution fine-tuning. The caption reports that the model without distillation, a horizontal dotted line, saturates after 400 epochs. Source: Touvron et al. (2021), *Training data-efficient image transformers & distillation through attention*, Fig. 3.

## Key innovation

The training recipe tests what a stand-alone ViT can learn from labeled ImageNet alone. The distillation design adds a second supervised readout within the same token sequence. Its supervision can change the shared representation through the attention layers while each head keeps a separate target.

## Lineage

**Grew out of**

- [Knowledge distillation (the 2015 paper)](src-knowledge-distillation-2015.md) (`hinton2015distilling`; method). For: distillation procedure based on a distillation token. Kept: a student network is trained on the output of a strong teacher network. Changed: the student takes the teacher's hard decision as a label instead of its soft output, and learns it through an extra token that interacts with the other tokens by attention. “Knowledge Distillation (Hinton et al., 2015) refers to the training paradigm in which a student model leverages 'soft' labels coming from a strong teacher network.” (PDF p. 2)
- [ViT](src-vit-2020.md) (`dosovitskiy2021vit`; method). For: DeiT, data-efficient image transformers. Kept: the architecture: an image cut into patches that a transformer reads as a sequence of tokens, with a class token. Changed: the training (strong data augmentation and regularisation, ImageNet as the only training set), two smaller sizes, and an added distillation token. “We build upon the visual transformer architecture from Dosovitskiy et al. (2020) and improvements included in the timm library (Wightman, 2019).” (PDF p. 1)

## Connections

- [src-knowledge-distillation-2015](src-knowledge-distillation-2015.md) (builds-on) Knowledge distillation (the 2015 paper): In knowledge distillation, a student network learns from a teacher's soft scores. DeiT adapts this idea by training the output from an extra token to match the teacher's chosen label.
- [src-vit-2020](src-vit-2020.md) (builds-on) ViT: DeiT takes the Vision Transformer's architecture unchanged and alters how it is trained: ImageNet is the only training set, with strong data augmentation. It also adds a distillation token through which the network learns from a teacher network.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: DeiT gets its best results when it is trained with AdamW, a later version of the optimisation method Adam.
- [src-bert-2018](src-bert-2018.md) (uses) BERT: DeiT credits its class token, an extra input element from whose output the class is predicted, to language processing and cites BERT for it. Its new distillation token works in the same way but aims at the teacher's label.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: DeiT uses the Vision Transformer's image architecture, whose blocks follow the original Transformer design. Each block applies self-attention and then passes the result through a feed-forward network.
- [src-efficientnet-2019](src-efficientnet-2019.md) (compares-with) EfficientNet: DeiT compares its accuracy and speed on ImageNet with those of EfficientNet, a family of convolutional networks. It also compares how well the trained models adapt to other image datasets.
- [src-resnet-2015](src-resnet-2015.md) (compares-with) ResNet: DeiT compares accuracy and speed on ImageNet with convolutional networks including ResNet. It presents DeiT-S and DeiT-Ti as counterparts to ResNet-50 and ResNet-18, respectively.
- [transfer-learning](../concepts/transfer-learning.md) (applies) Transfer learning: Trained first on ImageNet alone, DeiT's networks are fine-tuned and tested on other image datasets, including photos of flowers and cars. They remain competitive on these new tasks.
- [image-network-designs](../comparisons/image-network-designs.md) (treated-in) Image network designs: Sets this work beside others on the same question.
- [src-blip-2022](src-blip-2022.md) (later-work) BLIP: A later paper that takes something from this work into its own.
- [src-dino-2021](src-dino-2021.md) (later-work) DINO: A later paper that takes something from this work into its own.
- [src-dinov2-2023](src-dinov2-2023.md) (later-work) DINOv2: A later paper that takes something from this work into its own.
- [src-swin-2021](src-swin-2021.md) (later-work) Swin Transformer: A later paper that sets itself beside this work.

## Common confusions

- **Distillation here and distillation as compression.** [Hinton et al.](src-knowledge-distillation-2015.md) transfer what a large model or an ensemble has learned into a smaller model. The default pair here is not a compression. The RegNetY-16GF teacher has 84M parameters and scores 82.9%. The distilled DeiT-B student has 87M and scores 83.4% (Table 5). The paper's motive is to induce a convolutional bias in the transformer (§2).
- **Distillation token and an extra class token.** A second token helps here because it has a different target. In a control with two class tokens trained on the same label, the two converged to the same vector (cosine similarity 0.999) and the extra token did not improve classification. The learned class and distillation tokens have an average cosine similarity of 0.06, and their embeddings reach 0.93 at the last layer (§5.2).
- **Hard target and second token.** Hard versus soft describes what the teacher supplies. One versus two output tokens describes how the student receives the supervision. Label smoothing is a third thing. It moves a small probability $`\varepsilon`$ from the true label to the other classes, with no teacher involved, although §2 says that a teacher's soft labels have a similar effect.
- **Attention-mediated learning and attention-map supervision.** The tokens interact through the student's self-attention. The teacher supplies its class prediction.
- **Teacher and inference head.** Late fusion combines the student's two heads. The trained student produces both outputs without running the teacher.
- **Data efficiency and label efficiency.** Data-efficient here means that no large external dataset is needed for pretraining. Label efficiency would mean learning from fewer labelled examples. The headline setup still trains on the labelled ImageNet-1k training set.
- **Two uses of fine-tuning.** The ↑384 rows continue training on ImageNet at a higher resolution. The transfer results in Table 6 adapt an ImageNet-pretrained model to another dataset, which is the sense used on the [fine-tuning](../concepts/fine-tuning.md) page.
- **Number of epochs and resolution.** The 85.2% result uses a longer training schedule and large-resolution fine-tuning. Table 5, which reports it, gives 84.5% for the corresponding 300-epoch row.

## Glossary terms

- **Class token** — learned vector placed alongside the patch tokens, whose final-layer output feeds the classifier supervised by the dataset label. ViT uses it too.
- **Distillation token** — learned student input token whose output embedding feeds the classifier supervised by the teacher.
- **Hard pseudo-label** — the teacher's highest-scoring class for the augmented image.
- **Late fusion** — sum of the two classifiers' softmax outputs for prediction.
- **Repeated augmentation** — showing several augmented versions of the same image within one epoch. With the 3 repetitions used here, an epoch covers one third of the images (§6).

## Quotes

- “Both tokens interact in the transformer through attention.” — §1, main PDF page 2.
- “the performance saturates with longer schedules” — §5.2, main PDF page 6, referring to DeiT-B without distillation.

## Knowledge Conflict

- **Fine-tuning resolution of the 88.55% ViT-H result.** Section 5.2 of this paper gives 512. [The ViT page](src-vit-2020.md) gives 518 for ViT-H/14 and 512 for ViT-L/16, as §4.1 of the ViT paper does. The ViT paper is the primary source for its own experiment, so 518 is the better supported value. The Results section keeps 512 as this paper's report.

## Open Questions

- How much of the teacher-architecture effect survives when the teachers are matched for optimizer and model size as well as accuracy? Table 2 holds one pair with nearly equal accuracy, DeiT-B at 81.8% and RegNetY-8GF at 81.7%, and the convnet teacher still gives the better student. The two differ in optimizer and in size (86M and 39M parameters).
- What would a controlled comparison of the two heads at 1000 epochs show? Table 3 isolates the readouts in the 300-epoch setting, while Table 5 reports the longer-schedule fused model.
- Would the same training choices hold under less varied, domain-specific data? The CIFAR-10 scratch experiment in §5.4 feeds the network a comparable number of images in total. It does not match how often each image recurs. Its 50,000 training images are therefore seen far more often than ImageNet images are.
