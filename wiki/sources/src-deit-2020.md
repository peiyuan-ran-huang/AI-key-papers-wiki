---
title: "Training data-efficient image transformers & distillation through attention"
type: source
tags: [CV, ViT, supervised-learning, distillation, image-classification]
created: 2026-11-28
last_updated: 2026-11-28
status: draft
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
lineage: []
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Training data-efficient image transformers & distillation through attention (2021)

## TL;DR

DeiT shows that a Vision Transformer trained on labeled ImageNet-1k with a tuned training recipe can reach 83.1% single-crop top-1 accuracy without external training data. A second learned token receives supervision from a teacher and exchanges information with the image patches and class token through self-attention. The strongest distilled configuration reports 85.2% top-1 after 1000 epochs and fine-tuning to 384 pixels (Table 5).

## 🎓 For the newcomer

- **Intuition.** Give the same image to a teacher and a student. The student's usual summary of the image learns from the dataset label, while a second summary learns from the teacher's decision. The summaries can exchange information while the student is learning. At prediction time the student can combine both summaries on its own.
- **Prerequisites.** [self-attention](../concepts/self-attention.md) (uses) for information exchange between tokens, [data-augmentation](../concepts/data-augmentation.md) (uses) for varied views of the same training image, and [src-knowledge-distillation-2015](src-knowledge-distillation-2015.md) (compares-with) for learning from another model's outputs.
- **Analogy.** Think of a trainee reading a scan with two checklists, one trained from the recorded diagnosis and one by matching an experienced reader's judgments on the same view. The trainee can consult both checklists without the reader on duty. This illustrates the separate sources of supervision. The model's two learned vectors are internal summaries.
- **Why it mattered.** The paper gave a concrete ImageNet-only recipe for training the ViT family and showed how a convolutional teacher could supervise a Transformer student that would run as a stand-alone classifier.

## Background

The published ViT results motivating this paper used large external datasets such as JFT-300M. DeiT asks how far a ViT-style student can get on ImageNet-1k with improved supervised training and a different way to use a teacher. The analytical source is the ICML proceedings article, PMLR 139, pp. 10347–10357, together with its publisher companion PDF (Tables 8–10). The local basename retains the 2020 preprint debut. The title, venue and year here follow the 2021 proceedings edition.

## Method

**Image Transformer (§3, §5.1, Table 1).** A $`224\times224`$ RGB image is split into $`16\times16`$ patches. Linear patch embeddings, positional embeddings and a learned class token feed 12 Transformer layers. The Base, Small and Tiny models have embedding dimensions 768, 384 and 192, with 12, 6 and 3 attention heads respectively, each of dimension 64. DeiT-B shares the ViT-B backbone design and uses a linear pretraining classifier in place of the ViT MLP head. Higher-resolution fine-tuning keeps the patch size and interpolates the position embeddings for the new grid.

**Two axes of distillation (§4).** Let $`Z_t`$ and $`Z_s`$ be the teacher and student logits, $`y`$ the dataset label and $`\psi`$ the softmax. For the one-head classical soft-distillation setup, Eq. (2) prints

```math
\mathcal{L}_{\mathrm{global}}
=(1-\lambda)\mathcal{L}_{\mathrm{CE}}(\psi(Z_s),y)
+\lambda\tau^2\mathrm{KL}(\psi(Z_s/\tau),\psi(Z_t/\tau)).
```

The hard-label variant takes $`y_t=\arg\max_c Z_t(c)`$ and in Eq. (3) weights the cross-entropies to $`y`$ and $`y_t`$ by $`1/2`$ each. A teacher decision can change with the augmentation of the same image. Section 4 specifies label smoothing $`\varepsilon=0.1`$ when using true labels and leaves the teacher pseudo-labels unsmoothed. Table 3 separately marks the one-head soft and hard comparison rows as teacher-supervised without ground-truth supervision. That table label is preserved below with the objectives above attributed to §4.

**Distillation token and late fusion (§4, Fig. 2).** The token-based model appends a learned distillation token alongside the class and patch tokens. Both learned tokens participate in the same self-attention layers and update through backpropagation. The class head takes supervision from $`y`$ and the distillation head from the teacher's hard decision. At test time the default late-fusion rule adds their softmax outputs and predicts from the sum. For higher-resolution fine-tuning with distillation, §4 uses true labels and predictions from a teacher at the target resolution.

**ImageNet-1k training (§6, Supplement Table 9).** DeiT-B uses AdamW, batch size 1024, weight decay 0.05, 5 warmup epochs and cosine decay, with initial learning-rate scaling $`0.0005\times\mathrm{batchsize}/512`$. The recipe combines repeated augmentation, RandAugment, Mixup, CutMix, random erasing and stochastic depth. The default excludes dropout and gradient clipping. The 224→384 stage uses bicubic interpolation of patch positions before fine-tuning. The paper calls its repeated-augmentation schedule 300 epochs for comparison to runs without repeated augmentation, and §5.2 footnote 2 describes it as 100 epochs that are each three times longer.

## Results

**Distillation comparison (Table 3).** ImageNet-1k top-1 accuracy (%) after the 300-epoch pretraining schedule. The last three rows use the two-token architecture and differ in which head or heads supply the test-time scores. Supervision labels are as printed in Table 3.

| Training or readout | True label | Teacher | Ti 224 | S 224 | B 224 | B ↑384 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| No distillation | ✓ | — | 72.2 | 79.8 | 81.8 | 83.1 |
| Usual distillation | ✗ | Soft | 72.2 | 79.8 | 81.8 | 83.2 |
| Hard distillation | ✗ | Hard | 74.3 | 80.9 | 83.0 | 84.0 |
| Class embedding | ✓ | Hard | 73.9 | 80.9 | 83.0 | 84.2 |
| Distillation embedding | ✓ | Hard | 74.6 | 81.1 | 83.1 | 84.4 |
| Class + distillation | ✓ | Hard | 74.5 | 81.2 | 83.4 | 84.5 |

Late fusion has the highest reported score in the S and B columns. At Ti 224 the distillation head alone reaches 74.6%, against 74.5% for fusion. In Table 2 the default RegNetY-16GF teacher reaches 82.9% and its DeiT-B student gets 83.0% at pretraining resolution and 84.0% after 384 fine-tuning. With the DeiT-B teacher (81.8%) the student instead gets 81.9% and 83.1%. The paper reports that RegNet teachers were trained with SGD and otherwise similar training. Table 4 gives the fraction of predictions that differ from the RegNetY teacher as 0.112 for the class head, 0.100 for the distillation head and 0.102 for their fusion. This measures prediction agreement. Section 5.2 treats the transfer of convolutional inductive bias as an explanation that is difficult to establish formally.

**Accuracy and throughput (Table 5, selected rows).** ImageNet top-1 uses the validation set. ImageNet Real and ImageNet V2 matched frequency are separate evaluations as listed in the table. Section 5.3 measures throughput on one 16 GB V100 at the largest fitting batch size, with timing averaged over 30 runs.

| Model | Epochs | Input | Images/s | ImageNet | Real | V2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RegNetY-16GF | — | 224 | 334.7 | 82.9 | 88.1 | 72.4 |
| DeiT-B | 300 | 224 | 292.3 | 81.8 | 86.7 | 71.5 |
| DeiT-B ↑384 | 300 | 384 | 85.9 | 83.1 | 87.7 | 72.4 |
| DeiT-B distilled | 300 | 224 | 290.9 | 83.4 | 88.3 | 73.2 |
| DeiT-B distilled ↑384 | 300 | 384 | 85.8 | 84.5 | 89.0 | 74.8 |
| DeiT-B distilled | 1000 | 224 | 290.9 | 84.2 | 88.7 | 73.9 |
| DeiT-B distilled ↑384 | 1000 | 384 | 85.8 | 85.2 | 89.3 | 75.2 |

Section 5.2 separately reports 84.15% for ViT-B using JFT-300M pretraining and fine-tuning at 384, and 88.55% for ViT-H using JFT-300M and fine-tuning at 512. Supplement Table 10 uses fixed batch sizes and precision. At batch size 32 in FP32 it lists 303.9 images/s and 579.2 MB GPU memory for DeiT-B distilled, and 89.3 images/s and 1693.7 MB for its ↑384 counterpart. Section 6 reports 53 hours on one 8-GPU node or 37 hours on two nodes for a typical 300-epoch DeiT-B run, and 20 hours on 8 GPUs for the optional 25-epoch fine-tuning at 384.

**Transfer (Table 6, selected rows).** The models are pretrained on ImageNet and fine-tuned on the downstream benchmarks. Supplement Table 8 gives the train/evaluation sizes and class counts. For example, the ImageNet row gives 1,281,167 training images, 50,000 evaluation images under the table's “Test size” heading, and 1000 classes. The iNaturalist 2018 and 2019 rows give 437,513 / 24,426 / 8,142 and 265,240 / 3,003 / 1,010, respectively. Scores (%) from Table 6 follow.

| Model | CIFAR-10 | CIFAR-100 | Flowers | Cars | iNat-18 | iNat-19 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EfficientNet-B7 | 98.9 | 91.7 | 98.8 | 94.7 | — | — |
| DeiT-B | 99.1 | 90.8 | 98.4 | 92.1 | 73.2 | 77.7 |
| DeiT-B distilled ↑384 | 99.2 | 91.4 | 98.9 | 93.9 | 80.1 | 83.0 |

The ImageNet entry for the last row is 84.4 in Table 6. The corresponding model label in the 300-epoch block of Table 5 carries 84.5. Section 5.4 also reports a separate CIFAR-10 experiment with no ImageNet pretraining. After resizing the images to $`224\times224`$ and training for schedules up to 7200 epochs, top-1 is 98.0% for RegNetY-16GF, 97.5% for DeiT-B and 98.5% for distilled DeiT-B.

**Training ablations (Table 7).** The default yields $`81.8\pm0.2`$ at 224 and $`83.1\pm0.1`$ after fine-tuning at 384. Removing repeated augmentation yields 76.5 and 77.4. Replacing AdamW with SGD at pretraining yields 74.5 and 77.3, while replacing it only at fine-tuning yields 81.8 and 83.1. The table holds the other hyperparameters fixed as specified and flags failed training for some removals. These are comparisons under the paper's tested recipe.

## Figures

[figure-extract-deferred] Figure descriptions follow the captions in the proceedings PDF. Raster extraction is deferred.

Source — Touvron et al. (2021), *Training data-efficient image transformers & distillation through attention*, Figs. 1–3.

- **Fig. 1.** Compares ImageNet top-1 accuracy with V100 throughput for models trained without external data.
- **Fig. 2.** Shows the learned distillation token interacting with class and patch tokens through self-attention and receiving supervision from the teacher's hard prediction.
- **Fig. 3.** Plots ImageNet-1k top-1 accuracy against training epochs. The caption reports that the model without distillation saturates after 400 epochs.

## Key innovation

The training recipe tests what a stand-alone ViT can learn from labeled ImageNet alone. The distillation design adds a second supervised readout within the same token sequence. Its supervision can change the shared representation through the attention layers while each head keeps a separate target.

## Lineage

- **Architectural constituent — Dosovitskiy et al.** Sections 1 and 3 explicitly name ViT as the architecture the authors build upon. Section 5.1 specifies that the DeiT backbone retains the design while the paper changes the training strategy and adds the optional token; it trains the model itself. ViT is the instantiated architectural constituent under ADR 0024.
- **Distillation reference and comparator — Hinton et al.** Sections 2 and 4 cite Hinton for the distillation paradigm and the soft-label recipe. Section 4 introduces hard-label and token-based variants of the training strategy, with the Hinton and Wei references attached to the soft-distillation comparator.
- **Training ingredients.** PyTorch and timm supply implementation tools (§6). The FixEfficientNet procedure supplies the large-resolution schedule, regularization and optimization settings, with DeiT keeping its training-time augmentation (§6). RegNetY-16GF supplies hard decisions as the default teacher (§5.2).

## Connections

- [src-vit-2020](src-vit-2020.md) (uses) — the architecture used for patch tokens, the class token and the Transformer encoder.
- [src-knowledge-distillation-2015](src-knowledge-distillation-2015.md) (compares-with) — the soft-target reference preceding the hard decision and separate distillation token.
- [src-efficientnet-2019](src-efficientnet-2019.md) (compares-with) — a convolutional comparison for the throughput–accuracy trade-off and downstream transfer.
- [transfer-learning](../concepts/transfer-learning.md) (uses) — evaluates after fine-tuning the ImageNet-pretrained model on other classification datasets.

## Common confusions

- **Hard target and second token.** Hard versus soft describes what the teacher supplies. One versus two output tokens describes how the student receives the supervision.
- **Attention-mediated learning and attention-map supervision.** The tokens interact through the student's self-attention. The teacher supplies its class prediction.
- **Teacher and inference head.** Late fusion combines the student's two heads. The trained student produces both outputs without running the teacher.
- **Data efficiency and label efficiency.** The headline ImageNet setup uses ImageNet-1k labels without external pretraining data. The comparison varies the training recipe and access to external data.
- **Number of epochs and resolution.** The 85.2% result uses a longer training schedule and large-resolution fine-tuning. The same table reports 84.5% for the corresponding 300-epoch row.

## Glossary terms

- **Distillation token** — learned student input token whose output embedding feeds the classifier supervised by the teacher.
- **Hard pseudo-label** — the teacher's highest-scoring class for the augmented image.
- **Late fusion** — sum of the two classifiers' softmax outputs for prediction.
- **Repeated augmentation** — exposing the model to several independently augmented versions of a training example within the training protocol.

## Quotes

- “Both tokens interact in the transformer through attention.” — §1, main PDF page 2.
- “the performance saturates with longer schedules” — §5.2, main PDF page 6, referring to DeiT-B without distillation.

## Open Questions

- How much of the teacher-architecture effect survives when the teachers are matched for accuracy, training budget and augmentation? Table 2 compares different architectures at different accuracies.
- What would a controlled comparison of the two heads at 1000 epochs show? Table 3 isolates the readouts in the 300-epoch setting, while Table 5 reports the longer-schedule fused model.
- Would the same training choices hold under less varied, domain-specific data? The CIFAR-10 scratch experiment in §5.4 controls repeated exposure approximately, with a different image population.

