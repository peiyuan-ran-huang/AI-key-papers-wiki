---
title: "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"
type: source
tags: [CV, Swin, transformer, shifted-windows, image-classification, object-detection, semantic-segmentation]
created: 2026-11-28
last_updated: 2026-12-20
status: cross-verified
sources: [liu2021swin]
citation_key: liu2021swin
doi: "10.1109/ICCV48922.2021.00986"
year: 2021
category: cv
architecture_family: transformer
paradigm: supervised
task: image-classification; object-detection; semantic-segmentation
venue: ICCV 2021
key_innovation: "Alternate regular and shifted local self-attention windows within a hierarchy of patch resolutions."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (unknown authorship, dual route: ingest b74d2e72 + Claude FIX-1): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all six chunks CLEAN, report _meta/audit-reports/2026-12-17-0323-src-swin-2021.md
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Swin Transformer: Hierarchical Vision Transformer using Shifted Windows (2021)

## TL;DR

Swin Transformer builds a hierarchy of feature maps by merging neighboring image patches between stages. Within a stage, consecutive blocks alternate regular and shifted windows, so patches can exchange information across earlier window boundaries while each attention operation stays local. With fixed window size, the attention computation scales linearly in the number of patches.

## 🎓 For the newcomer

- **Intuition** — Imagine cutting an image into tiles. First let each tile's patches compare notes. Move the grid before the next round, so some patches that were separated by a line now share a tile. Between stages, merge nearby patches so later layers can work with a coarser picture.
- **Prerequisites** — [self-attention](../concepts/self-attention.md), [image patches as tokens in ViT](src-vit-2020.md), and [multi-resolution features in feature pyramid networks](src-fpn-2016.md).
- **Analogy** — In a spatial epidemiology study, summaries for small areas and larger districts answer different questions. Redrawing the small-area boundaries can put neighboring observations in the same group on a second pass. This analogy illustrates scale and boundary crossing. Swin learns feature vectors and attention weights from images.
- **Why it mattered** — The hierarchy supplies feature maps at several resolutions to detection and segmentation heads. The same backbone design can also feed an image-level classifier (main §§3.1, 4.1–4.3).

## Background

The paper identifies two design problems for vision. Visual structures vary in size, and dense tasks can need many more tokens than a low-resolution image classifier. The ViT architecture discussed in the paper uses one patch resolution and global self-attention. CNN backbones such as ResNet already provide several output scales. Earlier sliding-window attention gives different query pixels different sets of keys, which the authors identify as a source of memory-access overhead (main §§1–2, Fig. 1).

**Source edition** — The local main PDF is the CVF open-access accepted ICCV paper with printed pages 10012–10022. The IEEE record for the DOI has separate pagination. The local companion CVF supplement contains §§A1–A3. The section and table references below distinguish the main PDF from the supplement.

## Method

### Patch hierarchy

Split the RGB image of height $`H`$ and width $`W`$ into non-overlapping $`4\times4`$ patches. Flatten each patch's $`4\times4\times3=48`$ RGB values and project to dimension $`C`$. Stage 1 keeps the $`H/4\times W/4`$ grid. Between stages, patch merging concatenates the features of each $`2\times2`$ group, then projects from $`4C`$ to $`2C`$ at the first merge. Repeating the pattern gives stage resolutions $`H/4\times W/4`$, $`H/8\times W/8`$, $`H/16\times W/16`$, and $`H/32\times W/32`$, with channel widths $`C,2C,4C,8C`$ (main §3.1, Fig. 3).

| Variant | Stage 1 width $`C`$ | Blocks by stage | Heads by stage |
|---|---:|---|---|
| Swin-T | 96 | 2, 2, 6, 2 | 3, 6, 12, 24 |
| Swin-S | 96 | 2, 2, 18, 2 | 3, 6, 12, 24 |
| Swin-B | 128 | 2, 2, 18, 2 | 4, 8, 16, 32 |
| Swin-L | 192 | 2, 2, 18, 2 | 6, 12, 24, 48 |

The default window side is $`M=7`$, the query dimension per head is $`d=32`$, and the MLP expansion ratio is $`\alpha=4`$. Supplement Table 1 specifies the grids for $`224\times224`$ input and shows LayerNorm in the patch embedding and merging stages (main §3.3, Supplement §A1).

### Window attention

Regular window multi-head self-attention (W-MSA) computes attention within disjoint $`M\times M`$ windows. The next block uses shifted window multi-head self-attention (SW-MSA), offsetting the grid by $`(\lfloor M/2\rfloor,\lfloor M/2\rfloor)`$. Both blocks apply LayerNorm before attention and before a two-layer GELU MLP, with a residual connection after each module. In the paper's notation (main §3.2, Eq. 3):

```math
\begin{aligned}
\hat{\mathbf z}^{l} &= \mathrm{W\!-\!MSA}(\mathrm{LN}(\mathbf z^{l-1})) + \mathbf z^{l-1},\\ 
\mathbf z^{l} &= \mathrm{MLP}(\mathrm{LN}(\hat{\mathbf z}^{l})) + \hat{\mathbf z}^{l},\\ 
\hat{\mathbf z}^{l+1} &= \mathrm{SW\!-\!MSA}(\mathrm{LN}(\mathbf z^{l})) + \mathbf z^{l},\\ 
\mathbf z^{l+1} &= \mathrm{MLP}(\mathrm{LN}(\hat{\mathbf z}^{l+1})) + \hat{\mathbf z}^{l+1}.
\end{aligned}
```

For an $`h\times w`$ patch grid of channel width $`C`$, the paper gives $`\Omega(\mathrm{MSA})=4hwC^2+2(hw)^2C`$ and $`\Omega(\mathrm{W\!-\!MSA})=4hwC^2+2M^2hwC`$, excluding softmax. With $`M`$ and $`C`$ fixed, local attention has linear complexity in $`hw`$. The shift connects patches from neighboring earlier windows. A cyclic shift toward the top-left keeps the regular number of batched windows. A mask restricts attention to the intended sub-windows at wrapped borders, and the reverse shift restores positions. Bottom-right padding is used when needed for divisibility (main §3.2, Eqs. 1–3, n. 4, Figs. 2 and 4).

Per head, the attention output is $`\mathrm{SoftMax}(QK^\top/\sqrt{d}+B)V`$. The bias $`B`$ is indexed by the two-dimensional offset between token positions using a learned $`(2M-1)\times(2M-1)`$ table $`\hat B`$. Bicubic interpolation can initialize the table for a new window size. The default implementation uses relative bias without adding absolute input position embeddings (main §3.2, Eq. 4).

### Experimental protocols

- **ImageNet-1K** — The paper lists 1.28M training images, 50K validation images and 1,000 classes. It reports single-crop top-1 accuracy. The classifier uses global average pooling over the last feature map followed by a linear layer. Regular training from scratch at $`224^2`$ uses AdamW for 300 epochs with cosine decay, 20 epochs of linear warm-up, batch size 1024, initial learning rate 0.001 and weight decay 0.05. Supplement §A2.1 specifies gradient clipping at max norm 1, augmentation, stochastic depth and fine-tuning for larger inputs (main §4.1, Supplement §A2.1).
- **ImageNet-22K pre-training** — The paper lists 14.2 million images and 22K classes. Pre-training uses AdamW for 90 epochs with 5 epochs of linear warm-up, batch size 4096, initial learning rate 0.001 and weight decay 0.01. Main §4.1 describes cosine decay for pre-training, while Supplement §A2.1 describes linear decay. Both give 30 ImageNet-1K fine-tuning epochs, batch size 1024, constant learning rate $`10^{-5}`$ and weight decay $`10^{-8}`$.
- **COCO 2017** — The reported splits are 118K train, 5K validation and 20K test-dev. The backbone comparisons use the validation set with Cascade Mask R-CNN, ATSS, RepPoints v2 and Sparse R-CNN, a 36-epoch schedule, AdamW and multi-scale training. The system-level comparison uses HTC++, the paper's name for an improved version of the Hybrid Task Cascade (HTC) detector. It adds InstaBoost, uses stronger multi-scale training, a 72-epoch schedule and soft-NMS, and starts from an ImageNet-22K pre-trained model. Supplement §A2.2 specifies an additional global self-attention layer at the last-stage output for HTC++ (main §4.2, Supplement §A2.2).
- **ADE20K** — The paper lists 150 categories and 25K images split into 20K train, 2K validation and 3K test. UperNet uses AdamW with initial learning rate $`6\times10^{-5}`$, weight decay 0.01, linear decay and 1,500 warm-up iterations. It trains for 160K iterations on 8 GPUs with 2 images per GPU. Swin-T/S train at $`512\times512`$ and the ImageNet-22K-pre-trained Swin-B/L at $`640\times640`$. The supplement describes multi-scale inference and combining train and validation images for reported test scores (main §4.3, Supplement §A2.3).

## Results

**ImageNet-1K validation, single crop** (main Table 1). The protocol column identifies ImageNet-22K pre-training followed by ImageNet-1K fine-tuning where applicable.

| Protocol | Model | Input | Parameters | FLOPs | Images/s | Top-1 (%) |
|---|---|---|---:|---:|---:|---:|
| ImageNet-1K | RegNetY-16G | $`224^2`$ | 84M | 16.0G | 334.7 | 82.9 |
| ImageNet-1K | DeiT-S | $`224^2`$ | 22M | 4.6G | 940.4 | 79.8 |
| ImageNet-1K | Swin-T | $`224^2`$ | 29M | 4.5G | 755.2 | 81.3 |
| ImageNet-1K | DeiT-B | $`224^2`$ | 86M | 17.5G | 292.3 | 81.8 |
| ImageNet-1K | Swin-B | $`224^2`$ | 88M | 15.4G | 278.1 | 83.5 |
| ImageNet-1K | Swin-B | $`384^2`$ | 88M | 47.0G | 84.7 | 84.5 |
| ImageNet-22K | ViT-B/16 | $`384^2`$ | 86M | 55.4G | 85.9 | 84.0 |
| ImageNet-22K | Swin-B | $`384^2`$ | 88M | 47.0G | 84.7 | 86.4 |
| ImageNet-22K | Swin-L | $`384^2`$ | 197M | 103.9G | 42.1 | 87.3 |

Main Table 1(a) gives 83.5 for regular Swin-B at $`224^2`$. Main §4.1 and Supplement Table 2 give 83.3 for that setup. Supplement Table 2 lists Swin-B at $`256^2`$, $`320^2`$ and $`384^2`$ at 83.7, 84.0 and 84.5 top-1, with throughput of 208.1, 132.0 and 84.7 images/s. Throughput in main Table 1 is measured on a V100 GPU. RegNetY-16G is the largest of the three convolutional RegNet models in Table 1(a). Against RegNet the paper claims only a slightly better speed-accuracy trade-off, and it notes that RegNet came from a thorough architecture search (main §4.1).

**COCO 2017 detection and instance segmentation** (main Table 2(b–c)). R50 is ResNet-50, and X101-64x4d is the larger of the two ResNeXt-101 models in the table. The DeiT-S row uses deconvolution to produce hierarchical feature maps. Parameters and frames per second (FPS) are those of the whole detector.

| Split | System | Box AP | Mask AP | Parameters | FPS |
|---|---|---:|---:|---:|---:|
| Validation | Cascade Mask R-CNN, R50 | 46.3 | 40.1 | 82M | 18.0 |
| Validation | Cascade Mask R-CNN, DeiT-S | 48.0 | 41.4 | 80M | 10.4 |
| Validation | Cascade Mask R-CNN, Swin-T | 50.5 | 43.7 | 86M | 15.3 |
| Validation | Cascade Mask R-CNN, X101-64x4d | 48.3 | 41.7 | 140M | 10.4 |
| Validation | Cascade Mask R-CNN, Swin-B | 51.9 | 45.0 | 145M | 11.6 |
| Test-dev | Swin-L, HTC++ | 57.7 | 50.2 | 284M | — |
| Test-dev | Swin-L, HTC++, multi-scale testing | 58.7 | 51.1 | 284M | — |

In the validation rows only the backbone changes. The paper matches Swin-B with X101-64x4d, which it calls similar in model size, FLOPs and latency, and reports gains of 3.6 box AP and 3.3 mask AP. Across the four frameworks of Table 2(a), Swin-T gains 3.4 to 4.2 box AP over ResNet-50 with slightly larger model size, FLOPs and latency. The paper adds that ResNe(X)t is built on highly optimized Cudnn functions, while Swin uses built-in PyTorch functions that are not all well optimized (main §4.2).

The ResNe(X)t backbones here are trained with AdamW instead of the default SGD. The supplement says that this generally improves accuracy, particularly for smaller backbones. R50 reaches 45.0 box AP and 38.5 mask AP with SGD, versus 46.3 and 40.1 with AdamW. For X101-64x4d, box AP is 48.8 with SGD and 48.3 with AdamW, while mask AP is 41.4 and 41.7 (Supplement §A3.2, Table 3).

**ADE20K semantic segmentation** (main Table 3). The Swin-L and SETR rows here use ImageNet-22K pre-training.

| System | Validation mIoU | Test score |
|---|---:|---:|
| UperNet, DeiT-S with deconvolution | 44.0 | — |
| UperNet, ResNet-101 | 44.9 | — |
| UperNet, Swin-T | 46.1 | — |
| UperNet, Swin-S | 49.3 | — |
| SETR, T-Large | 50.3 | 61.7 |
| UperNet, Swin-L | 53.5 | 62.8 |

**Swin-T attention ablations** (main Tables 4–6).

| Ablation | ImageNet-1K top-1 (%) | COCO box AP | COCO mask AP | ADE20K mIoU |
|---|---:|---:|---:|---:|
| Regular windows without shifting | 80.2 | 47.7 | 41.5 | 43.3 |
| Shifted windows | 81.3 | 50.5 | 43.7 | 46.1 |
| No position encoding | 80.1 | 49.2 | 42.6 | 43.8 |
| Absolute position embedding | 80.5 | 49.0 | 42.4 | 43.2 |
| Absolute plus relative position | 81.3 | 50.2 | 43.4 | 44.0 |
| Relative position bias | 81.3 | 50.5 | 43.7 | 46.1 |
| Sliding-window attention | 81.4 | 50.2 | 43.5 | 45.8 |

The first six rows come from Table 4, and the last from Table 6. Main §4.4 reports that including absolute position embedding changes ImageNet-1K top-1 by +0.4%, COCO box and mask AP by −0.2 and ADE20K mIoU by −0.6. These changes compare the absolute-embedding row with the row that has no position encoding. Adding absolute embedding to the relative bias is a separate comparison. There top-1 stays at 81.3 and the COCO and ADE20K values fall, and main §3.2 says that this addition “drops performance slightly”. In Table 5 the V100 architecture measurements for Swin-T are 488 FPS with the sliding-window kernel, 670 with shifted-window padding and 755 with cyclic shifted windows.

**Swin-Mixer** — Supplement Table 4 compares all-MLP models on ImageNet-1K. At $`224^2`$ it reports MLP-Mixer-B/16 at 76.4 top-1 with 12.7G FLOPs, ResMLP-B24 at 81.0 with 23.0G, Swin-Mixer-B/D24 without shift at 80.3 with 10.4G, and Swin-Mixer-B/D24 with shift at 81.3 with 10.4G. In these names, D24 means 24 channels per head. These rows are a selection. The table also lists ResMLP-S24 at $`224^2`$ and three Swin-Mixer-T models at $`256^2`$. The paper describes the advantage over ResMLP as a better speed-accuracy trade-off (Supplement §A3.3, Table 4).

## Figures

[figure-extract-deferred] Raster export is deferred. Descriptions use the four main-paper figure captions.

- **Fig. 1, PDF page 1** — Compares the hierarchy constructed by patch merging in Swin with the single-resolution ViT representation, and relates the attention scope to computational scaling. Source: Liu et al. (2021), *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*, Fig. 1.
- **Fig. 2, PDF page 2** — Shows regular partitioning followed by shifted partitioning and describes how the new windows cross boundaries from the first layer. Source: Liu et al. (2021), *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*, Fig. 2.
- **Fig. 3, PDF page 4** — Shows Swin-T and two successive Swin blocks using regular and shifted window attention. Source: Liu et al. (2021), *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*, Fig. 3.
- **Fig. 4, PDF page 5** — Illustrates efficient batching for attention under shifted partitioning. Source: Liu et al. (2021), *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*, Fig. 4.

## Key innovation

Patch merging gives the backbone several spatial resolutions. Alternating two partitions gives local attention access to preceding-window neighbors without computing a single all-image attention matrix. The cyclic implementation addresses the additional batching cost that would arise from padding the smaller border windows (main §§3.1–3.2, Tables 4–5).

## Lineage

- **The Transformer, with no key recorded** — Main §3.1 says “Swin Transformer is built by replacing the standard multi-head self attention (MSA) module in a Transformer block by a module based on shifted windows (described in Section 3.2), with other layers kept the same”. Main §4.1 says “the Swin Transformer is manually adapted from a standard Transformer and has potential for further improvement”. Neither sentence cites a Transformer paper. Main §3.2 cites reference [58], [the Transformer](src-transformer-2017.md) paper, for “The standard Transformer architecture”. The §3.1 sentence describes what a Swin block is made of, which points to a component and not to the source of the shifted-window idea. The owner ruled on 2026-12-20 that these sentences give the Transformer paper no `lineage` key. The ground put to the owner, for all the works ruled this way together, was that each is cited as a part, a comparator, data, a class of methods or an evaluation design. On this page's reading, the Transformer block is a part, with one of its modules replaced. The ruling decides only the sentences recorded for it (`_meta/decisions/0024` § Applied case, 2026-12-20 (second)).
- **Collective relative-position precedent** — The authors write “we follow [45, 1, 29, 30] by including a relative position bias” (main §3.2). The references are [T5](src-t5-2019.md), UniLMv2, Relation Networks for Object Detection and Local Relation Networks for Image Recognition. The linked T5 page calls the same kind of term a relative position embedding. The sentence credits the four works together, so it gives no single one a key.
- **Extension in the same paper** — Supplement §A3.3 applies the Swin hierarchy and shifts to MLP-Mixer in an experiment called Swin-Mixer.

## Connections

- [src-transformer-2017](src-transformer-2017.md) (uses) — Swin keeps the attention-then-MLP order of the Transformer block. Its Eq. 3 applies LayerNorm before each module, whereas the linked page describes normalization after each residual addition.
- [src-vit-2020](src-vit-2020.md) (compares-with) — ViT also tokenizes image patches. Swin changes the feature resolutions and the attention neighborhood (main §§2–3, Fig. 1).
- [src-fpn-2016](src-fpn-2016.md) (compatible-with) — The paper names FPN and [U-Net](src-u-net-2015.md) as dense-prediction techniques that can use Swin's multi-scale maps (main §1).
- [src-resnet-2015](src-resnet-2015.md) (compares-with) — The authors compare hierarchy resolutions with standard CNN backbones and report ResNet baselines for detection and segmentation (main §3.1, Tables 2–3).
- [src-mask-rcnn-2020](src-mask-rcnn-2020.md) (related-to) — COCO experiments include the Cascade Mask R-CNN detection and instance segmentation framework, for which the paper cites both Mask R-CNN and Cascade R-CNN (main §4.2, references [26, 6]). The linked page covers Mask R-CNN only.
- [self-attention](../concepts/self-attention.md) (specializes) — The attention mechanism uses local token sets whose boundaries alternate across blocks (main §3.2).

## Common confusions

- **Window versus global self-attention** — In the standard form described at [self-attention](../concepts/self-attention.md), and in [ViT](src-vit-2020.md), every token can attend to every other token. In one Swin block a patch attends only to patches in its own window. Information crosses window boundaries through the shifted blocks (main §3.2).
- **Relative position bias versus absolute position embedding** — The bias is added to the attention logits and depends on the offset between two tokens. An absolute embedding, as in ViT, is added to the input and depends on each token's own position (main §3.2, Table 4).
- **Shifted versus sliding windows** — In one Swin window, the query patches share the same candidate key set, subject to the border mask. In the sliding-window methods compared in the paper, the set moves with each query position (main §§1, 4.4).
- **Shifting versus merging** — Shifting changes the attention partition within a stage. Patch merging changes the feature resolution between stages (main §§3.1–3.2).
- **Attention complexity versus FPS** — The equations describe attention work at fixed window and channel sizes. The V100 FPS results depend on the measured implementations (main §3.2, Table 5).
- **Backbone versus system results** — The highest COCO numbers are from the HTC++ system with its own recipe and multi-scale inference. The same-framework comparisons in Table 2(b) change only the backbone and so address a narrower question.

## Glossary terms

- **Patch merging** — Concatenating neighboring token features and projecting them to build a lower-resolution map.
- **W-MSA** — Multi-head self-attention under regular window partitioning.
- **SW-MSA** — Multi-head self-attention under shifted window partitioning.
- **Relative position bias** — A learned per-head addition to attention logits indexed by the relative row and column offsets of two tokens.
- **Box AP / mask AP / mIoU** — Average precision (AP) for detected boxes, AP for instance masks, and mean intersection over union (mIoU) for semantic segmentation, respectively. The [Mask R-CNN](src-mask-rcnn-2020.md) page explains AP and intersection over union.

## Quotes

- “providing connections among them” — main Fig. 2 caption, PDF page 2, on connections between the preceding layer's windows.
- See the short relative-position passage in § Lineage for the collective derivation wording (main §3.2, PDF page 5).

## Open Questions

- How fast would Swin run with optimized kernels? Main §4.2 says that its implementation is not fully optimized and leaves a thorough kernel optimization out of scope.
- Does the speed advantage of cyclic shifted windows over sliding windows hold on other hardware? Table 5 reports V100 measurements only.
- What design would retain the benefits of both the Swin hierarchy and cross-modal modeling? The authors raise unified vision-language modeling as future motivation (main §§1, 5).
- How much of the system-level lead on COCO would remain if the training recipe, pre-training and test-time scales were matched? The backbone comparisons in main §4.2 change only the backbone, while the system-level entries in Table 2(c) are complete systems.
