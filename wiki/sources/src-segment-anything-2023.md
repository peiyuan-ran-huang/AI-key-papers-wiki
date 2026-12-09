---
title: Segment Anything
type: source
tags: [CV, SAM, ViT, segmentation, prompting, zero-shot]
created: 2026-11-27
last_updated: 2026-11-27
status: draft
sources: [kirillov2023segmentanything]
citation_key: kirillov2023segmentanything
doi: "10.1109/ICCV51070.2023.00371"
year: 2023
category: cv
architecture_family: transformer
paradigm: supervised
task: promptable-segmentation
venue: ICCV 2023
key_innovation: "Train a promptable segmenter to return plausible masks under ambiguity and use it in a data engine that scales mask annotation."
lineage: [vaswani2017attention]
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Segment Anything (2023)

## TL;DR

The Segment Anything Model (SAM) uses a point, box or previous mask to specify what to segment. SAM can return several plausible masks when a prompt is ambiguous. A model-assisted annotation pipeline culminated in SA-1B, a dataset of 1.1B automatically generated masks over 11M licensed images.

## 🎓 For the newcomer

- **Intuition** — A click on a person's sleeve could mean the sleeve, the shirt or the person. SAM can propose several outlines. It computes the expensive image representation once, then reuses it as you click, draw a box or refine a mask.
- **Prerequisites** — [Vision Transformer](src-vit-2020.md), [embeddings](../concepts/embedding-space.md), [cross-attention](../concepts/cross-attention.md), [prompting](../concepts/prompting.md) and [zero-shot transfer](../concepts/zero-shot.md).
- **Analogy** — In an EHR study, the same prepared record can support several phenotype queries. A date and code might identify an episode, a visit or a single event depending on the question. In this analogy the cached image embedding is the prepared record, the prompt is the query, and the mask records which pixels meet one plausible interpretation.
- **Why it mattered** — The same trained model can be queried by a person, a grid of points or another model's detector boxes. A shared mask interface lets these systems reuse a segmenter across tasks.

## Background

Kirillov et al. define promptable segmentation around the validity of the returned mask (§2). An ambiguous prompt may admit several valid objects, even when a benchmark records a single reference mask. The authors draw an analogy with prompting language models and describe composing a segmenter with an object detector. Their experimental use of zero-shot transfer covers held-out evaluation datasets and downstream tasks implemented using prompts (§6). The evidence here is the CVF open-access accepted proceedings PDF (printed pp. 4015–4026) and its separate Supplementary material (§§A–H). The DOI identifies the IEEE/CVF proceedings record.

## Method

### SAM and simulated interactions

The default model uses an MAE-pretrained ViT-H/16 image encoder with windowed attention and four equally spaced global-attention blocks. The rescaled, padded $`1024\times1024`$ input maps to a $`256\times64\times64`$ image embedding. The encoder runs once per image. The prompt encoder and mask decoder take approximately 50 ms in a browser on CPU **after** the embedding is available (main §3, Supplement §B).

A point token adds the position encoding to a learned foreground or background embedding. A box has two tokens with distinct corner-type embeddings. The model embeds a dense mask prompt with convolutions and adds it element-wise to the image embedding. A learned embedding handles the absence of a mask prompt. Each of two decoder layers applies token self-attention, token-to-image cross-attention, a token MLP and image-to-token cross-attention. After two transposed convolutions upsample the updated image features, an MLP maps each mask output token to weights for a spatially point-wise dot product. A separate output token supports an estimated IoU for each mask (Supplement §B, Fig. 9).

For a single prompt the default ambiguity-aware model returns three mask candidates. In training the mask loss backpropagates through the lowest-loss candidate. A separate fourth mask output is used when multiple prompts are supplied. Mask supervision combines focal and Dice losses in a 20:1 ratio. The IoU head uses mean squared error against the predicted mask's IoU with the reference, with a weight of 1.0. Training simulates 11 rounds per mask. The initial prompt is a foreground point or perturbed box with equal probability. Eight subsequent points are sampled from prediction errors, using a foreground label for a false-negative region and a background label for a false-positive region. Each refinement can use the previous unthresholded mask logits. Two rounds add no new point. The default final SAM trains for 90k iterations with AdamW and a batch size of 256 images (Supplement §B).

### Annotation and release

1. **Assisted-manual.** Annotators added foreground and background clicks and could use brush and eraser tools. Average time fell from 34 to 14 seconds per mask during the stage. The stage collected 4.3M masks from 120k images (main §4).
2. **Semi-automatic.** A generic-object box detector trained using first-stage masks supplied locations for automatic masks. Annotators added masks for remaining objects. This yielded an additional 5.9M masks in 180k images (main §4).
3. **Fully automatic.** The original image receives a $`32\times32`$ point grid, with additional grids over overlapping zoomed crops. Mask candidates are filtered by predicted IoU, stability to mask-logit thresholds and image coverage. Two stages of box-based non-maximal suppression remove duplicates within and across crops. The data-generation SAM trained on manual and semi-automatic data and used a three-layer decoder. The released SA-1B masks come from the automatic stage. The final default SAM trains on automatic masks (main §§4–6, Supplement §C).

SA-1B uses licensed photographs with faces and vehicle plates blurred. The released images are downsampled to a shorter side of 1500 pixels. Mask annotations have no associated categories or text. Dataset, annotator and model cards document the scope of release and training (§5, Supplement §G and Table 9).

## Results

### One foreground point

The evaluation uses 23 datasets. A center-point prompt is chosen using the reference mask's interior distance transform. The default SAM result uses the most confident mask. It beats RITM in mean IoU on 16 of 23 datasets. The separate oracle selects the best-matching of the three predictions with the reference mask and beats RITM on all 23. This oracle illustrates sensitivity to ambiguity (main §6.1, Fig. 7, Supplement §E.1).

Human raters on a seven-dataset subset judged object validity, boundary quality and agreement with the prompt. They used a 1–10 scale. SAM received higher mean ratings than RITM and the single-output SAM variant on each of these datasets (Supplement §F and Table 8). The table reports paired tests and 99% bootstrap confidence intervals for mean score differences. Fig. 7c shows 95% confidence intervals for the rating summary. The annotation rubric and examples appear in Supplement §H.

### Downstream experiments

| Evaluation | SAM | Comparison | Source |
|---|---:|---|---|
| BSDS500 edge detection, AP | .794 | HED .840, EDETR .896 | Supplement Table 5 |
| BSDS500 edge detection, R50 | .928 | HED .923, EDETR .930 | Supplement Table 5 |
| LVIS v1 object proposal, overall mask AR@1000 | 59.3 | Single-output SAM 54.9, ViTDet-H 63.0 | Supplement Table 6 |
| LVIS v1 object proposal, rare-category mask AR@1000 | 65.8 | Single-output SAM 62.0, ViTDet-H 58.3 | Supplement Table 6 |
| COCO instance segmentation, mask AP | 46.5 | ViTDet-H 51.0 | Supplement Table 7 |
| LVIS v1 instance segmentation, mask AP | 44.7 | ViTDet-H 46.6 | Supplement Table 7 |

For edge detection SAM generates masks from grid points and derives edges from the surviving mask maps (Supplement §E.2). For object proposals it uses a modified automatic generation pipeline. The single-output comparison changes the grid and NMS settings to obtain a similar number of proposals (§E.3). In the instance segmentation AP experiment, the same supervised ViTDet-H supplies detection boxes for SAM to turn into masks, followed by one refinement. The separate LVIS human-rating experiment uses reference boxes and favors SAM on the mean rating (§§E.4, F, Table 8).

The text-to-mask experiment is qualitative. A separately trained text-aware variant receives CLIP image embeddings of masked regions as prompts during training. At inference it accepts the aligned CLIP text embedding. An additional point can disambiguate some failed text-only predictions (main §6.2 and Supplement §E.5). A separate preliminary probe finds examples of similar mask embeddings aligned with object shape or meaning within one image (§E.6).

### Data quality, ablations and scope

For 500 sampled images containing approximately 50k masks, annotators edited the automatic masks into corrected versions. In these paired comparisons, 94% of pairs had greater than 90% IoU and 97% had greater than 75% IoU (main §5). In the 23-dataset ablation, automatic-only training scored approximately 0.5 mIoU lower than using data from all three stages. A model trained on 1M images was comparable to the full 11M-image setting in that study, while 0.1M images produced a marked drop. ViT-H improved substantially over ViT-B and gave marginal gains over ViT-L (Supplement §E.7, Fig. 15).

The authors report that SAM can miss fine structures, add small disconnected components and produce less crisp boundaries than methods that zoom in. They expect dedicated interactive models to do better when given many points. Prompt design for semantic and panoptic segmentation remains open (main §7).

Country and income coverage estimates are approximate and depend on inferred locations. The paper reports limited coverage for Africa and low-income countries in SA-1B and its comparison datasets. In the clothing evaluation, one-point mIoU was 76.3 ±1.1 for perceived feminine presentation and 81.0 ±1.2 for perceived masculine presentation. Table 3 gives 90.7 ±0.5 and 92.3 ±0.4 for three points, respectively. The reported uncertainty is a 95% confidence interval half-width. The paper describes the gap as narrowing with more points. These results concern the measured subgroup task and the paper's evaluation protocol (Supplement §§D.1–D.2, Tables 1–3).

## Figures

[figure-extract-deferred] Descriptions use the guarded source captions and the text in the annotation-guide panels for Figs. 17–18. Raster capture is deferred.

Source attribution for Figs. 1–18 — Kirillov et al. (2023), *Segment Anything*, ICCV main paper and supplementary material.

| Figure | Description from source text |
|---|---|
| 1 | The promptable task, prompt-driven model and data engine that produces SA-1B. |
| 2 | SA-1B sample images with automatic masks, grouped by mask count per image. |
| 3 | Examples of three valid masks for a single ambiguous point. |
| 4 | Image embedding reused by different prompts, with alternative masks and their scores. |
| 5 | Spatial distribution of mask centers normalized to image size. |
| 6 | Dataset mask properties and the image and mask counts of comparison datasets. |
| 7 | Dataset examples, RITM and oracle comparisons, human ratings and the effect of center or random point prompts. |
| 8 | Text-to-mask examples and the use of an extra point to refine a failed prediction. |
| 9 | Cross-attention updates in the two-layer mask decoder and dynamic prediction after upscaling. |
| 10 | Estimated country distribution of SA-1B images. |
| 11 | Zero-shot edge-map examples on BSDS500. |
| 12 | LVIS v1 instance segmentation examples contrasting the ViTDet and SAM masks. |
| 13 | Human mask ratings for box-prompted ViTDet and SAM, alongside ground-truth ratings. |
| 14 | Mask embedding similarity examples at two thresholds. |
| 15 | Ablations of data engine stages, image-encoder scale and training-set size. |
| 16 | Per-dataset human mask rating distributions. |
| 17 | Human-review interface and mask-quality guidelines, part one. |
| 18 | Remaining error examples and mask-scoring guidelines, part two. |

## Key innovation

A validity objective gives the promptable segmenter room to return distinct plausible outputs. Amortizing the image encoder makes repeated querying practical and supports the point grids used by the data engine. The resulting automatic masks supply the supervision for the published default SAM.

## Lineage

- **Builds on** [the Transformer decoder](src-transformer-2017.md) — Supplement §B explicitly identifies the standard Transformer decoder [101] as the block modified to update both prompt tokens and the image embedding.
- **Collective antecedents.** Main §2 says “We adapt this method from interactive segmentation [107, 68]” for simulated training interactions, citing Xu et al.'s *Deep Interactive Object Selection* and Mahadevan et al.'s *Iteratively Trained Interactive Segmentation*. Supplement §B says “we take inspiration from Transformer segmentation models [13, 19]” collectively, citing Carion et al.'s DETR and Cheng et al.'s MaskFormer. Main §3 says “We build on Transformer vision models [13, 32, 19, 60]” collectively, citing DETR, ViT, MaskFormer and ViTDet. The supplement names MAE initialization and the ViTDet encoder recipe as components used.
- **Downstream composition.** Main §7 gives multiview compressive coding [104] as an example of a system that queries SAM to select an object of interest for RGB-D reconstruction.

## Connections

- [src-vit-2020](src-vit-2020.md) (uses) — ViT provides the image encoder architecture.
- [src-mae-2021](src-mae-2021.md) (uses) — MAE supplies the encoder initialization.
- [src-u-net-2015](src-u-net-2015.md) (see-also) — U-Net is a task-specific segmentation example in the vault. SAM takes a selection prompt and can return alternative masks for one image.
- [src-clip-2021](src-clip-2021.md) (uses) — CLIP provides the image and text embeddings in the text-aware experiment.
- [zero-shot](../concepts/zero-shot.md) (see-also) — The zero-shot transfer concept covers applying a trained model to held-out tasks or datasets.

## Common confusions

- **A valid mask and the dataset's reference mask.** A point can belong to several nested objects. Benchmark overlap scores the predicted mask against the recorded annotation. Human raters can also credit a plausible response to the prompt.
- **Estimated IoU and oracle IoU.** At deployment SAM ranks masks with its learned score. Oracle evaluation picks a candidate using the reference for that test input, which the model does not receive during inference.
- **Supervision and automatic labels.** MAE initializes the encoder using [self-supervision](../concepts/self-supervised-learning.md). SAM's main training uses masks as targets, even when the labels are generated by an earlier model.
- **Prompt latency and complete inference time.** The reported browser latency excludes the once-per-image embedding calculation.
- **Detection and segmentation.** The box and class information can come from a separate detector. SAM supplies the pixel mask in the box-prompted experiment.

## Glossary terms

- **Segmentation mask** — A spatial map indicating which pixels belong to a selected region.
- **Intersection over union (IoU)** — The intersection area divided by the union area of two masks.
- **Mask stability** — Agreement between masks made by applying two different thresholds to the same mask logits.
- **Non-maximal suppression** — Greedy removal of overlapping duplicate candidates according to a ranking.
- **Modal versus amodal mask** — Visible extent versus inferred full extent of an object behind occlusion.

## Quotes

- “return a valid segmentation mask given any prompt” — main §2, printed p. 4018.
- “the vast majority of its capabilities come from large-scale supervised training” — main §7, printed p. 4023.

## Open Questions

- How should evaluation handle cases with several equally valid masks, especially when the reference marks only one object extent?
- How much does precision on fine structures improve with more prompts or a domain-specific refinement stage?
- How well does the text-to-mask interface generalize beyond the qualitative proof of concept?

