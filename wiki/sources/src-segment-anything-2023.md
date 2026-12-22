---
title: Segment Anything
type: source
tags: [CV, SAM, ViT, segmentation, prompting, zero-shot]
created: 2026-11-27
last_updated: 2026-12-20
status: cross-verified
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
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-16
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 4a50fb14 + Claude FIX-1): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all four chunks CLEAN, report _meta/audit-reports/2026-12-16-2143-src-segment-anything-2023.md
cross_model_verified_on: 2026-12-16
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Segment Anything (2023)

## TL;DR

The Segment Anything Model (SAM) uses a point, box or previous mask to specify what to segment. SAM can return several plausible masks when a prompt is ambiguous. A model-assisted annotation pipeline culminated in SA-1B, a dataset of 1.1B automatically generated masks over 11M licensed images.

## 🎓 For the newcomer

- **Intuition** — A click on a person's sleeve could mean the sleeve, the shirt or the person. SAM can propose several outlines. It computes the expensive image representation once, then reuses it as you click, draw a box or refine a mask.
- **Prerequisites** — [Vision Transformer](src-vit-2020.md), [embeddings](../concepts/embedding-space.md), [cross-attention](../concepts/cross-attention.md), [prompting](../concepts/prompting.md) and [zero-shot transfer](../concepts/zero-shot.md).
- **Analogy** — In an EHR study, the same prepared record can support several phenotype queries. A date and code might identify an episode, a visit or a single event depending on the question. In this analogy the cached image embedding is the prepared record, the prompt is the query, and the mask records which pixels meet one plausible interpretation.
- **Why it mattered** — The same trained model can be queried by a person, a grid of points or another model's detector boxes. A shared mask interface lets these systems reuse a segmenter across tasks.

## Background

Kirillov et al. define promptable segmentation around the validity of the returned mask (§2). An ambiguous prompt may admit several valid objects, even when a benchmark records a single ground-truth mask (called the reference mask below). The authors take inspiration from NLP, where prompt engineering lets a pre-trained model solve diverse downstream tasks (§2). They also describe composing a segmenter with an object detector. Their use of zero-shot transfer follows CLIP's usage and covers held-out evaluation datasets and downstream tasks implemented using prompts (§6). The evidence here is the CVF open-access accepted proceedings PDF (printed pp. 4015–4026) and its separate Supplementary material (§§A–H). The DOI identifies the IEEE/CVF proceedings record.

## Method

### SAM and simulated interactions

The default model uses an MAE-pretrained ViT-H/16 image encoder with windowed attention and four equally spaced global-attention blocks. The rescaled, padded $`1024\times1024`$ input maps to a $`256\times64\times64`$ image embedding. The encoder runs once per image. The prompt encoder and mask decoder take approximately 50 ms in a browser on CPU **after** the embedding is available (main §3, Supplement §B).

A point token adds the position encoding to a learned foreground or background embedding. A box has two tokens with distinct corner-type embeddings. The model embeds a dense mask prompt with convolutions and adds it element-wise to the image embedding. A learned embedding handles the absence of a mask prompt. Each of two decoder layers applies token [self-attention](../concepts/self-attention.md), token-to-image cross-attention, a token MLP and image-to-token cross-attention. After two transposed convolutions upsample the updated image features, the tokens attend once more to the image embedding. An MLP then maps each mask output token to weights for a spatially point-wise dot product. A separate output token supports an estimated IoU for each mask (Supplement §B, Fig. 9).

For a single prompt the default ambiguity-aware model returns three mask candidates. In training the mask loss backpropagates through the lowest-loss candidate. A separate fourth mask output is used when multiple prompts are supplied. Mask supervision combines focal and Dice losses in a 20:1 ratio. The IoU head uses mean squared error against the predicted mask's IoU with the reference, with a weight of 1.0. Training simulates 11 rounds per mask. The initial prompt is a foreground point or perturbed box with equal probability. Eight subsequent points are sampled from prediction errors, using a foreground label for a false-negative region and a background label for a false-positive region. Each refinement can use the previous unthresholded mask logits. Two rounds add no new point. The default final SAM trains for 90k iterations with AdamW and a batch size of 256 images (Supplement §B).

### Annotation and release

1. **Assisted-manual.** Annotators added foreground and background clicks and could use brush and eraser tools. Average time fell from 34 to 14 seconds per mask during the stage. The stage collected 4.3M masks from 120k images (main §4).
2. **Semi-automatic.** A generic-object box detector ([Faster R-CNN](src-faster-rcnn-2015.md)) trained using first-stage masks supplied locations for automatic masks. Annotators added masks for remaining objects. This yielded an additional 5.9M masks in 180k images (main §4).
3. **Fully automatic.** The original image receives a $`32\times32`$ point grid, with additional grids over overlapping zoomed crops. Mask candidates are filtered by predicted IoU, stability to mask-logit thresholds and image coverage. Two stages of box-based non-maximal suppression remove duplicates within and across crops. The data-generation SAM trained on manual and semi-automatic data and used a three-layer decoder. The released SA-1B masks come from the automatic stage. The final default SAM trains on automatic masks (main §§4–6, Supplement §C).

SA-1B uses licensed photographs with faces and vehicle plates blurred. The released images are downsampled to a shorter side of 1500 pixels. Mask annotations have no associated categories or text. Dataset, data annotation and model cards document the scope of release and training (§5, Supplement §G and Table 9).

## Results

### One foreground point

The evaluation uses 23 datasets. A center-point prompt is chosen using the reference mask's interior distance transform. The default SAM result uses the most confident mask. It beats RITM, a strong interactive segmenter and the main baseline, in mean IoU on 16 of 23 datasets. The separate oracle selects the best-matching of the three predictions with the reference mask and beats RITM on all 23. This oracle illustrates sensitivity to ambiguity (main §6.1, Fig. 7, Supplement §E.1).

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

AP is average precision, R50 is recall at 50% precision and AR@1000 is average recall for masks at 1000 proposals. Each row keeps the scale its source table prints. SAM was not trained for edge detection or for object proposals. HED was trained on BSDS500 and ViTDet-H on LVIS, so those rows set zero-shot transfer beside models that could learn the benchmark's own annotation habits. The supplement's table prints EDETR; the title of the paper it cites there, reference [77], spells the name EDTER.

For edge detection SAM generates masks from grid points and derives edges from the surviving mask maps (Supplement §E.2). For object proposals it uses a modified automatic generation pipeline. The single-output comparison changes the grid and NMS settings to obtain a similar number of proposals (§E.3). In the instance segmentation AP experiment, the same supervised ViTDet-H supplies detection boxes for SAM to turn into masks, followed by one refinement. The separate LVIS human-rating experiment uses reference boxes and favors SAM on the mean rating (§§E.4, F, Table 8).

The text-to-mask experiment is qualitative. A separately trained text-aware variant receives CLIP image embeddings of masked regions as prompts during training. At inference it accepts the aligned CLIP text embedding. These CLIP embeddings act as prompts and are separate from SAM's cached image embedding. An additional point can disambiguate some failed text-only predictions (main §6.2 and Supplement §E.5). A separate preliminary probe finds examples of similar mask embeddings aligned with object shape or meaning within one image (§E.6).

### Data quality, ablations and scope

For 500 sampled images containing approximately 50k masks, annotators edited the automatic masks into corrected versions. In these paired comparisons, 94% of pairs had greater than 90% IoU and 97% had greater than 75% IoU (main §5). In the 23-dataset ablation, automatic-only training scored approximately 0.5 mIoU lower than using data from all three stages. A model trained on 1M images was comparable to the full 11M-image setting in that study, while 0.1M images produced a marked drop. ViT-H improved substantially over ViT-B and gave marginal gains over ViT-L (Supplement §E.7, Fig. 15).

The authors report that SAM can miss fine structures, add small disconnected components and produce less crisp boundaries than methods that zoom in. They expect dedicated interactive segmentation methods to do better when given many points, since SAM is designed for generality and breadth of use. Prompts are processed in real time, but overall performance is not real-time with a heavy image encoder. The text-to-mask work is exploratory and not entirely robust. The authors also expect domain-specific tools, such as ilastik for (bio)image analysis [7], to outperform SAM in their own domains. Prompt design for semantic and panoptic segmentation remains open (main §7).

Country and income coverage estimates are approximate and depend on inferred locations. The paper reports that Africa, Latin America and the Caribbean, and low-income countries are underrepresented in SA-1B and in its comparison datasets (Table 1).

For segmenting people, the authors observe that SAM performs similarly across perceived gender presentation and say of perceived skin tone that they “do not find a significant difference across groups”. In Table 2 all 95% confidence intervals within a grouping overlap except those for older versus middle perceived age. They acknowledge that biases may arise when SAM is used as a component in larger systems. In the clothing evaluation, one-point mIoU was 76.3 ±1.1 for perceived feminine presentation and 81.0 ±1.2 for perceived masculine presentation. Table 3 gives 90.7 ±0.5 and 92.3 ±0.4 for three points, respectively. The reported uncertainty is a 95% confidence interval half-width. The intervals for the two groups are disjoint. The authors conclude that “there is a bias when segmenting clothing across perceived gender presentation with a one point prompt” and encourage users to be mindful of this limitation. They write that the gap closes when moving from one to three points, although the three-point intervals in Table 3 still do not overlap. These results concern the measured subgroup task and the paper's evaluation protocol (Supplement §§D.1–D.2, Tables 1–3).

## Figures

[figure-extract-deferred] The figures are described in text only.

Source: Kirillov et al. (2023), *Segment Anything*, Figs. 1–8 (ICCV main paper) and Figs. 9–18 (Supplementary material).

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

- **The Transformer decoder, with no key recorded.** Supplement §B says “we take inspiration from Transformer segmentation models [13, 19] and modify a standard Transformer decoder [101]”. Main §3 says that the mask decoder “employs a modification of a Transformer decoder block [101]”. Reference [101] is Vaswani et al., [the Transformer](src-transformer-2017.md). Both sentences name that decoder as what SAM's mask decoder is made of, which points to a component and not to the source of its idea. The owner ruled on 2026-12-20 that they give the Transformer paper no `lineage` key. The ground put to the owner, for all the works ruled this way together, was that each is cited as a part, a comparator, data, a class of methods or an evaluation design. On this page's reading, the decoder is a part. The ruling decides only the sentences recorded for it (`_meta/decisions/0024` § Applied case, 2026-12-20 (second)).
- **Prompting in NLP, with no key recorded.** Main §2 introduces the task with “We take inspiration from NLP, where the next token prediction task is used for foundation model pre-training and to solve diverse downstream tasks via prompt engineering [10]”. Reference [10] is Brown et al., *Language models are few-shot learners*, the [GPT-3](src-gpt-3-2020.md) paper. The sentence names a field and cites one work for it. By the same ruling it gives no key: on this page's reading, the work is cited for a class of methods, prompting in NLP.
- **Collective antecedents.** Main §2 says of simulated training interactions “We adapt this method from interactive segmentation [107, 68], although unlike interactive segmentation whose aim is to eventually predict a valid mask after enough user input, our aim is to always predict a valid mask for any prompt even when the prompt is ambiguous”, citing Xu et al.'s *Deep Interactive Object Selection* and Mahadevan et al.'s *Iteratively Trained Interactive Segmentation*. Supplement §B says “we take inspiration from Transformer segmentation models [13, 19]” collectively, citing Carion et al.'s DETR and Cheng et al.'s MaskFormer. Main §3 says “We build on Transformer vision models [13, 32, 19, 60]” collectively, citing DETR, ViT, MaskFormer and ViTDet. Each of these sentences cites its works as a group, so none of them gets a key. The supplement names MAE initialization and the ViTDet encoder recipe as components used.
- **Downstream composition.** Main §7 gives multiview compressive coding [104] as an example of a system that can use SAM to segment an object of interest for 3D reconstruction from a single RGB-D image.

## Connections

- [src-vit-2020](src-vit-2020.md) (uses) — ViT provides the image encoder architecture.
- [src-mae-2021](src-mae-2021.md) (uses) — MAE supplies the encoder initialization.
- [src-transformer-2017](src-transformer-2017.md) (uses) — The mask decoder modifies a Transformer decoder block.
- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (uses) — Faster R-CNN is the box detector of the semi-automatic annotation stage.
- [src-u-net-2015](src-u-net-2015.md) (see-also) — U-Net is a network for semantic segmentation, which gives each pixel a class label. SAM takes a selection prompt, can return alternative masks for one image and gives them no class label.
- [src-clip-2021](src-clip-2021.md) (uses) — CLIP provides the image and text embeddings in the text-aware experiment.
- [zero-shot](../concepts/zero-shot.md) (see-also) — The zero-shot transfer concept covers applying a trained model to held-out tasks or datasets.

## Common confusions

- **Promptable and interactive segmentation.** Interactive segmentation, the task of baselines such as RITM, aims for a valid mask after enough user input. Promptable segmentation asks for a valid mask after any prompt, even an ambiguous one. A model trained for it can also act as a component in a larger system (main §2). Semantic, instance and panoptic segmentation are further tasks. The paper calls it unclear how to design simple prompts that implement the semantic and panoptic ones (main §7).
- **Segmentation prompts and text prompts.** In the linked prompting page a prompt is input text. SAM's prompts are points, boxes and masks, with free-form text as a proof of concept.
- **Zero-shot transfer and zero-shot learning.** The paper follows CLIP's usage: datasets and tasks not seen during training. Classic zero-shot learning in computer vision concerns object categories not seen during training.
- **A valid mask and the dataset's reference mask.** A point can belong to several nested objects. Benchmark overlap scores the predicted mask against the recorded annotation. Human raters can also credit a plausible response to the prompt.
- **Estimated IoU and oracle IoU.** At deployment SAM ranks masks with its learned score. Oracle evaluation picks a candidate using the reference for that test input, which the model does not receive during inference.
- **Supervision and automatic labels.** MAE initializes the encoder using [self-supervision](../concepts/self-supervised-learning.md). SAM's main training uses masks as targets, even when the labels are generated by an earlier model.
- **Prompt latency and complete inference time.** The reported browser latency excludes the once-per-image embedding calculation.
- **Detection and segmentation.** The box and class information can come from a separate detector. SAM supplies the pixel mask in the box-prompted experiment.

## Glossary terms

- **Segmentation mask** — A spatial map indicating which pixels belong to a selected region.
- **Promptable segmentation** — The task of returning a valid segmentation mask for any segmentation prompt.
- **Data engine** — The three-stage annotation process in which SAM helps to label masks and is retrained on them.
- **Image embedding** — The spatial grid of features that the image encoder computes once per image.
- **Output token** — A learned embedding added to the prompt tokens whose updated value the decoder turns into a mask or an IoU estimate.
- **Intersection over union (IoU)** — The intersection area divided by the union area of two masks. Mean IoU (mIoU) averages it over pairs of predicted and ground-truth masks.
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
