---
title: "Masked autoencoders are scalable vision learners (MAE)"
type: source
tags: [MAE, ViT, SSL, self-supervised, transformer, autoencoder, CV, pretraining]
created: 2026-06-21
last_updated: 2026-12-28
status: cross-verified
sources: [he2021mae]
citation_key: he2021mae
arxiv_id: "2111.06377"
year: 2021
category: vit-ssl
architecture_family: transformer
paradigm: self-supervised
task: self-supervised representation learning
key_innovation: "An asymmetric encoder-decoder masked autoencoder that masks a high ratio (~75%) of image patches and reconstructs the missing pixels — the encoder processes only the visible ~25% of patches (no mask tokens) — enabling efficient (3x+) self-supervised pre-training of large ViTs whose representations transfer better than supervised pre-training."
lineage: [vincent2008denoising, vincent2010stacked, devlin2019bert, dosovitskiy2021vit]
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Masked Autoencoders Are Scalable Vision Learners (2021)

## TL;DR
MAE is a simple, scalable **self-supervised** method for vision: mask a large random fraction of an image's patches (≈75%) and train the model to reconstruct the missing **pixels**. Its key design is an **asymmetric encoder-decoder** — a large encoder (a [ViT](src-vit-2020.md)) that sees only the ~25% visible patches (no mask tokens), plus a lightweight decoder that reconstructs the full image from the encoded patches + mask tokens. Because the encoder runs on only a quarter of the patches, pre-training is **3× or more** faster and memory-lighter, which makes it easy to scale to large models. With this pre-training, data-hungry ViT-Large/Huge generalize better when trained on ImageNet-1K alone — a vanilla ViT-Huge reaches **87.8%** fine-tuning accuracy (at publication the best among methods that use only ImageNet-1K data), and MAE transfer beats supervised pre-training on detection/segmentation.

## 🎓 For the newcomer

- **Intuition.** Do for images what [BERT](src-bert-2018.md) does for language: hide part of the input and train the model to fill it back in. MAE hides ~75% of the image's patches and asks the network to paint back the missing pixels. To make this efficient, MAE's encoder *only looks at the visible patches* and never wastes compute on the blanks; a small, separate decoder does the actual filling-in (and is thrown away afterward — only the encoder is kept for downstream tasks). The surprise: hiding *most* of the image (not 15% as in BERT) works well. The authors' reason: images are so spatially redundant that small gaps can be filled from the neighbouring patches with little understanding, while large ones call for a grasp of the whole scene.
- **Prerequisites.**
  - [src-vit-2020](src-vit-2020.md) — the Vision Transformer; MAE's encoder *is* a ViT (patchify → linear-embed → Transformer blocks), just applied to a subset of patches.
  - [src-bert-2018](src-bert-2018.md) — BERT's masked-language-modeling ("mask-and-predict", loss only on masked tokens) is the language-side counterpart that the paper compares itself with.
  - [attention](../concepts/attention.md) — self-attention, the operation inside every Transformer block.
  - *self-supervised learning* — learning useful representations from unlabeled data via a "pretext" task (here, reconstruction); the alternative to supervised pre-training on labels.
  - *denoising autoencoder* — the classical family (corrupt the input, learn to restore it) that MAE is a modern, masking-based instance of.
- **Analogy** *(illustration, not an identity)*.
  - The masked-reconstruction pretext task is a form of **self-supervised imputation**: deliberately hold out part of the data and learn to predict it from what remains — much as an epidemiologist might learn the joint structure of a dataset by training a model to impute deliberately-masked covariate values from the observed ones. The learned "how variables relate" is the reusable representation. *(Analogy only: MAE reconstructs raw pixels with an MSE loss, not a principled imputation model.)*
  - **Why 75% masking works** maps to **redundancy / collinearity**: images have heavy spatial redundancy (a missing patch is easily guessed from neighbours), just as highly-correlated covariates carry overlapping information. You must remove a *lot* of redundant signal before the prediction task becomes genuinely informative — which is why images tolerate a far higher masking ratio (75%) than the information-dense text BERT masks (15%). *(Analogy only.)*
- **Why it mattered** *(post-publication impact, not a claim of the paper itself)*. MAE made BERT-style "masked" self-supervision simple and cheap for vision. As the paper itself reports, earlier masked-image methods were generally weaker than contrastive ones in linear probing (in fine-tuning on ImageNet-1K the masked method BEiT already matched or beat MoCo v3), and pre-training with MAE beat supervised pre-training on object detection and segmentation. It became a cornerstone of modern vision self-supervised learning and scalable ViT pre-training, and the masked-image-modeling recipe spread to video, audio, and multimodal models.

## Background
In NLP, self-supervised pre-training (autoregressive GPT; masked-autoencoding BERT) solved the data-appetite of large models by "[removing] a portion of the data and [learning] to predict the removed content", scaling to 100B+ parameters. Masked autoencoding is a form of the classical **denoising autoencoder** (Vincent et al.) and is natural for vision too — yet progress on masked autoencoding in vision had lagged NLP. The paper asks *what makes masked autoencoding different between vision and language?* and gives three answers:
1. **Architecture gap (now closed).** Convolutional networks dominated vision for a decade and don't naturally handle mask tokens / positional embeddings; the [Vision Transformer](src-vit-2020.md) removed this obstacle.
2. **Information density differs.** Language is dense and semantic (learning to predict a few missing words appears to bring about sophisticated language understanding); images are spatially redundant (a missing patch is recoverable from neighbours with little understanding). MAE's fix: mask a *very high* fraction so the task needs holistic, not local, understanding.
3. **Decoder role differs.** A text decoder predicts semantically-rich words, and in BERT it can be trivial (a small network, an MLP); a vision decoder reconstructs low-semantic pixels, so the decoder design matters more for the abstraction level of the learned features.

## Method

### Masking
Following ViT, the image is split into regular non-overlapping patches. MAE samples a subset uniformly at random **without replacement** ("random sampling") and masks (removes) the rest at a high ratio (default **75%**). Sampling at a high ratio largely eliminates redundancy; its uniform distribution prevents a potential center bias; and it yields a sparse input enabling an efficient encoder.

### Asymmetric encoder-decoder
- **Encoder** — a ViT applied **only to the visible (unmasked) patches** (e.g. 25%): linear patch embedding + positional embeddings → Transformer blocks. **No mask tokens enter the encoder.** This lets a very large encoder be trained with a fraction of compute/memory.
- **Decoder** — lightweight; its input is the *full* token set: the encoded visible patches **plus shared, learned `[mask]` tokens** (written `[M]` in the paper; one vector marking each missing patch). Positional embeddings are added to **all** tokens (otherwise mask tokens have no location). A series of Transformer blocks reconstructs the image. The decoder is used **only during pre-training** and discarded afterward — so it can be much smaller than the encoder (default **8 blocks, width 512**, ≈9% FLOPs per token vs ViT-L's 24 blocks / 1024).
- **Positional embeddings** are the fixed **sine-cosine** version (added to both encoder and decoder inputs).

### Reconstruction target & loss
The decoder's last layer is a linear projection to the number of pixel values in a patch; its output is reshaped into the reconstructed image. The loss is **mean squared error (MSE) in pixel space, computed only on masked patches** (as in BERT; computing it on all pixels is ~0.5% worse). A variant target — **per-patch normalized pixels** (subtract each patch's mean / divide by its std) — improves quality (fine-tune 85.4 / linear-probe 73.9 vs 84.9 / 73.5 for unnormalized).

### Simple, sparse-op-free implementation
Generate a token per patch (linear projection + positional embedding); randomly **shuffle** the token list and drop the last (masking-ratio)% → the encoder's visible subset; after encoding, append `[mask]` tokens and **unshuffle** to align all tokens with their targets; run the decoder. No specialized sparse operations are needed.

### Efficiency
Shifting mask tokens out of the encoder both **improves accuracy** (an encoder that sees mask tokens drops 14% in linear probing; the authors point to a gap between pre-training and deployment, which may degrade accuracy) and **cuts compute**: 3.3× fewer training FLOPs and a 2.8× wall-clock speedup (3.5–4.1× for a small decoder and/or a larger encoder). The encoder sees only 25% of patches per epoch (vs 200%+ for two-/multi-crop contrastive methods).

### Evaluation protocols
Pre-train self-supervised on **ImageNet-1K (IN1K)**, then evaluate by (i) end-to-end **fine-tuning**, (ii) **linear probing** (a linear classifier on frozen features, with an extra affine-free BatchNorm), or (iii) **partial fine-tuning** (tune only the last few blocks). Default ablation backbone: **ViT-L/16**; the compared models are ViT-B/16, ViT-L/16, and ViT-H/14 (the "/N" suffix is the patch size).

## Results

**Headline.** A vanilla ViT-Huge fine-tunes to **86.9%** (224 image size) and **87.8%** (448 size) on ImageNet-1K using only IN1K data. The 448 result beats the previous IN1K-only best (87.1%, at image size 512 and with a more advanced network). MAE pre-training lifts the ViT-L baseline from 82.5% (supervised from scratch, the authors' recipe) to **84.9%**.

**Comparison with self-supervised methods (Table 3, IN1K fine-tuning accuracy %).** Best per column underlined in the paper. MAE here reconstructs normalized pixels and is pre-trained for 1600 epochs; image size 224, except 448 in the last column.

| method | pre-train data | ViT-B | ViT-L | ViT-H | ViT-H₄₄₈ |
|---|---|---|---|---|---|
| scratch, our impl. | — | 82.3 | 82.6 | 83.1 | — |
| DINO | IN1K | 82.8 | — | — | — |
| MoCo v3 | IN1K | 83.2 | 84.1 | — | — |
| BEiT | IN1K+DALLE | 83.2 | 85.2 | — | — |
| **MAE** | IN1K | **83.6** | **85.9** | **86.9** | **87.8** |

**Key ablations (Table 1, ViT-L/16 on IN1K; fine-tune / linear-probe %; defaults: 800 epochs, unnormalized pixels, 75% masking, decoder of 8 blocks and width 512).**
- **Masking ratio (Fig 5):** 75% works well for *both* fine-tuning and linear probing (vs BERT's 15%) — it is the linear-probe optimum and within 0.1% of the fine-tune optimum (the fine-tune peak, 85.0%, is at 60%; 75% gives 84.9%); fine-tuning is robust over a 40–80% range. Linear probing rises steeply to ~73.5% at 75% (a gap of up to ~20% from low ratios).
- **Decoder depth (1a):** 8 blocks → 84.9 / 73.5; a deep decoder mainly helps linear probing; even a 1-block decoder fine-tunes strongly (84.8).
- **Decoder width (1b):** 512-d → 84.9 / 73.5 (narrower than the encoder is fine).
- **Mask token (1c):** encoder *without* mask tokens → 84.9 / 73.5 at 1× FLOPs; *with* mask tokens → 84.2 / 59.6 at 3.3× FLOPs (a large linear-probing drop).
- **Reconstruction target (1d):** normalized pixels **85.4 / 73.9** > unnormalized 84.9 / 73.5; dVAE tokens (BEiT-style) 85.3 / 71.6 — tokenization gives no advantage over normalized pixels. Table 7 finds the same on ImageNet-1K, COCO and ADE20K: the paper calls tokens "statistically similar to using normalized pixels across all cases we tested".
- **Data augmentation (1e):** MAE works with crop-only, and even decently with *no* augmentation — unlike contrastive methods that depend heavily on augmentation (the paper notes random masking *mainly performs* the role of augmentation, so MAE needs little).
- **Mask sampling (1f):** random sampling (84.9 / 73.5) beats block-wise (83.9 / 72.3 at 50%) and grid-wise (84.0 / 66.0).

**Training schedule (Fig 7):** accuracy improves steadily with longer training; for linear probing the authors saw no saturation even at 1600 epochs, unlike MoCo v3, which saturates at 300 epochs for ViT-L. Total pre-training time is still lower: for ViT-L on 128 TPU-v3 cores, 31 hours for 1600 epochs of MAE against 36 hours for 300 epochs of MoCo v3.

**Partial fine-tuning (Fig 9):** fine-tuning just **one** Transformer block jumps from 73.5% (linear probe) to **81.0%**; half a block (its MLP) → 79.1%. MAE features are *less linearly separable* but *stronger non-linear* features — they beat contrastive MoCo v3 once ≥1 block is tuned.

**Transfer learning:**
- **COCO detection/segmentation (Table 4, Mask R-CNN):** MAE ViT-L **53.3** APᵇᵒˣ vs supervised 49.3 (**+4.0**); ViT-B 50.3 vs 47.9 (+2.4). Mask AP follows.
- **ADE20K semantic segmentation (Table 5, UperNet, mIoU):** MAE ViT-L **53.6** vs supervised 49.9 (**+3.7**).
- **Classification transfer (Table 6):** strong scaling with model size on iNaturalist (2017/2018/2019); on iNaturalist and Places (205/365) MAE surpasses the previous best results (those on Places came from pre-training on billions of images). The largest model at image size 448 does so on all five data sets.
- **Linear probing (Table 12; on ImageNet-1K, not a transfer result):** MAE ViT-L 75.8% — substantially better than earlier masking-based methods, but still below contrastive MoCo v3 (77.6%). The paper says its observations suggest that linear separability "is not the sole metric for evaluating representation quality".

**Robustness (Table 13):** on four variants of the ImageNet validation set, the paper reports that supervised training "performs much worse" (e.g. ViT-H on ImageNet-Adversarial: MAE 68.2% vs 33.1%). In the table this holds for ViT-H on all four sets; with the small ViT-B, MAE is worse than supervised training on three of the four: Corruption (error 51.7 vs 45.8, lower is better), Rendition (48.3% vs 49.4%) and Sketch (34.5% vs 35.6%).

**Caution from the authors (Broader impacts, p. 9):** the method predicts content from the statistics of its training data, so it reflects biases in those data, and it may generate content that does not exist.

## Figures

> **Figures (11 of 11 — all backfilled 2026-06-22 via the poppler `pdftoppm` 200-DPI page-rasterize + Pillow crop fallback).** MAE's figures include the defining architecture schematic, reconstruction examples (ImageNet and COCO), ablation plots (masking ratio, training schedule, mask sampling, partial fine-tuning, model scaling), and appendix grids of uncurated samples. The Docling sidecar fails end-to-end on this figure-dense arXiv PDF (the `docling_parse` backend chokes on such PDFs — the Docling-defeat pattern proven on [Stable Diffusion](src-stable-diffusion-2022.md) / [DDPM](src-ddpm-2020.md) / [MoCo](src-moco-2019.md)), so each figure-bearing page was rendered to a 1700×2200 PNG and each figure cropped (caption text excluded — it is rendered as markdown below). Some crops are too tight: that of Figure 2 shows only the upper half of the figure, and those of Figures 1, 3, 7, 10 and 11 cut a little off an edge. `raw/` files are extractor ground-truth (never hand-edited); the manifest (`wiki/source-figures/src-mae-2021/manifest.json`) records each figure's page and pixel box. The result **tables are not figures** and are not extracted here: Table 3 is transcribed in **## Results**; of Tables 1, 2, 4 to 7, 12 and 13, selected values or findings are given in **## Results** and **## Method**. *(The eleven figures are taken from the paper and shown here to explain and discuss it. The diagrams, plots and grids are the authors' own; the photographs in them are not all theirs: the examples in Figures 2, 3, 4, 10 and 11 are images from the ImageNet and COCO validation sets, with the model's reconstructions of them. Figures 1 and 6 also contain photographs: the caption of Figure 6 says only that they are "from the validation set", and that of Figure 1 names no origin.)*

- **Figure 1 — the MAE architecture (the defining figure).** The pipeline: an input image is divided into patches, ~75% are **masked** (removed), and only the **visible** patches are fed to the (large) **encoder**; after encoding, **mask tokens** are re-introduced, and the full set is processed by a (small) **decoder** that **reconstructs the original image in pixels**. Between encoder and decoder, the blue-green squares are the encoded visible patches and the grey squares the mask tokens added after the encoder; the red column after the decoder is its output. The dots indicate that the sequence continues. After pre-training the decoder is discarded and the encoder is applied to uncorrupted images for recognition.
  ![Figure 1 — MAE architecture schematic](../figures/src-mae-2021/fig-01-page-1.png)
  *Source: He et al. (2021), "Masked Autoencoders Are Scalable Vision Learners", Fig 1 (p.1).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 2 — example reconstructions on ImageNet validation images.** Four rows of four triplets each, of which the crop below shows only the upper two (the second cut at the bottom): **masked input** (left; masking ratio 80% — only 39 of 196 patches visible), **MAE reconstruction** (middle), **ground-truth** (right). The reconstructions recover plausible structure and texture from very sparse visible patches. (No loss is computed on visible patches, so the model's output there is qualitatively worse; the paper intentionally does not overlay the output with the visible patches, to show the method's behaviour more fully.)
  ![Figure 2 — ImageNet val reconstruction examples](../figures/src-mae-2021/fig-02-page-2.png)
  *Source: He et al. (2021), "Masked Autoencoders Are Scalable Vision Learners", Fig 2 (p.2).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 3 — example reconstructions on COCO validation images (ImageNet-trained MAE).** Two rows of four triplets. The same MAE model weights as Figure 2 (trained on ImageNet) are applied to COCO images. The two right-most examples show reconstructions that differ from the ground truth but are, in the paper's words, **semantically plausible**.
  ![Figure 3 — COCO val reconstruction examples](../figures/src-mae-2021/fig-03-page-2.png)
  *Source: He et al. (2021), "Masked Autoencoders Are Scalable Vision Learners", Fig 3 (p.2).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 4 — reconstructions at higher masking ratios (75%/85%/95%).** Five rows: the **original**, then, for 75%, 85% and 95% masking, the masked input beside its reconstruction by an MAE pre-trained at 75% masking. Even at 95% masking (only ~10 of 196 patches visible), the predictions "differ plausibly from the original images, showing that the method can generalize".
  ![Figure 4 — reconstructions at higher masking ratios](../figures/src-mae-2021/fig-04-page-3.png)
  *Source: He et al. (2021), "Masked Autoencoders Are Scalable Vision Learners", Fig 4 (p.3).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 5 — masking ratio sweep.** Two stacked plots of ImageNet-1K validation accuracy (%) vs masking ratio (10–90%). **Top (fine-tuning)**: accuracy is relatively flat across 40–80% (84.5–85.0), peaking at 60% (85.0%) with the default 75% essentially tied (84.9%); even 90% masking (83.0%) stays above training from scratch (82.5%). **Bottom (linear probing)**: accuracy rises steadily with masking ratio to a peak at 75% (73.5%) — the paper notes a gap of up to ~20% over the lowest ratios (10% masking = 54.6%). The chosen 75% ratio is much higher than BERT's 15% or prior vision methods' 20–50%.
  ![Figure 5 — masking ratio ablation](../figures/src-mae-2021/fig-05-page-4.png)
  *Source: He et al. (2021), "Masked Autoencoders Are Scalable Vision Learners", Fig 5 (p.4). Image source: [arXiv:2111.06377](https://arxiv.org/abs/2111.06377). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The image was extracted from the paper's PDF by an automated tool (cropped to the figure) and was not otherwise edited.*

- **Figure 6 — mask sampling strategies.** Three panels showing reconstruction outputs from MAEs trained with different masking strategies (2 example images each: ambulance, fox). **Left (random 75%)**: the default. **Middle (block-wise 50%)**: removes large contiguous blocks; reconstructions are blurrier than with random sampling (harder task, higher training loss). **Right (grid-wise 75%)**: keeps one of every four patches in a regular grid; sharper reconstructions than with random sampling but lower representation quality (easier task). Random sampling achieves the best accuracy (Table 1f).
  ![Figure 6 — mask sampling strategies](../figures/src-mae-2021/fig-06-page-6.png)
  *Source: He et al. (2021), "Masked Autoencoders Are Scalable Vision Learners", Fig 6 (p.6).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 7 — training schedule length.** Two stacked plots of ImageNet-1K validation accuracy (%) vs pre-training epochs (100–1600, log-scale). **Top (fine-tuning)**: steady improvement from 82.3% (100 epochs) to 85.1% (1600 epochs). **Bottom (linear probing)**: steeper improvement from 57.3% to 75.1%; no saturation observed even at 1600 epochs. This is unlike contrastive methods (e.g., MoCo v3 saturates at 300 epochs for ViT-L); the paper adds that the MAE encoder sees only 25% of patches per epoch, against 200% (two-crop) or more in contrastive learning.
  ![Figure 7 — training schedule ablation](../figures/src-mae-2021/fig-07-page-6.png)
  *Source: He et al. (2021), "Masked Autoencoders Are Scalable Vision Learners", Fig 7 (p.6). Image source: [arXiv:2111.06377](https://arxiv.org/abs/2111.06377). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The image was extracted from the paper's PDF by an automated tool (cropped to the figure) and was not otherwise edited.*

- **Figure 8 — MAE pre-training vs supervised pre-training across model sizes.** ImageNet-1K fine-tuning accuracy (%) vs model parameters (M) for four training regimes: **MAE IN1K** (blue solid — ViT-B/L/H), **supervised IN1K our impl.** (grey dashed), **supervised IN1K [16]** (grey circles), and **supervised JFT-300M [16]** (grey dotted). MAE shows **stronger scaling** — the gain over supervised-from-scratch widens with model size (ViT-B: ~1 point; ViT-H: ~4 points). MAE on IN1K alone follows a trend similar to that of supervised JFT-300M pre-training; the authors take this to show that MAE can help scale up model sizes.
  ![Figure 8 — MAE vs supervised pre-training scaling](../figures/src-mae-2021/fig-08-page-7.png)
  *Source: He et al. (2021), "Masked Autoencoders Are Scalable Vision Learners", Fig 8 (p.7). Image source: [arXiv:2111.06377](https://arxiv.org/abs/2111.06377). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The image was extracted from the paper's PDF by an automated tool (cropped to the figure) and was not otherwise edited.*

- **Figure 9 — partial fine-tuning (MAE vs MoCo v3).** ImageNet-1K validation accuracy (%) vs number of fine-tuned Transformer blocks (0 = linear probing, 24 = full fine-tuning) for ViT-L. **MAE** (blue solid) starts lower at 0 blocks (73.5% vs MoCo v3's 77.6%) — its representations are less linearly separable — but **overtakes MoCo v3** (grey dashed) after tuning just 1 block (81.0% vs 79.9%) and stays consistently better throughout. The gap is 2.6% at 4 blocks. This shows MAE learns strong **non-linear** features that perform well when a non-linear head is tuned.
  ![Figure 9 — partial fine-tuning MAE vs MoCo v3](../figures/src-mae-2021/fig-09-page-7.png)
  *Source: He et al. (2021), "Masked Autoencoders Are Scalable Vision Learners", Fig 9 (p.7). Image source: [arXiv:2111.06377](https://arxiv.org/abs/2111.06377). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The image was extracted from the paper's PDF by an automated tool (cropped to the figure) and was not otherwise edited.*

- **Figure 10 — uncurated random reconstruction samples (ImageNet validation).** A large grid of triplets (masked input | MAE reconstruction | ground-truth) at 75% masking, drawn randomly from ImageNet validation without curation.
  ![Figure 10 — uncurated ImageNet val reconstruction grid](../figures/src-mae-2021/fig-10-page-13.png)
  *Source: He et al. (2021), "Masked Autoencoders Are Scalable Vision Learners", Fig 10 (p.13).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 11 — uncurated random reconstruction samples (COCO validation).** Same format as Figure 10 but on COCO validation images, using an MAE trained on ImageNet.
  ![Figure 11 — uncurated COCO val reconstruction grid](../figures/src-mae-2021/fig-11-page-14.png)
  *Source: He et al. (2021), "Masked Autoencoders Are Scalable Vision Learners", Fig 11 (p.14).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*


## Key innovation
Two coupled designs make masked-image modeling both *effective* and *efficient*: (1) a **very high masking ratio (75%)** that turns reconstruction into a task demanding holistic understanding (defeating image redundancy); and (2) an **asymmetric encoder-decoder** where the heavy encoder processes only the visible patches (no mask tokens) and a lightweight, discard-after-pre-training decoder handles the full set. Together they let large ViTs be self-supervised on ImageNet-1K alone, in less total time than the other methods the paper compares (on the same hardware), and with representations that transfer better than supervised pre-training on detection and segmentation.

## Lineage

**Grew out of**

- Vincent, 2008, Extracting and composing robust features with denoising autoencoders (`vincent2008denoising`; method; no page here). For: masked autoencoder (MAE). Kept: corrupting the input and training an encoder and decoder to restore the original signal. Changed: the corruption is the removal of most patches, encoder and decoder are asymmetric, the loss is computed only on masked patches. “The idea of masked autoencoders, a form of more general denoising autoencoders \[58\], is natural and applicable in computer vision as well.” (PDF p. 1)
- Vincent, 2010, Stacked denoising autoencoders (`vincent2010stacked`; idea; no page here). For: masked autoencoder (MAE). Kept: masking as the way to corrupt the input of an autoencoder that learns to reconstruct the original. Changed: random patches of the image are masked, and a high proportion of them, where the earlier work is described as masking pixels; the encoder works only on the visible patches and a lightweight decoder reconstructs the image. “The pioneering work ... \[59\] presents masking as a noise type in DAE.” (PDF p. 3)
- [BERT](src-bert-2018.md) (`devlin2019bert`; idea). For: masked autoencoder (MAE). Kept: removing a part of the input, marking it with a learned mask token and learning to predict what is missing. Changed: moved from words to image patches: most of the image is masked, pixels are predicted, and mask tokens enter only at the decoder. “The solutions, based on autoregressive language modeling in GPT \[47, 48, 4\] and masked autoencoding in BERT \[14\], are conceptually simple: they remove a portion of the data and learn to predict the removed content.” (PDF p. 1)
- [ViT](src-vit-2020.md) (`dosovitskiy2021vit`; method). For: asymmetric encoder-decoder architecture. Kept: the division of the image into patches and the Transformer encoder that processes them. Changed: the encoder is applied only to the visible patches, and a small separate decoder is added. “MAE encoder. Our encoder is a ViT \[16\] but applied only on visible, unmasked patches. Just as in a standard ViT, our encoder embeds patches by a linear projection with added positional embeddings” (PDF p. 3)

**Source not named**

- asymmetric design with a small decoder, and the very high masking ratio: presented as the paper's own, no source named.

**Led to**

- [I-JEPA](src-ijepa-2023.md) (idea)
- [Segment Anything](src-segment-anything-2023.md) (weights)
- [VirTues](src-virtues-2026.md) (method)
- [FAHR-Face](src-fahr-face-2026.md) (method and weights)

## Connections

- [src-bert-2018](src-bert-2018.md) (builds-on) BERT: MAE carries BERT's masked pre-training from text to images: a part of the input is hidden and a model learns to predict it. MAE hides a far larger share and predicts pixels instead of words.
- [src-vit-2020](src-vit-2020.md) (builds-on) ViT: MAE takes from ViT the cutting of an image into patches and the encoder that processes them. The change is that this encoder sees only the visible patches; a small second network then reconstructs the hidden ones.
- [src-dall-e-2021](src-dall-e-2021.md) (uses) DALL-E: MAE tests a version that predicts image codes supplied by a DALL-E tool. Predicting adjusted pixel values was simpler and worked at least as well.
- [src-fpn-2016](src-fpn-2016.md) (uses) FPN: For the test in object detection the paper fits ViT to a feature pyramid network: ViT gives feature maps of a single scale, so these are enlarged or reduced to several scales, on which the pyramid is built.
- [src-mask-rcnn-2020](src-mask-rcnn-2020.md) (uses) Mask R-CNN: To test whether its pre-training helps in finding and outlining objects in images, the paper trains Mask R-CNN further with the MAE encoder as its backbone, the part that reads the image.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: Encoder and decoder of MAE are stacks of Transformer blocks, and both are told the position of each patch by the sine-cosine scheme that the paper credits to the original Transformer.
- [src-byol-2020](src-byol-2020.md) (compares-with) BYOL: BYOL learns from the similarity between views of an image and loses accuracy when cropping is the only change made to the images. MAE reconstructs hidden patches and works well with cropping alone; the paper presents this as a clear difference.
- [src-dino-2021](src-dino-2021.md) (compares-with) DINO: The paper compares MAE with DINO, an earlier method that also trains Vision Transformers without labels. With the smaller model ViT-B, all methods in this comparison perform about equally well.
- [src-moco-2019](src-moco-2019.md) (compares-with) MoCo: The paper sets MAE beside MoCo v3, a later version of MoCo. MoCo v3 does better when only a simple linear classifier is trained on its features; MAE does better once one or more blocks of the network are trained further.
- [src-resnet-2015](src-resnet-2015.md) (compares-with) ResNet: The paper sets the size of its Vision Transformer beside that of ResNet-50, about ten times smaller. For object detection it gives the feature maps the same scales as in a standard ResNet.
- [src-simclr-2020](src-simclr-2020.md) (compares-with) SimCLR: SimCLR learns by comparing views of images and depends strongly on altering the images (data augmentation). MAE reconstructs hidden patches instead; the paper stresses that it works with cropping alone, while SimCLR then loses much of its accuracy.
- [src-simsiam-2021](src-simsiam-2021.md) (compares-with) SimSiam: MAE sets itself apart from methods such as SimSiam, which learn from the similarity between altered views of an image and depend strongly on those alterations. Rebuilding hidden image parts is, it says, a different direction.
- [data-augmentation](../concepts/data-augmentation.md) (contrasts-with) Data augmentation: In this method, hiding random parts of an image largely takes over the role of data augmentation. Because different parts are hidden each time, new training examples arise even without altering the images in other ways.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (applies) Self-supervised learning: The method learns from images without human labels: it hides random parts of an image and trains the model to restore them. The image itself thus supplies the right answer.
- [attention](../concepts/attention.md) (related) Attention: Encoder and decoder of MAE are built from Transformer blocks with self-attention. The cost of self-attention grows with the square of the number of patches, which is part of why leaving out the hidden patches speeds up training so much.
- [transformer-lineage](../lineages/transformer-lineage.md) (treated-in) Transformer lineage: Shows the descent of this work among related ones.
- [src-fahr-face-2026](src-fahr-face-2026.md) (led-to) FAHR-Face: A later paper whose core contribution grew out of this one.
- [src-ijepa-2023](src-ijepa-2023.md) (led-to) I-JEPA: A later paper whose core contribution grew out of this one.
- [src-segment-anything-2023](src-segment-anything-2023.md) (led-to) Segment Anything: A later paper whose core contribution grew out of this one.
- [src-virtues-2026](src-virtues-2026.md) (led-to) VirTues: A later paper whose core contribution grew out of this one.
- [src-bge-m3-2024](src-bge-m3-2024.md) (later-work) BGE-M3: A later paper that takes something from this work into its own.
- [src-c-pack-2023](src-c-pack-2023.md) (later-work) C-Pack: A later paper that takes something from this work into its own.
- [src-dinov2-2023](src-dinov2-2023.md) (later-work) DINOv2: A later paper that sets itself beside this work.
- [src-drifting-2026](src-drifting-2026.md) (later-work) Generative modeling via drifting: A later paper that takes something from this work into its own.
- [src-hugginggpt-2023](src-hugginggpt-2023.md) (later-work) HuggingGPT: A later paper that takes something from this work into its own.
- [src-pathology-fm-ensemble-2026](src-pathology-fm-ensemble-2026.md) (later-work) Ensemble of pathology foundation models: A later paper that takes something from this work into its own.
- [src-platonic-representation-jepa-2026](src-platonic-representation-jepa-2026.md) (later-work) Platonic Representation Hypothesis with JEPAs: A later paper that takes something from this work into its own.
- [src-radar-2026](src-radar-2026.md) (later-work) RADAR: A later paper that takes something from this work into its own.

## Common confusions
- **MAE vs BERT.** Same mask-and-predict idea, but MAE masks **75%** (vs BERT's 15%) because images are far more redundant than text; MAE reconstructs **pixels** (low-semantic) whereas BERT predicts **words** (high-semantic); and MAE keeps mask tokens **out of the encoder**.
- **MAE vs contrastive & related joint-embedding SSL (SimCLR / MoCo / BYOL / SimSiam).** MAE is reconstructive (sometimes called *generative* self-supervision, which is not the paper's word: MAE is built to learn features, not to make new images) — it reconstructs masked pixels rather than matching embeddings of two augmented views. Unlike the *contrastive* subset (SimCLR, MoCo) it uses no negative pairs, and unlike all of these joint-embedding methods it needs *minimal or no* data augmentation (they depend heavily on it). (The paper speaks of "contrastive and related methods". BYOL and SimSiam use no negative pairs: in the paper's words, they model "only similarity". Background, not from this paper: DINO, which the paper only lists in its Table 3, uses none either; it learns by self-distillation.) Against MoCo v3 with ViT-L, MAE has *lower linear-probing* but *higher fine-tuning / partial-FT / transfer* accuracy.
- **MAE vs BEiT.** Both are masked-image modeling, but BEiT predicts discrete **dVAE tokens** (requiring a tokenizer pretrained on 250M images); MAE reconstructs **pixels** directly — simpler, 3.5× faster per epoch, and at least as accurate.
- **MAE's decoder is not the decoder of GPT or of the original Transformer.** It does not write a text piece by piece: it takes all patch positions at once, fills in the hidden ones and is discarded after pre-training. *(This wiki's remark.)*
- **MAE here is not the error measure.** It stands for *masked autoencoder*, not *mean absolute error*; the training loss is a mean *squared* error. *(This wiki's remark.)*
- **Linear probing ≠ representation quality.** MAE's features are *less linearly separable* (lower linear probe) yet *stronger non-linear* features (better fine-tuning, partial fine-tuning, and transfer). Don't rank MAE by linear probing alone.
- **The "autoencoder" is asymmetric.** Unlike a classical (symmetric) autoencoder, MAE's encoder sees only the *partial* (visible) input and the decoder is deliberately small and discarded after pre-training.
- **Mask-token placement is the efficiency trick.** Mask tokens go only in the lightweight **decoder**, never the encoder — this is what gives both the speedup and the accuracy gain.
- **MAE vs iGPT.** In the paper's words iGPT "operates on sequences of pixels and predicts unknown pixels"; MAE works on patches and reconstructs the masked ones.

## Glossary terms
- **Masked autoencoder (MAE)** — a denoising autoencoder that masks input patches and reconstructs them.
- **Asymmetric encoder-decoder** — a large encoder on visible patches + a small decoder on the full token set; decoder discarded after pre-training.
- **Masking ratio** — fraction of patches removed (default 75%).
- **`[mask]` token** — a shared, learned vector inserted (in the decoder) to mark a missing patch's location.
- **Reconstruction target** — the pixels (optionally per-patch normalized) the decoder predicts; MSE loss on masked patches only.
- **Linear probing** — train a linear classifier on frozen pre-trained features.
- **Partial fine-tuning** — fine-tune only the last few Transformer blocks (0 blocks = linear probing; all = full fine-tuning).
- **Masked image modeling (MIM)** — the family of self-supervised methods that mask and predict image content (e.g. MAE, BEiT); the paper calls it "masked image encoding".
- **Denoising autoencoder (DAE)** — classical autoencoder trained to restore a corrupted input.

## Quotes
- "Our MAE approach is simple: we mask random patches of the input image and reconstruct the missing pixels." (Abstract)
- "we ﬁnd that masking a high proportion of the input image, e.g., 75%, yields a nontrivial and meaningful self-supervisory task." (Abstract)
- "a vanilla ViT-Huge model achieves the best accuracy (87.8%) among methods that use only ImageNet-1K data." (Abstract)
- "Simple algorithms that scale well are the core of deep learning." (§6 Discussion and Conclusion, p.8)

## Open Questions
- MAE beyond images: video, audio, and multimodal masked autoencoding (later VideoMAE, AudioMAE, multimodal MAE).
- Why does linear probing lag contrastive while fine-tuning/transfer wins? The right metric for "representation quality" remains debated.
- Health-research bridge: MAE-style self-supervised pre-training on large *unlabeled* medical-imaging corpora (radiology, pathology, retinal) — could it reduce the labeled-data burden that limits clinical CV, the same way it freed ImageNet-1K-only ViT training? (The owner's AI-method → health-application translation goal.)

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-22 [figures + re-audit] Backfilled all 11 figures (Figs 1–9 main-body + appendix Figs 10–11) into `## Figures` via the poppler `pdftoppm` 200-DPI rasterize + Pillow crop Docling-defeat fallback; added `figures_manifest`. A dedicated extraction subagent produced the crops + draft descriptions; the orchestrator **independently re-viewed all 11** and corrected 3 slips at commit A (Fig 5 fine-tune peak is 85.0 at 60%, not 75%/84.9; Fig 2 four triplets per row; Fig 3 re-cropped — its lower triplet row had been clipped). Because this is a non-cosmetic edit to an `ai-verified` page (CLAUDE.md §6 editor-requeue duty), a full re-audit followed: **Gate 1** (7 theme-rounds) passed (0 Critical, 0 Major, 2 Minor — plus **1 Major surfaced & fixed**: the Results "75% optimal for *both*" over-claim → the paper's "works well for both" with the precise 60%/75% peak noted; also removed a now-stale figure-backfill TODO from Open Questions and aligned the Fig 5 linear-probe gap to the paper's "~20%"; the `[mask]`-vs-paper-`[M]` notation left as a teaching-clarity choice). **Gate 2** cross-model (codex / GPT-5, `gpt-5.5`) PASS (19/19 verified, 0 mismatch, 0 EXTRACTION-SUSPECT). **Gate 3** teaching/coherence/lineage passed (1 non-actionable Minor — the Fig 9 "2.6% gap" is the paper's own verbatim text value). Stays `ai-verified`; `audited_on` + `cross_model_verified_on` refreshed to 2026-06-22. Reports: `_meta/audit-reports/2026-06-22-0650-src-mae-2021-reaudit.md` (audit-id `c5ad1eff`) + `_meta/audit-reports/2026-06-22-0651-src-mae-2021-gate3-reaudit.md` (gate3-id `d8fc289b`).

</details>

