---
title: "An image is worth 16x16 words: Transformers for image recognition at scale (ViT)"
type: source
tags: [ViT, transformer, attention, self-attention, CV, image-classification, pretraining, CNN]
created: 2026-06-21
last_updated: 2026-12-28
status: cross-verified
sources: [dosovitskiy2021vit]
citation_key: dosovitskiy2021vit
arxiv_id: "2010.11929"
year: 2021
category: vit-ssl
architecture_family: transformer
paradigm: supervised
task: image-classification
venue: "ICLR 2021"
key_innovation: "A pure Transformer applied directly to sequences of fixed-size image patches (patches treated as tokens) matches or exceeds state-of-the-art CNNs on many image-classification benchmarks when pre-trained at large scale, removing the need for convolution-specific inductive biases."
lineage: [vaswani2017attention, cordonnier2020attention]
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.29.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale (2021)

## TL;DR
The Vision Transformer (ViT) shows that the convolution-free Transformer — already dominant in NLP — can be applied **directly to images** by cutting an image into a grid of fixed-size patches (e.g. 16×16 pixels), linearly embedding each patch as a "token", and feeding the sequence to a standard Transformer encoder. With minimal vision-specific design, ViT comes close to or beats the best CNNs of its time on image classification **when pre-trained on very large datasets** (14M–300M images), while using substantially less pre-training compute. Its best model reaches 88.55% top-1 on ImageNet.

## 🎓 For the newcomer

- **Intuition.** A CNN looks at an image through small sliding filters and slowly builds up a global picture layer by layer; locality and translation-equivariance are *baked into* its design. ViT throws that design away. It chops the image into a grid of fixed patches (each 16×16 pixels in the models of the title), flattens each patch into a vector, and treats the image like a **sentence of patch-"words"** fed to a vanilla Transformer. Because the Transformer's [self-attention](../concepts/self-attention.md) lets every patch directly "look at" every other patch from the very first layer, ViT has *global* context immediately — but it has far fewer built-in spatial assumptions than a CNN, so it must learn most spatial relations from data. The paper's headline finding: with enough pre-training data, "large scale training trumps inductive bias" — the data-hungry ViT overtakes the assumption-rich CNN.
- **Prerequisites.**
  - [src-transformer-2017](src-transformer-2017.md) — the Transformer encoder ViT adopts almost unchanged (multi-head self-attention, LayerNorm, residual connections, MLP blocks).
  - [attention](../concepts/attention.md) — self-attention and multi-head attention, the core operation.
  - [src-bert-2018](src-bert-2018.md) — where the prepended learnable `[class]` token and the "Base/Large" model sizes come from.
  - [src-resnet-2015](src-resnet-2015.md) — the CNN family that was still state of the art in large-scale image recognition and serves as ViT's baseline (as "BiT" ResNets).
  - *inductive bias* — the prior assumptions a model architecture encodes (see Glossary); ViT's whole story is about having *less* of it.
- **Analogy** *(illustration, not an identity)*. The central result — a model with **few built-in assumptions needs lots of data** to beat one with strong assumptions — is the bias–variance / parametric-vs-nonparametric trade-off epidemiologists know well. A fully parametric model (e.g. a Weibull survival model, which fixes the mathematical form of the baseline hazard) is efficient and often wins in **small samples** because its assumptions substitute for data; a flexible, assumption-light estimator (e.g. a fully nonparametric / machine-learning estimator) needs a **large sample** to perform well but can dominate once data is abundant. The CNN is the assumption-rich model (locality, translation-equivariance "baked in"); ViT is the assumption-light one — it loses to CNNs on ImageNet-only pre-training (small data) and wins on JFT-300M (large data). *(Analogy only: ViT's "assumptions" are architectural, not a likelihood's parametric form.)*
- **Why it mattered** *(post-publication historical impact, not a claim of the paper itself)*. ViT helped to end the CNN's long-standing dominance as the default vision backbone, showing one architecture — the Transformer — could serve both language and vision. It launched the vision-transformer era ([MAE](src-mae-2021.md), DeiT, Swin, BEiT, DINO) and the patch-tokenization idea now underpins modern multimodal and generative models — [CLIP](src-clip-2021.md) uses a ViT as one of its two kinds of image encoder, and [DiT](src-dit-2023.md) (diffusion on patch tokens) builds on it.

## Background
Self-attention-based Transformers (Vaswani et al., 2017) had become the model of choice in NLP, where the dominant recipe is large-corpus pre-training followed by task-specific fine-tuning (e.g. BERT's denoising objective, the GPT line's language modeling). With Transformers' efficiency and scalability, models of >100B parameters were being trained with no sign of performance saturation.

In computer vision, by contrast, convolutional architectures remained dominant. Among prior attempts to bring attention into vision, some (i) combined self-attention with CNNs (augmenting feature maps, or post-processing CNN outputs for detection/video/classification), others (ii) used specialized attention patterns, some of them replacing convolutions entirely (local neighborhood attention, Sparse Transformers, axial attention). Those that replace convolutions entirely are theoretically efficient but had not been scaled effectively on modern hardware accelerators because of their specialized patterns, so classic ResNet-like architectures were still state of the art at large scale.

The most closely related prior model (Cordonnier et al., 2020) extracts 2×2 patches and applies full self-attention — but the small patch size limits it to low-resolution images. ViT goes further: it uses larger patches, handles medium-resolution images, and — crucially — demonstrates that **large-scale pre-training** makes a vanilla Transformer competitive with or better than state-of-the-art CNNs. Another related model, image GPT (iGPT), applies Transformers generatively to image pixels (after reducing resolution and colour space) and reaches at most 72% on ImageNet when its representation is fine-tuned or probed linearly.

## Method

### Patch embedding (turning an image into a token sequence)
A standard Transformer takes a 1D sequence of token embeddings. To handle a 2D image $`x \in \mathbb{R}^{H \times W \times C}`$, ViT reshapes it into a sequence of flattened 2D patches $`x_p \in \mathbb{R}^{N \times (P^2 \cdot C)}`$, where $`(H, W)`$ is the image resolution, $`C`$ the number of channels, $`(P, P)`$ the patch resolution, and $`N = HW/P^2`$ the number of patches — which is also the effective input sequence length. Each flattened patch is mapped to a constant latent dimension $`D`$ (used throughout all layers) by a trainable linear projection $`E`$; its outputs are the **patch embeddings**.

A learnable `[class]` embedding (à la BERT) is prepended to the patch sequence ($`z_0^0 = x_\text{class}`$); the encoder's output at this position, $`z_L^0`$, serves as the image representation $`y`$. Standard **learnable 1D position embeddings** $`E_\text{pos}`$ are added (the paper found no significant gain from 2D-aware position embeddings — Appendix D.4).

```math
z_0 = [\,x_\text{class};\, x_p^1 E;\, x_p^2 E;\, \cdots;\, x_p^N E\,] + E_\text{pos}, \quad E \in \mathbb{R}^{(P^2 \cdot C) \times D},\; E_\text{pos} \in \mathbb{R}^{(N+1) \times D} \qquad (1)
```

```math
z'_\ell = \text{MSA}(\text{LN}(z_{\ell-1})) + z_{\ell-1}, \qquad \ell = 1 \dots L \qquad (2)
```

```math
z_\ell = \text{MLP}(\text{LN}(z'_\ell)) + z'_\ell, \qquad \ell = 1 \dots L \qquad (3)
```

```math
y = \text{LN}(z_L^0) \qquad (4)
```

### Encoder
The encoder is the standard Transformer (Vaswani et al., 2017): $`L`$ alternating layers of multi-head self-attention (MSA) and MLP blocks. **LayerNorm (LN) is applied before every block, and residual connections after every block** (pre-norm). The MLP has two layers with a GELU non-linearity. The classification head is an MLP with one hidden layer at pre-training time and a single linear layer at fine-tuning time.

Multi-head self-attention (Appendix A) is the usual qkv attention: for an input sequence $`z \in \mathbb{R}^{N \times D}`$,

```math
[q, k, v] = z\,U_{qkv}, \quad U_{qkv} \in \mathbb{R}^{D \times 3D_h} \qquad (5)
```

```math
A = \text{softmax}\!\left(qk^\top / \sqrt{D_h}\right), \quad A \in \mathbb{R}^{N \times N} \qquad (6)
```

```math
\text{SA}(z) = A\,v \qquad (7)
```

```math
\text{MSA}(z) = [\text{SA}_1(z);\, \text{SA}_2(z);\, \cdots;\, \text{SA}_k(z)]\,U_\text{msa}, \quad U_\text{msa} \in \mathbb{R}^{k \cdot D_h \times D} \qquad (8)
```

with $`k`$ heads run in parallel; to keep compute and the number of parameters constant as $`k`$ changes, $`D_h`$ is typically set to $`D/k`$.

### Inductive bias
ViT has much less image-specific inductive bias than a CNN. In CNNs, locality, 2D neighborhood structure, and translation equivariance are baked into every layer. In ViT, only the MLP layers are local and translation-equivariant; the self-attention layers are global. The 2D neighborhood structure is used **very sparingly** — only when cutting the image into patches, and when adjusting position embeddings for a different resolution at fine-tuning. All spatial relations between patches must otherwise be learned from scratch.

### Hybrid architecture
As an alternative to raw image patches, the input sequence can be formed from the feature maps of a CNN (the patch-embedding projection is applied to CNN feature-map patches). As a special case, patches of spatial size 1×1 mean the CNN feature map is simply flattened and projected.

### Fine-tuning and higher resolution
ViT is typically pre-trained on large datasets and fine-tuned to smaller downstream tasks. For fine-tuning, the pre-trained head is removed and a zero-initialized $`D \times K`$ feedforward layer is attached ($`K`$ = number of downstream classes). It is often beneficial to fine-tune at **higher resolution** than pre-training; the patch size is kept the same, giving a longer effective sequence. Since the pre-trained position embeddings may no longer be meaningful at the new resolution, ViT performs **2D interpolation** of them according to their location in the original image — the only point besides patch extraction where a 2D inductive bias is manually injected.

### Model variants (Table 1)
Configurations are based on BERT; notation `ViT-L/16` means the "Large" variant with 16×16 input patches (sequence length is inversely proportional to the square of the patch size, so smaller patches cost more compute).

| Model | Layers | Hidden size $`D`$ | MLP size | Heads | Params |
|---|---|---|---|---|---|
| ViT-Base | 12 | 768 | 3072 | 12 | 86M |
| ViT-Large | 24 | 1024 | 4096 | 16 | 307M |
| ViT-Huge | 32 | 1280 | 5120 | 16 | 632M |

### Training setup
- **Pre-training datasets**: ImageNet (ILSVRC-2012; 1k classes, 1.3M images), ImageNet-21k (21k classes, 14M images), and the in-house JFT-300M (18k classes, 303M high-resolution images). Pre-training sets are de-duplicated w.r.t. the downstream test sets.
- **Optimizer**: Adam ($`\beta_1 = 0.9`$, $`\beta_2 = 0.999`$), image resolution 224, batch size 4096, weight decay 0.1 (found useful for transfer of all models); linear LR warmup and decay. Table 3 shows that this is the setting for JFT-300M: weight decay is 0.03 for ImageNet-21k and 0.3 for ImageNet, where the learning rate decays along a cosine. Notably, the paper trains its ResNet baselines with Adam too (slightly better than SGD in their setting — Appendix D.1).
- **Fine-tuning**: SGD with momentum 0.9, batch size 512; cosine LR decay; gradient clipping at global norm 1; fine-tuning resolution usually 384. For the Table-2 ImageNet numbers, ViT-L/16 was fine-tuned at 512 and ViT-H/14 at 518, with Polyak averaging (factor 0.9999).
- **Metrics**: fine-tuning accuracy (main focus) and few-shot linear accuracy (a linear classifier fitted by closed-form regularized least squares on the frozen representations of a small subset of the training images, used for cheap on-the-fly evaluation).

## Results

**State-of-the-art comparison (Table 2).** By the paper's summary, ViT pre-trained on JFT-300M outperforms ResNet-based baselines on all reported benchmarks while using substantially less pre-training compute. Columns are ViT-H/14 (JFT), ViT-L/16 (JFT), ViT-L/16 (ImageNet-21k), BiT-L (ResNet152×4, also pre-trained on JFT-300M), and Noisy Student (EfficientNet-L2, semi-supervised on ImageNet and on JFT-300M without its labels). Values are accuracies in % (best in **bold**); where a ± stands, they are mean ± standard deviation over three fine-tuning runs. The last row is the pre-training cost.

| Benchmark | ViT-H/14 (JFT) | ViT-L/16 (JFT) | ViT-L/16 (I21k) | BiT-L (R152×4) | Noisy Student (EffNet-L2) |
|---|---|---|---|---|---|
| ImageNet | **88.55** ± 0.04 | 87.76 ± 0.03 | 85.30 ± 0.02 | 87.54 ± 0.02 | 88.4/88.5* |
| ImageNet ReaL | **90.72** ± 0.05 | 90.54 ± 0.03 | 88.62 ± 0.05 | 90.54 | 90.55 |
| CIFAR-10 | **99.50** ± 0.06 | 99.42 ± 0.03 | 99.15 ± 0.03 | 99.37 ± 0.06 | − |
| CIFAR-100 | **94.55** ± 0.04 | 93.90 ± 0.05 | 93.25 ± 0.05 | 93.51 ± 0.08 | − |
| Oxford-IIIT Pets | **97.56** ± 0.03 | 97.32 ± 0.11 | 94.67 ± 0.15 | 96.62 ± 0.23 | − |
| Oxford Flowers-102 | 99.68 ± 0.02 | **99.74** ± 0.00 | 99.61 ± 0.02 | 99.63 ± 0.03 | − |
| VTAB (19 tasks) | **77.63** ± 0.23 | 76.28 ± 0.46 | 72.72 ± 0.21 | 76.29 ± 1.70 | − |
| TPUv3-core-days | 2.5k | 0.68k | 0.23k | 9.9k | 12.3k |

*(\*Slightly improved 88.5% result reported in Touvron et al. (2020).)*

- The paper says that the smaller ViT-L/16 (JFT-300M) **outperforms BiT-L on all tasks** while requiring far less compute (0.68k vs 9.9k TPUv3-core-days). *(In its own Table 2 it does not lead on two benchmarks: on ImageNet ReaL the two are tied, 90.54 each, and on VTAB they are nearly level, 76.28 ± 0.46 against 76.29 ± 1.70 for BiT-L.)* The ViT-L/16 pre-trained on the *public* ImageNet-21k also performs well on most datasets *(though below BiT-L in every accuracy row of Table 2)*, and can be trained on a standard cloud TPUv3 with 8 cores in ≈30 days. *(The paper cautions that this raw compute comparison may not reflect the architecture alone: pre-training efficiency may also be affected by training schedule, optimizer, weight decay, etc.; the controlled architecture-vs-compute comparison is the §4.4 scaling study below.)*
- **Pre-training data requirements (§4.3).** Measured by ImageNet accuracy after fine-tuning: pre-trained on ImageNet only (smallest), ViT-Large underperforms ViT-Base despite moderate regularization; on ImageNet-21k they are comparable; only on JFT-300M does the full benefit of larger ViT models appear. The BiT CNNs beat ViT on small-dataset pre-training but ViT overtakes as the dataset grows — "large scale training trumps inductive bias."
- **Scaling study (§4.4).** Across a controlled set of ResNets, ViTs, and hybrids pre-trained on JFT-300M, Vision Transformers dominate ResNets on the performance/compute trade-off, using roughly **2–4× less compute** to reach the same performance (averaged over 5 datasets). Hybrids slightly outperform pure ViT at small compute budgets, but the gap vanishes for larger models. ViT does not appear to saturate within the range tried.
- **Inspecting ViT (§4.5).** The learned patch-projection filters resemble plausible basis functions; learned position embeddings encode 2D image distance (closer patches → more similar embeddings, with row/column structure). "Attention distance" (analogous to CNN receptive field) is highly variable across heads in low layers — some attend globally, some locally — and increases with depth.
- **Self-supervision (§4.6, preliminary).** A masked-patch-prediction objective (mimicking BERT's masked language modeling; corrupt 50% of patch embeddings, predict the 3-bit mean color; pre-trained on JFT, though the appendix reports similar gains when pre-training on ImageNet) gives ViT-B/16 **79.9%** on ImageNet — a significant +2% improvement over training from scratch, but still 4% behind supervised pre-training. (Contrastive pre-training was left to future work.)
- **ObjectNet (§D.9).** The flagship ViT-H/14 reaches 82.1% top-5 and 61.7% top-1 accuracy.

## Figures
**8 of the paper's 14 figures are embedded** — all 7 main-text figures (Figs 1–7) plus the appendix attention-map grid (Fig 14). The 6 remaining figures are appendix ablation/diagnostic plots **not** extracted in this pass: Fig 8 (scaling individual model dimensions), Fig 9 (class-token vs global-average-pooling head), Fig 10 (position-embedding similarity of ViT-L/16 trained with different hyperparameters), Fig 11 (attention distance by head/depth — the appendix companion to Fig 7-right), Fig 12 (wall-clock timing and per-core batch size across architectures), and Fig 13 (axial-attention models). Each description below is grounded in the rendered crop that was visually verified, not in the caption text. (Figures were backfilled via the poppler `pdftoppm` 200-DPI rasterize + Pillow crop fallback — the Docling sidecar tends to fail on figure-dense ICLR PDFs.)

### Main figures

- **Figure 1 — Model overview.** *Left (Vision Transformer):* an input image is split into a grid of fixed-size patches; each patch is flattened and passed through a **Linear Projection of Flattened Patches**, and the resulting patch embeddings — each summed with a **position embedding** and preceded by an extra learnable `[class]` token (position `0*`) — form the token sequence fed to the **Transformer Encoder**; the encoder's output at the `[class]` position goes to an **MLP Head** that predicts the class. *Right (Transformer Encoder):* the encoder block repeated L×, from **Embedded Patches** through **Norm → Multi-Head Attention** (with a residual connection) then **Norm → MLP** (with a residual connection) — the pre-norm placement.
  ![Figure 1 — ViT model overview: patchify → linear projection + position + [class] token → Transformer encoder → MLP head, with the encoder block detailed at right](../figures/src-vit-2020/fig-01-page-3.png)
  *Source: Dosovitskiy et al. (2021), "An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale", Fig 1 (p.3).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 2 — VTAB performance breakdown.** Four bar-chart panels, each with its own accuracy scale that does not start at zero (y-axis **Accuracy [%]**), comparing four methods — **ViT-H/14** (blue), **BiT-L (ResNet152×4)** (magenta), **VIVI-Ex-100% (R50×3)** (green), and **S4L (R50×1)** (gold) — on the overall **VTAB (19 tasks)** score and its three task groups **Natural (7 tasks)**, **Specialized (4 tasks)**, and **Structured (8 tasks)**. ViT-H/14 (blue) leads on the overall VTAB score and in the Natural and Structured groups; on Specialized it and BiT-L are close — the paper (§4.2) describes the top two there as "similar".
  ![Figure 2 — bars of VTAB accuracy by method, for all 19 VTAB tasks together and for the Natural, Specialized, and Structured task groups](../figures/src-vit-2020/fig-02-page-6.png)
  *Source: Dosovitskiy et al. (2021), "An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale", Fig 2 (p.6).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 3 — Transfer to ImageNet vs pre-training dataset.** Top-1 ImageNet accuracy (y-axis, 70–90%) after pre-training on three increasingly large datasets along the x-axis (**ImageNet → ImageNet-21k → JFT-300M**). The grey **shaded band** is the BiT ResNets' performance region; the coloured dots are ViT variants (B/32, B/16, L/32, L/16, H/14; the dots differ in size, which the paper does not explain). After pre-training on ImageNet only ViT-B/16 lies inside the BiT band; ViT-L/16 lies just below its lower edge, B/32 and L/32 further below. After JFT-300M ViT-H/14 lies just above the upper edge and the other ViTs inside the band. Larger ViT variants overtake smaller ones with more data.
  ![Figure 3 — ImageNet top-1 vs pre-training dataset, ViT dots against the grey BiT-ResNet band](../figures/src-vit-2020/fig-03-page-7.png)
  *Source: Dosovitskiy et al. (2021), "An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale", Fig 3 (p.7).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 4 — Linear 5-shot ImageNet vs JFT subset size.** Linear **5-shot** ImageNet accuracy (y-axis, 30–70%) versus the **number of JFT pre-training samples** (x-axis, log: 10M → 30M → 100M → 300M). The two BiT ResNets (ResNet50×1, ResNet152×2 — grey squares) start higher at the smallest subset (9M in the text) but **plateau** sooner than the larger ViTs (L/16, L/32), which gain most from more data; ViT-L/16 is highest at 300M. ViT-B/32 gains little after 30M, and the half-width "ViT-b/32" stays lowest from 30M on. (Per the caption, ViT-b is ViT-B with all hidden dimensions halved.)
  ![Figure 4 — linear 5-shot ImageNet top-1 vs number of JFT pre-training samples, BiT ResNets plateauing sooner than the larger ViTs](../figures/src-vit-2020/fig-04-page-7.png)
  *Source: Dosovitskiy et al. (2021), "An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale", Fig 4 (p.7).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 5 — Performance vs total pre-training compute.** Two scatter panels — **Average-5** (5-dataset mean transfer accuracy) and **ImageNet** — plotting transfer accuracy (y-axis) against **total pre-training compute** (x-axis, log exaFLOPs) for three architecture families: **Transformer (ViT)** (blue circles), **ResNet (BiT)** (grey squares), and **Hybrid** (orange crosses). At a fixed compute budget the ViTs generally sit above the ResNets; hybrids lead at small compute but the advantage vanishes for larger models.
  ![Figure 5 — transfer accuracy vs pre-training compute for ViT, ResNet, and hybrid models on Average-5 and ImageNet](../figures/src-vit-2020/fig-05-page-7.png)
  *Source: Dosovitskiy et al. (2021), "An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale", Fig 5 (p.7).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 6 — Attention from the output token to the input space.** Three example images (**Input** column) paired with their **Attention** map (right column): a dog on grass, an airplane in front of a cloud, and a snake among stones with a large yellow leaf. The paper cites the figure for its finding that the model attends to image regions that are semantically relevant for classification (§4.5). *(This page's own reading of the pictures: the dog and the airplane stand out against a darkened background; in the snake picture the yellow leaf stays at least as bright as the snake, so the map does not single out the animal.)* (Computed with Attention Rollout, which combines the attention weights of all layers: Appendix D.8, although the caption points to D.7.)
  ![Figure 6 — three Input/Attention image pairs: the dog and the airplane stand out against a darkened background, in the snake picture a yellow leaf also stays bright](../figures/src-vit-2020/fig-06-page-8.png)
  *Source: Dosovitskiy et al. (2021), "An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale", Fig 6 (p.8).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 7 — Inspecting the learned representation.** Three diagnostic panels. *Left* (ViT-L/32): the first 28 principal components of the learned linear patch-embedding **filters**, which resemble plausible basis functions. *Center* (ViT-L/32): **position-embedding similarity** — for each patch position (rows/columns 1–7), a tile shows the cosine similarity (colourbar −1…1) of its position embedding to all others; the learned embeddings recover 2D layout (a patch is most similar to itself and to others in its row/column). *Right* (ViT-L/16): **mean attention distance** in pixels (the analogue of CNN receptive-field size) per attention head against network depth — each dot is one of the 16 heads at one layer; low layers span very local to global heads, and attention distance grows with depth.
  ![Figure 7 — learned embedding filters (left), position-embedding cosine-similarity grid (center), and mean attention distance by head and depth (right)](../figures/src-vit-2020/fig-07-page-9.png)
  *Source: Dosovitskiy et al. (2021), "An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale", Fig 7 (p.9).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

### Appendix figure

- **Figure 14 — Further attention maps (random selection).** The appendix expansion of Figure 6: a grid of 128 numbered, randomly-selected further examples of attention from the output token to the input space, each panel an image with its attention visualization.
  ![Figure 14 — a grid of 128 numbered example attention maps, the appendix expansion of Figure 6](../figures/src-vit-2020/fig-14-page-21.png)
  *Source: Dosovitskiy et al. (2021), "An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale", Fig 14 (p.21).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
Treat an image as a sequence of patch tokens and process it with a **standard Transformer encoder** — no convolutional network, much less image-specific inductive bias. The paper's deeper contribution is empirical: it demonstrates that this simple, scalable design, *coupled with large-scale pre-training*, matches or exceeds the best CNNs of its time on many benchmarks at lower pre-training cost (trained on mid-sized data such as ImageNet without strong regularization, it stays a few percentage points *below* ResNets of comparable size, where the convolutional inductive bias earns its keep). From its experiment on JFT subsets of growing size (Figure 4) the paper concludes that this reinforces the intuition that the convolutional bias is useful for smaller datasets, while for larger ones learning the relevant patterns directly from data is sufficient, even beneficial.

## Lineage

**Grew out of**

- [Transformer](src-transformer-2017.md) (`vaswani2017attention`; method). For: Vision Transformer (ViT). Kept: the standard Transformer encoder: layers of multi-head self-attention and MLP blocks over a sequence of embedded tokens. Changed: the input is a sequence of linearly embedded image patches instead of words; only the encoder is kept, with a classification head trained on labelled images. “In model design we follow the original Transformer (Vaswani et al., 2017) as closely as possible.” (PDF p. 3)
- Cordonnier, 2020, On the relationship between self-attention and convolutional layers (`cordonnier2020attention`; method; no page here). For: Vision Transformer (ViT): a pure transformer applied directly to sequences of image patches, pre-trained at large scale and transferred to image classification. Kept: The image is cut into small patches, and full self-attention (every patch can draw on every other) is applied to them. Changed: The model is first trained on a very large scale, and larger images can be handled, where the earlier model with its very small patches suits only images of low resolution. “Most related to ours is the model of Cordonnier et al. (2020), which extracts patches of size 2 × 2 from the input image and applies full self-attention on top.” (PDF p. 2)

**Source not named**

- Supervised pre-training on very large image collections followed by transfer: earlier studies of this are named as neighbours, none as the source.

**Led to**

- [DeiT](src-deit-2020.md) (method)
- [DINO](src-dino-2021.md) (method)
- [MAE](src-mae-2021.md) (method)
- [DiT](src-dit-2023.md) (method)
- [DINOv2](src-dinov2-2023.md) (method)

## Connections

- [src-transformer-2017](src-transformer-2017.md) (builds-on) Transformer: ViT takes the encoder of the Transformer, a network first made for translating text, and changes it as little as possible. Instead of words it reads an image that has been cut into small patches.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: In their main experiments the authors train their own models, the ResNet baselines included, in the first stage with Adam, a gradient-based optimisation method. The later fine-tuning uses another method.
- [src-bert-2018](src-bert-2018.md) (uses) BERT: ViT adds an extra token similar to BERT's and uses its output to represent the image. It takes over the sizes of BERT's Base and Large models, not their trained weights, and a preliminary experiment imitates BERT's training task by predicting hidden image patches.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: ResNet, a convolutional network, has two roles here. In a modified form it is a model with which ViT is compared, and in the hybrid models its intermediate outputs replace the raw image patches as the input to the Transformer.
- [src-efficientnet-2019](src-efficientnet-2019.md) (compares-with) EfficientNet: ViT is compared with Noisy Student, a large EfficientNet trained using a mix of labelled and unlabelled images.
- [attention](../concepts/attention.md) (applies) Attention: ViT relies on self-attention in place of convolution: every image patch can draw on every other patch, so information from the whole image can be combined from the lowest layers on.
- [self-attention](../concepts/self-attention.md) (applies) Self-attention: The Vision Transformer treats an image as a sequence of patches. Self-attention lets it combine information from across the whole image, even in its lowest layers.
- [tokenization](../concepts/tokenization.md) (applies) Tokenization: The paper cuts an image into patches and feeds them to the model as a sequence, treating each patch in the same way as a word in a language application.
- [src-dall-e-2021](src-dall-e-2021.md) (related) DALL-E: Both represent images as sequences for a Transformer. ViT embeds patches directly to classify images, while DALL-E compresses images into discrete tokens for generating images from text.
- [normalization](../concepts/normalization.md) (related) Normalisation: The paper's image model rescales its numbers with layer normalisation before every block. In the networks used for comparison, batch normalisation, another form of this step, is replaced by group normalisation.
- [image-network-designs](../comparisons/image-network-designs.md) (treated-in) Image network designs: Sets this work beside others on the same question.
- [transformer-lineage](../lineages/transformer-lineage.md) (treated-in) Transformer lineage: Shows the descent of this work among related ones.
- [src-deit-2020](src-deit-2020.md) (led-to) DeiT: A later paper whose core contribution grew out of this one.
- [src-dino-2021](src-dino-2021.md) (led-to) DINO: A later paper whose core contribution grew out of this one.
- [src-dinov2-2023](src-dinov2-2023.md) (led-to) DINOv2: A later paper whose core contribution grew out of this one.
- [src-dit-2023](src-dit-2023.md) (led-to) DiT: A later paper whose core contribution grew out of this one.
- [src-mae-2021](src-mae-2021.md) (led-to) MAE: A later paper whose core contribution grew out of this one.
- [src-ai-virtual-cell-2024](src-ai-virtual-cell-2024.md) (later-work) AI virtual cell: A later review that describes this work.
- [src-blip-2022](src-blip-2022.md) (later-work) BLIP: A later paper that takes something from this work into its own.
- [src-clip-2021](src-clip-2021.md) (later-work) CLIP: A later paper that takes something from this work into its own.
- [src-drifting-2026](src-drifting-2026.md) (later-work) Generative modeling via drifting: A later paper that sets itself beside this work.
- [src-embeddinggemma-2-2026](src-embeddinggemma-2-2026.md) (later-work) EmbeddingGemma 2: A later paper that takes something from this work into its own.
- [src-fahr-face-2026](src-fahr-face-2026.md) (later-work) FAHR-Face: A later paper that takes something from this work into its own.
- [src-flashattention-2022](src-flashattention-2022.md) (later-work) FlashAttention: A later paper that takes something from this work into its own.
- [src-genie-2024](src-genie-2024.md) (later-work) Genie: A later paper that takes something from this work into its own.
- [src-hetmedagent-2026](src-hetmedagent-2026.md) (later-work) HetMedAgent: A later paper that sets itself beside this work.
- [src-hugginggpt-2023](src-hugginggpt-2023.md) (later-work) HuggingGPT: A later paper that takes something from this work into its own.
- [src-ijepa-2023](src-ijepa-2023.md) (later-work) I-JEPA: A later paper that takes something from this work into its own.
- [src-kimi-k3-2026](src-kimi-k3-2026.md) (later-work) Kimi K3: A later paper that takes something from this work into its own.
- [src-llava-2023](src-llava-2023.md) (later-work) LLaVA: A later paper that takes something from this work into its own.
- [src-oncoformer-2026](src-oncoformer-2026.md) (later-work) Oncoformer: A later paper that takes something from this work into its own.
- [src-panda-2023](src-panda-2023.md) (later-work) PANDA: A later paper that takes something from this work into its own.
- [src-pathology-fm-ensemble-2026](src-pathology-fm-ensemble-2026.md) (later-work) Ensemble of pathology foundation models: A later paper that takes something from this work into its own.
- [src-platonic-representation-jepa-2026](src-platonic-representation-jepa-2026.md) (later-work) Platonic Representation Hypothesis with JEPAs: A later paper that takes something from this work into its own.
- [src-radar-2026](src-radar-2026.md) (later-work) RADAR: A later paper that takes something from this work into its own.
- [src-segment-anything-2023](src-segment-anything-2023.md) (later-work) Segment Anything: A later paper that takes something from this work into its own.
- [src-swin-2021](src-swin-2021.md) (later-work) Swin Transformer: A later paper that takes something from this work into its own.
- [src-virtues-2026](src-virtues-2026.md) (later-work) VirTues: A later paper that takes something from this work into its own.

## Common confusions
- **ViT vs CNN.** ViT is *not* a CNN with attention bolted on; the plain ViT has no convolutional network (only the hybrid variant takes its input from a CNN). Its price is data hunger — it needs large-scale pre-training to learn the spatial structure a CNN gets for free.
- **`[class]` token vs global average pooling (GAP).** ViT uses a BERT-style `[class]` token by default, but Appendix D.3 shows GAP works similarly well — *given a different learning rate*; the choice is not what drives performance.
- **"16x16 words".** The title refers to the 16×16 patches of models such as ViT-L/16, not to a rule — the paper also uses 14×14 (ViT-H/14) and 32×32 (ViT-B/32) patches. In `ViT-L/16`, the `/16` is the patch size; smaller patches mean a longer sequence and more compute.
- **ViT vs iGPT.** iGPT is *generative*, pixel-level, unsupervised pre-training; ViT (main results) is *supervised*, patch-level. Don't conflate ViT's preliminary masked-patch experiment with later masked-image modeling ([MAE](src-mae-2021.md), BEiT): ViT's reported experiment corrupts 50% of the patch embeddings and predicts the mean colour of each corrupted patch (the authors also tried a coarse 4×4 version of the patch and its full pixels; all worked quite well, the full pixels slightly worse). MAE hides about 75% of the patches and reconstructs their pixels *(MAE: from its own page here)*.
- **ViT is supervised (here).** The headline ViT results come from *supervised* pre-training on labeled JFT-300M / ImageNet-21k; the self-supervised result (79.9%) is a small preliminary study, not the main contribution.
- **Pre-norm, not post-norm.** ViT applies LayerNorm *before* each sub-block (Eqs 2–3), unlike the original "Attention Is All You Need" post-norm placement *(this contrast is the page's own remark, see [src-transformer-2017](src-transformer-2017.md); the paper does not draw it)*.

## Glossary terms
- **Patch embedding** — the $`D`$-dimensional vector that the trainable linear projection $`E`$ makes of a flattened $`P^2{\cdot}C`$ patch.
- **`[class]` token** — a learnable embedding prepended to the patch sequence; its final-layer state is the image representation.
- **Position embedding** — learnable vectors, one per position in the patch sequence, added to the patch embeddings to encode location ("1D": patches are numbered in raster order, not by row and column); 2D-interpolated when fine-tuning at a new resolution.
- **Inductive bias** — prior assumptions encoded by an architecture (e.g. a CNN's locality and translation equivariance); ViT deliberately has little. Not bias in the epidemiological sense of a systematic error.
- **Translation equivariance** — if the image is shifted, the output shifts in the same way (not the same as invariance, where the output stays unchanged).
- **Multi-head self-attention (MSA)** — $`k`$ parallel scaled-dot-product attention heads whose outputs are concatenated and projected (Eqs 5–8).
- **Attention distance** — mean image-space distance spanned by a head's attention weights; ViT's analogue of CNN receptive-field size.
- **Few-shot linear accuracy** — accuracy of a linear classifier fitted by closed-form regularized least squares on the frozen features of a small subset of the training images ("5-shot" in the usual sense: five images per class; the paper does not spell this out); used for cheap evaluation. Not the few-shot *prompting* of language models ([few-shot](../concepts/few-shot.md)), where examples stand in the prompt and nothing is fitted.
- **JFT-300M** — Google's in-house dataset (18k classes, 303M images) used for large-scale pre-training.
- **VTAB** — the 19-task Visual Task Adaptation Benchmark (1000 training examples per task; Natural / Specialized / Structured groups).
- **BiT ResNet** — a ResNet with Group Normalization and standardized convolutions. *BiT-L* in Table 2 is the published "Big Transfer" model (Kolesnikov et al., 2020); *ResNet (BiT)* in Figures 4 and 5 are ResNets of this type that the ViT authors trained themselves. The grey *BiT* band in Figure 3 is described only as "BiT models of different sizes"; the paper does not say who trained them. For their own ResNets in Appendix D.1 the authors note that the numbers are lower than those published, since they pre-train only for 7 epochs, not 30.
- **TPUv3-core-days** — number of TPU v3 cores used × training time in days, so not elapsed days. Figure 5 uses another measure, the total number of calculations (exaFLOPs).
- **ImageNet ReaL** — ImageNet scored against cleaned-up validation labels (Beyer et al., 2020) instead of the original ones.

## Quotes
- "We show that this reliance on CNNs is not necessary and a pure transformer applied directly to sequences of image patches can perform very well on image classification tasks." (Abstract, p.1)
- "Image patches are treated the same way as tokens (words) in an NLP application." (§1 Introduction, p.1)
- "We find that large scale training trumps inductive bias." (§1 Introduction, p.2)
- "In model design we follow the original Transformer (Vaswani et al., 2017) as closely as possible. An advantage of this intentionally simple setup is that scalable NLP Transformer architectures – and their efficient implementations – can be used almost out of the box." (§3 Method, p.3)

## Open Questions
- ViT for dense prediction (detection, segmentation), which the paper flags as future work — later addressed by, e.g., Swin and SegFormer *(post-publication context, not from the paper)*. The paper itself points to the results of Carion et al. (2020, DETR) as a sign of promise.
- Self-supervised ViT pre-training: the preliminary masked-patch result is well behind supervised; how far can it close? (Taken up later by [MAE](src-mae-2021.md), BEiT and DINO; *post-publication context, not from the paper*.)
- Figure backfill (done 2026-06-22): Figures 1–7 (all main-text) + appendix Fig 14 embedded in `## Figures` via the poppler `pdftoppm` + Pillow fallback, each visually verified. The 6 remaining appendix ablation/diagnostic plots (Figs 8–13: model-dimension scaling, class-token vs GAP, position-embedding similarity under different training hyperparameters, attention distance, timing/batch-size, axial-attention models) are left for a possible future pass.
- How sensitive is the crossover, at which large-scale training outweighs inductive bias, to the *type* of data? *(That the labels of JFT-300M are noisy is known from outside this paper.)* Relevant to whether the finding transfers to domains with smaller, cleaner corpora (e.g. medical imaging).

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-21 — `draft → audit-passed` (Gate 1+2 passed; audit-id 4cd6a5ef; report `_meta/audit-reports/2026-06-21-1305-src-vit-2020.md`). Ingest: Table 2 transcribed from a visual PDF render (pp.5–6) due to a `pdftotext -layout` column-scramble; figures deferred to a later backfill pass; `citation_key` resolved `dosovitskiy2021vit`, frontmatter `year` 2021 = the ICLR venue year (slug keeps the 2020 preprint year, per the he2016resnet/devlin2019bert precedent); Tier-1 light review 8/8 pass, 0 flagged. Gate 1 = 7 fresh-spawn Opus theme-rounds (R1–R7): raw **1 Critical + 4 page-Major + several Minor** → all fixed in FIX-1 → an independent fresh-spawn regression re-audit returned 0 Critical / 0 Major / 0 Minor (PASS). The Critical (Table-2 CIFAR-10 / ImageNet-21k ±-subscript `0.05 → 0.03`) was a genuine standard-deviation transcription error, confirmed by **4 independent paths** (R1 visual render + `pdftotext` extract + orchestrator re-render + the Gate-2 blind render-witness) and corrected to the source value. The 4 page-Majors fixed: M1 (Lineage mis-attributed pre-norm + GELU to the original Transformer — reworded to separate adopted-unchanged components from ViT's modifications), M2 (self-supervision result: restored "significant", dropped a spurious "~"), M3 ("matches or exceeds … many benchmarks" scope + small-data "approaches" nuance), M4 (added the §4.2 pre-training-efficiency caveat). Gate 2 = codex(gpt-5.5)/MODEL=GPT-5 Codex genuine cross-model: **VERDICT CLEAN** (verified=87, mismatch=0, extraction-suspect=11, not-in-source=5); the 11 EXTRACTION-SUSPECT items (Table-2 8 rows class-(b) `-layout` scramble + Eqs 2/3/6 class-(a) glyph-loss) were blind-adjudicated by 3 fresh-spawn Opus render-witnesses — 1 confirmed-mismatch (= the CIFAR-10 Critical, fixed) + 10 resolved-in-favour. Deferred OTHER-page reciprocity (not this page's defect): src-bert-2018 + src-resnet-2015 reciprocal backlinks (later batched pass). Five AI-audit fields written.
- 2026-06-21 — `audit-passed → ai-verified` (Gate 3 passed; gate3-id 99c95470; report `_meta/audit-reports/2026-06-21-1342-src-vit-2020-gate3.md`). Gate 3 = 1 independent fresh-spawn Opus subagent over the 4 dimensions (teaching-accuracy / analogy-soundness / link-lineage / cross-page-coherence): **0 Critical / 0 Major / 1 Minor → PASS**. Tutor layer faithful ("large scale training trumps inductive bias" is a verbatim paper quote; "data-hungry ViT overtakes the assumption-rich CNN" a faithful §4.3 paraphrase); the bias–variance / parametric-vs-nonparametric epidemiology analogy is sound and **triply flagged** as an analogy; all 7 `## Connections` wikilinks + `lineage:` resolve or are sanctioned forward refs, all directions correct (reciprocity confirmed on CLIP + DiT — both list `vit2020` in `lineage:`; [src-mae-2021](src-mae-2021.md) a sanctioned forward link); pre-norm/post-norm coherent with src-transformer-2017; no cross-page contradiction. The 1 Minor (the "Why it mattered" historical claim lacked the post-paper-context hedge other vault pages carry) was fixed in-gate (added "*(post-publication historical impact, not a claim of the paper itself)*") — a vault-convention consistency fix; the claim was already accurate. ViT reaches the AI-trust terminal (`canonical` = an optional later human-review step). Five AI-audit fields preserved.
- [maintenance] 2026-06-22 — `## Wiki Log` backfilled for cross-page consistency **and** reciprocal backlinks added (2nd-order reciprocity drain, `_meta/ingest-pipeline/reciprocity-2nd-order-handoff.md` drain 1/4). (a) This page had reached `ai-verified` without an on-page `## Wiki Log`; the two transition entries above are reconstructed **verbatim** from the global `wiki/log.md` events + the named audit reports (4cd6a5ef, 99c95470) — no substantive content (claim, number, identifier, attribution, figure, lineage link) about the paper changed. (b) Added two reciprocal backlinks: [src-blip-2022](src-blip-2022.md) (led-to) (BLIP's image encoder is a ViT, §3.1 — added to `## Lineage` Led-to + `## Connections`) and [src-dall-e-2021](src-dall-e-2021.md) (contrasts-with) (DALL-E feeds patches to a transformer to *generate* via a learned discrete codebook, not a ViT recognition encoder — added to `## Connections` only, reciprocating DALL-E's already-audited `contrasts-with` forward link). Each reciprocates an already-audited forward link on the descendant page (verbs mirrored: BLIP builds-on ViT → led-to; DALL-E contrasts-with → contrasts-with). Navigational links only; no fact, number, equation, or citation on this page changed. `last_updated` 2026-06-21 → 2026-06-22; status stays `ai-verified`, the five AI-audit fields preserved; drained via a full Gate 1+2+3 re-audit per the §6 editor-requeue duty (see the pending-verification queue + the re-audit reports).
- [figures+reaudit] 2026-06-22 — **Figure backfill (8 of the paper's 14 figures) + full Gate 1+2+3 re-audit; stays `ai-verified`.** Embedded the 7 main-text figures (Figs 1–7) + appendix Fig 14 into `## Figures` (each = image embed + crop-grounded description + attribution caption) + created `wiki/source-figures/src-vit-2020/manifest.json` (8 entries: verbatim captions + pixel boxes + per-figure attribution) + added `figures_manifest` frontmatter + updated the now-satisfied Open Questions figure-backfill TODO. Extraction: poppler `pdftoppm` 200-DPI rasterize + Pillow crop (Docling-defeat fallback); crop boxes derived from a **PyMuPDF text/image-coordinate probe** of each figure + caption, then **every crop independently re-viewed (Read)** vs the source render — 7 of 8 re-cropped across two passes after the first boxes clipped plot axes/legends or caught caption/header text. **Coverage 8 of 14 is a declared selected subset** (the 6 omitted appendix Figs 8–13 are secondary ablation/diagnostic plots) — no silent cap. Re-audit (editor-requeue duty, §6): **Gate 1+2** (audit-id 8a4627e7) — Gate 1 (7 fresh-spawn Opus R1–R7; **R6 = 8/8 figures visually re-verified**) 0 Critical / 0 Major / 0 Minor; **Gate 2** codex(gpt-5.5)/MODEL=GPT-5 **CLEAN after 1 fix** (27 verified, 0 unresolved mismatch). The cross-model gate caught **1 genuine Major** the 3 visual rounds missed: the Fig 2 description's "ViT-H/14 highest in every group" over-claimed the Specialized group, where the paper §4.2 says verbatim the top two are "similar" — **FIXED** to the §4.2 framing (ViT-H/14 leads overall + Natural + Structured; close to BiT-L on Specialized). The Fig 4 "10M/100M vs body 9M/90M" candidate was **resolved-in-favour** (the description faithfully describes the figure's own axis labels, which codex confirmed read 10M/100M); the title "16×16" was an EXTRACTION-SUSPECT (× glyph) resolved-in-favour. **Gate 3** (gate3-id d15cb0dd) — teaching/coherence/lineage **PASS**; its lone Minor (Fig 6 third example "reptile" → possibly a caterpillar) was **DISCONFIRMED** by a 400-DPI re-render (it is a milk snake = a reptile), and the description was refined "a reptile on foliage" → "a snake amid fallen leaves" for precision. Two in-audit content fixes total (Fig 2 §4.2 calibration; Fig 6 species precision), both strictly more faithful. `audited_on` + `cross_model_verified_on` refreshed → 2026-06-22 (5 AI fields preserved; `last_updated` 2026-06-22 = the figure backfill + the 2 fixes). Reports: `_meta/audit-reports/2026-06-22-1645-src-vit-2020-reaudit.md`, `_meta/audit-reports/2026-06-22-1646-src-vit-2020-gate3-reaudit.md`. (/auto-run item 3 — figure-backfill batch, drain 4/4 — FINAL: MoCo ✓ → MAE ✓ → SimCLR ✓ → ViT ✓.)

</details>

