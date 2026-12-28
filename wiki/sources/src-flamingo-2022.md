---
title: "Flamingo: a visual language model for few-shot learning"
type: source
tags: [Flamingo, VLM, multimodal, vision-language, few-shot, in-context-learning, cross-attention, NLP, CV, VQA, captioning]
created: 2026-06-13
last_updated: 2026-12-28
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-12-28
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-28
sources: [alayrac2022flamingo]
citation_key: alayrac2022flamingo
arxiv_id: "2204.14198"
year: 2022
category: multimodal
architecture_family: transformer  # the contribution + parameter bulk (frozen 70B Chinchilla LM + trainable Perceiver Resampler + GATED XATTN-DENSE cross-attention) is transformer-based; the frozen NFNet (CNN) vision encoder is a pretrained feature extractor, not a co-equal jointly-trained tower (cf. the DALL-E page's same reasoning vs CLIP's hybrid)
paradigm: multimodal  # foregrounds the VLM nature (cf. the BLIP page); trained self-supervised via a single generative (autoregressive next-text-token) objective on web-scraped interleaved/paired data — so "generative" is the alternative reading, "multimodal" chosen to mark the cross-modal few-shot character and distinguish from text-only self-supervised LMs (GPT-3) and image-generative models (DALL-E)
task: vision-language-few-shot-learning
venue: "NeurIPS 2022"
key_innovation: "Bridges a frozen pretrained vision encoder and a frozen pretrained large language model with two trainable components — a Perceiver Resampler that maps variable-size visual features to a fixed 64 visual tokens, and gated cross-attention (GATED XATTN-DENSE) layers interleaved into the frozen LM — yielding a single visually-conditioned autoregressive VLM that ingests arbitrarily interleaved image/video-and-text sequences and sets a new few-shot state of the art across 16 multimodal tasks purely by in-context prompting."
lineage: [brown2020gpt3, carion2020detr, jaegle2021perceiver, hoffmann2022chinchilla]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Flamingo: a visual language model for few-shot learning (2022)

## TL;DR
Flamingo is a family of **Visual Language Models (VLMs)** from DeepMind that connect a **frozen** pretrained vision encoder and a **frozen** pretrained large language model (Chinchilla) using two **trainable** bridges — a **Perceiver Resampler** and **gated cross-attention (GATED XATTN-DENSE)** layers. The result is a single model that reads sequences of images/videos interleaved with text and writes text in reply. Once trained on web data, it adapts to a new vision task **without any weight updates** — you just show it a few image-and-answer examples in the prompt (few-shot, in-context learning, à la GPT-3). By the paper's account a single Flamingo model, the largest, outperforms all earlier zero-shot and few-shot methods on 16 image/video-language benchmarks. With 32 examples it also beats the fine-tuned state of the art on 6 of them, with around 1000 times less task-specific training data.

## 🎓 For the newcomer

- **Intuition.** Two kinds of giant pretrained models existed by 2022: vision models that "see" well, and large language models (LLMs) that write fluently and can do what the paper calls "a basic form of reasoning". Vision-language models trained by contrast, like [CLIP](src-clip-2021.md), only *score* how well an image matches a text (useful for classification and retrieval, but they cannot *generate* sentences). Flamingo's goal is an LLM that can *also see* and *talk about what it sees* — answer questions, caption, hold a visual dialogue — and learn a new such task from just a handful of examples. The trick is to **keep both the vision model and the language model frozen** (so their hard-won knowledge is untouched) and train only new "bridge" layers in between. One bridge (the Perceiver Resampler) squeezes a large, variable number of visual features into a small **fixed number (64) of visual tokens**. The other bridge (gated cross-attention layers, inserted between the frozen language layers) lets the text being generated "look at" those visual tokens. A careful **gating** trick makes the freshly-added layers start as a no-op, so at the very beginning Flamingo behaves *exactly* like the original language model and only then learns to use the images. Because it is trained on **interleaved** image-and-text web pages, at test time you can string several (image, answer) examples together as a prompt and it generalises to the new task with no retraining.
- **Prerequisites**: [the Transformer](src-transformer-2017.md) (the substrate of Flamingo's language and resampler stack — the LM, the Perceiver Resampler and the cross-attention — though not of its vision encoder, which is a frozen **NFNet** CNN), [cross-attention](../concepts/cross-attention.md) (how the text stream queries the visual tokens — keys/values from vision, queries from text), [GPT-3](src-gpt-3-2020.md) (the in-context **few-shot learning** paradigm Flamingo ports to vision), [CLIP](src-clip-2021.md) (the contrastive objective used to pretrain Flamingo's vision encoder), [ResNet](src-resnet-2015.md) (the vision encoder is an **NFNet**, a Normalizer-Free ResNet), [transfer-learning](../concepts/transfer-learning.md) and **frozen pretraining** (reusing a pretrained network without updating its weights), [language modeling](../concepts/language-model.md) (the autoregressive next-token objective Flamingo trains with).
- **Analogy** (grounded in epidemiology / biostatistics — *these are analogies, meant to illuminate, not exact identities*):
  - **Frozen models + a trainable bridge** ↔ like taking two already-validated, locked-down instruments — say a validated imaging-biomarker pipeline and a validated text-based risk model — and fitting only a *linking / calibration* model between them, instead of re-estimating both from scratch. You preserve the information each instrument already encodes and spend your limited "degrees of freedom" only on the connection (analogy).
  - **tanh-gating initialised to 0** ↔ like adding a new covariate to a regression but *initialising its coefficient at exactly 0*, so the augmented model starts off reproducing the original model's predictions, and only then lets the data pull the coefficient away from 0. It is a controlled, stability-preserving way to extend a trusted model (analogy).
  - **In-context few-shot prompting** ↔ closer to *case-based reasoning at the bedside* — adapting to a new task from a few worked examples placed in front of you at decision time — than to *refitting a model*: no parameters are re-estimated, the examples just condition the prediction (analogy).
- **Why it mattered.** Flamingo showed that a pretrained vision model and a pretrained language model can be made to work together while both stay frozen: adapted only by prompting, one model beat, on six tasks, methods that had been fine-tuned on thousands to tens of thousands of examples (6K to 46K, Table 1). *(Later context, not from the paper: OpenFlamingo is an open rebuild of this design.)*

## Background
By 2022, the dominant computer-vision recipe was still **pretrain then fine-tune**, which "often requires many thousands of annotated data points," careful per-task tuning, and is resource-intensive (§1). Contrastive vision-language models ([CLIP](src-clip-2021.md), ALIGN) had enabled *zero-shot* classification without fine-tuning, but "because these models simply provide a similarity score between a text and an image, they can only address limited use cases such as classification" — "they crucially lack the ability to generate language," which makes them less suitable for open-ended tasks like captioning or visual question-answering (§1). Separately, large language models such as [GPT-3](src-gpt-3-2020.md) had shown that a single pretrained model can do many tasks **few-shot**, simply by being prompted with a few input/output examples plus a query.

Flamingo unifies these threads: it casts image/video understanding (classification, captioning, question-answering) as **text prediction conditioned on visual input**, and builds a model that can ingest a *multimodal prompt* — text tokens interleaved with images and/or videos — and continue it as text. It leverages **two complementary pretrained, frozen models** (a vision model that perceives and a large LM that reasons), adding novel components between them "in a way that preserves the knowledge they have accumulated during computationally intensive pre-training" (§1).

## Method

Flamingo models the likelihood of text `y` conditioned on interleaved images/videos `x` autoregressively (Equation 1):

```math
p(y\mid x) = \prod_{\ell=1}^{L} p\!\left(y_\ell \mid y_{<\ell},\, x_{\le\ell}\right)
```

where $`y_\ell`$ is the $`\ell`$-th text token, $`y_{<\ell}`$ the preceding text, and $`x_{\le\ell}`$ the set of images/videos appearing **before** token $`y_\ell`$ in the interleaved sequence.

**Vision Encoder (frozen).** A pretrained, frozen **Normalizer-Free ResNet (NFNet)** — specifically the **F6** model — pretrained by the authors with a **contrastive objective** on image-text pairs, using "the two-term contrastive loss from Radford et al." (i.e. the [CLIP](src-clip-2021.md) loss). It outputs a 2D spatial grid of features flattened to 1D. For video, frames are sampled at **1 FPS**, encoded independently, given learned temporal embeddings, and flattened (training clips have 8 frames; at inference the paper feeds 30 frames at 3 FPS, Appendix B.1.2). The same fixed vision encoder (**435M** parameters) is used across all model sizes.

**Perceiver Resampler.** This module takes the variable-size feature map from the vision encoder and produces a **fixed number of visual tokens (64)**, reducing the cost of vision-text cross-attention. Similar to perceiver (Jaegle et al., 2021) and DETR, it learns a predefined number of latent input queries that are fed to a Transformer and **cross-attend to the visual features**. At a given parameter budget it beats both a plain Transformer and an MLP in the ablations. It is **194M** trainable parameters, fixed across all model sizes.

**GATED XATTN-DENSE — conditioning the frozen LM.** Text generation is done by the frozen LM (a Transformer decoder). Flamingo **freezes the pretrained LM blocks** and inserts freshly-initialised **gated cross-attention dense** blocks *between* the original layers, trained from scratch. In each such block, the **queries come from the language tokens** and the **keys/values from the visual tokens**, followed by a dense feed-forward layer. Crucially, each added sub-layer's output is multiplied by $`\tanh(\alpha)`$ before being added back to the residual stream, where $`\alpha`$ is a **layer-specific learnable scalar initialised to 0**. Therefore at initialisation the conditioned model's output exactly matches the original LM's, "improving training stability and final performance." Ablations compare GATED XATTN-DENSE against VANILLA XATTN and a GRAFTING approach and find it works best.

**Model sizes (built on frozen Chinchilla LMs).** Three sizes are built on the **1.4B, 7B, and 70B** parameter Chinchilla language models, called **Flamingo-3B**, **Flamingo-9B**, and **Flamingo-80B** respectively; "Flamingo" alone refers to the **80B** model. Total parameters and the GATED XATTN-DENSE insertion frequency (Table 5):

| Model | Frozen LM | Frozen Vision | GATED XATTN-DENSE (frequency) | Resampler | Total |
|---|---|---|---|---|---|
| Flamingo-3B | 1.4B | 435M | 1.2B (every layer) | 194M | **3.2B** |
| Flamingo-9B | 7.1B | 435M | 1.6B (every 4th) | 194M | **9.3B** |
| Flamingo (80B) | 70B | 435M | 10B (every 7th) | 194M | **80B** |

(Adding GATED XATTN-DENSE at *every* layer is best but costly; on Flamingo-3B, inserting it every 4th layer "accelerates training by 66% while only decreasing the overall score by 1.9%". The larger models carry as many of these layers as the hardware allowed: every 4th for Flamingo-9B, every 7th for Flamingo-80B. For the two smaller models Appendix B.1.1 gives other counts of added parameters than Table 5: 1.4B instead of 1.2B, and 1.8B instead of 1.6B.)

**Multi-image attention masking.** The image-causal scheme masks the text-to-image cross-attention so that, at a given text token, the model **directly attends only to the visual tokens of the single image that appeared just before it** in the sequence; dependence on *all* earlier images is retained indirectly through the LM's self-attention. This lets the model "seamlessly generalise to any number of visual inputs." On web pages it is unknown whether a text belongs to the image before or after it, so in training on M3W the model is given, at random for each page, the previous or the next image (Appendix A.3.2). Flamingo is trained with **up to 5 images per sequence** yet, at evaluation, benefits from sequences of **up to 32** image/video-text pairs ("shots").

**Training data (all scraped from the web, none of it annotated for machine-learning purposes).** A mixture of three kinds of data in four datasets:
- **M3W (MultiModal MassiveWeb)** — interleaved image-and-text extracted from the HTML of **~43 million webpages**; image positions are inferred from the DOM, `<image>` tags and a learned `<EOC>` (end-of-chunk) token are inserted. From each document a random subsequence of **L = 256** tokens is sampled, keeping up to the first **N = 5** images.
- **ALIGN** — 1.8 billion images paired with alt-text.
- **LTIP (Long Text & Image Pairs)** — 312 million image-text pairs (the authors' own, higher-quality, longer-caption dataset).
- **VTP (Video & Text Pairs)** — 27 million short videos (~22 seconds on average) paired with sentence descriptions.

**Training objective.** Minimise a **weighted sum of per-dataset expected negative log-likelihoods** of text given visual inputs (Equation 2), with per-dataset weights $`\lambda_m`$; gradients are **accumulated over all datasets** (found to outperform a "round-robin" approach).

**Task adaptation.** Once trained, Flamingo is adapted to a new task **purely by in-context few-shot prompting** (analogous to GPT-3): interleave a few support `(image, text)` or `(video, text)` examples, then the query visual input. **Open-ended** evaluation uses beam search; **close-ended** uses the model's log-likelihood to score each candidate answer; **zero-shot** is approximated by prompting with two text-only examples.

## Results

The numbers below come from the paper.

**Few-shot, no weight updates (Table 1).** "Flamingo outperforms by a large margin all previous zero-shot or few-shot methods on the 16 benchmarks considered," with as few as **four** examples per task (counted in Table 1, 10 of the 16 have such an earlier result; RareAct among them is tested zero-shot only). Using only **32** task-specific examples and a *single set of frozen weights*, Flamingo also beats the **fine-tuned** state of the art on **6 of the 16 tasks** (intro, Figure 2, §3.1). Representative entries (Flamingo-80B unless noted):
- **COCO** captioning (CIDEr): 0/4/32-shot = 84.3 / 103.2 / **113.8**; fine-tuned SotA = 143.3.
- **VQAv2** (VQA accuracy): 0/4/32-shot = 56.3 / 63.1 / **67.6**; fine-tuned SotA = 80.2.
- **OKVQA** (VQA accuracy): 0/4/32-shot = 50.6 / 57.4 / **57.8**; fine-tuned SotA = 54.4 — here Flamingo's 32-shot result **exceeds** the fine-tuned SotA.

These three are among the five benchmarks (COCO, OKVQA, VQAv2, MSVDQA and VATEX) that the authors also used to make design decisions (part of their development, or DEV, set, which also holds ImageNet and Kinetics700). The paper warns that performance estimates on them "may be biased, as a result of model selection" (§3), and therefore also reports 11 benchmarks that played no part in design decisions. Of the six wins over the fine-tuned SotA, two (OKVQA, MSVDQA) are on development benchmarks and four (Flickr30K, iVQA, STAR, NextQA) on held-out ones.

> The paper disagrees with itself here: §1, the Figure 2 caption, §3.1 and the model card (Appendix E) say that Flamingo beats the fine-tuned SotA on **six** of the 16 tasks, but the **Table 1 caption** says **"seven tasks"**. The numbers in Table 1 give six: OKVQA, MSVDQA, Flickr30K, iVQA, STAR and NextQA. (The abstract makes the qualitative claim — "outperforms models fine-tuned on thousands of times more task-specific data" — without stating the count.)

**Fine-tuning Flamingo (Table 2).** Although not the main focus, fine-tuning the largest model (with the vision backbone unfrozen for higher resolution) on the 9 tasks where few-shot did not reach SotA sets a **new state of the art on 5 of them**: **VQAv2** (VQA accuracy 82.0, test-dev), **VATEX** (CIDEr 84.2), **VizWiz** (VQA accuracy 65.7, test-dev), **MSRVTTQA** (top-1 accuracy 47.4), and **HatefulMemes** (ROC AUC 86.6, test seen) — on four of the five (all but MSRVTTQA) the beaten method uses tricks such as model ensembling or optimising the test metric directly. The language-model layers stay frozen in this fine-tuning too (Appendix B.2.2).

**Scaling.** As with GPT-3, larger models give better few-shot performance, and performance improves with the number of shots; "the largest model better exploits larger numbers of shots." Despite training with at most 5 images per sequence, the models still benefit from up to 32 images/videos at inference.

**Ablations (Table 3 — Flamingo-3B, 4 shots, validation subsets of the 5 DEV benchmarks; "Overall score" = each benchmark divided by its SotA, then averaged; baseline = 70.7; the paper's percentages for performance below are differences in points of this score; runs shorter than for the final models):**
- **Training-data mixture (row i):** removing the interleaved **M3W** dataset drops performance by **more than 17%** (overall score 53.4); removing the conventional paired image-text data drops it by **9.8%** (60.9); removing video-text pairs hurts all video tasks; replacing the image-text pairs with public LAION-400M slightly degrades results.
- **Gradient accumulation vs round-robin (row ii):** accumulation is better.
- **tanh gating (row iii):** removing the 0-initialised tanh gating drops the overall score by **4.2%** and "leads to training instabilities."
- **Conditioning architecture (row iv):** GATED XATTN-DENSE beats VANILLA XATTN and GRAFTING.
- **Cross-attention frequency (row v):** every-layer is best but expensive; every-4th "accelerates training by 66% while only decreasing the overall score by 1.9%."
- **Resampler (row vi):** at a given parameter budget, the Perceiver Resampler beats an MLP and a vanilla Transformer (both slower).
- **Vision encoder (row vii):** the contrastively-pretrained **NFNet-F6** has a **+5.8%** advantage over public **CLIP ViT-L/14** (at 224 resolution) and **+8.0%** over a smaller **NFNet-F0**.
- **Freezing the LM (row viii):** training the LM from scratch costs **−12.9%**; *fine-tuning* the pretrained LM costs **−8.0%** ("catastrophic forgetting") — so freezing is best.

**Limitations (Discussion).** Flamingo inherits its LM's weaknesses (it "may play a role in occasional hallucinations and ungrounded guesses," poor generalisation to longer sequences, which is why the results on VisDial stop at 16 shots, and poor sample efficiency); its **classification performance lags behind state-of-the-art contrastive models** (which directly optimise text-image retrieval): on ImageNet Flamingo-80B reaches at best 77.3 top-1 (16 examples per prompt, chosen by similarity from 5000, and several prompts combined; 66.4 with 16 random examples), against 77.9 zero-shot for the contrastive model whose vision encoder it uses and 85.7 for the best contrastive model listed (Table 7); and in-context learning, while convenient, is "highly sensitive to various aspects of the demonstrations" and scales poorly in compute and absolute performance beyond the low-data regime. On risks, a preliminary test compared the CIDEr score of COCO captions between images labelled female and male (differences +0.029 with 0 shots and +0.030 with 32 shots) and between darker and lighter skin (+0.091 and −0.025), beside overall scores of 0.843 and 1.138; the lowest p-value of the four was 0.25, no confidence intervals are given, and the authors add that this does not show that no difference exists (Table 12, Appendix D.2.2). Like its language model, Flamingo can also output offensive language, propagate stereotypes and leak private information. The authors developed it for research only and say that it should not be used in specific applications before proper risk analyses are done and ways to reduce the risks are explored. No error bars are reported: the authors say that the variance between training runs was not large enough to justify the cost of repeating them, and that for the largest models repeats were not feasible within their compute budget (checklist, item 3c).

## Figures

> **Coverage note.** All **13 figures (Fig 1–13)** are captured, cropped from page images rendered at 200 DPI. Where the text copy of the PDF loses a symbol or mixes columns, the descriptions below follow the page image.

![Figure 1 — selected Flamingo-80B input/output examples](../figures/src-flamingo-2022/fig-01-page-2.png)
*Source: Alayrac et al. (2022), Flamingo: a Visual Language Model for Few-Shot Learning, Fig 1, p.2.* Selected examples of inputs and outputs from Flamingo-80B: few-shot prompting on image/video tasks (top) and out-of-the-box multi-image visual dialogue (bottom).
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 2 — Flamingo results overview](../figures/src-flamingo-2022/fig-02-page-3.png)
*Source: Alayrac et al. (2022), Flamingo: a Visual Language Model for Few-Shot Learning, Fig 2, p.3.* **Left:** Flamingo-80B (32 shots) relative to the fine-tuned SotA on 15 of the 16 benchmarks (RareAct is left out, since it has no fine-tuned result to compare with) — six bars exceed the 100% line (the six tasks on which it beats the fine-tuned SotA: OKVQA, MSVDQA, STAR, Flickr30K, iVQA, NextQA). **Right:** aggregated performance rises with model size and number of shots (Flamingo-80B reaching ≈94% at 32 shots).
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 3 — Flamingo architecture overview](../figures/src-flamingo-2022/fig-03-page-4.png)
*Source: Alayrac et al. (2022), Flamingo: a Visual Language Model for Few-Shot Learning, Fig 3, p.4.* The frozen Vision Encoder → Perceiver Resampler path feeds visual tokens into the frozen LM blocks via interleaved (trained-from-scratch) GATED XATTN-DENSE layers; the model consumes interleaved visual/text data and produces free-form text.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 4 — GATED XATTN-DENSE layers](../figures/src-flamingo-2022/fig-04-page-5.png)
*Source: Alayrac et al. (2022), Flamingo: a Visual Language Model for Few-Shot Learning, Fig 4, p.5.* The gated cross-attention dense block (with pseudo-code): the language query `Y` cross-attends to visual keys/values `X`, each new sub-layer's output scaled by `tanh(α)` with `α` initialised to 0 so the block starts as a no-op and the frozen LM "is kept intact at initialization."
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 5 — the Perceiver Resampler module](../figures/src-flamingo-2022/fig-05-page-23.png)
*Source: Alayrac et al. (2022), Flamingo: a Visual Language Model for Few-Shot Learning, Fig 5, p.23.* The Perceiver Resampler (diagram left, pseudo-code right): a fixed set of **learned latent queries** cross-attends (Attention → FFW, repeated `num_layers` times) to the flattened spatio-temporal visual features `X_f` produced by the Vision Encoder over frames at t=0,1,2,…, mapping a *variable*-size visual grid to a *fixed* number of output tokens (five in the figure). The keys/values are the **concatenation** of the visual features with the learned latents.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 6 — evolution of the tanh gating by layer](../figures/src-flamingo-2022/fig-06-page-24.png)
*Source: Alayrac et al. (2022), Flamingo: a Visual Language Model for Few-Shot Learning, Fig 6, p.24.* The absolute value of the `tanh(α)` gating versus training progress (0→100%), one curve per Flamingo-3B LM layer (1–24), for **(a)** the attention and **(b)** the FFW sub-layers of GATED XATTN-DENSE. The gates grow from their 0-initialisation, from which the paper infers that all layers of the frozen LM "seem to utilize the visual information"; in both panels, though, the lowest curve, from one of the first layers, stays close to 0. The absolute values seem to grow with depth, but the paper draws no strong conclusion, since the scale of the activations before gating may also vary with depth.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 7 — interleaved visual/text support and per-image masking](../figures/src-flamingo-2022/fig-07-page-24.png)
*Source: Alayrac et al. (2022), Flamingo: a Visual Language Model for Few-Shot Learning, Fig 7, p.24.* How interleaved image/text is supported: `<image>` tags are inserted at the visual positions plus the `<BOS>` ("beginning of sequence") and `<EOC>` ("end of chunk") special tokens; images are encoded independently. The cross-attention mask (dark blue = visible, light blue = masked) makes each text token attend **only to the visual tokens of the single immediately-preceding image/video** (illustrated on a "Cute pics of my pets!" webpage whose two image captions are "My puppy sitting in the grass." and "My cat looking very dignified."); dependence on earlier images is retained indirectly through the LM's self-attention. *(The caption's symbol for "which image/video a text token can attend" is the Greek letter φ (phi) — "φ indicates which image/video a text token can attend or 0 when no image/video is preceding" — as the page image shows.)*
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 8 — few-shot interleaved prompt construction](../figures/src-flamingo-2022/fig-08-page-25.png)
*Source: Alayrac et al. (2022), Flamingo: a Visual Language Model for Few-Shot Learning, Fig 8, p.25.* Building the prompt by interleaving the support `(image, text)` examples and then the query. Two formats: **vision-to-text** tasks prepend `Output:` to the target (e.g. "Output: A cat wearing sunglasses."); **visual question-answering** uses `Question: {question} Answer: {answer}`.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 9 — the training-dataset mixture](../figures/src-flamingo-2022/fig-09-page-26.png)
*Source: Alayrac et al. (2022), Flamingo: a Visual Language Model for Few-Shot Learning, Fig 9, p.26.* The three dataset formats in the training mixture: paired **Image-Text** (`N=1, T=1`), paired **Video-Text** (`N=1, T>1`), and interleaved **Multi-Modal MassiveWeb (M3W)** (`N>1, T=1`). `N` = number of visual inputs per example, `T` = number of video frames (`T=1` for an image), and `H/W/C` = height/width/colour channels. (The drawings show three stacked video frames and two M3W images; these are only examples, since the labels say `>1` and give no fixed count.)
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 10 — selected single-image samples](../figures/src-flamingo-2022/fig-10-page-39.png)
*Source: Alayrac et al. (2022), Flamingo: a Visual Language Model for Few-Shot Learning, Fig 10, p.39.* Qualitative single-image open-ended outputs (gray = user input, pink = Flamingo output): e.g. giving the capacities of a floppy disk and a CD, explaining why an elephant-in-a-truck image is unusual, identifying Canada from a flag, listing a dish's ingredients, and continuing a text about a soundtrack with song titles and a singer's name.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 11 — selected dialogue samples](../figures/src-flamingo-2022/fig-11-page-40.png)
*Source: Alayrac et al. (2022), Flamingo: a Visual Language Model for Few-Shot Learning, Fig 11, p.40.* Multi-turn visual dialogue (gray = user, pink = Flamingo). The paper notes the dialogue setting uses a hidden custom prompt (Appendix B.1.6) with three example images, but the model is **not fine-tuned for dialogue in any other way**.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 12 — selected video samples](../figures/src-flamingo-2022/fig-12-page-41.png)
*Source: Alayrac et al. (2022), Flamingo: a Visual Language Model for Few-Shot Learning, Fig 12, p.41.* Video question-answering, with every frame the model sees shown per example — e.g. "What is happening here? Answer: → The dachschund [sic] puppy is being weighed on a scale", and reading the word spelled across the frames ("Flamingo").
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 13 — hallucinations and ungrounded guesses](../figures/src-flamingo-2022/fig-13-page-42.png)
*Source: Alayrac et al. (2022), Flamingo: a Visual Language Model for Few-Shot Learning, Fig 13, p.42.* Failure cases (gray prompt, pink output): **left**, a hallucination that is plausible from the text alone but wrong given the image; **middle**, a hallucination provoked by an irrelevant/adversarial question; **right**, an ungrounded guess where the answer cannot be determined from the inputs. The paper flags few-shot examples and better prompt design as mitigations and an open research direction.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
A single **visually-conditioned autoregressive VLM** built by **bridging two frozen pretrained models** rather than training a multimodal model end-to-end. The two trainable bridges are the main new parts: (1) the **Perceiver Resampler**, which turns a variable, large set of visual features into a small fixed set (64) of visual tokens; and (2) **GATED XATTN-DENSE**, gated cross-attention layers interleaved into the frozen LM whose **0-initialised tanh gate** makes them a no-op at initialisation (preserving the LM and stabilising training). Combined with **per-image cross-attention masking** over **interleaved image/video-text sequences**, this yields a model that does **few-shot in-context learning for vision** — adapting to new tasks by prompting alone — and is "the first LM that can ingest arbitrarily interleaved images, videos, and text."

## Lineage

**Grew out of**

- [GPT-3](src-gpt-3-2020.md) (`brown2020gpt3`; idea). For: the Flamingo family of visual language models. Kept: in-context few-shot learning: a task is given by a few examples in the prompt, without changing weights. Changed: the prompt interleaves images or videos with text, and the model is built and trained so that it can read such prompts. “In this paper, we take inspiration from the in-context \[11\] few-shot learning technique instead of more involved few-shot learning approaches” (PDF p. 9)
- [DETR](src-detr-2020.md) (`carion2020detr`; method). For: the Flamingo family of visual language models. Kept: a predefined number of learned queries that cross-attend to visual features in a Transformer. Changed: the queries yield visual tokens for a language model instead of detected objects; keys and values from the latents are concatenated to those of the visual features. “Similar to Perceiver \[48\] and DETR \[13\], we learn a predefined number of latent input queries which are fed to a Transformer and cross-attend to the visual features.” (PDF p. 5)
- Jaegle, 2021, Perceiver: general perception with iterative attention (`jaegle2021perceiver`; method; no page here). For: the Flamingo family of visual language models. Kept: a fixed small number of learned latent queries that cross-attend to a large and variable number of input features. Changed: used as a resampler between vision encoder and language model; keys and values from the latents are concatenated to those of the visual features; only temporal position encodings. “a Perceiver-based \[48\] architecture that can produce a small fixed number of visual tokens per image/video, given a large and variable number of visual input features” (PDF p. 3)
- [Chinchilla](src-chinchilla-2022.md) (`hoffmann2022chinchilla`; method and weights). For: the Flamingo family of visual language models. Kept: the pretrained and frozen Chinchilla language models (1.4B, 7B, 70B) with their layers and weights. Changed: new gated cross-attention layers, trained from scratch, are inserted between the frozen layers so that the language model reads images and videos. “Varying model sizes. We perform experiments across three models sizes, building on the 1.4B, 7B, and 70B parameter Chinchilla models \[42\]” (PDF p. 5)

**Line of research**

- Freezing the pretrained language model to prevent forgetting: "One recent line of work [26, 68, 78, 114, 136, 144]" (MAGMA, VC-GPT, ClipCap, Frozen by Tsimpoukelli et al., the GPT-3 study by Yang et al., Socratic Models).
- Large language models as few-shot learners [11, 18, 42, 86] (GPT-3, PaLM, Chinchilla, Gopher), from which the introduction says Flamingo takes inspiration; the technique itself is credited to GPT-3 alone in the related work section.

**Source not named**

- Handling of arbitrarily interleaved images, videos and text (per-image attention masking and training on whole web pages): no source given; the paper calls itself the first with this ability.

## Connections

- [src-chinchilla-2022](src-chinchilla-2022.md) (builds-on) Chinchilla: Flamingo is built on the pretrained Chinchilla language models. Their layers stay frozen; new layers, inserted between them and trained from scratch, let the model take in images and videos.
- [src-detr-2020](src-detr-2020.md) (builds-on) DETR: As in DETR, Flamingo learns a fixed number of queries that gather information from the features of an image. In DETR the results become detected objects; Flamingo passes them on to a language model.
- [src-gpt-3-2020](src-gpt-3-2020.md) (builds-on) GPT-3: Flamingo takes from GPT-3 the idea of giving a task through a few examples in the prompt, and carries it from text over to prompts that mix images or videos with text.
- [src-bert-2018](src-bert-2018.md) (uses) BERT: Before Flamingo was built, the part of it that sees was trained to match pictures with texts. An encoder with the architecture of BERT read the texts in this step; only the image part was kept for Flamingo.
- [src-clip-2021](src-clip-2021.md) (uses) CLIP: Flamingo uses CLIP’s training objective to make representations of matching images and text more similar and those of mismatched pairs less similar.
- [src-lstm-1997](src-lstm-1997.md) (uses) LSTM: The layers that Flamingo inserts into the language model are scaled by a learned tanh gate, for which the paper cites LSTM. The gate starts at zero, so that at first the model behaves like the original language model.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: Flamingo looks at images through a later variant of the residual network (ResNet), which is trained beforehand on pairs of images and texts and then kept fixed.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: Flamingo generates its text with a Transformer decoder. The paper also tests the plain cross-attention of the original Transformer decoder in place of its own gated layers and finds that the gated layers work best.
- [src-blip-2022](src-blip-2022.md) (compares-with) BLIP: Flamingo compares its few-shot results on video question answering with earlier results from BLIP.
- [cross-attention](../concepts/cross-attention.md) (applies) Cross-attention: Flamingo adds cross-attention layers that let its language model draw on image features. The new layers sit between frozen layers and initially have no effect.
- [few-shot](../concepts/few-shot.md) (applies) Few-shot learning: The paper brings few-shot learning to images and video: Flamingo is given a few examples of a task as part of its input, together with the new question, and produces the answer.
- [in-context-learning](../concepts/in-context-learning.md) (applies) In-context learning: Flamingo brings in-context learning to images and videos: a task is given by a few pairs of image or video and text in the prompt, and the weights of the model stay as they are.
- [language-model](../concepts/language-model.md) (applies) Language model: Flamingo is trained and used as a language model: it predicts text piece by piece, with the images and videos that came before in the sequence as an additional condition.
- perceiver (applies) Perceiver: Flamingo adapts the Perceiver to turn a varying amount of information from each image or video into a short, fixed-length representation for the language model.
- [transfer-learning](../concepts/transfer-learning.md) (applies) Transfer learning: Flamingo reuses two models that were trained beforehand, one for vision and one for language, and keeps both frozen. New parts are added between them in a way that preserves what they had already learned.
- [vision-language-pretraining](../concepts/vision-language-pretraining.md) (applies) Vision-language pretraining: Flamingo learns from large web collections that mix text and images, which is key to its ability to learn from a few examples. The part that reads images is trained beforehand on pairs of images and texts.
- [transformer-lineage](../lineages/transformer-lineage.md) (treated-in) Transformer lineage: Shows the descent of this work among related ones.
- [vision-language-model-designs](../comparisons/vision-language-model-designs.md) (treated-in) Vision-language model designs: Sets this work beside others on the same question.
- [src-gpt-4v-2023](src-gpt-4v-2023.md) (later-work) GPT-4V: A later paper that sets itself beside this work.
- [src-hugginggpt-2023](src-hugginggpt-2023.md) (later-work) HuggingGPT: A later paper that sets itself beside this work.
- [src-llava-2023](src-llava-2023.md) (later-work) LLaVA: A later paper that sets itself beside this work.
- [src-open-medical-vlm-2026](src-open-medical-vlm-2026.md) (later-work) MedGemma: A later paper that sets itself beside this work.

## Common confusions
- **"Flamingo" the model vs the family.** Unqualified "Flamingo" means the **80B** model; the family also includes Flamingo-3B and Flamingo-9B.
- **Few-shot here = in-context prompting, not fine-tuning.** The headline few-shot results involve **no weight updates** — examples are placed in the prompt. The separate Table 2 results *do* fine-tune.
- **"0-shot" here does not mean "no examples at all".** The prompt still holds two examples from the task as text, without their images or videos (§2.5, Appendix A.2); the 0 counts examples with an image or video.
- **"Frozen" ≠ "untrained."** The vision encoder and the LM are *pretrained* (the encoder contrastively, the LM as Chinchilla) and then **frozen**; of the model's modules only the Perceiver Resampler and the GATED XATTN-DENSE layers are trained during Flamingo training, together with the new `<EOC>` token.
- **Flamingo vs CLIP.** Flamingo is *not* a contrastive model and does not replace CLIP; it **uses** a CLIP-style vision encoder and adds a frozen LM plus generation.
- **GATED XATTN-DENSE vs ordinary cross-attention.** What sets it apart is the **0-initialised tanh gate** (and the dense FFW), which makes the inserted layer start as an identity so the frozen LM is "kept intact at initialization."
- **Flamingo vs [BLIP](src-blip-2022.md)** (both 2022 VLMs; what is said of BLIP comes from its own page, not from this paper). BLIP **jointly pre-trains** a mixture encoder-decoder and bootstraps its data (CapFilt); Flamingo keeps both the vision encoder and the LM **frozen**, bridges them with gated cross-attention, and emphasises **few-shot in-context** learning on *interleaved* sequences.
- **Perceiver Resampler vs the Perceiver.** The Perceiver Resampler is Flamingo's *own* module — "similar in spirit" to the Perceiver models (Jaegle et al., 2021) and, like DETR, using a predefined number of learned queries, but not identical to either (the paper details its own key/value scheme in Appendix A.1.1). It is not the Perceiver architecture itself.

## Glossary terms
- **VLM (Visual Language Model)** — the paper's term for models like Flamingo, which take in images/videos together with text and produce text; it uses the term for its own family and also for similar models of others. Elsewhere, also in this wiki, "VLM" (vision-language model) is often a wider term for models that connect images and text.
- **Perceiver Resampler** — a Transformer module with learned latent queries that maps a variable number of visual features to a fixed set (64) of visual tokens.
- **GATED XATTN-DENSE** — gated cross-attention + dense feed-forward layers inserted between frozen LM layers to condition the LM on visual tokens.
- **tanh-gating** — multiplying a new sub-layer's output by $`\tanh(\alpha)`$ with learnable $`\alpha`$ initialised to 0, so the layer is initially a no-op.
- **M3W (MultiModal MassiveWeb)** — DeepMind's interleaved image-and-text dataset scraped from ~43M webpages.
- **shot** — one in-context support example `(image/video, text)` provided in the prompt; "32-shot" = 32 such examples.
- **NFNet** — Normalizer-Free ResNet; Flamingo's vision encoder is the NFNet-F6 variant.
- **Chinchilla** — the language models (1.4B/7B/70B) used as Flamingo's frozen language backbone.
- **interleaved image-text sequence** — a single example that mixes `<image>` tokens and text: in M3W training in the order of the web page, at inference in the order in which the prompt is built.

## Quotes
- "We introduce Flamingo, a family of Visual Language Models (VLM) with this ability." (Abstract)
- "Flamingo models … are visually-conditioned autoregressive text generation models able to ingest a sequence of text tokens interleaved with images and/or videos, and produce text as output." (§1, p.3)
- "On 6 of these 16 tasks, Flamingo also outperforms the fine-tuned state of the art despite using only 32 task-specific examples, around 1000 times less task-specific training data than the current state of the art." (§1, p.4)
- "These layers are gated so that the LM is kept intact at initialization for improved stability and performance." (Figure 4 caption)
- "We differ from prior work by introducing the first LM that can ingest arbitrarily interleaved images, videos, and text." (§4, p.10)

## Open Questions
- **Six or seven tasks?** The Table 1 caption counts one task more than the text and the table's own numbers (see `## Results`); the paper does not say which seventh task is meant.
- **Reproducibility.** The datasheets of M3W, LTIP and VTP (Appendix F) say that these datasets will not be distributed outside the company, which limits exact reproduction. How much does M3W matter at the size of Flamingo-80B? The ablation was run on Flamingo-3B only.
- **Generating and matching in one model.** The authors believe that the training objective (predicting text instead of matching images with texts) contributes to the lag in classification, and call a unified approach an important research direction. Could one model combine both strengths?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-14 — `draft → audit-passed` (Gate 1+2 passed; audit-id 667caa67; report `_meta/audit-reports/2026-06-14-0016-src-flamingo-2022.md`). Gate 1 = 6 fresh-spawn Opus theme-rounds + 1 V-round: 0 Critical / 0 Major (the R5 `he2016resnet` lineage-removal Major was DISCONFIRMED on an independent evidence path — CLAUDE.md §2 lineage = "builds on" not "directly cites", and the ai-verified CLIP/DALL-E pages carry the same transitive-ResNet ancestry, so NFNet="Normalizer-Free ResNet" stays) / 6 Minor (4 fixed: added Flamingo-vs-BLIP & Perceiver-Resampler-vs-Perceiver confusions, "abstract-level claim"→"§1 introduction text", "Flick30K"→"Flickr30K"; 2 dismissed with rationale: R4-1 subagent mis-read, R2-4 page uses Table-5 authoritative "194M"). Gate 2 = direct codex gpt-5.5 (MODEL=GPT-5, genuine non-Claude) VERDICT CLEAN: verified=98, mismatch=0; 2 EXTRACTION-SUSPECT (Eq 1 p.4 / Eq 2 p.6, math-glyph loss) blind-adjudicated resolved-in-favour; all 8 reference attributions + the six FT-SOTA-beating tasks independently confirmed. Four AI-audit fields written; `__ingest_review` block removed.
- 2026-06-14 — `audit-passed → ai-verified` (Gate 3 passed; gate3-id ca651355; report `_meta/audit-reports/2026-06-14-0026-src-flamingo-2022-gate3.md`). Teaching/coherence/lineage: 0 Critical / 0 Major / 0 Minor. Tutor layer accurate (no simplification becomes wrong); all 3 epi/biostat analogies sound, flagged, and bounded; all wikilinks resolve or are acceptable forward-references (the concept pages + src-llava-2023 / src-gpt-4v-2023); lineage frontmatter-body mirror exact and acyclic; the reciprocal `[[src-blip-2022|led-to]]` backfill is correctly flagged as owed (later maintenance commit), not asserted; no contradiction with the 20 trusted pages. Four AI-audit fields preserved. p21 reaches the autonomous loop's ceiling — `canonical` remains an optional later human-review step (§4).
- [maintenance] 2026-06-14 — figure backfill (Fig 5–13) + reciprocal cross-link (`/auto-run`, post-ingest): (1) **Appendix figures Fig 5–13 captured** — coverage now **13/13**. The 9 figures (Perceiver Resampler; tanh-gating evolution; interleaved-data masking; few-shot prompt construction; training-dataset mixture; and the qualitative single-image / dialogue / video / hallucination sample grids) were rendered with `pdftoppm` (Docling unusable on this PDF — every backend **plus** subsetting failed) and **each capture visually verified**; `manifest.json` extended to 13 entries; `## Figures` coverage note updated. Glyph-dropped / scrambled caption text (the Fig 7 masking symbol, Fig 9's `N`/`T`/`H`/`W`/`C`, Fig 13's left/middle/right body) was transcribed from the **visual render**, never the corrupted `pdftotext` extract (academic-integrity ABSOLUTE). (2) Reciprocal `[[src-flamingo-2022|contrasts-with]]` added on the [src-blip-2022](src-blip-2022.md) page; the two owed-backfill flags (the Lineage note and the Open Question above) marked resolved — the relationship is **contemporary/contrasts-with**, not led-to (the Gate-3 entry above used loose "led-to" phrasing for this cross-link). (3) **Independent fresh-spawn figure-fidelity audit** (R6-equivalent, opus, which re-rendered the pages itself) found **2 Major errors** in the first draft of the new figure text; both were **independently re-verified by the orchestrator at 400 DPI and fixed**: Fig 9 `T=5`/`N=5` → the figure's actual general labels `T>1`/`N>1` (an over-specification — the illustrated example shows 5 frames/images but the label is the inequality); and a **confabulated** Fig 7 example ("very cute dog / very serious cat", which appears nowhere) → the actual "Cute pics of my pets!" webpage ("My puppy sitting in the grass." / "My cat looking very dignified."). 2 Minor (Fig 10/12 describe a subset of examples) accepted as non-exhaustive-by-design. No factual claim about the Flamingo method or results changed; status stays `ai-verified`; the four AI-audit fields preserved; `last_updated` already 2026-06-14 (> `audited_on` → lint RE-AUDIT soft-warn, advisory only).
- **2026-06-21** — [reciprocal-backlink] Added two reciprocal cross-domain backlinks to `## Connections` (DiT/reciprocity sweep, /auto-run item 1 drain 4/5): `[[src-gpt-4v-2023|led-to]]` — GPT-4V (2023) lists Flamingo in its `lineage:` (`alayrac2022flamingo`) and leans on Flamingo's **interleaved image-text** formulation, so flamingo `led-to` GPT-4V (a genuine descendant; also added to the `## Lineage` Led-to narrative); and `[[src-llava-2023|contrasts-with]]` — LLaVA (2023) forgoes Flamingo's gated cross-attention (GATED XATTN-DENSE) for a single linear projection + instruction-tuning, a symmetric **contrast** (Connections only, NOT `lineage:`/`## Lineage`). Each reciprocates an already-audited forward link (GPT-4V `lineage:alayrac2022flamingo`; LLaVA `[[src-flamingo-2022|contrasts-with]]`). Also retired the two stale "revisit when LLaVA/GPT-4V ingested" notes (the `## Lineage` Led-to line + the `## Open Questions` TODO) now that both descendants are `ai-verified`. Navigational only — no fact/number/equation/citation native to this page changed. Re-audited as a stale-reverify drain (editor-requeue duty, §6): **Gate 1+2 `d99125f3`** (Gate 1 R1–R7 = 0 Critical / 0 Major / 2 Minor — R4 "richer"→"more sophisticated" fixed in-edit, R3 redundant Flamingo-vs-LLaVA confusions bullet deferred [already covered in `## Connections`]; Gate 2 codex(gpt-5.5)/MODEL=GPT-5 VERDICT CLEAN, verified=49, mismatch=0, 5 EXTRACTION-SUSPECT [Eq 1/Eq 2 math-glyph, Fig 7 φ, Fig 9 N/T/H/W/C, Fig 13 panels] all blind-adjudicated resolved-in-favour, reconciliation 5=5 — the Fig 7 φ confirmed printed by a refute-capable witness) + **Gate 3 `f769cda6`** (PASS 0/0/0). Refreshed `audited_on` + `cross_model_verified_on` → 2026-06-16 → 2026-06-21, `audited_by` → paper-audit-v0.6.0; the 5 AI-audit fields preserved; page stays `ai-verified`. Reports: `_meta/audit-reports/2026-06-21-2106-src-flamingo-2022-reaudit.md`, `…-2107-…-gate3-reaudit.md`. **Deferred (documented Minor):** a `## Common confusions` "Flamingo vs LLaVA" bullet would complete the parallel with the existing CLIP/BLIP entries — redundant with the new Connections entry, left for a future polish.

</details>

