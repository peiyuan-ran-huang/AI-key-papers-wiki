---
title: "BLIP: Bootstrapping Language-Image Pre-training for unified vision-language understanding and generation"
type: source
tags: [BLIP, VLP, ViT, CV, NLP, multimodal, vision-language, pretraining, contrastive, captioning, VQA]
created: 2026-06-12
last_updated: 2026-10-30
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-11-03
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)   # Gate 2 2026-10-15 (codex primary, held-trusted drain of queue row q0223), report _meta/audit-reports/2026-10-15-2218-src-blip-2022-reaudit1.md. PRIOR label codex(gpt-6-sol), 2026-09-27
cross_model_verified_on: 2026-11-03
sources: [li2022blip]
citation_key: li2022blip
arxiv_id: "2201.12086"
year: 2022
venue: "ICML 2022"
category: multimodal
architecture_family: transformer
paradigm: multimodal
task: vision-language-understanding-and-generation
key_innovation: "Unifies vision-language understanding and generation in one pre-trained model — a Multimodal mixture of Encoder-Decoder (MED) jointly trained with contrastive, matching, and language-modeling objectives — and introduces CapFilt, a captioner-plus-filter dataset-bootstrapping method that turns noisy web image-text pairs into a cleaner, more diverse training corpus, yielding state-of-the-art results on image-text retrieval, image captioning, and VQA."
lineage: []
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation (2022)

*Junnan Li, Dongxu Li, Caiming Xiong, Steven Hoi (Salesforce Research). 4 authors. arXiv:2201.12086 (in-hand PDF = v2, 15 Feb 2022; the PDF's metadata Subject field reads "Proceedings of the International Conference on Machine Learning 2022" → ICML 2022; arXiv-preprint and venue year coincide, so slug, citation_key, and frontmatter year are all 2022 with no divergence). Code, models, and datasets: `https://github.com/salesforce/BLIP`.*

## TL;DR
BLIP (**B**ootstrapping **L**anguage-**I**mage **P**re-training) attacks two limitations of vision-language pre-training (VLP) at once. On the **model** side, it proposes the **Multimodal mixture of Encoder-Decoder (MED)** — one transformer model that can operate as a unimodal encoder, an image-grounded text encoder, or an image-grounded text decoder, jointly pre-trained with three objectives (image-text contrastive, image-text matching, and language modeling) — so a single pre-trained model transfers flexibly to both *understanding* tasks (retrieval, VQA) and *generation* tasks (captioning). On the **data** side, it proposes **CapFilt** (Captioning and Filtering): a *captioner* generates synthetic captions for web images and a *filter* removes noisy captions, bootstrapping a cleaner, more diverse training corpus from noisy web pairs. BLIP reports state-of-the-art results on a wide range of vision-language tasks — per the abstract, "+2.7% in average recall@1" on image-text retrieval, "+2.8% in CIDEr" on image captioning, and "+1.6% in VQA score" — and transfers zero-shot to text-to-video retrieval and video question answering.

## 🎓 For the newcomer

- **Intuition.** Before BLIP, vision-language models faced a fork: encoder-style models (like [CLIP](src-clip-2021.md) or ALBEF) are great at *understanding* — scoring how well an image and a text match — but "are less straightforward to directly transfer to text generation tasks (e.g. image captioning)", while encoder-decoder models can generate text but "have not been successfully adopted for image-text retrieval tasks" (§1). BLIP's first trick is architectural: build one text transformer that can be *re-wired on demand* into three modes — a plain text encoder, a text encoder that looks at the image (via cross-attention), or a text *decoder* that writes captions word-by-word — with most weights shared across modes. The second trick is about data: everyone trains on millions of web image–alt-text pairs, but alt-text is often a poor description of the image. BLIP uses its own model to *clean its own training data*: fine-tune one copy as a captioner (writes a fresh caption for every web image) and another as a filter (throws away any caption — original or synthetic — that doesn't match the image), then pre-train a **new** model on the cleaned-and-augmented dataset. The data trick is validated by ablation: applying only the captioner or only the filter improves over the noisy web texts, and "when applied together, their effects compliment each other, leading to substantial improvements" (Table 1, §4.2; "compliment" is the paper's spelling). The architectural trick is ablated differently, as a choice of which layers the encoder and decoder share (Table 3, §4.4); the paper does not ablate the MED against a non-MED model.
- **Prerequisites** (each links to a vault page, existing or to be written): [the Transformer](src-transformer-2017.md) (the substrate of every component), [BERT](src-bert-2018.md) (the text encoder "is the same as BERT"; bidirectional vs causal self-attention), [the Vision Transformer](src-vit-2020.md) (the image encoder), [CLIP](src-clip-2021.md) (web-scale image-text contrastive pre-training; the paper names it as an example of the encoder-based, noisy-web-data approach BLIP positions itself against (§1), and BLIP's ITC objective belongs to the same contrastive family, whose effectiveness the paper credits jointly to "Radford et al., 2021; Li et al., 2021a" (§3.2)), [contrastive-learning](../concepts/contrastive-learning.md) (the ITC objective family), [cross-attention](../concepts/cross-attention.md) (how text layers attend to image features), [language-model](../concepts/language-model.md) (the autoregressive caption-writing objective), knowledge-distillation (the lens the paper itself applies to CapFilt), nucleus-sampling (the stochastic decoding that makes synthetic captions diverse).
- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *CapFilt ≈ measurement-error correction with a gold-standard subsample.* Routinely-collected data (web alt-text ≈ EHR free text) is plentiful but error-prone; a small human-annotated dataset (COCO) is the gold standard. CapFilt fine-tunes on the gold standard, then uses one model to *re-derive* a better measurement for every record (the captioner ≈ a calibration/imputation model) and another to *exclude* records that fail a validation check (the filter ≈ implausible-value rules calibrated against the gold standard). **As an analogy only** — in epidemiology, excluding records can introduce selection bias into *estimates*; here the "records" are training signal, and the intervention is judged purely by downstream model performance, not by unbiasedness.
  - *The MED's three shared-parameter modes ≈ one cohort infrastructure serving several analyses.* Like a hierarchical/multi-task model where shared components capture what is common and small task-specific components capture what differs, the MED shares embeddings, cross-attention, and feed-forward layers across all three modes, and lets only the self-attention layers differ between encoding and decoding — because that is where the bidirectional-vs-causal difference lives (§3.2). **Analogy** — the "shared infrastructure" is learned jointly, not designed.
  - *"Diversity beats purity" in synthetic captions ≈ adding a noisier but independent instrument.* Nucleus sampling produces *noisier* captions than beam search (25% vs 19% rejected by the filter) yet trains better models, which the paper attributes to "more diverse and surprising captions, which contain more new information" (§4.3) — loosely like preferring an additional measurement that is noisier but carries independent information over a precise one that is redundant with what you already have. **Analogy** — there is no formal information-pooling model here, just an empirical finding.
- **Why it mattered.** BLIP showed that one pre-trained model can achieve state-of-the-art results on a wide range of vision-language tasks spanning *both* families — retrieval, VQA, visual dialog (understanding) *and* captioning (generation), with competitive results on NLVR² (where only ALBEF's extra customized pre-training stays ahead) — plus zero-shot transfer to video tasks, and that **properly filtered synthetic captions are a scalable complement to noisy web text** (the bootstrapped corpus retains the filtered web texts alongside them). Its closing line frames the agenda as a hope rather than a requirement: the authors "hope that our paper motivates future work to focus on making improvements in both the model aspect and the data aspect, the bread and butter of vision-language research" (§7). *(Context beyond this source, not a claim of the paper: the released BLIP captioner became standard infrastructure for re-captioning web-scale image corpora used to train later generative and multimodal models, and the paper's bootstrapping idea is an early landmark of the synthetic-training-data practice now widespread; its direct successor BLIP-2 (2023) connects the same line to frozen large language models.)*

## Background
Vision-language pre-training had advanced rapidly by pre-training on large-scale image-text pairs, but the paper identifies two limitations (§1):

1. **Model perspective.** Most methods adopt either an encoder-based model (CLIP — Radford et al., 2021; ALBEF — Li et al., 2021a) or an encoder-decoder (Cho et al., 2021; SimVLM — Wang et al., 2021). "However, encoder-based models are less straightforward to directly transfer to text generation tasks (e.g. image captioning), whereas encoder-decoder models have not been successfully adopted for image-text retrieval tasks." A single unified encoder-decoder (Zhou et al., 2020) "also limits the model's capability" (§2.1).
2. **Data perspective.** Most state-of-the-art methods pre-train on image and alt-text pairs crawled from the web; despite simple rule-based filters, "noise is still prevalent in the web texts", and its negative impact has been "largely overlooked, shadowed by the performance gain obtained from scaling up the dataset" (§2.1). "[O]ur paper shows that the noisy web text is suboptimal for vision-language learning" (§1).

The Related Work section also positions CapFilt against **knowledge distillation** — "our proposed CapFilt can be interpreted as a more effective way to perform KD in the context of VLP, where the captioner distills its knowledge through semantically-rich synthetic captions, and the filter distills its knowledge by removing noisy captions" (§2.2) — and against **data augmentation**: where generative language models had synthesized examples for low-resource language-only tasks, "our method demonstrates the advantage of synthetic captions in large-scale vision-language pre-training" (§2.3).

## Method

### Model: Multimodal mixture of Encoder-Decoder (MED) (§3.1)
The image encoder is a visual transformer (ViT — Dosovitskiy et al., 2021) that divides an image into patches and encodes them as a sequence of embeddings with an additional `[CLS]` token for the global image feature; compared to using pre-trained object detectors for visual features (as in UNITER-era models), "using a ViT is more computation-friendly and has been adopted by the more recent methods" (§3.1). The text transformer is a multi-task model that operates in one of three functionalities:

1. **Unimodal encoder** — "the text encoder is the same as BERT (Devlin et al., 2019)", with a `[CLS]` token appended to the beginning of the text input to summarize the sentence.
2. **Image-grounded text encoder** — injects visual information by "inserting one additional cross-attention (CA) layer between the self-attention (SA) layer and the feed forward network (FFN) for each transformer block of the text encoder". A task-specific `[Encode]` token is appended to the text; its output embedding is the multimodal representation of the image-text pair.
3. **Image-grounded text decoder** — replaces the bidirectional self-attention layers of (2) with **causal** self-attention layers. A `[Decode]` token signals the beginning of a sequence and an end-of-sequence token signals its end.

### Pre-training objectives (§3.2)
Three objectives are jointly optimized — two understanding-based, one generation-based. "Each image-text pair only requires one forward pass through the computational-heavier visual transformer, and three forward passes through the text transformer":

- **Image-Text Contrastive loss (ITC)** activates the unimodal encoder: align the visual and text transformers' feature spaces by encouraging positive pairs to have similar representations in contrast to negative pairs. BLIP follows the ITC loss of Li et al. (2021a) (ALBEF), "where a momentum encoder is introduced to produce features, and soft labels are created from the momentum encoder as training targets to account for the potential positives in the negative pairs".
- **Image-Text Matching loss (ITM)** activates the image-grounded text encoder: a binary classification task in which an ITM head (a linear layer) predicts whether an image-text pair is positive (matched) or negative (unmatched) given the multimodal feature. BLIP adopts ALBEF's hard negative mining strategy: "negatives pairs with higher contrastive similarity in a batch are more likely to be selected to compute the loss".
- **Language Modeling loss (LM)** activates the image-grounded text decoder: optimize a cross-entropy loss that "trains the model to maximize the likelihood of the text in an autoregressive manner", with label smoothing of 0.1. "Compared to the MLM loss that has been widely-used for VLP, LM enables the model with the generalization capability to convert visual information into coherent captions."

**Parameter sharing.** For efficient multi-task pre-training, "the text encoder and text decoder share all parameters except for the SA layers" — the encoder uses bidirectional self-attention to build representations of current tokens while the decoder uses causal self-attention to predict next tokens, so the encoding/decoding difference is "best captured by the SA layers", whereas embedding layers, CA layers, and FFN "function similarly between encoding and decoding tasks" (§3.2; validated by ablation in Table 3 below).

### Data: Captioning and Filtering (CapFilt) (§3.3)
Notation: a limited number of high-quality human-annotated pairs $`\{(I_h, T_h)\}`$ (e.g., COCO) vs a much larger number of web-crawled image/alt-text pairs $`\{(I_w, T_w)\}`$ whose alt-texts "often do not accurately describe the visual content of the images". CapFilt introduces two modules, **both initialized from the same pre-trained MED model and finetuned individually on the COCO dataset** ("a lightweight procedure"):

- The **captioner** is an image-grounded text *decoder*, finetuned with the LM objective; given web images $`I_w`$ it generates synthetic captions $`T_s`$, "with one caption per image".
- The **filter** is an image-grounded text *encoder*, finetuned with the ITC and ITM objectives; it "removes noisy texts in both the original web texts $`T_w`$ and the synthetic texts $`T_s`$", where a text is considered noisy "if the ITM head predicts it as unmatched to the image".

The filtered image-text pairs are combined with the human-annotated pairs to form a new dataset, which is used to **pre-train a new model** (Figure 3; the "new model" requirement is itself ablated in Table 13 below).

### Pre-training details (§4.1)
Implemented in PyTorch, pre-trained on two 16-GPU nodes. The image transformer is initialized from ViT pre-trained on ImageNet (Touvron et al., 2020; Dosovitskiy et al., 2021); the text transformer is initialized from BERT_base (Devlin et al., 2019). Two ViT variants: **ViT-B/16 and ViT-L/16**; "Unless otherwise specified, all results reported in this paper as 'BLIP' uses ViT-B." Pre-training: **20 epochs**, batch size **2880 (ViT-B) / 2400 (ViT-L)**; **AdamW** (Loshchilov & Hutter, 2017) with weight decay **0.05**; learning rate warmed up to **3e-4 (ViT-B) / 2e-4 (ViT-L)** and "decayed linearly with a rate of 0.85"; random image crops of resolution **224 × 224** during pre-training, increased to **384 × 384** during finetuning.

The 14M-image pre-training corpus is the same as Li et al. (2021a): two human-annotated datasets (COCO and Visual Genome) and three web datasets (Conceptual Captions, Conceptual 12M, SBU captions). An additional web dataset, **LAION** (Schuhmann et al., 2021), "contains 115M images with more noisy texts"; footnote 1: "We only download images whose shorter edge is larger than 256 pixels from the original LAION400M. Due to the large size of LAION, we only use 1/5 of it each epoch during pre-training." Dataset statistics (Table 15, appendix C, verified against the p.12 render):

| | COCO | VG | SBU | CC3M | CC12M | LAION |
|---|---|---|---|---|---|---|
| # image | 113K | 100K | 860K | 3M | 10M | 115M |
| # text | 567K | 769K | 860K | 3M | 10M | 115M |

**Finetuning hyperparameters** (Table 14, appendix A, verified against the p.12 render) — all tasks use AdamW with weight decay 0.05 and a cosine learning-rate schedule; image resolution 384 × 384 except VQA at 480 × 480 (following Wang et al., 2021):

| Task | init LR (ViT-L) | batch size | #epoch |
|---|---|---|---|
| Retrieval | 1e-5 (5e-6) | 256 | 6 |
| Captioning | 1e-5 (2e-6) | 256 | 5 |
| VQA | 2e-5 | 256 | 10 |
| NLVR² | 3e-5 | 256 | 15 |
| VisDial | 2e-5 | 240 | 20 |

### Downstream task setups (§5, appendix A)
- **Image-text retrieval** (COCO + Flickr30K, Karpathy splits — COCO 113k/5k/5k and Flickr30K 29k/1k/1k train/val/test; for COCO the appendix prints "113/5k/5k", and its Table 15 gives the training images as "113K"): finetune with ITC and ITM; for fast inference, first select k candidates by image-text feature similarity, then rerank by pairwise ITM scores (k = 256 for COCO, k = 128 for Flickr30K).
- **Image captioning** (NoCaps validation + COCO Karpathy test, model finetuned on COCO with LM): a prompt **"a picture of"** is added at the beginning of each caption (following Wang et al., 2021), "which leads to slightly better results"; inference uses beam search with beam size 3, maximum generation length 20.
- **VQA** (VQA2.0; 83k/41k/81k train/val/test images): treated as an *answer generation* task for open-ended VQA — the pre-trained model is rearranged so an image-question pair is first encoded into multimodal embeddings and then given to an answer decoder, finetuned with the LM loss using ground-truth answers as targets (Figure 5a); at inference the decoder ranks 3,128 candidate answers.
- **NLVR²** (reasoning over a *pair* of images): each transformer block of the image-grounded text encoder gets two cross-attention layers (initialized from the same pre-trained weights), one per input image, with outputs merged before the FFN — the merge layer does simple average pooling in the first 6 layers and concatenation followed by a linear projection in layers 6–12; an MLP classifier sits on the `[Encode]` output embedding (Figure 5b).
- **VisDial v1.0** (discriminative setting): image and caption embeddings are concatenated and passed to a dialog encoder through cross-attention; the dialog encoder is trained with ITM to discriminate whether an answer is true or false given the dialog history and image-caption embeddings (Figure 5c).
- **Zero-shot video-language transfer**: models trained on COCO-retrieval and VQA are evaluated directly on text-to-video retrieval and video QA; n frames per video are uniformly sampled (n = 8 for retrieval, n = 16 for QA) and frame features concatenated into one sequence — "this simple approach ignores all temporal information".

## Results
All table numbers below were transcribed from the visual render of the source PDF (the plain-text extraction displaces several table rows).

**CapFilt works, and scales (Table 1; §4.2).** C = captioner, F = filter; subscript B/L = the captioner/filter's vision backbone. On the 14M corpus with ViT-B/16, applying captioner or filter alone improves over the noisy baseline, and together they "compliment each other, leading to substantial improvements":

| Pre-train dataset | Bootstrap C / F | Vision backbone | Retrieval-FT (COCO) TR@1 / IR@1 | Retrieval-ZS (Flickr) TR@1 / IR@1 | Caption-FT (COCO) B@4 / CIDEr | Caption-ZS (NoCaps) CIDEr / SPICE |
|---|---|---|---|---|---|---|
| COCO+VG+CC+SBU (14M imgs) | ✗ / ✗ | ViT-B/16 | 78.4 / 60.7 | 93.9 / 82.1 | 38.0 / 127.8 | 102.2 / 13.9 |
| | ✗ / ✓_B | ViT-B/16 | 79.1 / 61.5 | 94.1 / 82.8 | 38.1 / 128.2 | 102.7 / 14.0 |
| | ✓_B / ✗ | ViT-B/16 | 79.7 / 62.0 | 94.4 / 83.6 | 38.4 / 128.9 | 103.4 / 14.2 |
| | ✓_B / ✓_B | ViT-B/16 | 80.6 / 63.1 | 94.8 / 84.9 | 38.6 / 129.7 | 105.1 / 14.4 |
| COCO+VG+CC+SBU+LAION (129M imgs) | ✗ / ✗ | ViT-B/16 | 79.6 / 62.0 | 94.3 / 83.6 | 38.8 / 130.1 | 105.4 / 14.2 |
| | ✓_B / ✓_B | ViT-B/16 | 81.9 / 64.3 | 96.0 / 85.0 | 39.4 / 131.4 | 106.3 / 14.3 |
| | ✓_L / ✓_L | ViT-B/16 | 81.2 / 64.1 | 96.0 / 85.5 | 39.7 / 133.3 | 109.6 / 14.7 |
| | ✗ / ✗ | ViT-L/16 | 80.6 / 64.1 | 95.1 / 85.5 | 40.3 / 135.5 | 112.5 / 14.7 |
| | ✓_L / ✓_L | ViT-L/16 | 82.4 / 65.1 | 96.7 / 86.7 | 40.4 / 136.7 | 113.2 / 14.8 |

CapFilt "can further boost performance with a larger dataset and a larger vision backbone, which verifies its scalability in both the data size and the model size"; a ViT-L captioner+filter also improves the *base* model (row ✓_L/✓_L with ViT-B backbone).

**Diversity is key for synthetic captions (Table 2; §4.3).** Nucleus sampling (p = 0.9) vs beam search for caption generation; "noise ratio" = share of synthetic captions the filter rejects:

| Generation method | Noise ratio | Retrieval-FT TR@1 / IR@1 | Retrieval-ZS TR@1 / IR@1 | Caption-FT B@4 / CIDEr | Caption-ZS CIDEr / SPICE |
|---|---|---|---|---|---|
| None | N.A. | 78.4 / 60.7 | 93.9 / 82.1 | 38.0 / 127.8 | 102.2 / 13.9 |
| Beam | 19% | 79.6 / 61.9 | 94.1 / 83.1 | 38.4 / 128.9 | 103.5 / 14.2 |
| Nucleus | 25% | 80.6 / 63.1 | 94.8 / 84.9 | 38.6 / 129.7 | 105.1 / 14.4 |

"Nucleus sampling leads to evidently better performance, despite being more noisy as suggested by a higher noise ratio from the filter."

**Parameter-sharing ablations (Tables 3–4; §4.4).** Sharing all text-transformer layers except self-attention is best — better than no sharing while using fewer parameters (224M shared-all vs 361M unshared; the all-except-SA model has 252M):

| Layers shared (pre-training) | #parameters | Retrieval-FT TR@1 / IR@1 | Retrieval-ZS TR@1 / IR@1 | Caption-FT B@4 / CIDEr | Caption-ZS CIDEr / SPICE |
|---|---|---|---|---|---|
| All | 224M | 77.3 / 59.5 | 93.1 / 81.0 | 37.2 / 125.9 | 100.9 / 13.1 |
| All except CA | 252M | 77.5 / 59.9 | 93.1 / 81.3 | 37.4 / 126.1 | 101.2 / 13.1 |
| All except SA | 252M | 78.4 / 60.7 | 93.9 / 82.1 | 38.0 / 127.8 | 102.2 / 13.9 |
| None | 361M | 78.3 / 60.5 | 93.6 / 81.9 | 37.8 / 127.4 | 101.8 / 13.9 |

"If the SA layers are shared, the model's performance would degrade due to the conflict between the encoding task and the decoding task." During CapFilt, by contrast, the captioner and filter must be **decoupled**: sharing their parameters drops performance, "which we mainly attribute to confirmation bias" — shared parameters make the filter less likely to reject the captioner's own noisy captions (noise ratio 8% vs 25%):

| Captioner & Filter | Noise ratio | Retrieval-FT TR@1 / IR@1 | Retrieval-ZS TR@1 / IR@1 | Caption-FT B@4 / CIDEr | Caption-ZS CIDEr / SPICE |
|---|---|---|---|---|---|
| Share parameters | 8% | 79.8 / 62.2 | 94.3 / 83.7 | 38.4 / 129.0 | 103.5 / 14.2 |
| Decoupled | 25% | 80.6 / 63.1 | 94.8 / 84.9 | 38.6 / 129.7 | 105.1 / 14.4 |

**Image-text retrieval SOTA (Table 5, finetuned; Table 6, zero-shot; §5.1).** "Using the same 14M pre-training images, BLIP outperforms the previous best model ALBEF by +2.7% in average recall@1 on COCO." Finetuned results (R@1/R@5/R@10):

| Method | Pre-train #Images | COCO TR | COCO IR | Flickr30K TR | Flickr30K IR |
|---|---|---|---|---|---|
| UNITER (Chen et al., 2020) | 4M | 65.7 / 88.6 / 93.8 | 52.9 / 79.9 / 88.0 | 87.3 / 98.0 / 99.2 | 75.6 / 94.1 / 96.8 |
| VILLA (Gan et al., 2020) | 4M | – / – / – | – / – / – | 87.9 / 97.5 / 98.8 | 76.3 / 94.2 / 96.8 |
| OSCAR (Li et al., 2020) | 4M | 70.0 / 91.1 / 95.5 | 54.0 / 80.8 / 88.5 | – / – / – | – / – / – |
| UNIMO (Li et al., 2021b) | 5.7M | – / – / – | – / – / – | 89.4 / 98.9 / 99.8 | 78.0 / 94.2 / 97.1 |
| ALIGN (Jia et al., 2021) | 1.8B | 77.0 / 93.5 / 96.9 | 59.9 / 83.3 / 89.8 | 95.3 / 99.8 / 100.0 | 84.9 / 97.4 / 98.6 |
| ALBEF (Li et al., 2021a) | 14M | 77.6 / 94.3 / 97.2 | 60.7 / 84.3 / 90.5 | 95.9 / 99.8 / 100.0 | 85.6 / 97.5 / 98.9 |
| **BLIP** | 14M | 80.6 / 95.2 / 97.6 | 63.1 / 85.3 / 91.1 | 96.6 / 99.8 / 100.0 | 87.2 / 97.5 / 98.8 |
| **BLIP** | 129M | 81.9 / 95.4 / 97.8 | 64.3 / 85.7 / 91.5 | 97.3 / 99.9 / 100.0 | 87.3 / 97.6 / 98.9 |
| **BLIP_CapFilt-L** | 129M | 81.2 / 95.7 / 97.9 | 64.1 / 85.8 / 91.6 | 97.2 / 99.9 / 100.0 | 87.5 / 97.7 / 98.9 |
| **BLIP_ViT-L** | 129M | 82.4 / 95.4 / 97.9 | 65.1 / 86.3 / 91.8 | 97.4 / 99.8 / 99.9 | 87.6 / 97.7 / 99.0 |

(BLIP_CapFilt-L = a ViT-B model pre-trained on a dataset bootstrapped by a ViT-L captioner and filter.) Zero-shot retrieval on Flickr30K, transferring the COCO-finetuned model (Table 6, TR R@1/R@5/R@10 then IR R@1/R@5/R@10): CLIP (400M) 88.0/98.7/99.4, 68.7/90.6/95.2; ALIGN (1.8B) 88.6/98.7/99.7, 75.7/93.8/96.8; ALBEF (14M) 94.1/99.5/99.7, 82.8/96.3/98.1; **BLIP (14M) 94.8/99.7/100.0, 84.9/96.7/98.3; BLIP (129M) 96.0/99.9/100.0, 85.0/96.8/98.6; BLIP_CapFilt-L (129M) 96.0/99.9/100.0, 85.5/96.8/98.7; BLIP_ViT-L (129M) 96.7/100.0/100.0, 86.7/97.3/98.7** — "BLIP also outperforms existing methods by a large margin."

**Image captioning (Table 7; §5.2).** NoCaps validation (CIDEr/SPICE per domain) + COCO Karpathy test (BLEU@4/CIDEr), all methods with cross-entropy finetuning:

| Method | Pre-train #Images | in-domain C/S | near-domain C/S | out-domain C/S | overall C/S | COCO B@4 / C |
|---|---|---|---|---|---|---|
| Enc-Dec (Changpinyo et al., 2021) | 15M | 92.6 / 12.5 | 88.3 / 12.1 | 94.5 / 11.9 | 90.2 / 12.1 | – / 110.9 |
| VinVL† (Zhang et al., 2021) | 5.7M | 103.1 / 14.2 | 96.1 / 13.8 | 88.3 / 12.1 | 95.5 / 13.5 | 38.2 / 129.3 |
| LEMON_base† (Hu et al., 2021) | 12M | 104.5 / 14.6 | 100.7 / 14.0 | 96.7 / 12.4 | 100.4 / 13.8 | – / – |
| LEMON_base† (Hu et al., 2021) | 200M | 107.7 / 14.7 | 106.2 / 14.3 | 107.9 / 13.1 | 106.8 / 14.1 | 40.3 / 133.3 |
| **BLIP** | 14M | 111.3 / 15.1 | 104.5 / 14.4 | 102.4 / 13.7 | 105.1 / 14.4 | 38.6 / 129.7 |
| **BLIP** | 129M | 109.1 / 14.8 | 105.8 / 14.4 | 105.7 / 13.7 | 106.3 / 14.3 | 39.4 / 131.4 |
| **BLIP_CapFilt-L** | 129M | 111.8 / 14.9 | 108.6 / 14.8 | 111.5 / 14.2 | 109.6 / 14.7 | 39.7 / 133.3 |
| LEMON_large† (Hu et al., 2021) | 200M | 116.9 / 15.8 | 113.3 / 15.1 | 111.3 / 14.0 | 113.4 / 15.0 | 40.6 / 135.7 |
| SimVLM_huge (Wang et al., 2021) | 1.8B | 113.7 / – | 110.9 / – | 115.2 / – | 112.2 / – | 40.6 / 143.3 |
| **BLIP_ViT-L** | 129M | 114.9 / 15.2 | 112.1 / 14.9 | 115.3 / 14.4 | 113.2 / 14.8 | 40.4 / 136.7 |

"BLIP with 14M pre-training images substantially outperforms methods using a similar amount of pre-training data. BLIP with 129M images achieves competitive performance as LEMON with 200M images." Per the table caption, VinVL† and LEMON† "require an object detector pre-trained on 2.5M images with human-annotated bounding boxes and high resolution (800×1333) input images"; the §5.2 text adds, of LEMON only, that it "requires a computational-heavy pre-trained object detector and higher resolution (800×1333) input images, leading to substantially slower inference time than the detector-free BLIP which uses lower resolution (384×384) input images"; "SimVLM_huge uses 13× more training data and a larger vision backbone than ViT-L".

**VQA and NLVR² (Table 8; §5.3–5.4).** VQA test-dev/test-std and NLVR² dev/test-P:

| Method | Pre-train #Images | VQA test-dev / test-std | NLVR² dev / test-P |
|---|---|---|---|
| LXMERT | 180K | 72.42 / 72.54 | 74.90 / 74.50 |
| UNITER | 4M | 72.70 / 72.91 | 77.18 / 77.85 |
| VL-T5/BART | 180K | – / 71.3 | – / 73.6 |
| OSCAR | 4M | 73.16 / 73.44 | 78.07 / 78.36 |
| SOHO | 219K | 73.25 / 73.47 | 76.37 / 77.32 |
| VILLA | 4M | 73.59 / 73.67 | 78.39 / 79.30 |
| UNIMO | 5.6M | 75.06 / 75.27 | – / – |
| ALBEF | 14M | 75.84 / 76.04 | 82.55 / 83.14 |
| SimVLM_base† | 1.8B | 77.87 / 78.14 | 81.72 / 81.77 |
| **BLIP** | 14M | 77.54 / 77.62 | 82.67 / 82.30 |
| **BLIP** | 129M | 78.24 / 78.17 | 82.48 / 83.08 |
| **BLIP_CapFilt-L** | 129M | 78.25 / 78.32 | 82.15 / 82.24 |

"Using 14M images, BLIP outperforms ALBEF by +1.64% on the test set. Using 129M images, BLIP achieves better performance than SimVLM which uses 13× more pre-training data and a larger vision backbone with an additional convolution stage." On NLVR², BLIP "outperforms all existing methods except for ALBEF which performs an extra step of customized pre-training"; "Interestingly, performance on NLVR² does not benefit much from additional web images, possibly due to the domain gap between web data and downstream data." (Note a paper-internal variant documented as-is: UNIMO's pre-train image count is listed as 5.7M in Table 5 but 5.6M in Table 8.)

**Visual Dialog (Table 9; §5.5).** VisDial v1.0 validation: BLIP MRR 69.41, R@1 56.44, R@5 85.90, R@10 93.30, MR 3.20 — vs VD-BERT (67.44 / 54.02 / 83.96 / 92.33 / 3.53) and VD-ViLBERT† (69.10 / 55.88 / 85.50 / 93.29 / 3.25); state of the art on this validation set.

**Zero-shot video-language transfer (Tables 10–11; §5.6).** Text-to-video retrieval on the 1k test split of MSRVTT (R@1/R@5/R@10/MdR): zero-shot BLIP **43.3 / 65.6 / 74.7 / 2** vs the best prior zero-shot FiT (18.7 / 39.5 / 51.6 / 10) — and ahead of *finetuned* ClipBERT (22.0 / 46.8 / 59.9 / 6) and VideoCLIP (30.9 / 55.4 / 66.8 / –): "zero-shot BLIP even outperforms models finetuned on the target video dataset by +12.4% in recall@1". Zero-shot video QA (top-1 test accuracy): BLIP 19.2 (MSRVTT-QA) and 35.2 (MSVD-QA) vs zero-shot VQA-T at 2.9 / 7.5 (finetuned methods reach 41.5 / 46.3, VQA-T) — "Despite the domain difference and lack of temporal modeling, our models achieve state-of-the-art performance on both video-language tasks."

**Additional ablations (Tables 12–13; §6).** (i) *The improvement is not from longer training*: replicating the original noisy web texts to match the bootstrapped dataset's samples-per-epoch (24.7M texts) does not help (TR@1 78.3 vs 78.4 baseline; CapFilt at the same #texts reaches 80.6). (ii) *A new model must be trained on the bootstrapped dataset*: continuing to train the previous pre-trained model offers less gain than training a new model (e.g. NoCaps CIDEr 104.5 vs 105.1) — "This observation agrees with the common practice in knowledge distillation, where the student model cannot be initialized from the teacher."

## Figures
> Figure images extracted **2026-06-12** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, default Docling backend) from the 12-page source PDF. The paper has **6 figures** (Fig 1 p.1, Fig 2 p.2, Fig 3 p.4, Fig 4 p.5, Fig 5 p.7, Fig 6 p.12). The extractor produced **13 captures, every one viewed for this section**: Figures 1, 2, 3, and 5 were captured **complete** (4 of the 6 figures), while Figures 4 and 6 — each a row/grid of example photos annotated with web text $`T_w`$ and synthetic text $`T_s`$ — were captured **only as their inner photographs** (3 captures for Fig 4, 6 for Fig 6, all nine viewed), *without* the $`T_w`$/$`T_s`$ text panels that carry those figures' meaning; the texts are therefore quoted below from the page renders. **Manifest-label caveat** (Tier-3 page-adjacency fallback): six of the photo captures carry wrong labels in `manifest.json` — `fig-05`/`fig-06` are labelled "Table 2"/"Table 3" and `fig-08`/`fig-10`/`fig-11`/`fig-12` are labelled "Table 14"/"Table 15"/"Table 14 (reused)"/"Table 14 (reused)" respectively — all six are actually sample photographs (verified by viewing), and Tables 2/3/14/15 were **not** captured as images. Docling also detected 15 tables (not copied to the manifest; v0.1 limitation). Tables 1–5, 7, 8, 14 and 15 are transcribed in full in `## Method`/`## Results` from the visual page renders, and Tables 6 and 9 in full in prose. Tables 10–13 are **summarised with selected values only**: Table 10 omits the zero-shot ActBERT, SupportSet, MIL-NCE and VideoCLIP rows; Table 11 omits the finetuned HME and HCRN rows; Table 12 gives TR@1 only; Table 13 gives NoCaps CIDEr only.

- **Figure 1 — CapFilt teaser** (p.1). A chocolate-cake photo with the two CapFilt modules in action: the web alt-text "blue sky bakery in sunset park" is rejected by the filter (red ✗), while the captioner's synthetic caption "chocolate cake with cream frosting and chocolate sprinkles on top" is accepted (green ✓). From the caption: "We use a Captioner (Cap) to generate synthetic captions for web images, and a Filter (Filt) to remove noisy captions."
  *Figure omitted in the public edition; see Figure 1 in the [original paper](https://arxiv.org/abs/2201.12086).*
  *Source: Li et al. (2022), "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation", Fig 1.*
- **Figure 2 — MED pre-training architecture and objectives** (p.2). Four columns: the ViT image encoder (N× self-attention + feed-forward blocks); the unimodal text encoder (bidirectional self-attention; its cross-attention slot drawn dashed/inactive) paired with the image branch through **ITC**; the image-grounded text encoder (bi self-attention + cross-attention + FFN, input "[Encode] + …") trained with **ITM**; and the image-grounded text decoder (**causal** self-attention + cross-attention + FFN, input "[Decode] + …") trained with **LM** — all over the example sentence "a little girl holding a kitten next to a blue fence". Per the caption, blocks with "the same color" share parameters.
  *Figure omitted in the public edition; see Figure 2 in the [original paper](https://arxiv.org/abs/2201.12086).*
  *Source: Li et al. (2022), "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation", Fig 2.*
- **Figure 3 — CapFilt learning framework** (p.4). Left panel "Model Pretraining": the noisy dataset $`D = \{(I_w, T_w)\} + \{(I_h, T_h)\}`$ pre-trains the MED. Right panel "Dataset Bootstrapping": the filter (image-grounded text encoder, ITC&ITM-finetuned on $`\{(I_h, T_h)\}`$) and the captioner (image-grounded text decoder, LM-finetuned) are derived from the pre-trained model; the captioner turns $`\{I_w\}`$ into $`\{(I_w, T_s)\}`$, the filter screens both web and synthetic texts, and the bootstrapped dataset $`D = \{(I_w, T_w)\} + \{(I_w, T_s)\} + \{(I_h, T_h)\}`$ (filtered) trains a **new** model. A legend defines $`I_w / I_h / T_w / T_s / T_h`$ with red (noisy) vs green (clean) text colors.
  *Figure omitted in the public edition; see Figure 3 in the [original paper](https://arxiv.org/abs/2201.12086).*
  *Source: Li et al. (2022), "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation", Fig 3.*
- **Figure 4 — examples of web vs synthetic text** (p.5) — *captured as its three inner photographs only* (each viewed; the $`T_w`$/$`T_s`$ panels quoted here from the p.5 render; green = accepted by the filter, red = rejected):
  - `fig-04-page-5.png` — sunset over a lake with a flock of birds in flight. $`T_w`$ "from bridge near my house" (rejected); $`T_s`$ "a flock of birds flying over a lake at sunset" (accepted).
  - `fig-06-page-5.png` — a potted plant sitting on a pile of white pebbles. $`T_w`$ "in front of a house door in Reichenfels, Austria" (rejected); $`T_s`$ "a potted plant sitting on top of a pile of rocks" (accepted).
  - `fig-05-page-5.png` — a medieval stone castle with flags. Here the *web* text wins: $`T_w`$ "the current castle was built in 1180, replacing a 9th century wooden castle" (accepted); $`T_s`$ "a large building with a lot of windows on it" (rejected) — here the filter keeps the web text and rejects the synthetic one. It judges each text on its own ("a text is considered to be noisy if the ITM head predicts it as unmatched to the image", §3.3), so it does not favour synthetic text per se, and both texts of one image can survive.

  *Source: Li et al. (2022), "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation", Fig 4.*
- **Figure 5 — downstream-task architectures** (p.7). Three rewirings of the pre-trained MED: **(a) VQA** — image encoder + question encoder ("[Encode] + Q"), feeding an answer *decoder* ("[Decode]"); **(b) NLVR²** — two image encoders (one per input image) with two cross-attention branches per block fused by a merge layer, "[Encode] + Text" → true/false; **(c) VisDial** — image encoder + caption encoder ("[Encode] + C") feeding a dialog encoder ("[Encode] + QA + Dialog History") → true/false. Caption legend: "Q: question; C: caption; QA: question-answer pair."
  *Figure omitted in the public edition; see Figure 5 in the [original paper](https://arxiv.org/abs/2201.12086).*
  *Source: Li et al. (2022), "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation", Fig 5.*
- **Figure 6 — additional examples of web vs synthetic text** (p.12, appendix B) — *captured as its six inner photographs only* (each viewed; per the p.12 render these are cases "where the web captions are filtered out, and the synthetic captions are kept"): `fig-08-page-12.png` (wooden boardwalk over dune grass), `fig-10-page-12.png` (half-timbered house with parked cars), `fig-11-page-12.png` (the moon against a black night sky), `fig-09-page-12.png` (sun through clouds over the sea), `fig-13-page-12.png` (close-up of a small white flower), `fig-12-page-12.png` (autumn-coloured forest hillside).
  *Source: Li et al. (2022), "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation", Fig 6.*

## Key innovation
1. **Multimodal mixture of Encoder-Decoder (MED)**: one pre-trained transformer that operates as a unimodal encoder (ITC), an image-grounded text encoder (ITM), or an image-grounded text decoder (LM), sharing all text-transformer parameters except the self-attention layers — a unified VLP architecture that "transfers flexibly to both vision-language understanding and generation tasks" (abstract), where, per §2.1, encoder-based and encoder-decoder models each excelled at only one family and the prior single unified encoder-decoder (Zhou et al., 2020) "also limits the model's capability".
2. **CapFilt dataset bootstrapping**: use the model itself — a captioner finetuned on COCO to write diverse synthetic captions (nucleus sampling), and a decoupled filter finetuned on COCO to reject unmatched captions — to convert a noisy web corpus into a cleaner, more informative one, then pre-train a new model on it. The data-quality intervention, not just data scale, drives the gains (Tables 1, 2, 12).

## Lineage
**Builds on:** *no key is emitted.* `lineage: []` records that BLIP makes no per-work derivation claim clearing the §2 emission criterion — **not** that the paper has no antecedents. Every work it names is either a component it instantiates off the shelf or a landscape it positions against, which §2 excludes as *merely uses* **however central they are**. The unimodal text encoder "is the same as BERT" and the text transformer is *initialized from* BERT_base — an identity statement and an initialization, not a derivation ([src-bert-2018](src-bert-2018.md) (relates-to)). The image encoder is one the paper says it *employs* ("we employ a visual transformer (Dosovitskiy et al., 2021) as our image encoder"), initialized from ImageNet-pre-trained ViT weights, and that initialization is cited **collectively** with Touvron et al. 2020, on which ADR 0020 withholds ([src-vit-2020](src-vit-2020.md) (relates-to)). CLIP is the paper’s **named example** of encoder-based VLP and noisy-web-pair scaling, with ITC’s effectiveness credited **collectively** to Radford et al. 2021 and Li et al. 2021a ([src-clip-2021](src-clip-2021.md) (relates-to)). Outside the vault, **ALBEF** (Li et al., 2021a) is the work BLIP draws on most heavily and the one it most often attaches a derivation-flavoured predicate to — but each such predicate attaches to a **part** or a procedure: "we follow the ITC loss by Li et al. (2021a)", "we adopt the hard negative mining strategy by Li et al. (2021a)", and its 14M pre-training corpus; and, for finetuning, retrieval reranking ("we follow Li et al. (2021a) and first select k candidates based on the image-text feature similarity, and then rerank the selected candidates based on their pairwise ITM scores"), VQA framing ("we follow Li et al. (2021a) and consider it as an answer generation task") and the VQA splits ("Following Li et al. (2021a), we use both training and validation splits for training"). Under ADR 0021 the pre-training items are **ingredients the component instantiates**, and the finetuning items are settings BLIP *merely uses*; neither is the source of the idea, so no key is emitted for ALBEF either; calling it the "closest direct ancestor" overstated ingredient reuse as lineage and is withdrawn here (a trusted concept page still carries it; see `## Knowledge Conflict`). The paper also attaches "similar as" and "follow" to SimVLM (Wang et al., 2021), and "follow" to the VisDial works, but only for finetuning and evaluation settings: "Similar as Wang et al. (2021), we add a prompt “a picture of” at the beginning of each caption" (§5.2), "for VQA where we follow Wang et al. (2021) and use 480 × 480 images" (App. A), and "We follow the discriminative setting where the model ranks a pool of answer candidates (Gan et al., 2019; Wang et al., 2020; Murahari et al., 2020)" (§5.5). These are settings it *merely uses*, not the source of any BLIP component, so no key is emitted for them. Transitively, every component is a [Transformer](src-transformer-2017.md).

**Led to:** *(successor context beyond this source, recorded for navigation, not as claims of the paper)* BLIP-2 (Li et al., 2023) continues this line by bootstrapping vision-language pre-training from frozen image encoders and frozen large language models; the released BLIP captioner was widely reused to generate synthetic captions for web-scale corpora feeding later multimodal and generative models. [src-flamingo-2022](src-flamingo-2022.md) is a **contemporary**, not a descendant — cross-linked via `contrasts-with` in `## Connections`. Nothing here turns on where pages happen to exist: a target's absence governs only whether a key *resolves*, never whether it is *written* (constitution §2).

## Connections
- [src-clip-2021](src-clip-2021.md) (contrasts-with) — CLIP is a dual-encoder trained with a contrastive objective only (understanding/retrieval-style tasks, zero-shot classification); BLIP is a mixture encoder-decoder that adds generation, and its data thesis inverts CLIP's: where CLIP scaled noisy web pairs, BLIP shows "the noisy web text is suboptimal" and cleans it.
- [src-flamingo-2022](src-flamingo-2022.md) (contrasts-with) — a contemporary VLM (Flamingo, Apr 2022 vs BLIP Jan 2022). BLIP **jointly pre-trains** a mixture encoder-decoder (MED) with three objectives (ITC + ITM + LM) and bootstraps its data with CapFilt; Flamingo instead keeps a pretrained vision encoder and a large LM **frozen**, bridges them with gated cross-attention (GATED XATTN-DENSE), and emphasises **few-shot in-context** learning on *interleaved* image/video-text sequences. Neither builds on the other (independent, near-simultaneous work); reciprocal of the Flamingo page's `contrasts-with` link.
- [src-bert-2018](src-bert-2018.md) (relates-to) — text encoder identical in form to BERT and initialized from BERT_base (an instantiated component, so no `lineage:` key — see `## Lineage`); its generation objective is **LM** (autoregressive), which the paper frames as an explicit departure from the **MLM** loss "widely-used for VLP" (§3.2); MLM is also the objective BERT pre-trains with, which BERT's paper describes as "inspired by the Cloze task (Taylor, 1953)" ([src-bert-2018](src-bert-2018.md)) (BLIP's BERT-derived encoder itself trains with ITC/ITM, not MLM).
- [src-vit-2020](src-vit-2020.md) (relates-to) — patch-based image encoding with a [CLS] global feature; the detector-free choice ("more computation-friendly") vs the UNITER-era region-feature pipelines. *(As read 2026-10-30, the ViT page still types this edge `[[src-blip-2022|led-to]]`, which does not match this page's `relates-to` reading; see `## Knowledge Conflict`.)*
- [src-gpt-3-2020](src-gpt-3-2020.md) — sibling evidence (in NLP) that autoregressive LM objectives confer generation; BLIP's LM loss brings caption generation into VLP. *(Navigation link; BLIP does not cite GPT-3.)*
- knowledge-distillation — the paper's own framing of CapFilt: the captioner and the filter each "distills its knowledge", through synthetic captions and through noise removal respectively (§2.2).
- [contrastive-learning](../concepts/contrastive-learning.md), [cross-attention](../concepts/cross-attention.md), [vision-language-pretraining](../concepts/vision-language-pretraining.md) — existing concept pages. nucleus-sampling, image-captioning — concept pages still to be written.

## Common confusions
- **BLIP's "zero-shot" ≠ the vault's [zero-shot](../concepts/zero-shot.md) sense.** Here "zero-shot" means *no training on the target dataset or domain*, not *no task-specific training*: the models used are already finetuned for the task, on images. Flickr30K retrieval comes from "directly transferring the model finetuned on COCO to Flickr30K" (§5.1), NoCaps captioning (labelled "Caption-ZS (NoCaps)" in Table 1) uses "the model finetuned on COCO with the LM loss" (§5.2), and the video results "directly evaluate the models trained on COCO-retrieval and VQA, respectively" (§5.6). So "zero-shot BLIP even outperforms models finetuned on the target video dataset" compares COCO-finetuned models with video-finetuned ones, not an untrained model with trained ones.
- **BLIP vs CLIP.** Similar names, different designs: CLIP = a dual-encoder (one image encoder, one text encoder) + contrastive loss only, no text generation; BLIP = one mixture model with three modes including a *decoder*, jointly trained with ITC + ITM + LM. BLIP's headline contribution is as much about *data quality* (CapFilt) as architecture.
- **ITC vs ITM.** Both are "understanding" objectives but differ in depth: ITC aligns *unimodal* embeddings (no cross-modal interaction in the encoders; cheap, used for first-stage retrieval candidates), while ITM runs the *image-grounded* text encoder with cross-attention and predicts matched/unmatched (expensive, fine-grained, used for reranking and as the filter's noise test).
- **MED ≠ a single fixed encoder-decoder.** The paper distinguishes its mixture from "a single unified encoder-decoder (Zhou et al., 2020)", which "limits the model's capability"; the MED is *re-configured per objective/task*, with shared parameters except self-attention.
- **CapFilt ≠ longer training, and ≠ classic (label-preserving) [data-augmentation](../concepts/data-augmentation.md).** Table 12 shows replicating noisy texts to match training length does not help; the gain comes from caption quality and diversity. The paper discusses CapFilt in its Data Augmentation related work (§2.3), where the contrast it draws is with augmentation for NLP: "Different from these methods which focus on the low-resource language-only tasks, our method demonstrates the advantage of synthetic captions in large-scale vision-language pre-training." Unlike classic augmentation, which transforms existing inputs, CapFilt writes new captions and removes mismatched ones.
- **The captioner and filter should be decoupled, and the bootstrapped dataset trains a *new* model.** Sharing captioner/filter parameters lowers downstream performance, "which we mainly attribute to confirmation bias", as the paper puts it (with shared parameters the filter removes less of the captioner's own noise: it flags a lower noise ratio, 8% shared vs 25% decoupled, Table 4); continuing to train the previous pre-trained model "offers less gain compared to training a new model with the bootstrapped dataset" (Table 13), where the new model is a fresh pre-training run, not a continuation of the old model, and is not trained from scratch (BLIP pre-training initialises from ImageNet ViT and BERT_base, §4.1). Both are operational details easy to get wrong when reproducing CapFilt.
- **BLIP (this paper, 2022) vs BLIP-2 (2023).** *(Successor context beyond this source.)* BLIP-2 is a different architecture (Q-Former bridging *frozen* image encoders and *frozen* LLMs); this page covers only the original BLIP.
- **Which model is "BLIP"?** "Unless otherwise specified, all results reported in this paper as 'BLIP' uses ViT-B" (§4.1); BLIP_CapFilt-L is still a ViT-B model — only its *bootstrapping* modules used ViT-L.

## Glossary terms
- **VLP (Vision-Language Pre-training)** — pre-training on large-scale image-text pairs to improve downstream vision-language tasks.
- **MED (Multimodal mixture of Encoder-Decoder)** — BLIP's multi-task architecture operating as unimodal encoder / image-grounded text encoder / image-grounded text decoder.
- **CapFilt (Captioning and Filtering)** — the dataset-bootstrapping method: synthetic-caption generation plus filter-based noise removal.
- **Captioner** — image-grounded text decoder finetuned with LM on COCO; generates one synthetic caption per web image.
- **Filter** — image-grounded text encoder finetuned with ITC+ITM on COCO; removes texts the ITM head predicts as unmatched.
- **ITC (Image-Text Contrastive loss)** — aligns visual and text feature spaces; uses ALBEF-style momentum encoder and soft labels.
- **ITM (Image-Text Matching loss)** — binary matched/unmatched classification on the multimodal representation, with hard negative mining.
- **LM (Language Modeling loss)** — autoregressive cross-entropy caption generation objective (label smoothing 0.1), in contrast to masked language modeling (MLM).
- **Hard negative mining** — preferentially selecting in-batch negatives with high contrastive similarity for the ITM loss.
- **Nucleus sampling** — stochastic decoding sampling from the smallest token set whose cumulative probability exceeds p (= 0.9 here); the source of caption diversity.
- **Alt-text** — the web-crawled text paired with an image; "often do not accurately describe the visual content".
- **Noise ratio** — the percentage of texts the filter rejects as unmatched (e.g., 25% for nucleus-sampled captions, 19% for beam search).

## Quotes
> "BLIP effectively utilizes the noisy web data by bootstrapping the captions, where a captioner generates synthetic captions and a filter removes the noisy ones." (Abstract)

> "our paper shows that the noisy web text is suboptimal for vision-language learning." (§1, p.1)

> "our proposed CapFilt can be interpreted as a more effective way to perform KD in the context of VLP, where the captioner distills its knowledge through semantically-rich synthetic captions, and the filter distills its knowledge by removing noisy captions." (§2.2, p.2)

> "We hypothesis [sic] that the reason is that nucleus sampling generates more diverse and surprising captions, which contain more new information that the model could benefit from." (§4.3, p.5)

> "The performance on the downstream tasks decreases, which we mainly attribute to confirmation bias." (§4.4, p.6 — on sharing parameters between captioner and filter)

> "We hope that our paper motivates future work to focus on making improvements in both the model aspect and the data aspect, the bread and butter of vision-language research." (§7, p.9)

## Knowledge Conflict

- **How the BLIP–ViT edge is typed** (against [src-vit-2020](src-vit-2020.md), `cross-verified`, as read 2026-10-30). The ViT page types both of its links to this paper `led-to`: its "Led to" list (L171, `[[src-blip-2022|led-to]]` "(BLIP's vision-language pre-training uses a ViT image encoder, §3.1)") and its Connections entry (L181). This page carries no `lineage:` key for ViT and types the edge `relates-to` (see `## Lineage` and `## Connections`), because the paper says it *employs* a ViT as its image encoder ("We employ a visual transformer (Dosovitskiy et al., 2021) as our image encoder", §3.1) and initialises it from ImageNet-pre-trained weights cited collectively: an instantiated component, not a derivation (constitution §2; `_meta/decisions/0020`, `_meta/decisions/0024` Q1). A `led-to` on the ViT page asserts the reciprocal of an edge this page does not carry. This page is not changed toward the ViT page; the ViT retype is outside this audit's write surface and is routed for repair there.
- **Whether ALBEF is BLIP's ancestor** (against [vision-language-pretraining](../concepts/vision-language-pretraining.md), `cross-verified`, as read 2026-10-30). That concept page's list of ungrounded VLP models (L81) glosses ALBEF as "(BLIP's closest direct ancestor)". This page gives ALBEF (Li et al., 2021a) no lineage reading: every derivation-flavoured predicate the paper attaches to ALBEF attaches to a part or a procedure (the ITC loss, hard-negative mining, the 14M corpus, finetuning settings), which `_meta/decisions/0021` treats as ingredients or settings merely used, not the source of the idea (see `## Lineage`). This page is not changed toward the concept page; that wording is outside this audit's write surface and is routed for repair there.

## Open Questions
- The paper's own listed directions (§7): "(1) Multiple rounds of dataset bootstrapping; (2) Generate multiple synthetic captions per image to further enlarge the pre-training corpus; (3) Model ensemble by training multiple different captioners and filters and combining their forces in CapFilt."
- Why exactly does NLVR² not benefit much from additional web images (the paper speculates a web-vs-downstream domain gap, §5.4) — and does CapFilt-style cleaning help or hurt such reasoning-heavy tasks specifically?
- The video results ignore all temporal information, yet zero-shot BLIP beats models finetuned on the target video dataset on text-to-video retrieval (Table 10); on video QA (Table 11) it trails every finetuned model on MSRVTT-QA, and on MSVD-QA it beats only HME — how much of "video understanding" in these benchmarks is really static-frame understanding?
- Owner TODO: when [src-vit-2020](src-vit-2020.md), [src-flamingo-2022](src-flamingo-2022.md), and [src-llava-2023](src-llava-2023.md) are ingested, revisit the Lineage links (and CLIP's led-to arc) and add a comparison page for encoder-only vs mixture vs frozen-LLM-bridge VLP designs. **[AI revisit 2026-06-22, 2nd-order reciprocity drain 3/4]:** all three are now ingested (`cross-verified`); the lineage-link revisit half is done — the dangling `lineage:` key `vit2020` was normalised to ViT's resolved `citation_key` `dosovitskiy2021vit`, and BLIP↔ViT reciprocity is complete (the ViT page carries the reciprocal `[[src-blip-2022|led-to]]`→BLIP link as of drain 1, mirroring BLIP's `[[src-vit-2020|builds-on]]`). The remaining half — the encoder-only vs mixture vs frozen-LLM-bridge VLP **comparison page** — stays an owner-gated follow-up (handoff follow-up F; a separate `type: comparison` page, scoped on its own). **[Superseded 2026-08-28, both halves.]** (1) The comparison-page half is **discharged**: `wiki/comparisons/vision-language-model-designs.md` exists, so this page is no longer an uncreated follow-up. (2) The lineage-link half settled key *normalisation*, never *emission*, and its result no longer stands: all three `lineage:` keys were withdrawn on 2026-08-28 after first-hand enumeration of every BERT / ViT / CLIP citation site in the paper found no derivation predicate attaching any of them to BLIP’s own contribution, leaving `lineage: []` (see `## Lineage`). The `[[src-vit-2020|builds-on]]` typing quoted above was retyped `relates-to` in the same change; the wording here is kept as the record of what it was on 2026-06-22.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- 2026-06-12 — `draft → audit-passed` (Gate 1+2 passed; audit-id 23f8c7e4; report `_meta/audit-reports/2026-06-12-1238-src-blip-2022.md`). Gate 1: 0 Critical, 2 Major (both V-round confirmed and fixed — Key-innovation primacy wording reworded to the paper's "new/unified" framing; tutor-layer SOTA list rescoped with the NLVR²-ALBEF exception explicit), 7 Minor (4 fixed, 3 declined/dismissed with rationale). Gate 2: direct codex(gpt-5.5), MODEL=GPT-5, 144 verified item-lines over 4 bounded batches, mismatches=0, VERDICT CLEAN; 9 EXTRACTION-SUSPECT items (Table 8 multi-column displacement in the extract — CLASS-EXTENSION-CANDIDATE, first logged instance) all blind-adjudicated resolved-in-favour against the p.7 visual render (reconciliation 9=9). Paper-internal variant documented, not harmonised: UNIMO 5.7M (Table 5) vs 5.6M (Table 8).
- 2026-06-12 — `audit-passed → ai-verified` (Gate 3 passed; gate3-id 5a1fc8fa; report `_meta/audit-reports/2026-06-12-1250-src-blip-2022-gate3.md`). 0 Critical / 0 Major / 2 Minor carried forward (reciprocal `[[src-blip-2022|led-to]]` backfill owed on src-bert-2018; the future cross-attention concept page must reconcile the term with the Transformer page's "encoder-decoder attention"). Tutor layer accurate (both Gate-1 rewrites verified at tutor level); all 3 epi analogies sound, flagged, and bounded; 28 wikilinks resolve or are queue/concept forward references; lineage mirror exact and acyclic; no contradiction with the 19 trusted pages. Four AI-audit fields preserved. The autonomous loop's ceiling — `canonical` remains an optional later human-review step.
- [maintenance] 2026-06-12 — carried-forward-Minor cleanup (post-promotion polish; `/auto-run`): (1) reciprocal `[[src-blip-2022|led-to]]` backfilled on src-bert-2018 `## Lineage` (resolves the Gate-3 Minor #1 above). (2) `## Connections` BERT bullet — LM-vs-MLM phrasing refined for source fidelity: the paper frames LM as a departure from "the MLM loss widely-used for VLP" (§3.2), not from BERT specifically, and BLIP's BERT-derived encoder itself trains with ITC/ITM, not MLM (a Tier-1 Q1/Q7 fidelity refinement; no number, claim, or attribution changed). (3) `paradigm: multimodal` re-examined and left unchanged — a valid `§Enums` value, cleared by the Gate-1 R2 classification audit. Status stays `ai-verified`; the four AI-audit fields preserved; `last_updated` already 2026-06-12 (== `audited_on`).
- [maintenance] 2026-06-14 — reciprocal cross-link backfill (`/auto-run`, post-Flamingo-ingest): added `[[src-flamingo-2022|contrasts-with]]` to `## Connections` (mirrors the Flamingo page's `[[src-blip-2022|contrasts-with]]`) and refined the `## Led to` note now that Flamingo is ingested — Flamingo is a **contemporary** (Apr 2022 vs BLIP Jan 2022), cross-linked via `contrasts-with`, NOT a BLIP descendant (so no led-to assertion in either direction). No factual claim, number, or attribution about BLIP changed; navigation/cross-reference edit only. Status stays `ai-verified`; four AI-audit fields preserved; `last_updated` 2026-06-12 → 2026-06-14 (now > `audited_on` → lint will soft-warn RE-AUDIT, advisory only per §4 staleness regime).
- [maintenance] 2026-06-22 — lineage-key normalisation (2nd-order reciprocity drain 3/4, `reciprocity-2nd-order-handoff.md`). Normalised the dangling provisional `lineage:` key `vit2020` → ViT's resolved `citation_key` `dosovitskiy2021vit` (the only non-resolving key in BLIP's `lineage:`; `devlin2019bert` + `radford2021clip` already resolve to their pages). Mirrors the CLIP drain-5 normalisation (`/auto-run` item 1, commit `150aa57`), which normalised CLIP's copy of the same provisional key and explicitly deferred BLIP + DiT to their own re-audits. Also annotated the `## Open Questions` Owner-TODO: ViT/Flamingo/LLaVA are now all `ai-verified`, so the "revisit the Lineage links" half is satisfied (BLIP↔ViT reciprocity is complete — the ViT page carries the reciprocal `[[src-blip-2022|led-to]]` since drain 1; BLIP `builds-on` BERT/ViT/CLIP, Flamingo is a `contrasts-with` contemporary, and BLIP has no asserted vault `led-to` descendant — **⚠ FALSE WHEN WRITTEN, corrected 2026-08-28**: `src-gpt-4v-2023` has carried `li2022blip` in its `lineage:` since its own ingest commit `c15eb63` (2026-06-16), **six days before** this entry, so the claim was false on the day it was made rather than going stale afterwards. The live `## Lineage` copy of this same claim was repaired by the 2026-08-21 option-C batch, which recorded the site as L242 (`wiki/log.md`); this Wiki-Log copy was not in that sweep and survived it. Original wording kept per the append-only convention—), while the comparison-page half remains owner-gated follow-up F. The `lineage:` key change touches a **protected identifier token** → non-cosmetic (editor-requeue duty, §6) — no fact/number/equation/attribution about BLIP changed; `last_updated` 2026-06-16 → 2026-06-22; status stays `ai-verified`, the five AI-audit fields preserved; drained via a full Gate 1+2+3 re-audit (see the pending-verification queue + the re-audit reports).

</details>

