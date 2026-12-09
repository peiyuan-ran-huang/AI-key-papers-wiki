---
title: "EmbeddingGemma 2: Unified and Efficient Multimodal Representations"
type: source
tags: [multimodal, embedding-space, contrastive-learning, distillation, retrieval]
created: 2026-11-25
last_updated: 2026-11-25
status: draft
sources: [schechtervera2026embeddinggemma2]
citation_key: schechtervera2026embeddinggemma2
arxiv_id: "2610.37364"
url: "https://arxiv.org/abs/2610.37364v2"
year: 2026
category: multimodal
architecture_family: transformer
paradigm: contrastive
task: multimodal-embedding
key_innovation: "Projection-only per-layer embeddings and a distillation-to-contrastive curriculum let a modular bidirectional encoder embed interleaved media in one vector space."
lineage: [gemmateam2026gemma4, gemmateam2025gemma3n, schechtervera2025embeddinggemma, xia2008listwise, zhang2017spreadout, kim2023embeddistill, kusupati2022matryoshka, izmailov2018averaging, mishra2018apprentice]
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# EmbeddingGemma 2: Unified and Efficient Multimodal Representations (2026)

## TL;DR

EmbeddingGemma 2 turns text, images, audio, video and ordered combinations of them into a single searchable vector. It adapts Gemma 4 with a shared bidirectional backbone and separately loadable media encoders, and trains with a curriculum that starts with teacher supervision and ends with contrastive learning.

## 🎓 For the newcomer

- **Intuition.** Imagine searching a collection with a question that includes a picture and a spoken clarification. The model turns the question and each candidate result into comparable lists of numbers. It reads the picture and the audio with dedicated encoders, then considers their representations together with the words before making the query vector.
- **Prerequisites.** [Embedding space](../concepts/embedding-space.md) explains what vector similarity expresses. [Self-attention](../concepts/self-attention.md) explains how tokens can incorporate context. [Contrastive learning](../concepts/contrastive-learning.md) explains how matched and mismatched examples teach the model which vectors should be close.
- **Analogy.** Think of a composite score that puts several kinds of measurements on a common scale. Here the common representation is a learned vector. Which records come out close depends on the training pairs, while clinical validity and causality need separate evidence.
- **Why it mattered.** One encoder can index interleaved media and search among them while loading only the modality encoders an application needs. The paper tests this approach across text, vision and audio and measures what is lost when resources are reduced.

## Background

Section 1 contrasts text embeddings built on transcripts or image captions with direct media encoding. Transcription and captioning introduce extra processing and can omit spatial details and nonverbal sounds. The authors position their work after CLIP, ALIGN and SigLIP, which align separate image and text encoders, and after multimodal language-model-based embedders that already support mixed inputs but often require larger models.

The source is the 28-page [arXiv v2 manuscript](https://arxiv.org/abs/2610.37364v2), dated 9 November 2026. Page 1 names Henrique Schechter Vera and Sahil Dua as equal-contribution co-first authors and identifies the EmbeddingGemma Team at Google. Appendices A–C and the contributor statements are in the admitted PDF.

## Method

### Representing interleaved inputs (§§2.1–2.2, pp. 3–5)

- The backbone is a pretrained Gemma 4 decoder adapted to bidirectional attention. It has $`n=24`$ layers, hidden width $`d_M=512`$, and a randomly initialized linear projection to $`d=768`$ after mean pooling. Section 2.1 applies $`\ell_2`$ normalization after projection to produce the final unit vector.
- Each image is encoded by a vision transformer with patch size 16, spatially pooled subject to its token budget, projected into the backbone width and bracketed by image delimiters. The audio encoder takes Mel filterbank inputs in 40 ms chunks and emits 25 soft tokens per second, which are separately projected and delimited. The vision encoder is trained in both multimodal stages. The Gemma 4 audio encoder is frozen.
- Video frames are typically sampled at 1 frame per second, with a 32-frame budget in training and evaluation. Frame sequences can include soundtrack tokens in 1-second segments and text timestamps before frame and audio segments. The default training budget is 280 vision tokens per image and 140 per video frame. The combined sequence can have up to 8192 tokens during training.
- For each layer $`l`$, the projection $`p_l`$ and RMSNorm form $`P_l`$ from the shared input $`T_{\mathrm{in}}`$. A GELU-activated gate $`G_l`$ from the current layer output $`H'_l`$ modulates $`P_l`$. Projection $`u_l`$ and RMSNorm yield a residual update added to $`H'_l`$. This retains a direct route from the input to each layer and removes the dedicated PLE lookup table. The layer projection width $`d_P`$ is 512.
- Appendix A, Table 12, gives seven task prefixes. Web/document search, question answering, fact checking and code search format queries and targets differently. Classification, clustering and semantic similarity apply the same prefix to the two sides.

### Learning an embedding space (§§2.3–2.4, pp. 5–8)

- The contrastive objective $`\mathcal{L}_C`$ (Eqs. 2–3) uses cosine similarity and includes hard negatives, other targets in the batch and within-side comparisons between queries or between positive targets. The duplicate mask excludes pairs that share a query or positive target. For ordered positives the listwise extension (Eq. 4) contrasts a positive at a given rank against lower-ranked positives and negatives. Squared-hinge penalties help calibrate positive and hard-negative similarities.
- The spread-out objective $`\mathcal{L}_S`$ uses the second moment of inner products between distinct within-batch query embeddings and separately between positive-target embeddings (Eq. 5). Distillation $`\mathcal{L}_D`$ matches the student vectors to truncated, $`\ell_2`$-normalized Gemini Embedding 2 vectors via squared distance, with equal-weight terms for query, positive target and hard negative (Eq. 6).
- The text pre-finetuning stage sees approximately 300B tokens, using mainly distillation with a small contrastive term. Multimodal pre-finetuning sees approximately 2T tokens and uses only distillation. The final multimodal finetuning stage sees approximately 600B tokens and replaces distillation with contrastive learning and embedding-shaping losses. The paper reports approximately 2.9T tokens across the three stages.
- Matryoshka Representation Learning (MRL) applies the losses to nested vector prefixes, supporting 768, 512, 256 and 128 dimensions. The final model averages the final and a substantially earlier checkpoint on the same finetuning trajectory with equal weights.
- A separate post-merge quantization-aware stage initializes and distils from the frozen floating-point checkpoint. The backbone supports int4 per-block (Q4_0) and per-channel (Q4_C). Vision uses 8-bit weights and activations, and the audio encoder retains the Gemma 4 scheme with 8-bit activations and 2-, 4- or 8-bit weights by layer cluster.

## Results

### Final checkpoint (§4, Tables 6–11)

The §4 comparisons use bfloat16 EmbeddingGemma 2 weights, single-vector baselines and benchmark-specific settings. The authors count parameters used by the tested modality combination for EmbeddingGemma 2. The paper reports 744M for the full model, 271M for text only, 439M for text and vision, and 577M for text and audio (§1). Leaderboard comparisons use selected baselines under 1B parameters for MTEB, MAEB and MIEB(lite), and under 2B for MMEB-v2. Baseline models the authors identified as having trained on more than 25% of evaluation data were excluded (§4.1).

| Benchmark and metric (Table 6) | EmbeddingGemma 2, 768 dimensions | Selected comparisons |
| --- | ---: | --- |
| MTEB(Multilingual, v2), Mean(Task) / Mean(Type) | 61.36 / 53.82 | EmbeddingGemma 1, 61.15 / 54.31 |
| MTEB(English, v2), Mean(Task) / Mean(Type) | 68.46 / 63.86 | EmbeddingGemma 1, 69.67 / 65.11 |
| MTEB(Code), Mean(Task) | 78.68 | EmbeddingGemma 1, 68.76. Qwen3 Embed 0.6B, 75.42 |
| MMEB-v2, Mean(Task) | 59.01 | Jina Embed v5 Omni Nano, 43.61. InterestFM UIR CAFe, 49.33 |
| MMEB-v2, Image / Video / VisDoc | 57.28 / 50.67 / 67.84 | Jina Embed v5 Omni Nano, 31.56 / 30.73 / 71.34 |
| MIEB(lite), Mean(Task) / Mean(Type) | 60.17 / 65.67 | SigLIP SoViT 400M, 52.28 / 53.50 |
| MAEB, Mean(Task) / Mean(Type) | 49.87 / 48.65 | Jina Embed v5 Omni Nano, 50.14 / 55.31 |
| MSEB(Retrieval), Mean(Task) | 69.54 | EmbeddingGemma 1 with ASR, 50.95 |

The effect of reducing embedding width differs across benchmarks. From 768 to 256 to 128 dimensions, MTEB(Code) Mean(Task) is 78.7, 76.2 and 71.4 (Table 7), while MMEB-v2 Mean(Task) is 59.0, 56.2 and 45.6 (Table 8). In Table 11, native-audio EmbeddingGemma 2 records 69.54 overall MRR@10 at 768 dimensions and 66.76 at 256. EmbeddingGemma 2 with speech transcription (ASR) records 57.59 at 768, and the native-audio Gemini Embedding 2 teacher records 73.99 at 3072.

Appendix B provides MTEB multilingual and English leaderboard results, including all tested output widths (Tables 13–14). Appendix C gives task-level results (Tables 15–19), with separate in-language and cross-language columns for the speech retrieval evaluation.

### Intermediate-checkpoint ablations (§3, Tables 2–5)

| Comparison | MMEB-v2 overall |
| --- | --- |
| Projection-only PLE vs. PLE with lookup (Table 2) | 55.46 vs. 55.07 |
| Contrastive finetuning recipe vs. extra distillation vs. initial multimodal pre-finetuning (Table 3) | 55.46 vs. 52.28 vs. 52.27 |
| Trainable vs. frozen vision encoder during multimodal pre-finetuning (Table 4) | 52.27 vs. 48.18 |

The two regimes in Table 5 use different intermediate recipes. In the inference-time experiment, holding training at 280 tokens per image and 140 per video frame, raising the evaluation budget from 70 to 140, 280 and 560 yields overall scores of 50.07, 55.37, 56.15 and 57.02. Between 280 and 560 tokens, VisDoc NDCG@5 rises from 63.38 to 67.62 while video Hit@1 falls from 48.51 to 46.52. In the training-time experiment evaluated at 70 tokens, training at 70 rather than 140 video tokens per frame yields video Hit@1 of 46.60 vs. 45.79 but overall scores of 49.62 vs. 49.76. At the 140-token evaluation budget the 140-token training variant scores higher overall, 55.46 vs. 54.66.

### Quantized deployment (§2.4, Table 1)

| EmbeddingGemma 2 precision | MTEB(English, v2) Mean(Task) | MTEB(Code) Mean(Task) | MIEB(lite) Mean(Type) | MSEB(Retrieval) overall |
| --- | ---: | ---: | ---: | ---: |
| bfloat16 | 68.46 | 78.68 | 65.67 | 69.54 |
| int4 Q4_0 | 68.48 | 76.85 | 61.95 | 64.99 |
| int4 Q4_C | 68.49 | 76.70 | 62.26 | 63.92 |

The MIEB(lite) and MSEB(Retrieval) evaluations used different harnesses for floating-point and quantized runs. The reported Q4_C peak inference memory on a Google Pixel 11 Pro, including runtime compilation overhead, is 191 MB for text alone, 447 MB for text and vision, and 567 MB for the full model.

## Figures

[figure-extract-deferred] The two figure descriptions paraphrase the printed captions. The aggregation detail for Figure 2 is from the printed footnote beneath its caption. Raster extraction is deferred.

- **Figure 1 (p. 2).** Text, images, video, audio and combinations of them map into one semantically aligned vector space.
- **Figure 2 (p. 3).** The authors show quality against model size across code, image, video, visual document and audio benchmarks. The figure uses Mean(Task) for MTEB(Code), MAEB and MMEB-v2, and Mean(Type) for MIEB(lite).

Source — Schechter Vera, Dua et al. (2026), *EmbeddingGemma 2: Unified and Efficient Multimodal Representations*, arXiv v2, Figures 1–2.

## Key innovation

The same projected input sequence feeds the shared transformer and supplies per-layer inputs, so media can use the PLE path without a second token lookup table. Training first uses the larger teacher to align the modalities and then switches to an objective that shapes the smaller model's own vector geometry. The paper tests the lookup-table removal and the change in training objective separately with intermediate models (§§3.1–3.2).

## Lineage

**Builds on**

- gemmateam2026gemma4 (builds-on) — The authors adapt the Gemma 4 backbone to bidirectional attention and further train the initialized vision encoder (§§1, 2.4, [13]). They reuse the frozen audio encoder unchanged. [Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770)
- gemmateam2025gemma3n (builds-on) — Projection-only PLE simplifies the per-layer input mechanism introduced in Gemma 3n (§§2.1, 3.1, [15]). [Gemma 3n](https://deepmind.google/models/gemma/gemma-3n/)
- schechtervera2025embeddinggemma (builds-on) — The paper explicitly extends its predecessor to native multimodal inputs and adapts its text pre-finetuning, hard-negative distillation and second-moment regularization recipe (§§2.3–2.4, 6, [23]). [EmbeddingGemma](https://arxiv.org/abs/2509.20354)
- xia2008listwise (builds-on) — The paper extends its contrastive loss to ordered positives using the Plackett–Luce formulation associated with Xia et al. (§2.3, Eq. 4, [21]). [ICML proceedings](https://icml.cc/Conferences/2008/papers/167.pdf)
- zhang2017spreadout (builds-on) — Its embedding spread-out objective adapts the global orthogonal regularizer to the query and positive-target batches, retaining the second moment (§2.3, Eq. 5, [22–23]). [Learning Spread-out Local Feature Descriptors](https://arxiv.org/abs/1708.06320)
- kim2023embeddistill (builds-on) — Its distillation loss adapts embedding matching from EmbedDistill and uses truncated teacher outputs in place of a learned dimensionality-alignment projection (§2.3, Eq. 6, [30]). [EmbedDistill](https://arxiv.org/abs/2301.12005)
- kusupati2022matryoshka (builds-on) — The paper applies MRL to the contrastive, spread-out and distillation losses to train nested output widths (§2.3, [33]). [Matryoshka Representation Learning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c32319f4868da7613d78af9993100e42-Abstract-Conference.html)
- izmailov2018averaging (builds-on) — The authors cite single-trajectory weight averaging for their merge and implement it with two checkpoints from one run (§2.4, [41]). [Averaging Weights Leads to Wider Optima and Better Generalization](https://arxiv.org/abs/1803.05407)
- mishra2018apprentice (builds-on) — The post-merge training stage adapts initialization and distillation from a floating-point teacher for a quantized student (§2.4, [44]). [Apprentice, ICLR 2018](https://openreview.net/pdf?id=B1ae1lZRb)

**Led to.** The paper proposes extensions in §5. This draft records those as open questions.

## Connections

- [src-clip-2021](src-clip-2021.md) (compares-to) — CLIP supplies a shared image–text space with modality-specific encoders. Section 1 places it among predecessors that motivate the interleaved-input setting.
- [src-mteb-2022](src-mteb-2022.md) (evaluated-with) — MTEB evaluates text embeddings across task types. This paper reports multilingual v2, English v2 and code results and preserves the distinction between task and type aggregation.
- [embedding-space](../concepts/embedding-space.md) (explained-by) — The model learns one output space for cross-modal comparison and applies a separate objective to encourage spread across that space.
- [src-transformer-2017](src-transformer-2017.md) (architecture-context) — Section 2.1 cites the Transformer family in describing the shared bidirectional backbone.
- **Teacher.** Gemini Embedding 2 supplies the target vectors during pre-finetuning and is also a comparator in Table 11 (§§2.3–2.4, [8]). [Gemini Embedding 2](https://arxiv.org/abs/2605.27295)

## Common confusions

- **Cross-modal vs. mixed-modal.** Cross-modal retrieval can compare an audio-only query with a text-only passage. Mixed-modal input can combine media and text within a single query before it is pooled.
- **Encoder loading vs. token budget vs. vector width.** Loading fewer encoders changes which modalities are available. The vision token budget changes how much visual information enters the transformer. MRL changes the output vector width used in storage or comparisons.
- **Distillation vs. final training.** The teacher shapes pre-finetuning. The final multimodal finetuning uses the student's own contrastive and regularization objectives.
- **Task scores vs. bias assessment.** Section 4.4 reports speaker-gender clustering at 0.40 on VoxPopuliGenderClustering and a linear-probe score of 66.40 on IEMOCAPGender. They measure different evaluations. Demographic neutrality requires separate evidence.

## Glossary terms

- **Soft token** — a continuous vector produced by a media encoder that enters the shared transformer alongside text-token vectors.
- **Per-layer embeddings (PLE)** — layer-specific residual inputs computed from the initial token sequence.
- **Matryoshka Representation Learning (MRL)** — training with nested prefixes of a common vector so shorter output widths remain useful.
- **Same-tower negative** — a within-side comparison, query–query or positive target–positive target, included in the contrastive denominator.
- **MRR@10** — mean reciprocal rank when only the first ten retrieval positions count.

## Quotes

> “we completely replace distillation with contrastive loss.” — §2.4, Multimodal Finetuning, p. 8.

> “Evaluation uses a single budget for all tasks.” — Table 5 caption, p. 10.

## Open Questions

- How well does the model index longer media, where truncating frames and sampling across the whole clip preserve different information? Section 5 proposes content-aware context extension.
- Would further training the audio encoder deliver gains analogous to the vision-encoder ablation? Section 3.3 raises the possibility but does not present a matching audio ablation.
- How would a benchmark of interleaved all-to-all retrieval measure quality for mixed inputs beyond the tasks in §4? Section 5 identifies new evaluation frameworks as an open need.

