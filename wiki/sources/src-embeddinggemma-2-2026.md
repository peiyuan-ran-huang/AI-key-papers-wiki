---
title: "EmbeddingGemma 2: Unified and Efficient Multimodal Representations"
type: source
tags: [multimodal, embedding-space, contrastive-learning, distillation, retrieval]
created: 2026-11-25
last_updated: 2026-12-11
status: cross-verified
sources: [schechtervera2026embeddinggemma2]
citation_key: schechtervera2026embeddinggemma2
arxiv_id: "2610.37364"
url: "https://arxiv.org/abs/2610.37364v2"
year: 2026
category: multimodal
architecture_family: transformer
paradigm: contrastive  # the final finetuning stage is contrastive; about 2.3T of the ~2.9T training tokens are in the two distillation-dominated pre-finetuning stages
task: multimodal-embedding
key_innovation: "Simplified per-layer embeddings that drop the separate lookup table, and a multi-stage curriculum that moves from text to all modalities and from teacher embedding matching to contrastive training, in one bidirectional backbone that maps interleaved inputs from separately loadable media encoders to one vector space."
lineage: [schechtervera2025embeddinggemma]
audit_scope: facts-and-teaching
audited_on: 2026-12-10
audited_by: paper-audit-v0.23.0; claude-code (claude-opus-5-5)
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under the _meta/agent-runtime.md writer-family route (mixed authorship: Codex ingest bdc04937 + Claude FIX-1 to FIX-4): codex(gpt-6.2-sol) + claude(claude-opus-5-5)
cross_model_verified_on: 2026-12-10
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# EmbeddingGemma 2: Unified and Efficient Multimodal Representations (2026)

## TL;DR

EmbeddingGemma 2 turns text, images, audio, video and ordered combinations of them into a single searchable vector. It adapts Gemma 4 with a shared bidirectional backbone and separately loadable media encoders, and trains with a curriculum that starts with teacher supervision and ends with contrastive learning.

## 🎓 For the newcomer

- **Intuition.** Imagine searching a collection with a question that includes a picture and a spoken clarification. The model turns the question and each candidate result into comparable lists of numbers. It reads the picture and the audio with dedicated encoders, then considers their representations together with the words before making the query vector.
- **Prerequisites.** [Embedding space](../concepts/embedding-space.md) explains what vector similarity expresses. [Self-attention](../concepts/self-attention.md) explains how tokens can incorporate context. [Contrastive learning](../concepts/contrastive-learning.md) explains how matched and mismatched examples teach the model which vectors should be close.
- **Analogy.** Think of a composite score that puts several kinds of measurements on a common scale. Here the common representation is a learned vector. Which records come out close depends on the training pairs, while clinical validity and causality need separate evidence.
- **Why it mattered.** One encoder can index interleaved media and search among them while loading only the modality encoders an application needs. The paper tests this approach across text, vision and audio and measures what is lost when resources are reduced.

## Background

Section 1 contrasts text embeddings built on transcripts or image captions with direct media encoding. In the authors' words, speech recognition and image captioners "both add computational cost and fail to capture signals like fine-grained visual details and non-verbal or environmental sounds". The authors position their work after CLIP, ALIGN and SigLIP (the paper's reference [3] for SigLIP is SigLIP 2), which align separate image and text encoders, and after multimodal language-model-based embedders that already support mixed inputs but often require larger models.

The source is the 28-page [arXiv v2 manuscript](https://arxiv.org/abs/2610.37364v2), dated 9 November 2026. Page 1 names Henrique Schechter Vera and Sahil Dua as equal-contribution co-first authors and identifies the EmbeddingGemma Team at Google. Appendices A–C and the contributor statements are in the admitted PDF.

## Method

### Representing interleaved inputs (§§2.1–2.2, pp. 3–5)

- The backbone is adapted from a pretrained Gemma 4 decoder-only model by switching its causal attention mask, which lets each token see only itself and earlier tokens, to bidirectional attention, so every token sees the whole input (§2.4). The paper omits a separate adaptation stage for this switch. The backbone has $`n=24`$ layers, model dimension $`d_M=512`$, and a randomly initialized linear projection to $`d=768`$ after mean pooling. Section 2.1 applies $`\ell_2`$ normalization after projection to produce the final unit vector.
- Each image is encoded by a vision transformer with patch size 16, spatially pooled subject to its token budget, projected into the backbone's model dimension and bracketed by image delimiters. The audio encoder takes Mel filterbank inputs in 40 ms chunks and emits 25 soft tokens per second, which are separately projected and delimited. The vision encoder is trained in both multimodal stages. The Gemma 4 audio encoder is frozen.
- Video frames are typically sampled at 1 frame per second, with a 32-frame budget in training and evaluation. Frame sequences can include soundtrack tokens in 1-second segments and text timestamps before frame and audio segments. The default training budget is 280 vision tokens per image and 140 per video frame. The combined sequence can have up to 8192 tokens during training.
- For each layer $`l`$, the projection $`p_l`$ and RMSNorm form $`P_l`$ from the shared input $`T_{\mathrm{in}}`$. A GELU-activated gate $`G_l`$ from the current layer output $`H'_l`$ modulates $`P_l`$. Projection $`u_l`$ and RMSNorm yield a residual update added to $`H'_l`$. This retains a direct route from the input to each layer and removes the dedicated PLE lookup table. The per-layer projection dimension $`d_P`$ is 512.
- Appendix A, Table 12, gives seven task prefixes. Web/document search, question answering, fact checking and code search format queries and targets differently. Classification, clustering and semantic similarity apply the same prefix to the two sides.

### Learning an embedding space (§§2.3–2.4, pp. 5–8)

- The contrastive objective $`\mathcal{L}_C`$ (Eqs. 2–3) uses cosine similarity and includes hard negatives, other targets in the batch and within-side comparisons between queries or between positive targets. The duplicate mask excludes pairs that share a query or positive target. For ordered positives the listwise extension (Eq. 4) contrasts a positive at a given rank against lower-ranked positives and negatives. Small squared-hinge penalties on positive and hard-negative similarities are added "to calibrate the absolute score distribution for threshold-based tasks".
- The spread-out objective $`\mathcal{L}_S`$ keeps only the "second moment" term of the global orthogonal regularizer, which the authors find "also sufficiently pushes the 'mean' term towards its target value". It is computed on inner products between distinct within-batch query embeddings and separately between positive-target embeddings (Eq. 5). Distillation $`\mathcal{L}_D`$ matches the student vectors to truncated, $`\ell_2`$-normalized Gemini Embedding 2 vectors via squared distance, with equal-weight terms for query, positive target and hard negative (Eq. 6). The paper sets this embedding matching "in contrast to previous distillation research which has relied only on the teacher's query-document relevance scores as a signal [31, 32]".
- Pre-finetuning here means the large-scale training stages on query–target pairs that come before the final finetuning stage, which shifts "towards higher-quality, task-specific datasets" (§2.4); the first stage starts from the pretrained Gemma 4 weights. The text pre-finetuning stage sees approximately 300B tokens and "almost exclusively" uses distillation loss, "with only an additional contrastive loss using a small weight". Multimodal pre-finetuning sees approximately 2T tokens and uses only distillation. The final multimodal finetuning stage sees approximately 600B tokens and replaces distillation with contrastive learning and embedding-shaping losses. The paper reports approximately 2.9T tokens across the three stages.
- Matryoshka Representation Learning (MRL) applies the losses to nested vector prefixes, supporting 768, 512, 256 and 128 dimensions. The final model averages the final and a substantially earlier checkpoint on the same finetuning trajectory with equal weights.
- A separate post-merge quantization-aware stage initializes and distils from the frozen floating-point checkpoint. The backbone supports int4 per-block (Q4_0) and per-channel (Q4_C). Vision uses 8-bit weights and activations, and the audio encoder retains the Gemma 4 scheme with 8-bit activations and 2-, 4- or 8-bit weights by layer cluster.

## Results

### Final checkpoint (§4, Tables 6–11)

The §4 comparisons use bfloat16 EmbeddingGemma 2 weights, single-vector baselines and benchmark-specific settings. The authors count parameters used by the tested modality combination for EmbeddingGemma 2. The paper reports 744M for the full model, 271M for text only, 439M for text and vision, and 577M for text and audio (§1). The baselines are "the top-ranked models on each benchmark", under 1B parameters for MTEB, MAEB and MIEB(lite) and under 2B for MMEB-v2. Their scores come from public leaderboards, except jina-embeddings-v5-omni-nano on MMEB-v2, which the authors evaluated with its official implementation. Baseline models the authors identified as having trained on more than 25% of evaluation data were excluded (§4.1).

| Benchmark and metric (Table 6) | EmbeddingGemma 2, 768 dimensions | Selected comparisons |
| --- | ---: | --- |
| MTEB(Multilingual, v2), Mean(Task) / Mean(Type) | 61.36 / 53.82 | EmbeddingGemma 1, 61.15 / 54.31. Jina Embed v5 Omni Nano, 65.52 / 57.66. Qwen3 Embed 0.6B, 64.34 / 56.01 |
| MTEB(English, v2), Mean(Task) / Mean(Type) | 68.46 / 63.86 | EmbeddingGemma 1, 69.67 / 65.11. Jina Embed v5 Omni Nano, 71.11 / 65.22. Qwen3 Embed 0.6B, 70.47 / 64.72 |
| MTEB(Code), Mean(Task) | 78.68 | EmbeddingGemma 1, 68.76. Qwen3 Embed 0.6B, 75.42 |
| MMEB-v2, Mean(Task) | 59.01 | Jina Embed v5 Omni Nano, 43.61. InterestFM UIR CAFe, 49.33 |
| MMEB-v2, Image / Video / VisDoc | 57.28 / 50.67 / 67.84 | Jina Embed v5 Omni Nano, 31.56 / 30.73 / 71.34 |
| MIEB(lite), Mean(Task) / Mean(Type) | 60.17 / 65.67 | SigLIP SoViT 400M, 52.28 / 53.50 |
| MAEB, Mean(Task) / Mean(Type) | 49.87 / 48.65 | Jina Embed v5 Omni Nano, 50.14 / 55.31 |
| MSEB(Retrieval), Mean(Task) | 69.54 | EmbeddingGemma 1 with ASR, 50.95 |

On both MTEB text rows, Jina Embed v5 Omni Nano and Qwen3 Embed 0.6B score above EmbeddingGemma 2 on Mean(Task) and Mean(Type). Section 4.2 says the model "improves over its predecessor on multilingual text (driven by gains in bitext mining and classification). On English, the model sees a modest regression. Only two smaller models surpass it on multilingual text, and one on English, but they are all trained as specialist text models (Appendix B)." Appendix B lists EmbeddingGemma 2 at 271M parameters: the two smaller models ahead of it on multilingual text are harrier-oss-v1-270m (268M) and jina-embed-v5-text-nano (212M) (Table 13), and the one on English is jina-embed-v5-text-nano (Table 14). Neither model in the Table 6 comparison is smaller: Jina Embed v5 Omni Nano is listed at 986M and Qwen3 Embed 0.6B at 596M.

The effect of reducing the embedding dimension differs across benchmarks. From 768 to 256 to 128 dimensions, MTEB(Code) Mean(Task) is 78.7, 76.2 and 71.4 (Table 7), while MMEB-v2 Mean(Task) is 59.0, 56.2 and 45.6 (Table 8). In Table 11, native-audio EmbeddingGemma 2 records 69.54 overall MRR@10 at 768 dimensions and 66.76 at 256. EmbeddingGemma 2 with speech transcription (ASR) records 57.59 at 768, and the native-audio Gemini Embedding 2 teacher records 73.99 at 3072.

Appendix B provides MTEB multilingual and English leaderboard results, including all tested embedding dimensions (Tables 13–14). Appendix C gives task-level results (Tables 15–19), with separate in-language and cross-language columns for the speech retrieval evaluation.

### Intermediate-recipe ablations (§3, Tables 2–5)

Section 3 states: "Baseline and ablation models use an intermediate recipe and so numbers are not representative of the final model."

| Comparison | MMEB-v2 overall |
| --- | --- |
| Projection-only PLE vs. PLE with lookup (Table 2) | 55.46 vs. 55.07 |
| Contrastive finetuning recipe vs. extra distillation vs. initial multimodal pre-finetuning (Table 3) | 55.46 vs. 52.28 vs. 52.27 |
| Trainable vs. frozen vision encoder during multimodal pre-finetuning (Table 4) | 52.27 vs. 48.18 |

The two regimes in Table 5 use different intermediate recipes. In the inference-time experiment, holding training at 280 tokens per image and 140 per video frame, raising the evaluation budget from 70 to 140, 280 and 560 yields overall scores of 50.07, 55.37, 56.15 and 57.02. Between 280 and 560 tokens, VisDoc NDCG@5 rises from 63.38 to 67.62 while video Hit@1 falls from 48.51 to 46.52. In the training-time experiment evaluated at 70 tokens, training at 70 rather than 140 video tokens per frame yields video Hit@1 of 46.60 vs. 45.79 but overall scores of 49.62 vs. 49.76. At the 140-token evaluation budget the 140-token training variant scores higher overall, 55.46 vs. 54.66.

### Quantized deployment (§2.4, Table 1)

| EmbeddingGemma 2 precision | MTEB(Multilingual, v2) Mean(Task) | MTEB(English, v2) Mean(Task) | MTEB(Code) Mean(Task) | MIEB(lite) Mean(Task) | MIEB(lite) Mean(Type) | MSEB(Retrieval) overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bfloat16 | 61.36 | 68.46 | 78.68 | 60.17 | 65.67 | 69.54 |
| int4 Q4_0 | 60.96 | 68.48 | 76.85 | 56.59 | 61.95 | 64.99 |
| int4 Q4_C | 60.84 | 68.49 | 76.70 | 56.71 | 62.26 | 63.92 |

The paper says the separate QAT stage "narrows the gap in quality between the float and quantized checkpoints for some evaluations, notably MTEB(English, v2)"; English is the one column here where both int4 checkpoints score above bfloat16.

The MIEB(lite) and MSEB(Retrieval) evaluations used different harnesses for floating-point and quantized runs. The reported Q4_C peak inference memory on a Google Pixel 11 Pro, including runtime compilation overhead, is 191 MB for text alone, 447 MB for text and vision, and 567 MB for the full model.

## Figures

[figure-extract-deferred] The two figure descriptions paraphrase the printed captions. The aggregation detail for Figure 2 is from the printed footnote beneath its caption. Raster extraction is deferred.

- **Figure 1 (p. 2).** Text, images, video, audio and combinations of them map into one semantically aligned vector space. Source: Schechter Vera, Dua et al. (2026), *EmbeddingGemma 2: Unified and Efficient Multimodal Representations*, Fig 1.
- **Figure 2 (p. 3).** The authors show quality against model size across code, image, video, visual document and audio benchmarks. The figure uses Mean(Task) for MTEB(Code), MAEB and MMEB-v2, and Mean(Type) for MIEB(lite). Source: Schechter Vera, Dua et al. (2026), *EmbeddingGemma 2: Unified and Efficient Multimodal Representations*, Fig 2.

## Key innovation

The same projected input sequence feeds the shared transformer and supplies per-layer inputs, so media can use the PLE path without a second token lookup table. Training first uses the larger teacher to align the modalities and then switches to an objective that shapes the smaller model's own vector geometry. The paper tests the lookup-table removal (§3.1) and the switch from continued distillation to the whole finetuning recipe (§3.2) separately with intermediate models. In §3.2 the distillation arm runs "for an approximately compute-equivalent duration (the same number of steps, but with larger batch sizes on distillation)".

## Lineage

**Builds on: `schechtervera2025embeddinggemma` (EmbeddingGemma 1), by the owner's ruling.** Section 6 says: "EmbeddingGemma 2 builds on its predecessor with a smaller, stronger backbone and native multimodal capabilities." The paper takes several recipe elements from EmbeddingGemma 1 [23]: "We begin with a pre-finetuning stage like the one in Schechter Vera et al. [23]", "The text tasks in this stage and the next include those described in the finetuning stage of Schechter Vera et al. [23]", "Following EmbeddingGemma 1 [23], we use only the 'second moment' term", "As in Schechter Vera et al. [23], we apply embedding matching not only to queries and targets but also to hard negative targets" and "As in Schechter Vera et al. [23], we transition to smaller learning rates and batch sizes" (§§2.3–2.4). It also departs from it: "We forego the hardness weighting mechanism from our previous model", "instead of applying QAT directly in the finetuning stage as in Schechter Vera et al. [23], we introduce a separate post-merging tail-patch stage", and "Rather than running multiple finetuning jobs, either with different data mixture rates [23] or with different hyperparameters [40], we merge checkpoints along a single finetuning trajectory" (§§2.3–2.4). Its backbone and encoders come from Gemma 4, not from EmbeddingGemma 1. The warrant is the Section 6 sentence. The owner ruled on 2026-12-10 [translated from Chinese: "emit a key (Recommended)"] that it emits a key for EmbeddingGemma 1; the ground recorded with the ruling is that the sentence names an origin with a stated delta, as in the 2026-11-05 MIRA ruling (the p156 "MIRA extends earlier work" sentence, which emitted `zakka2024almanaccopilot`; `_meta/decisions/0024` § Applied case, 2026-12-11). The ruling decides this sentence only. The work is reference [23], Schechter Vera et al., "EmbeddingGemma: Powerful and Lightweight Text Representations", 2025 (arXiv 2509.20354). schechtervera2025embeddinggemma · [EmbeddingGemma](https://arxiv.org/abs/2509.20354)

**Gemma 4: no key.** The paper says "The model builds on the architecture and weights from the capable Gemma 4 model family [13]" (§1, p. 2) and "EmbeddingGemma 2 builds directly on Gemma 4's extensive world knowledge and capabilities" (§2.4, p. 7). Gemma 4 also supplies parts of the model: "The backbone is adapted from a pretrained Gemma 4 decoder-only model", "The vision encoder is initialized with the smaller Gemma 4 vision encoder and further trained in the two multimodal stages", and "The audio encoder is bit-identical to that in the Gemma 4 E2B and E4B models [13] and kept frozen during training" (§2.4, p. 7). Further sentences: "As in Gemma 4, the vision encoder is a vision transformer [ViT, 17] with a patch size of 16" (§2.1), "For the modality encoders, we follow the quantization schemes used in Gemma 4" and "the audio encoder is taken directly from Gemma 4" (§2.4, p. 8). The paper also states its changes to Gemma 4: the backbone is adapted by "switching the causal attention mask to bidirectional attention to enable fully contextual token representations", and "We also remove the PLE-specific token lookup table (detailed in Section 3.1)" (§2.4, p. 7); §3.1 says "Gemma 3n and Gemma 4 incorporate Per-Layer Embeddings (PLE)" with "an additional dedicated PLE lookup table", and "We utilize only the projection" (p. 9). The owner ruled on 2026-12-10 [translated from Chinese: "constituent, no key (Recommended)"] that the §1 sentence "The model builds on the architecture and weights from the capable Gemma 4 model family [13]" emits no key: Gemma 4 is a constituent, consistent with the 2026-12-09 Gemma 3 / MedGemma ruling (`_meta/decisions/0024` § Applied case, 2026-12-11). The ruling decides that sentence only. The owner ruled on 2026-12-11, by a separate answer [translated from Chinese: "constituent only, no Gemma 4 key"], that the §2.4 sentence "EmbeddingGemma 2 builds directly on Gemma 4's extensive world knowledge and capabilities" also emits no key (`_meta/decisions/0024` § Applied case, 2026-12-11 (second)). [Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770)

**Works the paper uses (no lineage key).** Each work below supplies a mechanism or a procedure that the paper's model or training contains, in the paper's own words. For five of them the paper's wording also points to an origin: Gemma 3n, Zhang et al. and Kim et al. are named as where the idea was introduced or what a loss is based on, each with the paper's own change; Xia et al. comes with "as in", and MRL with "We adapt ... with", whose object is the paper's own losses. Under `_meta/decisions/0024` the constituent question (Q1) is asked first and presence wins over origin, so none is a `lineage:` key (`_meta/constitution/lineage-emission.md`). Kim et al. is the closest case: the paper's loss contains Kim's embedding matching, while "Unlike Kim et al. ... we instead" is origin wording.

- gemmateam2025gemma3n (uses) — the paper's transformer "harnesses per-layer embeddings (PLE), as introduced in Gemma 3n [15]"; the paper keeps the projection and omits PLE's "large, separate token lookup table" (§§2.1, 3.1). [Gemma 3n](https://deepmind.google/models/gemma/gemma-3n/)
- xia2008listwise (uses) — the paper trains "on the full ranked lists using a listwise loss that extends $`\mathcal{L}_C`$ based on the Plackett–Luce model, as in Xia et al. [21]" (§2.3, Eq. 4). [Listwise approach to learning to rank: theory and algorithm, ICML 2008](https://doi.org/10.1145/1390156.1390306)
- zhang2017spreadout (uses) — "The second loss is based on the global orthogonal regularizer (GOR) introduced in Zhang et al. [22]"; following EmbeddingGemma 1, the paper uses only its "second moment" term (§2.3, Eq. 5). [Learning Spread-out Local Feature Descriptors](https://arxiv.org/abs/1708.06320)
- kim2023embeddistill (uses) — "The final is an embedding matching loss based on Kim et al. [30]"; "Unlike Kim et al. [30], which applies a projection layer to distill from a model with different dimensionality", the paper truncates the teacher embeddings (§2.3, Eq. 6). [EmbedDistill](https://arxiv.org/abs/2301.12005)
- kusupati2022matryoshka (uses) — "We adapt the contrastive, spread-out, and distillation losses with Matryoshka Representation Learning (MRL) [33]" (§2.3). [Matryoshka Representation Learning](https://proceedings.neurips.cc/paper_files/paper/2022/file/c32319f4868da7613d78af9993100e42-Paper-Conference.pdf)
- izmailov2018averaging (uses) — the paper merges "checkpoints along a single finetuning trajectory [41]", averaging the final checkpoint with a significantly earlier one from the same run (§2.4). [Averaging Weights Leads to Wider Optima and Better Generalization](https://arxiv.org/abs/1803.05407)
- Mishra and Marr, reference [44] — the paper cites them for its post-merging stage, "in which we distill (and initialize) our QAT checkpoint from the frozen float checkpoint [44]" (§2.4). The paper's reference gives the title "Apprentice: Using knowledge distillation techniques to improve low-precision network accuracy" and [arXiv 1711.05852](https://arxiv.org/abs/1711.05852).
- "The backbone follows a transformer architecture [14] with bidirectional attention" (§2.1) names a class of architecture, not one work, so it carries no key (`_meta/decisions/0020`).
- The audio encoder, taken from Gemma 4, "consists of two downsampling convolution layers followed by twelve conformer layers [18], based on the Universal Speech Model (USM) architecture [19]" (§2.1). That derivation is Gemma 4's, and the paper uses the encoder as it is, so it carries no key.

**Led to.** Section 5 lists further directions: extending context length (for example by content-aware methods), encoder-free architectures, end-to-end RAG training, evaluation frameworks for new use cases, and adapting the model "into (or may even excel zero-shot as) a general decision model", model router, reward model, reranker, speech-to-text model, late-interaction retriever "and much more". Open Questions takes up two of them.

## Connections

- [src-clip-2021](src-clip-2021.md) (compares-to) — CLIP supplies a shared image–text space with modality-specific encoders. Section 1 places it among predecessors that motivate the interleaved-input setting.
- [vision-language-model-designs](../comparisons/vision-language-model-designs.md) (contrasts-with) — Section 1 contrasts models with a separate modality tower, such as CLIP, ALIGN and SigLIP, with embedders adapted from multimodal language models that accept interleaved input. The comparison page covers the dual-encoder (CLIP), jointly-trained unified mixture (BLIP) and frozen-LLM bridge (Flamingo, LLaVA) designs, not embedding models built from multimodal language models.
- [src-mteb-2022](src-mteb-2022.md) (evaluated-with) — MTEB evaluates text embeddings across task types. This paper reports multilingual v2, English v2 and code results and preserves the distinction between task and type aggregation. Its Table 6 cites those suites to MMTEB [55] (2025), which §4 cites together with the 2022 MTEB paper [56] as "[MTEB, 55, 56]"; the linked 2022 page does not describe MMTEB.
- [embedding-space](../concepts/embedding-space.md) (explained-by) — The model learns one output space for cross-modal comparison and applies a separate objective to encourage spread across that space.
- [src-transformer-2017](src-transformer-2017.md) (architecture-context) — Section 2.1 cites the Transformer family in describing the shared bidirectional backbone.
- **Teacher.** Gemini Embedding 2 supplies the target vectors during pre-finetuning and is also a comparator in Table 11 (§§2.3–2.4, [8]). [Gemini Embedding 2](https://arxiv.org/abs/2605.27295)
- **Predecessor.** EmbeddingGemma 1 (Schechter Vera et al., 2025, reference [23]) is this page's one `lineage:` key, `schechtervera2025embeddinggemma`, by the owner's ruling on the Section 6 sentence (see `## Lineage`). It is also a comparator in the results above. [EmbeddingGemma](https://arxiv.org/abs/2509.20354)

## Common confusions

- **Cross-modal vs. mixed-modal.** Cross-modal retrieval can compare an audio-only query with a text-only passage. Mixed-modal input can combine media and text within a single query before it is pooled.
- **Encoder loading vs. token budget vs. embedding dimension.** Loading fewer encoders changes which modalities are available. The vision token budget changes how much visual information enters the transformer. MRL training makes shorter prefixes of the output vector usable (768, 512, 256 or 128 dimensions); the dimension is then chosen at use time by truncating the vector.
- **Distillation vs. contrastive finetuning.** Distillation from the teacher drives both pre-finetuning stages. Multimodal finetuning "completely replace[s] distillation with contrastive loss" and adds the spread-out regularizer and MRL losses. The separate post-merge quantization-aware stage for the int4 checkpoints distils again, from the frozen floating-point model.
- **Embedding matching vs. score distillation.** This paper's distillation pulls the student's vectors toward the teacher's vectors (Eq. 6); the paper contrasts it with distillation that "relied only on the teacher's query-document relevance scores as a signal", citing NV-Retriever [31] and ColBERTv2 [32]. The paper does not cite BGE-M3; as a vault cross-reference, [src-bge-m3-2024](src-bge-m3-2024.md) (contrasts-with) works on scores instead: its self-knowledge distillation pulls each of its three retrieval scores toward their combined score, which acts as the teacher.
- **Zero-shot clustering vs. linear probe.** Zero-shot clustering uses the embeddings as they are, with no labelled training ([zero-shot](../concepts/zero-shot.md)); a linear probe trains a linear classifier on labelled examples on top of the embeddings. The two scores below come from different datasets and task types. Section 4.4 reports that the model "struggles tremendously at clustering speakers by gender (VoxPopuliGenderClustering: 0.40), but recovers quickly when doing the same task with a linear probe (IEMOCAPGender: 66.40)". The paper says the model "sometimes struggles at zero-shot tasks with a paralinguistic focus", and that this "indicates the model's speech representations are dominated by semantics, desirably avoiding biases such as speaker demographic while retaining paralinguistic and acoustic attributes for extraction when needed"; that reading is theirs, drawn from these two tasks.
- **Decoder vs. bidirectional encoder.** The backbone starts from a pretrained Gemma 4 decoder-only model, whose causal mask lets each token attend only to itself and earlier tokens. EmbeddingGemma 2 switches the mask to bidirectional attention so that every token can attend to the whole input. [self-attention](../concepts/self-attention.md) explains masked and bidirectional self-attention, and [src-bert-2018](src-bert-2018.md) is a bidirectional encoder.

## Glossary terms

- **Soft token** — a continuous vector produced by a media encoder that enters the shared transformer alongside text-token vectors.
- **Per-layer embeddings (PLE)** — layer-specific residual inputs projected from the input token embeddings $`T_{\mathrm{in}}`$ (media soft tokens included) and gated by the layer's own output; Gemma 3n and Gemma 4 also add a dedicated PLE lookup table, which EmbeddingGemma 2 omits.
- **Matryoshka Representation Learning (MRL)** — training with nested prefixes of a common vector so shorter embedding dimensions remain useful.
- **Pre-finetuning** — the paper's name for its two large-scale training stages before the final finetuning stage. The first starts from the pretrained Gemma 4 weights and the second continues from it.
- **Same-tower negative** — a within-side comparison, query–query or positive target–positive target, included in the contrastive denominator.
- **MRR@10** — mean reciprocal rank when only the first ten retrieval positions count.

## Quotes

> “we completely replace distillation with contrastive loss.” — §2.4, Multimodal Finetuning, p. 8.

> “Evaluation uses a single budget for all tasks.” — Table 5 caption, p. 10.

## Open Questions

- How well does the model index longer media, where truncating frames and sampling across the whole clip preserve different information? Section 5 proposes content-aware context extension.
- Would further training the audio encoder deliver gains analogous to the vision-encoder ablation? Section 3.3 states that "Analogous gains are likely possible by further training the audio encoder" but reports no audio-encoder ablation.
- How would a benchmark of interleaved all-to-all retrieval measure quality for mixed inputs beyond the tasks in §4? Section 5 identifies new evaluation frameworks as an open need.
