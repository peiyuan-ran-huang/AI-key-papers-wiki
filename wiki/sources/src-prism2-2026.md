---
title: "End-to-end multimodal pathology foundation model with clinical dialogue"
type: source
tags: [PRISM2, WSI, VLM, pathology, health-bio]
created: 2026-09-28
last_updated: 2026-12-28
status: cross-verified
sources: [vorontsov2026prism2]
citation_key: vorontsov2026prism2
doi: "10.1038/s41591-026-04521-4"
year: 2026
venue: "Nature Medicine 32:3203–3213 (2026)"
category: health-bio
architecture_family: transformer
paradigm: multimodal
task: whole-slide-pathology-dialogue-and-transfer
key_innovation: "PRISM2 trains a specimen-level pathology slide encoder with report-derived clinical dialogue and image–text alignment, yielding separate diagnostic and transferable base embeddings."
lineage: [yu2022coca, abdin2024phi3, shaikovski2024prism]
audit_scope: facts-and-teaching
audited_on: 2026-10-16
audited_by: paper-audit-v0.19.2
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-16
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# End-to-end multimodal pathology foundation model with clinical dialogue (2026)

## TL;DR

Vorontsov et al. train **PRISM2** on whole-slide pathology images paired with report-derived summaries and clinical question–answer dialogue. A Perceiver aggregates frozen Virchow2 tile features; a contrastive image–text branch and a Phi-3 Mini dialogue branch yield a transferable **base** embedding, a more diagnosis-focused **diagnostic** embedding, and direct question answering. In the reported test sets, question answering matched or exceeded three specialist cancer-detection products, while survival fine-tuning improved prognostic transfer; the study does not establish autonomous clinical deployment (main PDF abstract, Results, Discussion and Methods; Supplementary Notes S.2 and S.9).

## 🎓 For the newcomer

- **Intuition.** A whole-slide image is too large to feed directly to a language model. PRISM2 first represents small tissue tiles, pools information across the slides of a specimen, and learns from the diagnostic findings expressed in pathology reports. It can answer a focused question about that specimen or supply an embedding for a separately trained predictor (main PDF Fig. 1 and Methods, “PRISM2 architecture”).
- **Prerequisites.** [Attention](../concepts/attention.md) and [cross-attention](../concepts/cross-attention.md) explain how a small set of learned queries collects tile information. [Embeddings](../concepts/embedding-space.md) are compact representations used by a downstream classifier. [Contrastive learning](../concepts/contrastive-learning.md) pulls paired image and report representations together, while [fine-tuning](../concepts/fine-tuning.md) changes weights for a later task (main PDF Methods, “Objectives”, “Linear probe” and “Survival fine-tuning”).
- **Analogy (epidemiology; analogy only).** Think of the base embedding as a reusable covariate summary derived before a particular outcome model is fitted, and the diagnostic embedding as a summary further shaped by diagnostic questions. Like any learned covariate representation, either may transfer differently across endpoints and centers. This analogy does not make the embedding a sufficient statistic or a causal variable (main PDF Results, “PRISM2 base embeddings generalize to biomarker prediction”, and Discussion).
- **Why it mattered.** The paper joins slide-level representation learning with report-derived, single-turn clinical dialogue, then tests direct prediction and transfer across diagnosis, biomarkers and survival. It also documents label-generation errors, calibration needs and center/scanner limitations, which are central to interpreting its clinical claims (main PDF Figs. 3–5, Discussion and Extended Data Table 1; Supplementary Note S.2).

## Background

Earlier pathology foundation models often encode tiles, leaving the aggregation of thousands of tile features into a case-level decision to a task-specific model. The authors compare with slide-level systems PRISM, TITAN, COBRA and Prov-GigaPath and with a simple mean of Virchow2 tile embeddings. PRISM and TITAN also train with text; PRISM2 combines image–report alignment with report generation and several question-answering tasks. The paper calls its direct answers **prompt-based inference**, expressly distinguishing this from zero-shot prediction because relevant indications were seen during training (main PDF Introduction, Results and Methods, “Comparison models”; Supplementary Note S.1).

The data unit is a pathology **specimen**, which may have multiple H&E whole-slide images (WSIs) and one report. This matters for both image aggregation and leakage control: the paper states that evaluation data were unseen during PRISM2 and Virchow2 training and that MSK evaluation patients were held out from their training sets. An external institution may contribute a specimen, but the paper says all training specimens were scanned and reported at MSK; this does not amount to training on independently scanned multi-center WSIs (main PDF Methods, “Training data” and “Evaluation datasets”; Discussion).

## Method

**Training inputs and text supervision.** The retrospective, deidentified training set comprises **685,507 specimens**, **200,692 patients**, **685,507 reports** and **2,350,518 WSIs**. Slides were scanned at ×20 (0.5 microns per pixel). Tissue-containing 224 × 224-pixel tiles pass through frozen Virchow2, whose class-token tile embedding has 1,280 dimensions. Training loads at most 100,000 tile embeddings per specimen when the sequence is longer; inference loads all tiles. GPT-4o rewrites reports and creates finding-based yes/no and open-ended pairs; GPT-4.1 generates CAP-oriented multiple-choice triplets. The processed set contains **14 million question–answer pairs**. Yes/no questions made from reports lean toward the answer “Yes”, which the authors expect is because reports typically do not mention negative findings. Inspired by Goyal et al. (2019), they mitigate this bias by pairing random reports with random questions and prompting GPT-4o to answer based on the provided report. The five text-task classes are report generation, yes/no QA, open-ended QA, multiple-choice QA and image–text matching. Molecular/IHC results and other details not meant to be inferred from H&E are filtered from finding prompts (main PDF Fig. 2 and Methods, “Training data” and “Creating clinical dialogue”; Supplementary Notes S.3–S.5).

**Model and objectives.** A Perceiver-style slide encoder uses cross-attention from 256 learned latents to tile embeddings, followed by six self-attention layers. Attention pooling gives the **base** embedding; BioGPT encodes the report rewrite for a symmetric image–text contrastive objective. A two-layer adapter places image latents into the Phi-3 Mini decoder token sequence. Its final hidden state at the assistant token is the **diagnostic** embedding. The training objective combines a symmetric contrastive loss, $`\mathcal L_{\mathrm{con}}`$, over paired image/report representations with assistant-token autoregressive loss, $`\mathcal L_{\mathrm{chat}}`$: $`\mathcal L_{\mathrm{total}}=\lambda_{\mathrm{con}}\mathcal L_{\mathrm{con}}+\lambda_{\mathrm{chat}}\mathcal L_{\mathrm{chat}}`$. In stage 1 the slide encoder, pooler, BioGPT and adapter train while Phi-3 Mini is frozen; in stage 2 the contrastive objective and slide encoder are frozen while the adapter and Phi-3 Mini are trained. The paper reports a 4.6-billion-parameter overall model (main PDF Fig. 1, Extended Data Fig. 1, Methods, “PRISM2 architecture”, “Objectives” and “Optimization”; Discussion).

**Source discrepancy relevant to reproduction.** Main-text Methods, “Optimization” says $`\lambda_{\mathrm{con}}=0.25`$ and **16** stage-2 epochs. Supplementary Table S21 instead prints contrastive loss **0.2** for stage 1 and **17** stage-2 epochs. Both source values are retained here; neither is silently treated as the definitive run setting. The main text and Table S21 agree on a stage-2 base learning rate of $`2.0\times10^{-5}`$ and 500 warmup steps (main PDF Methods, “Optimization”; Supplementary Information PDF p. 25, Table S21, visually checked).

**Training implementation.** Supplementary Note S.6 describes packing variable-length tile sequences without padding, dynamic batching at a budget of 800,000 tile embeddings per GPU per step, grouped-query cross-attention using FlashAttention, and fully sharded data parallelism with activation checkpointing. Supplementary Table S24 lists 56 A100 GPUs with 40 GB each for training. These are reported implementation choices, not a claim that the complete training pipeline was released (Supplementary Information Notes S.6 and S.9; main PDF Code availability).

**Prediction and evaluation.** For direct yes/no or multiple-choice prediction, the model scores possible answer completions using their conditional log likelihood with image context minus their log likelihood without it (main PDF Methods, Eq. 4); PRISM and TITAN are compared by text–image similarity rather than the same QA route. For transfer, the authors train linear probes on frozen embeddings, selecting regularization on validation data; survival probes use Cox proportional hazards regression. Cancer detection is principally reported by balanced accuracy for uncalibrated direct responses and AUC for threshold-free or probe comparisons. Two-sided paired permutation tests use 1,000 permutations and 95% confidence intervals use 1,000 bootstrap samples. Clinical-product thresholds were already tuned, whereas the direct PRISM2 comparison uses 0.5, a relevant interpretation difference (main PDF Methods, “Evaluation methods”, “Metrics” and “Statistical analysis”; Fig. 3 and Extended Data Fig. 3).

**Survival extension.** The team fine-tunes the slide encoder on **225,597 cases** with overall-survival information and **69,114 death events**, learning a survival pooling branch and a Cox partial-likelihood head. A same-architecture specialist trained from scratch is the comparator. This is additional outcome-specific training and must not be conflated with the no-additional-training QA results (main PDF Methods, “Survival fine-tuning”; Fig. 4b and Extended Data Fig. 5).

## Results

- **Direct cancer detection.** On the three product test datasets, yes/no QA without task-specific training matched Paige Prostate and Paige Breast and outperformed Paige BLN in the paper’s balanced-accuracy comparison; PRISM and TITAN contrastive prompting did not match those products. The product test sets contain **2,954**, **1,691** and **753** specimens, respectively. The authors also show stronger PRISM2 prompt-based inference for pan-cancer and rare-cancer groups, with linear probes improving further on the broader pan-cancer test set. These are retrospective benchmark comparisons against particular products and datasets, not a deployment trial (main PDF Results, “Clinical dialogue training…”; Fig. 3a,b; Extended Data Fig. 3).
- **Diagnostic transfer.** With linear probes, the diagnostic embedding gives **0.967 AUC** for pan-cancer detection, versus **0.956** for PRISM2 base, **0.947** for PRISM and **0.931** for TITAN; the diagnostic embedding reaches **0.957 AUC** on the rare-cancer subset. On center-separated PANDA-SI prostate grading, quadratic-weighted κ is **0.862** for PRISM2 diagnostic versus **0.836** base, **0.841** PRISM and **0.750** TITAN. The analogous mixed-institution PANDA-MI scores are **0.930** and **0.921** for diagnostic and base. The paper also reports CAMELYON17 staging and breast/GI diagnostic tasks, including conditions for which competitors tie (main PDF Results, “PRISM2 diagnostic embeddings…”; Fig. 4a and Extended Data Fig. 4; Supplementary Tables S12–S16).
- **Survival and biomarkers.** On MSK colorectal recurrence-free survival (RFS), **main Fig. 4b**, **Extended Data Fig. 5c** and **Supplementary Table S20** all give **0.822 C-index** for the survival-tuned embedding versus **0.784** for the specialist trained from scratch, while **one Results sentence** gives **0.809** versus **0.773** for the same named models and task (main PDF p. 7). The discrepancy inside the source is unresolved, so these figures must remain source-labeled rather than combined (main PDF p. 6, Fig. 4b; p. 23, Extended Data Fig. 5c; Supplementary Information PDF p. 24, Table S20). The paper also evaluates 13 TCGA disease-specific survival tasks. For biomarker linear probes, base rather than diagnostic embeddings perform better: mean AUC **0.854** versus COBRA **0.846** on MSK tasks, and **0.784** versus TITAN **0.781** on TCGA tasks. These biomarker differences are small; image prediction of a biomarker is not a replacement for confirmatory molecular testing established by this study (main PDF Results, “PRISM2 survival embeddings…” and “PRISM2 base embeddings…”; Fig. 4b,c, Extended Data Figs. 5–6; Supplementary Information PDF p. 24, Table S20, visually checked).
- **Report-field completion.** In **1,638** invasive breast-biopsy specimens, the authors map nine CAP field sets to five multiple-choice and nine yes/no questions. Across the evaluable histologic-type options the reported adjusted mean recall (AMR) is **0.519**, rising to **0.731** after optimized probability calibration; some subtype fields remain weak. Collection details, measurements and mitotic rate are outside the evaluated fields, so the figure does not establish complete automated pathology reporting (main PDF Results, “Dialogue unlocks pathology report completion”; Methods, “Report completion” and “Evaluation datasets”; Fig. 5; Supplementary Tables S3–S4).
- **Error review and ablations.** A pathologist reviewed **50** held-out specimens across **10** tissue types. Reference-text error rates ranged from **3%** for open-ended/multiple-choice questions to **18%** for complementary yes/no pairs; model question-answering errors were **7–11%**, while diagnostic-summary errors were higher. Complementary negative pairs can be wrong when an unmentioned finding is assumed absent. The incremental ablation in Extended Data Table 2 and Supplementary Tables S7–S11 attributes a marked prompt-based inference gain to adding QA templates; later freezing the Perceiver preserves base-embedding transfer while allowing the decoder to specialize. These are component studies, not independent clinical validation (main PDF Results, “Interrogating the data…”; Extended Data Tables 1–2; Supplementary Notes S.2 and S.7).

The authors report limitations: no slide-level position encoding, a single 0.5-microns-per-pixel resolution, noisy report-derived supervision, imperfect report completion, and both PRISM2 and Virchow2 having been trained only on slides scanned at MSK. The paper did not study counterfactual predictions or measure downstream patient benefit. Its proprietary patient-level slides require access review; model weights are released for research, while the complete training/inference pipelines are not released (main PDF Discussion, Data availability and Code availability).

## Figures

> [figure-extract-deferred] Figure descriptions below use the printed captions and adjacent article text, not raster interpretation; no capture or `figures_manifest` is claimed. The 24 supplementary tables were read as supporting material and indexed below, not reproduced. Collective attribution for these text-only descriptions: Eugene Vorontsov et al. (2026), “End-to-end multimodal pathology foundation model with clinical dialogue,” *Nature Medicine*, DOI:10.1038/s41591-026-04521-4, main PDF and Supplementary Information. Main PDF pp. 29–31 embed a scanned Reporting Summary, excluded from this ingest.

- **Main Fig. 1:** The Virchow2 tile encoder, Perceiver slide encoder and Phi-3 Mini dialogue path lead to base and diagnostic embeddings and four displayed direct-answer formats (main PDF Fig. 1 caption and Introduction).
- **Main Fig. 2:** The specimen/report/slide training hierarchy, tissue and source distributions, condition mix and GPT-4o dialogue-generation workflow (main PDF Fig. 2 caption and Methods, “Training data”).
- **Main Fig. 3:** Product-test cancer detection, pan-cancer and rare-cancer prompt-based inference, clinical-model training-set context and TCGA subtype QA (main PDF Fig. 3 caption and Results).
- **Main Fig. 4:** Linear-probe diagnostic tasks, colorectal RFS and TCGA survival, and MSK/TCGA biomarker transfer; error bars and significance markers are defined in the caption (main PDF Fig. 4 caption and Results).
- **Main Fig. 5:** CAP breast-biopsy report questions, observed AMR and the calibrated maximum by field; some options lacked the evaluation sample count for inclusion (main PDF Fig. 5 caption and Results).
- **Extended Data Figs. 1–2:** The two-stage architecture/training schematic and examples of dialogue responses, including errors acknowledged by the captions (main PDF Extended Data Figs. 1–2 captions).
- **Extended Data Figs. 3–4:** AUC view of direct prediction versus products and detailed breast/GI diagnostic tasks via probes (main PDF Extended Data Figs. 3–4 captions).
- **Extended Data Figs. 5–6:** Per-task survival and biomarker transfer, including bootstrap uncertainty and model comparisons (main PDF Extended Data Figs. 5–6 captions).
- **Extended Data Figs. 7–8:** Two attention-region/report-consistency examples for lymphoma and gastric specimens; these are qualitative cases (main PDF Extended Data Figs. 7–8 captions).
- **Extended Data Tables 1–2:** Pathologist-classified reference/model text errors and the cumulative architecture/data/training ablation (main PDF Extended Data Tables 1–2 captions).
- **Supplementary Tables S1–S6:** Prior slide-level models (S1), the reviewed-error sample distribution (S2), direct QA prompts (S3–S4) and comparator contrastive prompts (S5–S6) (Supplementary Information Notes S.1–S.4).
- **Supplementary Tables S7–S11:** Complete ablation results across diagnostic, biomarker, survival and direct-prediction tasks (Supplementary Information Note S.7).
- **Supplementary Tables S12–S20:** Tabulated diagnostic, biomarker and survival linear-probe benchmark results; S20's CRC RFS point estimates agree with main Fig. 4b and Extended Data Fig. 5c but disagree with one Results sentence (Supplementary Information Note S.8, PDF p. 24).
- **Supplementary Tables S21–S24:** Training hyperparameters, Perceiver and projector details, and compute infrastructure; S21 disagrees with the main Methods on two settings as flagged above (Supplementary Information Note S.9).

## Key innovation

The method uses report-derived **clinical dialogue** as additional supervision for a slide-level vision–language model, beyond matching an image to a short report caption. Its architecture deliberately offers three routes: direct single-turn answers, a diagnostic embedding for diagnosis-oriented adaptation, and a less specialized base embedding for transfer to other endpoints. The authors do not call the direct route zero-shot, because the relevant indications were seen during training (see Common confusions), and the survival route includes separate outcome-specific fine-tuning (main PDF Introduction, Methods and Discussion; Figs. 1 and 4).

## Lineage

**Grew out of**

- Yu, 2022, CoCa: contrastive captioners are image-text foundation models (`yu2022coca`; method; no page here). For: PRISM2, a multimodal slide-level pathology foundation model. Kept: training with a contrastive and an autoregressive (text-generating) objective together. Changed: the autoregressive part is applied to clinical dialogue, that is, question answering beside report generation, and a second stage without the contrastive part follows. “Although inspired by the CoCa \[15,23\] approach (also the algorithmic basis of PRISM and TITAN), PRISM2 is clearly differentiated via its use of clinical dialogue” (PDF p. 2)
- Abdin, 2024, Phi-3 technical report (Phi-3 Mini) (`abdin2024phi3`; weights; no page here). For: PRISM2, a multimodal slide-level pathology foundation model. Kept: the trained language model Phi-3 Mini and its chat template. Changed: it receives slide latents through an adapter and is trained further on clinical dialogue in the second stage. “the second stage of training where the slide encoder is frozen and the Phi-3 Mini language model is fine-tuned.” (PDF p. 2)
- Shaikovski, 2024, PRISM: a multi-modal generative foundation model for slide-level histopathology (`shaikovski2024prism`; method; no page here). For: PRISM2, a multimodal slide-level pathology foundation model. Kept: a perceiver slide encoder over tile embeddings, joined to report text by a contrastive and an autoregressive objective, with BioGPT as text encoder. Changed: the generating part of BioGPT is replaced by Phi-3 Mini, cross-attention by latent tokens as input, Virchow by Virchow2; question answering, a second training stage and more data are added. “Differing from PRISM, the PRISM2 architecture swaps the BioGPT encoder−decoder model with the Phi-3 Mini LLM, drops cross-attention between the perceiver and the language model in favor of feeding the perceiver ‘latent’ tokens as input to the language model” (PDF p. 16)

**Source not named**

- dual-embedding architecture: the paper calls it novel and gives no source for the idea of two embeddings.
- clinical dialogue supervision: for the idea the paper credits only general insights from the literature on large language models (one reference, the Phi-3 report) and says that report text alone is likely insufficient (two works); for single steps in making the dialogues it names MAIRA-2 (lists of findings) and Goyal 2019 (complementary images against a bias towards yes).

## Connections

- [src-adam-2014](src-adam-2014.md) (uses) Adam: PRISM2 is trained with AdamW, a later version of Adam, a method that adjusts a model step by step during training. The same method serves when PRISM2 is adapted to predict survival.
- [src-llava-2023](src-llava-2023.md) (uses) LLaVA: PRISM2 adapts LLaVA’s approach by putting slide features into the same numerical form as text inputs so the language model can process them together.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: The part of PRISM2 that condenses images of whole tissue slides into a summary contains transformer layers. In these layers the pieces of the summary exchange information with one another, which is called self-attention.
- [contrastive-learning](../concepts/contrastive-learning.md) (applies) Contrastive learning: PRISM2 uses contrastive training to align its representation of a slide with the text of the matching diagnostic summary.
- [embedding-space](../concepts/embedding-space.md) (applies) Embedding space: PRISM2 represents pathology slides by two embeddings: a base embedding that carries over well to new tasks such as biomarker prediction, and a diagnostic embedding taken from its language model and tuned for clinical tasks such as cancer detection.
- [medical-imaging-ai](../concepts/medical-imaging-ai.md) (applies) Medical-imaging AI: The paper presents a model that learns to read medical images, here digital images of whole pathology slides. It is trained on them together with questions and answers drawn from pathology reports.
- [transfer-learning](../concepts/transfer-learning.md) (applies) Transfer learning: PRISM2 is meant as a starting point for other tasks: its embeddings are reused for predicting biomarkers and survival, and a version trained further on survival is set against a model trained from scratch.
- [vision-language-pretraining](../concepts/vision-language-pretraining.md) (applies) Vision-language pretraining: PRISM2 is trained on microscope slides together with the text of pathology reports, so that the language of the reports teaches the model what matters in the images.
- [attention](../concepts/attention.md) (related) Attention: PRISM2 uses attention layers to combine information from slide tiles, and its attention maps show which tiles received higher scores.
- [clinical-ai-diagnostic-evaluation](../comparisons/clinical-ai-diagnostic-evaluation.md) (related) Clinical-AI diagnostic evaluation: The shared subject is how AI for diagnosis is evaluated: using slides collected earlier for clinical care, PRISM2 is compared with commercial products at detecting cancer, both at set probability thresholds and with a measure that needs no threshold.
- [cross-attention](../concepts/cross-attention.md) (related) Cross-attention: PRISM2 uses cross-attention to let queries gather information from image tiles and combine it into a representation of the slide.
- [src-quine-2026](src-quine-2026.md) (later-work) Quine: A later paper that mentions this work.

## Common confusions

- **PRISM2's direct answers are not “zero-shot” in the authors' sense.** The paper calls answering without further training “prompt-based inference” and writes: “We differentiate this from ‘zero-shot’ prediction, as the indications of interest (for example, invasive ductal or lobular carcinoma) are observed during training.” The authors' test is whether the indications were seen in training, not whether the test prediction needs further training, which it does not. Their term is also broader than PRISM2's question answering: it covers the contrastive setting of PRISM and TITAN, “where candidate labels are compared with image embeddings and the nearest label in embedding space is selected”. Read the label as the authors' convention, and see [zero-shot](../concepts/zero-shot.md) and [prompting](../concepts/prompting.md) for the vault's general treatment of both terms (main PDF Results, “Clinical dialogue training…”; Methods, “Contrastive classification”).
- **Base, diagnostic and survival embeddings are not interchangeable.** Diagnostic embeddings specialize in dialogue-supervised diagnoses; base embeddings tend to transfer better to biomarkers and prognosis; survival embeddings result from further supervised fine-tuning (main PDF Figs. 1 and 4; Methods, “Survival fine-tuning”).
- **“Clinical-grade” is a comparison in specified datasets.** Matching or exceeding the three tested products' balanced accuracy is not authorization of PRISM2 as a medical device, prospective workflow benefit, or autonomous diagnosis (main PDF Fig. 3 and Discussion).
- **A report-derived answer is not pathology ground truth.** Source reports, their synthetic question pairs and model outputs can each be wrong; missing mentions are particularly unsafe as automatic negative labels (main PDF Extended Data Table 1; Supplementary Note S.2).
- **A slide-level model is not spatially omniscient.** The authors omit positional encoding and caution that staging performance may rely on local morphological cues rather than global lesion measurement (main PDF Discussion).

## Glossary terms

- **WSI:** A digitized whole histology slide, divided here into tiles for encoding (main PDF Methods, “Training data”).
- **Perceiver latent:** A learned query that cross-attends to many tile representations before latent self-attention (main PDF Methods, “Slide encoder”).
- **Linear probe:** A separately trained linear predictor on frozen model embeddings, used to test transfer (main PDF Methods, “Linear probe”).
- **Balanced accuracy:** Mean recall across classes, used for direct classification at specified thresholds (main PDF Methods, “Metrics”).
- **AUC:** Threshold-free area under the receiver operating characteristic curve, used for linear-probe comparisons (main PDF Methods, “Metrics”).
- **C-index:** Survival-ranking metric used for RFS and DSS comparisons (main PDF Fig. 4 and Methods, “Evaluation methods”).
- **AMR:** Adjusted mean recall for CAP report-field completion, with chance performance set to zero for multiclass tasks (main PDF Fig. 5 and Methods, “Report completion”).

## Quotes

> “We differentiate this from ‘zero-shot’ prediction” (main PDF Results, “Clinical dialogue training…”).

> “This work explored prognostic ability but not counterfactual predictions.” (main PDF Discussion).

## Open Questions

- Which stage-1 contrastive weight and stage-2 epoch count were used for the released weights: the main Methods values or Supplementary Table S21 values? The two source locations conflict and should not be silently reconciled (main PDF Methods, “Optimization”; Supplementary Information PDF p. 25, Table S21).
- Why does one Results sentence report different CRC RFS C-indices for PRISM2 Survival and the survival specialist from the article's own figures and Supplementary Table S20? The Results prose gives 0.809 and 0.773; Fig. 4b, Extended Data Fig. 5c and Table S20 all give 0.822 and 0.784 for the same model/task labels (main PDF p. 7, Results, “PRISM2 survival embeddings…”; main PDF p. 6, Fig. 4b; main PDF p. 23, Extended Data Fig. 5c; Supplementary Information PDF p. 24, Table S20).
- How well do the base and diagnostic embeddings transfer to slides **scanned outside MSK**, rather than only specimens originating elsewhere but scanned at MSK (main PDF Discussion and Methods, “Training data”)?
- Can more reliable report-to-finding conversion reduce the complementary-question label errors and report-summary omissions observed in the pathologist review (main PDF Extended Data Table 1; Supplementary Note S.2)?
- Would explicit spatial position and mixed magnification improve tasks such as lesion counting, staging or measurements without degrading transfer (main PDF Discussion)?
- What prospective, independently evaluated clinical workflow would establish benefit beyond the retrospective product and benchmark comparisons (main PDF Results and Discussion)?
