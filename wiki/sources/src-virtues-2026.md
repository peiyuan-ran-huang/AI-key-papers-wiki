---
title: "The Virtual Tissues foundation model resolves spatial proteomics across scales"
type: source
tags: [VirTues, spatial-proteomics, foundation-model, transformer, self-supervised, cancer, biomarkers]
created: 2026-09-28
last_updated: 2026-12-26
status: cross-verified
sources: [wenckstern2026virtues]
citation_key: wenckstern2026virtues
doi: "10.1038/s41586-026-10884-y"
year: 2026
venue: "Nature 657:744–754"
category: health-bio
architecture_family: transformer
paradigm: self-supervised
task: spatial-proteomics representation learning and downstream tissue analysis
key_innovation: "A protein-sequence-aware, factorized-attention masked autoencoder learns reusable spatial-proteomics representations across changing marker panels and biological scales."
lineage: [bertasius2021timesformer, he2021mae, bunne2024virtualcell]
audit_scope: facts-and-teaching
audited_on: 2026-10-16
audited_by: paper-audit-v0.19.2
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-16
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# The Virtual Tissues foundation model resolves spatial proteomics across scales (2026)

## TL;DR
VirTues learns from multiplex tissue images whose measured protein panels differ across studies. Protein-sequence embeddings identify channels, alternating marker and spatial attention models their relationships, and summary tokens support reconstruction and downstream analyses from cells to whole tissues. The paper reports cross-cohort and cross-technology benchmarks plus exploratory breast-cancer treatment-response and survival analyses; these are not prospective clinical validation (main PDF pp. 1–9; Supplementary Discussion).

## 🎓 For the newcomer
- **Intuition.** A tissue image has many channels, each measuring a different protein. VirTues gives each channel an identity derived from the protein's sequence, hides parts of the image during training, and learns to fill them in. Its resulting representations can then be read at patch, cell, neighbourhood and tissue scales (main PDF pp. 1, 3, 12–14; Fig. 1).
- **Prerequisites.** [Self-supervised learning](../concepts/self-supervised-learning.md) explains the masked-reconstruction objective; [self-attention](../concepts/self-attention.md) explains interactions among tokens; [embeddings](../concepts/embedding-space.md) and [zero-shot evaluation](../concepts/zero-shot.md) help interpret marker identities and held-out-cohort tests.
- **Analogy (epidemiology; analogy only).** Imagine harmonizing cohorts that measure overlapping but nonidentical biomarker panels. A shared vocabulary for the biomarkers makes their records more comparable; VirTues uses protein embeddings for a related purpose in *spatial images*. This is an analogy about representation, not evidence that a virtual image equals a measured assay or that an association is causal (main PDF pp. 1, 3, 9; Supplementary Discussion).
- **Why it mattered.** The paper combines a reusable spatial-proteomics encoder with tests spanning reconstruction, annotation, retrieval and biomarker discovery, while explicitly identifying limits of unseen-marker transfer and clinical inference (main PDF pp. 3–9; Supplementary Discussion).

## Background
Multiplex imaging preserves where proteins occur in intact tissue, but studies differ in marker panels, acquisition technology and protocol. A fixed-channel image encoder therefore cannot directly treat every panel as the same input. The authors position VirTues against channel-agnostic or fixed-panel encoders and against task-specific spatial-proteomics workflows (main PDF p. 1, “A foundation model for spatial proteomics”). Their proposed “virtual tissue” is a computational representation of *measured* tissue state that can be queried or reconstructed, rather than a simulation proving future biological behaviour (main PDF p. 1).

The article distinguishes a **15-dataset IMC collection used across development/evaluation** from the **14 public IMC datasets used to pretrain the main IMC-only model**. The fifteenth, Meyer et al.'s breast-cancer cohort, was collected later for an independent test of transferred spatial biomarkers. Supplementary Table 1 totals the 15-dataset collection at 3,102 patients, 8,887 images and 146 distinct markers; the extended collection spans 32 cohorts, four technologies and 239 markers (main PDF pp. 1, 3, 14; Supplementary Tables 1–2). These collection totals must not be read as the training sample count of the IMC-only backbone.

## Method
**Input and pretraining.** VirTues divides each multiplex image into 128 × 128 crops and each channel into 8 × 8 patches. Each patch's image features are added to a marker embedding derived from an ESM-2 protein-sequence representation (embedding dimension 640); learnable patch-summary tokens supply a channel-integrating readout. The encoder has 16 transformer blocks alternating *marker attention* (tokens at one spatial position across markers) and *spatial attention* (positions within one marker), with eight heads per block. A four-block decoder reconstructs channels from visible encoded tokens and summary tokens (main PDF pp. 12–13, “VirTues architecture”). This is a modified vision-transformer/masked-autoencoder design; its protein embedding and factorized attention are the paper's distinctive additions.

During self-supervised pretraining, channel-wise masking ratios are sampled between 60% and 100%; the training objective is pixel-intensity mean squared error over **both masked and unmasked pixels**. In the reconstruction evaluation, Pearson correlation and MSE are calculated **only on masked-token pixels**. Independent masking hides different patches per channel, marker masking hides a whole channel, and niche masking hides the same spatial region across channels (main PDF pp. 3, 13, 16; Fig. 2). This distinction between training loss and evaluation pixels matters when comparing reported reconstruction numbers.

**Representations and evaluation.** Patch-summary tokens are aggregated with cell masks for cell-level readouts, or pooled across crops for niches and tissues. Linear probes test frozen cell embeddings; separately trained segmentation heads and attention-based multiple-instance-learning classifiers test downstream tasks, so “a single pretrained backbone” (main PDF p. 1) does **not** mean that no task-specific head is trained. A withheld-cohort model tests zero-shot transfer; for the principal IMC-only instance, the later Meyer cohort was not part of pretraining or biomarker discovery. The paper compares against CA-MAE, KRONOS and, for suitable niche/tissue tasks, ResNet; IMC KRONOS was retrained on the authors' data, whereas non-IMC comparisons use its released model (main PDF pp. 13–19, “Models, baselines and scaling”, “Evaluation”).

For response-biomarker discovery, the authors embed pre-treatment cells from the NeoTRIP cohort, cluster them at multiple Leiden resolutions, rank patient-level cluster frequencies by cross-validated response prediction, and combine two response with two non-response signatures. A random-forest transfer maps those signatures to the independent Meyer cohort, which has survival but no immunotherapy-response labels. The subsequent risk score and Kaplan–Meier/C-index comparisons are observational and exploratory (main PDF pp. 8–9, 18–19; Fig. 5; Supplementary Discussion).

## Results
- **Reconstruction:** across the evaluated datasets/markers, mean Pearson correlations are 0.800 ± 0.130 for independent masking, 0.700 ± 0.173 for marker masking and 0.668 ± 0.132 for niche masking. The paper reports improvements of 0.295 over a mean-intensity baseline for independent masking and 0.195 over the most-correlated-marker baseline for marker masking (main PDF p. 3, Fig. 2d). These are reconstruction metrics, not clinical endpoints.
- **Held-out markers and cohorts:** on the held-out Rigamonti lung-cancer dataset, known-marker reconstruction under marker masking averaged r = 0.667 versus 0.797 in-domain; performance for new markers fell more, especially under whole-marker masking. Supplementary Fig. 15 relates success to nearby training markers in the protein-embedding space (main PDF p. 3, Fig. 2e–h; Supplementary Figs. 12–15).
- **Cell typing and segmentation:** cell-token linear probes showed mean relative macro-F1 improvements of +5.81% over KRONOS and +65.79% over CA-MAE across the reported lung, breast and melanoma tasks. In cross-cohort segmentation at IoU 0.5, the trained VirTues head beat Cellpose, InstanSeg and StarDist on 8 of 9 datasets. The authors report zero-shot macro-F1 of 0.691 on CODEX and 0.607 on Orion for an IMC-trained instance; the multi-technology instance and comparator context differ (main PDF pp. 3–5; Fig. 3; Extended Data Fig. 1).
- **Tissue-level analyses:** in 541 oestrogen-receptor-positive METABRIC patients, VirTues-derived composition fingerprints were clustered and the resulting groups compared as high- and low-risk groups of 265 and 276 patients with 99 and 58 deaths, respectively, with a log-rank P < 0.001 over the reported follow-up (main PDF p. 6; Fig. 4c). The two risk groups were not formed blind to the outcome: the Methods group the tissues into four k-means clusters and then state "Survival analysis reveals that two groups correspond to higher-risk patients and two to lower-risk patients; we merge them accordingly into high-risk and low-risk groups" (main PDF pp. 16–17). The log-rank test therefore compares groups that survival data helped define, in the same cohort, with no held-out split, so it is an unadjusted, exploratory stratification, not a test of an outcome-blind clustering and not a validated clinical risk model. For lung-cancer tissue, reported macro-F1 was 0.856 for subtype and 0.530 for grade under the paper's ABMIL evaluation (main PDF p. 6; Fig. 4; Supplementary Discussion).
- **Treatment response and independent survival:** in the pre-treatment biomarker analysis, the combined four-signature model reached cross-validated AUROC 0.823, above the Wang et al. spatial predictor by +5.14% as reported by the authors. The discovery procedure used 111 per-protocol individuals; the broader Fig. 5 cohort diagram names 138 patients and 67 complete pathological responders, so those denominators serve different analyses. Transferred signatures stratified an independent cohort's disease-free survival (log-rank P = 0.0037; C-index 0.628 versus 0.606 for the Meyer system). That cohort lacked response labels, and the supplement calls for covariate adjustment and prospective validation (main PDF pp. 8–9, 18–19; Fig. 5; Supplementary Discussion).

## Figures

**Main figures (main PDF pp. 2–8):**
- **Fig. 1:** dataset/panel overview, protein-and-image tokenization, hierarchical summary tokens and marker-count scaling.
- **Fig. 2:** independent, whole-marker and niche masking, reconstruction comparisons, and a held-out-dataset marker test.
- **Fig. 3:** cell-token probes, cross-cohort cell typing and segmentation, including zero-shot evaluation.
- **Fig. 4:** METABRIC risk groups, tissue-level diagnosis/response tasks and patient retrieval.
- **Fig. 5:** TNBC response-signature discovery, response prediction, transfer and independent-cohort survival stratification.

**Extended Data (main PDF pp. 21–30):**
- **Fig. 1:** extended multi-technology corpus and performance comparisons.
- **Fig. 2:** examples of predicted cell-instance masks against study annotations.
- **Fig. 3:** detailed cross-cohort breast-tissue cell typing and instance segmentation.
- **Fig. 4:** corresponding analyses across other tissue datasets and technologies.
- **Fig. 5:** examples of semantic cell-type masks against reference annotations.
- **Fig. 6:** a survival-only stratification control for the METABRIC risk analysis.
- **Fig. 7:** spatial and marker attention visualizations across tissue niches.
- **Fig. 8:** additional tissue retrieval examples using niche-token similarity.
- **Fig. 9:** comparison of longitudinal response-strength distributions in representation and raw-data spaces.
- **Fig. 10:** disease-free-survival curves for comparator risk-stratification schemes.

**Supplementary Information figures (SI PDF pp. 3–21):**
- **Fig. 1:** marker-wise Pearson reconstruction correlations under the three masking schemes and baselines.
- **Fig. 2:** marker-wise reconstruction MSE for the same masking/baseline comparison.
- **Fig. 3:** independent-masking reconstructions in the first group of IMC datasets.
- **Fig. 4:** independent-masking reconstructions in the second group of IMC datasets.
- **Fig. 5:** independent-masking reconstructions in the remaining IMC datasets.
- **Fig. 6:** whole-marker-masking reconstructions in the first group of IMC datasets.
- **Fig. 7:** whole-marker-masking reconstructions in the second group of IMC datasets.
- **Fig. 8:** whole-marker-masking reconstructions in the remaining IMC datasets.
- **Fig. 9:** niche-masking reconstructions in the first group of IMC datasets.
- **Fig. 10:** niche-masking reconstructions in the second group of IMC datasets.
- **Fig. 11:** niche-masking reconstructions in the remaining IMC datasets.
- **Fig. 12:** held-out Rigamonti reconstructions for markers seen during other-cohort pretraining.
- **Fig. 13:** corresponding reconstructions for markers unseen during pretraining.
- **Fig. 14:** marker-wise MSE comparing zero-shot with in-domain reconstruction.
- **Fig. 15:** relation of new-marker embedding-space neighbourhood support to zero-shot reconstruction.
- **Fig. 16:** virtual-stain reconstruction followed by cell-phenotyping evaluation.
- **Fig. 17:** fine-grained cell-typing F1 in the Cords and Wang datasets.
- **Fig. 18:** support distributions for coarse cell-type classes.
- **Fig. 19:** support distributions for fine-grained cell-type classes.
- **Fig. 20:** cross-technology phenotyping error analysis on the Lin dataset.
- **Fig. 21:** class-support distributions for tissue-level prediction tasks.
- **Fig. 22:** cell-type enrichment in selected response and non-response signatures.
- **Fig. 23:** neighbourhood composition inside and outside response signatures.

**Supplementary Tables 1–11 (SI PDF pp. 22–30):** Tables 1–2 inventory the core and extended datasets; Table 3 lists marker subsets for the scaling study; Tables 4–7 map original cell labels into analysis classes; Table 8 gives cross-dataset harmonized types; Table 9 pairs training/evaluation datasets for MAPS; Table 10 lists markers used for Astir; Table 11 lists dataset-source repositories. The SI closes with a separate limitations discussion (SI PDF p. 31). The main PDF's embedded Reporting Summary (PDF pp. 31–33) is outside this scientific figure/table inventory.

## Key innovation
Protein-sequence marker tokens let a transformer recognize channel identity across nonidentical assay panels. Alternating marker and spatial attention separates cross-protein relations from within-channel tissue structure, while patch-summary tokens create reusable readouts at several biological scales. The paper tests that combination across reconstruction, annotation, retrieval and exploratory biomarker tasks (main PDF pp. 1, 3, 12–14; Figs. 1–5).

## Lineage

**Grew out of**

- Bertasius, 2021, Is space-time attention all you need for video understanding? (`bertasius2021timesformer`; idea; no page here). For: VirTues (Virtual Tissues), a general-purpose foundation model for spatial proteomics that combines protein language model embeddings with a new factorized transformer. Kept: Attention is split into two separate kinds, one of them over positions in space, so that not every token (small piece of the input) attends to every other. Changed: The second kind of attention runs over the markers measured at one position, where the video transformers use time. “In contrast to standard ViTs, which use full multi-head self-attention where all tokens attend pairwise to each other, we use two specialized sparse multi-head self-attention mechanisms—marker attention and spatial attention, akin to space and time attention used in video transformers40.” (PDF p. 12)
- [MAE](src-mae-2021.md) (`he2021mae`; method). For: VirTues (Virtual Tissues). Kept: learning by reconstructing masked patches, with an asymmetric encoder-decoder in which the decoder is shallower. Changed: masking is drawn separately for each marker channel, and the decoder rebuilds each channel alone, mainly from learnable patch summary tokens. “Built on the masked autoencoder (MAE) framework \[15\], VirTues comprises an Encoder and Decoder trained jointly” (PDF p. 3)
- [AI virtual cell](src-ai-virtual-cell-2024.md) (`bunne2024virtualcell`; idea). For: VirTues (Virtual Tissues). Kept: the vision of a computational representation of biological state that can be queried and reused. Changed: from the single cell to measured, spatially resolved tissue. “We use the term ‘virtual tissue’ for a computational, spatially resolved representation” (PDF p. 1)

## Connections

- [src-ai-virtual-cell-2024](src-ai-virtual-cell-2024.md) (builds-on) AI virtual cell: VirTues extends the vision of the AI virtual cell, a neural-network model that represents and simulates cells: its 'virtual tissue' is a computational representation of a measured tissue, kept in its spatial layout, that can be queried, compared and reused.
- [src-mae-2021](src-mae-2021.md) (builds-on) MAE: VirTues adopts MAE’s approach of hiding image patches and learning to reconstruct them. It masks patches separately for each protein marker and reconstructs them mainly from summaries of the patches.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: The paper trains VirTues with AdamW, for which it cites the Adam paper, and also reports using the Adam optimiser itself.
- [src-esmfold-2023](src-esmfold-2023.md) (uses) ESMFold: VirTues describes each protein marker by the output of ESM-2, the protein language model described in the ESMFold paper, for the protein's amino-acid sequence. This tells it how the measured proteins are related and lets it take in markers it was not trained on.
- [src-flashattention-2022](src-flashattention-2022.md) (uses) FlashAttention: VirTues uses FlashAttention-2, a later version of FlashAttention, to keep attention within separate groups of inputs.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: VirTues splits the Transformer’s attention mechanism into separate parts for protein markers and spatial positions, allowing it to train on images with many channels.
- [src-u-net-2015](src-u-net-2015.md) (uses) U-Net: VirTues builds the part that outlines single cells and names their type on a decoder in the style of U-Net, which it takes over from an earlier tool, CellViT.
- [src-uce-2026](src-uce-2026.md) (uses) UCE: VirTues cites Universal Cell Embedding, together with one other work, for its design across several scales. Along with a new way of turning tissue data into units, this design lets it handle markers that it did not see during training.
- [src-vit-2020](src-vit-2020.md) (uses) ViT: VirTues modifies the Vision Transformer, which reads an image as a sequence of patches, so that it copes with a varying set of protein markers and captures relations between markers and patterns in space separately.
- [src-resnet-2015](src-resnet-2015.md) (compares-with) ResNet: One of the models with which the paper compares VirTues is a ResNet-50 network trained beforehand on ImageNet photographs, which looks at each channel of a tissue image separately.
- [self-attention](../concepts/self-attention.md) (applies) Self-attention: VirTues splits self-attention into two kinds: in one, only the different markers measured at the same place attend to each other; in the other, only the different places within one marker do.
- [zero-shot](../concepts/zero-shot.md) (applies) Zero-shot learning: VirTues is tested zero-shot: it is applied, without further training, to patient cohorts that were withheld from training and to protein markers that it never saw during training.
- [src-ai-proteomics-2026](src-ai-proteomics-2026.md) (related) AI proteomics: Both works concern AI for analysing protein measurements. The perspective focuses on mass spectrometry, while VirTues learns from tissue images that capture many protein markers.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (related) Self-supervised learning: VirTues learns without labels: parts of the tissue images are hidden, and the model is trained to reconstruct them.
- [src-biomedical-world-models-2026](src-biomedical-world-models-2026.md) (later-work) World models for biomedicine: A later review that describes this work.

## Common confusions
- **15 datasets versus 14 pretraining datasets.** Fifteen is the core IMC collection used across development and evaluation; the primary IMC-only backbone used 14, and the Meyer cohort was reserved for independent biomarker transfer (main PDF p. 14; SI Table 1).
- **Missing-channel reconstruction versus measuring a protein.** The former predicts an image channel from learned relationships; the supplement says virtual augmentation must be anchored to measured channels, especially for distant unseen markers (Supplementary Discussion).
- **Zero-shot backbone versus no trained downstream model.** The backbone can be applied to a held-out cohort, but segmentation heads, linear probes, ABMIL readouts and signature-transfer classifiers are trained for their tasks (main PDF pp. 4–5, 13–19).
- **Attention weights versus causal mechanism.** The paper presents spatial and marker attention as interpretive readouts; the supplement says perturbational or causal studies are required to establish mechanisms (Supplementary Discussion).
- **Retrospective association versus clinical deployment.** The response AUROC arises from internal cross-validation and the Meyer survival result from a retrospective independent cohort; the METABRIC survival stratification was fitted in the same cohort it is tested on, with its two risk groups merged using survival data (main PDF pp. 6, 16–17). The authors call for adjusted, independent and prospective assessment (main PDF p. 9; Supplementary Discussion).

## Glossary terms
- **Spatial proteomics:** multiplex measurement of protein expression while preserving tissue locations (main PDF p. 1).
- **Marker panel:** the set of proteins/channels measured in a particular imaging study (main PDF pp. 1, 12).
- **Marker attention:** self-attention among marker tokens at the same spatial position (main PDF p. 12).
- **Spatial attention:** self-attention among positions within a marker channel (main PDF p. 12).
- **Patch-summary token:** learned token that integrates marker information for a spatial patch and supports larger-scale aggregation (main PDF pp. 12–13).
- **Virtual staining:** reconstructing a channel not measured in the input, with fidelity dependent on training-marker support (main PDF pp. 3, 13; Supplementary Fig. 16).
- **Macro-F1:** unweighted average of class-wise F1 scores, used here where class frequencies are unequal (main PDF pp. 3–5, 17).

## Quotes
- “a computational, spatially resolved representation of measured tissue state” (main PDF p. 1, Introduction; excerpt).
- “Our survival analyses, although supportive, are early proofs of concept” (main PDF p. 9, Discussion; excerpt).

## Open Questions
- **Supplementary caption counts.** On SI PDF p. 24, Supplementary Table 4's caption says “seven high-level classes,” but the displayed high-level labels number eight; Table 5's caption says “five,” but six labels are displayed. This page does not choose a corrected class count; the source itself should be checked when those mappings are used.
- How much of the reported zero-shot transfer persists on markers with weak sequence similarity to the pretraining panel, especially with different tissue processing or imaging protocols (main PDF p. 9; Supplementary Fig. 15; Supplementary Discussion)?
- Will the response signatures retain predictive value after clinical covariate adjustment, proportional-hazards assessment and prospective external validation (Supplementary Discussion)?
- Could the marker-identity/panel-harmonization idea help combine spatial assays across epidemiological cohorts, and what assay and patient-level validation would establish comparability? This is an application question, not a result reported by the paper.
