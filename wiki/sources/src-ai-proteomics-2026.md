---
title: "AI proteomics: from protein identification to virtual cells"
type: source
tags: [AI, proteomics, mass-spectrometry, virtual-cell, multi-omics]
created: 2026-09-28
last_updated: 2026-12-26
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-10-13
audited_by: paper-audit-v0.19.1
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-13
sources: [sun2026proteomics]
citation_key: sun2026proteomics
doi: "10.1038/s41592-026-03085-y"
year: 2026
venue: "Nature Methods 23(9):1697–1709"
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "A six-area research agenda linking AI-assisted mass-spectrometry proteomics to the longer-term goal of virtual cells, with shared data, benchmarks and governance as cross-cutting requirements."
lineage: []
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# AI proteomics: from protein identification to virtual cells (2026)

## TL;DR
This *Nature Methods* Perspective surveys how machine learning and deep learning are used or proposed across six areas of mass-spectrometry (MS)-based proteomics, from peptide identification to AI virtual cells (AIVCs). Its main contribution is a research agenda and an appeal for AI-ready data, benchmarks and collaboration; it does not present one newly trained virtual-cell model or an original comparative performance study (PDF pp. 1–2, 7–10; Figs. 1–3).

## 🎓 For the newcomer
- **Intuition.** A mass spectrometer produces signals that require interpretation before researchers can study proteins, their interactions or their locations. The authors survey where AI might help with those interpretations and what further measurements and shared resources would be needed to model whole-cell behavior (PDF pp. 1–2, 7–9).
- **Prerequisites.** [Embeddings](../concepts/embedding-space.md) help explain why spectra or cells can be represented for downstream analysis; [attention](../concepts/attention.md) is one of the modeling ideas discussed, not a prescribed architecture for this Perspective's AIVC (PDF pp. 2–3, 7–8).
- **Analogy (epidemiology; analogy only).** The proposed data ecosystem resembles a multi-cohort study in which measurements, metadata and outcome definitions must be made compatible before a model can be compared across sites. Likewise, a proposed virtual perturbation is a prediction to test experimentally, not evidence of a causal effect merely because a simulator produced it (PDF pp. 6, 8–9).
- **Why it mattered.** The article connects practical MS analysis to the larger virtual-cell ambition while naming obstacles—identification error, spatial resolution, mismatched omics, scarce perturbation coverage and data governance—that a model architecture alone cannot remove (PDF pp. 3–9).

## Background
The authors focus on MS-based proteomics in humans and model organisms, explicitly excluding environmental, paleo-, non-model-organism and affinity-based proteomics from their chosen scope (PDF p. 2). Proteins' abundance, modifications, location and binding partners matter for cell function, but MS measurements and the data needed to learn from them are incomplete and heterogeneous (PDF pp. 1–2). They use “AI” broadly enough to include classical machine learning and deep learning, while distinguishing the two in Box 1 (PDF p. 2).

This is a multi-author **Perspective**, not the report of a single new algorithm. Figure 1 and Supplementary Table 1 catalogue existing software across the selected areas; Box 2 lists strategic actions rather than measured improvements from a new system (PDF pp. 3–4; Supplementary Table 1, “Table description”).

## Method
The article organizes its synthesis around six key areas, with different existing methods and proposed next steps (PDF pp. 2–9; Box 2; Fig. 2):

1. **Peptide and protein identification and quantification.** AI can support spectral prediction, database-search rescoring, de novo sequencing and proteoform analysis. The authors emphasize unresolved identification depth, false-discovery-rate control, generalization to new species/instruments and practical inference speed (PDF pp. 2–5). Supplementary Table 1 inventories tools and labels their tasks and model types; it is a catalogue, not a common benchmark run by this article.
2. **Protein complexes and molecular interactions.** Combining affinity-purification, co-fractionation and cross-linking MS with other evidence is difficult because repositories vary in format, resolution and coverage. The authors propose better standardized data and explore deep learning and hypergraphs for interaction and complex dynamics; they note that complex identification from affinity-purification and co-fractionation MS still largely relies on traditional bioinformatics or classical machine learning, and state that whether deep-learning frameworks can transform protein-complex data analysis remains an open question (PDF p. 5).
3. **Spatial proteomics.** Imaging-based methods and MS-based methods have different coverage and resolution constraints. Deep Visual Proteomics, SCPro, S4P and PLATO are discussed as prior approaches; computational spatial inference has not, by itself, established true single-cell accuracy, and the authors point to integration with tissue-expansion and imaging methods (PDF pp. 5–6).
4. **Perturbation proteomics.** Genetic, chemical and physical interventions can be assayed through protein abundance, interactions, modifications and other features. Because stimulus, dose, time and cellular context combinations cannot be exhaustively tested, the authors propose active-learning cycles that select informative experiments and use new measurements to refine predictions (PDF p. 6).
5. **Multi-omics integration.** Unpaired or discordant modalities, platform bias and nonlinear relationships between RNA and protein measurements limit simple data fusion. The article discusses representation learning, transfer learning and graph-based approaches as possibilities, while calling for paired proteomics, imaging and other omics data and models sensitive to post-translational modification and context (PDF pp. 6–7).
6. **AIVCs.** The long-term aim is to integrate molecules, interactions, spatial and temporal context into predictive representations of cells and tissues. The authors cite earlier whole-cell and foundation-model efforts, including ProteinTalks and State, as background for future work; they do not train or validate an AIVC here (PDF p. 7; refs. 70–78).

Across all six areas, the authors call for representative training sets, task-appropriate benchmarks, reusable formats and metadata, accessible software, expert validation and privacy governance. They distinguish data producers, data consumers, standards bodies, vendors and ethics oversight in this proposed ecosystem (PDF pp. 7–9; Fig. 3).

## Results
**This Perspective reports a synthesis and proposed directions, not new model-performance estimates.** Its concrete artifacts are a six-area map (Fig. 2), a chronology and task map of prior tools (Fig. 1 and Supplementary Table 1), a stakeholder diagram (Fig. 3), and the challenge/action list in Box 2 (PDF pp. 2–4, 8–9). The supplemental workbook's “Table description” identifies Table S1 as a summary of machine-learning and deep-learning tools, with columns for area, task, year, model, authors and article link. Its rows represent cited prior tools, not an experiment on a shared test set conducted for this Perspective.

Several examples are **reported from earlier studies**, not measured anew here: the article says that when MassIVE-KB raw data were analysed with traditional proteomics analysis tools, over 70% of tandem MS spectra remained unidentified, while GLEAMS recovered an additional 132 million peptide-spectrum matches from previously unidentified spectra (PDF pp. 2–3, citing ref. 27). These quantities describe that analysis and should not be read as a universal rate or as this Perspective's own evaluation. The article also warns that false-discovery control, model generalization, spatial coverage, multimodal pairing and representative data remain unresolved (PDF pp. 3–9).

## Figures

- **Fig. 1, overview of deep-learning tools (PDF p. 4).** The caption describes development of tools across the six areas and directs readers to Supplementary Table 1 for details. It is a chronology/catalogue of earlier work, not a model comparison generated by the authors.
- **Fig. 2, six areas (PDF p. 8).** The caption names peptide/protein analysis, complexes/interactions, spatial proteomics, perturbation proteomics, multi-omics integration and AIVCs. It also describes two triangles representing complexity and maturity; those are conceptual dimensions, not reported performance metrics.
- **Fig. 3, AI-friendly ecosystem (PDF p. 9).** The caption traces MS raw data and metadata from data producers, a portion of which is deposited into public repositories, to data consumers who convert these datasets into AI-friendly formats, with AI competitions and oversight by ethics committees in the proposed collaborative process.
- **Boxes 1–2 (PDF pp. 2–3).** Box 1 defines the article's use of AI, machine learning and deep learning; Box 2 states strategic actions for the six areas and data ecosystem. They are text boxes, not further numbered result figures.

## Key innovation
The contribution is the **integration of a field survey with a forward-looking agenda**: better interpretation of MS data is placed on a path toward richer spatial, perturbational and multi-omics evidence for virtual cells, while data standards, evaluation and ethical governance are treated as prerequisites across that path (PDF pp. 2–9). The paper does not claim to introduce the underlying methods listed in Supplementary Table 1.

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

## Connections

- [src-ai-virtual-cell-2024](src-ai-virtual-cell-2024.md) (reviews) AI virtual cell: The perspective describes the earlier article on the AI virtual cell as a framework for building virtual cells with AI. It names AI virtual cells as a longer-term goal and argues that detailed measurements of proteins across space and time are essential for building them.
- [src-bert-2018](src-bert-2018.md) (reviews) BERT: The review describes DIA-BERT, a version of BERT for proteomics, as an example of a model trained with synthetic data. It improves how pieces of proteins are identified and measured from mass spectrometry data.
- [src-geneformer-2023](src-geneformer-2023.md) (reviews) Geneformer: The perspective discusses Geneformer as an RNA-based foundation model on the way to virtual cells: it counts it among the studies that laid the groundwork, but says that it lacks the resolution in space and time needed to capture how cells really change.
- [src-massnet-2026](src-massnet-2026.md) (reviews) MassNet: The perspective presents MassNet as a large repository of proteomics data prepared for AI, and as an example of how such collections make better models for identifying peptides and proteins possible.
- [src-perturbation-proteomics-vcm-2026](src-perturbation-proteomics-vcm-2026.md) (reviews) Perturbation proteomics-based virtual cell model: The perspective describes ProteinTalks as a foundation model trained on measurements of proteins in perturbed breast cancer cells, which predicts how well drugs work, alone and together. It counts it among the studies that laid the groundwork for AI virtual cells.
- [src-ai-ready-biological-data-2026](src-ai-ready-biological-data-2026.md) (related) Four questions for AI-ready biological data: Both discuss what makes biological data ready for AI. The proteomics perspective asks for well-annotated data in AI-ready formats, while the Comment argues that readiness lies in how data, models and the evolving scientific record fit together.
- [src-uce-2026](src-uce-2026.md) (related) UCE: Both are about AI models of the cell, from different kinds of measurement: UCE is a foundation model of gene activity in single cells, while the perspective argues that models of the cell also need detailed measurements of proteins.
- [attention](../concepts/attention.md) (related) Attention: For combining molecular data, the perspective proposes attention mechanisms that account for chemical modifications to proteins and link changing protein states with features of their local environment.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: Some methods that the perspective describes rest on this idea. One places matches between peptides and mass spectra in a space of few dimensions; others map protein and RNA measurements into one shared space, to deal with inconsistencies between measuring platforms.

## Common confusions
- **Perspective versus experiment.** Prior-tool examples and strategic actions are not the authors' new benchmark results (PDF pp. 1–4; Supplementary Table 1).
- **AI virtual cell versus achieved simulation.** AIVCs are a longer-term goal in this article. Mentioning previous models or proposing agents does not demonstrate whole-cell predictive fidelity (PDF pp. 7, 9–10).
- **Classical ML versus deep learning.** Box 1 includes both under its broad “AI” label; the supplemental catalogue records distinct model-type labels and should not be flattened into “all tools are neural networks” (PDF p. 2; Supplementary Table 1).
- **Spatial reconstruction versus direct measurement.** AI-aided inference, imaging and physical expansion address different parts of the spatial-resolution problem; the paper says computational approaches alone have not yet reached true single-cell accuracy (PDF pp. 5–6).
- **Proposed perturbation versus causal proof.** Active learning can choose experiments and a model can predict responses, but the proposed loop depends on new measurements and validation (PDF p. 6).
- **RNA-level versus protein-level cell models.** The article keeps transcript-level and protein-level evidence apart: it says the correlation between mRNA expression and protein abundance is finely regulated by multiple biological processes, that protein-complex assembly differences across cell subpopulations often cannot be fully predicted by genomic or transcriptomic data, and that RNA-based foundation models such as GeneFormer and scFoundation lack spatial and temporal resolution (PDF pp. 6–7). Among the perturbation-response models it cites, its AIVC section describes ProteinTalks, trained on over 38 million perturbed protein measurements from breast cancer cell lines, and State, trained on gene expression data from over 100 million perturbed cells, among the studies that “have laid the groundwork for developing AIVCs”, and Box 2 lists bridging “the gene–protein functional gap” as a strategic action (PDF pp. 3, 7). So the two levels are complementary layers that do not map onto each other simply, not interchangeable evidence; transcriptomic cell models in this vault, such as [UCE](src-uce-2026.md), sit on the RNA side.
- **“AI-ready” data here versus AI-readiness elsewhere in the vault.** In this Perspective, AI-friendly data resources are “characterized by well-annotated metadata and AI-ready formats (for example, tensor format)”, and training and benchmarking datasets “should be representativ[e], high quality, and AI-ready”, by analogy with ImageNet and the Protein Data Bank (PDF pp. 2, 7). The Comment summarised on [src-ai-ready-biological-data-2026](src-ai-ready-biological-data-2026.md) uses AI-readiness in a different sense: there it lies in the alignment of data, models and a scientific record that keeps changing, not in a dataset alone. The Comment also says the PDB/AlphaFold argument “needs care”. These are two author groups' positions, not a factual conflict between the pages.

## Glossary terms
- **MS-based proteomics:** mass-spectrometry analysis used here to identify and quantify proteins and examine modifications, interactions and location (PDF pp. 1–2).
- **Proteoform:** a molecular form of a protein, including variation from sequence, splicing or post-translational modification (PDF p. 3).
- **Peptide-spectrum match (PSM):** an assignment linking an observed tandem mass spectrum to a candidate peptide; the article discusses unidentified spectra and rescoring (PDF pp. 2–3).
- **False discovery rate (FDR):** an identification-error-control target, commonly approached with a target–decoy strategy in database search (PDF pp. 3–4).
- **Perturbation proteomics:** protein-level measurement of responses to genetic, chemical or physical stimuli (PDF p. 6).
- **AI virtual cell (AIVC):** an envisioned computational model of molecular, cellular and tissue behavior, not a model delivered by this article (PDF p. 7).

## Quotes
- “We call for global collaboration between data producers, data consumers and other stakeholders.” (PDF p. 2, introduction).

## Open Questions
- Which benchmark designs can separately test peptide identification depth, FDR control and transfer across species and instruments, without treating one tool inventory as a head-to-head comparison (PDF pp. 3–4, 8)?
- What combination of spatial MS, imaging and computational inference would demonstrate accurate single-cell coverage across an entire tissue slide (PDF pp. 5–6)?
- How should a proteomics AIVC validate predicted perturbation effects against measured protein modifications, interactions and phenotypes across time and context (PDF pp. 6–7)?
- For clinical proteomics, which metadata and access controls would allow representative training while addressing privacy and population-diversity concerns (PDF p. 9)?
