---
title: "AlphaGenome Atlas: in silico mutagenesis of the entire human genome improves prioritization and interpretation of non-coding variants"
type: source
tags: [genomics, noncoding-variants, variant-prioritization, splicing, rare-variant-association]
created: 2026-11-23
last_updated: 2026-11-23
status: draft
sources: [cheng2026alphagenomeatlas]
citation_key: cheng2026alphagenomeatlas
doi: "10.64898/2026.09.16.26363192"
url: https://www.medrxiv.org/content/10.64898/2026.09.16.26363192v1
year: 2026
venue: medRxiv v1 preprint
category: health-bio
architecture_family: other
paradigm: supervised
task: genomic-variant-prioritization
key_innovation: "Precomputed human variant-effect predictions support both a compact, interpretable variant ranking and a cell-type- and assay-specific regulatory motif map."
lineage: [korsakova2025shiftaugmentation, ha2016hypernetworks]
---
> **Status: `draft` (has not passed the checks).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# AlphaGenome Atlas: in silico mutagenesis of the entire human genome improves prioritization and interpretation of non-coding variants (2026)

## TL;DR

AlphaGenome Atlas precomputes how human DNA variants could change molecular readouts such as gene expression and RNA splicing. It provides a ranking score, AlphaGenome Variant Impact (AVI), and a map of candidate regulatory motifs to help investigators decide which variants to follow up and what mechanisms to test.

## 🎓 For the newcomer

- **Intuition** — Change a DNA letter in a computer and ask how the predicted molecular readouts change. The Atlas stores those comparisons. AVI combines several signals into one ranking, and its feature attributions show which signals contributed to the model's score.
- **Prerequisites** — single-nucleotide-variant, rna-splicing, supervised-learning, and precision-recall-curve.
- **Analogy** — In an epidemiologic screening study, a risk score can prioritize participants for further assessment. Here the objects being ranked are DNA variants. A high rank focuses follow-up on a candidate, while a predicted splicing effect suggests which kind of evidence might be informative.
- **Why it mattered** — The same precomputed predictions support candidate review in rare disease and construction of groups of rare variants for association testing in a biobank.

## Background

The preprint lists Jun Cheng first among equal-contribution lead authors. This page uses medRxiv v1, posted September 20, 2026. [Publisher version](https://www.medrxiv.org/content/10.64898/2026.09.16.26363192v1), [PubMed record](https://pubmed.ncbi.nlm.nih.gov/42779988/).

Non-coding variants can alter when, where or how a gene is expressed. Regional annotations can mark a promoter or enhancer, while conservation scores flag positions constrained across species. The Atlas adds allele-specific predictions from the previously published AlphaGenome sequence-to-function model. It links differences between predicted reference and alternate readouts to variant ranking and to candidate regulatory motifs (Introduction and Fig. 1).

## Method

**Precomputation.** The authors report scoring all ~9 billion single-nucleotide variants (SNVs) relative to the hg38 reference and >100 million observed insertions and deletions (indels). This coverage excludes reference positions marked `N` and alternate-to-alternate substitutions. For SNVs, inference reuses the reference prediction within a 128 bp window embedded in a 1 Mb context. For indels, shift augmentation aligns the downstream representations for the reference/alternate comparison. Assay-specific reductions summarize predicted changes into scalar scores (pp. 3–4, 18–20 and Table S1).

**AVI training.** AVI takes 18 inputs. Ten summarize AlphaGenome scores by modality, four describe coding effects, two describe evolutionary conservation and two indicate indel type. The gnomAD v4.1 ancestry-group maximum filtering allele frequency supplies proxy classes. The Methods define proxy impactful variants as `FAF95_GRPMAX < 0.001` and proxy neutral variants as `FAF95_GRPMAX ≥ 0.001 and < 0.999`. The training sets balance these classes within SNV trinucleotide-context or indel-length strata. Clinical and experimental comparisons exclude overlaps with AVI training and validation positions for every method. Overlap with comparator training sets remains possible (pp. 20–23 and 27).

**AVI architecture and interpretation.** A linear model, a variant-conditioned linear hypernetwork and an indel-type offset contribute to the output logit. The hypernetwork generates weights and a bias from the variant's features. The final ensemble averages six logits. PHRED scaling expresses rank relative to the distribution of hg38 SNV scores. PHRED 20 corresponds to the top 1% of that distribution. The authors use expected gradients with an all-zero feature reference for SHAP attribution of the raw logit relative to its reference value. The raw-logit attribution and the PHRED rank describe different quantities (Fig. 1B–D, Fig. S2, Fig. S7C and pp. 24–26).

**Motif mapping.** The authors use in silico mutagenesis contribution scores to discover candidate motifs with TF-MoDISco, cluster and annotate them with MotifCompendium, and locate motif instances with FiNeMo. Track-specific filtering compares the importance of instances inside and outside high-contribution regions. The resulting motif maps are specific to the assay modality and cell type. Selected HepG2 motifs have ChIP-nexus binding evidence (Fig. 1E, Figs. S4–S6 and pp. 31–37).

**Rare-variant aggregates.** The association analyses group rare variants within annotated regions and use high Atlas scores to define additional aggregates. The circulating protein analysis uses a per-variant minor allele frequency below 0.1%. The authors compare burden, SKAT, ACAT-V and omnibus tests and apply stepwise conditioning to distinguish significant aggregate signals within a phenotype. Their additional conditioning on rare single-variant associations asks whether the aggregate signal remains after accounting for those individual signals (Fig. 4, Fig. S10 and pp. 8, 40–43).

## Results

| Published evaluation | AVI | Comparator | Locator |
| --- | ---: | --- | --- |
| ClinVar intronic SNVs, AUPRC | 0.76 | GPN-Star-V 0.44 | Fig. 2A, p. 5 |
| ClinVar synonymous SNVs, AUPRC | 0.57 | CADD v1.7 0.35 | Fig. 2A, p. 5 |
| ClinVar 5′ UTR SNVs, AUPRC | 0.26 | GPN-Star-V 0.27 | Fig. 2A, p. 5 |
| TraitGym non-coding Mendelian variants, AUPRC | 0.76 | GPN-Star-M 0.77 | Fig. 2B, p. 5 |

- **Rare disease.** In a GREGoR proband with epileptic encephalopathy, the authors ranked `chr9:128225994:G>A` first by AVI among candidate de novo variants. AlphaGenome predicted a cryptic acceptor and a 13 amino acid in-frame extension of the brain-specific DNM1 exon 10a. The authors combined the model finding with previous cases and reporter evidence to recommend a Likely Pathogenic classification for this variant (pp. 7–9, Table S4). The supplied Data S1 record 666 lists `mean_alt_3ss_rate` as `0.762393` and `frame_status` as `in-frame` for the matching `hg38_variant`. These fields describe the reporter assay.
- **Circulating proteins.** The authors tested 2,028 proteins in up to 54,189 UK Biobank participants. The comparison of the combined Atlas and baseline annotations with the baseline alone yielded a 22% increase in discovery of conditionally independent rare non-coding aggregates. After additional conditioning on rare single-variant pQTLs, 177/241 (73%) of the aggregates that remained significant were discovered using Atlas features. These figures describe different comparisons. The UK Biobank analysis used an earlier internal Atlas release because of platform downtime (pp. 8, 10–11 and 41, and the Supplementary Note).
- **Complex traits.** For height, body-mass index and glycated haemoglobin, the authors report 43 conditionally independent non-coding aggregates after additional adjustment for phenotype-associated rare variants. They used AlphaGenome-derived scores for this analysis. Among the 25/31 associations with sufficient variant counts for testing in All of Us v8, 4 replicated at nominal significance and none met the Bonferroni threshold (p. 12 and Fig. S10C).

**Supplement coverage.** The manuscript includes the Supplementary Note, Figs. S1–S15 and Tables S1–S6. The contents of the two supplied files align with the roles described for Data S1 and S2 on p. 77. Publisher-byte equivalence is unverified. Data S1 (`media-1.csv`) was read in full. Its stored `active` labels warrant care. For example, logical record 181 stores `active=True` and `coherence=0.328358`, while p. 44 describes a minimum coherence of `0.5` for active calls. The relationship between that record and the published rule remains unresolved. Data S2 (`media-2.xlsx`) passed complete machine validation. Semantic reading covered the descriptions, units, headers and first two data rows of `DataS2.1` (Atlas-only protein aggregate results), `DataS2.2` (protein aggregate results with a rare-single-variant adjustment column), and `DataS2.3` (complex trait results, including replication fields). Rows 6 onward in each sheet were outside that semantic scope. The numerical discovery and replication summaries above come from the manuscript. The standalone PMC supplement PDF and interactive Data S3 were outside the supplied evidence set.

## Figures

[figure-extract-deferred] Figure descriptions use the published captions. This draft includes no raster captures.

Source: Cheng et al. (2026), *AlphaGenome Atlas: in silico mutagenesis of the entire human genome improves prioritization and interpretation of non-coding variants*, medRxiv v1, Figs. 1–6 and S1–S15.

- **Fig. 1** outlines the precomputed scores, AVI training and attribution, and the motif pipeline.
- **Fig. 2** compares variant prioritization benchmarks and illustrates variant interpretation at HBB and BRCA1.
- **Fig. 3** presents retrospective GREGoR ranking, the DNM1 case, and its reporter evidence.
- **Fig. 4** compares rare-variant aggregation strategies for circulating proteins and illustrates the PLA2G7 locus.
- **Fig. 5** compares variants and feature attributions across AVI score bins and around splice sites and motifs.
- **Fig. 6** illustrates cell-type-specific motif mapping at IRF6 and modality-specific contributions across cell types.
- **Fig. S1** illustrates shift augmentation for insertions and deletions at base and coarse resolution.
- **Fig. S2** diagrams the AVI feature inputs, encoder and linear hypernetwork.
- **Fig. S3** plots AVI feature values and their SHAP attributions.
- **Fig. S4** shows motif similarity, clustering and comparisons to reference annotations.
- **Fig. S5** illustrates the motif-instance importance threshold and retained instances.
- **Fig. S6** compares motif recovery and binding evidence for selected motif instances.
- **Fig. S7** adds benchmarking of AVI and shows how raw scores map to PHRED scores.
- **Fig. S8** illustrates predicted BRCA1 intronic effects on splicing and chromatin accessibility.
- **Fig. S9** extends the frequency-filtered GREGoR comparison and the DNM1 prediction and reporter results.
- **Fig. S10** details aggregate tests, complex-trait findings and selected internal-versus-release Atlas comparisons.
- **Fig. S11** shows sampled feature attribution profiles across score bins and at ACTA1 and FOXL2.
- **Fig. S12** compares feature attribution and AVI profiles across example motifs.
- **Fig. S13** shows motifs with the highest mean absolute feature attributions for the features plotted.
- **Fig. S14** summarizes AVI distributions for somatic variants from buccal swabs.
- **Fig. S15** compares HepG2 motifs to reporter-assay motifs and shows overlap among predicted regulatory modalities.

## Key innovation

An allele-specific prediction store links three tasks that otherwise require separate evidence searches. AVI prioritizes a variant, its feature attribution points to a modelled readout, and the Atlas tracks and motif maps supply a candidate molecular explanation in a particular cell type.

## Lineage

- **Builds on** shift augmentation for indel scoring. The Methods identify a departure from reference 11 for coarse-resolution heads and describe how the Atlas handles the longer-indel bin boundary (p. 20 and Fig. S1). [Korsakova et al., bioRxiv](https://www.biorxiv.org/content/10.1101/2025.04.07.647656v1).
- **Builds on** HyperNetworks for AVI's variant-conditioned weight generation. The architecture description cites reference 81 and specifies that the same primary feature vector participates in generating the weights and in the target linear prediction (p. 24 and Fig. S2). [Ha et al., arXiv](https://arxiv.org/abs/1609.09106).
- The earlier AlphaGenome model supplies the Atlas predictions and the AVI input features. CADD appears as the style of score motivating the prioritization design and as an external comparator. The Introduction cites refs. 6–7 together for the CADD framework (p. 2). The rare-variant analyses use the published conditional analysis from reference 49 with additional Atlas-derived annotations (pp. 10 and 42). [Avsec et al., Nature](https://doi.org/10.1038/s41586-025-10014-0), [Hawkes et al., Nature Genetics](https://doi.org/10.1038/s41588-025-02095-4).

## Connections

- uses the sequence-to-function model — the predictor's output differences supply the Atlas annotations.
- uses feature attribution — expected gradients attribute the raw AVI prediction to its input features.
- applies to rare-variant association — molecular predictions guide grouping before association testing.

## Common confusions

- **AlphaGenome, Atlas and AVI.** AlphaGenome predicts molecular readouts from sequence. Atlas packages variant-effect predictions and motif maps. AVI is the supervised score used to prioritize variants within that resource.
- **Relative rank and clinical classification.** AVI PHRED scores encode relative ordering. The paper's case interpretation also draws on prior reports and experimental evidence. The Discussion limits AVI and Atlas to research use.
- **Attribution and mechanism.** A SHAP contribution explains the scoring model's output. A motif or tissue-specific track can suggest a hypothesis for follow-up. Molecular perturbation and association evidence answer separate questions.
- **Cis regulation and assay coverage.** AlphaGenome directly models local regulation encoded in the input sequence. Trans-acting effects fall outside that scope. The Discussion also identifies uneven cell-type coverage and incomplete coverage of non-polyadenylated RNAs (pp. 17–18).

## Glossary terms

- **SNV** — a single-nucleotide variant defined relative to a reference base at the same genomic position.
- **Indel** — an insertion or deletion relative to the reference sequence.
- **Splice acceptor** — the site at which an intron ends in RNA splicing.
- **Cis-regulatory motif** — a sequence pattern implicated in local regulation of a molecular readout.
- **pQTL** — a genetic locus associated with protein abundance.
- **AUPRC** — area under the precision–recall curve, a summary of ranking performance for the evaluated positives and negatives.

## Quotes

- “part of the evidence chain leading to clinical diagnoses” (Discussion, p. 18).
- “prefer ranking metrics over hard cutoffs where possible” (AVI feature attributions, p. 15).

## Open Questions

- How well does AVI rank non-coding variants across genetic ancestries, assay coverage gaps and underrepresented cell types?
- How do the association and replication results change when the authors rerun the UK Biobank analyses with the release Atlas scores?
- Which cell-type-specific motif predictions hold in independent experiments, and how does the supplied Data S1 labelling relate to the stated activity rule?
