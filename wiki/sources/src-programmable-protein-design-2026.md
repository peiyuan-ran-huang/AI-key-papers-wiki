---
title: "Programmable design of functional proteins from natural language"
type: source
tags: [protein-design, natural-language-conditioning, protein-structure, transformer, generative, health-bio]
created: 2026-11-22
last_updated: 2026-12-26
status: cross-verified
sources: [dai2026proteindesign]
citation_key: dai2026proteindesign
doi: "10.1038/s41586-026-11205-z"
year: 2026
venue: Nature
category: health-bio
architecture_family: transformer
paradigm: generative
audit_scope: facts-and-teaching
audited_on: 2026-12-21
audited_by: "paper-audit-v0.27.0; claude-opus-5"
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 5ff21773 + Claude FIX-0 to FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5), both arms passed with 0 genuine mismatches and 131 of 133 rows verified, every chunk VERDICT CLEAN and nine of ten COVERAGE 133 of 133 per its release entry and the correction of 2026-12-22, Opus 5 route ADR 0039, report _meta/audit-reports/2026-12-21-1911-src-programmable-protein-design-2026.md
cross_model_verified_on: 2026-12-21
task: text-conditioned protein design
key_innovation: "Pinal uses a predicted structural representation to connect a functional text description to candidate amino-acid sequences."
lineage: [su2024saprot]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Programmable design of functional proteins from natural language (2026)

## TL;DR

Dai et al. introduce Pinal, a generative model that uses a protein structure representation as an intermediate between a written description of a molecular function and a candidate amino-acid sequence. The authors report experimental evidence of the intended activity in selected examples across four tasks. Those experiments establish feasibility for the examples tested.

## 🎓 For the newcomer

- **Intuition** — Start with a description of what a protein should do. Pinal first proposes a plausible arrangement for the protein and then proposes a sequence compatible with that arrangement and the description. Experiments test whether selected candidates actually work.
- **Prerequisites** — [Encoder–decoder Transformer](src-transformer-2017.md), [cross-attention](../concepts/cross-attention.md), and the difference between an amino-acid sequence, its folded structure, and a measured molecular function.
- **Analogy** — In epidemiology, a model can rank records for outcome adjudication. A review of selected records can verify individual outcomes. Estimating performance over all records requires a sample that represents that population. The analogy applies to candidate selection and validation.
- **Why it mattered** — The study tested whether a function described in ordinary language could serve as the starting point for new candidates, including active enzymes and a protein whose activity depends on a multi-protein system.

## Background

Many protein design approaches use a natural sequence as a starting point or require expert-defined geometric and sequence constraints. Dai et al. ask whether a model can learn to connect descriptions of biological functions to sequences through an intermediate structure. Their preliminary comparison favored the structure-mediated approach under the conditions tested. In validation next-token prediction accuracy the direct text-to-sequence model did not meaningfully exceed the uniform random-guessing baseline, at about 0.1 against a baseline of 0.05, while the text-to-structure model converged robustly at around 0.6 (Fig. 1b and Methods, “Preliminary experiments of text-to-sequence and text-to-structure generation”). After translation to amino-acid sequences, the structure-mediated candidates showed substantially higher predicted folding confidence as measured by ESMFold pLDDT (Supplementary Fig. 2).

The local main PDF identifies the article by DOI and byline, with the online publication date represented by a placeholder. The publisher reports publication on 21 October 2026. Fengyuan Dai appears first in the byline and shares equal contribution with Shiyang You. [Nature article](https://www.nature.com/articles/s41586-026-11205-z) · [PubMed record](https://pubmed.ncbi.nlm.nih.gov/42907516/)

## Method

### Structure conditions sequence generation

Let $`t`$ denote the text, $`c`$ the structural representation, and $`s`$ the amino-acid sequence. The authors factor the joint conditional distribution as $`P(s,c\mid t)=P(c\mid t)P(s\mid c,t)`$ (Fig. 1c,d and “The Pinal network”). T2struct, an encoder–decoder Transformer, represents a protein backbone not as continuous three-dimensional coordinates but as a one-dimensional sequence of discrete Foldseek 3Di tokens, each encoding the local tertiary interaction geometry of a residue with its nearest spatial neighbour. This 20-state structural alphabet matches the size of the standard amino-acid vocabulary, which let the authors contrast text-to-structure and direct text-to-sequence generation under an identical architectural framework. SaProt-T predicts amino-acid sequences conditioned on structural tokens and the original text. The authors state that SaProt-T “is initialized from the pretrained SaProt model and therefore provides a strong prior for generating foldable amino acid sequences conditioned on structures” (Supplementary Information, Supplementary Note 1). The model scores sequence–structure pairs using evidence from both stages.

### Training and evaluation

The paper reports **16 billion parameters** and **1.7 billion synthetically annotated protein–text pairs**. The dataset combines curated annotations, augmented descriptions and structural information (Fig. 2a and “Scaling Pinal with massive synthetic data”). Sequence identity and structural similarity compare generated candidates to reference collections. Computational evaluation also measures predicted foldability with ESMFold and description alignment with ProTrek. InterProScan keyword recovery provides a complementary measure. ProTrek contributed to both data construction and evaluation, which limits the independence of that score (Methods, “Evaluation limitations and discussion”).

Under “Limitations of data synthesis” in the Methods, the authors note that functions entirely undocumented in curated databases cannot be explicitly modelled, so their approach is designed to broaden the coverage of known functions rather than to discover entirely new functional categories. They add that large-scale retrieval with ProTrek inevitably introduces a degree of noise, which conservative quality-control thresholds mitigate while some residual noise remains.

For experimental evaluation the authors selected candidates after computational prioritization and then measured task-specific outcomes. This note describes the architecture and evidence. Sequence listings, prompts, and executable design and assay procedures are outside its scope.

## Results

### Computational evaluation and expression

- **Keyword recovery.** The reported mean InterPro keyword-recovery rate was **77%** for Pinal versus **approximately 12%** for the evaluated ESM3 model (Fig. 2g and Methods, “Benchmarking and evaluation protocol”). The baseline was the open 1.4-billion-parameter checkpoint. This comparison measures recovery of benchmark keywords.
- **Diversity and novelty.** Fig. 3 compares generated designs with natural sequences and reference structures. The authors identify a subset with sequence identity **<30%** and structural similarity **TM-score <0.5** to the reference proteins. These are comparisons against the searched databases using predicted designs.
- **Expression as a separate endpoint.** Of **20** selected candidates whose predicted structures had maximum TM-score **<0.5** to known PDB structures, **17** were soluble under the reported expression conditions (**85%**). This tests the authors’ ability to produce the selected proteins in soluble form. It leaves their biochemical activity and predicted structures open (Fig. 3 discussion and Supplementary Fig. 5).

### Experimental evidence for the intended functions

| Task | Author-reported outcome | Interpretation |
| --- | --- | --- |
| Green fluorescent protein (GFP) | The authors identified pinalGFP among **29** prioritized designs. It fluoresced at **460 nm excitation** and **510 nm emission**. Fluorescence was abolished after mutation of the chromophore. Fig. 5a–c and Extended Data Fig. 7. | The fluorescence assay establishes the intended activity for this candidate. Fig. 5c measured synthetic variants and avGFP at different concentrations. Analytical gel filtration revealed a more complex oligomeric state for pinalGFP than the primarily dimeric avGFP (Extended Data Fig. 7d), which the authors describe as highlighting an avenue for future structural optimization. Fig. 5c also carried esmGFP-b8, the previously reported ESM3-designed variant, included as a reference point for an unoptimized first-pass GFP design and generated, unlike the Pinal designs, with explicit residue-level and structural conditioning. Under the same 24-h assay condition pinalGFP showed detectable green fluorescence whereas esmGFP-b8 showed little or no fluorescence within that assay window, which the authors read as consistent with its reported slow maturation. The comparison concerns that one protein and that assay window. |
| Polyethylene terephthalate hydrolase (PETase) | The authors screened **94** selected candidates and advanced pinalPETase36 to a solid-PET assay. HPLC detected accumulation of TPA and MHET over **7 days**. Fig. 5d–f and Extended Data Fig. 8. | The primary esterase screen measured activity on a small substrate. The solid-PET experiment supplies separate evidence for polymer hydrolysis. |
| Alcohol dehydrogenase (ADH) | **Eight** candidates were selected. **Five** were expressed and purified, and all five showed detectable ADH activity. The assayed designs spanned short-chain, medium-chain and iron-dependent long-chain ADH subfamilies. Fig. 5g,h and Extended Data Fig. 9. | The activity result applies to the purified subset, with the selected candidates as its upstream denominator. |
| Metabolic H-protein | **14 of 20** prioritized candidates were soluble (**70%**). The authors reported **five** active designs in the reconstituted assay. pinalH02 gave a final glycine titre of **11.1 mM**, a **1.7-fold** increase relative to native *E. coli* H-protein as reported by the authors. Fig. 5i–k and Extended Data Fig. 10. | The result concerns glycine production in a reconstituted system. Molecular dynamics suggested a possible explanation involving access to the lipoamide arm. The experiment measures pathway output. |

The paper reports **12** active candidates across the main four-task validation (main text and Supplementary Table 6). This is a separate population from the 20-candidate soluble-expression study. A later H-protein validation in the supplement used a selection set without the main experiment’s sequence-identity cutoff. Of **98** synthesized candidates, **86** showed soluble expression and **49** had measurable activity in the follow-up assay (SI, second H-protein validation and Supplementary Fig. 7). Keep its selection criteria and endpoint separate from the main Fig. 5j result.

The Discussion qualifies the degree of property control achievable from text. Precise emission wavelength remains difficult to specify. Conservative computational screening narrows the portion of the candidate space tested experimentally.

## Figures

Figure descriptions use the paper’s captions and surrounding text. Raster extraction was deferred.

| Source | What the text documents |
| --- | --- |
| Fig. 1 | The structure-mediated design, the preliminary comparison with direct sequence generation, and the synthetic data. |
| Fig. 2 | Data and model scaling, structural confidence, and the comparison on text-conditioned design metrics. |
| Fig. 3 | Sequence-tree comparisons, confidence and database similarity, and examples of predicted structures. |
| Fig. 4 | The conceptual application, natural-language prompt and final design for GFP, ADH, PETase and H-protein, with AlphaFold3 pLDDT and ProTrek score for n = 1,000 candidates per protein class. |
| Fig. 5 | Experimental evidence for the four tasks, including optical, chemical and pathway readouts. |
| Extended Data Figs. 7–10 and SI Figs. 5–8 | Additional candidate selection, assay characterization and follow-up results. |

The source set comprises the local main and supplementary PDFs and five source-data workbooks. The workbook checker validated MOESM6 and MOESM9 in full. Semantic review of those two workbooks covered the sheet headers. The article and its captions ground the quantitative conclusions on this page, and MOESM5 supplies the Fig. 5j source values. The original uncropped gels were preserved outside this ingest’s evidence scope.

## Key innovation

The paper makes the structure-conditioned probability of a sequence explicit while retaining conditioning on the intended function. This lets the study evaluate how far text can specify the objective and how much validation still depends on assays after candidate selection.

## Lineage

**Grew out of**

- Su et al., 2024, SaProt: protein language modeling with structure-aware vocabulary (`su2024saprot`; method and weights; no page here). For: Pinal, a 16-billion-parameter foundation model that designs candidate proteins from natural-language descriptions of desired function. Kept: The trained SaProt model itself: the half of Pinal that writes the amino acid sequence starts from SaProt's weights and keeps its way of working, reading a protein shape as one structure code per position and filling in the amino acid that belongs at each of them. Changed: Pinal adds the written request to it: the description is encoded by a second text model, turned into one vector and placed in front of the structure codes, so the sequence is written to fit the request as well as the shape. The paper trains and tests this text-reading version, SaProt-T, as a step of its own, and in its own ablation (Extended Data Fig. 2a) it scores better than the original SaProt on textual alignment and predicted foldability, at 760M parameters against SaProt's 650M. “SaProt-T is adapted from the ... original SaProt36 model and incorporates a mechanism to ensure that ... the generated sequence satisfies the functional constraints specified ... in the text.” (PDF p. 3)

**Line of research**

- The emerging design paradigm that Pinal joins, and whose bottleneck it sets out to remove, is credited to lines of research and not to single works: models that learn from protein sequences (refs 17-19), from structures (refs 3, 20-26) and from functional annotations (refs 27, 28).
- The scalability of standard Transformer architectures is credited to three works together (refs 36-38, SaProt, ProstT5 and ESM3), so none of them is the source of it.
- Progress in generating amino acid sequences directly from text is credited to three recent studies together, ProLLaMA, ProtDAT and ProDVa (refs 56-58).

## Connections

- [src-adam-2014](src-adam-2014.md) (uses) Adam: The paper trains its models with the AdamW optimizer.
- [src-alphafold2-2021](src-alphafold2-2021.md) (uses) AlphaFold 2: All protein structures in Pinal’s training data came from the AlphaFold database, and the authors compared two training subsets using AlphaFold 2’s average confidence in the predicted structures.
- [src-alphafold3-2024](src-alphafold3-2024.md) (uses) AlphaFold 3: Pinal uses confidence scores from AlphaFold 3's structure predictions to screen generated protein sequences.
- [src-bert-2018](src-bert-2018.md) (uses) BERT: Pinal uses PubMedBERT, a BERT model pretrained on biomedical text, to encode the written prompt.
- [src-esmfold-2023](src-esmfold-2023.md) (uses) ESMFold: Pinal uses ESMFold to predict the structures of designed proteins and uses confidence scores from those predictions to screen candidates.
- [src-gpt-2-2019](src-gpt-2-2019.md) (uses) GPT-2: Pinal trains a module based on GPT-2’s design to predict a protein’s structural code one piece at a time. The module starts from scratch and adds a way to draw on separate input.
- [src-t5-2019](src-t5-2019.md) (uses) T5: Pinal starts one of its modules for interpreting biological text with the trained weights of T5’s encoder.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: Pinal uses an encoder–decoder Transformer to turn written design descriptions into a sequence of symbols representing protein structure.
- [src-scaling-laws-2020](src-scaling-laws-2020.md) (cites) Scaling laws for neural language models: Pinal cites this work as background on scaling in AI and reports that its own performance improves with larger models and more training data.
- [cross-attention](../concepts/cross-attention.md) (related) Cross-attention: Pinal uses cross-attention to let the encoded prompt guide the generation of protein structure tokens.
- [scaling-laws](../concepts/scaling-laws.md) (related) Scaling laws: Pinal reports better performance with larger models and more training data, the kind of pattern that scaling laws describe.
- [src-prompteina-2026](src-prompteina-2026.md) (later-work) Prompteina: A later paper that sets itself beside this work.

## Common confusions

- **The structural intermediate and a predicted structure.** T2struct “represents protein backbones not as continuous three-dimensional (3D) coordinates, but as a one-dimensional (1D) sequence of discrete 3Di structural tokens from Foldseek”. Because such token sequences “cannot be directly evaluated for structural plausibility by standard folding algorithms”, the Methods state that they needed to be translated into amino acid sequences using SaProt.
- **Folding confidence and activity.** pLDDT rates predicted local structure confidence. Retention of the intended function requires a separate functional measurement.
- **Selection and yield.** The assays evaluate candidates prioritized using computational scores. The study leaves activity in the untested pool undetermined.
- **Novelty and structural verification.** Sequence identity and TM-score describe similarity to reference entries under particular comparisons. Experimental determination of a structure would supply a separate test.
- **Activity and generalization.** The PETase result concerns pretreated PET in the authors’ assay. The H-protein result concerns glycine production with defined partners in a reconstituted pathway.

## Glossary terms

- **3Di token** — a discrete representation of a local structural relationship used by Foldseek.
- **pLDDT** — predicted local distance difference test score, a measure of local confidence in a structure prediction.
- **TM-score** — a measure of structural similarity after alignment.
- **ProTrek score** — a learned measure of alignment between a protein representation and text.
- **Titre** — the measured concentration of a product in an assay.

## Quotes

- “a compact and functionally informative intermediate” — “The Pinal network.”
- “the granularity and coverage of available biological annotations” — Discussion.

## Open Questions

- How well do the computational scores predict assay results across a broader sample that includes designs rejected by the screening criteria?
- Which forms of annotation and evaluation would support quantitative control over properties such as emission wavelength?
- How reproducible are the reported training effects given the limits of the public training-data and pipeline release described in the availability statements?
