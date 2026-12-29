---
title: Accurate structure prediction of biomolecular interactions with AlphaFold 3
type: source
tags: [diffusion, protein-structure, structural-biology, RNA, DNA, MSA]
created: 2026-11-29
last_updated: 2026-12-29
status: cross-verified
sources: [abramson2024alphafold3]
citation_key: abramson2024alphafold3
doi: 10.1038/s41586-024-07487-w
year: 2024
venue: Nature
category: health-bio
architecture_family: diffusion
paradigm: generative
task: biomolecular-complex-structure-prediction
key_innovation: "A single model learns relationships among the components of a molecular complex and uses them to denoise atomic coordinates into a joint structure."
lineage: [jumper2021alphafold, karras2022edm]
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Accurate structure prediction of biomolecular interactions with AlphaFold 3 (2024)

## TL;DR

Given the identities of the molecules in a complex, AlphaFold 3 (AF3) predicts where their atoms sit together. Abramson and colleagues used the same model architecture for proteins, nucleic acids, small molecules, ions and modified residues. It improved on several specialist predictors, although a human-assisted entry still scored higher on the shared CASP15 RNA targets. The predicted coordinates describe a static structure of the kind seen in the Protein Data Bank, not how the molecules move in solution, as the authors say. A remark of this page: how strongly the molecules bind, or how often each shape occurs, would need other evidence.

## 🎓 For the newcomer

- **Intuition.** Knowing the shape of two separate molecules leaves open how they fit together. AF3 keeps a running description of the relationships between their parts. It uses that information to turn a cloud of noisy atom positions into a proposed arrangement of the whole complex. Both the position of a small molecule and the shape of the surrounding protein are outputs.
- **Prerequisites.** The [AlphaFold 2 page](src-alphafold2-2021.md) introduces evolutionary sequence alignments and learned representations of residue pairs. [Attention](../concepts/attention.md) explains how the network combines information from different positions. The [diffusion tutorial in the DDPM page](src-ddpm-2020.md) explains why learning to remove noise can produce a new sample. One difference: the network taught there predicts the noise that was added, whereas AF3's network predicts the true atom positions.
- **Analogy.** In a register-based study, one might validate a model on records from later years, then account for repeated records from the same patient. AF3's evaluation makes two analogous decisions. A release-date cutoff separates newer experimental structures from training structures. Clustering reduces the weight of repeatedly observed, closely related structures. The first decision alone cannot make all observations independent.
- **Why it mattered.** One prediction can place a protein, its bound ligand and a modified residue in the same coordinate system. Such a prediction is a hypothesis about the geometry of the complex, which an experiment can then check. Before, different kinds of components often called for different tools. The paper's comparisons also show why the choice of reference structure, metric and comparator inputs matters.

## Background

AlphaFold 2 represented each amino acid with a local frame and side-chain rotations. Those coordinates fit proteins well, but many ligands do not have an amino-acid backbone. AlphaFold-Multimer extended protein prediction to interacting chains. AF3 asked whether a single architecture could also recover the joint geometry of components with very different chemistry. The paper tests that question against experimentally determined structures in the Protein Data Bank (PDB). Its input already specifies which components to model. (Article pp. 493–494 and Supplementary Information [SI] §7.)

## Method

**From molecules to tokens.** A standard amino acid or nucleotide contributes one token. Ligands and modified residues are represented atom by atom. Each token has its own feature vector, and each token pair has a vector that represents their relationship. A short multiple sequence alignment (MSA) module transfers evolutionary information into the pair representation. The 48-block Pairformer then updates the pair and single representations. In its attention step over the single representations (one vector for each token), the pair representation adds to the attention scores (the paper's "attention with pair bias"), and the MSA itself does not travel through those 48 blocks. (Figs. 1d and 2a, SI §§2.6, 3.3 and 3.6.)

**From relationships to coordinates.** During training, the diffusion module sees a structure with noise added to its atomic positions and learns to recover the positions. Large displacements emphasize the overall arrangement. Small ones emphasize local geometry. At inference, repeated denoising generates a set of coordinates conditioned on the trunk's representations. Besides experimental PDB structures, AF3 trains on structures that were themselves predicted by a model, which the paper calls distillation: the predicted structure serves as the training target, unlike the matching of a teacher's output probabilities described on the [knowledge distillation page](src-knowledge-distillation-2015.md). One such set, predicted by AlphaFold-Multimer v.2.3 and called cross-distillation, "greatly reduced" AF3's tendency to invent compact structure in disordered protein regions. The coordinate generator dispenses with AF2's protein-specific frames. The aligned-error confidence head still uses local frames. For the main model, fine-tuning means later training stages of the same model, each initialized from the previous stage's weights (SI §5.2), rather than adapting a pretrained model to a downstream task as in [fine-tuning](../concepts/fine-tuning.md); these stages include a bond-length term for covalently attached ligands and glycans. The paper also uses the word for the pocket-informed variant: the authors fine-tuned a 30 September 2019 cut-off AF3 model with an additional token feature specifying pocket–ligand pairs (Methods). (Article pp. 495–496, Extended Data Fig. 1 and SI §§2.5, 3.7.1, 4.3.2, 5.2 and 7.)

**Assessing an individual prediction.** A short diffusion rollout during training gives the confidence head an actual predicted structure to score. At inference its outputs distinguish local reliability, estimated per atom relative to polymer neighbours (pLDDT; in AlphaFold 2 the score of the same name is given per residue, see the [AlphaFold 2 page](src-alphafold2-2021.md)), from uncertainty in the relative placement of two tokens (predicted aligned error, PAE). To rank alternative predictions of the same interface, the paper uses a measure built on the chain-pair confidence score ipTM. The authors assess whether these scores track structural agreement with experiment. Their ligand pLDDT target excludes distances internal to the ligand. (Fig. 4 and SI §§4.1–4.3 and 5.9.)

## Results

**What was tested.** The recent-PDB set contained 8,856 complexes released from 1 May 2022 to 12 January 2023 after resolution, experimental-method and size filters. The analyses used different parts of it. The two comparisons with AlphaFold-Multimer in the table below used a low-homology subset: as a rule, an interface was left out if both of its chains were more than 40% identical in sequence to two chains of one training complex. For clustered means, the authors averaged scores within a cluster before averaging across clusters. The standard structural training cutoff was 30 September 2021. The separate PoseBusters model used 30 September 2019 to keep the benchmark structures out of training (p. 497 and the Methods PoseBusters paragraph; other passages give 30 September 2021, see A source discrepancy below). The PoseBusters set was not filtered for similarity to the training data (p. 497): the earlier cutoff keeps out the benchmark structures themselves, not similar proteins. In version 2, 187 of the 308 targets had a protein more than 95% identical in sequence to a training protein; success was not lower for the least similar targets (Extended Data Fig. 4c). AF3's default input is the protein sequence and the chemical identity of the ligand. Vina is a docking program, which places a ligand into a protein structure that is already given: here it was given the shape of the protein as solved in the complex with the ligand, and the pocket residues, information that would not be available in real use, as the authors say (p. 496). (Methods, SI §§6.1–6.5 and Extended Data Fig. 4.)

**Selected results from Extended Data Table 1.** Parentheses give the authors' 95% confidence intervals. The ligand endpoint is the percentage of predictions with pocket-aligned ligand RMSD < 2 Å. Interface LDDT and RNA LDDT are scores on a 0–100 scale. DockQ rows give the percentage of interfaces scoring > 0.23.

| Benchmark and endpoint | Evaluation unit | AF3 mean (95% CI) | Comparator mean (95% CI) |
|---|---|---|---|
| PoseBusters v1, ligand pose success | 428 targets for AF3 and Vina, 427 for RoseTTAFold All-Atom | 76.4% (72.1–80.3) | Vina, pocket specified, 52.3% (47.5–57.2). RoseTTAFold All-Atom, 42.0% (37.2–46.8). |
| PoseBusters v2, ligand pose success | 308 targets | 80.5% (75.6–84.8) | Vina, pocket specified, 59.7% (54.0–65.3) |
| Protein–RNA, interface LDDT | 25 structures | 39.4 (28.5–51.9) | RoseTTAFold2NA, 19.0 (15.6–23.2) |
| Protein–double-stranded DNA, interface LDDT | 38 structures | 64.8 (56.4–71.7) | RoseTTAFold2NA, 28.3 (20.7–37.5) |
| CASP15 RNA, RNA LDDT | 8 shared targets | 47.3 (41.7–55.2) | RoseTTAFold2NA, 35.5 (28.3–43.8). Best human-assisted entry, 54.5 (45.3–62.4). |
| All protein–protein, DockQ success | 1,064 interface clusters | 76.6% (74.0–78.9) | AlphaFold-Multimer v.2.3, 67.5% (64.7–70.1) |
| Protein–antibody, DockQ success | 65 interface clusters | 62.9% (51.4–73.5) | AlphaFold-Multimer v.2.3, 29.6% (19.6–40.4) |

PoseBusters v2 removed targets affected by crystal contacts. The AF3 figures in the table use the model without a specified pocket. For the pocket-informed variant, fine-tuned from a 30 September 2019 cut-off AF3 model (Methods), the corresponding AF3 percentages were 90.2% (87.0–92.8) on v1 and 93.2% (89.8–95.7) on v2. That variant is told which residues form the pocket, but, unlike Vina, not the solved protein structure. A pose can meet the distance threshold and still have incorrect chemistry. Extended Data Fig. 4e separates geometrical success from passing the PoseBusters validity checks. For v1, Fig. 1c reports $`P = 2.27 \times 10^{-13}`$ for the AF3–Vina comparison (two-sided Fisher's exact test).

**Reading across tasks.** The protein–nucleic acid comparison was restricted to systems below 1,000 residues and with one nucleic acid type, to match RoseTTAFold2NA's scope. The authors report ten available CASP15 RNA targets. The table's common comparison uses eight, and the authors withheld significance tests for this small RNA set. Most Fig. 1c results use the top confidence-ranked sample from five model seeds with five diffusion samples per AF3 seed. A model seed is the random starting number of one run of the same trained model, not a separately trained model. The protein–antibody comparison used 1,000 model seeds for each model. Its percentage describes the ranked result at that sampling budget. The authors name this among the limitations: for some targets, antibody–antigen complexes above all, the highest accuracy may need a large number of ranked predictions, at extra computing cost. (Fig. 1c caption, pp. 497–499, Methods and SI §6.5.)

**A source discrepancy.** On p. 497 the prose gives all-quality glycan success as 46.1% for single-residue glycans (167 clusters) and 42.1% for multi-residue glycans (131 clusters). Extended Data Table 1 prints 46.0% and 42.4% for those same denominators. The high-quality single-residue result is a separate row with 28 clusters. Both all-quality readings are retained here. For the PoseBusters model's training cut-off, p. 497 and the Methods PoseBusters paragraph give 30 September 2019, whereas the Methods training-regime paragraph and SI §5.2 give 30 September 2021.

## Figures

[figure-extract-deferred] The figures are not reproduced here. Source of every figure and table named below: Abramson et al. (2024), *Accurate structure prediction of biomolecular interactions with AlphaFold 3*, article and SI.

- **Figs. 1–2.** Figure 1 places predictions, benchmark comparisons and the flow of information through AF3 side by side. Figure 2 shows the Pairformer (a), the diffusion module (b), the training set-up for both the diffusion module and the confidence head (c) and the learning curves (d). Local and interface accuracy reach the figure's marked fraction of their initial-training maximum at different times.
- **Fig. 3.** Six selected structures illustrate the range of the model. In the human ribosomal example, SI §8.1 says the individual chains have high sequence identity to training examples, while their combination is novel. This is a different test from predicting unfamiliar individual chains.
- **Figs. 4–5.** Figure 4a groups observed accuracy by predicted confidence: its upper row concerns interfaces and its lower row uses chain-averaged pLDDT. Panels b to e show one example (PDB 7T82), coloured by pLDDT and by chain, with its DockQ scores and its PAE matrix. Figure 5 illustrates sensitivity to sampling, an error in handedness, a missed open conformation, apparent structure in a disordered region and overlapping chains.
- **Extended Data Figs. 1–4** cover disorder, learning curves, selected ligand predictions and the PoseBusters input and validity comparisons. **Extended Data Figs. 5–9** cover nucleic acids, modified residues, MSA depth and sampling, confidence for additional interface types, and the relationship between DockQ and interface LDDT. **Extended Data Table 1** provides the denominators and intervals for the results above.
- **Supplementary Figs. 1–2** show sequence-local attention among atoms and the MSA module. Supplementary Tables 1–8 document inputs, sampling, training, model selection and timing. Tables 9–15 define chemical-component lists and evaluation subsets.

## Key innovation

A joint structure can be learned at two levels of detail. The trunk reasons about relationships among tokens, while the diffusion module places individual atoms. This makes it possible to represent a nucleotide as one unit while reasoning about its neighbours and still predict the coordinates of its atoms alongside those of a ligand.

## Lineage

**Grew out of**

- [AlphaFold 2](src-alphafold2-2021.md) (`jumper2021alphafold`; method). For: AlphaFold 3 (AF3), a model that predicts the joint structure of complexes of nearly all molecular types present in the Protein Data Bank with a diffusion-based architecture. Kept: the overall plan: a large trunk that refines a picture of how all pairs of units relate, with the same triangle updates, followed by a part that outputs atom positions, and the confidence outputs. Changed: the evoformer is replaced by the simpler pairformer, the structure module by a diffusion module that works on raw atom coordinates, and the units (tokens) now cover all molecule types. “This is achieved by a substantial evolution of the AF2 architecture and training procedure (Fig. 1d) both to accommodate more general chemical structures and to improve the data efficiency of learning.” (PDF p. 1)
- Karras, 2022, Elucidating the design space of diffusion-based generative models (`karras2022edm`; method; no page here). For: AlphaFold 3 (AF3), a model that predicts the joint structure of complexes of nearly all molecular types present in the Protein Data Bank with a diffusion-based architecture. Kept: the way of training a diffusion model: a network learns to recover the true positions from positions with added noise. Changed: applied to the atom positions of molecular complexes and conditioned on the trunk; the loss is changed (alignment before the error is measured, heavier weights for nucleotides and ligands, extra terms for bonds and local distances). “Our diffusion training methodology largely follows \[29\]. With some notable differences, mostly to the loss.” (supplement, PDF p. 28)

**Source not named**

- The network inside the diffusion module: said to be based on 'a modern transformer' with several modifications, without a reference for the transformer.

**Led to**

- [RFdiffusion3](src-rfdiffusion3-2026.md) (method)

## Connections

- [src-alphafold2-2021](src-alphafold2-2021.md) (builds-on) AlphaFold 2: AlphaFold 3 is a further development of AlphaFold 2: it keeps the large trunk that works out how all parts relate in pairs, but simplifies its main block, produces the atom positions by a diffusion process, and covers more kinds of molecules than proteins.
- [src-dit-2023](src-dit-2023.md) (uses) DiT: In the network that removes the noise, AlphaFold 3 uses a variant of the adaptive layer normalisation that it credits to DiT. Through it, the trunk's description of each single token is fed in by adjusting how the layers scale and shift their values, while its description of token pairs enters through the attention scores.
- [diffusion-process](../concepts/diffusion-process.md) (applies) Diffusion process: The paper's model uses a diffusion process to predict the joint structure of complexes of molecules: it starts from random noise and removes the noise repeatedly until a final structure results.
- [src-ddpm-2020](src-ddpm-2020.md) (related) DDPM: The shared subject is making something new by removing noise step by step: AlphaFold 3 learns to recover true atom positions from noised ones, then turns random noise into a finished molecular structure by denoising it repeatedly.
- [attention](../concepts/attention.md) (related) Attention: AlphaFold 3 uses information about how pairs of parts relate to steer the flow of information through attention.
- [src-rfdiffusion3-2026](src-rfdiffusion3-2026.md) (led-to) RFdiffusion3: A later paper whose core contribution grew out of this one.
- [src-ai-drug-discovery-2026](src-ai-drug-discovery-2026.md) (later-work) Artificial intelligence in drug discovery: A later review that describes this work.
- [src-autonomous-science-agentic-ai-2026](src-autonomous-science-agentic-ai-2026.md) (later-work) Autonomous science with agentic AI: A later review that describes this work.
- [src-evo2-2026](src-evo2-2026.md) (later-work) Evo 2: A later paper that takes something from this work into its own.
- [src-multimodal-ai-virtual-cells-2026](src-multimodal-ai-virtual-cells-2026.md) (later-work) Multimodal AI for virtual cells: A later review that describes this work.
- [src-programmable-protein-design-2026](src-programmable-protein-design-2026.md) (later-work) Programmable design of functional proteins: A later paper that takes something from this work into its own.
- [src-prompteina-2026](src-prompteina-2026.md) (later-work) Prompteina: A later paper that takes something from this work into its own.
- [src-proto-2026](src-proto-2026.md) (later-work) Proto: A later paper that takes something from this work into its own.
- [src-s1-omni-2026](src-s1-omni-2026.md) (later-work) S1-Omni: A later paper that sets itself beside this work.

## Common confusions

- **Confidence and binding.** Figure 4 relates ipTM to agreement with a known experimental interface. Its calibration sample includes peptides and uses no homology filter. As a caution of this page: it does not measure the probability that two previously untested molecules bind, how strongly they bind, or an effect in patients.
- **Multiple structures and molecular motion.** Repeated predictions can give alternatives without recovering their physical frequencies. For cereblon, AF3 predicted a closed conformation both with and without the ligand, missing the experimentally observed open apo state (Fig. 5c).
- **Fine detail and chemical accuracy.** The authors still observed a 4.4% chirality violation rate (wrong handedness at an atom) in the PoseBusters benchmark despite penalizing such errors during ranking. Penalizing clashes during ranking reduced overlapping atoms but did not eliminate them; almost all that remained were in protein–nucleic acid complexes with more than 100 nucleotides and more than 2,000 residues in total. False order in disordered regions, which the paper calls hallucination, also occurs, although such regions are typically marked as very low confidence. A sharply drawn structure can therefore contain a chemically wrong or impossible detail. (Article pp. 497–498, Fig. 5b–e.)
- **Less alignment processing and alignment independence.** Proteins with shallow MSAs were predicted less accurately. Extended Data Fig. 7a shows a similar dependence on MSA depth for AF3 and AlphaFold-Multimer v.2.3.

## Glossary terms

- **Token** — the unit on which the trunk operates, either a standard residue or an individual atom depending on the component.
- **Pocket-aligned RMSD** — the root mean square deviation of ligand heavy-atom positions from the experimental pose after aligning the predicted and experimental binding pockets. Smaller values indicate closer agreement.
- **Interface LDDT (iLDDT)** — agreement between predicted and observed local distances across two interacting chains.
- **DockQ** — a score for the geometry of a protein–protein interface against a reference structure.
- **pLDDT** — AF3's predicted local accuracy per atom, evaluated relative to nearby polymer atoms.
- **PAE** — predicted positional error for one token when coordinates are aligned using another token's frame.
- **ipTM** — an interface confidence measure: a variant of pTM, the model's own estimate of how well the overall shape is predicted, that counts only pairs of tokens from different chains. Its chain-pair form assigns confidence to the relative placement of a specified pair of chains.

## Quotes

> “all information passes through the pair representation.” — Article p. 494, description of the MSA information entering Pairformer.

> “Only atoms in polymer chains.” — SI §4.3.1, one restriction on the neighbours used in the local accuracy target.

## Open Questions

- How well does an interface confidence score transfer to a collection of candidate pairs that includes genuine non-binders? The evaluation here starts with observed complexes.
- Which measurements could test whether a set of predicted structures covers the relevant conformations in solution, particularly when the bound and unbound structures differ?
