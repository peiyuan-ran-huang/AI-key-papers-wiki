---
title: "Evolutionary-scale prediction of atomic-level protein structure with a language model"
type: source
tags: [protein-structure, language-modeling, self-supervision, metagenomics]
created: 2026-11-29
last_updated: 2026-12-20
status: cross-verified
sources: [lin2023esmfold]
citation_key: lin2023esmfold
doi: "10.1126/science.ade2574"
year: 2023
category: health-bio
architecture_family: hybrid
paradigm: self-supervised
task: protein-structure-prediction
venue: Science
key_innovation: "ESMFold turns the sequence representations of a pretrained protein language model into atomic coordinates without searching for related sequences at prediction time."
lineage: [rives2021biological]
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 27e3c0cf + Claude FIX-1, FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all two chunks CLEAN, report _meta/audit-reports/2026-12-17-2229-src-esmfold-2023.md
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Evolutionary-scale prediction of atomic-level protein structure with a language model (2023)

## TL;DR

Given one protein's amino acid sequence, ESMFold predicts where its atoms sit in three dimensions. A language model called ESM-2 first learns patterns across natural sequences. A second network learns to read structural information from those patterns. Removing the per-protein alignment search made it practical for Lin and colleagues to predict structures for over 617 million metagenomic sequences. Accuracy depended on the protein and on the benchmark (Figs. 1–3).

## 🎓 For the newcomer

- **Intuition.** A protein chain folds back on itself. Two residues far apart along the chain can become neighbors in space. Across evolution, a change at one site can constrain which residues work at another. Learning to guess a hidden amino acid from the visible ones gives ESM-2 a reason to learn these dependencies. ESMFold learns how they relate to positions in space by training on structures.
- **Prerequisites.** [Self-supervised learning](../concepts/self-supervised-learning.md) explains where the training targets for missing residues come from. [Self-attention](../concepts/self-attention.md) explains how a residue can draw information from distant positions in the same chain.
- **Analogy (epidemiology).** Imagine a model trained to fill gaps in longitudinal records. The patterns it learns could later help a second model predict an outcome in patients with just one record history each. The second stage would still need examples with outcome labels. Here the pretraining examples are protein sequences and the second-stage labels describe three-dimensional structures.
- **Why it mattered.** Earlier high-accuracy pipelines searched for relatives of each query protein and aligned their sequences. ESMFold shifted some of that work into pretraining shared across queries. Its speed made a structural atlas possible. Its confidence scores help a reader decide which predictions warrant closer inspection (Figs. 2–3).

## Background

A multiple sequence alignment (MSA) places corresponding positions in related proteins in columns. Patterns of variation across those columns provide clues to which residues interact. AlphaFold2 and RoseTTAFold use those clues when predicting a new structure. Lin et al. asked how much could be recovered from one sequence at prediction time if a model had already learned from many protein families (article pp. 1–3).

## Method

**Learn from sequences.** ESM-2 is a family of encoder-only transformers. Its masked-language objective asks it to recover amino acids at randomly chosen positions (15%) using the surrounding sequence. The paper reports exposure to approximately 65 million unique sequences during training. It compares models from 8 million to 15 billion parameters. The language model receives sequence supervision from the hidden residues themselves (Eq. 1 and SM A.1.1, A.2).

**Test what the representations contain.** The authors first read out residue contacts by fitting a logistic regression to attention maps with 20 proteins. They separately fitted an equivariant coordinate predictor to frozen language-model representations using experimentally determined structures. These probes ask how much structure a trained readout can recover. A contact compares a pair of residues, whereas an atomic structure specifies coordinates throughout the chain (Fig. 1 and SM A.2.1, A.3.3).

**Build the full predictor.** ESMFold uses the frozen **3B** ESM-2 model. A learned mixture of its layer representations feeds a trunk of **48 folding blocks**. Each block updates information about individual residues and residue pairs. A structure module converts the representations into atomic coordinates, and recycling lets the network revise the prediction. The folding head learned from individual experimental chains and high-confidence AlphaFold2 predictions. A query requires a single sequence and uses no MSA or structural template. Thus the page's self-supervised label describes ESM-2 pretraining, while the full predictor combines that encoder with a structure-supervised head (Fig. 2A and SM A.1.2, A.3.1).

## Results

**Scaling the language model.** At 270K training updates, validation perplexity fell from **10.45** for 8M parameters to **6.37** for 15B. Long-range contact precision among the top $`L`$ pairs increased from **0.16** to **0.54**, where $`L`$ is sequence length. For the 15B coordinate readout, the main text reports TM-scores of **0.72** on CAMEO and **0.55** on CASP14. These are probe results. The full ESMFold results below use the 3B encoder (Fig. 1, article p. 4 and Table S1).

**Predicting held-out structures.** The authors tested on 194 CAMEO proteins from April–June 2022 and 51 publicly released CASP14 targets. The structural training set had a May 2020 cutoff. Mean TM-score measures agreement with an experimental fold, with higher values indicating closer agreement (Fig. 2B, SM A.1.3 and Table S4).

| Evaluation set | Targets | ESMFold | AlphaFold2 | RoseTTAFold |
|---|---:|---:|---:|---:|
| CAMEO, all | 194 | 0.83 | 0.88 | 0.82 |
| CAMEO, easy | 97 | 0.90 | 0.93 | 0.89 |
| CAMEO, medium | 89 | 0.79 | 0.86 | 0.76 |
| CAMEO, hard | 8 | 0.45 | 0.62 | 0.49 |
| CASP14 | 51 | 0.68 | 0.85 | 0.81 |

CAMEO's pooled score reflects its case mix. Half its targets were classified as easy, and only eight as hard. AlphaFold2's average advantage was larger on CASP14. As a separate control, removing the MSA from AlphaFold2 reduced its mean TM-scores to 0.41 on CAMEO and 0.38 on CASP14. The authors call this an artificial setting because AlphaFold2 was not specifically trained for single-sequence input (Fig. 2B and article p. 5).

**What improved accuracy, and at what cost?** In an eight-block ablation model, the CAMEO baseline was **0.74 LDDT**. Removing the language model gave **0.58** and removing the folding trunk gave **0.66** (article p. 5 and Fig. S3). On one NVIDIA V100, a 384-residue protein took **14.2 seconds**, six times faster than a single AlphaFold2 model in this comparison. The network timing excludes CPU search for MSAs and templates and the 5x from the default ensemble of models used by AlphaFold2. The speed advantage varies with length (SM A.3.4 and Fig. S2).

**Checking confidence against a reference.** On CAMEO proteins with pLDDT > 0.7, ESMFold achieved 0.83 LDDT and AlphaFold2 achieved 0.85 LDDT against experimental structures. In a separate sample of approximately 4000 metagenomic sequences, ESMFold pLDDT correlated with the LDDT of ESMFold predictions to AlphaFold2 predictions (Pearson $`r = 0.79`$). Only the CAMEO comparison used experimental structures of the target proteins as its reference (article pp. 5–6 and Figs. 2C, 3A).

**Reading the atlas.** The authors predicted structures for MGnify90 sequences of length 20 to 1024, covering 99% of the database. Approximately 225 million predictions met both high-confidence cutoffs, mean pLDDT > 0.7 and pTM > 0.7. In a random sample of **1 million high-confidence predictions**, **12.6% (125,765 proteins)** had no PDB match at a TM-score threshold of 0.5. Extrapolating that fraction to the high-confidence set gave the authors' estimate of approximately 28 million structurally distant predictions. The count depends on the reference database and search threshold. Experimental confirmation of a previously unknown fold is a different question (Figs. 3–4, article pp. 6–7 and SM A.4.2).

## Figures

[figure-extract-deferred] Figure export is deferred. Descriptions use the authors' captions and supplementary text.

- **Fig. 1** follows residue contact prediction and coordinate readout as ESM-2 grows. Individual proteins improve at different model sizes. For target T1056 the final RMSD label in panel F is 2.7 Å, while the main text on article p. 4 gives 2.6 Å. The two readings are left distinct.
- **Fig. 2** shows the model, benchmark means, confidence calibration, and examples of success and failure. The upper example in panel D is labeled T1057, also named in the caption. Article p. 5 refers to panel D while discussing T1076. The benchmark table above uses panel B.
- **Fig. 3** separates the atlas-wide confidence distribution from the high-confidence sample used to study structural and sequence similarity. Its calibration panel compares two models' predictions on metagenomic sequences. Fig. 2C compares predictions with experimental structures on CAMEO.
- **Fig. 4** shows selected metagenomic predictions in two groups. In panel A, six predictions (table S2) are each shown with the AlphaFold2 prediction and with the nearest PDB structure that Foldseek found by TM-score. The article cites panel A and table S2 for examples of high-confidence predictions with TM-score < 0.5 to known protein structures (article p. 7). Panels B and C show two predictions that agree well with experimental structures in the PDB while having low sequence identity to any sequence in UniRef90. They illustrate how similarity in structure can persist when similarity in sequence is hard to detect.
- **Figs. S1–S4** show language-model training curves, inference timing, component ablations and DockQ scores for AlphaFold-Multimer and ESMFold predictions of chain pairs. **Figs. S5–S8** cover confidence and perplexity, an example of masked inference, comparison between two predictors on structurally remote cases, and proteins with few known relatives.
- **Tables S1–S5** give the language-model comparisons, the selected metagenomic examples, model settings across scales, benchmark results by difficulty, and the ESM-2 architecture and training-data ablations, respectively.

Source: Lin et al. (2023), *Evolutionary-scale prediction of atomic-level protein structure with a language model*, Figs. 1–4, supplementary Figs. S1–S8 and Tables S1–S5.

## Key innovation

The reusable computation is learning evolutionary patterns across many sequences. The query-specific computation translates those patterns into a fold using one sequence. Scaling the sequence model improved what a structural probe could recover. The trained folding head made the faster route practical across a database, while the benchmark results show where an explicit alignment retained an accuracy advantage.

## Lineage

**Relations the paper describes.** ESM-2 revises the earlier ESM-1b architecture (Rives et al., ref. 14), including its positional encoding and dropout. Its encoder uses the BERT-style masked objective. ESMFold simplifies the AlphaFold2 Evoformer block to accept single-sequence features and retains the equivariant structure module (SM A.2.3–4 and A.3.1).

**Builds on: ESM-1b (Rives et al., ref. 14; `rives2021biological`), by the owner's ruling.** The article states: “Relative to our previous generation model ESM-1b, ESM-2 introduces improvements in architecture, training parameters, and increases computational resources and data” (article p. 1). The supplementary materials state: “In ESM-2, we have made multiple small modifications to ESM-1b with the goal of increasing the effective capacity.” (SM A.2.4). SM A.2.3 cites ref. 14 for ESM-1b. The owner ruled on 2026-12-20 that these sentences give a `lineage` key. The ground put to the owner was that the paper says it improves on, extends or evolves its own named predecessor. The ruling decides these sentences only (`_meta/decisions/0024` § Applied case, 2026-12-20).

**BERT, the Transformer and AlphaFold2, with no key recorded.** For the language model, the supplementary materials state: “We use a BERT (25) style encoder only transformer architecture (23) with modifications.” (SM A.2.3). For the folding trunk, they state: “For the folding block we simplify the Evoformer block used in AlphaFold2.” and “Other operations in the Evoformer block are kept the same.” (SM A.3.1). For training: “For training ESMFold, we follow the training procedure outlined in Jumper et al. (12).” (SM A.1.2). The owner ruled on 2026-12-20 that these sentences give Devlin et al. (BERT, ref. 25), Vaswani et al. (the Transformer, ref. 23) and Jumper et al. (AlphaFold2, ref. 12) no `lineage` key. The ground put to the owner, for all the works ruled this way together, was that each is cited as a part, a comparator, data, a class of methods or an evaluation design. On this page's reading, each supplies parts: an encoder architecture, the folding block and the training procedure. The ruling decides only the sentences recorded for it (`_meta/decisions/0024` § Applied case, 2026-12-20).

**Led to.** Within the paper, ESMFold enabled the ESM Metagenomic Atlas. The article establishes this application directly.

## Connections

- [AlphaFold2](src-alphafold2-2021.md) supplies the structural architecture adapted in ESMFold, predicted structures for training, and a comparator evaluated with its own MSA and template search.
- [BERT](src-bert-2018.md) gives a familiar example of predicting hidden tokens from both directions. Here the tokens are amino acids.
- [Self-attention](../concepts/self-attention.md) connects sequence positions and supplies the attention maps evaluated in the contact probe.

## Common confusions

- **Single sequence at inference and evolutionary information.** The new query does not require an alignment search. Patterns learned across protein families during pretraining still inform its prediction. For the alignment-based route the paper compares against, see [AlphaFold2](src-alphafold2-2021.md).
- **Predicted confidence and observed accuracy.** pLDDT estimates local agreement and pTM estimates global fold agreement. A benchmark TM-score uses a reference structure. In the atlas, a high confidence value can be assigned even when an experimental structure for that sequence is unavailable. [AlphaFold2](src-alphafold2-2021.md) also reports pLDDT and pTM.
- **Perplexity and confidence.** Perplexity measures how surprising a sequence is to ESM-2. The paper uses pseudo-perplexity for an individual protein. pLDDT is produced by the folding model. Both were associated with accuracy on held-out proteins (SM A.2.2 and Fig. S5).
- **Prediction agreement and validation.** Two models can predict similar coordinates for the same sequence. That agreement is informative, but it leaves experimental validation open, particularly when AlphaFold2 predictions also contributed to ESMFold's training data.

## Glossary terms

- **MSA** — an alignment that places corresponding residues of related sequences in the same columns.
- **Long-range P@L** — the fraction of the top $`L`$ predicted long-range contacts that are correct for a chain of length $`L`$. Long-range pairs are at least 24 residues apart in sequence (SM A.2.1).
- **TM-score** — a measure of global structural agreement on a scale from 0 to 1. The paper uses 0.5 as a threshold for the correct fold.
- **LDDT** — local distance difference test, a measure of agreement around residues. The prefix in pLDDT denotes a predicted score.
- **Metagenomic sequence** — a sequence identified from genetic material sampled from a community of organisms.

## Quotes

> “No templates are used in ESMFold.” — SM A.3.1, p. 5.

> “Language model parameters are frozen for training ESMFold.” — SM A.3.1, p. 5.

## Open Questions

- How well would atlas confidence thresholds transfer to proteins with few known relatives and no experimental structure? Fig. S8 tests a small held-out orphan set. Fig. S7 addresses agreement with a second predictor in a different sample.
- How much of the estimated structural novelty would persist as the PDB grows or more sensitive comparisons become available? The reported estimate uses a subsample and a dated reference collection (SM A.4.2).
