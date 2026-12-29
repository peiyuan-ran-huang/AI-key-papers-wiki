---
title: Transfer learning enables predictions in network biology
type: source
tags: [transformer, self-supervised, transfer-learning, single-cell, transcriptomics, cardiomyopathy]
created: 2026-11-29
last_updated: 2026-12-29
status: cross-verified
sources: [theodoris2023geneformer]
citation_key: theodoris2023geneformer
doi: 10.1038/s41586-023-06139-9
year: 2023
venue: Nature
category: health-bio
architecture_family: transformer
paradigm: self-supervised
task: single-cell-gene-and-cell-classification
key_innovation: "A transformer learns the identities of masked genes from ranked single-cell expression profiles, yielding context-dependent representations that transfer to gene and cell classification with limited labelled data."
lineage: [devlin2019bert]
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Transfer learning enables predictions in network biology (2023)

## TL;DR

Geneformer learns by guessing the identities of genes hidden in a single cell’s ranked expression profile, so the same gene can have different representations in different cell states. Theodoris and colleagues fine-tuned it to predict gene dosage sensitivity and to distinguish heart disease states. They knocked out four model-nominated genes in a cardiac microtissue model and report improved contractile stress, a measure of tissue function, for two of them (PLN and GSN); clinical benefit remains an open question.

## 🎓 For the newcomer

- **Intuition.** A gene expressed alongside heart-muscle genes provides different clues from the same gene expressed in another tissue. Geneformer learns which genes tend to occupy which ranks together. A smaller labelled study can reuse that knowledge to ask a specific question.
- **Prerequisites.** A single-cell transcriptome measures RNA abundance in one cell. [Self-attention](../concepts/self-attention.md) lets each gene use information from other genes in the list. A learned [embedding](../concepts/embedding-space.md) represents a gene in that context as a vector of numbers.
- **Analogy.** In epidemiology, an elevated measurement can be more informative when judged against its usual range. Geneformer similarly gives weight to expression that is unusually high for that gene. It ranks genes within a cell using a corpus reference for each gene. Those ranks convey relative expression, while a clinical reference interval answers a different question.
- **Why it mattered.** Large amounts of single-cell data exist that carry no label for a given task. [Self-supervised](../concepts/self-supervised-learning.md) training made those cells useful before researchers chose the downstream task. The paper tests that transfer against models trained on the smaller task-specific data and follows selected predictions into a functional experiment.

## Background

A transcriptional change in diseased tissue can reflect an upstream regulator, a downstream response or the mixture of cells sampled. Geneformer uses single-cell profiles to model the context of an expressed gene. Its training set, Genecorpus-30M, assembled **29,900,531** human single-cell transcriptomes from **561** datasets. **27,406,217** cells passed the authors’ filters. The Methods say that only droplet-based platforms were included and describe exclusions for malignant cells and immortalized cell lines. Supplementary Table 1 lists individual datasets, organs, platforms, filtering metrics, cell totals and sources. For 16 datasets it gives the platform sci-RNA-seq3, which, as background knowledge of this page, labels cells by repeated pooling and splitting and not in droplets; the article does not comment on this. Summing the table’s two cell-count columns across all dataset rows reproduces both totals. [Nature article](https://www.nature.com/articles/s41586-023-06139-9) · [PubMed record](https://pubmed.ncbi.nlm.nih.gov/37258680/)

## Method

1. **Encode a cell.** Normalize counts for sequencing depth. For each detected gene, scale expression by its non-zero median normalized expression across quality-filtered corpus cells. Order the genes within the cell by this scaled value and reuse the original gene-specific reference for new data. A widely abundant housekeeping gene can fall in rank and a gene characteristic of the cell state can rise. The ordering loses information about the absolute distances between expression values. The vocabulary comprised 25,424 protein-coding or miRNA genes, plus padding and masking tokens (Methods, rank value encoding).
2. **Learn without task labels.** Mask 15% of the genes in each profile and predict the gene identity at each masked position from the remaining genes. The mask hides gene identities and does not restrict attention: the model uses full dense self-attention across its input. The encoder has six layers, four attention heads per layer, 256 embedding dimensions and a feed-forward size of 512. Its input length of 2,048 fully represented 93% of the corpus rank encodings (Fig. 1 and Methods).
3. **Transfer to a labelled question.** Initialize a classifier with the pretrained weights and fit it to gene labels or cell labels. Supplementary Table 2 identifies the class, training data and frozen layers for the listed tasks. For dosage sensitivity, four layers were frozen, so their pretrained weights stayed fixed during [fine-tuning](../concepts/fine-tuning.md). The authors used the same fine-tuning hyperparameters across the listed tasks and consider the model’s maximum predictive potential likely underestimated. The cardiomyopathy classifier had its own hyperparameter tuning and froze two layers. A gene embedding depends on other genes in its cell. Averaging the gene embeddings gives a cell representation. Most embedding analyses used the penultimate layer. Disease modelling used the final layer of its fine-tuned model (Methods and Supplementary Methods).
4. **Interpret a change in the model.** In silico deletion removes a gene from a cell’s rank value encoding, and in silico activation moves a gene to the front. The authors measured how such a perturbation altered gene or cell embeddings. For their simulated reprogramming and differentiation of cells they caution that it models only the first step of the change, because the rest of the cell’s ranked list stays as it was (Supplementary Methods). For cardiomyopathy, the reference states were mean embeddings from training cardiomyocytes. A gene became a candidate therapeutic target only if perturbing it in cardiomyocytes from one cardiomyopathy shifted cell embeddings significantly towards the non-failing state, compared with perturbing random genes, and also away from the other cardiomyopathy’s state. Establishing an effect on contraction required a separate functional assay (Fig. 6, Methods and Supplementary Methods).

## Results

| Question | Evidence and unit of evaluation | Reported result |
|---|---|---|
| Can the model identify dosage-sensitive transcription factors? | 10,000 random single-cell profiles for fine-tuning. Fivefold cross-validation held out gene labels. | Fig. 2a gives ROC AUC **0.91 ± 0.02** for Geneformer and **0.75 ± 0.08** for the support vector machine trained on ranks. The figure labels the spread as standard error. The Methods call the gene-classification summaries standard deviation. The article leaves this discrepancy unresolved. |
| Does the model distinguish regulatory roles with limited tissue-specific data? | Fig. 4d and Supplementary Table 2 use **884 endothelial cells** from healthy or dilated aortas to distinguish central from peripheral genes in the NOTCH1-dependent network. | Fig. 4d reports AUC **0.74 ± 0.05** and labels the spread as standard error, subject to the same Methods discrepancy. This is a gene-classification task. The cell count describes the profiles used for fine-tuning. |
| Do disease-state predictions transfer to cells from held-out people? | Training used 93,589 cardiomyocytes (9 non-failing, 11 hypertrophic and 9 dilated donors). Evaluation used 39,006 cardiomyocytes (4, 4 and 2 donors, respectively), split by patient. | Fig. 6b reports **90% accuracy, 82% precision and 87% recall**. Supplementary Methods describe equal weighting of classes. The predictions were made for cardiomyocytes from held-out donors. |
| Did predicted candidates affect tissue function? | Fig. 6g measured contractile stress, force per unit area, in engineered cardiac microtissues derived from induced pluripotent stem cells in which one of the two copies of the titin gene carries a truncating mutation, one that cuts the protein short (TTN+/−), a model of dilated cardiomyopathy. | Four targets that Geneformer had predicted for this disease were knocked out. The authors report improvement for PLN and GSN relative to the control condition (control n = 22, PLN n = 22, GSN n = 7 experimental replicates), and Fig. 6g marks only these two with an asterisk. ESRRG (n = 9) and HMGB1 (n = 11) carry no asterisk, and the article’s text reports no improvement for them. The caption reports Wilcoxon testing with false-discovery-rate correction and P < 0.05. These are microtissue replicates. |

The dosage-sensitivity comparison separates the value of pretraining from merely choosing a transformer: Fig. 2a also tests unpretrained attention models, including a six-layer model with the same architecture. In the heart study, splitting by patient kept each donor’s cells together. The reported accuracy describes classification across the three cell classes in this evaluation. The number of independent held-out people was ten.

## Figures

[figure-extract-deferred] Figure files are deferred. The descriptions below use the article’s captions. Source: Theodoris et al. (2023), *Transfer learning enables predictions in network biology*.

- **Figs. 1–3.** Fig. 1 follows a cell from rank encoding through pretraining and fine-tuning. Fig. 2 tests dosage sensitivity, the size and diversity of the pretraining set, and a microtissue prediction. Fig. 3 tests promoter chromatin states and transcription factors with different ranges of action.
- **Figs. 4–6.** Fig. 4 tests two classifications of genes in endothelial cells: central versus peripheral genes in the NOTCH1-dependent network (a) and genes activated by NOTCH1 versus non-targets (b). For the first one, panels c and d vary the amount and the relevance of the training data. Panel e shows that in 20% of the pretrained model’s attention heads transcription factors received more attention than other genes (P < 0.05 after correction for multiple testing); the text says that this was examined in aortic endothelial cells. Fig. 5 compares changes in gene embeddings after in silico deletion of GATA4 alone, TBX5 alone or both, for known targets and comparison genes. Fig. 6 separates classification in held-out cells, predicted shifts in disease state, and measured contraction in microtissues.
- **Extended Data Figs. 1–4.** The panels address the training strategy and masking controls (1), context and technical variability (2), context dependence of NOTCH pathway genes (3), and cell embeddings and transfer across platforms (4). The authors caution that Geneformer was not designed specifically for batch integration (Supplementary Methods).
- **Extended Data Figs. 5–10.** These cover multiclass cell-type prediction in separate tissues (5 and 6, with the embedding dimensions that distinguish lung cell types in 6g), dosage and other task evaluations (7), chromatin and regulatory-network benchmarks (8), NOTCH1-network classification, attention analyses and in silico deletion of GATA4 and TBX5 (9), and cardiomyopathy embeddings and target analyses (10).

## Key innovation

Geneformer uses a large unlabelled corpus twice. First it supplies a gene-specific reference for constructing each ranked input. Then it supplies the many contexts in which the encoder learns to reconstruct a masked gene. The resulting representations can answer gene-level and cell-level questions with different labels. Predicting the identity of a masked gene is a pretraining task that can be generated from the observed data themselves.

## Lineage

**Grew out of**

- [BERT](src-bert-2018.md) (`devlin2019bert`; method). For: Geneformer, a context-aware, attention-based deep learning model pretrained on single-cell transcriptomes. Kept: The masked learning objective is kept: parts of the input are hidden, and the model learns by predicting them from the rest. Changed: The hidden parts are genes: the model predicts which gene belongs in each hidden position from the remaining genes of the same cell. “Pretraining was accomplished using a masked learning objective, which has been shown in other informational fields \[1,2\] to improve generalizability of the foundational knowledge learned during pretraining” (PDF p. 3)

**Line of research**

- Transfer learning by pretraining on large general data and fine-tuning on small task data, credited in one sentence to natural language understanding (Vaswani et al. 2017; Devlin et al. 2019) and computer vision (He et al. 2016).

**Source not named**

- the in silico deletion approach: the paper says that it designed it and gives no source.
- the rank value encoding of transcriptomes, the input form of Geneformer: 'We developed', no source given.

## Connections

- [src-bert-2018](src-bert-2018.md) (builds-on) BERT: Geneformer applies the masked training known from BERT to single cells: some genes in each cell's activity profile are hidden, and the model learns to predict them from the genes that remain visible.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: Geneformer uses Adam with a correction to weight decay to adjust its weights during training.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: Geneformer is made of the Transformer's encoder units, which use self-attention to learn which inputs matter most in each context. The inputs are not words but the genes of one cell, ranked by their expression relative to the whole training collection.
- [single-cell-foundation-model](../concepts/single-cell-foundation-model.md) (applies) Single-cell foundation model: Geneformer is a model of this kind: it is trained once, without labels, on a large collection of single-cell expression profiles and is then fine-tuned for many different biological questions for which only few data exist.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: Geneformer places genes in a learned space that reflects their context. It measures the effects of simulated changes by tracking shifts in gene and cell representations.
- [src-ai-proteomics-2026](src-ai-proteomics-2026.md) (later-work) AI proteomics: A later review that describes this work.
- [src-multimodal-ai-virtual-cells-2026](src-multimodal-ai-virtual-cells-2026.md) (later-work) Multimodal AI for virtual cells: A later review that describes this work.
- [src-omicos-2026](src-omicos-2026.md) (later-work) OmicOS: A later paper that takes something from this work into its own.
- [src-perturbation-proteomics-vcm-2026](src-perturbation-proteomics-vcm-2026.md) (later-work) Perturbation proteomics-based virtual cell model: A later paper that takes something from this work into its own.
- [src-scgpt-2024](src-scgpt-2024.md) (later-work) scGPT: A later paper that sets itself beside this work.
- [src-transcriptformer-2026](src-transcriptformer-2026.md) (later-work) TranscriptFormer: A later paper that sets itself beside this work.
- [src-uce-2026](src-uce-2026.md) (later-work) UCE: A later paper that sets itself beside this work.

## Common confusions

- **Cells and patients answer different sampling questions.** The test set contained many cardiomyocytes from ten people. Interpreting the result as diagnostic accuracy for ten patients would change both the unit of analysis and the endpoint.
- **Attention and causation require different evidence.** An attention weight describes how the model combines information. An embedding shift describes its response to an altered input. A controlled tissue experiment measures what happens in that biological system.
- **Corpus size has two denominators.** Genecorpus-30M names the assembled collection. Only cells passing quality filtering were used downstream.
- **Masked training targets differ between single-cell models.** Geneformer predicts which gene is masked. [scGPT](src-scgpt-2024.md) predicts an expression value for a known gene, and [UCE](src-uce-2026.md) predicts whether a queried gene was expressed in the cell.

## Glossary terms

- **Rank value encoding** — an ordered list of detected genes after scaling each gene’s expression by its corpus reference.
- **Contextual gene embedding** — the vector assigned to a gene given the other genes expressed in the same cell.
- **In silico perturbation** — a computational change to a cell’s rank value encoding: removing a gene (deletion) or moving it to the front (activation).
- **Dosage sensitivity** — susceptibility to a change in the number of copies of a gene.
- **Contractile stress** — force per unit area generated by a cardiac microtissue.

## Quotes

> “the model was pretrained for three epochs.” — Methods, Geneformer pretraining and performance optimization.

> “Samples were randomly assigned as training or out-of-sample data by patient” — Supplementary Methods, disease modelling, p. 8.

## Open Questions

- How well would the heart classifier transfer to a different clinical cohort if performance were measured at the patient level?
- Which changes in an embedding reliably predict a measurable functional effect across independent tissue preparations?
- How much predictive information is lost when exact transcript counts are replaced by ranks in settings with reliable absolute expression measurements?
