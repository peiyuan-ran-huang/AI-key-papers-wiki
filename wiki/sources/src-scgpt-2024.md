---
title: "scGPT: toward building a foundation model for single-cell multi-omics using generative AI"
type: source
tags: [transformer, self-supervised, single-cell, transcriptomics, multi-omics, transfer-learning]
created: 2026-11-29
last_updated: 2026-11-29
status: draft
sources: [cui2024scgpt]
citation_key: cui2024scgpt
doi: 10.1038/s41592-024-02201-0
year: 2024
category: health-bio
architecture_family: transformer
paradigm: self-supervised
venue: Nature Methods
task: single-cell-representation-learning
key_innovation: "A transformer predicts withheld expression values without assuming a fixed gene order, learning representations of genes and whole cells that can be adapted to different single-cell tasks."
lineage: [vaswani2017attention]
---
> **Status: `draft` (has not passed the checks).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# scGPT: toward building a foundation model for single-cell multi-omics using generative AI (2024)

Haotian Cui and Chloe Wang contributed equally. Published online on 26 February 2024 in *Nature Methods*, volume 21, pp. 1470–1480. [Journal article](https://www.nature.com/articles/s41592-024-02201-0) · [PubMed 38409223](https://pubmed.ncbi.nlm.nih.gov/38409223/)

## TL;DR

If some gene expression measurements in a cell are hidden, what can the rest tell us about them? Cui and colleagues used that question to train scGPT on a human cell atlas. The resulting representations supported cell-type annotation, integration across studies and assays, prediction of expression changes, and exploration of gene relationships. The best method for combining studies depended on whether the score rewarded preservation of cell types or removal of batch differences.

## 🎓 For the newcomer

- **Intuition.** Each cell supplies a list of gene names and measurements. Hide some measurements but leave the names visible. To estimate what is missing, the model must use the other genes measured in that cell. It learns a vector for each gene in context and a separate vector summarizing the cell.
- **Prerequisites.** [Self-attention](../concepts/self-attention.md) lets a model vary the weight it gives each observed gene. [Transfer learning](../concepts/transfer-learning.md) reuses what a model learned on one dataset when fitting it to another.
- **Analogy (epidemiology).** Imagine hiding one laboratory value in a cohort record and estimating it from the other recorded measurements. Repeating this across cohorts could teach the model about both physiology and differences between laboratories. Likewise, good expression reconstruction can preserve a sequencing-platform effect. Whether a cell embedding still separates technical batches needs its own check.
- **Why it mattered.** The paper tested how far one RNA pretraining task could carry across analyses with quite different outputs. A cell-type label, a position in a common atlas and a predicted change in gene expression each required a different evaluation.

## Background

An RNA assay measures many genes in the same cell. The order of the columns in the expression matrix has no biological counterpart to word order. Sequencing depth and protocol also affect count magnitudes. The whole-human pretraining collection drew on CELLxGENE and comprised 33 million human cells under non-disease conditions from 51 organs or tissues and 441 studies. Separate organ-specific and pan-cancer models were also examined. The normal-cell description applies to the whole-human collection (Fig. 1 and Methods, “Datasets”).

## Method

**Representing a cell.** Each gene has an identifier. Nonzero expression measurements are grouped into bins within each cell, with a separate value for zero. The same bin therefore denotes relative abundance within a cell even when its count boundaries differ between cells. A gene representation combines its identity, expression when known and any applicable condition embedding. The final hidden state of the special `<cls>` token summarizes the cell. For integration, batch and assay identifiers can also enter the prediction head after the transformer (Methods, “Input embeddings” and “Representation for batch and modality”).

**Learning without a fixed gene order.** During pretraining the model receives nonzero genes, with some of their expression values withheld. Each gene being predicted can attend to itself, the cell token and genes with known values. The mask prevents it from using the other unknown genes. Training minimizes mean squared error on the withheld values. A gene prompt supplies observed expression values. A cell prompt supplies a cell embedding. During generation, confident predictions can join the known set for the next round. The whole-human model has 12 transformer blocks, eight attention heads per block and embedding dimension 512 (Methods, “Generative pretraining” and “Implementation details”, Supplementary Fig. 1).

**Reusing the representations.** A classifier learns from labelled reference cells for cell-type annotation. In a separate reference-mapping experiment, the nearest reference cells vote on each query cell's label, which permits evaluation with frozen pretrained weights. Multi-omic integration used a distinct four-block model that retained pretrained gene embeddings and reinitialized the other layers. This detail matters when interpreting transfer from RNA to paired RNA and chromatin or protein assays (Methods, “Implementation details”, Supplementary Note 1).

## Results

**Cell-type annotation.** The table gives cell-level scores for the fine-tuned classifier. Accuracy counts correct labels across cells. Macro F1 gives each cell type equal weight, which helps explain why performance looks different across the two columns (Fig. 2, Supplementary Table 2 and Note 12.1).

| Query dataset | Accuracy | Macro F1 | What was held out |
|---|---:|---:|---|
| Human pancreas | 0.968 | 0.718 | Three source studies supplied 4,218 query cells. The other two supplied 10,600 reference cells. |
| Multiple sclerosis | 0.856 | 0.703 | Healthy control samples supplied 7,844 reference cells. MS samples supplied 13,468 query cells after three query-only cell types were excluded. |
| Tumor-infiltrating myeloid cells | 0.642 | 0.346 | Six cancer types supplied the reference partition and three other cancer types supplied the query partition. |

The myeloid result shows the practical cost of relying on overall accuracy when performance across cell types matters. The randomly initialized comparator in Supplementary Table 2 had four layers, so this comparison changes both pretraining and model capacity. In the distinct COVID-19 reference-mapping experiment, fine-tuned and frozen scGPT achieved macro F1 of 0.547 and 0.468, respectively (Supplementary Table 1).

**Integration across batches and assays.** On the perirhinal cortex dataset, scGPT scored 0.899 on biological conservation (AvgBIO), 0.930 on batch mixing (AvgBATCH) and 0.911 overall. Harmony scored 0.890, 0.975 and 0.924, respectively. The published overall score weights AvgBIO by 0.6 and AvgBATCH by 0.4. On the paired RNA–chromatin PBMC dataset, scGPT's AvgBIO was 0.758, compared with 0.747 for scGLUE and 0.722 for Seurat v4. The authors marked batch-mixing scores as inapplicable for this single technical batch (Supplementary Tables 3–4 and Note 12.4).

**Expression changes and gene relationships.** On all held-out Replogle perturbations, the authors reported Pearson delta of 0.242 for scGPT, 0.154 for GEARS and 0.141 for linear regression. Each correlation compares predicted and observed mean expression changes across genes after subtracting the control profile, then the scores are averaged across conditions. Restricting the calculation to the top 20 differentially expressed genes changed scGPT's score to 0.464 (Supplementary Table 6 and Notes 9, 12.2). In a separate immune-cell analysis, gene groups constructed from scGPT embeddings and from coexpression yielded 15 shared Reactome pathways, with 22 unique to scGPT and six unique to coexpression at the reported clustering resolution. Pathway overlap and agreement with external binding data support hypotheses about regulation. Establishing a direct regulatory effect would require additional evidence (Figs. 5–6 and Supplementary Table 5).

**Limits on transfer.** The authors found improvements as pretraining data increased, with some annotation and mapping curves appearing to flatten after 3 million cells. They also found that a tissue-matched model could outperform a similarly sized model trained on a different tissue. Technical effects can survive reconstruction training, and underrepresented cell populations may be difficult to map with frozen weights. These are relevant limits when transferring the published results to a new atlas (Discussion and Supplementary Notes 4–5, 10).

## Figures

[figure-extract-deferred] The descriptions follow the published captions. Fig. 1 and the numeric rows of Supplementary Tables 2–3 were also inspected on annotation-hidden page renders. Raster export is deferred. Source for all figures below: Cui et al. (2024), *scGPT: toward building a foundation model for single-cell multi-omics using generative AI*.

| Main figure | What to read from it |
|---|---|
| Fig. 1 | Pretraining and fine-tuning, the input and masked-attention blocks, the organ composition of the atlas and a projection of a sampled subset of cells. |
| Fig. 2 | Reference and query annotations, confusion matrices, cell embeddings and classification performance. The aggregate score and the type-specific errors answer different questions. |
| Fig. 3 | Agreement between predicted and measured expression changes, and a separate retrieval evaluation for identifying the perturbation associated with a response. |
| Fig. 4 | Cell-type conservation and batch mixing in RNA and multi-omic integration. Supplementary Tables 3–4 give the corresponding metrics. |
| Fig. 5 | Networks and groups formed from gene embeddings and the overlap of their enriched pathways with a coexpression analysis. |
| Fig. 6 | How the authors compared attention patterns between cell states and assessed correspondence with external binding and pathway annotations. |

Supplementary Fig. 1 diagrams the attention mask. Figs. 2–3 show cancer and organ-specific embeddings, Fig. 4 shows annotated functional groups, and Fig. 5 shows pretrained cell and gene embeddings. Figs. 6–7 show integration colored by cell type and batch, respectively. Fig. 8 compares pretraining tissues, Fig. 9 examines inferred gene relationships, and Fig. 10 varies expression binning. Figs. 11–13 cover reference mapping, integration with frozen embeddings and pretraining dataset size.

## Key innovation

The model keeps a gene's identity visible while predicting its expression. A mask determines which other measurements it can consult, so it can learn from an unordered set and still use earlier predictions as context. Cell-level and gene-level tasks can then draw on different outputs of the same pretraining procedure.

## Lineage

**Builds on.** Cui et al. explicitly “adapt the transformer architecture” to learn cell and gene representations (p. 1471). The [Transformer](src-transformer-2017.md) is the architectural predecessor they cite in this account (ref. 17). Their modification is the attention mask for unordered expression measurements. The Discussion credits “the success of self-supervised pretraining in language models” collectively. The Methods discuss GPT-3 and GPT-4 as examples of generative pretraining, and BERT and RoBERTa as examples of masked-token prediction. Geneformer is the earlier single-cell approach against which the authors set out the difference in representation and task coverage.

**Led to.** The paper proposes spatial and multi-omic pretraining as future work. Its experiments here establish the RNA-pretraining results described above.

## Connections

- [Self-attention](../concepts/self-attention.md) explains how genes in one cell can supply context for each other. The mask constrains which measurements each query can use.
- [BERT](src-bert-2018.md) also learns from hidden inputs. BERT predicts token identity, while scGPT's pretraining predicts an expression value for a known gene.
- [Geneformer](src-geneformer-2023.md) is a related draft. Its ranked-gene representation and masked gene-identity task provide a useful comparison with scGPT's within-cell expression bins (p. 1471 and Supplementary Note 11).

## Common confusions

- **Cell annotation and diagnosis use different labels.** In the MS benchmark the target is the type of each query cell. A patient's diagnosis defines the query partition. The three cell types unique to that partition were excluded from scoring.
- **Zero-shot mapping still needs a reference.** Frozen embeddings avoid model fitting. Label transfer still requires annotated reference cells and a neighbor rule (Supplementary Note 1).
- **A cleanly mixed plot can hide a loss of biology.** Integration should preserve distinctions among cell types as well as align batches. The cortex example shows why the two scores deserve separate inspection.
- **Attention and causal regulation answer different questions.** An attention weight describes model behavior in context. Binding evidence or pathway enrichment can help prioritize investigation, while a causal effect is a separate experimental claim.

## Glossary terms

- **Cell embedding.** A vector summarizing a cell's measured expression in a form that can be compared with other cells.
- **Expression bin.** A within-cell category denoting relative RNA abundance. The count boundaries can vary between cells.
- **Reference mapping.** Assigning a query cell to an annotated reference using similarity in a shared representation.
- **Macro F1.** The mean of the F1 scores calculated separately for each cell type.
- **Mosaic multi-omics.** A collection in which different batches measure overlapping subsets of assays.

## Quotes

> “The number of bins controls the granularity of binned expression values.” — Supplementary Note 6, printed p. 10.

## Open Questions

- How well would frozen embeddings distinguish a rare cell population absent from the labelled reference?
- How much of the annotation improvement would persist against a randomly initialized comparator matched for depth and training budget?
- In a dataset where disease status and sequencing platform coincide, what independent information could show whether integration preserved a real disease-associated difference?

