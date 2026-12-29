---
title: "scGPT: toward building a foundation model for single-cell multi-omics using generative AI"
type: source
tags: [transformer, self-supervised, single-cell, transcriptomics, multi-omics, transfer-learning]
created: 2026-11-29
last_updated: 2026-12-29
status: cross-verified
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
lineage: [vaswani2017attention, brown2020gpt3, openai2023gpt4]
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# scGPT: toward building a foundation model for single-cell multi-omics using generative AI (2024)

Haotian Cui and Chloe Wang contributed equally. Published online on 26 February 2024 in *Nature Methods*, volume 21, pp. 1470–1480. [Journal article](https://www.nature.com/articles/s41592-024-02201-0) · [PubMed 38409223](https://pubmed.ncbi.nlm.nih.gov/38409223/)

## TL;DR

If some gene expression measurements in a cell are hidden, what can the rest tell us about them? Cui and colleagues used that question to train scGPT on a human cell atlas. The resulting representations supported cell-type annotation, integration across studies and assays, prediction of how expression changes after a gene is perturbed (switched down or up in an experiment), and exploration of gene relationships. When RNA data from more than one batch were integrated, fine-tuned scGPT had the highest overall score on two of three datasets; on the third, from the perirhinal cortex of the brain, Harmony scored highest.

## 🎓 For the newcomer

- **Intuition.** Each cell supplies a list of gene names and measurements. Hide some measurements but leave the names visible. To estimate what is missing, the model must use the other genes measured in that cell. It learns a vector for each gene in context and a separate vector summarizing the cell.
- **Prerequisites.** [Self-attention](../concepts/self-attention.md) lets a model vary the weight it gives each observed gene. [Transfer learning](../concepts/transfer-learning.md) reuses what a model learned on one body of data for another dataset or task. The learned weights are either adjusted on the new data (fine-tuning) or used as they are.
- **Analogy (epidemiology).** Imagine hiding one laboratory value in a cohort record and estimating it from the other recorded measurements. Repeating this across cohorts could teach the model about both physiology and differences between laboratories. Likewise, good expression reconstruction can preserve a sequencing-platform effect. Whether a cell embedding still separates technical batches needs its own check.
- **Why it mattered.** The paper tested how far one RNA pretraining task could carry across analyses with quite different outputs. A cell-type label, a position in a common atlas and a predicted change in gene expression each required a different evaluation.

## Background

An RNA assay measures many genes in the same cell. The order of the columns in the expression matrix has no biological counterpart to word order. Sequencing depth and protocol also affect count magnitudes. The whole-human pretraining collection drew on the CELLxGENE census release of 15 May 2023 and comprised 33 million human cells under non-disease conditions from 51 organs or tissues and 441 studies. Separate organ-specific and pan-cancer models were also examined. The normal-cell description applies to the whole-human collection (Fig. 1 and Methods, “Datasets”).

## Method

**Representing a cell.** Each gene has an identifier. Nonzero expression measurements are grouped into bins within each cell, with a separate value for zero. The same bin therefore denotes relative abundance within a cell even when its count boundaries differ between cells. For the perturbation task the authors used log-transformed values instead of bins. A gene representation combines its identity, expression when known and any applicable condition embedding. The final hidden state of the special `<cls>` token summarizes the cell. For integration, batch and assay identifiers can also enter the prediction head after the transformer (Methods, “Input embeddings” and “Representation for batch and modality”).

**Learning without a fixed gene order.** During pretraining the model receives nonzero genes, with some of their expression values withheld. At most 1,200 genes of a cell enter at a time; if a cell has more nonzero genes, 1,200 are drawn at random at each iteration. Each gene being predicted can attend to itself, the cell token and genes with known values. The mask prevents it from using the other unknown genes. Training minimizes mean squared error on the withheld values. A gene prompt supplies observed expression values. A cell prompt supplies a cell embedding. During generation, confident predictions can join the known set for the next round. The whole-human model has 12 transformer blocks, eight attention heads per block and embedding dimension 512 (Methods, “Generative pretraining” and “Implementation details”, Supplementary Fig. 1).

**Reusing the representations.** A classifier learns from labelled reference cells for cell-type annotation. In a separate reference-mapping experiment, the nearest reference cells vote on each query cell's label, which permits evaluation with frozen pretrained weights. Multi-omic integration used a distinct four-block model that retained pretrained gene embeddings and reinitialized the other layers. So what is carried over from RNA to data that combine RNA with chromatin or protein measurements is the gene embeddings, not the whole pretrained network (Methods, “Implementation details”; for reference mapping, Supplementary Note 1). To reduce batch effects, a fine-tuning objective called domain adaptation via reverse back propagation (DAR) uses a separate classifier that predicts the sequencing batch of each cell, and reverses the gradients within the model: the signal that would improve this classifier is turned round, so that the model learns to describe cells in a way that does not give their batch away (Methods). The authors say that this leverages insights from the domain-adaptation method of Ganin and Lempitsky (2015).

## Results

**Cell-type annotation.** The table gives cell-level scores for the fine-tuned classifier. Accuracy counts correct labels across cells. Macro F1 gives each cell type equal weight, which helps explain why performance looks different across the two columns (Fig. 2, Supplementary Table 2 and Note 12.1).

| Query dataset | Accuracy | Macro F1 | What was held out |
|---|---:|---:|---|
| Human pancreas | 0.968 | 0.718 | Three source studies supplied 4,218 query cells. The other two supplied 10,600 reference cells. |
| Multiple sclerosis | 0.856 | 0.703 | Healthy control samples supplied 7,844 reference cells. MS samples supplied 13,468 query cells after three query-only cell types were excluded. |
| Tumor-infiltrating myeloid cells | 0.642 | 0.346 | Six cancer types supplied the reference partition and three other cancer types supplied the query partition. |

On all three datasets the fine-tuned model scored above two other transformer methods, TOSICA and scBERT, on every metric reported. The same table holds an scGPT trained from scratch, without pretraining, which had only four layers instead of 12 (Supplementary Table 2). Two remarks of this page, not of the paper: a comparison with that model changes both pretraining and model capacity; and the myeloid result shows the practical cost of relying on overall accuracy when performance across cell types matters. In the distinct COVID-19 reference-mapping experiment, fine-tuned and frozen scGPT (the paper's "zero-shot" setting) achieved macro F1 of 0.547 and 0.468, respectively (Supplementary Table 1).

**Integration across batches and assays.** Fine-tuned scGPT was tested against scVI, Seurat and Harmony on three RNA datasets, each made up of two or more batches. It had the highest overall score on COVID-19 (0.642; next scVI, 0.637) and on PBMC 10k, a set of blood immune cells (0.862; next Harmony, 0.846), but not on the third. On this perirhinal cortex dataset, fine-tuned scGPT scored 0.899 on biological conservation (AvgBIO), 0.930 on batch mixing (AvgBATCH) and 0.911 overall. Harmony scored 0.890, 0.975 and 0.924, respectively; Seurat (0.913 overall) was also just above scGPT. The published overall score weights AvgBIO by 0.6 and AvgBATCH by 0.4. On the paired RNA–chromatin PBMC dataset (10x Multiome), the AvgBIO of fine-tuned scGPT was 0.758, compared with 0.747 for scGLUE and 0.722 for Seurat v4. The authors marked batch-mixing scores as inapplicable for this single technical batch (Supplementary Tables 3–4 and Note 12.4).

**Expression changes and gene relationships.** A perturbation is here an experimental change to the activity of one or two genes in a cell. The model was fine-tuned on some perturbations and then predicted the effect of others that it had not seen; all three datasets come from one leukemia cell line, K562, so the test is about new perturbations, not new cell types. On all held-out Replogle perturbations, the authors reported Pearson delta of 0.242 for fine-tuned scGPT, 0.154 for GEARS and 0.141 for linear regression; scGPT also scored highest on the other two datasets, Adamson and Norman. Each correlation compares predicted and observed mean expression changes across genes after subtracting the control profile, then the scores are averaged across conditions. Restricting the calculation to the top 20 differentially expressed genes changed scGPT's score to 0.464 (Supplementary Table 6 and Notes 9, 12.2). In a separate immune-cell analysis, gene groups constructed from the embeddings of scGPT fine-tuned on the immune human dataset and from coexpression yielded 15 shared Reactome pathways, with 22 unique to scGPT and six unique to coexpression at the reported clustering resolution. The authors write that these findings "demonstrate the superior ability of scGPT to capture intricate gene–gene connections" (Fig. 5 and Supplementary Table 5). A caution of this page, not of the paper: pathway overlap (Fig. 5) and agreement with external binding data (Fig. 6) support hypotheses about regulation; establishing a direct regulatory effect would still require additional evidence.

**Limits on transfer.** The authors found improvements as pretraining data increased, with some annotation and mapping curves appearing to flatten after 3 million cells. All the models compared had the same number of parameters, and the authors hypothesize that a larger model would improve further even at 33 million cells; they leave that test to future work. On perturbation prediction (Replogle dataset, fine-tuned models) the gain was marginal, with Pearson delta rising from 0.229 to 0.242 between 30,000 and 33 million pretraining cells. In the integration of the COVID-19 dataset, a model pretrained on 13 million brain cells trailed one pretrained on blood cells, with a similar dataset size, by 8%. The authors take this to show how important it is that the cell types and tissues seen in pretraining (the "cellular context") match the target data, and add that, while considering this context is essential, the whole-human model is "a versatile and reliable option for a wide range of applications". Pretraining does not itself remove batch effects, so what the paper calls "zero-shot" use, that is, use without fine-tuning, could be constrained on datasets with substantial technical variation; it may also work less well for cell types underrepresented in the pretraining data. The authors add that "Evaluating the model is also complex, given the frequent absence of definitive biological ground truths and the variation in data quality". Cell-type labels derived from clustering and marker genes may favor linear and simple models, and the three Perturb-seq datasets had high ratios of uncaptured gene expression (84% for Adamson, 92% for Norman and 66% for Replogle) (Results, “Scaling and in-context effects in transfer learning”; Discussion; Supplementary Notes 4–5, 10). In this page's reading, these limits matter when the published results are carried over to a new atlas.

## Figures

[figure-extract-deferred] The figures are not reproduced here. Source of every figure named below, main and supplementary: Cui et al. (2024), *scGPT: toward building a foundation model for single-cell multi-omics using generative AI*.

| Main figure | What to read from it |
|---|---|
| Fig. 1 | Pretraining and fine-tuning, the input and masked-attention blocks, the organ composition of the atlas and a projection of a sampled subset of cells. |
| Fig. 2 | Annotated against predicted cell types, the cancer types in the myeloid reference and query partitions, confusion matrices, cell embeddings and classification performance. The aggregate score and the type-specific errors answer different questions. |
| Fig. 3 | Agreement between predicted and measured expression changes, and a separate retrieval evaluation for identifying the perturbation associated with a response. |
| Fig. 4 | Cell types after RNA and multi-omic integration; batch mixing is shown only for the mosaic multi-omic dataset (panel d). Supplementary Fig. 7 shows the batches of the RNA datasets, and Supplementary Tables 3–4 give the metrics. |
| Fig. 5 | Networks and groups formed from gene embeddings and the overlap of their enriched pathways with a coexpression analysis. |
| Fig. 6 | How the authors compared attention patterns between cell states and assessed correspondence with external binding and pathway annotations. |

Supplementary Fig. 1 diagrams the attention mask. Supplementary Figs. 2–3 show cancer and organ-specific embeddings, Supplementary Fig. 4 shows annotated functional groups, and Supplementary Fig. 5 shows pretrained cell and gene embeddings. Supplementary Figs. 6–7 show integration colored by cell type and batch, respectively. Supplementary Fig. 8 compares pretraining tissues, Supplementary Fig. 9 examines inferred gene relationships, and Supplementary Fig. 10 varies expression binning. Supplementary Figs. 11–13 cover reference mapping, integration with frozen embeddings and pretraining dataset size.

## Key innovation

The model keeps a gene's identity visible while predicting its expression. A mask determines which other measurements it can consult, so it can learn from an unordered set and still use genes predicted in earlier rounds as context. Cell-level and gene-level tasks can then draw on different outputs of the same pretraining procedure.

## Lineage

**Grew out of**

- [Transformer](src-transformer-2017.md) (`vaswani2017attention`; method). For: single-cell foundation model scGPT. Kept: stacked transformer blocks with multi-head self-attention over a set of input tokens. Changed: tokens are genes with binned expression values and conditions; genes have no word order, so a specially designed attention mask sets the order in which values are predicted; cell and gene representations are learned together. “adapt the transformer architecture to simultaneously learn cell and gene representations” (PDF p. 2)
- [GPT-3](src-gpt-3-2020.md) (`brown2020gpt3`; idea). For: unified generative pretraining workflow specifically for non-sequential omics data. Kept: generative pretraining that predicts unknown tokens from a prompt of known ones, step by step. Changed: causal next-token masking is replaced by an attention mask that lets genes, which have no order, be predicted from known genes or from a cell embedding. “The generative pretraining used in OpenAI GPT-3 (ref. 19) and GPT-4 (ref. 20) uses a unified framework in which the model predicts the most-likely next token from a ‘prompt’ consisting of known input tokens.” (PDF p. 13)
- OpenAI, 2023, GPT-4 technical report (`openai2023gpt4`; idea; no page here). For: unified generative pretraining workflow specifically for non-sequential omics data. Kept: generative pretraining that predicts unknown tokens from a prompt of known ones. Changed: causal next-token masking is replaced by an attention mask for genes without an order. “The generative pretraining used in OpenAI GPT-3 (ref. 19) and GPT-4 (ref. 20) uses a unified framework in which the model predicts the most-likely next token from a ‘prompt’ consisting of known input tokens.” (PDF p. 13)

**Source not named**

- fine-tuning for each task with training goals of its own: no source is named for the procedure as a whole; the paper gives a reference for only two of the goals, one of them the domain adaptation.
- learning cell and gene representations simultaneously: presented as its own step, no source named.

## Connections

- [src-gpt-3-2020](src-gpt-3-2020.md) (builds-on) GPT-3: scGPT carries over to gene expression the pretraining idea it describes for GPT-3 and GPT-4: predicting what is unknown from a prompt of known inputs. Because genes in a cell have no order, it replaces GPT's next-word masking with its own attention mask.
- [src-transformer-2017](src-transformer-2017.md) (builds-on) Transformer: scGPT adapts the Transformer to cells: genes take the place of words, and stacked transformer layers learn representations of genes and of whole cells together. A specially designed attention mask deals with the fact that genes have no order.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: The scGPT model is trained with the Adam optimiser, a gradient-based algorithm for optimising an objective function.
- [src-bert-2018](src-bert-2018.md) (uses) BERT: scGPT encodes its input with a self-attention transformer, for which it cites BERT beside the original Transformer paper. It also names BERT as an example of training a model by hiding random pieces of text and having it predict them.
- [src-flashattention-2022](src-flashattention-2022.md) (uses) FlashAttention: scGPT uses the accelerated implementation of self-attention from FlashAttention, because a cell can bring far more genes as input than the texts for which transformers are commonly used.
- [src-geneformer-2023](src-geneformer-2023.md) (compares-with) Geneformer: scGPT names Geneformer as earlier work in the same direction, trained on genes ranked by expression level, and sets itself apart by a pretraining made for data without an order. Its authors add that Geneformer probed cell states by computer simulation (in silico), but did not demonstrate the prediction of perturbation responses or multi-omic integration.
- [self-attention](../concepts/self-attention.md) (applies) Self-attention: scGPT uses self-attention to capture how the genes of one cell interact. Its specially designed attention mask lets a gene whose value is to be predicted attend only to what is already known of the cell and to itself.
- [single-cell-foundation-model](../concepts/single-cell-foundation-model.md) (applies) Single-cell foundation model: The paper builds a single-cell foundation model: it is first trained on a very large collection of single cells and can then be adapted to a range of different tasks.
- [src-aging-biology-benchmark-2026](src-aging-biology-benchmark-2026.md) (later-work) Open benchmark for AI in aging biology: A later paper that mentions this work.
- [src-biomedical-world-models-2026](src-biomedical-world-models-2026.md) (later-work) World models for biomedicine: A later review that describes this work.
- [src-multimodal-ai-virtual-cells-2026](src-multimodal-ai-virtual-cells-2026.md) (later-work) Multimodal AI for virtual cells: A later review that describes this work.
- [src-omicos-2026](src-omicos-2026.md) (later-work) OmicOS: A later paper that takes something from this work into its own.
- [src-transcriptformer-2026](src-transcriptformer-2026.md) (later-work) TranscriptFormer: A later paper that sets itself beside this work.
- [src-uce-2026](src-uce-2026.md) (later-work) UCE: A later paper that sets itself beside this work.

## Common confusions

- **Cell annotation and diagnosis use different labels.** In the MS benchmark the target is the type of each query cell. A patient's diagnosis defines the query partition. The three cell types found only in that partition were excluded from the dataset.
- **scGPT's mask is neither GPT's causal mask nor BERT's masked tokens.** The authors describe two main routes in natural language processing: masked token prediction in encoders such as BERT, where randomly masked tokens are predicted, and autoregressive generation with sequential prediction in causal transformer decoders such as the OpenAI GPT series. In such decoders the mask hides later positions ([Self-attention](../concepts/self-attention.md)); “causal” here names only that ordering, not cause and effect. A cell has no “next gene”, so scGPT keeps every gene's identity visible and omits the expression values of the genes chosen as unknown; a gene being predicted attends only to the cell embedding, the known genes and itself. In generation, the unknown genes predicted with the highest confidence join the known set for the next round, which the authors present as reflecting the causal masking design of transformer decoders in non-sequential data (Methods, “Attention mask for generative pretraining”).
- **The paper's “zero-shot” mapping still needs a reference.** The paper calls scGPT used with its pretrained weights and no fine-tuning “zero-shot”; this page calls the same configuration frozen. In the vault's [zero-shot](../concepts/zero-shot.md) sense a model is applied to a task without task-specific training examples. scGPT's zero-shot reference mapping trains nothing either, but it still needs annotated reference cells: each query cell is assigned the cell type most frequent among its nearest reference cells (Supplementary Note 1). The paper also calls the pretrained gene embeddings of Fig. 5 zero-shot.
- **A cleanly mixed plot can hide a loss of biology.** Integration should preserve distinctions among cell types as well as align batches. In the cortex example the two averages rank scGPT and Harmony differently, although the gap in biological conservation is small (0.899 and 0.890), so the two scores deserve separate inspection.
- **Attention and causal regulation answer different questions.** An attention weight describes model behavior in context. Binding evidence or pathway enrichment can help prioritize investigation, while a causal effect is a separate experimental claim. This caution is the page's own; the authors read the attention scores as showing how much one gene affects others.

## Glossary terms

- **Cell embedding.** A vector summarizing a cell's measured expression in a form that can be compared with other cells.
- **Expression bin.** A within-cell category denoting relative RNA abundance. The count boundaries can vary between cells.
- **Reference mapping.** Assigning a query cell to an annotated reference using similarity in a shared representation.
- **Macro F1.** The mean of the F1 scores calculated separately for each cell type.
- **Perturbation.** An experimental change to a cell, here to the activity of one or two of its genes.
- **Mosaic multi-omics.** A collection in which different batches measure overlapping subsets of assays.

## Quotes

> “The number of bins controls the granularity of binned expression values.” — Supplementary Note 6, printed p. 10.

## Open Questions

- How well would frozen embeddings distinguish a rare cell population absent from the labelled reference?
- How much of the annotation improvement would persist against a randomly initialized comparator matched for depth and training budget?
- In a dataset where disease status and sequencing platform coincide, what independent information could show whether integration preserved a real disease-associated difference?
