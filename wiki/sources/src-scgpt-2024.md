---
title: "scGPT: toward building a foundation model for single-cell multi-omics using generative AI"
type: source
tags: [transformer, self-supervised, single-cell, transcriptomics, multi-omics, transfer-learning]
created: 2026-11-29
last_updated: 2026-12-20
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
lineage: [ganin2015unsupervised]
audit_scope: facts-and-teaching
audited_on: 2026-12-18
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 553ac714 + Claude FIX-1, FIX-2, FIX-3): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all two chunks CLEAN, report _meta/audit-reports/2026-12-18-0142-src-scgpt-2024.md
cross_model_verified_on: 2026-12-18
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# scGPT: toward building a foundation model for single-cell multi-omics using generative AI (2024)

Haotian Cui and Chloe Wang contributed equally. Published online on 26 February 2024 in *Nature Methods*, volume 21, pp. 1470–1480. [Journal article](https://www.nature.com/articles/s41592-024-02201-0) · [PubMed 38409223](https://pubmed.ncbi.nlm.nih.gov/38409223/)

## TL;DR

If some gene expression measurements in a cell are hidden, what can the rest tell us about them? Cui and colleagues used that question to train scGPT on a human cell atlas. The resulting representations supported cell-type annotation, integration across studies and assays, prediction of expression changes, and exploration of gene relationships. On the perirhinal cortex dataset, the best integration method depended on whether the score rewarded preservation of cell types or removal of batch differences.

## 🎓 For the newcomer

- **Intuition.** Each cell supplies a list of gene names and measurements. Hide some measurements but leave the names visible. To estimate what is missing, the model must use the other genes measured in that cell. It learns a vector for each gene in context and a separate vector summarizing the cell.
- **Prerequisites.** [Self-attention](../concepts/self-attention.md) lets a model vary the weight it gives each observed gene. [Transfer learning](../concepts/transfer-learning.md) reuses what a model learned on one dataset when fitting it to another.
- **Analogy (epidemiology).** Imagine hiding one laboratory value in a cohort record and estimating it from the other recorded measurements. Repeating this across cohorts could teach the model about both physiology and differences between laboratories. Likewise, good expression reconstruction can preserve a sequencing-platform effect. Whether a cell embedding still separates technical batches needs its own check.
- **Why it mattered.** The paper tested how far one RNA pretraining task could carry across analyses with quite different outputs. A cell-type label, a position in a common atlas and a predicted change in gene expression each required a different evaluation.

## Background

An RNA assay measures many genes in the same cell. The order of the columns in the expression matrix has no biological counterpart to word order. Sequencing depth and protocol also affect count magnitudes. The whole-human pretraining collection drew on the CELLxGENE census release of 15 May 2023 and comprised 33 million human cells under non-disease conditions from 51 organs or tissues and 441 studies. Separate organ-specific and pan-cancer models were also examined. The normal-cell description applies to the whole-human collection (Fig. 1 and Methods, “Datasets”).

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

The myeloid result shows the practical cost of relying on overall accuracy when performance across cell types matters. The randomly initialized comparator in Supplementary Table 2 had four layers, so this comparison changes both pretraining and model capacity. In the distinct COVID-19 reference-mapping experiment, fine-tuned and frozen scGPT (the paper's "zero-shot" setting) achieved macro F1 of 0.547 and 0.468, respectively (Supplementary Table 1).

**Integration across batches and assays.** On the perirhinal cortex dataset, scGPT scored 0.899 on biological conservation (AvgBIO), 0.930 on batch mixing (AvgBATCH) and 0.911 overall. Harmony scored 0.890, 0.975 and 0.924, respectively. The published overall score weights AvgBIO by 0.6 and AvgBATCH by 0.4. On the paired RNA–chromatin PBMC dataset, scGPT's AvgBIO was 0.758, compared with 0.747 for scGLUE and 0.722 for Seurat v4. The authors marked batch-mixing scores as inapplicable for this single technical batch (Supplementary Tables 3–4 and Note 12.4).

**Expression changes and gene relationships.** On all held-out Replogle perturbations, the authors reported Pearson delta of 0.242 for scGPT, 0.154 for GEARS and 0.141 for linear regression. Each correlation compares predicted and observed mean expression changes across genes after subtracting the control profile, then the scores are averaged across conditions. Restricting the calculation to the top 20 differentially expressed genes changed scGPT's score to 0.464 (Supplementary Table 6 and Notes 9, 12.2). In a separate immune-cell analysis, gene groups constructed from the embeddings of scGPT fine-tuned on the immune human dataset and from coexpression yielded 15 shared Reactome pathways, with 22 unique to scGPT and six unique to coexpression at the reported clustering resolution. The authors write that these findings "demonstrate the superior ability of scGPT to capture intricate gene–gene connections". Pathway overlap and agreement with external binding data support hypotheses about regulation; establishing a direct regulatory effect would still require additional evidence (Figs. 5–6 and Supplementary Table 5).

**Limits on transfer.** The authors found improvements as pretraining data increased, with some annotation and mapping curves appearing to flatten after 3 million cells; on perturbation prediction the gain was marginal, with Pearson delta rising from 0.229 to 0.242 between 30,000 and 33 million pretraining cells. In the integration of the COVID-19 dataset, a model pretrained on 13 million brain cells trailed one pretrained on blood cells, with a similar dataset size, by 8%; the authors conclude that the whole-human model is "a versatile and reliable option for a wide range of applications". Technical effects can survive reconstruction training, and cell types underrepresented in the pretraining data may limit zero-shot applications. The authors add that "Evaluating the model is also complex, given the frequent absence of definitive biological ground truths and the variation in data quality". Cell-type labels derived from clustering and marker genes may favor linear and simple models, and the three Perturb-seq datasets had high ratios of uncaptured gene expression (84% for Adamson, 92% for Norman and 66% for Replogle). These are relevant limits when transferring the published results to a new atlas (Discussion and Supplementary Notes 4–5, 10).

## Figures

[figure-extract-deferred] Source for all figures below: Cui et al. (2024), *scGPT: toward building a foundation model for single-cell multi-omics using generative AI*.

| Main figure | What to read from it |
|---|---|
| Fig. 1 | Pretraining and fine-tuning, the input and masked-attention blocks, the organ composition of the atlas and a projection of a sampled subset of cells. |
| Fig. 2 | Reference and query annotations, confusion matrices, cell embeddings and classification performance. The aggregate score and the type-specific errors answer different questions. |
| Fig. 3 | Agreement between predicted and measured expression changes, and a separate retrieval evaluation for identifying the perturbation associated with a response. |
| Fig. 4 | Cell-type conservation and batch mixing in RNA and multi-omic integration. Supplementary Tables 3–4 give the corresponding metrics. |
| Fig. 5 | Networks and groups formed from gene embeddings and the overlap of their enriched pathways with a coexpression analysis. |
| Fig. 6 | How the authors compared attention patterns between cell states and assessed correspondence with external binding and pathway annotations. |

Supplementary Fig. 1 diagrams the attention mask. Supplementary Figs. 2–3 show cancer and organ-specific embeddings, Supplementary Fig. 4 shows annotated functional groups, and Supplementary Fig. 5 shows pretrained cell and gene embeddings. Supplementary Figs. 6–7 show integration colored by cell type and batch, respectively. Supplementary Fig. 8 compares pretraining tissues, Supplementary Fig. 9 examines inferred gene relationships, and Supplementary Fig. 10 varies expression binning. Supplementary Figs. 11–13 cover reference mapping, integration with frozen embeddings and pretraining dataset size.

## Key innovation

The model keeps a gene's identity visible while predicting its expression. A mask determines which other measurements it can consult, so it can learn from an unordered set and still use genes predicted in earlier rounds as context. Cell-level and gene-level tasks can then draw on different outputs of the same pretraining procedure.

## Lineage

**The Transformer, with no key recorded.** The paper states: “To enhance the modeling of large-scale single-cell sequencing data, we draw inspiration from the self-supervised pretraining workflow in NLG, in which the self-attention transformer has demonstrated great capability of modeling input tokens of words.” (p. 1471, citing ref. 17 after “transformer”). It also states: “We establish a unified generative pretraining workflow specifically for non-sequential omics data and adapt the transformer architecture to simultaneously learn cell and gene representations.” (p. 1471). That second sentence carries no citation. Elsewhere the paper describes the transformer as a part of the model: “The core model contains stacked transformer layers with multi-head attention” (p. 1471, citing ref. 17) and “We use the self-attention transformer” (Methods, “scGPT transformer”, citing refs. 17 and 57). Reference 17 is Vaswani et al. (2017), the [Transformer](src-transformer-2017.md) paper. The owner ruled on 2026-12-20 that these sentences give that work no `lineage` key. The ground put to the owner, for all the works ruled this way together, was that each is cited as a part, a comparator, data, a class of methods or an evaluation design. On this page's reading, the transformer is a part of the model: its stacked layers. The ruling decides only the sentences recorded for it (`_meta/decisions/0024` § Applied case, 2026-12-20).

**Geneformer, with no key recorded.** After describing Geneformer (ref. 27), the paper states: “Advancing beyond this, we envision the need to tailor a pretraining workflow for directly modeling the intricacies of non-sequential omics data and to extend its applicability to a broader spectrum of tasks.” (p. 1471). The owner ruled on 2026-12-20 that this sentence gives Theodoris et al. (2023), the [Geneformer](src-geneformer-2023.md) paper, no `lineage` key, on the ground given above. On this page's reading, Geneformer is a comparator: the sentence sets scGPT's aims against it. The ruling decides this sentence only (the same record).

**Builds on: Ganin and Lempitsky (2015; `ganin2015unsupervised`), by the owner's ruling.** Of scGPT's fine-tuning objective for domain adaptation via reverse back propagation (DAR), which reverses the gradients of a batch classifier, the Methods state: “This approach leverages insights from the robust domain-adaptation method proposed by Ganin and Lempitsky.” (citing ref. 66). Reference 66 is Ganin and Lempitsky, “Unsupervised domain adaptation by backpropagation” (ICML 2015). The owner ruled on 2026-12-20 that this sentence gives a `lineage` key for that work. The ground put to the owner was that the paper names one work as what inspired a design of its own, or calls its model an instantiation of that work's architecture. The sentence concerns this one fine-tuning objective, not scGPT as a whole. The ruling decides this sentence only (the same record).

**GPT-3 and GPT-4, with no key recorded.** The Introduction states that foundation models “have recently achieved unprecedented success across various fields, exemplified by DALL-E 2 and GPT-4 in computer vision and natural language generation (NLG)” (citing refs. 18–20) and, after a clause on Enformer (ref. 21), continues: “More interestingly, these generative pretrained models consistently outperform task-specific models trained from scratch. This indicates a task-agnostic understanding of knowledge in these domains, inspiring us to explore its adoption for single-cell omic research.” (p. 1470; citing refs. 22 and 23 after “scratch”, Gururangan et al. and Qiu et al.). The Methods (“Attention mask for generative pretraining”) name, as the second of the two main ways in which self-attention has been used in natural language processing to capture co-occurrence patterns among tokens, “(2) autoregressive generation with sequential prediction in causal transformer decoder models such as the OpenAI GPT series” (citing refs. 19 and 20), and state: “The generative pretraining used in OpenAI GPT-3 (ref. 19) and GPT-4 (ref. 20) uses a unified framework in which the model predicts the most-likely next token from a ‘prompt’ consisting of known input tokens.” and, two sentences later, “We believe that generative training can be beneficial to single-cell models in a similar manner.” On scGPT's attention mask they state: “This makes it challenging to apply the causal masking formulation from GPT models directly to single-cell data. To address this challenge, we developed a specialized attention-masking mechanism for scGPT that defines the order of prediction based on attention scores.” and “This approach reflects the causal masking design with next-token prediction in conventional transformer decoders by making sequential predictions in non-sequential single-cell data.” The abstract describes scGPT as “based on a generative pretrained transformer” (p. 1470), and the Results say of its attention mask and generative training pipeline: “This technique addresses the non-sequential nature of gene expression to adapt to the NLG framework of sequential prediction.” (p. 1471); neither carries a citation. Reference 19 is Brown, “Language models are few-shot learners” (NeurIPS 2020), and reference 20 is the OpenAI team's “GPT-4 technical report” (preprint, 2023). Read with “GPT models” and “the OpenAI GPT series” as a class of models, the attention-mask sentences name no individual work; read as referring to GPT-3 and GPT-4, they tie scGPT's attention mask to those two works. The generative-training sentence (“in a similar manner”) comes two sentences after, in the same passage as, the sentence that names GPT-3 (ref. 19) and GPT-4 (ref. 20) individually. The owner ruled on 2026-12-20 that these sentences give neither work a `lineage` key, on the ground given above for the Transformer. On this page's reading, the two works stand for a class of methods, generative pretraining with causal masking. The ruling decides these sentences only (the same record).

The Discussion states: “Building upon the success of self-supervised pretraining in language models, we adopted a similar approach in the single-cell domain to unravel complex biological interactions.” (p. 1479). The sentence cites no work, and its object is a line of research rather than a named work. The Methods name BERT and RoBERTa as examples of masked-token prediction. Supplementary Note 11 discusses other earlier single-cell transformers as well, among them scBERT and TOSICA.

**Led to.** The paper proposes spatial and multi-omic pretraining as future work. Its experiments here establish the RNA-pretraining results described above.

## Connections

- [Self-attention](../concepts/self-attention.md) explains how genes in one cell can supply context for each other. The mask constrains which measurements each query can use.
- [BERT](src-bert-2018.md) also learns from hidden inputs. BERT predicts token identity, while scGPT's pretraining predicts an expression value for a known gene.
- [Geneformer](src-geneformer-2023.md) trains transformer-based encoders “with genes ranked by expression levels” (p. 1471), a different way of representing expression from scGPT's within-cell bins.

## Common confusions

- **Cell annotation and diagnosis use different labels.** In the MS benchmark the target is the type of each query cell. A patient's diagnosis defines the query partition. The three cell types found only in that partition were excluded from the dataset.
- **scGPT's mask is neither GPT's causal mask nor BERT's masked tokens.** The authors describe two routes in language modeling: masked token prediction in encoders such as BERT, where randomly masked tokens are predicted, and autoregressive generation with sequential prediction in causal transformer decoders such as the OpenAI GPT series. In such decoders the mask hides later positions ([Self-attention](../concepts/self-attention.md)); “causal” here names only that ordering, not cause and effect. A cell has no “next gene”, so scGPT keeps every gene's identity visible and omits the expression values of the genes chosen as unknown; a gene being predicted attends only to the cell embedding, the known genes and itself. In generation, the unknown genes predicted with the highest confidence join the known set for the next round, which the authors present as reflecting the causal masking design of transformer decoders in non-sequential data (Methods, “Attention mask for generative pretraining”).
- **The paper's “zero-shot” mapping still needs a reference.** The paper calls scGPT used with its pretrained weights and no fine-tuning “zero-shot”; this page calls the same configuration frozen. In the vault's [zero-shot](../concepts/zero-shot.md) sense a model receives no task-specific examples, but scGPT's zero-shot reference mapping still uses annotated reference cells: the frozen embeddings avoid model fitting, and each query cell is assigned the cell type most frequent among its nearest reference cells (Supplementary Note 1). The paper also calls the pretrained gene embeddings of Fig. 5 zero-shot.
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
