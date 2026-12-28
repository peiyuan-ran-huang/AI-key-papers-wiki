---
title: "Single-cell foundation models and the idea of a virtual cell"
type: concept
tags: [single-cell, transcriptomics, foundation-model, virtual-cell, self-supervised, transfer-learning, health-bio]
created: 2026-12-23
last_updated: 2026-12-28
status: cross-verified
sources: [theodoris2023geneformer, cui2024scgpt, rosen2026uce, pearce2026transcriptformer, youngblut2026scbasecount, bunne2024virtualcell, ramadurai2026virtualcells, stelzer2026biology]
audit_scope: facts-and-teaching
audited_on: 2026-12-28
audited_by: paper-audit-v0.30.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-28
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Single-cell foundation models and the idea of a virtual cell

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages (the eight in `sources:`). Facts and numbers come from those pages. A sentence marked *this page's reading* is a grouping or comparison made here, not a statement of any paper. A sentence marked *general background* is standard knowledge that the cited pages use without defining it. This page explains research papers. It gives no laboratory instructions and no clinical advice.

## In short

A single-cell foundation model is trained on measurements from millions of single cells. Part of each cell's data is hidden or held back, and the model learns to predict it from the rest. Nobody has to label the cells for this. What comes out is a list of numbers for each cell, and in some models for each gene in its cell. Later analyses can use these numbers.

A **virtual cell** is a further aim: a model that simulates a cell, or at least predicts how it would change, for example after a drug or a change to a gene. A foundation model may be one part of it. The term has a broad and a narrow sense (see below). In the broad sense, it is a simulator of cells across many conditions and scales. None of the eight pages used here reports a finished one, and only four of them discuss the idea: the 2024 Perspective, the 2026 review, the opinion paper and the UCE page (*this page's reading*). In the narrow sense, which the 2026 review uses, any model that predicts the response to a change counts, even a simple one. A good description of cells as they were measured is not yet a reliable prediction of what happens when someone intervenes.

## 🎓 For the newcomer

- **Intuition.** What kind of cell it is shows in which genes it switches on and how strongly. A single-cell experiment measures how much RNA of each gene is found in one cell. The measurement is incomplete, so a zero need not mean that a gene is switched off (*general background*). In three data sets used in the scGPT paper, 66%, 84% and 92% of gene expression was not captured. If you hide some of this information, the other genes in the cell give clues about it. A model that plays this guessing game on millions of cells learns which genes tend to go together.
- **Words about models.** *Pretraining* is the first, broad round of training on a very large collection. *Fine-tuning* then fits the pretrained model to the data of one task. A *foundation model* is a broadly pretrained model that can be adapted to later tasks. The *weights* of a model are the numbers inside it that training adjusts (*general background*). A model is *frozen* when its trained weights are used as they are. The scGPT, UCE and TranscriptFormer papers call this use *zero-shot*. An *embedding* is a list of numbers that stands for a cell or a gene, so that cells can be compared with each other.
- **Words about the biology.** A *perturbation* is a change made to a cell, such as a drug or the removal of a gene. A *batch* is a group of cells that were prepared and measured together (*general background*). A *batch effect* is a technical difference between batches or between data sets that can hide the biology.
- **What to know first.** [self-supervised-learning](self-supervised-learning.md) explains training without labels. [embedding-space](embedding-space.md) explains what lists of numbers can and cannot show. [transfer-learning](transfer-learning.md), [fine-tuning](fine-tuning.md) and [zero-shot](zero-shot.md) explain how a trained model is used again. [self-attention](self-attention.md) explains how each item in a list, such as a word, can use information from the others. In the models here the items are genes.
- **Analogy (an analogy, not an identity).** The [scGPT](../sources/src-scgpt-2024.md) page compares the training with a cohort record: hide one laboratory value and estimate it from the other recorded values. It gives the limit too. A model trained like this on several cohorts could learn differences between laboratories as well as physiology, so whether technical differences remain in the embedding needs its own check.
- **Why it matters.** A small labelled study can reuse what a model has learned from millions of cells without labels. The authors of [Geneformer](../sources/src-geneformer-2023.md) tested this against models that were trained only on the smaller data of each task. One task was to recognise genes for transcription factors (proteins that control other genes) that are sensitive to a change in the number of gene copies. Scored on genes held out in turn, the area under the ROC curve was 0.91 for Geneformer and 0.75 for a support vector machine, a classical method, trained on the ranks (*general background*: 0.5 is chance and 1 is perfect).

## How a cell becomes model input

All four models below use the [transformer](../sources/src-transformer-2017.md), a network design that is also used for language. A sentence has a word order. The genes in a table of measurements have no such order, so the authors had to choose a way to write down a cell. The models also differ in what they predict.

| Model | How a cell is written down | What the model predicts in training | Training cells |
|---|---|---|---|
| [Geneformer (2023)](../sources/src-geneformer-2023.md) | A ranked list of genes. Each gene's value is first corrected for how deeply the cell was sequenced and divided by that gene's median value in the collection (zeros left out), then the genes are put in order | Which gene stands at a hidden place in the list (15% of the genes are hidden) | 27,406,217 human cells after filtering, of 29,900,531 collected |
| [scGPT (2024)](../sources/src-scgpt-2024.md) | Gene names, each with its value put into a bin (low to high) within that cell | The hidden value of a gene whose name is known | 33 million human cells, not from disease conditions (the whole-human model) |
| [UCE (2026)](../sources/src-uce-2026.md) | A sample of the active genes, in which strongly expressed genes are drawn more often, sorted by their place on the chromosomes. Each gene is described by the protein it makes, using numbers from ESM-2, a separate protein language model (a model trained on protein sequences as others are on text) | For a given gene: was it expressed in this cell, yes or no | More than 36 million cells from eight species |
| [TranscriptFormer (2026)](../sources/src-transcriptformer-2026.md) | Genes with their counts, in random order. Genes are described by ESM-2, as in UCE but with a smaller version | The next gene and its count, given the genes so far | 57 million human cells, or 110 million from five species, or 112 million from twelve species (three versions) |

The collections were put together and filtered in different ways. The numbers of cells describe the collections and do not rank the models.

Three points help to read the table.

- **At least three of the four ways lose something.** Ranks lose the distances between values. Bins give relative amounts within one cell. The UCE authors say that sampling genes "means that some fine-grained quantitative variation is lost".
- **Proteins allow a comparison between species.** A fly gene and a human gene have different names, but the proteins they make can be compared. UCE and TranscriptFormer can therefore take in cells of species that were not in their training.
- **Some models can generate and some only describe.** TranscriptFormer models genes and counts together. It can be given some genes as a starting point, and it then returns probabilities for the next gene. Its authors call this *prompting*; nobody types a question. The prompting experiments used the human-only version. scGPT can fill in unknown values step by step. UCE gives an embedding and does not generate.

The authors of UCE and TranscriptFormer call their models foundation models. scGPT's title says "toward building a foundation model". Geneformer's title speaks of transfer learning, and the TranscriptFormer page lists it among the earlier single-cell foundation models.

## Where the training cells come from

scGPT, UCE and TranscriptFormer all drew on one curated collection, CELLxGENE. A larger pool of raw data lies in public sequence archives, but its descriptions are inconsistent, and studies process their data differently.

[scBaseCount](../sources/src-scbasecount-2026.md) is a data collection and not a model. Software agents based on language models search an archive and fill in the descriptions, and one standard process counts the RNA again from the raw data. At the time of writing its authors reported more than 502 million cells from 27 organisms.

The authors also trained the same type of cell model twice, once on 214 million human cells from scBaseCount and once on 134 million from CELLxGENE. The first scored higher on all five evaluations listed on the source page. When both models were trained on the same source files, they performed about equally. The authors conclude that the improvement "was driven mainly by the increased number of cells rather than uniform processing". The source page adds two limits. The result does not show a gain for every cell model, and in the three classification tests the test cells were split off at random within a condition, not by donor.

Three limits matter for a reader from epidemiology.

- **The cells are not a random sample.** The scBaseCount release focuses on data from one technology, 10x Genomics, and its authors acknowledge systematic biases in cell types. The UCE page says that its training data lean towards mammals, especially human and mouse, and certain tissues. The scGPT page names cell types that are underrepresented in the training data as a possible limit for use without fine-tuning.
- **Disease labels can belong to the study and not to the person.** The scBaseCount page gives this warning: a disease named in a study description can be attached to the controls of that study as well.
- **Cells are not people.** One donor gives many cells. In Geneformer's heart study, the test set had 39,006 heart muscle cells from ten people.

## What was tested

### Used as they are, or trained further

**Further training (fine-tuning).** Geneformer was fine-tuned to sort heart muscle cells into three groups: non-failing heart, hypertrophic and dilated cardiomyopathy. On cells from the ten people who were not in the training data, accuracy was 90%, precision 82% and recall 87%. *Precision* is the share of the cells given a label that truly belong to it, and *recall* is the share of the cells of a group that are found (*general background*). These figures are for cells and not for the diagnosis of ten patients.

**No further training.** UCE was tested on Tabula Sapiens v.2, a human collection held out from its training. The measure was the quality of the embedding: do cell types stay apart, and do batches mix? The paper reports that UCE was 13.9% better overall than Geneformer, the next-best of the methods used without further training, and slightly better than two methods that use labels and are fitted to each data set. TranscriptFormer's authors used the same collection for another test: a simple classifier was trained on the frozen embeddings to name the cell type, and the scores were averaged over 26 tissues. The version trained on five species reached a macro F1 of 0.910. The human-only version and UCE both reached 0.906. In a smaller test by the same authors on the same human collection, each model was trained on 5.2 million cells. There, training on human cells alone did better than training on cells from human, mouse, frog, zebrafish and fly (0.887 against 0.874). These are not quite the five species of the version above, which has a roundworm in place of the frog. *Macro F1* is a classification score that gives every cell type equal weight; its best possible value is 1 (*general background* for the last point). The two papers use different measures, so the 13.9% and the F1 values cannot be combined. The UCE authors also say that UCE "does not replace traditional batch effect correction".

**From one species to another.** The TranscriptFormer authors also carried cell-type labels between nine vertebrate species, in cells of the testis. Averaged over the species, the version trained on five species reached an F1 of 0.480 and UCE 0.377. This is the TranscriptFormer authors' own test.

**The same model both ways.** In one scGPT experiment, each cell from COVID-19 data was given a cell type by comparison with labelled reference cells. The label is the type of cell and not the disease status. The macro F1 was 0.547 with fine-tuning and 0.468 with the frozen model.

**What other evaluations found.** The 2026 review by [Ramadurai and Banerjee](../sources/src-multimodal-ai-virtual-cells-2026.md) reports that scGPT and Geneformer, used without further training, did not consistently beat other tools, such as scVI, Harmony and principal component analysis, for grouping cells and removing batch effects. The review also says that the models frequently predict better once they are fine-tuned.

### Predicting the effect of a change

This is the test that comes closest to the virtual cell (*this page's reading*).

- **scGPT's own result.** On held-out gene perturbations from one data set (Replogle), the authors report a correlation of 0.242 between predicted and measured changes. The comparison methods had 0.154 (GEARS) and 0.141 (linear regression). These values are over all genes. Over the 20 genes that changed most, scGPT's value was 0.464. A larger training collection helped little here: going from 30,000 to 33 million cells moved the correlation from 0.229 to 0.242.
- **Other evaluations, as the 2026 review reports them.** The review cites evaluations in which very simple methods did as well as foundation models or better. Examples are linear models and the average of the training examples. About scGPT it says that, once fine-tuned, the model was reported to predict certain changes in expression after gene knockouts in one leukaemia cell line, but that recent comparisons show these gains disappear relative to simple baselines. The review also reports gains for two other models, CellFM and State, but it names no comparison model for the first and no measure for the second. It asks: “When, if ever, do single-cell foundation models improve over simple linear or mean-expression baselines for perturbation prediction?”
- **How to read the two together (*this page's reading*).** The scGPT paper reports a gain over linear regression on its own test. The evaluations that the review cites point the other way. These are different studies, and the source pages do not settle which comparison is fairer.
- **TranscriptFormer.** Its authors say that the model is "not specialized for zero-shot perturbation prediction". They did test how well drug-treated and untreated cells can be told apart with the human-only version. That is recognising a change that has been measured, not predicting one (*this page's reading*).
- **Geneformer.** The authors removed genes from a cell's list in the computer and looked at how the embedding moved. Four genes suggested by the model were then knocked out in engineered heart tissue, grown from stem cells with a changed TTN gene (TTN+/−). For two of them the authors report better contraction than in the control condition. The result is for tissue with this change and not for ordinary heart tissue. This is a laboratory result, and clinical benefit remains an open question.

The review gives a reason for caution. It says that the learned representations have been shown to hold which genes are used together and the structure of gene regulation, rather than the signals that drive a cell's response. That limits what they can say about interventions they have not seen.

## How the models relate to the virtual cell

The term has more than one meaning on these pages, and the authors of one model name it as the goal of their field.

- **The 2024 Perspective.** [Bunne et al.](../sources/src-ai-virtual-cell-2024.md) describe a learned simulator of cells and cellular systems across conditions and scales, from molecules to groups of cells. They propose two parts. *Universal representations* are embeddings that bring different kinds of data together. *Virtual instruments* work on these embeddings: a *decoder* turns one into a readable output, and a *manipulator* turns one into another, for example the predicted state after a perturbation. The paper sets an agenda. It reports no trained and validated system.
- **The 2026 review.** Ramadurai and Banerjee use a narrower, working meaning: a model that predicts how a cell's state changes under a genetic or chemical perturbation. They separate this from a foundation model and write: “Virtual cells can be fine-tuned foundation models, but do not have to be.” In their use of the word, a simple regression model can be a virtual cell too.
- **The UCE authors.** They write that "Virtual cells should be the goal of biological foundation modelling", and they believe that UCE is "a considerable advancement in the progress towards a virtual cell".

The next table sets the 2024 agenda beside what the pages report. The pairing is *this page's reading*.

| What the agenda asks for | What the pages report |
|---|---|
| One representation for molecules, cells and tissues | The four models learn mainly from RNA in single cells. scGPT also had a separate model for RNA measured together with chromatin or protein |
| Use on states not seen in training | UCE and TranscriptFormer were tested on species that were not in their training. The UCE page says that fine-grained transfer over very large distances in evolution remains challenging. In the TranscriptFormer paper, labels carried from chicken to mammals scored lower than the average over all species, for TranscriptFormer (0.448 against 0.480) and more so for UCE (0.251 against 0.377). The 2026 review says that models trained on one cell type or perturbation often do not carry over well to others |
| Prediction of what an intervention does | On these pages, scGPT is the only one of the four models that is scored on predicting measured changes in expression, with the mixed evidence described above. Geneformer's simulated gene removals were compared with known targets and followed up in the laboratory (next row). The 2026 review also reports results for other models |
| Tests in the laboratory | Geneformer: four suggested genes were tested, and for two the authors report better contraction, in tissue with a changed TTN gene. The 2026 review says that the advantage of a full loop between model and laboratory has not yet been shown prospectively at scale |

**A view against scale alone as the way there.** [Stelzer and Tanay](../sources/src-native-biological-lm-2026.md) (2026) argue in an opinion paper that making today's models larger will not be enough. They call it "futile, and perhaps even theoretically impossible" to expect AI to rebuild, from isolated parts, those properties of living systems that go beyond the parts. They propose learning from processes that recur reliably, such as the cell cycle or the development of an embryo, followed in space and time, and building models of biology across several scales from them. They also say that AI within defined scales "may indeed prove transformative". This is an argument without an experiment.

## Common confusions

- **Foundation model and virtual cell.** The first name says how a model was trained and can be used again. The second says what a model should be able to do.
- **In these papers, zero-shot does not mean without labels.** In the scGPT, UCE and TranscriptFormer papers it means without further training of the large model. scGPT's frozen labelling still needs labelled reference cells. To name cell types with UCE, a small classifier is still trained on the embeddings. TranscriptFormer's authors write "zero-shot (without fine-tuning)". The [zero-shot](zero-shot.md) page uses a stricter meaning: no training examples of the task at all.
- **A perturbation in the computer and in the laboratory.** Removing a gene from a model's input shows how the model reacts. Only an experiment shows how the cell reacts.
- **Attention is not cause.** An attention weight tells how the model combines its inputs. It does not show that one gene regulates another.
- **A well-mixed picture can hide a loss.** Removing batch effects can remove real differences between cell types as well. On the perirhinal cortex data set in the scGPT paper, scGPT scored higher than the tool Harmony on keeping cell types apart (0.899 and 0.890) and lower on mixing batches (0.930 and 0.975). Harmony had the higher overall score (0.911 for scGPT and 0.924 for Harmony).
- **Virtual instrument.** In the 2024 Perspective this is a module that works on an embedding. The TranscriptFormer authors use the words for prompting their whole model (*this page's reading* of the two uses).

## What these pages do not answer

- When, if ever, a foundation model predicts the effect of a new perturbation better than a simple method. The 2026 review lists this as an open question.
- How the four models compare on the same tasks under one protocol that their own authors did not design.
- How much of the performance comes from overlap between training and test data. The 2026 review calls such leakage an increasing concern.
- Whether any of these models improves care for patients.

## Connections

- [src-ai-virtual-cell-2024](../sources/src-ai-virtual-cell-2024.md) (grounded-in) AI virtual cell: The paper is the source for the goal called a virtual cell: a computer model that can simulate how cells behave in many states and predict what an intervention would do. It offers a vision, not a finished system.
- [src-geneformer-2023](../sources/src-geneformer-2023.md) (grounded-in) Geneformer: The paper is the source for writing a cell as a ranked list of its genes. The model learns to guess hidden genes from the others, and what it has learned is then reused for questions with few data.
- [src-multimodal-ai-virtual-cells-2026](../sources/src-multimodal-ai-virtual-cells-2026.md) (grounded-in) Multimodal AI for virtual cells: The paper is the source for telling the two ideas apart, a broadly trained model and a model that predicts how a cell responds, and for the caution that recent models do not consistently beat simple methods.
- [src-native-biological-lm-2026](../sources/src-native-biological-lm-2026.md) (grounded-in) Native biological language models: The paper is the source for an objection: larger models and more data are not enough, because living systems are more than their parts. The authors propose learning from biological processes followed in space and time.
- [src-scbasecount-2026](../sources/src-scbasecount-2026.md) (grounded-in) scBaseCount: The paper is the source for where training cells can come from: a software agent finds and describes data sets in a public archive, and all are processed again in the same way for training AI models.
- [src-scgpt-2024](../sources/src-scgpt-2024.md) (grounded-in) scGPT: The paper likens the genes of a cell to the words of a text. It describes how scGPT can be adapted to identify cell types and predict responses to changes.
- [src-transcriptformer-2026](../sources/src-transcriptformer-2026.md) (grounded-in) TranscriptFormer: The paper is the source for models trained on human cells alone or also on cells of very distant species. They predict which gene comes next and how active it is, and can be questioned about genes.
- [src-uce-2026](../sources/src-uce-2026.md) (grounded-in) UCE: The paper is the source for one common map of cells from many tissues and several species. New cells can be placed on it without labels and without training the model again.
- [src-evo2-2026](../sources/src-evo2-2026.md) (related) Evo 2: Evo 2 and single-cell foundation models both learn from biological data. Evo 2 trains on DNA sequences drawn from all domains of life, while many single-cell models train on measurements of gene activity in individual cells.
- [ehr-foundation-model](ehr-foundation-model.md) (related) EHR foundation model: Both apply the same idea to different data: one model is trained broadly without labels and then used again for many questions. One learns from measurements of single cells, the other from the health records of patients.
- [medical-imaging-ai](medical-imaging-ai.md) (related) Medical-imaging AI: Some models for medical images follow the same plan: they are trained broadly once, for example on tissue slides, and then used again for several questions. They learn from pictures, not from the gene activity of single cells.
- [self-supervised-learning](self-supervised-learning.md) (related) Self-supervised learning: Some single-cell models use self-supervised pretraining. They can learn by predicting hidden parts of a cell’s measurements from the rest, using the measurements themselves to supply the answers.
- [world-model](world-model.md) (related) World model: World modelling gives one goal for single-cell foundation models: a virtual cell that simulates what happens after a change such as giving a drug. A foundation model can help represent the cell’s starting state.
