---
title: "scBaseCount: An AI agent-curated, standardized, auto-updated single-cell data repository"
type: source
tags: [AI, LLM, single-cell, transcriptomics, data-curation, agents, health-bio]
created: 2026-10-18
last_updated: 2026-12-28
status: cross-verified
sources: [youngblut2026scbasecount]
citation_key: youngblut2026scbasecount
doi: "10.1016/j.cell.2026.08.025"
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "Combines agent-driven discovery and metadata curation with uniform reprocessing of public single-cell sequencing reads to maintain an automatically updated repository."
lineage: [frazee2011recount]
venue: "Cell 189, 5932–5944.e6"
task: single-cell-data-curation
audit_scope: facts-and-teaching
audited_on: 2026-11-01
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-01
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# scBaseCount: An AI agent-curated, standardized, auto-updated single-cell data repository (2026)

## TL;DR

scBaseCount combines an LLM agent system that discovers and annotates sequencing datasets with a standardized pipeline that reprocesses their raw reads. At the time of writing, the authors report over 502 million cells across 27 organisms and 75 tissues; this is a publication snapshot, not a live inventory. Its value is broader access to consistently processed training data, while disease labels and reference-based cell annotations still require careful interpretation.

## 🎓 For the newcomer

- **Intuition.** Public sequencing archives contain more data than a researcher can readily combine: descriptions are inconsistent, and studies may count the same kinds of reads differently. scBaseCount addresses both problems, using agents to interpret metadata and one processing pipeline to produce comparable count matrices.
- **Prerequisites.** [Prompting](../concepts/prompting.md) for giving an LLM a task; [ReAct](src-react-2022.md) for agents that combine reasoning with tool use; [embedding space](../concepts/embedding-space.md) for the learned numerical cell representations used in downstream annotation and evaluation. These are different parts of the workflow.
- **Analogy — explicitly an analogy.** Think of assembling a multicohort study: one team reconciles the cohort descriptions, while another applies the same processing rules to the measurements. A study description mentioning a disease does not establish that every participant is a case. Likewise, uniform processing cannot restore missing donor-level labels or remove the selection biases of the original studies.
- **Why it mattered.** The paper demonstrates an application of agents to maintaining research infrastructure. It pairs automated metadata work with reprocessing of public biological measurements, then tests the resulting resource as training data for cell models. The contribution is the repository and workflow; the downstream Transformer is an evaluation instrument rather than a newly proposed architecture.

## Background

The paper contrasts contributed, curated collections such as CELLxGENE with the larger pool of sequencing reads in the Sequence Read Archive (SRA). Reusing that pool requires discovering suitable experiments, interpreting incomplete descriptions, and reconciling variation in alignment and counting. The authors explicitly draw inspiration from ReCount's uniform reprocessing of bulk RNA-seq, extending that repository idea to single-cell data (Introduction, p. 5934; Discussion, p. 5941).

The reported release focuses on 10x Genomics libraries sequenced on established Illumina platforms. Its broad coverage within that scope should not be read as coverage of every single-cell assay or as a representative sample of all biology. The study itself acknowledges systematic cell-type biases associated with the library preparation methods (Limitations, pp. 5941–5942).

## Method

### Discovery and metadata curation

**SRAgent** is a LangGraph-based hierarchy of ReAct agents. A supervisor delegates discovery and metadata tasks to workers that access NCBI Entrez tools, NCBI pages, SRA BigQuery and sequencing utilities. Only a worker's final result is passed back to the supervisor. The extracted organism, tissue, disease and assay metadata are stored in a relational database (Results, p. 5936; STAR Methods, pp. e1–e2).

For tissue normalization, an agent searches a ChromaDB representation of Uberon terms, explores neighboring ontology terms, and can query the Ontology Lookup Service. When the available metadata do not identify one tissue unambiguously, multiple values are retained. Disease categories are derived from the MONDO ontology; the methods describe 12 spectral clusters whose concise labels were generated with Claude Opus 4 (p. e2).

**Disease-label confidence is a separate step.** The authors curated 150 randomly sampled SRX metadata records with low, medium or high disease-label confidence and used them to tune a gpt-5-mini classifier prompt. They report recall 0.90 and precision 0.86 on that gold standard, then apply the classifier to 40,729 disease-labeled SRX records. Because the described gold standard was used for prompt tuning, these numbers are not presented here as independent held-out validation. A confidence label and its justification do not supply missing donor-level disease status (p. e2).

### Uniform read processing

**scRecounter** is a Nextflow pipeline using STARsolo. The agent could not consistently identify assay chemistry, so the processing pipeline tests the first 1 million reads against barcode sets for 10x 5′, 3′ v2, 3′ v3 and Multiome GEX. It does not include 3′ v1, and removes datasets with fewer than 30% valid barcodes at this step (p. e2).

All runs belonging to an SRX experiment are then aligned together. The methods specify 15 count matrices per SRX (p. e3):

| Feature definition | What is counted | Mapping alternatives |
|---|---|---|
| `Gene` | Reads mapping entirely to annotated exonic regions | Unique, Uniform, EM |
| `GeneFull` | Reads overlapping the whole gene locus, including introns | Unique, Uniform, EM |
| `GeneFull_ExonOverIntron` | Exonic and intronic overlaps, with priority to exons | Unique, Uniform, EM |
| `GeneFull_Ex50pAS` | Additional priorities for partial and antisense exonic overlap | Unique, Uniform, EM |
| `Velocyto` | Separate spliced, unspliced and ambiguous counts | These three matrices are separate from the preceding combinations |

Unique retains uniquely mapped reads; Uniform distributes multi-mapped reads evenly; expectation-maximization (EM) assigns them probabilistically. The 15 matrices are not five feature definitions each crossed with three mapping strategies. Retaining intronic and exonic information supports consistent comparisons of cells and nuclei and potential RNA-velocity analyses; it does not make every analytical choice interchangeable.

### Cell-type annotation

For human cells, the authors embed reprocessed reference data with **State Embedding 600M**, then train a separate logistic-regression cell-type classifier for each tissue. References include Tabula Sapiens and the Human Brain Cell Atlas. SRAgent tissue categories choose the applicable classifier (each sample's raw tissue text was converted to one of 75 CELLxGENE tissue categories, including `other`, by OpenAI's o3), under the assumption that a sample contains one tissue. Samples with mean UMI count per cell of 100 or less are omitted, and those mapped to the `other` tissue category are not annotated. This analysis covers 166,381,968 human cells with 143 uniquely predicted cell types (p. e4).

For mouse, fly and zebrafish, tissue labels are matched to reference tissues; Scanorama integrates reference and query data, and logistic regression transfers the reference cell-type labels. These are reference-dependent predictions, not new expert ground truth (p. e5).

### Downstream model evaluation

The authors train State Embedding models on 214 million filtered human scBaseCount cells or 134 million CELLxGENE cells, using a common set of 19,790 protein-coding genes. STAR Methods specify an eight-layer Transformer encoder, embedding dimension 1024, an MLP expression decoder and 108 million trainable parameters; the Results text instead calls it a 100M-parameter model. That discrepancy is retained rather than silently reconciled. Both models train for 100,000 optimization steps, and Tabula Sapiens is excluded from both training sets (pp. 5939, e3–e4).

Held-out datasets are embedded and probed with an MLP containing two linear layers and a ReLU. Cells within a condition are randomly divided 80% / 10% / 10% into training, validation and test sets for five probe-training epochs. This described split is not a donor-held-out or study-held-out generalization test (p. e4).

For differential-expression reconstruction, the models' effect scores are absolute differences in mean predicted log probabilities between perturbed and control conditions. Ground-truth differentially expressed genes are defined by a Wilcoxon rank-sum test at FDR < 0.05; varying a threshold over the effect scores and scoring the genes above it against those labels yields ROC and precision–recall curves (p. e4). In this page's reading, the scores measure how well a model reconstructs a perturbation's differentially expressed genes; they are not calibrated effect-size estimates.

## Results

### Repository coverage and annotation evidence

At the paper's snapshot, SRAgent had processed 208,939 SRA experiments, identifying 105,343 as 10x libraries. Adding 6,059 samples from CELLxGENE yielded 111,402 target SRX entries, of which 61,381 had been reprocessed. Thus, identified targets and completed reprocessing are distinct counts (p. 5934).

Supplementary Table S4 compares **metadata availability**, not correctness, on 100 SRX accessions. SRAgent obtains a value for all 100 accessions in each reported field except Uberon tissue ontology ID, for which it obtains 95. The table gives ffq values for Illumina platform and organism, and pysradb values for Illumina platform, paired-end sequencing and organism; their remaining listed fields are zero. This supports a difference in fields recovered, not a claim of perfect agent accuracy.

The cell-type comparison uses 2,732,573 CELLxGENE cells. Both predicted and reference labels are mapped to broader ontology categories: 2,652,156 cells fall in reference-covered categories, while 80,417 belong to categories absent from the training reference and must receive the closest available category. Supplementary Fig. S6 explicitly exposes this limitation; the latter group is not evidence of successful recognition of unseen cell types (pp. e4–e5).

### Training-data comparison and its ablation

Figure 4C (classification probes) and Figure 4D (DE-gene reconstruction) report the following means. Values are transcribed from the in-figure labels, checked against the annotation-free rendered page (p. 5940):

| Evaluation | State trained on scBaseCount | State trained on CELLxGENE |
|---|---:|---:|
| Cell-type classification | 0.9130 | 0.8973 |
| Disease classification | 0.8473 | 0.8287 |
| Perturbation classification | 0.1668 | 0.1347 |
| DE genes, AUROC | 0.7130 | 0.6470 |
| DE genes, AUPRC | 0.5590 | 0.4770 |

These are the paper's specific evaluations, not evidence that scBaseCount improves every cell model. Crucially, when the authors retrain on the **exact same source FASTQ files**, the two models perform comparably, with no meaningful difference (Fig. S11; p. 5941). They conclude that the improvement "was driven mainly by the increased number of cells rather than uniform processing". The separate integration analyses in Fig. 4B and Fig. S10 address technical variation and should not be substituted for this training ablation.

### What the supplementary data add

- **Table S1 workbook (mmc2):** sheets `TableS1D`–`TableS1H` provide the plotted count data by chemistry, organism, tissue, tissue/technology and disease. Their values, grouping and units must be read with the corresponding Figure 1 panels; they are not five interchangeable totals.
- **Table S2 CSV (mmc3):** accession-linked tissue and disease labels allow inspection of SRAgent/CELLxGENE agreement and differences. Study disease and individual-cell disease status have different meanings, so a mismatch cannot automatically be scored as agent error or agent superiority.
- **Data S1–S4 (mmc4–mmc7):** the extracted human, mouse, fly and zebrafish GMT files supply cell-type-associated gene sets. These are reusable reported annotations, not independent validation of every gene-to-cell-type assignment. Unexpected or empty labels in the supplied files are retained rather than repaired by inference.
- **Table S3:** documents the processing and cell/nucleus preparation of the shared collections used for integration analysis. **Table S4:** measures recovery of metadata fields, as described above.

The source set also includes mmc8, a combined article/supplement PDF. Overlap with the separate PDFs does not make it independent corroboration.

## Figures

**[figure-extract-deferred]** No figure images are embedded. The descriptions below summarize the source captions; the numerical table above separately uses the in-figure Figure 4C labels, checked on the rendered main-paper page. The supplementary descriptions are caption-based, not claims of visual verification of every supplementary panel.

Collective attribution: Youngblut et al. (2026), *scBaseCount: An AI agent-curated, standardized, auto-updated single-cell data repository*, Figures 1–4 and S1–S11.

- **Figure 1:** repository size and composition, cumulative counts by assay/species/tissue/disease, and read, UMI and gene-count distributions. The caption gives different population scopes for different panels; its disease-over-time panel (H) is restricted to human and mouse cells.
- **Figure 2:** SRAgent discovery/metadata workflow, scRecounter processing, count-matrix choices, the agent hierarchy, and tissue/disease annotation comparisons.
- **Figure 3:** human cell embeddings colored by predicted cell type or tissue, inferred cell-type composition, and marker recovery compared with Tabula Sapiens.
- **Figure 4:** technical/biological clustering factors and downstream State-model evaluation, including classification and DE-gene reconstruction.
- **Figure S1:** gene/UMI count distributions in human and mouse data. **S2–S4:** Alzheimer's-model, COVID and COPD examples illustrating disease-label differences; the COVID/COPD captions identify unavailable control/treatment metadata as an assumed explanation.
- **Figure S5:** disease-category agreement for high-confidence versus all annotations. **S6:** separate cell-type confusion matrices for categories present versus absent in the reference. **S7:** non-human annotation results. **S8:** cross-species clustering using human homologous genes.
- **Figure S9:** correspondence between SRA studies and CELLxGENE collection IDs. **S10:** paired cell/nucleus integration analysis. **S11:** matched-source-data training ablations, with standard-deviation error bars and labeled means.

## Key innovation

The paper couples agent-driven interpretation of public archive metadata with uniform, repeatable processing of raw sequencing measurements. Automated updating and multiple count representations make the repository useful beyond the particular downstream model comparison. The Discussion names uses of the released data for pretraining foundation models, plus example notebooks for a Huntington's disease atlas and a cross-species query of embryonic data. In this page's reading, a practical lesson is to separate finding and organizing data from validating the biological labels attached to them; the paper itself frames scBaseCount as "a blueprint for building large, uniformly processed repositories in other areas of biology" (Discussion).

## Lineage

**Grew out of**

- Frazee, 2011, ReCount: a multi-experiment resource of analysis-ready RNA-seq gene count datasets (`frazee2011recount`; idea; no page here). For: scBaseCount, a database of public single-cell data that uses an AI agent for discovery and metadata and processes all data uniformly. Kept: a public repository in which published sequencing data are reprocessed with one uniform pipeline. Changed: moved from bulk to single-cell RNA sequencing, spanning many species, with an AI agent that finds and annotates the datasets. “Inspired by the ReCount initiative, which demonstrated the value of uniformly processed bulk RNA-seq data” (PDF p. 11)

**Undecided**

- Yao, 2022, ReAct: Synergizing reasoning and acting in language models. For: The agent that finds the data for scBaseCount, a database of gene activity in single cells, is a hierarchy of ReAct agents, language models that alternate between reasoning and using tools, with a supervisor that hands out parts of the work. The paper chose this instead of a single ReAct agent, for which it found the task too complicated. Against: The ReAct agents serve unchanged as units inside that hierarchy, which finds and labels the data for the database. Where the abstract and the introduction state what is new, they speak only of "an AI agent" and never name ReAct.

**Source not named**

- The AI agent that finds and annotates datasets (SRAgent), a hierarchy of a supervisor and worker agents: no source is given for this design; only its parts are named (ReAct agents, LangGraph).

## Connections

- [src-esmfold-2023](src-esmfold-2023.md) (uses) ESMFold: A model in this work takes a numerical description of each gene as input. The authors compute these descriptions with ESM-2, the family of protein language models presented in the ESMFold paper.
- [src-react-2022](src-react-2022.md) (uses) ReAct: SRAgent, the AI agent behind scBaseCount, is a hierarchy of ReAct agents, which interleave reasoning with actions. The task was too complicated for a single such agent, so the authors split it into sub-tasks shared between supervisor and worker agents.
- [src-sentence-bert-2019](src-sentence-bert-2019.md) (uses) Sentence-BERT: The study uses Sentence-BERT’s software to represent tissue names as numbers, then matches each name found by its agent to the nearest one in the reference atlas.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: To test scBaseCount as training data, the authors trained a model that uses a Transformer to turn gene activity measurements into a compact description of a cell.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: To test what their data are worth, the authors train a model that turns the gene activity of a cell into an embedding, a compact representation, and check what simple classifiers can read from it. Embeddings also serve to label cell types.
- [prompting](../concepts/prompting.md) (related) Prompting: The authors tune a prompt for a model that classifies confidence in disease labels and ask another model to give clusters short names based on what they contain.
- [single-cell-foundation-model](../concepts/single-cell-foundation-model.md) (related) Single-cell foundation model: The paper presents a large repository of reprocessed measurements from single cells, intended among other things for training AI models. Single-cell foundation models are trained on measurements of this kind.
- [src-biomni-2026](src-biomni-2026.md) (later-work) Biomni: A later paper that sets itself beside this work.
- [src-multimodal-ai-virtual-cells-2026](src-multimodal-ai-virtual-cells-2026.md) (later-work) Multimodal AI for virtual cells: A later review that describes this work.

## Common confusions

- **Repository versus foundation model.** scBaseCount is the data resource; SRAgent curates metadata; scRecounter counts reads; State supplies learned representations. They are not names for one model. The paper notes that AI models of cell state "do not rely on these labels during training" (p. 5936); in this page's reading, the State training gains therefore do not measure SRAgent's label accuracy.
- **Study-level disease versus donor/cell-level disease.** A disease mentioned in an abstract can propagate to controls in the same study. Confidence scoring does not manufacture the missing sample labels.
- **Uniform processing versus removal of all batch effects.** Consistent counting addresses processing variation; the source studies still differ in biological composition and technical choices.
- **More metadata versus correct metadata.** Table S4 counts whether a value was returned. It is not an accuracy benchmark.
- **Reference-label transfer versus recognition of novel types.** A classifier can assign only its available categories; Fig. S6 separates out-of-reference cases.
- **Larger-data gain versus processing-only gain.** The matched-FASTQ ablation does not reproduce the main advantage. The paper's explanation emphasizes dataset size.

## Glossary terms

- **SRX:** SRA experiment accession, the unit used for discovery and reprocessing here; its constituent sequencing runs are SRRs.
- **UMI:** unique molecular identifier, used in the pipeline's molecule counting and quality summaries.
- **Count matrix:** gene-by-cell measurements produced under a specified feature definition and read-assignment strategy.
- **Uberon / MONDO:** tissue and disease ontologies used to organize metadata.
- **Cell embedding:** a learned numerical representation of a cell, used here for classification and expression reconstruction.
- **GMT:** gene-set file format used for the supplied cell-type-associated marker lists.
- **DEG:** differentially expressed gene; the reconstruction benchmark's reference labels use Wilcoxon testing at FDR < 0.05.

## Quotes

- “we retained multiple values.” — STAR Methods, p. e2, concerning tissue terms that could not be disambiguated from metadata.
- “with no meaningful difference in performance” — Results, p. 5941, describing the matched-source-FASTQ training comparison.

## Open Questions

- How should donor, perturbation and control status be recovered when study-level descriptions are insufficient? The paper says some such annotations must be incorporated manually; it does not establish a complete automated solution.
- How well will reference-based labels transfer to cell types and organisms that lack suitable atlases, and to assays beyond the release's 10x/Illumina scope? The paper itself names two such limits: high-quality whole-organism references for non-human species "are available for only a subset of organisms", and expanding "to other platforms and protected datasets" is a key goal that "requires manual requests for access" (Limitations of the study).
- **Source reconciliation remains open:** the Results' 100M model description and Methods' 108 million trainable parameters are both preserved above. Figure S10's shared-cell count and the counts listed in Table S3 also require clarification before treating them as one reconciled cohort. The Table S1 snapshot should not be silently substituted for the headline repository total without matching its date and scope.
- Which gains persist under donor- or study-separated evaluation? The evaluation datasets are held out from State pretraining and Tabula Sapiens is excluded from both training sets, but the probe's train/validation/test split is within condition; broader independence should not be assumed.
