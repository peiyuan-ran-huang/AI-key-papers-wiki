---
title: "Multimodal artificial intelligence for predictive and programmable virtual cells"
type: source
tags: [AI, multimodal, virtual-cell, foundation-model, single-cell, perturbation]
created: 2026-11-08
last_updated: 2026-12-24
status: cross-verified
sources: [ramadurai2026virtualcells]
citation_key: ramadurai2026virtualcells
doi: "10.1016/j.treopn.2026.07.007"
url: "https://www.sciencedirect.com/science/article/pii/S3117347026000817"
year: 2026
venue: "Trends Open 1(4):907-920"
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "A review connecting multimodal cell representations, perturbation prediction and experimental feedback while separating current foundation-model capabilities from the validation needed for programmable biology."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-20
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 4b5a6cb2 + Claude FIX-1, FIX-2 and FIX-3): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all four text and two figure chunks CLEAN, report _meta/audit-reports/2026-12-20-1749-src-multimodal-ai-virtual-cells-2026.md
cross_model_verified_on: 2026-12-20
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Multimodal artificial intelligence for predictive and programmable virtual cells (2026)

## TL;DR
This **Review** connects single-cell, perturbation, spatial and multi-omic data to models that predict cellular responses and, eventually, help design interventions. Its central caution is that learning useful cell representations does not establish causal understanding, reliable transfer to unseen interventions or clinical utility: simple baselines can match or outperform current foundation models, and experimental validation remains necessary (pp.907,912-913,915-918).

## 🎓 For the newcomer
- **Intuition.** A cell atlas tells us what cells look like in measured conditions. A useful virtual cell should also help predict what changes after a drug or gene edit. The authors argue that this needs complementary molecular measurements, intervention data, tissue context and laboratory tests of the predictions, rather than model scale alone (pp.907-913,916-918).
- **Prerequisites.** Start with [learned representations](../concepts/embedding-space.md), [self-supervised learning](../concepts/self-supervised-learning.md), [fine-tuning](../concepts/fine-tuning.md) and [zero-shot prediction](../concepts/zero-shot.md). A representation describes a cell numerically; predicting a response requires a task that connects an intervention and its context to an outcome (pp.911-914).
- **Analogy (epidemiology; analogy only).** Think of a common set of cohort variables that can support several prediction tasks. Having reusable variables does not itself identify a treatment effect. Similarly, a shared cell representation can support several readouts, but the paper calls for perturbation data, careful experimental design and prospective testing before treating predicted changes as reliable intervention effects (pp.915-917). Cells and cohorts are different units; this analogy does not turn a cellular predictor into a clinical causal model.
- **Why it mattered.** The review brings data resources, representation learning and experimental design into one research roadmap, while making baseline comparisons and the gap between computational prediction and wet-lab outcomes central evaluation questions (pp.908,912-913,915-918). It does not present a newly trained model or a new experimental benchmark.

## Background
Krish W. Ramadurai and Abhirup Banerjee review the transition from mechanistic cell simulations toward models learned from large biological datasets. Their organizing question is how increasingly fragmented atlases, models and programmable-biology tools could combine into a coherent computational framework for predicting and ultimately programming cellular behavior (p.908). They expect progress to depend less on model scale than on stronger benchmarks, richer perturbation data and experimental feedback loops (p.907).

The paper distinguishes **foundation models**, pretrained on large single-cell corpora for adaptation to downstream tasks, from **virtual cells**, designed to predict responses to perturbations. A virtual cell may use a fine-tuned foundation model, but the review also includes mechanistic, knowledge-graph and simple regression approaches within that functional scope (p.912). The frontmatter therefore uses `architecture_family: other` and `paradigm: other`: this is a review spanning approaches, not a specification of one transformer or one training paradigm.

**Source scope.** The supplied journal PDF contains the complete fourteen-page article, printed pp.907-920, including four figures, Box1, the Glossary, Outstanding questions, declarations and references. The owner confirmed after checking the publisher that there is no supplementary material. Title, author pair and DOI agree between the PDF and the [publisher's indexed article record](https://www.sciencedirect.com/science/article/pii/S3117347026000817); the supplied PDF prints the October 2026 issue and page range. This page uses the supplied journal PDF. Descriptions of studies cited by the review remain **secondary summaries**, not independently re-evaluated results of those studies.

## Method
### A review framework, not one trained architecture
The paper synthesizes published work and proposes how its components can fit together. It supplies no unified training loss, hyperparameter recipe or original experimental cohort for a new virtual-cell model. This scope follows the article's Review designation, its literature-based sections and its concluding agenda across the complete pp.907-920.

### Complementary data and representations
- **Single-cell atlases** describe diversity across tissues, states and diseases. Paired measurements can add chromatin accessibility or surface-protein information to RNA measurements, rather than expecting transcriptomics to reveal every molecular layer (pp.908-909,913-914).
- **Perturbation atlases** connect genetic or chemical interventions with measured responses. The authors contrast these with observational associations, while later emphasizing that separating direct from indirect effects still needs careful experimental and analytical design (pp.909-910,917).
- **Spatial data** preserve location and cellular microenvironment. The review distinguishes imaging-based measurements from sequencing-based spatial assays and describes combining dissociated and spatially resolved cells in representations such as Nicheformer (pp.910-912).
- **Multi-omic and structural information** add protein abundance, modification, chromatin and molecular interactions. The review describes MOFA+ latent factors and Seurat integration as additional approaches; it does not require all integrations to be transformers or treat RNA as a sufficient surrogate for every modality (pp.913-914).

### Representation learning and adaptation
The review describes single-cell transformers using genes as tokens and cells as sequences. Its scGPT example uses masked gene-value prediction before downstream adaptation; its Geneformer example uses within-cell expression ranks. CellFM is discussed as a larger human-cell model, and Nicheformer as a way to incorporate tissue context (pp.911-912). These are descriptions of distinct published models, not four components of a new model trained in this review.

Fig.3 contrasts a shared latent cell-state representation with separate representations for each task. Potential readouts include cell-type classification, perturbation response, drug/toxicity prediction and trajectory inference. **Reusability is not an unconditional zero-shot guarantee:** the body describes task-specific fine-tuning and inconsistent zero-shot performance, even though Fig.3's in-figure bottom label says the shared representation generalizes without task-specific retraining (pp.912-913,915; see Figures).

### From predictions to experimental feedback
The proposed closed loop is virtual-cell prediction and in silico design → experimental perturbation and measurement → new molecular data → uncertainty-driven experiment selection and model refinement → further prediction (pp.915-916, Fig.4). Active learning is used to prioritize experiments that reduce uncertainty in the model's predictions, rather than to test perturbations at random (p.915). Applications discussed include AI-designed CRISPR tools, transcription-factor interventions and cell-state reprogramming (pp.914-915).

The authors explicitly say that the hypothesized benefit of closing the computational-to-experimental translation gap **has not yet been prospectively validated at scale**, and that in many cases translation from in silico models to wet-lab outcomes does not materialize (p.915). Their proposed workflow is consequently an agenda for testing, not a demonstrated therapeutic optimization system in this article.

## Results
**No original model-comparison experiment is reported in this review.** The following are selected quantities and findings **as reported by the review**, with its source-reference numbers retained for traceability. They are not a harmonized benchmark, and no new estimates, confidence intervals or significance tests are calculated here.

| Topic | What the review reports | Scope and locator |
|---|---|---|
| Tahoe-100M | approximately 100 million single-cell transcriptomes; 379 small molecules; approximately 50 cancer cell lines | Multiple doses are mentioned; the review attributes this resource description to ref.28. These are corpus descriptors, not prediction performance (p.909). |
| CellFM | more than 100 million human cells | Training-data scale as summarized from ref.54, not evidence that scale alone guarantees transfer. The review adds that, with greater model capacity and more training data, CellFM performs better at predicting how cells respond to perturbations, without naming the comparator (p.912). |
| scGPT intervention prioritization | the likely source appears in over 70% of cases among the top five predictions | The review attributes the statement to ref.50; its sentence does not define the evaluation denominator or precisely what counts as the likely source. It is not top-one accuracy or clinical treatment success. The neighboring passage says scGPT was reported to predict certain gene expression changes after CRISPR knockouts in K562 leukemia cells once fine-tuned on Perturb-seq data, but that recent benchmarks show these gains disappear relative to simple baselines (p.912; refs.50,55). |
| State perturbation prediction | approximately 50% greater accuracy than earlier models | Secondary summary attributed to ref.28. The sentence does not supply a named metric, denominator, uncertainty estimate or matched comparison protocol; do not reinterpret it as a percentage-point gain or a general superiority claim (p.912). |
| Regulator combinations | ten factors require more than 1000 experiments; 20 factors produce more than one million combinations | The authors' illustrative combinatorial motivation for prioritizing interventions, not experiments they ran (p.914, ref.75). |

The review's more consequential synthesis is **conditional performance**. It reports evaluations in which averaging training examples, linear models or mean-expression baselines match or exceed foundation models on perturbation prediction (pp.912-913; refs.51,52,55,59). Zero-shot scGPT/Geneformer evaluations also do not consistently beat tools such as scVI, Harmony or principal component analysis for clustering and batch integration or correction (pp.912-913; ref.58). The review says that, when fine-tuned on downstream tasks, these models frequently achieve improved predictive performance (p.913; refs.26,56). It also calls for more benchmarking frameworks and a focus on biological contexts where foundation models provide clear advantages (p.912). The Virtual Cell Challenge is cited as showing metric-gaming concerns and no clearly dominant model class (p.913, ref.60). The review adds, without citing a reference, that data leakage is an increasing concern as pretraining corpora grow, because overlap between pretraining and evaluation data can obscure true generalization (p.913). These statements must not be collapsed into either “foundation models always win” or “foundation models never help.”

**Limits of this evidence.** The review says learned representations have been shown to encode properties such as coexpression and gene-regulatory network structure rather than the signaling relationships that drive cell responses to perturbations, which limits their ability to generalize to unseen interventions (p.913; refs.51,55). It also says that most virtual cell models capture correlations rather than true biological causality (p.917; ref.39), that many recent models remain weakly causal (p.907), and that models trained on one cell type or perturbation often do not generalize well to other cell types or perturbations (p.916; ref.79). Static cell snapshots also leave temporal dynamics as a relatively unexplored direction (p.913). The review further stresses prospective wet-lab validation, interpretability limits, compute access and governance (pp.916-918). Its high-level diagrams use causal language more strongly than those caveats warrant for current systems. Attention weights and related interpretation tools are presented as hypothesis-generating, not replacements for mechanistic knowledge (p.917).

**Secondary-reference caution.** For example, Box1 associates contemporary CZI model benchmarks with ref.26, whose bibliography entry is a 2022 atlas-integration benchmark; its State discussion cites ref.28, listed as the Tahoe-100M atlas preprint. This page preserves those locators without treating them as independently established support for every initiative/model attribution. No unsupported metric definition or stronger causal claim is supplied here (pp.910,912,919). The authors acknowledge support from AIX Ventures, where Ramadurai is a partner, and from the Arc Institute, which introduced State, and they declare no conflicts of interest (pp.910,918).

## Figures
[figure-extract-deferred] Embedding/cropping is deliberately deferred for these conceptual diagrams. All four complete annotation-safe page renders were inspected: physical PDF pp.3,5,9,10, corresponding to printed pp.909,911,915,916. Descriptions below use printed captions and, where explicitly identified, inspected in-figure text; they do not claim that raster captures were embedded. No `figures_manifest` is asserted. Collective attribution for Figs.1-4: Source: Krish W. Ramadurai and Abhirup Banerjee (2026), *Multimodal artificial intelligence for predictive and programmable virtual cells*, Trends Open, [DOI](https://doi.org/10.1016/j.treopn.2026.07.007).

- **Fig.1 (p.909): four interacting pillars.** Its caption links biological data/prior knowledge, molecular structure-function relationships, perturbations/temporal dynamics and automated experimentation around an AI virtual cell. Prediction, validation and modeling form an iterative loop. The central causal/context-aware description is the proposed framework, not a causal-identification result established by this review.
- **Fig.2 (p.911): complementary data foundations.** Its caption connects single-cell atlases, perturbation atlases, spatial transcriptomics and multi-omic measurements to an integrated cell-state representation and virtual-cell model. The causal labels describe the intended integration; combining modalities alone is not shown here to establish causality.
- **Fig.3 (p.915): shared versus fragmented representations.** PanelA uses one shared cell-state representation for multiple readouts; panelB illustrates separate task-specific representations. The **in-figure** label beneath panelA says “without task-specific retraining”; that wording is not in the caption and should be read alongside the body's explicit fine-tuning and zero-shot limitations (pp.912-913). The picture is a conceptual contrast, not an ablation proving every listed task works without adaptation.
- **Fig.4 (p.916): experimental feedback.** Its caption follows virtual-cell modeling, in silico design, autonomous experimental execution, data acquisition and active learning. The neighboring text on p.915 states the large-scale prospective-validation gap; the cycle does not document a completed clinical intervention study.
- **Other structured content.** Box1 surveys initiatives (p.910), the Glossary defines terms (p.908), and Outstanding questions lists unresolved challenges (p.917). They are not additional numbered data figures. The author declaration says FigureLabs generated initial layouts for Figs.1-4, after which the authors vectorized, edited and validated them (p.918).

## Key innovation
The contribution is a synthesis: **connect reusable cell representations to intervention prediction and experimental feedback, while asking what evidence makes that connection trustworthy**. It distinguishes a foundation model from the functional goal of a virtual cell and makes simple baselines, leakage-resistant evaluation and laboratory translation central to the proposed development path (pp.908,912-913,915-918).

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

## Connections

- [src-ai-virtual-cell-2024](src-ai-virtual-cell-2024.md) (reviews) AI virtual cell: The review describes the earlier roadmap for the AI virtual cell, which set out principles for building AI virtual cells: large neural networks that combine several kinds of biological data and simulate how cells behave. It credits the roadmap with defining the concept and framing the review's priorities.
- [src-alphafold2-2021](src-alphafold2-2021.md) (reviews) AlphaFold 2: The review presents AlphaFold as showing that a learned model can infer protein structures directly from amino acid sequences. It sees such structural predictions as a further layer of information for virtual cell models.
- [src-alphafold3-2024](src-alphafold3-2024.md) (reviews) AlphaFold 3: The review describes AlphaFold 3 as extending structure prediction to interactions among proteins, nucleic acids and small molecules. Such predictions, it says, let researchers infer how molecular interactions influence later processes in the cell.
- [src-geneformer-2023](src-geneformer-2023.md) (reviews) Geneformer: The review explains how Geneformer ranks the genes of each cell by their expression level instead of using raw counts, which helps it carry knowledge from one dataset to another. It adds that its advantage over simpler methods is uneven.
- [src-scbasecount-2026](src-scbasecount-2026.md) (reviews) scBaseCount: The review presents scBaseCount as one of the data collections in a large open atlas of cells: it spans many species, is checked for quality automatically, and is free to use for training computer models of cells.
- [src-scgpt-2024](src-scgpt-2024.md) (reviews) scGPT: The review explains how scGPT learns by predicting hidden gene activity in data from human cells and can be trained further for specific tasks. It reports that simpler methods could better predict how cells respond to interventions.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: The review discusses fine-tuning of virtual cell models, for example on data from experiments that intervene on cells, so that they predict how gene expression responds. It counts the fact that many models still need such task-specific training among their present shortcomings.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: The review pictures a shared internal representation of the cell's state, into which several kinds of cell data are encoded. Different tasks, such as naming the cell type or predicting a response to an intervention, can start from it.
- [zero-shot](../concepts/zero-shot.md) (related) Zero-shot learning: The review discusses zero-shot use, that is, applying a pretrained model to a new task without training data for that task. It reports a study in which single-cell models used this way often failed to outperform established tools.

## Common confusions
- **Foundation model versus virtual cell.** The former describes broad pretraining/adaptation; the latter describes a response-prediction function in this review. A fine-tuned foundation model is one route, alongside other statistical or mechanistic models (p.912).
- **Cell representation versus intervention model.** The review says learned representations have been shown to encode coexpression and gene-regulatory network structure rather than the signaling relationships that drive cell responses to perturbations, which limits their ability to generalize to unseen interventions (p.913; [representation context](../concepts/embedding-space.md)).
- **More modalities versus identified causal effects.** Complementary measurements enrich cell-state information, but the authors still require perturbation data, careful design and validation to address causality (pp.913-914,917).
- **Zero-shot versus fine-tuned performance.** A favorable adapted result cannot be read as evidence of strong performance without task-specific training, especially given the zero-shot caveats and Fig.3 wording (pp.912-913,915; [zero-shot](../concepts/zero-shot.md), [fine-tuning](../concepts/fine-tuning.md)).
- **In silico prioritization versus validated programmable biology.** A suggested intervention is a hypothesis to test. The closed-loop translational advantage is not yet prospectively established at scale in the account given here (p.915).
- **A reviewed statistic versus a new result.** The selected quantities above are this review's summaries or illustrations; the article does not run the experiments or provide a common protocol enabling direct ranking of all discussed models (complete pp.907-920).

## Glossary terms
- **Virtual cell:** in this review's operational usage, a model predicting how cell state changes under genetic or chemical perturbation (pp.908,912).
- **Foundation model:** a broadly pretrained neural network that can be adapted to downstream tasks; useful representations do not guarantee every proposed task succeeds (pp.908,912-913).
- **Perturbation atlas:** a resource linking genetic/chemical interventions to measured cellular responses (pp.909-910).
- **Spatial transcriptomics:** expression measurement retaining tissue-location information (pp.908,910-911).
- **Shared latent cell-state representation:** an encoding intended to support multiple downstream tasks (Fig.3, p.915).
- **Active learning:** choosing informative experiments to reduce uncertainty and refine a model (pp.915-916).
- **Programmable biology:** designing interventions intended to drive cells toward desired states, with experimental confirmation still needed (pp.908,914-917).

## Quotes
- “Virtual cells can be fine-tuned foundation models, but do not have to be.” (p.912, “Architectures for learning cellular representations”; typographic ligatures and line wrapping normalized).

## Open Questions
- “When, if ever, do single-cell foundation models improve over simple linear or mean-expression baselines for perturbation prediction?” (p.917).
- Which representations encode signaling dependencies for unseen interventions rather than only coexpression or gene-regulatory structure? (pp.913,917).
- Which benchmarks withstand metric gaming and overlap between pretraining and evaluation data? (pp.913,917).
- What prospective, large-scale experimental evidence would establish the proposed closed loop's translational benefit? (pp.915,917).
- How should direct and indirect intervention effects, uncertainty, biological context and temporal dynamics be distinguished? (pp.913,916-917).
- What data standards, model governance and equitable compute access are needed before clinical translation? (pp.917-918).
