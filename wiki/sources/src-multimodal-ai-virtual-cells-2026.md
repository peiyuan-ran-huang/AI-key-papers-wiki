---
title: "Multimodal artificial intelligence for predictive and programmable virtual cells"
type: source
tags: [AI, multimodal, virtual-cell, foundation-model, single-cell, perturbation]
created: 2026-11-08
last_updated: 2026-11-08
status: draft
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
---
> **Status: `draft` (has not passed the checks).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Multimodal artificial intelligence for predictive and programmable virtual cells (2026)

## TL;DR
This **Review** connects single-cell, perturbation, spatial and multi-omic data to models that predict cellular responses and, eventually, help design interventions. Its central caution is that learning useful cell representations does not establish causal understanding, reliable transfer to unseen interventions or clinical utility: simple baselines can match or outperform current foundation models, and experimental validation remains necessary (pp.907,912-913,915-918).

## 🎓 For the newcomer
- **Intuition.** A cell atlas tells us what cells look like in measured conditions. A useful virtual cell should also help predict what changes after a drug or gene edit. The authors argue that this needs complementary molecular measurements, intervention data, tissue context and laboratory tests of the predictions, rather than model scale alone (pp.907-913,916-918).
- **Prerequisites.** Start with [learned representations](../concepts/embedding-space.md), [self-supervised learning](../concepts/self-supervised-learning.md), [fine-tuning](../concepts/fine-tuning.md) and [zero-shot prediction](../concepts/zero-shot.md). A representation describes a cell numerically; predicting a response requires a task that connects an intervention and its context to an outcome (pp.911-914).
- **Analogy (epidemiology; analogy only).** Think of a common set of cohort variables that can support several prediction tasks. Having reusable variables does not itself identify a treatment effect. Similarly, a shared cell representation can support several readouts, but the paper calls for perturbation data, careful experimental design and prospective testing before treating predicted changes as reliable intervention effects (pp.915-917). Cells and cohorts are different units; this analogy does not turn a cellular predictor into a clinical causal model.
- **Why it mattered.** The review brings data resources, representation learning and experimental design into one research roadmap, while making baseline comparisons and the gap between computational prediction and wet-lab outcomes central evaluation questions (pp.908,912-913,915-918). It does not present a newly trained model or a new experimental benchmark.

## Background
Krish W. Ramadurai and Abhirup Banerjee review the transition from mechanistic cell simulations toward models learned from large biological datasets. Their organizing question is how increasingly fragmented atlases, models and programmable-biology tools could combine into a predictive platform, rather than simply accumulate more data or parameters (pp.907-908).

The paper distinguishes **foundation models**, pretrained on large single-cell corpora for adaptation to downstream tasks, from **virtual cells**, designed to predict responses to perturbations. A virtual cell may use a fine-tuned foundation model, but the review also includes mechanistic, knowledge-graph and simple regression approaches within that functional scope (p.912). The frontmatter therefore uses `architecture_family: other` and `paradigm: other`: this is a review spanning approaches, not a specification of one transformer or one training paradigm.

**Source scope.** The supplied journal PDF contains the complete fourteen-page article, printed pp.907-920, including four figures, Box1, the Glossary, Outstanding questions, declarations and references. The owner confirmed after checking the publisher that there is no supplementary material. Title, author pair and DOI agree between the PDF and the [publisher's indexed article record](https://www.sciencedirect.com/science/article/pii/S3117347026000817); the supplied PDF prints the October2026 issue and page range, whereas the indexed web record still labels its version Corrected Proof. This draft uses the supplied journal PDF. Descriptions of studies cited by the review remain **secondary summaries**, not independently re-evaluated results of those studies.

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
The proposed closed loop is virtual-cell prediction and in silico design → experimental perturbation and measurement → new molecular data → uncertainty-driven experiment selection and model refinement → further prediction (pp.915-916, Fig.4). Active learning is used to prioritize informative experiments, not merely to choose whichever predicted intervention looks best. Applications discussed include AI-designed CRISPR tools, transcription-factor interventions and cell-state reprogramming (pp.914-915).

The authors explicitly say that the hypothesized benefit of closing the computational-to-experimental translation gap **has not yet been prospectively validated at scale**, and that in silico predictions often fail to translate to wet-lab outcomes (p.915). Their proposed workflow is consequently an agenda for testing, not a demonstrated therapeutic optimization system in this article.

## Results
**No original model-comparison experiment is reported in this review.** The following are selected quantities and findings **as reported by the review**, with its source-reference numbers retained for traceability. They are not a harmonized benchmark, and no new estimates, confidence intervals or significance tests are calculated here.

| Topic | What the review reports | Scope and locator |
|---|---|---|
| Tahoe-100M | approximately 100 million single-cell transcriptomes; 379 small molecules; approximately 50 cancer cell lines | Multiple doses are mentioned; the review attributes this resource description to ref.28. These are corpus descriptors, not prediction performance (p.909). |
| CellFM | more than 100 million human cells | Training-data scale as summarized from ref.54, not evidence that scale alone guarantees transfer (p.912). |
| scGPT intervention prioritization | the likely source appears in over 70% of cases among the top five predictions | The review attributes the statement to ref.50; its sentence does not define the evaluation denominator or precisely what counts as the likely source. It is not top-one accuracy or clinical treatment success. Its neighboring CRISPR-response discussion also notes that benchmark gains can disappear against simple baselines (p.912). |
| State perturbation prediction | approximately 50% greater accuracy than earlier models | Secondary summary attributed to ref.28. The sentence does not supply a named metric, denominator, uncertainty estimate or matched comparison protocol; do not reinterpret it as a percentage-point gain or a general superiority claim (p.912). |
| Regulator combinations | ten factors require more than 1000 experiments; 20 factors produce more than one million combinations | The authors' illustrative combinatorial motivation for prioritizing interventions, not experiments they ran (p.914, ref.75). |

The review's more consequential synthesis is **conditional performance**. It reports evaluations in which averaging training examples, linear models or mean-expression baselines match or exceed foundation models on perturbation prediction; zero-shot scGPT/Geneformer evaluations also do not consistently beat tools such as scVI, Harmony or principal component analysis for the tasks discussed. Fine-tuning can improve performance, but usefulness depends on task and context (pp.912-913; refs.51,52,55,58,59). The Virtual Cell Challenge is cited as showing metric-gaming concerns and no clearly dominant model class; growing overlap between pretraining and evaluation data is another concern (p.913, ref.60). These statements must not be collapsed into either “foundation models always win” or “foundation models never help.”

**Limits of this evidence.** The review links current representations more closely to coexpression and gene-regulatory structure than to the signaling dependencies needed for unseen interventions; static cell snapshots also leave temporal dynamics as a relatively unexplored direction (p.913). It stresses context-dependent generalization, prospective wet-lab validation, interpretability limits, compute access and governance (pp.916-918). Its high-level diagrams use causal language more strongly than those caveats warrant for current systems. Attention weights and related interpretation tools are presented as hypothesis-generating, not replacements for mechanistic knowledge (p.917).

**Secondary-reference caution.** For example, Box1 associates contemporary CZI model benchmarks with ref.26, whose bibliography entry is a 2022 atlas-integration benchmark; its State discussion cites ref.28, listed as the Tahoe-100M atlas preprint. This draft preserves those locators without treating them as independently established support for every initiative/model attribution. Checking those underlying sources belongs to later audit; no unsupported metric definition or stronger causal claim is supplied here (pp.910,912,919).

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
`lineage: []` records no identified **per-work derivation claim by this review**, after reading the complete pp.907-920. Bunne et al.'s virtual-cell roadmap (ref.9) is explicitly presented as conceptual framing, and the Key references sidebar says it organizes this review's priorities. scGPT, Geneformer, CellFM, Nicheformer, AlphaFold and other methods are surveyed examples rather than individually claimed sources from which this review derives its own framework. The statements that single-cell foundation models adapt transformer architectures describe those third-party models; they do not establish this review's own methodological derivation from the Transformer (pp.907,911-914,918-919). No later descendant is established by this source.

## Connections
- [src-ai-virtual-cell-2024](src-ai-virtual-cell-2024.md) (relates-to) — the roadmap cited as ref.9. Both discuss representations and experimental validation; this review emphasizes the distinction between current capabilities and programmable-biology goals. Its operational perturbation-response definition does not replace the earlier Perspective's broader multi-scale scope.
- [src-alphafold2-2021](src-alphafold2-2021.md) (discusses) — the structural-prediction example cited as ref.29. A molecular structural layer is one input to the review's virtual-cell agenda, rather than a complete intervention-response model by itself (pp.910,913).
- [embedding-space](../concepts/embedding-space.md) (relates-to) — the shared latent representation in Fig.3 is a reusable numerical encoding; its usefulness depends on what it was trained and evaluated to support.
- [fine-tuning](../concepts/fine-tuning.md) (relates-to) and [zero-shot](../concepts/zero-shot.md) (contrasts-with) — the review separates downstream adaptation from performance without task-specific training data (pp.912-913). A shared representation does not erase that distinction.

## Common confusions
- **Foundation model versus virtual cell.** The former describes broad pretraining/adaptation; the latter describes a response-prediction function in this review. A fine-tuned foundation model is one route, alongside other statistical or mechanistic models (p.912).
- **Cell representation versus intervention model.** A vector capturing coexpression need not encode the signaling dependencies required to predict unseen perturbations (p.913; [representation context](../concepts/embedding-space.md)).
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
- When do foundation models add value beyond linear or mean-expression baselines for perturbation response, and under which adaptation protocol? (p.917).
- Which representations encode signaling dependencies for unseen interventions rather than only coexpression or gene-regulatory structure? (pp.913,917).
- Which benchmarks withstand metric gaming and overlap between pretraining and evaluation data? (pp.913,917).
- What prospective, large-scale experimental evidence would establish the proposed closed loop's translational benefit? (pp.915,917).
- How should direct and indirect intervention effects, uncertainty, biological context and temporal dynamics be distinguished? (pp.913,916-917).
- What data standards, model governance and equitable compute access are needed before clinical translation? (pp.917-918).

