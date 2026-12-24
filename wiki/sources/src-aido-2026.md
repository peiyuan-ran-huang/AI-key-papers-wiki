---
title: How to build an AI-driven digital organism
type: source
tags: [AI, foundation-model, biology, multiscale, multimodal, simulation]
created: 2026-10-04
last_updated: 2026-12-24
status: cross-verified
sources: [song2026aido]
citation_key: song2026aido
doi: 10.1038/s41591-026-04595-0
url: https://www.nature.com/articles/s41591-026-04595-0
year: 2026
category: health-bio
architecture_family: other
paradigm: multimodal
key_innovation: A three-stage engineering roadmap connects biological foundation-model modules across modalities and scales, then aligns the integrated system through joint optimization.
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-19
audited_by: paper-audit-v0.20.0
cross_model_verified_by: claude(claude-opus-5-5)
cross_model_verified_on: 2026-10-19
venue: Nature Medicine
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an Anthropic Claude model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# How to build an AI-driven digital organism (2026)

## TL;DR

Song, Segal and Xing propose an AI-driven digital organism (AIDO): an interconnected system of biological foundation models spanning molecules, cells, tissues, individuals and populations. Their roadmap first develops modules, then connects them, and finally jointly aligns them across scales. This Perspective describes a proposed engineering framework and its intended uses; it does not establish that a complete digital organism can already predict clinical intervention outcomes.

## 🎓 For the newcomer

- **Intuition.** A model of DNA, a model of cells and a model of patients each see part of biology. AIDO aims to connect their learned representations so that information can travel between scales: a molecular change informs a cellular prediction, while higher-level observations constrain the lower-level models.
- **Prerequisites.** Start with [self-supervised-learning](../concepts/self-supervised-learning.md) for learning from unlabeled data, [embedding-space](../concepts/embedding-space.md) for reusable numerical representations, [transfer-learning](../concepts/transfer-learning.md) for adaptation, and [contrastive-learning](../concepts/contrastive-learning.md) for learning relationships between representations.
- **Analogy — explicitly an analogy, not an identity.** Imagine linking molecular, tissue and longitudinal cohort models in epidemiology. A proposed intervention could be followed through those linked models, and patient-level measurements could help refine the molecular representation. This illustrates cross-scale information flow; it does not make a learned simulation an identified causal effect. The paper explicitly leaves correlation-versus-causation and experimental testing as challenges.
- **Why it mattered.** The Perspective puts a concrete integration roadmap around the ambition to move from biological models trained for separate tasks or modalities toward a reusable multiscale system. Its proposed value is more informative virtual experimentation before expensive physical experiments, conditional on reliability, evaluation and biological validity.

## Background

**Source and scope.** Le Song, Eran Segal and Eric Xing; Perspective; published online 13 August 2026; *Nature Medicine* 32, 3154–3163. This page uses the complete owner-supplied journal PDF, including Boxes 1–2 and references, through the annotation-safe extract. The publisher article page checked on 2026-10-04 exposes Figures 1–4 and no Supplementary Information listing; the local source inventory contains the main PDF only. The separately mentioned AIDO software and cell-simulator website were not executed or used as evidence for this page.

The paper contrasts task-specific models trained on limited labels with biological foundation models pretrained on large unlabeled datasets. Its central concern is that many existing models cover one modality rather than the connections between scales. DNA, RNA, proteins, regulatory networks, cell states and clinical phenotypes have distinct structures but interact biologically; treating them as unrelated tasks loses that context. (pp. 3154–3155.)

The proposed system needs representations tailored to biology, rather than assuming that tokenization and architectures designed for natural language suffice. Box 1 connects the feasible modules to available sequence, structure, interactome, cellular/spatial and population data. It also warns about batch effects, missing metadata, ancestry and healthcare-system imbalance, and the need for harmonization and external validation. All authors disclose a financial interest in GenBio AI. (Box 1, p. 3158; p. 3163.)

## Method

### What is represented and what the system should do

An AIDO is defined as an integrated multiscale system of biological foundation models. Encoders produce digital representations, such as vectors, of biological entities at appropriate resolutions. Representations may be precomputed or recomputed with new data and context, including interacting entities and spatiotemporal conditions. Biological constraints and hierarchical representations are part of the proposed integration, beyond collecting independent predictors. (p. 3155, “What is an AIDO?” and “Universal representations of biological entities”.)

The envisaged uses include prediction, generation, simulation and programmable biological design. Examples range from protein structure and perturbation-response prediction to virtual interventions and evolution under simulated selective pressures. These are desired capabilities of the framework, not demonstrations reported for a finished system in this article. (p. 3156; Fig. 2.)

### The three-stage construction roadmap

| Stage | Proposed work | Why the connection matters | Source |
|---|---|---|---|
| Divide and conquer | Pretrain interoperable foundation-model modules for biological modalities and scales. | Modules provide representations that can be adapted and combined, rather than requiring one monolithic model at the outset. | pp. 3157–3158; Fig. 3a |
| Connect the dots | Align, condition and cascade modules through architectures reflecting the central dogma, regulatory interactions and biological organization. | Information can cross modalities and scales instead of remaining inside independent models. | pp. 3158–3159; Figs. 3b, 4 |
| Align and optimize across scales | Wire modules into a networked system; propagate embeddings and supervisory feedback; jointly optimize multiscale objectives. | Higher-level outcomes can refine lower-level representations while retaining scale-specific biological constraints. | p. 3160; Fig. 3c |

The suggested self-supervised objectives include masked language modeling, next-token prediction, autoencoding and contrastive learning. The architecture discussion includes equivariant structural models, sparse/hierarchical genomic models and asymmetric encoder–decoder strategies for single-cell data. `architecture_family: other` classifies this proposed system-level framework; it is not a claim that its components exclude transformers. (pp. 3157–3158.)

### Reusable integration principles

- **Markup biological sequences.** Encode structured annotations and correspondences between DNA, RNA and proteins so that a model can learn across sequence types. This is proposed as a way to capture central-dogma relationships. (p. 3158 and Fig. 4a.)
- **Multidimensional positional context.** Represent relationships along multiple axes, such as aligned sequences or spatially arranged cells. The examples include two-dimensional positional encoding; the article does not specify a universal implementation or training recipe. (p. 3159 and Fig. 4b.)
- **Differentiable computation graphs.** Connect lower-level embeddings through graph/message-passing structures to higher-level models. DNA and interactome embeddings can inform a cell model, while higher-level constraints refine lower-level representations. (p. 3159 and Fig. 4c–d.)
- **Joint alignment without overwriting specialized knowledge.** Optimize a weighted combination of objectives at different scales, respecting the constraints encoded during module pretraining. The Perspective gives this principle in prose, without a fitted objective, calibrated weights or a full implementation. (p. 3160.)

### Adaptation, simulation and validation

Task-specific heads can be trained on relatively small labeled datasets, while continual pretraining adapts modules using unlabeled data from a target context. Disease-specific wiring then connects adapted modules across scales. The proposed world model extends this toward action-conditioned dynamics: current biological state plus an intervention yields simulated future states, including sequences of interventions. (p. 3160.)

Box 2 is an **illustrative proposed metabolic-disease workflow**: adapt the system to liver biology; validate against known statin–HMGCR biology; search for targets; generate molecules or interventions; simulate their multiscale effects; predict patient outcomes; and use experimental feedback for refinement. Its atorvastatin/HMGCR and hepatocyte examples are validation targets and workflow examples, not newly measured treatment effects. (Box 2, p. 3161.)

## Results

The article reports a roadmap and an evaluation agenda rather than a new end-to-end experimental comparison of a complete AIDO. Its numerical contextual claims must retain their attribution:

| Claim in the Perspective | Scope of the claim | Source |
|---|---|---|
| Model parameters “exceeding 100 billion” | A statement about existing biological models, citing xTrimoPGLM (ref. 10); not the parameter count of a complete AIDO. | p. 3155 |
| Components evaluated across “more than 300 tasks” | The authors' report about their own component-development efforts, with refs. 29, 30, 34–37. The Perspective does not tabulate the task-level results. | p. 3161, “Benchmarking and evaluation” |

The authors propose predictive accuracy approaching experimental reproducibility limits as an operational success criterion. They expect progress to be incremental from molecular fidelity toward cellular, tissue, organ and organism-level performance. Evaluation must cover individual modules **and** cross-scale integration, rather than one leaderboard metric; examples include ProteinGym, scPerturb, GDSC, UK Biobank and the Human Phenotype Project. This is an evaluation proposal, not a demonstrated system-wide accuracy result. (pp. 3160–3161.)

**Limits and adoption conditions.** The paper explicitly calls for methods to connect latent representations to mechanisms, quantify uncertainty, distinguish correlation from causation and provide experimentally testable explanations. It also calls for data provenance, reproducibility, population-aware benchmarking, protected adaptation on private data and computational safeguards against harmful biological use. Openness and safety remain in tension because biological functions are context dependent and technologies may be dual use. (p. 3162.)

## Figures

**[figure-extract-deferred]** No standalone raster captures or figure manifest are included. The descriptions below come from the printed figure captions and, where explicitly indicated, in-figure labels in the annotation-safe text extract. They do not claim visual inspection of every panel. Collective attribution: Song, Segal and Xing (2026), *How to build an AI-driven digital organism*, Figs. 1–4 and Boxes 1–2.

- **Figure 1 (p. 3155): Biology as a multiscale system.** The caption places biological phenomena in an interconnected hierarchy. In-figure labels distinguish molecular, intracellular, intercellular, tissue/organ, individual, and population/pathogen-network scales and list corresponding data and applications.
- **Figure 2 (p. 3156): AIDO as a multiscale computational representation.** The caption describes information propagation across biological representations for prediction, generation, simulation and inverse design. The labels include protein–drug interactions, cell response and simulation paths.
- **Figure 3 (p. 3157): Three-stage roadmap.** Its caption distinguishes module development, cross-modal integration, and a jointly optimized network carrying representations and supervisory signals across scales.
- **Figure 4 (p. 3159): Integration principles.** The caption's four panels cover central-dogma markup, two-dimensional positional encoding, graph/message-passing integration, and a cell model combining DNA and interactome embeddings through a differentiable computation graph.
- **Box 1 (p. 3158): Available data.** Inventories resources and the data-quality, harmonization, representation and privacy issues involved in using them.
- **Box 2 (p. 3161): Metabolic-disease workflow.** Gives the proposed sequence from disease adaptation and validation to target discovery, intervention design and multiscale evaluation; it is an illustration, not a trial or benchmark table.

## Key innovation

The central proposal is a modular engineering path toward a jointly optimized biological system across scales. Its distinctive step is to move from interoperable modules to bidirectional cross-scale alignment, where phenotype-level constraints can refine molecular representations while preserving specialized biological knowledge. A world model of intervention-conditioned biological dynamics is a further direction, not a capability certified by this Perspective.

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

**Line of research**

- Graph neural networks and message passing as the way to join modules of different scales: Kipf and Welling 2017, Dai et al. 2016, Gilmer et al. 2017, cited together.
- Two-dimensional position encodings for alignments and spatial data: MSAGPT 2024, Sun et al. 2024, Li et al. 2024, cited together.

## Connections

- [src-ai-virtual-cell-2024](src-ai-virtual-cell-2024.md) (compares-with) AI virtual cell: The AIDO perspective describes the earlier work as calling for a virtual cell and says it offered no workable way to build one. The perspective outlines how to build its own system.
- [src-native-biological-lm-2026](src-native-biological-lm-2026.md) (contrasts-with) Native biological language models: This perspective proposes connecting models for individual kinds of biological data and scales. The other argues that it is futile to expect AI to reconstruct how living systems behave as a whole from isolated parts, and proposes grounding models in data on recurring biological processes.
- [src-alphafold2-2021](src-alphafold2-2021.md) (cites) AlphaFold 2: AIDO names AlphaFold as one of the advances in predicting protein structures, in its survey of existing biological models; most of these, it says, are built for a single kind of data, which is the gap that AIDO is meant to close.
- [src-ai-ready-biological-data-2026](src-ai-ready-biological-data-2026.md) (related) Four questions for AI-ready biological data: Both ask what biological data must be like before AI models can rely on them. AIDO calls for harmonising data of different kinds and scales; the other paper argues that readiness is not a property of a dataset but depends on data, models and changing scientific knowledge staying in line.
- [contrastive-learning](../concepts/contrastive-learning.md) (related) Contrastive learning: The paper names contrastive learning as one of several ways to pre-train foundation models, the building blocks of its planned digital organism, on data without labels.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (related) Self-supervised learning: The building blocks of the planned digital organism are foundation models, which are first trained by self-supervised learning: they learn from vast amounts of data without labels.

## Common confusions

- **AIDO vs a single model.** The system is envisioned as interconnected modules across modalities and scales; a component's benchmark does not evaluate the whole system.
- **Virtual cell vs digital organism.** The paper describes the earlier virtual-cell proposal (ref. 20) as a call to build such a model “at the cellular scale” that “did not provide a viable engineering approach to build it” (p. 3155). The contrast the paper draws is the engineering approach, while AIDO's own stated scope runs from molecular up to organ, organismal, population and evolutionary scales (p. 3155); this does not mean the virtual-cell proposal leaves out molecules or tissues, since it already spans molecular, cellular and multicellular representations (see [src-ai-virtual-cell-2024](src-ai-virtual-cell-2024.md)).
- **Simulation vs validated causation.** Intervention-conditioned trajectories are intended capabilities. The authors explicitly require methods to distinguish correlation from causation and experimentally test mechanistic explanations.
- **Joint optimization vs concatenating outputs.** The roadmap's final stage includes feedback and alignment across levels, not just collecting modality-specific predictions.
- **Article vs implementation.** A software repository or separate simulator bearing the AIDO name does not establish that the complete vision in this journal article is realized.
- **Proposed clinical applications vs clinical efficacy.** The metabolic-disease example describes a possible development cycle, rather than evidence of improved patient outcomes from a deployed system.

## Glossary terms

- **AIDO:** an AI-driven digital organism, proposed as an integrated multiscale system of biological foundation models.
- **Biological foundation model:** a reusable representation model pretrained on large biological datasets and adaptable to downstream tasks.
- **Universal representation:** a digital encoding of a biological entity at a useful level of granularity, potentially conditioned on context.
- **Central dogma:** the DNA/RNA/protein relationships the paper proposes encoding in cross-modal models.
- **Differentiable computation graph:** connected computations through which representations and learning signals can propagate.
- **Continual pretraining:** further pretraining on new unlabeled biological data to adapt a module to a context.
- **World model of biology:** the proposed extension that models biological dynamics under interventions and environmental changes.
- **Inverse design:** proposing changes intended to achieve desired phenotypes or functions.

## Quotes

- “actionable empirical understanding” — p. 3156, “Benefits of an AIDO”.
- “Benchmarking and evaluation” — p. 3160, the heading introducing the evaluation agenda.

## Open Questions

1. Which standardized tasks can measure whether cross-scale integration improves on independent component models?
2. How should task weights and constraints preserve local biological fidelity during system-wide alignment?
3. What evidence would validate simulated intervention trajectories, rather than only observational predictions?
4. How can models generalize across laboratories, ancestries and healthcare settings with uneven data coverage?
5. How should uncertainty, mechanism-level explanations, protected collaboration and biological safety be implemented and tested?
6. How much of the complete integrated vision is supported by component results, as distinct from future engineering work?
