---
title: "Designing protein structures from natural language (Prompteina)"
type: source
tags: [protein-design, natural-language-conditioning, flow-matching, transformer, multimodal, agent, health-bio]
created: 2026-11-11
last_updated: 2026-11-11
status: draft
sources: [lee2026prompteina]
citation_key: lee2026prompteina
arxiv_id: "2610.13917"
url: "https://arxiv.org/abs/2610.13917v2"
year: 2026
category: health-bio
architecture_family: transformer
paradigm: generative
task: text-conditioned-protein-structure-generation
venue: "arXiv preprint, v2 (13 October 2026)"
key_innovation: "Prompteina adapts a pretrained all-atom protein generator to natural-language conditioning through global and residue-level text pathways and supervised text-residue alignment."
lineage: []
---
> **Status: `draft` (has not passed the checks).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Designing protein structures from natural language (2026)

## TL;DR

Prompteina turns a natural-language protein specification into an amino-acid sequence and an all-atom structure. It adds text conditioning and text-residue alignment to Complexa, then tests structural control, agent-guided binder design and experimental binding against GM2A. Its strongest evidence is broader control over the evaluated properties plus a prospective binding proof of concept; its computational confidence scores do not establish biological function or clinical benefit (§§2-3; App. I).

**Source and draft boundary.** Joseph Lee and colleagues, arXiv:2610.13917v2, 13 October 2026. The supplied PDF contains the main paper and Appendices A-I (54 physical pages). Annotation-safe text was read completely across the writing session and two read-only source-preparation readers; selected safe renders were inspected, not every graphical element. No separate supplement is required for those appendices. Code, data and weights linked by the authors were not downloaded or executed. This page remains an ingest-only draft awaiting scientific audit and cross-model verification. Locators below refer to this PDF version.

## 🎓 For the newcomer

- **Intuition.** A protein designer may want a particular overall fold, a bond between particular residues, or a binding surface of a particular size. Many existing generators require a different input format for each request. Prompteina learns to interpret descriptions through one language interface, with one pathway for the whole description and another linking individual words to protein residues (§§1-2).
- **Prerequisites.** [Embeddings](../concepts/embedding-space.md) represent the text numerically; [cross-attention](../concepts/cross-attention.md) lets protein residues read text features; [fine-tuning](../concepts/fine-tuning.md) adapts a pretrained generator. [Variational autoencoders](src-vae-2013.md) and [denoising generative models](src-ddpm-2020.md) provide background for the latent representation and iterative generation, without making those papers identical to this flow-matching model.
- **Analogy — not an identity.** Think of a research protocol that states both the overall study design and requirements for particular variables. A global summary supplies the broad plan, while a mapping links each detailed requirement to the relevant variable. Prompteina similarly combines a pooled description with residue-level text conditioning. The analogy concerns specification and alignment; it supplies no epidemiological estimand or causal guarantee.
- **Why it mattered.** The paper demonstrates a way for language-model agents to pass richer scientific design intentions to a specialist structure generator. It evaluates whether that interface helps beyond using an agent to fill an existing model's fixed inputs, rather than treating fluent design descriptions as evidence that a protein works (§§3.2-3.3).

## Background

Protein structure generators already support controls such as fold labels, motifs and target hotspots, but these controls often have separate representations and training procedures. Text-guided sequence generators such as Pinal and BioMatrix first produce sequences that are subsequently folded; Chroma uses a separate captioning model to guide sampling. Prompteina directly conditions joint sequence/structure generation on text (§§1, 3.1.1, 4).

The work combines a paired caption dataset, an adapted all-atom generator and agent-driven design experiments. Natural language is the conditioning interface; Complexa's structure-generation machinery remains the starting model (§2.2; App. C.1).

## Method

### Paired text-structure data

Prompteina-Data combines PDB experimental protein chains, AlphaFold Database predicted monomers and Teddymer synthetic dimers. Each chain is captioned independently. The paper reports **1.8M entries and 52.4M captions**, averaging **29 captions per entry**, with up to **59 annotations per entry**. These are caption-corpus counts, not a claim that all entries survive the subsequent training filters (§2.1; App. B.1, Table 5).

Annotations cover global properties and residue-specific properties, including fold class, compactness, disulfide bonds, catalytic sites and contacts. Qwen3-235B-A22B converts sampled annotation subsets into captions. Where reliable, residue positions are matched to text spans using regular expressions and TF-IDF-weighted matching; missing spans remove that alignment annotation while retaining the caption-structure pair (§§2.1-2.2; App. B).

Caption fidelity is imperfect: an LLM judge's **80-caption** sample gives **97.8% recall, 89.8% precision and 95.7% accuracy**. Appendix B.5 attributes much of the precision loss to unsupported numerical specificity. These annotation-quality metrics are neither complete-corpus validation nor protein-generation success rates (Table 6).

### Two conditioning pathways and an alignment objective

The inherited Complexa representation combines backbone coordinates with side-chain latents. Its transformer denoiser generates those states, and a frozen VAE decodes them into all-atom coordinates and an amino-acid sequence. The frontmatter's `transformer` classification refers to that denoiser; the full system also contains frozen text encoders and a VAE (§2.2; App. C.1).

- **Global conditioning:** a pooled embedding from frozen Qwen3-Embedding-8B enters adaptive layer normalization.
- **Residue-level conditioning:** protein states query frozen Qwen3-8B text features through cross-attention inserted before protein self-attention. Text supplies the keys and values. A learned, zero-initialized gate controls each cross-attention update (App. C.2-C.5).
- **Supervised alignment:** an auxiliary head predicts which caption tokens correspond to each residue. Its weighted binary cross-entropy upweights the sparse aligned pairs; examples without valid alignment receive zero alignment loss (§2.2; App. C.4).

Training first warms up new conditioning parameters with the denoiser frozen, then jointly adapts the generator on text-structure pairs. Alignment fine-tuning freezes the denoiser and selectively updates the text/alignment pathway. Binder training then conditions on a fixed target while generating the binder. Both text encoders remain frozen throughout. Rare-feature rebalancing and a changed noise schedule are additional training changes, so the final results cannot be attributed to the language interface alone (§2.3; Apps. C.6-D).

At inference the inputs include a prompt and protein length; binder design additionally takes a target structure and optional target contact residues. Classifier-free guidance changes the strength of text conditioning. The auxiliary alignment head is not required at inference (§§2.2-2.3).

### Binder experiments and their measurements

For the agentic benchmark, Claude Opus 4.6 researches each target and writes **200 specifications per model** across **20 targets**, using only properties each model's interface supports. Baselines include Complexa, RFdiffusion3 and BoltzGen. Complexa is evaluated without agent specifications because its released checkpoint supports no additional input properties (§3.2.2; App. G.3).

The main binder score is ESMFold2-Fast **ipSAEmin**, a predicted interface-confidence measure. The paper reports an **expected top-k** statistic: it averages each target's mean score among its best k designs, using weights proportional to 1/k, before averaging over targets. It is not the score of the single best binder or an experimentally measured affinity (§3.2.2, Eq. 2).

Sequence conditions are **self** (the generated sequence), **MPNN** (full ProteinMPNN redesign) and **MPNN-FI** (redesign that preserves generated interface residues). Iterative experiments use **four rounds of 50 designs**, matching the **200-design** i.i.d. budget; later rounds receive prior computational scores (§§3.2.2-3.2.3).

## Results

### Structural and functional control

Prompteina leads the evaluated text-guided baselines on **15 of 18 structural tasks**. Its interface supports all five evaluated property groups, but specialist controls can still do better: Table 1b reports RFdiffusion ahead on strand and sheet counts. This is benchmark-scoped evidence, not universal superiority (§3.1.1; Tables 1, 11).

The sequential alignment comparison shows a trade-off, not improvement on every property (Table 10, physical p29):

| Metric | Before alignment | After alignment |
|---|---:|---:|
| CATH class accuracy (%) | 94.0 | 96.0 |
| CATH architecture accuracy (%) | 55.5 | 51.1 |
| Disulfide count (Spearman ρ) | 0.054 | 0.294 |
| Salt bridge count (Spearman ρ) | 0.566 | 0.663 |

This checkpoint is trained from the preceding checkpoint, separately from Table 8's shared-parent ablations. Both use length-matched evaluation and CFG **w = 2.0**.

Functional prompts cover **122 families**. Table 2 selects each model's highest mean across four prompt formats. Prompteina has the highest mean ProTrek sequence and structure similarities, but Appendix F's paired comparison with Pinal leaves both unweighted differences unresolved. With pLDDT weighting, the sequence difference resolves while the structure difference does not. These are embedding-similarity and predicted-confidence evaluations, not assays of the specified functions (§3.1.2; App. F).

### Interface control and agent-guided design

Across **20 targets**, requested interface residue counts from **8 to 30** track realized counts with **Spearman's ρ = 0.994-1.000** and linear-fit **R² = 0.916-0.996**. This establishes count steering under the reported setup, not that a larger interface always improves experimental binding (§3.2.1; Fig. 8).

Table 3 reports expected top-k ipSAEmin (physical p8; higher is better):

| Method | Agent | self | MPNN | MPNN-FI |
|---|---|---:|---:|---:|
| Prompteina | Yes | 0.455 | 0.584 | 0.549 |
| Complexa | No | 0.400 | 0.538 | 0.510 |
| BoltzGen | Yes | 0.359 | 0.575 | 0.490 |
| BoltzGen | No | 0.376 | 0.577 | 0.493 |
| RFdiffusion3 | Yes | 0.237 | 0.559 | 0.454 |
| RFdiffusion3 | No | 0.251 | 0.563 | 0.469 |

Prompteina leads this aggregate statistic in all three sequence conditions, although it does not lead at every individual design budget under full redesign (App. G.5). Its margin narrows under full redesign, so the table should not be reduced to an unqualified gain from adding an agent. Restricted-input comparisons give **0.455** for fold + shape + interface, **0.364** for fold + shape, and **0.362** for fold only (Table 4). The agent replans under each restricted interface, including its epitope and length choices; this is not otherwise-identical prompt deletion (App. G.8).

On the hardest **7** targets, iterative optimization's mean top-8 gain over each model's matched-budget i.i.d. generation is **+0.105** for Prompteina and **+0.067** for BoltzGen. The paper's **57% larger** claim refers to this gain comparison, not a binding hit rate or a percentage-point increase in affinity (§3.2.3; Table 30, physical p51).

### Prospective GM2A experiment

The campaign generates **1,000 designs**, selects **90** for experimental testing, and assays **89** expressed designs by surface plasmon resonance. Adaptyv classifies **nine binders**; **eight** have fitted apparent dissociation constants. **Six sub-micromolar binders** correspond to the paper's **6.7% assay hit rate**, a narrower numerator than all nine classified binders (§3.3; App. I).

The strongest binder's overall apparent **KD is 107.4 nM (95% CI: 80.9-142.5 nM)** in Appendix I.2; the main text and Table 32 summarize it as **107 nM**. The **68.8 nM** value in Figure 1 is the best replicate, not that overall fit. Figure 6's structures are computational predictions, not experimentally determined complex structures. The tested sequences include redesign: Table 32's strongest binder is in the **MPNN** condition, so this experiment does not validate the generator's original sequence for every backbone.

### Interpretation limits

- Caption quality and text-span matching were assessed on small samples; neither is perfect. The language-conditioning result also depends on rebalancing, the noise schedule and fine-tuning choices (Apps. B-D).
- Monomer designability uses best-of-eight ProteinMPNN sequence design followed by ESMFold, on a sampled evaluation subset. It is a refolding proxy and does not require the generator's own sequence to realize its backbone (App. E.2).
- Novelty comparisons use model-specific reference sets and omit Teddymer; Appendix E.3 warns that absolute novelty may be overstated and cross-model comparisons are descriptive.
- ProTrek similarity is a proxy for functional consistency. Appendix F also notes overlap between this evaluator and Pinal's data-selection/training procedures.
- Interface-score calibration is not independent of all prior selection and development choices, and it covers only single-chain targets, whereas three benchmark targets contain multiple chains. Neither computational rankings nor the selected single-target GM2A campaign establish a prospective success rate across new targets (Apps. G.4, I.1).

## Figures

**[figure-extract-deferred]** No figure images are embedded or saved in the tracked figure namespace. The following inventory is based on the verbatim figure captions; the descriptions paraphrase those captions. The safe physical-p9 render was also viewed for Figures 5-6. Other figure graphics are not claimed as visually verified. Source for all nine figures: Lee et al. (2026), *Designing Protein Structures from Natural Language*, arXiv:2610.13917v2.

- **Figure 1 (p1):** the natural-language design interface, agentic binder design and experimental GM2A example. Its caption explicitly labels 68.8 nM as the best replicate.
- **Figure 2 (p3):** annotation curation, caption generation, text-residue alignment and the conditioning/training pipeline.
- **Figure 3 (p5):** examples of global, residue-specific and combined structural constraints.
- **Figure 4 (p7):** requested versus realized interface counts and selected TrkA complexes.
- **Figure 5 (p9):** iterative versus i.i.d. improvement for Claudin-1, with planning excerpts and selected designs.
- **Figure 6 (p9):** six sub-micromolar GM2A binders, the strongest design's prompt and replicate-level SPR sensorgrams.
- **Figure 7 (p33):** generated monomers superposed with their best-of-eight refolds.
- **Figure 8 (p39):** interface-residue count steering across targets.
- **Figure 9 (p42):** agent specifications and diverse CD45 designs.

## Key innovation

The contribution is a common language interface for global and residue-level protein specifications, trained with a large paired caption corpus and explicit text-residue supervision. The binder experiments test its practical consequence: an agent can revise richer specifications after feedback, while a specialist generator realizes them as structures. Broader expressivity and successful binding are separate evidential steps (§§2-3).

## Lineage

**Builds on — no keys emitted after the role test (`lineage: []`).** This does not mean that no predecessors are named. The paper says it "builds on the pretrained Complexa model" (§2.2), then describes retaining its representation and initializing from its checkpoint (App. C.1). Complexa is a constituent that is further trained; it is withheld under ADR 0024's ordered constituent test and modified-base-model ruling.

The text-conditioning discussion individually attributes components to Imagen, SDXL/rectified-flow image work, Stable Diffusion, DiT, PixArt-α and classifier-free guidance (App. A, physical p21). These are described as components that Prompteina adapts and instantiates, not separate ancestors inferred from architectural resemblance. The PixArt-α staged-training procedure is explicitly followed (App. C.6); the supervised alignment head follows token-level supervision in Wang et al. (2024), *TokenCompose* (§2.2). The paper describes these procedures as mechanisms it uses, so they remain ingredients under ADR 0021/0024. Table 10 is a sequential alignment comparison, not a shared-parent ablation. Frozen Qwen encoders, datasets, baselines and evaluation tools stay in method/comparison prose. This withholding is based on their reported roles, not on whether they have vault pages.

**Led to.** No later descendant is established by this source snapshot; no forward derivation edge is asserted.

## Connections

- [cross-attention](../concepts/cross-attention.md) (uses) — protein residue queries read text-token keys and values.
- [fine-tuning](../concepts/fine-tuning.md) (uses) — conditioning warmup, continual pretraining and alignment fine-tuning have distinct trainable/frozen components.
- [src-dit-2023](src-dit-2023.md) (relates-to) — the paper attributes pooled conditioning through adaptive layer normalization to DiT; this is a component connection, not an emitted lineage key.
- [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (relates-to) — Appendix A attributes denoiser cross-attention for text conditioning to this image-generation work.
- [src-alphafold2-2021](src-alphafold2-2021.md) (relates-to) — structure prediction provides background for understanding predicted structures and confidence; the predicted-structure database is a training source, distinct from prospective binding evidence.

## Common confusions

- **Protein generation versus protein prediction.** Prompteina designs sequence and structure from a requested specification. Subsequent folding/prediction models evaluate a candidate; that evaluation is not an experiment (§§2-3).
- **Global versus residue-level text conditioning.** The pooled embedding broadcasts information, whereas cross-attention uses per-token text features. Their combination and explicit alignment supervision are distinct mechanisms (§2.2; Apps. C-D).
- **Interface confidence versus affinity.** ipSAEmin is computational; apparent KD is fitted from binding assays. Higher interface confidence is not a measured improvement in affinity (§§3.2-3.3).
- **A functional description versus demonstrated function.** Similarity to a functional prompt is weaker evidence than a functional assay; the experimental demonstration here is binding to GM2A (App. F; §3.3).
- **Top-k confidence versus hit rate.** The expected top-k statistic aggregates ranked scores; 6.7% uses six sub-micromolar binders among 89 assayed designs. These quantities have different denominators and meanings.
- **Text-conditioned generation versus an LLM writing amino acids.** The language encoders supply conditioning to a separate structure generator; the research agent writes specifications (§§2.2, 3.2.2).

## Glossary terms

- **Residue:** an amino-acid unit indexed within a protein chain; alignment links residue positions with text spans (§2.2).
- **All-atom generation:** generation decoded into atom coordinates together with amino-acid identity, rather than only a backbone (§2.2; App. C.1).
- **Text-residue alignment:** supervision marking which description tokens correspond to particular residues (§2.2).
- **Classifier-free guidance:** changing text-conditioning strength by combining conditional and unconditional predictions (App. C.7).
- **ipSAEmin:** the paper's predicted binder-target interface-confidence score (§3.2.2; App. G.4).
- **MPNN-FI:** ProteinMPNN redesign that fixes interface residues (§3.2.2).
- **Apparent KD:** a dissociation constant fitted from the reported binding assay, distinct from a predicted interface score (App. I.2).

## Quotes

> "Prompteina adapts these components to protein structure generation."
> — Appendix A, physical p21.

## Open Questions

- How well does the learned language interface generalize beyond the evaluated property families, paraphrases and length regimes? The reported checks do not establish unrestricted prompt following (Apps. E-F).
- Will computational interface improvements yield stronger or more frequent experimentally confirmed binding across diverse targets under a prospectively fixed selection protocol? GM2A is one selected proof of concept (Apps. G, I).
- How can caption faithfulness and residue-text mapping improve without sacrificing architectural control, which falls in the sequential alignment comparison (Apps. B, D)?
- The source labels the No-β comparator as uniform sampling over chains in App. C.6 and uniform cluster sampling in App. D. It also expands SAP differently in Apps. B.2 and E. These wording discrepancies are preserved as unresolved; this page does not use them to reconstruct an unreported implementation.

