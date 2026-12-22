---
title: Atomic functional site scaffolding in biopolymers with RFdiffusion3
type: source
tags: [diffusion, protein-design, structural-biology]
created: 2026-11-23
last_updated: 2026-12-22
status: cross-verified
sources: [butcher2026rfdiffusion3]
citation_key: butcher2026rfdiffusion3
doi: "10.1126/science.aeh2982"
year: 2026
venue: Science
category: health-bio
architecture_family: diffusion
paradigm: generative
task: biomolecular-design
key_innovation: "RFdiffusion3 runs diffusion over the coordinates of individual atoms, not of residues, so that one model can design proteins and nucleic acids around fixed atoms, hydrogen-bond roles and burial."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-22
audited_by: paper-audit-v0.27.0; claude-opus-5
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest a60358a9 + Claude FIX-1 to FIX-6): codex(gpt-6.2-sol) + claude(claude-opus-5), every chunk of both arms CLEAN, Opus 5 route ADR 0039, report _meta/audit-reports/2026-12-22-1256-src-rfdiffusion3-2026.md
cross_model_verified_on: 2026-12-22
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Atomic functional site scaffolding in biopolymers with RFdiffusion3 (2026)

> **Evidence scope.** This page rests on the article (first release, 15 October 2026, in the version corrected on 22 October 2026), its Supplementary Materials (SM) and the printed caption of Data S1. No cell of the publisher's Data S1 workbook was read, and any claim that would need a cell is withheld. Page numbers are those printed on the article ("article p. 3") and on the supplement ("SM p. S28").

## TL;DR

RFdiffusion3 (RFD3) is a generative model that designs proteins and nucleic acids by denoising the positions of individual atoms, where its predecessor RFdiffusion2 worked mostly in whole residues. The authors report that it outperforms earlier methods on most of their computational benchmarks. In the laboratory, a first round of 96 designs gave 4 active phosphotriesterases, all built on one scaffold, and in another set of 96, 56 protease designs showed more than 10% cleavage of a transthyretin peptide fused to them. (Article pp. 1, 3–6.)

## 🎓 For the newcomer

- **Intuition.** The functions of enzymes and other biomolecules arise from many atoms sitting in the right places. The original RFdiffusion describes a protein in units of whole amino acids, which is too coarse to say where a given oxygen goes or which atom should accept a hydrogen bond. RFD3 starts from a cloud of randomly placed atoms and moves them, step by step, towards a plausible molecule. Atoms that the designer has fixed stay where they are, and the rest of the molecule forms around them. (Article pp. 1–2, 4.)
- **Prerequisites.** [Denoising diffusion](src-ddpm-2020.md) explains how a model can generate something by removing noise step by step. RFD3 uses a different formulation (EDM), in which the network predicts the clean structure and not the noise. [AlphaFold 3](src-alphafold3-2024.md) applies diffusion to atoms in order to predict structures, and RFD3 takes several components from it. [U-Net](src-u-net-2015.md) is the source of the down-then-up network shape.
- **Analogy (biostatistics).** Think of imputation when some values are observed. The observed values (the fixed atoms) stay as recorded, and the model draws plausible values for everything else, conditional on them. Repeated draws give different completions. This is an analogy and has a limit: imputation concerns values that exist but were not seen, whereas design proposes molecules that may never have existed, so a plausible draw still has to be made and tested.
- **Why it mattered.** Within the paper, one design method handles protein binders, small-molecule binders, RNA and enzymes, and the enzyme designs include one aimed at the protein involved in transthyretin amyloidosis, a disease that affects nerves, heart and kidneys. The article dates from October 2026, so it cannot show what the method led to. (Article pp. 3–6.)

## Background

RFdiffusion (RFD1) and BindCraft represent proteins at the level of amino acids. The authors say that this is enough for designing monomers, assemblies and protein binders, but too coarse to specify an enzyme's active site or detailed contacts with small molecules and nucleic acids. RFdiffusion2 (RFD2) let a small number of side-chain atoms condition a diffusion process that otherwise ran at residue level. It therefore could not create additional side-chain interactions with ligands or catalytic residues. (Article p. 1.)

RFD2 and a related model, RFdiffusion2-MI, have led to highly active enzymes, but can need very large numbers of trajectories to satisfy complex catalytic constraints on the computer. (Article p. 2.)

In structure prediction, AlphaFold 3 (AF3) already ran diffusion over every atom. Later work generated protein backbones and side chains by atomic diffusion, but did not model interactions with non-protein components or design functional sites described at the atomic level. The authors set out to fill that gap for proteins and RNA in one framework. (Article p. 1.)

## Method

**What is diffused.** RFD3 noises and denoises the coordinates of atoms. The number of side-chain atoms is not known before the sequence is, so every amino acid is given 4 backbone and 10 side-chain atoms, the count that tryptophan needs. Smaller side chains are filled up with virtual atoms placed on the Cβ. RNA has 12 backbone atoms, DNA 11, and bases 11, which gives at most 23 atoms per residue. (Article p. 2.)

**Network.** The network is a transformer-based U-Net, which the authors describe as similar to the AF3 diffusion module. A downsampling module encodes atom and residue features, a sparse transformer works on tokens (groups of atoms, such as a residue), and an upsampling module returns to atoms and predicts the coordinate updates. Attention is restricted to atoms and residues that are close in the sequence or in the noisy structure. AF3's Pairformer is shrunk from 48 layers to 2, ultimately yielding 168M trainable parameters for the final network against about 350M for AF3. Triangle updates are also left out, to further improve generation efficiency. Recycling, a second pass that sees the first pass's prediction, happens within each diffusion step. (Article p. 2; SM pp. S16–S18.)

**Constraints.** A user can fix the coordinates of chosen atoms, mark atoms as hydrogen-bond donors or acceptors, and label atoms as buried, partially buried or exposed. Further options are atoms on a target to be contacted (hotspots), RNA base pairs, and the position of the design's centre of mass. Fixed catalytic atoms can be *unindexed*: the user gives their positions in space but not their places in the sequence, and the model decides which residues will carry them. It is trained to lay a diffused atom over each fixed one. RFD2 introduced unindexed residues. (Article pp. 2–4; SM pp. S4–S6.)

**Classifier-free guidance.** At each step the model can compare its prediction with and without the constraints and push further in the direction of the constraints. This improved adherence. The supplement adds that stronger guidance commonly costs diversity. (Article p. 2; SM p. S23.)

**Training.** RFD3 adopts the EDM diffusion framework, as AF3 does, but does not align its predictions after each denoising step. The loss is a weighted squared error on coordinates plus a smoothed LDDT term with weight 0.25. The data are Protein Data Bank entries deposited through December 2024 (the supplement writes "prior to December 2024", SM p. S10), structures predicted by AlphaFold 2, and further predicted or modelled nucleic-acid structures. The model is first trained on protein design tasks and then fine-tuned with a larger share of DNA-binding, RNA and protein–protein tasks. "Fine-tuned" here names the second stage of one training procedure; on the page [fine-tuning](../concepts/fine-tuning.md) it means further training of a pretrained model on a downstream task. A separate checkpoint is tuned for RNA. Training took approximately 7 days on 16 NVIDIA H200 GPUs, and sampling uses 200 steps. (Article pp. 2–3; SM pp. S3, S10.)

**From structure to tested sequence.** RFD3 generates a sequence together with the structure. For all protein tasks the authors nevertheless redesigned the sequence with ProteinMPNN, or LigandMPNN when non-protein atoms are present, because this improved the agreement between sequence and structure. RNA sequences were used as generated. A structure predictor then refolds each sequence, and a design passes when prediction and design agree closely enough. (Article p. 3.)

For the first phosphotriesterase round, about 67,000 generated scaffolds were filtered to roughly 12,000 and then to about 3,000. Further rounds of sequence design and structure prediction led to the 96 designs that were made. (SM pp. S41–S44.)

## Results

### Computational benchmarks

Success in this table means agreement with a structure predictor. None of these rows measures binding or catalysis.

| Task | Compared with | Reported result | Test |
|---|---|---|---|
| Protein binders, 5 targets | RFD1, BoltzGen | Better than RFD1 on 5 of 5 and than BoltzGen on 3 of 5; more diverse than both on all 5 | RosettaFold3 prediction passes confidence and structure cut-offs (article p. 3; SM pp. S27–S28) |
| Small-molecule binders, 4 ligands | RFdiffusion-AllAtom, BoltzGen | Better in 3 of 4 cases | AF3 prediction: backbone RMSD ≤ 1.5 Å, ligand RMSD ≤ 5 Å and two confidence limits; 400 designs per ligand and setting (article p. 3; SM p. S29) |
| RNA structure, 57 OpenKnot puzzles | RFDpoly | LDDT > 0.9 on 21 puzzles against 10; RMSD < 4 Å on 9 against 5 | Agreement with the AF3 prediction; for LDDT, the best of 5 samples (article pp. 3, 13) |
| RNA aptamers for AMP and FMN | none | About 1% of designs within 4 Å and about 25% within 8 Å | Ligand RMSD to the AF3 prediction; 1200 designs per target (article pp. 3–4) |
| Atomic motif enzyme benchmark, 41 active sites | RFD2 | Better on 37 of 41 (90%) | Chai-1 prediction: motif all-atom RMSD ≤ 1.5 Å and no ligand clash; 100 backbones per case (article p. 4; SM pp. S30–S31) |
| Four active sites with 6 catalytic residues each | RFD2 | More designs with the active-site residues within 1.25 Å in all 4 | AF3 prediction; 2000 backbones per model (article p. 4; SM p. S32) |

The two documents differ on two points. The supplement says that RFD3 has the higher success rate "across all four ligands" (SM p. S29), where the article says three of the four cases. For the protein binders, the article speaks of 200 designs and the supplement's methods of 400 backbones per target (article p. 3; SM p. S28).

RFD3 also produced C2-symmetric enzyme scaffolds for 15 benchmark cases, and assemblies of RNA and protein around the active site of ribonuclease P. (Article pp. 4–5.)

**Speed.** Average seconds per design for unconditional monomer generation on one NVIDIA RTX A6000 GPU (SM p. S27; p. S92, Table S7):

| Residues | RFD3 | RFD1 | RFD2 | BoltzGen |
|---|---|---|---|---|
| 50 | 0.94 | 24.26 | 41.03 | 4.14 |
| 100 | 1.46 | 24.98 | 42.64 | 5.07 |
| 200 | 3.36 | 43.88 | 71.93 | 7.69 |
| 400 | 10.90 | 153.68 | 234.34 | 16.78 |

RFD1 and RFD2 ran one design at a time with 50 steps. RFD3 ran 16 at a time with 200 steps, and BoltzGen also ran 16 at a time (SM p. S27). The timings therefore compare the methods as set up there and not under equal batching.

### Phosphotriesterases

These enzymes break down organophosphates, a class that includes insecticides and nerve agents. The test substrate was paraoxon, and the active site has six catalytic residues, one of them a lysine that must first react with CO₂. (Article p. 5.)

- **First round.** Of 96 designs, 4 were active, and all 4 came from the same RFD3 scaffold. The best, ZAPP-1, performs multiple turnovers. Its design model agrees with the AF3 prediction to 0.53 Å Cα RMSD. (Article p. 5.)
- **Checks on the mechanism.** Without added bicarbonate, which supplies the CO₂, kcat fell 11-fold and kcat/KM 4-fold. Replacing any of the six catalytic residues by alanine caused complete or substantial loss of activity. (Article p. 5; Fig. 4F, article p. 17; Table S3, SM p. S88.)
- **Second round.** Of 192 designs, the authors characterized the 7 most active, which span 4 scaffolds. The starting motif for this round was derived from ZAPP-1 itself. (Article p. 5; SM p. S39.)

### Proteases that cut transthyretin

The misfolding and aggregation of transthyretin (TTR) are associated with systemic TTR amyloidosis. The target was a ten-residue stretch from the core of the TTR fibril, PAINVAVHVF. (Article p. 6.)

- **First test.** Each of 96 designs was fused to the target peptide. After 18 hours at 37 °C, 56 of the 96 showed more than 10% cleavage. (Article p. 6.)
- **Best designs.** TTRg4, TTRg10 and TTRg11 were taken further, cutting a separate reporter protein that carries the peptide. TTRg11 was much more active on its intended sequence than on six sequences from other amyloid-forming proteins, and its activity depends on zinc. (Article p. 6.)

### Kinetics

| Design | kcat (s⁻¹) | KM | kcat/KM (M⁻¹ s⁻¹) | kcat/kuncat |
|---|---|---|---|---|
| ZAPP-1 | 0.015 ± 0.003 | 8 ± 2 mM | 2.0 ± 0.6 | (3 ± 1) × 10⁵ |
| ZAPP-2 | 0.023 ± 0.006 | 6 ± 3 mM | 4 ± 3 | (5 ± 2) × 10⁵ |
| TTRg4 | 0.0064 ± 0.0006 | 10 ± 3 μM | 700 ± 200 | 1.2 × 10⁸ |
| TTRg10 | 0.027 ± 0.001 | 9 ± 1 μM | 2900 ± 500 | 5.0 × 10⁸ |
| TTRg11 | 0.072 ± 0.008 | 70 ± 10 μM | 1100 ± 300 | 1.3 × 10⁹ |

(SM pp. S87, S89, Tables S2 and S4.) kcat is the number of reactions per enzyme per second at saturation, KM the substrate concentration at half the maximum speed, and kcat/kuncat the speed-up over the uncatalysed reaction. For the proteases that last ratio rests on a literature rate for a model peptide, and the supplement calls these ratios order-of-magnitude estimates and upper bounds. The authors place TTRg11 within the range of well-characterized native proteases, "although at the low end" (article p. 6).

### Limits that the authors state

- The model "tends to prefer internally consistent geometries compared to exact adherence to catalytic constraints", so by default the given motif coordinates are inserted into the output afterwards. (SM pp. S5, S31, S85.)
- Some small-molecule binder designs are plausible helical bundles that pass AF3 and LigandMPNN but "are physically unrealistic". (SM p. S30.)
- AF3 predictions of the same aptamer design often vary widely, with a median ligand RMSD of about 3.42 Å, which lowers the success rate at 4 Å. (Article p. 4.)

## Figures

[figure-extract-deferred] The images are not reproduced here. The descriptions follow the printed captions.

- **Fig. 1, all-atom design.** (A) A 100-step diffusion trajectory: the noisy coordinates above, the network's prediction at each step below. (B) Conditions that can be given to the model, with sample outputs. (C) The architecture. (D) Inference time against length. The caption calls RFD3 an order of magnitude faster than "previous generations of diffusion models". The article's text claims "more than twice faster" for typical protein lengths where it compares RFD3 with RFD1 and BoltzGen. *Source: Butcher et al. (2026), Atomic functional site scaffolding in biopolymers with RFdiffusion3, Fig. 1 (article p. 12; text p. 3).*
- **Fig. 2, nucleic acids.** Base-pair conditioning, the RNA puzzle benchmark, the effect of guidance on base-pair adherence, recovery of non-canonical base pairs, and the AMP and FMN aptamers. *Source: Butcher et al. (2026), Atomic functional site scaffolding in biopolymers with RFdiffusion3, Fig. 2 (article p. 13).*
- **Fig. 3, enzymes on the computer.** (A, B) How the model decides where catalytic side chains belong in the sequence, and how RFD2 and RFD3 split a protein into tokens. (C–E) Comparisons with RFD2 on the 41-case benchmark and the four larger active sites. (F) A symmetric design. (G) An RNA–protein scaffold around the ribonuclease P site, with a motif RMSD of 0.36 Å. *Source: Butcher et al. (2026), Atomic functional site scaffolding in biopolymers with RFdiffusion3, Fig. 3 (article pp. 14–15).*
- **Fig. 4, enzymes in the laboratory.** (A–F) The paraoxon reaction, ZAPP-1, its dependence on bicarbonate and the alanine substitutions. (G–I) The second round of 192 designs. (J–P) The TTR target, the input motif, TTRg11, its cleavage gel, specificity, zinc dependence and kinetics. *Source: Butcher et al. (2026), Atomic functional site scaffolding in biopolymers with RFdiffusion3, Fig. 4 (article pp. 16–17).*

Data S1 is the publisher's workbook of source data; its caption says that each sheet holds the data to reproduce a single panel (SM p. S98). None of its cells was read for this page.

## Key innovation

RFD3 makes the atom the unit of diffusion. RFD2 could already build a protein around fixed catalytic atoms, but it diffused the active site atom by atom and the rest of the protein residue by residue, so the fixed atoms were in effect a separate kind of data. In RFD3 every token is made of atoms, and fixed catalytic atoms differ from the others only in that their coordinates do not move. (Article pp. 4, 6.)

Two things follow from this. Constraints such as hydrogen-bond roles and burial can be attached to any atom, which the authors say could not be done in general in RFD2. The same representation also covers nucleic acids, so one model can scaffold sites made of protein, RNA or both. (Article p. 6.)

## Lineage

The `lineage` field is empty. On this page's reading, sentences (a) to (e) come closest to naming a work as the source of an idea, but the works named in (a), (b), (d) and (e) supply parts of the method, taken over or changed, and the two named in (c) are comparators, one of which also supplied a part. The wording of these sentences leaves room for the other reading, that a named work is the source of the idea.

- (a) "Inspired by the AlphaFold recycling mechanism in the Pairformer, we introduce recycling at each diffusion step to allow additional computation during inference without increasing the number of trainable parameters." (Article p. 2.)
- (b) "Inspired by the efficient sequence-local atom attention of AF3, as well as sparse attention variants for diffusion (83), we use a sequence-and-structure local atom attention variant within RFdiffusion3 (SL2 attention)." (SM p. S18.)
- (c) "we reasoned that an explicitly atomic level representation could improve on the residue-frame based representations of RFdiffusion2 and RFdiffusion2-MI (19)". RFdiffusion2 is Ahern et al. (2026) and RFdiffusion2-MI is Chen et al. (2025). (Article pp. 1–2, 7.) The sentence sets the new representation against theirs, and the article sets its protease results against "protease design with RFD2 (3, 19, 71)" (article p. 6), where references 3 and 19 are these two works. RFdiffusion2 also supplied a part: "Unindexed tokens, introduced in (3)" (SM p. S4).
- (d) "Inspired by (13), we provide RDKit-generated reference conformers for small molecules (but not standard polymer residues) to the model as an atom-level feature." Reference 13 is the AlphaFold 3 paper. (SM p. S7.) The next sentence applies random rigid transformations to these conformers "[f]ollowing AF-3 methodology". (SM p. S7.)
- (e) "Second, following prior work (24), we use a cross attention mechanism to up-pool and down-pool between the fine-grained atom representations and coarser-grained token representations." Reference 24 is Pagnoni et al. (2025), the paper on the Byte Latent Transformer. (Article p. 2.) In RFD3 this mechanism is a part of the diffusion module, where it replaces the mean pooling of AlphaFold 3 (SM p. S16).

Other sentences describe parts taken over. The diffusion module is a "transformer-based U-Net architecture, similarly to the AF3 diffusion module" (article p. 2); the U-Net is the work of Ronneberger et al. (2015). The architecture "adopts many shared components from AlphaFold3" (SM p. S11). The diffusion framework is EDM, from Karras et al. (2022), "[s]imilar to" AlphaFold 3 (SM p. S3). The two PDB training sets are sampled with "the weighted sampling scheme from (13)", the AlphaFold 3 paper (SM p. S10). "Similar to previous work (1–3, 14), we use recycling of the central-atom distogram" cites four works together: RFdiffusion, RoseTTAFold All-Atom, RFdiffusion2 and Proteina (SM p. S16). Further sentences state a change from AlphaFold 3, for example a Pairformer cut from 48 to 2 layers (article p. 2).

## Connections

- [AlphaFold 3](src-alphafold3-2024.md) is the closest relative in this wiki. It supplies shared components, and it refolds many of the designs as a check. Its task is the opposite one: it predicts the structure of given molecules.
- [AlphaFold 2](src-alphafold2-2021.md) supplied predicted structures for training, and its predictions helped to filter the phosphotriesterase designs.
- [DDPM](src-ddpm-2020.md) explains the general diffusion idea. Its network predicts the added noise, while RFD3 follows the EDM formulation and predicts the denoised structure.
- [U-Net](src-u-net-2015.md) is the work cited for the shape of the diffusion network.
- [Proto](src-proto-2026.md) is a programming language for biological design that uses RFdiffusion3 as one of its structure-design tools.

## Common confusions

- **Design and prediction.** AlphaFold 3 and RFD3 both run diffusion over atoms. Prediction starts from a known sequence and asks for its structure. Design starts from requirements, such as a length, a target or fixed atoms, and asks for a molecule that meets them. In this paper the two work in sequence: RFD3 proposes and a predictor checks.
- **RFdiffusion, RFdiffusion2 and RFdiffusion3.** The first diffuses residues. The second diffuses residues but handles the active site as atoms. The third diffuses atoms throughout. RFdiffusion-AllAtom is a different, earlier model, which serves here as a comparator for small-molecule binders.
- **The model and the pipeline.** RFD3 generates structures. The enzymes came from a longer pipeline that adds sequence design, structure prediction and heavy filtering, so a hit rate such as 4 of 96 describes the pipeline and not the model alone.
- **Agreement with a predictor and measured function.** A benchmark success means that a predictor returned a structure close to the design. Activity was measured only for the designs that were made in the laboratory.
- **"Zero shot".** The Abstract uses this for campaigns of 96 constructs that gave active enzymes. On this page's reading it means that the constructs were tested as designed, without a round of experimental optimisation first; the article says that the protease TTRg11 showed its activity "without any experimental optimization" (article p. 6). It does not mean that few candidates were considered: tens of thousands of scaffolds were filtered on the computer before the first 96 phosphotriesterase designs were made (SM pp. S41–S44). The machine-learning use of the term, in which a model does a task without task-specific training examples, is a different one; see [zero-shot](../concepts/zero-shot.md).

## Glossary terms

- **Biopolymer** — a chain molecule made by living things; here protein, RNA and DNA.
- **Functional site** — the part of a molecule where an arrangement of atoms carries out a function, such as an enzyme's active site.
- **Motif** — the fixed input: the atoms of a functional site whose arrangement the design must keep.
- **Theozyme** — a model of an active site, with the reacting molecule and the catalytic groups around it, used here as an input motif.
- **Scaffold** — the generated structure that is built around a motif and holds it in place.
- **Atomic constraint** — a requirement placed on individual atoms: a fixed position, a hydrogen-bond role, or a degree of burial.
- **Free atom diffusion** — the authors' name for diffusion in which the coordinates of individual atoms, and not of whole residues, are what is noised and denoised.
- **Virtual atom** — a placeholder that gives every amino acid the same number of atoms while the sequence is still unknown.
- **RMSD** — root mean square deviation, a typical distance between matching atoms of two structures, in ångström (Å). Smaller means closer.
- **LDDT** — a score for how well local distances agree between two structures. Higher means closer.

## Quotes

- “complex sets of atomic constraints” (article p. 1, Abstract).
- “more rapidly and accurately than previous methods” (article p. 1, Abstract; the sentence goes on “across several challenges from enzyme design to RNA structure design”).

## Open Questions

- How much of the computational advantage carries over to the laboratory? The enzyme campaigns used RFD3, so they do not show how many active enzymes RFdiffusion2 would have given from the same motifs and the same filtering.
- Would the TTR proteases act on transthyretin fibrils? The kinetics were measured on a reporter protein carrying the target peptide, and the authors say only that cleavage there "could potentially reduce or inhibit fibril formation" (article p. 17).
- What would raise the turnover of these enzymes, and can the model be given that goal directly?
