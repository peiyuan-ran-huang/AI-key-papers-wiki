---
title: "A high-level programming language for generative biology with Proto"
type: source
tags: [generative, multimodal, agent, health-bio, protein-design, energy-based-model, MCMC, bioinformatics]
created: 2026-07-07
last_updated: 2026-12-27
status: cross-verified
sources: [merchant2026proto]
citation_key: merchant2026proto
doi: "10.64898/2026.06.22.733870"
year: 2026
category: health-bio
architecture_family: other
paradigm: generative
key_innovation: "A high-level, compositional programming language for generative biology that unifies diverse AI models under four primitives (sequences, constraints, generators, optimizers) formalized as a single energy-based model, enabling multi-objective, multi-modal biological design steerable by AI coding agents."
lineage: [kschischang2001factor, hie2022language, listgarten2026reengineering]
task: generative-biological-design
venue: "bioRxiv preprint (not peer-reviewed)"
audit_scope: facts-and-teaching
audited_on: 2026-07-07
audited_by: paper-audit-v0.8.0
cross_model_verified_by: codex(gpt-5.5)
cross_model_verified_on: 2026-07-07
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-07-07, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# A high-level programming language for generative biology with Proto (2026)

> **Preprint note.** This page draws on a **bioRxiv preprint (posted 23 June 2026, doi:10.64898/2026.06.22.733870), which was *not* certified by peer review.** Its claims — especially the experimental success rates and the many in-silico predictions — should be read as author-reported and not independently validated. Faithful reporting preserves this caveat throughout.

## TL;DR

**Proto** is a **high-level programming language for generative biology**: instead of composing literal biological parts (natural proteins, guide RNAs, regulatory DNA) by intuition or screening, a Proto program composes four abstract primitives — **sequences, constraints, generators, and optimizers** — that are unified mathematically as a single **energy-based model** with target distribution $`\pi(x) \propto p(x)\,\exp(-f(x)/T)`$. This lets many existing AI models (generative sequence models, structure predictors, sequence-to-function models, biophysical scores) be composed into **multi-objective, multi-modal** design campaigns spanning DNA, RNA, proteins, and ligands. The authors reimplement five prior design campaigns, experimentally validate novel designs across the central dogma (alternatively spliced introns; synthetic promoter–repressor pairs), and show that general-purpose **AI coding agents** can write complex Proto programs from natural-language instructions. Proto is released open-source (`proto.evodesign.org`).

## 🎓 For the newcomer

- **Intuition.** Biologists want to *design* new molecules and circuits (a promoter, an enzyme, a gene-regulation switch), but today they mostly recombine natural parts by trial-and-error. Many powerful AI models now exist — one predicts a protein's 3-D structure, another generates plausible DNA, another scores gene expression — but each ships as its own incompatible tool. Proto is a **common language** that treats every such model as one of four interchangeable Lego bricks: a *sequence* (the thing being designed), a *generator* (proposes candidate sequences), a *constraint* (scores how good a candidate is), and an *optimizer* (search loop that steers generation toward better scores). You snap these bricks together into a "program"; Proto compiles them into one scoring function and searches for sequences that satisfy all your goals at once.
- **Prerequisites** — [language model](../concepts/language-model.md) (generative sequence models that "write" biological sequences — Evo 2 (DNA/genomes) and ProGen3 (proteins) autoregressively, one token at a time; ESM3 by masked infilling), [self-supervised learning](../concepts/self-supervised-learning.md) (how these biological sequence models are pretrained), **continuous relaxation** (representing discrete sequences as continuous vectors — e.g. logits or one-hot embeddings — so gradients can flow; used only by Proto's gradient-based optimizer, and distinct from a learned semantic "embedding space"), and the idea of an **energy-based model** / Markov-Chain-Monte-Carlo (MCMC) sampling (below in Glossary). Proto's agentic interface leverages [chain-of-thought reasoning](src-cot-2022.md) and [tool-using](src-toolformer-2023.md) LLMs.
- **Analogy (flagged as an analogy — it illuminates, it is not an identity).** Proto's core is very close to something an epidemiologist already knows: **building a composite score / meta-analysis and then searching for the best candidate.** Each *constraint* is like one study's effect estimate; **combining constraints by summing their energies** ($`f = f_1 + \dots + f_k`$) is mathematically a **product-of-experts**, analogous to how **inverse-variance meta-analysis pools independent evidence** into one weighted score. The *generator* (a pretrained biological prior) plays the role of a **prior distribution** over biologically plausible sequences, and the *optimizer* (simulated annealing / MCMC) is exactly the same **Metropolis–Hastings MCMC** used in Bayesian posterior sampling — except the goal here is to find the **mode** (the single best design) rather than to characterise the whole posterior. Temperature $`T`$ trades off "stay biologically realistic" (the prior) against "satisfy my design goals" (the constraints), much like a shrinkage/penalty parameter trades bias for fit.
- **Why it mattered.** Generative biology had produced impressive but *narrow* tools — one for de-novo proteins, one for genomes, one for regulatory DNA — that were hard to combine. Proto proposes a **unifying abstraction** (like how high-level languages such as C or Verilog unlocked large-scale software and chip design, an analogy the paper itself draws) so that heterogeneous models and objectives can be composed and reused, and so that AI coding agents can specify designs far larger than a human could program by hand. It is an "inward-bridge" example of AI method → biomedical application: the demonstrated designs include cell-line-specific gene regulation and a preliminary cancer-selective therapeutic circuit.

## Background

Biological engineering aims to design complex systems — from individual molecules to multicellular logic — with the programmability of software or hardware, but the process remains "laborious and often heuristic": researchers select and combine natural parts, rely on intuition or large-scale screening, and iterate through costly build–test–learn cycles over vast combinatorial spaces.

Generative models have improved controllability but each addresses only part of the problem and none alone unifies capabilities across scales/modalities:
- **Generative protein design** yields de novo backbones, binders, and enzymes but is "largely limited to individual molecules and functions that require existing structural information."
- **Generative genomics** enables multi-component systems (e.g. complete bacteriophage genomes) but is "constrained to the genetic architectures and synteny observed in nature."
- **Large language models** achieve strong generalist reasoning and tool use for biological questions, but are "mostly bounded by existing human knowledge, beyond which they remain prone to hallucination."

The paper's key conceptual move: define **modularity and compositionality at a functional or semantic level** (not at the level of literal sequence parts) and use generative modeling to bridge that high-level abstraction to low-level biological sequences. This directly extends the authors' earlier work on a high-level language for generative **protein** design (Hie et al., 2022); Proto generalises it beyond proteins to arbitrary models, modalities, and objectives. Proto is also part of a growing line of work that relies on inference-time search and multi-objective composition instead of a single model trained for one task. Examples are BindCraft, Germinal and Protein Hunter, which combine existing models at the time of use; the paper says that Proto generalises this pattern beyond de novo protein design.

## Method

### Theoretical framework (energy-based model)

A biological design task is formalised over sequences $`x \in \mathcal{X}^L`$ (vocabulary $`\mathcal{X}`$ = 4 DNA bases, 4 RNA bases, or 20 amino acids; length $`L`$). Desirability is a **constraint** function $`f : \mathcal{X}^L \to \mathbb{R}`$ mapping a sequence to a scalar score, with the convention that **lower scores are more desirable**. Candidate sequences are **generated** by sampling from a distribution $`p(x)`$.

A design task is described as an **energy-based model (EBM)** (LeCun et al., 2006) with **target distribution**

```math
\pi(x) \propto p(x)\,\exp\!\big(-f(x)/T\big),
```

where the generator's distribution $`p(x)`$ acts as a **prior** over biologically plausible sequences, the constraint $`f`$ acts as an **energy**, and temperature $`T > 0`$ controls the trade-off between fidelity to $`p`$ and minimisation of $`f`$. As $`T \to 0`$, samples concentrate on the modes of $`p`$ that minimise $`f`$.

**Constraints compose additively.** Multiple constraints are combined by summing their outputs into an aggregate constraint $`f = f_1 + \dots + f_k`$, which is equivalent to a **product of experts** (Hinton, 2002) over their Boltzmann factors $`\exp(-f_i(x)/T)`$. Generators similarly factorise over disjoint sequence subsets. The full factorised target for a program with $`K`$ generators and $`J`$ constraints admits a natural **factor-graph** representation (bipartite graph of sequence-variable nodes and generator/constraint factor nodes), which is also the basis of Proto's graphical user interface.

**Probabilistic-programming framing.** Proto is explicitly cast as an instance of a **probabilistic programming language** specialised to biological design: generators play the role of sampling statements defining the prior $`p(x)`$, each constraint plays the role of a factor statement contributing a log-density term $`-f_j(x)/T`$, and optimizers play the role of the inference engine querying the target $`\pi(x)`$. Unlike generic PPLs, Proto's generators are typically large **pretrained** neural models, and its optimizers seek the **modes** of $`\pi`$ (best designs) rather than representative samples.

### The four primitives

| Primitive | Definition |
|---|---|
| **Sequence** | A typed variable representing a DNA, RNA, protein, or ligand string. |
| **Constraint** | Any function taking one or more sequences and returning a scalar (e.g. GC content, or a neural predictor like AlphaFold pLDDT); may expose a differentiable backward pass for gradient optimisation. |
| **Generator** | Any procedure proposing candidate sequences by sampling a learned or pre-specified distribution (autoregressive LMs, diffusion models, or even a random sampler). |
| **Optimizer** | An iterative loop minimising an aggregate constraint by accepting, rejecting, or ranking generated sequences. |

### Optimizers (five implemented)

- **Metropolis–Hastings MCMC / simulated annealing** — the most general optimizer. At each step it selects a generator $`p_k`$, samples a candidate update while holding other sequences fixed, and accepts with probability $`\alpha = \min\!\big(1,\ \exp(-[f(x') - f(x)]/T)\big)`$. Because the proposal is drawn from a factor of the prior, the prior contribution cancels in the MH ratio, so per-step cost is bounded by the **local connectivity of the factor graph** rather than the total number of constraints. Proto defaults to annealing $`T`$ downward; in the $`T \to 0`$ limit it reduces to greedy energy descent.
- **Rejection sampling** — draw from $`p`$, discard any sequence whose $`f`$ exceeds a threshold (embarrassingly parallel; used for CRISPR-Cas filtering).
- **Gradient-based** — backpropagate gradients of differentiable constraints through a continuous sequence relaxation (used for antibody design with AlphaFold scores).
- **Cycling** — deterministically alternate two generators/predictors (used in Protein Hunter: Boltz-2 ↔ ProteinMPNN).
- **Beam search** — for autoregressive generators with partial-sequence-scorable constraints (used for chromatin-accessibility design with Evo 2 + Enformer/Borzoi).

The four primitives and the EBM target $`\pi`$ are unchanged across optimizers; only the (approximate) sampling procedure varies.

### Software implementation & interfaces

- **Proto language library (Python).** Core classes: a `Sequence` (typed biological string + metadata); `Segment` (contiguous region, batched); `Construct` (ordered collection of Segments = a complete design). Operators: `Generator`, `Constraint`, `Optimizer`; a `Program` chains optimizers into sequential stages, each stage's outputs seeding the next. Open-source: `github.com/evo-design/proto-language`.
- **Proto tools library (Python).** Provides standardised access to **over 120 tools**, each wrapped in its own **isolated virtual environment** (resolving conflicting PyTorch/JAX dependencies), with automatic weight/database provisioning, a standardised data-exchange format, and a device manager for GPU allocation/fan-out. Tools span generative sequence models (ESM3, ProGen3, Evo 2), inverse-folding (ProteinMPNN, LigandMPNN), structure predictors (ESMFold, Boltz-2, Chai-1, AlphaFold 3), sequence-to-function models (AlphaGenome, Borzoi, Enformer, Malinois, SpliceTransformer), protein/antibody LMs (AbLang, ESM2), structure design (RFdiffusion3), and bioinformatic utilities (ORFipy, Prodigal, PyHMMER, MMseqs2, BLAST, MAFFT). Released open-source under an **MIT license** (`github.com/evo-design/proto-tools`).
- **Three higher-level interfaces:** (1) a **Python API** (local library + hosted cloud API); (2) a **graphical web application** (drag-and-drop factor-graph canvas, `proto.evodesign.org`); (3) an **agentic interface** integrating Proto with general-purpose AI coding agents via system prompts and a **Model Context Protocol (MCP)** to plan and write Proto programs from natural language.
- **Cloud API server** in Python/FastAPI + serverless backend; Proto programs serialised as **JSON**; per-iteration results streamed to the UI. UI in React/TypeScript/Next.js with a chatbot assistant.

## Results

### Recapitulating five prior design campaigns (Figure 2)

To demonstrate flexibility, five literature design tasks were re-encoded in Proto and reproduced *in silico*:
1. **De novo symmetric protein homo-oligomers** (Hie et al., 2022): uniform-mutation generator, ESMFold confidence/symmetry/globularity constraints, Metropolis–Hastings simulated-annealing optimizer → predicted symmetric assemblies from **trimers to octamers**.
2. **De novo protein monomers via Protein Hunter** (Cho et al., 2025): cycling optimizer alternating **Boltz-2** structure prediction (constraint) with **ProteinMPNN** redesign (generator) → high structural confidence across cycles.
3. **Multi-modal CRISPR-Cas systems** (Nguyen et al., 2024): fine-tuned **Evo 1** generator + bioinformatic/structure filters + rejection-sampling → **40 passing designs from 48,000 sampled loci** (an eight-stage cascade of filters; the four sampling runs returned 8, 11, 8, and 13 candidates).
4. **Multi-kilobase chromatin accessibility** (Brixi et al., 2026): **Evo 2** autoregressive generator + Enformer/Borzoi accessibility constraints + beam-search optimizer → a **20-kb** DNA sequence predicted to encode the Morse-code message **"PROTO"** when integrated into the mouse genome (reported **AUROC = 0.98**).
5. **De novo antibody CDR design via Germinal** (Mille-Fragoso et al., 2025): gradient-based multi-objective optimisation over AlphaFold 2 losses + AbLang → **PD-L1 binders** in VHH and scFv backbones with high AF2 confidence (**pLDDT > 0.8, ipTM > 0.6**).

### Intron design for cell-line-specific gene regulation (Figure 3)

Proto was used to design intronic sequences with **alternative splicing across human cell lines** (increased/decreased mis-splicing in HepG2 or SH-SY5Y relative to K562), using **AlphaGenome** splice-site-usage and **SpliceTransformer** donor/acceptor predictions as constraints, a uniform-mutation generator, and MCMC. The focused sweeps yielded **2,872 designs**; **65 candidates** ("ProtoIntrons") were experimentally screened across design directions in a dual-reporter (mScarlet-IRES-eGFP) construct read out by next-generation sequencing.

- **32% exhibited significant differential splicing in the designed direction** — vs a prior computational-splicing study reporting **<7% after testing ∼10³ sequences** (albeit different systems).
- Example: **PI-KS1** (optimised for lower mis-splicing in K562) showed **36% splicing in SH-SY5Y vs 71% in K562**; PI-S1 showed 11% greater splicing in SH-SY5Y over K562; PI-H1 showed 30% greater splicing in HepG2 over K562.
- **Emergent cryptic splicing**: although constraints only specified splice-site usage at intron boundaries, designs exploited **cryptic splice sites** (an emergent mechanism not directly specified), enriched at AG-dinucleotide-dense positions.
- AlphaGenome placed **85% of observed junctions within 20 bp of a predicted junction**, but **no single constraint metric separated** differentially-spliced from non-differentially-spliced designs — consistent with the multi-objective design. The HepG2-mis-spliced/K562-spliced direction produced no significant designs; the other three directions achieved **low-$`N`$ success**.

### Synthetic promoter–repressor interactions (Figure 4)

Co-design of interacting DNA + protein components in *E. coli*:
- **ProtoPromoters** (synthetic $`\sigma^{70}`$ promoters): a two-stage program using **Evo 2** for generation + rejection sampling (Promoter Calculator activity, $`\sigma^{70}`$ box quality, orthogonality) then MCMC to introduce operator sites. Evo 2 produced **804,500 candidates**; rejection sampling accepted **4,295 of 804,500** (rejecting 800,205); **93** final candidates selected, of which **86** were successfully synthesised/cloned. **45 of 86** drove eGFP >10-fold above the no-promoter control; **71 of 86** exceeded a strong existing promoter (PLtetO1). Composite design energy was moderately inversely correlated with promoter strength (**Spearman $`\rho = -0.38`$, two-sided $`t`$-distributed $`P = 3.0\times10^{-4}`$**).
- **ProtoRepressors** (cognate DNA-binding proteins): a three-stage program (Evo 2 / natural-sequence sourcing → LigandMPNN sequence design → interface-focused MCMC with NA-MPNN / AlphaFold 3 / DeepPBS specificity) designed against 16 ProtoPromoter operators. **46% of designs significantly reduced eGFP** across **12 ProtoPromoter targets** (2 targets had no successful designs); **9%** produced >1.5-fold reduction (cf. **2.38-fold** for the tetR positive control). A **two-operator** architecture increased repression (ProtoRepressor 40_2, $`P = 9.8\times10^{-3}`$ vs cI; ProtoRepressor 44_9, $`P = 4.5\times10^{-7}`$ vs tetR; both by one-sided $`t`$-test). Strongest repressors showed **target-biased recognition** (e.g. 44_9 showed 2.0-fold repression against its target ProtoPromoter 44 but none against ProtoPromoters 7/77/79). Reported success rates compare favourably to prior sequence-specific protein–DNA design (highest reported **3–13%**, against a lower fraction of DNA targets), albeit using different assays.

As in the intron work, **no single in-silico metric cleanly separated functional from non-functional repressors**.

### Agentic programming of complex biological systems (Figure 5)

General-purpose AI coding agents (initial development with **Claude Code, Opus 4.5/4.6**; refinement via **Codex CLI, GPT-5.4/-5.5**) wrote Proto programs at the scale of tens–hundreds of genes:
1. **Proteome-scale complex diversification.** An AI agent generated **93 Proto programs** spanning **797 unique HGNC gene symbols** and **249 complex definitions** (150 hetero-complexes, 50 monomers, 27 homo-families, 15 hetero-families, 7 homomers; 76 with a representative PDB structure). Using ESM3 generators + ESMFold/AF3 constraints under joint MCMC, AF3 predicted structures with **median 1.9 Å RMSD** to native and **median TM-score 0.8** despite **median 80% sequence identity** (pTM median 0.65; pLDDT median 71). (Structure-prediction metrics are framed as "plausibility filters rather than a guarantee of function.")
2. **β2-adrenergic signaling-pathway redesign.** Eight human genes (ADRB2, GNAS, GNB1, GNG2, ADCY9, PRKACA, PRKAR1A, CREB1) plus ligands/DNA elements, with function-specific constraints (epinephrine binding, Gαs GDP/GTP conformational flexibility via **BioEmu**, ATP binding, PKA flexibility, CREB1 dimerisation/DNA binding) layered onto ESM3-diversification + AF3 scoring, plus an Evo 2-designed CREB-responsive DNA element. AF3 predicted retained interaction geometries (**β2AR–Gs at 2.2 Å RMSD, 72% avg identity**; **Gα–adenylyl cyclase at 2.5 Å RMSD, 78% avg identity**). The full program comprised **nine generators (one Evo 2, eight ESM3) and 53 constraints**.
3. **NSCLC-selective therapeutic payload.** A five-stage lentiviral gating strategy for an HSV-TK/ganciclovir prodrug system: (i) a **110-aa EGFR-ectodomain miniprotein binder** (ipTM 0.81–0.83); (ii) a **500-nt A549-selective enhancer** (~9-fold higher H3K27ac, 1.8-fold higher accessibility vs healthy lung); (iii) an A549-selective promoter (2.7-fold higher H3K4me3); (iv) a **301-nt NSCLC-selective intron** (up to 1.3-fold higher splice-site usage in A549); (v) a **400-nt 3′-UTR miRNA off-switch** (7.1-fold higher predicted repression in healthy lung). The full program used **five stages, three generators (RFdiffusion3+ProteinMPNN, Evo 2, uniform mutation), two optimizers (rejection sampling, MCMC), and over a dozen constraints**; several subprograms were identified only after **iterative agentic exploration** (e.g. RFdiffusion3+ProteinMPNN was chosen after BindCraft and Germinal each produced **zero accepted designs out of 40** in a 12-hour run on this epitope). These are described as **preliminary designs** awaiting experimental validation.

## Figures


*Source (all figures): Merchant, Guo, Viggiano et al. (2026), "A high-level programming language for generative biology with Proto," bioRxiv doi:10.64898/2026.06.22.733870.*

- **Figure 1 — Overview of Proto.** (A) Proto composes generative and predictive models of DNA, RNA, proteins, ligands, and their interactions, integrating with LLMs and AI coding agents for multi-objective/multi-modal/multi-scale design. (B) Proto defines modularity/compositionality at a functional or semantic level and uses generative modeling to bridge to low-level sequences (vs traditional literal-part composition). (C) The four primitives — sequences, constraints, generators, optimizers — with their analogs in natural/experimental biology and their formulation as factors of an energy-based model with target distribution $`\pi(x) \propto p(x)\exp(-f(x)/T)`$. (D) Generators propose, constraints score, optimizers steer; higher-level interfaces = Python API, graphical UI, agentic interface. (E) The overall Proto workflow (encode task → compile constraints into a unified energy function → produce designed sequences).
- **Figure 2 — Programming diverse design campaigns with Proto.** Five prior campaigns re-encoded (A–C homo-oligomers; D–F Protein Hunter monomers; G–I CRISPR-Cas, "**40 passing designs … from 48,000 sampled loci**"; J–L chromatin Morse-code, "**20-kb** … Morse-code message **'PROTO'** … AUROC = 0.98"; M–O Germinal antibody CDRs, "pLDDT > 0.8, ipTM > 0.6"). *(The quoted strings "PROTO", "40", "48,000", "AUROC = 0.98", "pLDDT > 0.8, ipTM > 0.6" are from the verbatim caption text.)*
- **Figure 3 — Designing alternatively spliced introns in human cell lines with Proto.** Constraints (SpliceTransformer + AlphaGenome), MCMC optimizer, dual-reporter plasmid schematic, per-construct differential-splicing heatmaps, and fluorescence-microscopy validation. Caption-defined condition labels quoted verbatim: **S↑K↓, S↓K↑, H↑K↓, H↓K↑** (SH-SY5Y/HepG2 vs K562 splicing directions, defined in the Figure 3 caption); PI = ProtoIntron.
- **Figure 4 — Design of synthetic promoter–repressor pairs with Proto.** ProtoPromoter (Evo 2 + rejection sampling → MCMC) and ProtoRepressor (three-stage LigandMPNN/AF3/NA-MPNN) pipelines, sequence logos at the −35/−10 boxes, eGFP fold-change rankings, log2 fold-repression, cross-repression specificity heatmap, and AF3 protein–DNA complex structures. Significance annotations quoted from caption: "##, $`P<0.01`$ versus cI; ***, $`P<0.001`$ versus tetR."
- **Figure 5 — AI agents facilitate complex design specification with Proto.** (A) agent translates natural-language steering into Proto programs; (B–D) proteome-scale complex diversification (ESM3/AF3; "**median 1.9 Å** … TM-score **median 0.80** … pTM **median 0.65** … pLDDT **median 71**"); (E–K) β2-adrenergic pathway redesign (β2AR, Gαβγ, adenylyl cyclase, PKA, CREB1) with BioEmu conformational-ensemble analysis; (L–R) NSCLC-selective HSV-TK payload (EGFR binder, enhancer, promoter, intron, 3′-UTR off-switch). *(Numeric medians above are from the verbatim caption.)*
- **Supplementary (deferred, not transcribed here):** Figures **S1–S23** and **Tables S1–S2** exist in the preprint's Supplementary Material. Notable: Table **S1** (intron parameter sweeps; **Total = 2,872** samples) and Table **S2** (ProtoRepressor pipeline filters/thresholds). **They are in the retained source PDF itself** — `raw/papers/src-proto-2026.pdf`, 76 pages, whose last third *is* the Supplementary Material (its title page is 51 of 76): **Table S1 at PDF page 75, Table S2 at PDF page 76**, and all **23** `Figure S<n>` labels (S1–S23 exactly, contiguous with no gaps) resolve there — **64** occurrences under a single-space `Figure S<n>` match on the `pdftotext -layout` extract, **65** once the one line-wrapped instance (`(Figure`⏎`  S16A)`) is counted; the census that carries the claim is the 23 labels, not the raw total. **Two page-numbering schemes are in play and a backfill needs both**: the SI’s own list of contents (PDF page 52) numbers those tables **24** and **25** in its internal scheme — a constant offset of 51 — so a bare “page 24” would send a reader to the wrong half of the document. **This sentence pointed at `raw/converted/src-proto-2026.md` until 2026-08-27, and that file does not exist**: `raw/converted/` holds no file for this paper (checked by direct `ls` **and** `stat` on the exact path, not by a glob) and the directory is **gitignored**, so the named artifact was local-only and is lost. That is not evidence it was never written — but the pointer sent a backfill *away* from the material while the material sat in a file that is still **on this machine** — which is worse than a merely dead link, because a dead pointer merely fails while this one aimed a reader somewhere the material is not. **The replacement is NOT repo-tracked either, and saying so is the whole point of the correction** (measured 2026-08-27; this sentence said *“a file the repo still tracks”* for one commit, which was false): `raw/papers/` is gitignored exactly as `raw/converted/` is (`.gitignore:3–4`; `git check-ignore` resolves this PDF to line 4, `git ls-files raw/` returns **0**, and the file has no commit), and the ignore rule says why in its own comment — *“Raw source PDFs — NOT redistributed (respect author/publisher copyright; each paper is fetchable via the `arxiv_id` / `doi` recorded in its wiki page)”*. So the pointer is durable for a reader holding the local `raw/` tree and **not** for a reader who only cloned the repo; what makes it better than the dead one is that the file **exists**, never that the repo carries it. A clone-only backfill re-fetches the preprint at **doi:10.64898/2026.06.22.733870**, which is the durable handle. `Total = 2,872` is the source’s own count, re-read at both of its sites: Table S1’s final column is headed *Final samples*, and the main text reads *“In total, the focused sweeps yielded 2,872 designs”*. Transcription/rasterization remains a later backfill.

## Key innovation

Proto's central contribution is a **unifying abstraction for generative biology**: rather than build a new bespoke model per task, it defines just **four composable primitives** (sequences, constraints, generators, optimizers) and shows they are all instances of a single **energy-based-model / probabilistic-programming** formulation. Two consequences follow:
1. **Composition of heterogeneous AI models and multi-objective design.** Any generative model, structure/function predictor, or biophysical score becomes a drop-in generator or constraint; combining constraints is a product-of-experts, so multi-objective, multi-modal campaigns (DNA + RNA + protein + ligand) are expressed in one program and optimised jointly.
2. **Agent-writable design at scale.** Because programs are a small, standardised, JSON-serialisable language with a managed tool layer, general-purpose AI coding agents can author complex programs (hundreds of genes, dozens of constraints) from natural language — extending the practical reach of generative biology beyond what an expert could hand-program.

The paper also emphasises the **engineering** contribution: standardised open infrastructure for **over 120 otherwise-incompatible tools** (isolated environments, weight/database provisioning, device management, standardised I/O).

## Lineage

**Grew out of**

- Kschischang, 2001, Factor graphs and the sum-product algorithm (`kschischang2001factor`; method; no page here). For: Proto, a high-level programming language for generative biology (four primitives, software infrastructure, user interfaces). Kept: The factor graph, a drawing in which one kind of node stands for variables, another for the factors that act on them, and lines show what depends on what. Changed: The drawing becomes the basis of a user interface for designing biological sequences: the variables are the designed sequences, and the factors are the generators that propose them or the constraints that score them. “The factorized structure of 𝜋 admits a natural graphical representation as a factor graph (Kschischang et al., 2001), a bipartite graphical model” (PDF p. 20)
- Hie, 2022, A high-level programming language for generative protein design (`hie2022language`; idea; no page here). For: Proto, a high-level programming language for generative biology (four primitives, software infrastructure, user interfaces). Kept: programming with parts that are defined by their function instead of by a literal sequence, while a generative model finds the sequence. Changed: from proteins to DNA, RNA, proteins, ligands and their interactions, and not tied to one model. “A key conceptual contribution of this work is to therefore define modularity and compositionality at a functional or a semantic level, and to leverage generative modeling to bridge the gap between this higher level of abstraction and low-level biological sequences (Figure 1B) (Hie et al., 2022).” (PDF p. 3)
- Listgarten, 2026, How artificial intelligence is reengineering protein engineering (`listgarten2026reengineering`; idea; no page here). For: Proto, a high-level programming language for generative biology (four primitives, software infrastructure, user interfaces). Kept: The thought that the design of biological molecules comes down to a few general parts. The Proto paper names four: a sequence, a rating of it, a way to propose sequences and a search for better ones. Changed: The four parts become the building blocks of a programming language, each with a fixed form. “application of these tools to biological design converges on a remarkably simple set of shared abstractions (Hie ... et al., 2022; Listgarten and Jiang, 2026).” (place not located)

**Line of research**

- Tools that combine existing models at inference time instead of training one model for one task: BindCraft, Germinal and Protein Hunter are named together, and Proto is said to generalise this pattern.

## Connections

- [src-alphafold2-2021](src-alphafold2-2021.md) (uses) AlphaFold 2: In one of the examples, the design of antibodies, Proto scores each candidate by AlphaFold 2’s confidence in the predicted structure and by the shape of the antibody together with its target, among other measures.
- [src-alphafold3-2024](src-alphafold3-2024.md) (uses) AlphaFold 3: Proto uses AlphaFold 3 to help select repressors based on predicted binding and to choose among candidate protein complexes based on its confidence scores.
- [src-esmfold-2023](src-esmfold-2023.md) (uses) ESMFold: Proto uses ESMFold to predict the structure of candidate proteins. It scores those designs using ESMFold’s confidence in its predictions alongside measures of the predicted structures’ shape and symmetry.
- [src-evo2-2026](src-evo2-2026.md) (uses) Evo 2: Proto uses Evo 2 to propose DNA sequences. It also revisits an Evo 2 design task that aims to match predicted regions of DNA accessibility to a target pattern, such as a Morse code message.
- [src-rfdiffusion3-2026](src-rfdiffusion3-2026.md) (uses) RFdiffusion3: Proto includes RFdiffusion3 in its library of tools as a model for designing structures, and uses it to generate the backbones of a small protein meant to bind a receptor on the surface of tumour cells.
- [src-marrvel-mcp-2026](src-marrvel-mcp-2026.md) (related) MARRVEL-MCP: Both connect language models to specialised biological tools through ordinary language. MARRVEL-MCP helps interpret genetic variants in inherited disease, while Proto helps write programs to design biological sequences.
- [src-omicos-2026](src-omicos-2026.md) (related) OmicOS: OmicOS and Proto both use the Model Context Protocol to connect AI agents to biological software. OmicOS exposes an omics software ecosystem, while Proto helps agents turn written descriptions into biological design programs.
- [src-react-2022](src-react-2022.md) (related) ReAct: ReAct explores how language models can combine reasoning with action. Proto describes coding agents that pair a reasoning language model with software tools it can run.
- [language-model](../concepts/language-model.md) (related) Language model: In Proto, language models can propose candidate sequences. Coding agents also pair a reasoning language model with software tools.

## Common confusions

- **Proto is not a model.** It is a **language / framework** that *composes* models; it introduces no new trained neural network of its own (hence `architecture_family: other`). Confusing "Proto" with a foundation model (e.g. Evo 2, ESM3) misreads the contribution.
- **Proto ≠ the earlier "generative protein design language."** Hie et al. (2022) proposed a high-level language for **proteins only**; Proto generalises to DNA/RNA/protein/ligand and to arbitrary generators/constraints/optimizers.
- **Proto vs genetic-circuit languages (Cello, SBOL, Eugene).** Those operate over **predefined, curated part libraries** and struggle to generalise to novel sequences; Proto composes **generative models** that produce novel sequences, and can even wrap Cello-style functionality as a tool.
- **"Success rates" are on small experimental screens or in-silico predictions.** Many headline numbers (e.g. AF3 median RMSD, ipTM thresholds, splice-site predictions) are **in-silico**; the paper repeatedly cautions that structure-prediction metrics are **plausibility filters, not guarantees of function**, and that experimental testing remains the bottleneck. The agentic NSCLC circuit is explicitly **preliminary / unvalidated**.
- **Product-of-experts ≠ mixture-of-experts.** Proto combines constraints by *summing their energies* (equivalently, multiplying distributions) — a **product** of experts (AND-like: a good design must satisfy all constraints at once), not the weighted-average **mixture**-of-experts (MoE) routing familiar from modern LLMs.
- **Proto's "Optimizer" / "Generator" are search roles, not the ML-training senses.** Proto's *Optimizer* is a sequence-search loop (MCMC, rejection sampling, beam search, gradient descent over the energy) — not a neural-network training optimizer (Adam/SGD); its *Generator* is a proposal distribution over candidate sequences — not a GAN generator.
- **Preprint, not peer-reviewed** — see the banner at the top.

## Glossary terms

- **Energy-based model (EBM)** — a probability model $`\rho(x) \propto \exp(-E(x))`$ that turns any scoring function $`E`$ into a distribution concentrated on low-energy (desirable) sequences; the mathematical core of Proto.
- **Product of experts** — combining independent distributions by multiplying them (equivalently, summing their energies); how Proto aggregates multiple constraints.
- **Metropolis–Hastings MCMC / simulated annealing** — a stochastic search that proposes changes and accepts them with probability $`\min(1, \exp(-\Delta f / T))`$, annealing temperature $`T`$ downward to focus on the best designs.
- **Generator / Constraint / Optimizer / Sequence** — Proto's four primitives (see Method).
- **Factor graph** — bipartite graph of sequence-variable nodes and generator/constraint factor nodes; the structure of a Proto program and the basis of its visual UI.
- **Model Context Protocol (MCP)** — the interface through which AI coding agents plan and write Proto programs.
- **ProtoIntron / ProtoPromoter / ProtoRepressor** — the paper's names for experimentally validated designed introns, $`\sigma^{70}`$ promoters, and cognate DNA-binding repressors.
- Domain terms relied on (defined in the paper): pLDDT/pTM/ipTM (structure-prediction confidence metrics), splice-site usage (SSU), central dogma, helix-turn-helix (HTH), de novo design.

## Quotes

- "Here, we introduce **Proto, a high-level programming language for generative biology**." (Abstract)
- "A key conceptual contribution of this work is to therefore **define modularity and compositionality at a functional or a semantic level**, and to leverage generative modeling to bridge the gap between this higher level of abstraction and low-level biological sequences." (Introduction)
- "Just as high-level programming languages like Verilog and C enabled the design of large-scale integrated circuits and computer programs, we also require an intuitive and accessible language that enables the design of complex biological systems." (Introduction)
- "The requirement to test Proto-generated designs experimentally remains an important bottleneck and caveat underlying all of Proto's generations." (Discussion)
- "We envision a future in which biological design is limited not by natural parts lists but by human creativity." (Discussion)

## Open Questions

- **Experimental validation is largely in-silico for the agentic designs.** The proteome-scale complexes, the β2-adrenergic pathway, and the NSCLC therapeutic circuit rest on structure-/function-prediction metrics (AF3, AlphaGenome, BioEmu), which the authors themselves call plausibility filters. What fraction would validate experimentally?
- **Peer review pending.** As a bioRxiv preprint, numbers and claims are not yet independently vetted; "Sequencing data will be made available … upon publication."
- **Dual-use / biosecurity.** The paper's Discussion notes that Proto's greater usability and composability "can themselves change how these tools and models are used," and describes safeguards to reduce misuse risk (building on LLMs that carry their own biological safeguards, plus usage monitoring) — a stated consideration for a generative-biology system that could, in principle, design both beneficial and potentially harmful biological sequences.
- **Generalisation vs curation.** How much of the agentic success depends on manual curation/steering (e.g. the 249 complexes were assembled by "a combination of manual and AI-based curation")?
- **For the owner's research (epidemiology / health data science):** the EBM/product-of-experts composition and MCMC-mode-seeking machinery are directly analogous to Bayesian evidence synthesis and penalised optimisation — is there a transferable "compose predictive models as constraints + search for the best candidate" pattern for, e.g., multi-objective study/design or policy optimisation? (Speculative; the paper is about biomolecular sequence design.)
