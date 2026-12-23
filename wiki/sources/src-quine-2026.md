---
title: "Introducing Quine: An AI research system designed for the complexity of biology"
type: source
tags: [biology, world-model, multimodal, agent, experimental-design, PDAC]
created: 2026-10-06
last_updated: 2026-10-21
status: cross-verified
sources: [fusi2026quine]
citation_key: fusi2026quine
url: https://www.microsoft.com/en-us/research/blog/introducing-quine-an-ai-research-system-designed-for-the-complexity-of-biology/
year: 2026
category: health-bio
architecture_family: other
paradigm: multimodal
key_innovation: "Quine combines jointly learned biological representations with an interactive research harness and experimental feedback to guide hypothesis and compound prioritization."
lineage: []
task: biological-research-and-experiment-prioritization
venue: Microsoft Research official announcement and project website
audit_scope: facts-and-teaching
audited_on: 2026-10-21
audited_by: paper-audit-v0.21.0
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 2026-10-21 (mixed route: GPT ingest + Claude Step-6 FIX-1..2; run 4 after a halted run 3): codex(gpt-6.1-sol) + claude(claude-opus-5-5), report _meta/audit-reports/2026-10-21-0846-src-quine-2026.md
cross_model_verified_on: 2026-10-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Introducing Quine: An AI research system designed for the complexity of biology (2026)

> **Source note.** Nicolo Fusi and Jonathan M. Carlson's Microsoft Research announcement, published September 29, 2026, is read together with the official project homepage and research journey, captured on October 6, 2026. These are publisher descriptions of an experimental research system. Quine is intended only for research, not clinical or medical use; outputs may be incomplete or inaccurate and require qualified review and scientific and experimental validation. The archived pages give no journal article or preprint identifier for this announcement.

**Fixed source:** manifest, original announcement HTML. Reading aids: announcement, project homepage, research journey, research-map records, overview captions. Markdown is locally derived; original HTML, JSON and VTT provide the evidence. The archive is held locally under `raw/websites/src-quine-2026/` and is not redistributed in this repository.

## TL;DR

Quine is Microsoft's early-stage effort to connect a multimodal world model of biology, a harness for scientific reasoning and tools, and feedback from real experiments. Its announcement reports compound prioritization followed by wet-lab validation of pancreatic-cancer cell-state shifts. The practical idea is to explore possibilities computationally before spending laboratory resources, while treating experiments and researchers as essential parts of the loop.

## 🎓 For the newcomer

- **Intuition.** A scientist wants to know which biological intervention is worth testing. Quine is designed to bring together evidence across biological layers, propose and rank possibilities, and help the scientist choose experiments. The experiment returns measurements that guide the next question. The announcement says the world model will never perfectly model biology; it needs only to usefully inform experimental design.
- **Prerequisites.** [Learned representations](../concepts/embedding-space.md) help explain what it means to learn relationships across data types. multimodal-learning concerns combining those types; [world-model](../concepts/world-model.md) concerns representing a system and predicting changes under interventions.
- **Analogy (analogy only).** Imagine a biomedical team using a computational model to shortlist perturbations, then revising its next experiment after seeing laboratory results. Quine is intended to support this iterative process across modalities. This analogy describes research planning; it does not establish causal identification, eliminate experimental error, or make model predictions clinical evidence.
- **Why it mattered.** The announcement frames scientific usefulness as the test: can a system help with incomplete evidence and shorten the path from question to discovery? The proposed shift is from isolated prediction tasks toward a scientist-guided cycle linking modeling, tools and experiments. This is the project's motivation and early evidence, rather than an established historical impact claim.

## Background

The announcement's introduction argues that biology crosses the boundaries of separate models and tools: genes, proteins, cells, tissues and experiments inform one another. Under *The limits of experimentation* it adds that experiments are slow, iteration cycles are long, and many of the most important questions involve interactions, combinatorial design spaces and downstream effects “too large to explore experimentally alone”. The proposed computational role is to explore, propose, rank and prioritize possibilities before committing scarce laboratory resources (same section).

The accompanying research journey traces lines of work in proteins, regulatory genomics, tumor microenvironment, tissue pathology, microscopy and biological data. It emphasizes experimental feedback, biological context, dataset composition, distribution shifts and evaluation that detects misleading shortcuts. Those are the publisher's account of how prior work shaped the project, not a measured Quine-wide benchmark. Individual linked papers remain references requiring their own source-level reading and verification.

## Method

### World model and harness have different roles

The announcement defines its world-model ambition as representing the state of a biological system, predicting how it changes in response to interventions, and reasoning about consequences multiple steps into the future. Its stated north star is a future in which scientists, models and experiments operate in a continuously accelerating loop, and it calls Quine “our first step toward that vision”. It also says the world model “will never perfectly model biology” (announcement, *The limits of experimentation* and *What we've built*).

The world model learns shared representations across biological modalities and scales, including sequence, structure, function, cellular state and imaging. The publisher says these modalities are trained jointly, so evidence from one modality can inform predictions in another. This joint biological modeling is distinct from merely orchestrating independent specialist models. The source reports strengthened generalization from that design but supplies no numerical joint-versus-specialist ablation in the announcement text.

The harness connects the model to orchestration and reasoning models, scientific tools, literature and researchers. The homepage describes a tool layer being developed to help researchers break questions into steps, use models and scientific tools, compare evidence and revise a plan. Its third part is the research program through which Microsoft scientists, Fellows, collaborators and experimental partners evaluate the system through real-world biological research questions. Thus the announcement's two technical components and the homepage's three-part research system describe different levels of organization.

**Visible schematic labels.** The announcement's unnumbered lead image places World Model, Knowledge and Tools beneath Harness (Orchestration and reasoning). Knowledge is labelled Literature, Public + Internal Data and Memory; Tools is labelled Coding, Labs, Visualizations and Workflows. These are viewed image labels, not a specification of the implementation or a disclosure of the underlying internal datasets.

### Experimental feedback

The cycle begins with a scientist's question, proceeds through computational proposals and designs worth testing, and returns experimental measurements that, in Figure 1's caption, “sharpen both the scientist’s next question and the model itself”. The announcement says each new insight “can become training signal for the next generation of the system”. This does not specify an automatic online update after each experiment, or establish that every proposed intervention has been experimentally validated.

### Technical disclosure boundary

Within the archived announcement, homepage, research-journey narrative, map records and overview captions, a reproducible Quine training recipe, backbone specification, loss equation and model parameter count are not disclosed. Accordingly, `architecture_family: other` records an unspecified backbone rather than asserting a Transformer or hybrid architecture. `paradigm: multimodal` follows the explicit joint-modality description; it does not assert a particular supervised, contrastive or reinforcement-learning objective. These classifications retain low confidence.

## Results

### Reported pancreatic-cancer example

The announcement describes work with Broad Institute researchers on pancreatic ductal adenocarcinoma (PDAC), using patient-derived ex vivo models in a research program investigating transcriptional cell state as well as genetics. Figure 3's caption describes PDAC cell lines. These experimental settings should not be relabelled as clinical treatment outcomes.

| Source location | Publisher's reported observation | Page's qualification (editorial unless it quotes the source) |
|---|---|---|
| Announcement, *What this looks like in cancer biology* | Quine predicted and prioritized **thousands of compounds** for therapeutically relevant cell-state shifts. | The prose gives no exact screened denominator or validation sample size. |
| Same section; Figure 3 caption | Top-ranked compounds produced the largest intended **classical-to-basal** transcriptional shifts across experimental assays. | This is the source's qualitative wet-lab report; effect sizes, uncertainty and comparative performance are not supplied in the text. |
| Same section | Search narrowing and prioritization took **one weekend**, **potentially saving months** of experimental work and significant research costs. | The wording concerns narrowing and prioritization. It does not establish that all wet-lab validation finished that weekend or a measured controlled time-saving effect. |
| Same section | **Basal-to-classical** shifts were weaker, consistent with Quine's predictions. | Preserve direction: the two transitions are not reported as equally successful. |
| Same section | Several compounds moved cells toward a **distinct third phenotype**, predicted by Quine and observed experimentally. | The announcement says the researchers had not fully anticipated the finding; a two-state-only interpretation is too narrow. |
| Same section | Some of the strongest effects came from compounds with **unexpected mechanisms of action**, which the announcement offers as “early evidence that AI can uncover new opportunities for drug repurposing and discovery”. | Early, qualitative evidence; the text names no compounds or mechanisms. |

The official overview VTT, at **00:03:02.950–00:03:22.509**, frames therapeutic discovery “in pancreas cancer in particular” by asking whether the team could do “a drug repurposing study, where we take known compounds that have already been approved”. The captions do not say PDAC; reading this as the announcement's PDAC example is the page's own identification. At **00:03:29.350–00:03:49.669** it asks whether a larger-scale computational model could “hone down from 7000 8000 candidate drugs, down to 10 or 20 that we might want to test in the lab”. These are spoken quantities inside a question, not an exact tabulated cohort, the size of the list actually nominated, or a computed reduction percentage; the announcement says only that a handful of promising candidates were prioritized. At **00:03:49.669–00:04:09.669**, the speaker describes an initial nominated list from a weekend of model running, followed by taking the nominations into wet-lab testing. The overview stream itself is not archived or visually verified; these statements are grounded in the publisher's captions only.

### Evidence and access limits

The announcement's *At a glance* explicitly requires researcher review and validation, and excludes clinical or medical use. Using newly integrated RNA datasets and tasks to represent the richer cell-state landscape, stronger state-transition predictions and calibrated confidence estimates are described as continued work. They should not be written as already demonstrated capabilities. The claim of useful multi-modal generalization likewise remains qualitative at this source level.

The homepage reports a **16-week** fellowship, applications **September 29–November 2, 2026**, and fellowship dates **June 7–September 24, 2027**. These are source-period access details captured October 6, 2026. The homepage says participation, access, support and research resources are subject to eligibility, selection, available capacity and written Fellowship terms, and that applying “does not guarantee selection or access”. The announcement describes a deliberate, phased approach, with initial availability limited to the Quine Fellows program and select research collaborations, ongoing internal review and built-in safeguards; it expects to expand access through products like Microsoft Discovery as the technology matures.

The archived research-map data (`papers.json`) contains **46** records, 42 of them flagged map-visible. Their paper-specific dataset sizes, benchmarks and performance claims describe related works; they are not pooled into Quine's results here. The archived sources include no independent corroboration of these results.

## Figures

**Unnumbered lead schematic (viewed original; unchanged copy).** The image visibly separates the world-model foundation from the harness (labelled Orchestration and reasoning) and shows the Knowledge and Tools blocks. Its labels were read visually; the displayed image does not itself show the entire scientist–wet-lab loop described in the alternative text.

*Figure omitted in the public edition; see the figure "Quine foundation and harness schematic" in the [original paper](https://www.microsoft.com/en-us/research/blog/introducing-quine-an-ai-research-system-designed-for-the-complexity-of-biology/).*

Source: Fusi and Carlson (2026), *Introducing Quine: An AI research system designed for the complexity of biology*, unnumbered lead image. Publisher HTML.

**[figure-extract-deferred] Animated Figures 1–3.** All three original MP4s are archived. Visual playback and frame extraction are deferred; the following descriptions paraphrase the original HTML **figure-caption text**, not unseen in-video labels, plots or animations. No numerical value is transcribed from the videos. Each figure's video element also declares a still poster frame, and all three posters are archived as images (Figure 1 `original/assets/ea8d6697101e.png`, Figure 2 `0e08bea7c383.png`, Figure 3 `28711502085c.png`); they are not used for the descriptions below.

- **Figure 1:** archived MP4. Its caption describes the two frontier components inside a loop from scientist question to proposals, experimental designs and returning measurements, which sharpen both the scientist's next question and the model itself.
- **Figure 2:** archived MP4. Its caption distinguishes biological scales from the overlapping modalities and says jointly learned representations let evidence at one level inform another.
- **Figure 3:** archived MP4. Its caption reports that, in PDAC cell lines, top-ranked compounds produced the largest classical-to-basal transcriptional shifts as validated by wet-lab experiments, and that weaker reverse shifts and unexpected movement toward an additional phenotype were also consistent with Quine's predictions.

Source for all three deferred figures: Fusi and Carlson (2026), *Introducing Quine: An AI research system designed for the complexity of biology*, Figures 1–3, original HTML captions. The separate overview has an archived poster and VTT; the homepage declares an overview MP4 and a YouTube stream, and its capture-time text shows the note “Playing this video loads content from YouTube.” (the homepage's script replaces its static fallback text when a YouTube id is declared); neither video is in the archive.

## Key innovation

The proposed contribution is an integrated research process: jointly learned biological representations inform intervention hypotheses, an interactive harness connects models and evidence to scientific work, and experiments guide subsequent questions and system development. The wet-lab example supplies early qualitative evidence for this process. It does not quantify how much each component contributes or establish superiority over all alternative research systems.

## Lineage

**Collective foundation.** The homepage says, “Quine builds on years of research at Microsoft”, then names proteins, regulatory genomics, cancer cell state, pathology, microscopy and biological data. Its linked research journey explains those lines of inquiry and the map preserves the named related works. The announcement likewise says “Quine grew out of our own research” (*Learning through discovery – an invitation*), and the research journey describes “the work across biology and machine learning that shaped it”. Each of these claims refers to a research portfolio; it does not individually predicate Quine's derivation on each linked paper. No individual ancestor key is emitted from that portfolio-level statement. `lineage: []` records this bounded reading, not an absence of prior work or missing wiki pages.

**Component-level relationships.** Statements that one earlier work extends another (the Virchow line and PRISM in pathology; FLIP2 expanding the FLIP benchmark in proteins) concern those earlier works, rather than a Quine-specific per-work derivation. They remain in the archived journey; they are not automatically Quine ancestry. The overview VTT's statement that the harness builds on the biological model names Quine's own components, rather than a separately identified publication.

**Prospective direction.** The announcement expects to expand access through products like Microsoft Discovery as the technology matures. This is a future access direction, not an established successor-paper relation.

**Scope of this reading.** The announcement, the project homepage, the research-journey narrative and its map records, and the overview captions were read for statements about what Quine grew from or builds on, with Quine as subject or object. Those found include the portfolio-level sentences quoted above, the homepage's account of “how we arrived at Quine”, the announcement's wish to “continue building on that foundation”, and the captions' component-level statement. None names an individual work.

## Connections

- [embedding-space](../concepts/embedding-space.md) (see-also) — conceptual prerequisite for learned representations; this link does not claim that Quine uses the architectures or losses on that concept page.
- multimodal-learning (see-also) — joint biological evidence across modalities, as described in the announcement.
- [world-model](../concepts/world-model.md) (see-also) — the announcement's state-and-intervention modeling ambition.
- [tool-use](../concepts/tool-use.md) (see-also) — the harness connects models, scientific tools and researchers. This is a topic connection, not a claim that a named agent paper is Quine's ancestor.
- [src-aido-2026](src-aido-2026.md) (contrasts-with) — a proposed biological world model of intervention-conditioned dynamics, contrasted under *Common confusions*.
- [src-prism2-2026](src-prism2-2026.md) (see-also) — Quine's research map lists a PRISM2 record (Vorontsov et al., arXiv 2025); this vault page shares the name and first author. Whether they are the same work is not established here, and no lineage claim is made.

## Common confusions

- **Joint world model vs orchestration of specialists.** The source contrasts joint biological representations with siloed specialist models; the harness still connects the world model to other models and tools.
- **World-model ambition vs a perfect biological simulator.** The goal includes predicting how biological state responds to interventions and reasoning over their future consequences, but the announcement says the world model “will never perfectly model biology” and “simply needs to usefully inform experimental design”.
- **Quine's world model vs other uses of the term in this vault.** Here the world model is a jointly trained multimodal model of biological state and intervention response, separate from the harness's orchestration and reasoning models. In [RAP](src-rap-2023.md) the world model is a frozen language model prompted to predict the next reasoning state; in [src-native-biological-lm-2026](src-native-biological-lm-2026.md) it is a proposed process-based, multi-scale world model of biology; and in [AIDO](src-aido-2026.md) it is a proposed extension of a multiscale system of biological foundation models toward modeling biological dynamics under interventions, the sense nearest Quine's, though there it is a stated direction rather than a trained model. The shared idea is predicting state change under actions or interventions; the realizations differ. This contrast is the page's own.
- **Cell-state shift vs clinical benefit.** A transcriptional change in experimental PDAC models is not evidence that a treatment improves patient outcomes. Research-only scope remains explicit.
- **Model-generated hypothesis vs verified result.** Proposals become experimentally testable candidates; validation follows. The announcement says Quine's outputs “may be incomplete or inaccurate and require review by qualified researchers and appropriate scientific and experimental validation”, which applies to every output.
- **Weekend nominations vs completed experiments.** The announcement's prioritization account and the overview captions do not support a claim that the entire wet-lab program took one weekend.
- **Research portfolio vs Quine benchmark.** Related papers have their own models, datasets and metrics. Their results do not establish those same capabilities or scores for Quine.

## Glossary terms

- **World model:** in this announcement, a system intended to represent biological state, predict intervention responses and reason over future consequences.
- **Harness:** the interactive orchestration layer connecting models, tools, literature and researchers. This is the research-harness sense (cf. [src-aris-2026](src-aris-2026.md)), not a validation or test harness.
- **Multimodal:** here, jointly learning from biological evidence of different kinds and scales.
- **Cell state:** the transcriptional state discussed in the PDAC intervention example, as distinct from genetics; the announcement treats cellular state as a non-genetic feature of cancer.
- **Ex vivo:** general background, not defined in the source: Latin, literally “out of the living”; in use, biological material studied outside the organism or body. The announcement's article text uses it once, in “patient-derived ex vivo models” from its Broad Institute collaboration, where “patient-derived” (origin) and “ex vivo” (setting) are separate qualifiers. The research journey also uses “Ex Vivo” as the name of that joint Microsoft–Broad research program.
- **PDAC:** pancreatic ductal adenocarcinoma, the cancer setting of the reported example.
- **Experimental feedback:** measurements and unexpected findings that inform later questions and can supply future training signal.

## Quotes

- “Such a system would not replace experimentation.” — announcement, *The limits of experimentation*.
- “it simply needs to usefully inform experimental design.” — announcement, *What we've built*.

## Open Questions

- What exact backbone, training data, objectives, alignment across modalities and intervention representations implement the world model?
- What are the complete PDAC assay design, candidate counts, effect sizes, uncertainty estimates, comparators and reproducibility materials?
- How will the planned calibrated confidence estimates, described as continued work, be produced and validated, and which components account for improved generalization or experimental prioritization?
- How does performance transfer across biological contexts and interventions, and how are misleading shortcuts detected?
- How does the harness select tools, compare evidence and decide which uncertain prediction should receive experimental testing?
- What experimental feedback actually updates the model, on what schedule, and under what validation requirements?
- Animated Figures 1–3 and the overview video are outside the admitted evidence (ADR 0031 excludes video) and were not viewed; no in-video plot value or detail is adopted.
