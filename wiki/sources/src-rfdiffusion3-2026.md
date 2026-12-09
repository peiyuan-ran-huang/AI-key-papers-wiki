---
title: Atomic functional site scaffolding in biopolymers with RFdiffusion3
type: source
tags: [diffusion, protein-design, structural-biology]
created: 2026-11-23
last_updated: 2026-11-23
status: draft
sources: [butcher2026rfdiffusion3]
citation_key: butcher2026rfdiffusion3
doi: "10.1126/science.aeh2982"
year: 2026
venue: Science
category: health-bio
architecture_family: diffusion
paradigm: generative
key_innovation: "RFdiffusion3 uses free atom diffusion to generate biopolymer structures that satisfy constraints on the positions of atoms."
lineage: []
---
> **Status: `draft` (has not passed the checks).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Atomic functional site scaffolding in biopolymers with RFdiffusion3 (2026)

> **Draft coverage.** This page uses selected passages from the annotation-stripped main and supplementary PDFs. The publisher's Data S1 workbook is retained in the source archive. Zero workbook cells were read. The supplement and separate Data S1 caption are used here to identify the workbook's role.

## TL;DR

Butcher et al. present RFdiffusion3 (RFD3), a generative model for biopolymer structures. It uses free atom diffusion to generate structures around constraints on where atoms should be in three-dimensional space. (Main PDF, Abstract.)

## 🎓 For the newcomer

- **Intuition.** A biomolecule's function can depend on where individual atoms sit. Think of specifying a few required positions and asking a model to propose an overall structure that fits them. (Main PDF, Abstract.)
- **Prerequisites.** See [denoising diffusion](src-ddpm-2020.md) for the general idea of generating an output by gradually removing noise. See [protein structure prediction](src-alphafold2-2021.md) for a related task with a different starting point.
- **Analogy (biostatistics).** A constrained statistical model searches for a fit among solutions that meet specified requirements. Here the requirements concern the arrangement of atoms. The analogy illustrates the role of constraints. (Main PDF, Abstract.)
- **Why it mattered.** The studied design problem is framed at the level of the atoms involved in a function. The paper reports applications spanning different types of design challenges. (Main PDF, Abstract.)

## Background

The paper motivates the design problem with a physical observation: complex biomolecular functions can depend on the relative placement of many atoms. An atomic scaffold captures the geometric requirements that the generated structure is meant to accommodate. (Main PDF, Abstract and Fig. 1 heading.)

## Method

The authors call their approach **free atom diffusion**. The model proposes biopolymer structures that accommodate constraints on their atomic geometry. The paper describes this as all-atom design in the heading of Fig. 1. (Main PDF, Abstract and Fig. 1 heading.)

## Results

The authors report faster and more accurate constraint satisfaction than prior methods across the challenges summarized in the abstract. This is the authors' qualitative comparison for their reported evaluations. Benchmark-specific estimates and workbook-derived results fall outside the evidence reviewed for this draft. (Main PDF, Abstract.)

## Figures

[figure-extract-deferred] Figure coverage in this draft is limited to the printed caption heading of Fig. 1, “All-atom design with RFdiffusion3.” Figure panels and raster captures were deferred.

*Source: Butcher et al. (2026), Atomic functional site scaffolding in biopolymers with RFdiffusion3, Fig. 1.*

The supplementary PDF and the separate Data S1 caption identify Data S1 as the source data for manuscript panels, organized by panel. The workbook `science.aeh2982_data_s1.xlsx` is retained as supplied. Cell-based verification is outside this draft. (Supplementary PDF, Data S1 entry, and Data S1 caption.)

## Key innovation

RFD3 brings atomic constraints into a generative model for biopolymer structures. The emphasis is on accounting for the geometry of individual atoms when proposing a structure. (Main PDF, Abstract and Fig. 1 heading.)

## Lineage

The main text discusses RFdiffusion2 in the prior-work context. The lineage array records zero established per-work derivation claims from the passages reviewed here. The scope of those passages leaves the full paper's lineage to be checked in the later review. (Main PDF, opening background.)

## Connections

- [shares a diffusion paradigm with DDPM](src-ddpm-2020.md). Both papers concern diffusion-based generation.
- [contrasts with AlphaFold2](src-alphafold2-2021.md) in the task being studied. AlphaFold2 predicts protein structure given a sequence. RFD3 generates structures around atomic constraints.

## Common confusions

- **Design and prediction.** In the AlphaFold2 example, prediction starts with a sequence and asks about its structure. The design problem discussed here starts from geometric requirements and asks for a structure that can accommodate them. (Main PDF, Abstract. See also the structure-prediction connection above.)
- **Geometric fit and measured function.** A geometric result describes the proposed arrangement. A functional measurement addresses whether the molecule performs the intended function. Keep evidence for each outcome tied to its evaluation. (Main PDF, Abstract.)

## Glossary terms

- **Atomic constraint** — a requirement on the allowed geometry of atoms in a proposed structure. (Main PDF, Abstract.)
- **Functional site** — the part of a molecule where an arrangement of atoms contributes to a function. (Main PDF, title and Abstract.)
- **Free atom diffusion** — the authors' term for their diffusion-based approach to generation under atomic constraints. (Main PDF, Abstract.)

## Quotes

- “complex sets of atomic constraints” (main PDF, Abstract, physical page 1).
- “more rapidly and accurately than previous methods” (main PDF, Abstract, physical page 1, a comparison scoped to the challenges reported there).

## Open Questions

- How do the reported comparison endpoints distinguish constraint satisfaction, runtime and measured function in each evaluation?
- Which comparisons are supported by the printed paper, and which require the originating panel data?
