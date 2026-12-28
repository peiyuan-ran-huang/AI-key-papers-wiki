---
title: "A multi-agent system for automating scientific discovery"
type: source
tags: [AI, agent, health-bio, drug-discovery, scientific-discovery]
created: 2026-10-19
last_updated: 2026-12-28
status: cross-verified
sources: [ghareeb2026robin]
citation_key: ghareeb2026robin
doi: "10.1038/s41586-026-10652-y"
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "Robin links literature-grounded therapeutic hypothesis generation to analysis of human-run experiments, allowing the results to inform another hypothesis cycle."
venue: "Nature 655 (2026), 497–505"
task: drug-repurposing
lineage: [skarlinski2024paperqa2]
audit_scope: facts-and-teaching
audited_on: 2026-11-01
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-01
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# A multi-agent system for automating scientific discovery (2026)

## TL;DR

Robin coordinates literature agents (Crow and Falcon) with a data-analysis agent (Finch) in an iterative drug-discovery workflow. In a dry age-related macular degeneration (dAMD) demonstration, human scientists chose and ran the experiments; Robin proposed retinal pigment epithelium (RPE) phagocytosis as an assay, analysed resulting data and proposed follow-up work. The abstract states that “All hypotheses, experimental directions, data analyses and data figures in the main text of this report were produced by Robin”, while the Author contributions say that four named authors “conceived the project and designed the experiments”. The abstract calls Robin “capable of fully automating both hypothesis generation and data analysis for experimental biology” and “one of the first AI systems to autonomously discover and validate novel therapeutic candidates within an iterative lab-in-the-loop framework”, while describing the overall approach as “semi-autonomous”. The authors report in-vitro phagocytosis effects for ripasudil and KL001. This is a lab-in-the-loop demonstration, not an autonomous wet laboratory or evidence of clinical efficacy.

## 🎓 For the newcomer

- **Intuition.** Robin first searches literature to suggest a testable disease mechanism and candidate drugs. Scientists run the proposed type of experiment. Finch then analyses the measurements so the next suggestions can respond to evidence rather than only to papers.
- **Prerequisites.** [Language models](../concepts/language-model.md) and [prompting](../concepts/prompting.md) give background for the agent layer, whose tool calling (and Finch's ReAct-based prompting) goes beyond the prompting page's scope of zero-, one- and few-shot prompts and task-name prefixes; [Co-Scientist](src-ai-co-scientist-2026.md) is another hypothesis-generation system. As general background (the paper does not state it), RPE cells engulf shed photoreceptor outer segments; this study uses measured uptake as its laboratory readout.
- **Analogy (illustrative, not an identity).** An epidemiologist can use a literature tool to prioritize candidate exposures, then analyse a new cohort and revise the next study question. The cohort measurement is still collected and checked by people. Robin similarly joins proposal and analysis while human investigators provide the laboratory data.
- **Why it mattered.** The paper demonstrates a feedback cycle across literature search, experimental results and revised hypotheses in one biomedical case. It also makes visible the distinction between automating intellectual steps and automating experimental execution.

## Background

Drug repurposing can require connecting knowledge spread across biology, clinical research and pharmacology. The authors ask whether agents that synthesize literature and analyse newly acquired experimental data can help make such connections. Their proof of concept concerns dAMD, for which Robin proposed seeking compounds that improve RPE phagocytosis. This is a specific cellular strategy, not a claim that one in-vitro readout captures the whole disease.

Crow and Falcon are literature-search agents based on PaperQA2: Crow produces concise reviews and Falcon deeper candidate assessments. Finch performs computational analyses of flow-cytometry and RNA-sequencing data. Robin orchestrates them and can use experimental results to generate another round of suggestions (main text, “Robin: a multi-agent system for scientific discovery”; Fig. 1). The reported experimental loop still depends on human selection, protocol construction and laboratory work.

In the reported implementation, Robin used the Aviary framework to call agents, OpenAI o4-mini for literature synthesis and hypothesis generation, and Claude 3.7 Sonnet as the pairwise-ranking judge. The authors say the tool-call order was almost always the same, so they also translated Robin into a more stable notebook workflow. Finch uses an Aviary-based execution environment and a ReAct-style prompting strategy to write and run analysis code (Methods, “Robin implementation” and “Finch implementation”). These are implementation ingredients, not evidence that the system ran physical experiments autonomously. The Discussion concedes that the results “rely on frontier LLMs available in early 2025” but argues that Robin's model-agnostic architecture “ensures that its capabilities will scale alongside advances in underlying foundation models”; it likewise allows that “the rapidly advancing baseline capabilities of general-purpose coding agents may achieve parity with specialized harnesses such as Finch on standard computational tasks” while holding that “domain-specific architectures remain crucial for strictly enforcing experimental constraints and reliably orchestrating specialized bioinformatics toolchains”.

## Method

### Hypothesis-to-experiment cycle

Given dAMD as the target disease, Robin used Crow to review disease mechanisms, proposed and ranked in-vitro assays, and chose an RPE phagocytosis strategy. It then proposed drug candidates; Falcon prepared detailed literature reports, and an LLM-judged pairwise tournament ranked candidates. Human scientists reviewed the ranking and selected compounds for testing. The laboratory protocol was human-generated from Robin's assay suggestion (main text, pp. 499–500; Supplementary Figs. 1–11). The candidates and the long reports in Supplementary Tables 6–8 are **agent-generated proposals**, not independently established therapeutic facts.

The Methods say the tournament compared every pair for 25 or fewer hypotheses, or sampled 300 pairs above that size, then estimated ranking strength with a Bradley–Terry–Luce model. Domain experts' pairwise comparisons were given to Google's Gemini 2.5 Pro Preview, which generated the prompt used by the LLM judge. This is a ranking of *proposals*, not a measurement of therapeutic efficacy.

In the first screen, the team departed from two of Robin's suggestions: it initially used pHrodo beads “due to availability” instead of fluorescently labelled photoreceptor outer segments, and it used ARPE-19 cells instead of primary or stem-cell-derived RPE “to expedite our evaluation of the hypotheses by Robin”. The fluorescence readout detects bead uptake into acidic compartments. After human execution, Finch wrote analysis notebooks, gated flow-cytometry data and compared drug conditions. The paper reports that these results “were confirmed by a human analysis of the same data” (main Fig. 2; Supplementary Tables 1 and 3; Supplementary Figs. 12–13). The team then profiled Y-27632-treated cells by bulk RNA-seq; Finch performed differential-expression and Gene Ontology analyses across multiple trajectories (main Fig. 3; Supplementary Fig. 14).

Robin used these results to propose another candidate round. The team tested ten further compounds in ARPE-19 cells, then re-screened all drugs Robin had suggested in RPE stem cells (RPE-SCs) from one older donor, using labelled bovine rod outer segments instead of beads. Dose–response comparisons found ripasudil more potent than Y-27632 in both cell types, and the team performed follow-up RPE-SC RNA-seq (main Fig. 4; Supplementary Tables 4–5; Supplementary Figs. 15–17). The change in cells and phagocytosis substrate is important when comparing the two screens.

### Agent evaluation

The authors replaced Crow and/or Falcon with calls to OpenAI o4-mini, the model Robin itself uses for synthesis, to test the contribution of the literature agents. Human reference checks assessed randomly sampled proposals, and an LLM judge compared the wild-type and ablated proposals head to head; Supplementary Tables 6–9 hold the candidate reports, ranking/reference-check fields and assay-proposal checks. Finch was tested on task-specific flow-cytometry and RNA-seq rubrics, and separately on 170 curated BixBench question–answer pairs without the task-specific multistep prompts (main “Validation of the Robin architecture”; Extended Data Figs. 4–5; Supplementary Figs. 18–19; Supplementary Table 10). On BixBench, Finch could access capsule data and execute code, while the base LLM received question text without those capabilities; the comparison therefore tests the agent-and-tool setup as a whole. These evaluation settings measure different capabilities and should not be conflated. Separately, to test whether a general-purpose LLM-based agent could trivially recapitulate the ROCK-inhibitor finding, the authors gave the same candidate-generation prompt to OpenAI's Deep Research and screened its suggestions in RPE-SCs (main p. 503; Methods; Extended Data Fig. 6).

## Results

- **Workflow and time estimates.** The paper reports that a Robin workflow synthesized about 551 references in roughly 30 minutes. Its 294-hour human literature-processing comparator is calculated from a reading-speed assumption, whereas Robin's time is system wall-clock time. Table 1 estimates 359–424 human cognitive hours against less than 2 Robin hours for the listed intellectual tasks. The table states that it covers “intellectual tasks in a single discovery cycle”, so it does not count wet-lab execution, and its footnote c marks experimental design planning as “Performed by a human scientist in both workflows (lab-in-the-loop)”.
- **First experimental cycle.** Robin proposed ten potential dAMD mechanisms, selected RPE phagocytosis and then generated 30 candidate drugs. Humans tested five selected candidates in the initial ARPE-19/bead assay, including MFGE8 as a positive control. Y-27632 enhanced the measured uptake; Robin proposed follow-up RNA-seq (main pp. 499–501; Supplementary Table 3). Selection and laboratory implementation were human steps.
- **RNA-seq and mechanism hypothesis.** In the ARPE-19 Y-27632 comparison, the main text reports a threefold ABCA1 upregulation with adjusted *P* = 2.13 × 10⁻⁸³. The paper interprets actin-related changes as a possible uptake mechanism and autophagy-related expression as a possible clearance mechanism, while saying further work is needed to validate effects on autophagy (main Fig. 3 and p. 501). Differential expression is not itself proof of a causal pathway.
- **Second cycle and validation.** The authors report a 1.89-fold phagocytosis increase for ripasudil relative to DMSO in Finch's ARPE-19 analysis and 1.75-fold in the human analysis of those data. In RPE-SCs, ripasudil and Y-27632 again emerged as hits, and KL001 was identified as a hit. The paper notes that the ability of ROCK inhibition to enhance phagocytosis in RPE cells “is already known”; it adds that ROCK inhibitors “have been previously suggested for treatment of wet AMD and other retinal diseases of neovascularization” and calls Robin “one of the first” to propose them for dAMD via phagocytosis enhancement. The abstract says ripasudil, “to our knowledge, has never previously been proposed for the treatment of dry age-related macular degeneration”, and the paper presents KL001, to its knowledge, as a new phagocytosis enhancer. The RPE-SC experiment used cells from **one donor** and measured uptake in vitro; the paper says in-vivo validation is needed for a definitive comparison (main Fig. 4, pp. 501–503; Supplementary Tables 4–5). Workbook rows for ripasudil and KL001 occur in Supplementary Table 4 and for the RPE-SC screen in Supplementary Table 5.
- **Literature-agent ablation.** In the human reference checks, removing Falcon, or both Crow and Falcon, but not Crow alone, led to a “dramatic increase” in hallucinated references in sampled drug reports. For assay proposals, Crow's checked reports had no hallucinated references in this sample, whereas o4-mini's had 44.5 ± 6.37% (mean ± s.e.m.; *n* = 15 proposals) hallucinated references (main p. 503; Extended Data Fig. 4; Supplementary Tables 6–8 for the drug reports and Supplementary Table 9 for the assay proposals). This is a sample- and task-specific result, not a guarantee that Crow never hallucinates.
- **Deep Research comparison.** Asked for 19 novel drug candidates, Deep Research generated 17 unique ones (duplicating 2). “None of the suggested drugs by Deep Research were hits in this assay”, and it “did not suggest ROCK inhibition” (main p. 503; Extended Data Fig. 6). This is one RPE-SC screen, not a general comparison of the two systems.
- **Task-specific Finch rubrics.** With expert-provided prompts and data from the second dAMD screen, Finch met 86 ± 0% of the RNA-seq rubric and 100 ± 0% of the flow-cytometry rubric (mean ± s.e.m.; *n* = 3 runs each; main p. 503; Supplementary Figs. 18–19). These are rubric-adherence scores, not the BixBench accuracy below.
- **Finch benchmark.** Across the curated 170-question BixBench subset, Finch scored 22.8 ± 1.7% versus 1.6 ± 1.2% for Sonnet 3.7 without the agent harness (mean ± s.e.m.; *n* = 3 runs). Finch scored 15.3 ± 2.0% on the bioinformatics subset and 47.9 ± 1.5% on statistics. The workbook's Supplementary Table 10 lists 170 question rows, with 131 labelled Bioinformatics and 39 Statistics. The paper attributes the difficulty of the former partly to multistep pipelines and parameter choices (main p. 503).

The separate Supplementary Information PDF contains the tested drugs and working concentrations (Table 1), antibody inventory (Table 2), and Supplementary Figs. 1–20. The supplied Supplementary Tables 3–10 XLSX was processed through the exact-file, values-only exception in ADR 0029. Its eight sheets contain raw and normalized assay measurements (Tables 3–5), agent-produced drug reports and ranking/reference-check fields (Tables 6–8), assay-report reference checks (Table 9), and individual benchmark questions/results (Table 10). All 26 lossless batches were consumed and their hashes, line order and concatenation checked against the safe cell extract; 4,240 nonempty cells and 596 worksheet rows were structurally reviewed. The long generated narratives were summarized for scope and **not** biologically or bibliographically validated. Numerical claims above are grounded in the cited main text and identified table cells, not in the narratives' unverified literature claims.

**Source-internal inconsistency.** The main text says RPE-SC ABCA1 was upregulated after ripasudil, the Supplementary Fig. 17 caption calls ABCA1 “modestly upregulated,” and on the annotation-safe render the green ABCA1 points in both panels lie right of zero (positive log2 fold change). The caption, however, prints log2 fold changes of **−0.55 and −0.74** with and without ROS, and places those conditions in the left and right panels, respectively. Its printed values conflict with the plot in more than sign: on the render the left point lies at about +0.7 and the right at about +0.55, so the magnitudes also appear swapped between the panels. Its printed p-values (5.11 × 10⁻⁵ and 8.08 × 10⁻⁵, about 4.3 and 4.1 on the −log10 *P* axis) also differ from the plotted points, which both sit at about 3.3. The source does not explain these discrepancies. Because of that conflict, the modest effect and the single donor, do not use this RPE-SC result as an unqualified directional replication of the ARPE-19 finding (main p. 503; Supplementary Fig. 17).

## Figures

**[figure-extract-deferred]** No raster crops are embedded. The descriptions below use the main paper's printed captions and, where specified, in-figure labels in the annotation-safe text; main Fig. 4 and Supplementary Fig. 17 were also checked on annotation-safe full-page renders. Collective attribution for the unembedded main figures: Source: Ghareeb et al. (2026), “A multi-agent system for automating scientific discovery,” Figures 1–4.

- **Figure 1 — architecture and workflow.** The caption and in-figure agent labels distinguish Crow's concise search, Falcon's deeper reviews and Finch's analysis. The diagram includes a separate laboratory-experiment stage; it does not depict a robot performing the wet-lab work.
- **Figure 2 — dAMD hypothesis generation and first assay.** The caption describes the candidate and flow-cytometry workflow; the main text identifies the ARPE-19/pHrodo-bead implementation and human confirmation of the analysis. The caption adds that its example Finch plots (panels c–f) were “formatted for readability in publication by a human”.
- **Figure 3 — Y-27632 RNA-seq.** The caption identifies a Finch-made volcano plot, trajectory consensus and Gene Ontology analysis. The paper states that a human formatted example plots for readability; the text interpretation of autophagy is qualified as requiring validation.
- **Figure 4 — ripasudil and KL001.** The caption distinguishes ARPE-19 experiments from RPE-SC validation and gives three versus four wells for those plotted assays. The safe render shows the plotted dose–response panels and in-figure potency annotations; the page makes no unstated numerical potency comparison from their graphics.

Supplementary Figs. 1–20 provide workflow prompts, additional assay and RNA-seq displays, a microscopy validation of the bead assay, human analyses used as comparators (Supplementary Figs. 13–16), evaluation rubrics and the LLM judge's agreement with human experts (Supplementary Fig. 20). Supplementary Fig. 17's conflict between its printed values (fold-change signs, apparent panel assignment and p-values) and its plot is described under Results, rather than silently harmonized.

## Key innovation

Robin joins literature-grounded suggestions with autonomous analysis of new experimental data (after human data upload and, for RNA-seq, human preprocessing; see Common confusions) and then uses the results to refine the next hypothesis. The contribution is the coordinated feedback workflow demonstrated with human laboratory execution, not a new model architecture or a clinically validated dAMD treatment.

## Lineage

**Grew out of**

- Skarlinski, 2024, Language agents achieve superhuman synthesis of scientific knowledge (PaperQA2) (`skarlinski2024paperqa2`; method; no page here). For: Robin, a multi-agent system that automates hypothesis generation and data analysis for experimental biology by integrating literature search agents with data analysis agents. Kept: PaperQA2, a language model system that finds and summarises scientific literature. Changed: Two search agents are built on it, Crow for concise and Falcon for deep literature summaries, and they work inside Robin together with an agent for data analysis. “Crow and Falcon are literature search agents based on PaperQA2 that conduct concise and deep literature summaries, respectively” (PDF p. 3)

**Undecided**

- Mitchener, 2025, BixBench: a comprehensive benchmark for LLM-based agents in computational biology. For: The paper cites this work where it introduces Finch, the agent for data analysis that is one of the named parts of Robin. Against: The title of the cited work names a benchmark, and the paper uses it as a set of test questions for Finch. It calls Finch its own in-house agent and says that Finch was designed with a different framework, Aviary.

**Line of research**

- LLM systems for generating hypotheses (Boiko 2023, TxGemma, AI co-scientist, Huang 2025, Lu 2026, Ifargan 2025, AI Scientist-v2): credited with showing that dividing scientific reasoning among agents, fine-tuning, tools and human feedback gives reasonable hypotheses; Robin is set against them as covering all key steps.

**Source not named**

- Joining hypothesis generation with experimental data analysis in one continuous workflow: no source named.
- The tournament in which a language model ranks the hypotheses: no work is named as the source of the tournament; the statistical model behind the ranking is credited, and two studies of language models as judges are cited for comparing in pairs (Zheng 2023, Liu 2025).

## Connections

- [src-react-2022](src-react-2022.md) (uses) ReAct: Finch, the agent that analyses the experimental data for Robin, is instructed in a way based on ReAct, which the paper describes as balancing logical reasoning with practical execution.
- [src-ai-co-scientist-2026](src-ai-co-scientist-2026.md) (compares-with) Co-Scientist: The paper names Co-Scientist for dividing scientific reasoning into smaller tasks for several agents. It says that no such earlier system automates all key steps of research; Robin joins the forming of hypotheses with the analysis of experimental results.
- [src-biomni-2026](src-biomni-2026.md) (contrasts-with) Biomni: Both are AI agents for biomedical research, built in different ways: Biomni is a general-purpose agent that puts together its workflow for diverse research tasks, whereas Robin joins specialised agents in one continuous workflow from hypothesis to the analysis of experimental data.
- [ai-research-agent](../concepts/ai-research-agent.md) (applies) AI research agents: The paper presents Robin, an AI research agent for experimental biology: a system of cooperating agents that generates hypotheses, proposes experiments, interprets the results and then updates its hypotheses.
- [language-model](../concepts/language-model.md) (applies) Language model: Robin runs on language models: one summarises the literature and writes the hypotheses, another compares the hypotheses in pairs to rank them, and specialised agents search papers and analyse experimental data.
- [src-autonomous-science-agentic-ai-2026](src-autonomous-science-agentic-ai-2026.md) (later-work) Autonomous science with agentic AI: A later review that describes this work.
- [src-autoresearch-2026](src-autoresearch-2026.md) (later-work) AutoResearch AI: A later review that describes this work.

## Common confusions

- **Automated reasoning versus an autonomous laboratory.** Robin proposes experiments and analyses data. Humans choose candidates, make executable protocols, perform the wet-lab assays and supply measurements. On the analysis side they upload raw or semi-processed data, name the desired analysis approach and, for RNA-seq, perform read demultiplexing and alignment before Finch's differential-expression analysis.
- **New indication versus new biology.** The phagocytosis-enhancing effect of ROCK inhibition in RPE cells was already reported, and ROCK inhibitors had already been suggested for wet AMD. The paper's novelty claims are narrower: for the drug class it calls Robin “one of the first” to propose ROCK inhibitors for dAMD via phagocytosis enhancement, for ripasudil it says the drug has, to the authors' knowledge, never been proposed for dAMD, and for KL001 it claims, to its knowledge, a new phagocytosis role. None of these is the discovery of the phagocytosis effect or the first retinal use of ROCK inhibitors (abstract, p. 497; main pp. 500 and 503). A later Perspective, [Toward autonomous science with agentic artificial intelligence](src-autonomous-science-agentic-ai-2026.md), also questions the novelty of the successful validations.
- **Assay effect versus treatment effect.** Bead or rod-outer-segment uptake in cultured cells is a phagocytosis readout. It does not establish efficacy, safety or visual benefit in patients with dAMD.
- **Agent-produced literature report versus verified source.** The long drug proposals in Supplementary Tables 6–8 contain generated biomedical assertions and citations. The paper's human reference checks are sampled quality evaluations, not validation of each biological claim.
- **Task-specific rubric versus general benchmark.** High task-rubric adherence with expert-designed prompts and lower BixBench accuracy without them describe different evaluations. The paper adds that Finch is “reliant on prompt engineering by domain experts” and that its results “can vary between runs” even with identical prompts and data, a diversity it says it leverages by launching multiple analysis trajectories and synthesizing their outputs into a consensus-driven conclusion.
- **Estimated versus observed time.** The human time in Table 1 comes from assumed reading and work rates; Robin processing time is reported wall-clock time.

## Glossary terms

- **RPE phagocytosis:** uptake and processing of shed photoreceptor outer segments by retinal pigment epithelium (general background, not defined in the paper); here approximated by fluorescent bead or labelled rod-outer-segment assays.
- **Crow / Falcon:** Robin's concise and deep literature-search agents, respectively.
- **Finch:** Robin's computational data-analysis agent.
- **Lab-in-the-loop:** a cycle in which people execute experiments and provide measurements for an agent's next interpretation or hypothesis.
- **ROCK inhibitor:** compound inhibiting Rho-associated kinase; Y-27632 and ripasudil are tested examples in this paper.
- **BixBench:** the source of a curated panel of question–answer tasks used here to evaluate Finch without task-specific multistep prompts.

## Quotes

- “semi-autonomous approach to scientific discovery” — abstract, p. 497.
- “further work is necessary to validate any effects on autophagy” — main Results, p. 501.

## Open Questions

- Can the ripasudil and KL001 phagocytosis effects replicate across donors, disease-stage models and in vivo settings, then improve clinically meaningful outcomes?
- What explains the log2 fold changes printed in the Supplementary Fig. 17 caption, which are negative and whose magnitudes appear swapped between its with-ROS and without-ROS panels, and its printed p-values, which differ from the plotted points, given that its plotted ABCA1 points, its own wording and the main text all indicate upregulation: errors in the caption, a different contrast coding, or (for the p-values) a different statistic?
- How much of the candidate ranking benefit remains if every proposed candidate, including those not selected by humans, is tested under the same assay?
- How robust are Finch's conclusions to alternate flow gates, RNA-seq filters and prompts chosen without domain-expert intervention?
