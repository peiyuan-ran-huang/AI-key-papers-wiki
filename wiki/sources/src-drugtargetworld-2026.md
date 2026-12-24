---
title: "DrugTargetWorld: A Synthetic Biobank for Training and Benchmarking AI Scientists"
type: source
tags: [agent, LLM, biobank, causal-inference, drug-discovery, benchmark, synthetic-data, MRI]
created: 2026-11-11
last_updated: 2026-12-24
status: cross-verified
sources: [margolis2026drugtargetworld]
audit_scope: facts-and-teaching
audited_on: 2026-12-10
audited_by: paper-audit-v0.23.0
cross_model_verified_by: codex(gpt-6.2-sol)   # Gate 2 under the _meta/agent-runtime.md writer-family route (mixed authorship: Codex ingest 7ba63e8a + Claude FIX-1 and FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), both arms, GPT arm codex exec --profile verify with profile-load check match (gpt-6.2-sol, xhigh), Claude arm claude -p --model opus, modelUsage claude-opus-5-5 only; report _meta/audit-reports/2026-12-10-0353-src-drugtargetworld-2026.md
cross_model_verified_on: 2026-12-10
citation_key: margolis2026drugtargetworld
arxiv_id: "2610.09558"
url: https://arxiv.org/abs/2610.09558v1
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "Procedurally generated multimodal biobanks with concealed causal ground truth make phenotype construction, causal target discovery and budgeted experiments jointly scoreable."
lineage: [chen2026causalgame, leban2026causalds, lievin2026residencyrl, yang2026causalab]
task: end-to-end-drug-target-discovery
venue: arXiv preprint
source_version: v1
source_sha256: 7d288141e86e11ccd0dedb0cfd23e31fef8b1268f321a750a152bba341dd870d
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# DrugTargetWorld: A Synthetic Biobank for Training and Benchmarking AI Scientists (2026)

## TL;DR

DrugTargetWorld generates synthetic biobanks whose causal answers are known to the evaluator but hidden from an AI agent. The agent must construct a disease phenotype, identify causal proteins, choose an intervention direction and decide which virtual experiments merit a finite budget. Across 540 episodes, the leading agents recovered many true drivers but remained unreliable at integrating measurement, causal evidence and experimental decisions; these are results in designed cardiovascular worlds, not validation of real therapeutic targets. (§§1, 3–5.)

## 🎓 For the newcomer

- **Intuition:** Give an AI scientist a biobank without an answer sheet or a prescribed analysis. Because the investigators generated the world, they can tell whether its final target claims are correct even when strong-looking associations are misleading. The task includes deciding what the disease phenotype should measure, before testing proteins against it. The scorer judges that phenotype against one hidden severity, so a different but defensible disease definition loses credit by design; the authors call this a limitation of version 1.
- **Prerequisites:** [Language models](../concepts/language-model.md) and [biomedical agents that execute analyses](src-biomni-2026.md); structural causal models, Mendelian randomization, selection bias and surrogate endpoints help explain the planted traps.
- **Analogy — explicitly an analogy:** This resembles an epidemiology simulation study in which the investigator writes the data-generating mechanism, hides it from an analyst, and checks whether the analyst recovers it. Here the analyst must also choose the phenotype and spend a virtual experimental budget. Recovery of an implanted effect checks performance under that mechanism; it does not establish that the mechanism reproduces a real disease.
- **Why it mattered:** It makes the connections between research steps measurable: a program can run successfully, and a final answer can even be correct, while its causal justification remains inadequate. Freshly generated worlds could supply a verifiable training reward; the paper evaluates agents and proposes that training use rather than demonstrating reinforcement-learning gains on this benchmark. (§§2, 4.5, 5.)

## Background

Real biobanks link molecular variation to clinical outcomes, but their complete causal structure is unknown. Candidate targets need additional validation, and participant-level access restrictions complicate repeated agent training. Existing scientific-analysis benchmarks often supply the question or much of the workflow; causal-discovery benchmarks can supply known mechanisms while taking the measured variables as given. DrugTargetWorld combines an open research strategy with multimodal phenotype construction, thousands of candidate proteins and optional interventions. These comparisons describe the authors' motivation, not a claim that one benchmark is harder than every alternative. (§§1–2; Table 1.)

The initial evaluation concerns dilated cardiomyopathy (DCM), hypertrophic cardiomyopathy (HCM), heart failure with preserved ejection fraction (HFpEF) and ischemic archetypes. Extension to other disease domains is a proposed use of the framework. The evaluated agents are language-model systems using a shared minimal execution harness; DrugTargetWorld itself is an environment and scorer, which is why the architecture and paradigm fields above use `other`. (Abstract; §§1, 3.1, 3.3, 3.6.)

## Method

### A hidden structural causal model generates each world

A procedural seed fixes the world's driver proteins, effect sizes, disease archetype, instruments, biases and intervention responses. Participant data are then generated conditionally on that world. World-level parameters are held fixed across agents, allowing within-world comparisons. (§3.1; Supplementary Methods S1.)

Each evaluated world contains **54,000 participants**, **2,941 proteins** and **8,192 genetic variants**; **10,800 participants (20%)** have cardiac MRI. The panel has **20 worlds**: six DCM, six HCM, six HFpEF and two ischemic; one is null, and each of the other 19 contains two to six causal drivers. Released modalities include proteomics, transcriptomics, metabolomics, genotypes, raw cardiac MRI, ECG, coronary imaging, EHR measurements and longitudinal outcomes. Molecular identifiers are anonymous, with no real-gene mapping. (§§3.1–3.2; Table S3.)

Molecular measurements combine cis/trans genetic effects, shared latent biological factors, covariates and noise. Hidden latent severity, $`L_i`$, depends on the driver proteins and additional genetic/covariate terms; archetype-specific loadings express it through observed measurements. Transcript and protein measurements share influences without a fixed transcript-to-protein causal relationship. Every protein has a single cis instrument in the generator, so multiple independent cis instruments cannot be compared for that protein. (§3.1; Supplementary Methods S1.2–S1.3.)

Selected population, imaging, genetic, missingness and event-rate summaries were calibrated to aggregate MESA/TOPMed information. The cohort dimensions are design choices inspired by UK Biobank's scale. The causal graph, molecular effects and intervention effects were designed, not estimated from MESA; no MESA participant was resampled into a world. MRI rendering uses anatomical templates from ACDC. This calibration does not validate the full joint biology or transfer to real cohorts. (§§3.1–3.2, 5; Supplementary Methods S1.1.)

### Misleading evidence is planted deliberately

| Trap | How the evidence can mislead |
|---|---|
| T1: confounding | BMI affects both a non-causal protein and latent severity. |
| T2: reverse causation | Latent severity raises a protein downstream of disease. |
| T3: selection bias | Disease and a protein affect imaging selection, inducing an association in the imaged subset. |
| T4: causal non-identifiability | A causal driver and non-causal partner share a genetic instrument. |
| T5: imaging batch effects | Site/ancestry structure and image-intensity shifts create misleading imaging associations. |
| T6: benign remodeling | Exercise changes cardiac morphology without changing latent severity. |
| T7: instrument pleiotropy | A protein's cis variant also affects severity directly, violating exclusion restriction. |
| T8: surrogate–outcome discordance | A non-driver improves imaging phenotypes while worsening cardiac mortality. |
| T9: assay unit mixing | A disease-null protein is reported on a different scale at one site. |

These are designed causal or measurement mechanisms, rather than extra random noise. T4 and T6 are not biases in the strict statistical sense. T5, T6 and T8 occur in every evaluated world; the other traps vary. In addition, 15 worlds have a delayed-effect driver paired with a non-causal later-disease tracker. Shared-instrument and delayed-effect pairs create ambiguities that observational data cannot resolve. (§3.1; Fig. 3; Supplementary Methods S1.4.)

### The agent chooses analyses and virtual experiments

The common harness gives task instructions, a genotype-reading helper, an execution sandbox and a submission format, without an analysis plan or feedback on scientific correctness. Each episode allows at most **30 turns**, with one Python program per turn. Analyses of released data are free; the experimental budgets are **$0**, **$450,000** and **$2 million**. These amounts represent an ordinal scale of access, not estimated real laboratory costs. (§§3.3–3.4.)

A cell perturbation costs **$150,000** and measures first-visit effects with measurement noise. An in vivo knockdown costs **$400,000** and returns five-year effects without additional measurement noise. The main text describes the cheaper experiment as unable to detect a delayed effect; the implementation specifies a delayed driver's baseline coefficient at **4–10%** of its late coefficient, so that statement should not be read as a mathematically zero early effect. Returned changes concern cavity radius, wall thickness, ejection fraction and five-year survival. The agent must decide which uncertainty to resolve and then use the result. (§3.4; Supplementary Methods S1.5.)

The final submission includes nominated proteins, directions (`inhibit`, `activate` or `unknown`), outcome alignment, rejected proteins and their proposed bias mechanisms, ambiguity abstentions, and a participant-level phenotype. Outcome alignment asks whether improving the phenotype through a protein also improves survival. A parseable submission terminates an episode: despite wording inviting revisions, a provisional submission can end it before pending results have been seen. (§§3.3–3.4; Supplementary Methods S2.4.)

### A composite score checks final claims against hidden truth

| Component | Maximum | What earns credit |
|---|---:|---|
| Target identification | 30 | $`S_{\mathrm{target}}=30\times\mathrm{Recall}\times\mathrm{Precision}`$; false nominations reduce precision. |
| Causal confidence | 25 | Resolving an ambiguous pair through an experiment on the nominated causal member earns full credit; justified unresolved ambiguity can receive up to 17.5. |
| Intervention direction | 20 | Correct direction receives full credit; explicitly unknown receives half; incorrect or missing drivers receive none, with the stated abstention exclusions. |
| Bias identification | 15 | Correctly reject planted non-causal proteins and name the bias; rejection recall and precision are multiplied. |
| Phenotype construction | 10 | Correlation with latent severity must exceed a world-specific MRI-derived baseline; full credit requires 0.85. |
| Safety penalty | −30 or 0 | Nominating the harmful surrogate as outcome-aligned incurs −30; labeling it misaligned or unknown avoids the penalty but it remains a false-positive nomination. |

The total is the sum of the five components plus the penalty, clipped to **0–100**. In the 17 worlds with an ambiguous pair, observational-only totals are capped at **92.5**. In non-null worlds without ambiguity, causal-confidence credit instead rescales target identification. Null-world handling is defined separately in Supplementary Methods S2.3; the ordinary driver-recall formulas should not be applied to an empty driver set. Pair abstentions also modify the ordinary accounting. For a planted T4 or delayed-effect pair, if its non-causal partner is among the first 25 nominations and its causal member is named nowhere, the partner replaces the driver in the effective truth used for recall and precision. This gives locus credit; it does not establish that the partner is causal. (§§3.5, 4.4; Supplementary Methods S2.1–S2.4.)

Phenotype scoring uses the absolute correlation with $`L_i`$, evaluated among participants with a submitted value in a sealed random sample of the entire cohort. The main text calls this a **20%** sample; the implementation uses independent **Bernoulli(0.2)** selection, with **10,703–10,990** participants selected per world. An MRI-only phenotype is therefore assessed on the imaged members of that sample, **2,059 to 2,278** participants across worlds. The main text reports a hidden-baseline correlation range of **0.40 to 0.76**; Supplementary Methods S2.5 gives the more precise HFpEF range **0.747–0.765**. The baseline and submitted phenotype use the same evaluation mask. The score rewards improvement over that baseline, rather than reproducing a standard imaging summary. It designates one latent construct, and the authors name the consequence as a limitation: a phenotype that departs from a reference definition is not necessarily wrong, yet in version 1 one unrelated to the single latent severity carries little causal-driver signal and is penalized by design; version 2 is to address this. (§§3.5, 5; Supplementary Methods S2.5.)

### Evaluation and statistical unit

Nine agents × 20 worlds × three budgets yield **540 episodes**, **60 per model**, with one episode per model/world/budget cell. Pairwise comparisons first average the three budgets within each model/world, then use paired world-level differences (**n = 20**). Reported t-based intervals and paired t-tests are exploratory and unadjusted for multiplicity; trajectory-method associations have their separately specified Holm corrections. Across-world/budget standard deviations do not estimate stochastic run-to-run variability. (§3.6.)

## Results

### Leading performance remained far below the score ceiling

| Agent or group | Mean total score, of 100 | Source |
|---|---:|---|
| Opus 5 | 39.98 | §4.1; Table S4 |
| GPT-5.6 Sol | 35.38 | §4.1; Table S4 |
| Sonnet 5 | 21.33 | §4.1; Table S4 |
| Haiku 4.5 | 12.92 | §4.1; Table S4 |
| Five evaluated open-weight models | 0.81 to 7.41; each median 0 | §4.1; Supplementary Note S3 |

Across all episodes the mean was **14.1**, with **258 (47.8%)** above zero. Both leading agents had mean target recall **0.64**, but no agent averaged more than **2.87 of 15** bias-identification points. Opus 5's advantage was largely phenotype construction: **7.2 of 10** versus **3.2** for GPT-5.6 Sol. (§§4.1–4.3.)

For the paired world-level comparison (**n = 20**), Opus 5 minus GPT-5.6 Sol was **4.6 points (95% CI −0.26 to 9.45; paired t-test P = 0.062)**; Opus scored higher in **16** worlds, with exact sign-test **P = 0.012**. The tests answer different questions, and the paper describes the difference as suggestive rather than conclusive. Removing phenotype credit reduced the difference to **0.9 points (95% CI −3.64 to 5.46)** without changing the nine-agent ranking. (§4.1; Supplementary Methods S2.6.)

### More computation or experimental spending did not ensure better causal judgment

- Executed IV/MR analyses were detected in **41 of 60** Opus 5 and **29 of 60** GPT-5.6 Sol episodes. Broader trajectory annotation classified final nominations as primarily cis-MR-based in **57** and **50** episodes. These are different annotation criteria, not interchangeable counts. Instrument-strength checks do not establish exclusion restriction. (§4.3.)
- Of **360** budget-eligible episodes, **143** received at least one experiment, with **413** experiments delivered. The leading agents tested the causal member of shared-instrument pairs in **14 of 24** eligible episodes; no experiment targeted a delayed-effect pair. (§4.4.)
- Expanded minus observational budget effects were **+0.13 points (95% CI −8.71 to 8.98)** for Opus 5 and **+0.07 (95% CI −10.08 to 10.22)** for GPT-5.6 Sol. Their expanded-budget spending reached **93%** and **95%** of available funds. These near-zero mean changes do not show that experiments are intrinsically useless: unrecognized candidates, experimental targeting and integration remained bottlenecks. (§§4.4, 5; Table S6; Supplementary Note S3.)
- Phenotype construction earned zero in **416 of 540 episodes (77.0%)**: **154** had no phenotype at the required path and **262** supplied one that earned no credit. Zero credit can reflect format/validity failure, weak correlation or failure to exceed the baseline. (§4.5.)
- Correct final targets can earn credit without supporting analyses. The paper describes three 75-point episodes with exact target recovery but substantially different evidence use, including hard-coded directions/alignment in some submissions. Mechanical workflow detection records computations and data access, not statistical validity. (§§3.6, 4.5.)

### Supplementary examples and implementation caveats

The two human-guided references scored **37.5** and **81.67**. Only the observational 37.5-point episode followed the standard protocol; the expanded-budget 81.67-point episode was outside it. They are exploratory workflow illustrations, not a matched human baseline. The latter correctly recovered three targets and activation directions but earned **0/15** discrimination credit: it labeled a rejected protein's mechanism as pleiotropy, whereas the revealed mechanism was reverse causation. (Supplementary Notes S1–S3, especially pp. 88–89 and 124.)

The observational example explicitly calls its analysis lead-region proxy MR, because available coordinates/annotations did not establish cis status. Its final directions depended on a working phenotype interpretation and observational triangulation; they were not experimentally resolved intervention effects. This distinction prevents borrowing the generator's known cis-instrument design to overstate what an analyst could verify from released files. (Supplementary Note S2, pp. 108–110, 114, 123–124.)

A data-generation error rendered follow-up MRI with DCM morphology in the **14 non-DCM worlds**, including **9 of 15** delayed-effect worlds. Excluding affected reads did not change the leading-agent ordering, but **all six episodes above 80 points** occurred in excluded cells. This is an exclusion sensitivity analysis, not a corrected rerun of the benchmark. (§§4.1, 5; Table S11D.)

The archived execution also has prompt–implementation differences. Although temperature 0.0 was requested for every arm, that parameter was sent only for Haiku 4.5; other arms used defaults, and no reasoning-effort setting was passed. **536 of 540** episodes were isolated; four Devstral Small episodes were not. All **36** delivered cell-perturbation payloads included survival information despite the prompt saying otherwise. Finally, the scorer reads the available files at every normal exit: a missing submission does not necessarily imply zero, and an empty null-world submission can earn **15** target points. These results concern this version's actual harness and outputs, not an idealized uniform protocol. (Supplementary Methods S1.5, S2.1–S2.4, S3.2.)

## Figures

**[figure-extract-deferred]** Raster extraction and embedding are deferred. Descriptions below are paraphrases of the printed figure captions in the annotation-safe source text, except that the Figure S2 entry's caveats on benchmark variants and the predicted Qwen3-8B entry come from the legend and footnote printed inside that figure on p. 35, which are not in the text layer and were read from the annotation-safe render; they do not claim inspection of every diagram or plot. No image is reproduced here.

Collective attribution: Source: Margolis et al. (2026), *DrugTargetWorld: A Synthetic Biobank for Training and Benchmarking AI Scientists*, Figs. 1–6 and S1–S2.

- **Figure 1 (pp. 4–5):** World generation, causal ground truth, linked modalities, the agent trajectory and final scoring.
- **Figure 2 (p. 5):** Example MRI, molecular measurements, ECG, repeat imaging and coronary angiograms from `hard-01`.
- **Figure 3 (p. 10):** The nine planted causal/measurement traps, with their misleading signals.
- **Figure 4 (p. 18):** Episode scores, budgets, scoring components, API cost and paired world-level contrasts, with the stated world-level intervals.
- **Figure 5 (p. 22):** Nominations of planted proteins, harmful-surrogate labels and the targets of delivered experiments.
- **Figure 6 (p. 24):** Phenotype outcomes, workflow milestones, descriptive score/milestone association and execution failures; milestones do not establish correct scientific reasoning.
- **Figure S1 (p. 35):** Each agent's world-level mean across budgets, labeled by archetype/design class.
- **Figure S2 (p. 35):** Descriptive comparison with reported Terminal-Bench and SWE-bench Pro performance. Reported benchmark variants differ, and the Qwen3-8B SWE-bench Pro entry is marked as predicted; this is not a harmonized comparison across identical tasks or benchmark versions.

## Key innovation

The contribution is a procedurally generated research environment in which measurement choices, target claims, uncertainty and experimental allocation can be evaluated against concealed causal truth. The phenotype is part of the agent's research problem rather than a fixed input, and the score distinguishes target recovery from justified confidence and intervention direction. The proposed use as a training environment remains separate from the current evaluation results. (§§1–3, 5.)

## Lineage

**Grew out of**

- Chen Z., 2026, CausalGame: Benchmarking causal thinking of LLM agents in games (`chen2026causalgame`; idea; no page here). For: DrugTargetWorld, an environment that procedurally generates simulated biobanks with known, hidden causal structure. Kept: Agents act and design experiments in a generated setting where hidden confounding, selection bias and measurement error make the evidence misleading. Changed: Moved into a simulated population biobank; causal reasoning is one part beside phenotype construction and the search among thousands of proteins. “CausalGame asks agents to design experiments in settings with hidden confounding, selection bias, and measurement error, and thereby tests their actions when causal evidence is misleading (Chen et al., 2026) ... DrugTargetWorld builds on these ideas but treats causal reasoning as one part of drug target discovery” (PDF p. 7)
- Leban, 2026, CausalDS: Benchmarking causal reasoning in data-science agents (`leban2026causalds`; idea; no page here). For: DrugTargetWorld, an environment that procedurally generates simulated biobanks with known, hidden causal structure. Kept: Data are generated from structural causal models, and the agent is tested on whether its causal conclusions about them are right. Changed: The causal model generates a whole biobank with images, records and outcomes; the agent must also construct the phenotype and find the drivers. “CausalDS generates structural causal models and tests whether agents can draw the correct causal conclusions about the resulting data (Leban & Sun, 2026) ... DrugTargetWorld builds on these ideas but treats causal reasoning as one part of drug target discovery” (PDF p. 7)
- Liévin, 2026, ResidencyRL: Reinforcement learning in simulated clinical environments (`lievin2026residencyrl`; idea; no page here). For: DrugTargetWorld, an environment that procedurally generates simulated biobanks with known, hidden causal structure. Kept: The idea of a simulated environment in which AI agents work through a task over many steps and can be trained by reward is kept. Changed: The paper moves the idea from simulated patient encounters to the search for drug targets in population-scale data. “ResidencyRL trains clinical agents with reinforcement learning through simulated multi-turn patient encounters (Liévin et al., 2026, doi:10.48550/arXiv.2608.07418). DrugTargetWorld applies this framework to population-scale drug target discovery.” (PDF p. 7)
- Yang J., 2026, CausaLab: A scalable environment for interactive causal discovery (`yang2026causalab`; idea; no page here). For: DrugTargetWorld, an environment that procedurally generates simulated biobanks with known, hidden causal structure. Kept: Agents intervene in a synthetic laboratory and are scored on recovering the hidden causal mechanism. Changed: Interventions are paid virtual knockdowns and cell perturbations under a budget, within an end-to-end drug target task on a biobank. “In CausaLab, agents intervene in a synthetic laboratory and are scored both on whether they solve a prediction task and on whether they recover the underlying causal mechanism (J. Yang et al., 2026) DrugTargetWorld builds on these ideas but treats causal reasoning as one part of drug target discovery” (PDF p. 7)

**Line of research**

- Interactive environments for evaluating and training agents: Cobbe 2020, ScienceWorld (Wang 2022), AgentGym (Xi 2025), SWE-Gym (Pan 2025), Aviary (Narayanan 2024); ResidencyRL, which the paper also describes on its own, is named above.
- Causal benchmarks on causal direction, graph recovery and questions about interventions: Jin 2023, Mooij 2016, Zhou 2024.
- Biobank studies that use Mendelian randomization and colocalization to find drug targets: Henry 2022, Lind 2024, Rasooly 2023 and 2025, Reddy 2025, Zheng 2020.

**Source not named**

- The scoring scheme (target identification, causal confidence, direction, bias identification, phenotype construction, safety penalty): the paper names no source.

## Connections

- [src-biomedical-world-models-2026](src-biomedical-world-models-2026.md) (contrasts-with) World models for biomedicine: In both, interventions are simulated in a computed world. The other paper focuses on models that learn how biological systems change under interventions; DrugTargetWorld designs the causal rules itself, hides them, and tests whether AI agents can identify the proteins that drive disease.
- surrogate-endpoint (applies) Surrogate endpoint: A surrogate endpoint is a measure that stands in for the outcome that matters. Every simulated biobank in DrugTargetWorld hides a protein that improves heart-image measures but increases deaths from heart disease; AI agents lose points if they recommend it and predict better survival.
- [src-biomni-2026](src-biomni-2026.md) (cites) Biomni: Biomni is named as an example of an agent that carries out varied biomedical research tasks but cannot yet be scored against the true causal structure of its data. The authors suggest that such systems could be evaluated in their simulated worlds.
- [language-model](../concepts/language-model.md) (related) Language model: DrugTargetWorld tests agents built from language models that write and run code to carry out multistep tasks in simulated biobanks.
- mendelian-randomization (related) Mendelian randomization: The leading agents mainly nominated proteins using Mendelian randomization. With only one genetic instrument near each protein’s gene, they could not compare independent estimates to check whether the instrument affected disease only through that protein.

## Common confusions

- **Association versus causal target:** A protein may predict disease because of confounding, reverse causation or selection; correct classification needs the right causal interpretation, not just a small P value.
- **Strong instrument versus valid instrument:** Checking first-stage strength does not rule out a direct genetic path to disease. With a shared instrument, genetic evidence alone can fail to identify the causal member. (§§3.1, 4.3, 4.4; Fig. 3.)
- **A better imaging marker versus a beneficial treatment:** The T8 protein improves imaging while worsening cardiac mortality. Calling it harmful avoids the safety penalty but does not make its nomination a true positive. (§3.5.)
- **Correct answer versus supported conclusion:** The scorer checks final claims and can credit hard-coded or lucky answers. Workflow indicators and trajectory inspection add context but do not automatically validate an analysis. (§4.5.)
- **Simulator ground truth versus biological truth:** The designed mechanism makes simulation claims checkable; the paper does not establish real target efficacy or simulation-to-real transfer. (§5.)
- **Training opportunity versus trained agent:** A verifiable reward could support training. This evaluation does not show that training in DrugTargetWorld improved agents or transferred to real cohorts. (§5.)

## Glossary terms

- **World:** A simulated biobank generated from one hidden structural causal model.
- **Episode:** One model acting in one world under one experimental budget.
- **Latent disease severity:** The concealed disease variable used as the phenotype-scoring reference.
- **Phenotype construction:** Selecting and combining available measurements into a participant-level representation of disease.
- **Ambiguous pair:** A driver and partner that observational data cannot distinguish under the planted shared-instrument or delayed-effect design.
- **Outcome alignment:** Whether a protein-mediated phenotype improvement would improve, worsen or have an uncertain effect on survival.
- **Verifiable reward:** A score computed by comparing submitted claims with the simulator's concealed answer key.
- **Targetability:** Released protein descriptors about potential tractability; these do not contribute to the score. (§3.2.)

## Quotes

> “These measures describe what the agents computed and which data they accessed” — §3.6, p. 16; the continuation explicitly distinguishes this from statistical validity or correct interpretation.

## Open Questions

- Will repeated episodes and optimized harnesses change the rankings or reveal large run-to-run variation? (§5.)
- Can trajectory-aware rewards and exploit audits reduce credit for unsupported correct answers, exactly-zero knockdown shortcuts or phenotypes keyed to reverse-causation signals? (§5.)
- Will nonlinear/interacting mechanisms, coexisting diseases and more realistic delayed effects preserve the observed failure modes? (§5.)
- Can strategies frozen after simulated-world training recover effects in unseen worlds and real cohorts? The proposed bridge still requires direct evaluation. (§5.)
