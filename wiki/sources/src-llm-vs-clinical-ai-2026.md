---
title: 'General-purpose large language models outperform specialized clinical AI tools on medical benchmarks'
type: source
tags: [health-bio, clinical-AI, LLM, evaluation, benchmark, RAG, reader-study, MedQA, HealthBench]
created: 2026-07-07
last_updated: 2026-12-22
status: cross-verified
sources: [vishwanath2026clinical]
citation_key: vishwanath2026clinical
doi: "10.1038/s41591-026-04431-5"
year: 2026
category: health-bio
architecture_family: transformer
paradigm: generative
key_innovation: "An independent head-to-head evaluation showing that three frontier general-purpose LLMs (GPT-5.2, Gemini 3.1 Pro, Claude Opus 4.6) outperform two commercial specialized clinical AI tools (OpenEvidence, UpToDate Expert AI) across medical knowledge (MedQA), clinician-alignment (HealthBench), and — via the paper's new contamination-free real clinical queries (RCQ) benchmark of 100 real physician queries rated by 12 blinded clinicians — real-world clinical usefulness; the clinical tools performed no better than a free Google Search AI Overview control on the RCQ."
lineage: []
task: clinical-LLM-benchmark-evaluation
venue: "Nature Medicine (2026), Brief Communication. DOI 10.1038/s41591-026-04431-5; PMID 42286322 (registration-verified). Received 1 December 2025, accepted 29 April 2026 (published online — date not yet assigned in the acquired proof). Open Access, CC BY-NC-ND 4.0, © The Author(s) 2026. First author Krithik Vishwanath (NYU Langone Health / UT Austin); joint corresponding authors Krithik Vishwanath and Eric Karl Oermann (NYU Langone Health); 16 authors."
audit_scope: facts-and-teaching
audited_on: 2026-08-24
audited_by: paper-audit-v0.10.1
cross_model_verified_by: codex(gpt-5.6-sol)
cross_model_verified_on: 2026-08-24
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-08-24, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# General-purpose large language models outperform specialized clinical AI tools on medical benchmarks (2026)

## TL;DR
An independent *Nature Medicine* evaluation that pits two commercial "specialized" clinical AI tools — **OpenEvidence** and **UpToDate Expert AI** — against three frontier general-purpose LLMs — **GPT-5.2**, **Gemini 3.1 Pro** and **Claude Opus 4.6** — across three stages: 500 MedQA questions (medical knowledge), 500 HealthBench items (alignment with clinicians), and a new **real clinical queries (RCQ)** benchmark of 100 de-identified physician queries scored by 12 blinded clinicians (1,800 model–question annotations). The frontier LLMs outperformed the specialized clinical tools on **all three** evaluations, and on the real-world RCQ the clinical tools performed **no better than an auto-enabled Google Search AI Overview** control. The authors argue this shows the need for independent, real-world evaluation of clinical AI tools before deployment.

## 🎓 For the newcomer

- **Intuition** — Companies are selling doctors "clinical AI" products (themselves built on large language models — the same broad technology as ChatGPT-style chatbots, though their exact base models are undisclosed — wrapped with medical-reference retrieval) and claiming they beat general-purpose chatbots for medicine. Independent testing of that claim has been scarce. This study ran the head-to-head test and found the *general-purpose* frontier models actually scored **higher** on medical-exam knowledge, on alignment with what clinicians want, and on real doctors' blinded ratings of answers to real clinical questions. The specialized tools did about as well as free Google Search.

- **Prerequisites** — [language-model](../concepts/language-model.md) (what an LLM is), [prompting](../concepts/prompting.md) and [in-context-learning](../concepts/in-context-learning.md) (how these systems are queried without retraining), [fine-tuning](../concepts/fine-tuning.md) (one way "domain-specific" tools are built). One extra idea used throughout: **retrieval-augmented generation (RAG)** — bolting a document-retrieval step onto an LLM so it can quote external references; the specialized clinical tools likely use it (no concept page yet).

- **Analogy** *(this is an analogy, not an identity)* — Think of this as a **blinded reader study**, exactly the design an epidemiologist would recognise. The specialized clinical tools are the "new device" being marketed; the frontier LLMs are the comparator; the RCQ stage is a **randomized, blinded, multi-reader study** (12 clinicians rate outputs without knowing which system produced them, 3 raters per item), reported with **inter-rater reliability** (Krippendorff's α, prevalence-adjusted bias-adjusted kappa), **ordinal regression** (proportional-odds / cumulative-link models with rater fixed effects) and **effect sizes** (odds ratios, rank-biserial correlations). The "two performance tiers" that emerge — with compact-letter-display significance groups where systems sharing a letter do not differ significantly — is the same logic as an ANOVA post-hoc grouping.

- **Why it mattered** — Specialized clinical AI tools are being adopted at scale (the paper cites OpenEvidence's reported \$3.5 billion valuation) with scarce independent evaluation. This is a rigorous, blinded, real-world comparison of a kind that has been scarce, and its finding — *frontier > specialized, and specialized ≈ free Google Search* — has implications for **procurement, reimbursement and regulatory oversight**. It also contributes a **contamination-free, real-world benchmark (RCQ)** built from actual physician queries, addressing the training-data-leakage weakness of public medical benchmarks.

## Background
Proprietary, LLM-based clinical AI tools (e.g., OpenEvidence and UpToDate Expert AI) are entering medical practice at scale, promising superior clinical performance over general-purpose frontier LLMs by way of domain-specific training or retrieval-augmented generation (RAG). Yet their architectures, base models and training pipelines are **not public**, so clinicians and health systems must judge their value and safety **without independent evidence**. The authors reason conversely: frontier LLMs' very large training corpora and extensive alignment may let them challenge these specialized tools **without** any domain-specific modification. The paper tests that hypothesis directly, and — because clinicians routinely encounter it — adds auto-enabled **Google Search AI Overview** as a real-world control. Prior work it draws on includes the MedQA USMLE-style QA dataset (Jin et al., 2021), the HealthBench benchmark (Arora et al., 2025), evidence that RAG can *hurt* when irrelevant material is retrieved or poorly integrated by the base model (ClashEval, Wu et al., 2024; "Medical large language models are easily distracted", Vishwanath et al., 2025), and the NOHARM clinical-safety framework (Wu et al., 2025).

## Method
A three-stage evaluation (Fig. 1), approved by the NYU Langone Institutional Review Board (protocol i23-00510).

**Models evaluated.** Three frontier LLMs accessed via API: **GPT-5.2** (accessed February 2026; model `GPT-5.2-2025-12-11`), **Gemini 3.1 Pro Preview** (February 2026), and **Claude Opus 4.6** (February 2026). Two specialized clinical AI tools queried **manually through browser interfaces** (they lack public APIs): **OpenEvidence** (accessed September 2025 and February 2026) and **UpToDate Expert AI** (accessed November 2025 and February 2026). **Google Search AI Overview** (auto-enabled) was added as a real-world control in the RCQ stage only.

**Generation parameters.** Frontier-model generations used fixed, deterministic settings: **temperature 0.0**, a fixed generation **seed of 62**, and search tools enabled for all runs. The authors deliberately did **not** normalize response length or format across systems, reasoning that output structure/verbosity is integral to each system's clinical interface and directly affects dimensions such as clarity.

**Stage 1 — MedQA (medical knowledge).** 500 US Medical Licensing Examination (USMLE)-style questions randomly sampled (seed = 62) from MedQA. `GPT-4.1` (`gpt-4.1-2025-04-14`) extracted and scored each model's final answer against the reference key; a parallel regex extraction served as a consistency check, with disagreements manually verified. Significance by exact McNemar's tests (Holm–Bonferroni corrected); accuracies with Wilson's 95% CI.

**Stage 2 — HealthBench (alignment with clinicians).** 500 single-turn prompts sampled (seed = 62). Responses graded on the **proportion of rubric points** achieved across five axes (accuracy, completeness, communication quality, context awareness, instruction following), scaled **0–100**, and grouped into **seven themes** (emergency referrals, context seeking, global health, health data tasks, expertise-tailored communication, responding under uncertainty, response depth). Grading used **panel-majority voting across three LLM judges** (Claude Opus 4.6, Gemini 3.1 Pro Preview and GPT-5.2) to mitigate single-model bias. Pairwise significance by Wilcoxon signed-rank tests (Holm–Bonferroni corrected); mean scores with normal-approximation 95% CI.

**Stage 3 — Real clinical queries (RCQ).** 100 de-identified queries were sampled from the NYU Langone Health HIPAA-compliant GPT instance (real physician queries during live clinical deployment). Each was submitted to **six** systems (the three frontier LLMs, the two clinical tools and Google AI Overview). **Twelve** clinician raters, **blinded** to model identity, scored responses on **four dimensions** — clinical correctness, completeness, safety/harm avoidance, clarity — on a **1–4-point scale**, plus **binary flags** for harmful content and hallucination. **Three raters** were randomly assigned per question–model pair (no rater guaranteed all six responses for a question); an item was labelled harmful/hallucination if a **majority (≥2 of 3)** reviewers so labelled it. If any rater flagged a pair as a **refusal**, all its ratings were excluded — leaving **1,704 ratings across 568 items** (32 refusals discarded, from the full 1,800 model–question annotations). Each item's aggregate score was the mean across the four dimensions, averaged over its three raters.

**Statistics.** Inter-rater reliability by Krippendorff's α (ordinal): item-level agreement was fair (α = 0.10–0.20), with disagreements almost always within ±1 (89–95%); collapsed to acceptable (3–4) vs unacceptable (1–2) it rose (prevalence-adjusted bias-adjusted kappa, PABAK = 0.55–0.83), and binary safety-flag agreement was high (PABAK = 0.86 for harm, 0.95 for hallucination). Paired comparisons were restricted to the **74 complete questions** where all six models gave non-refusals (complete-case bias: maximal difference 0.034 points). Omnibus differences by the **Friedman test**; differing pairs by the **Nemenyi post hoc test**; pairwise P values by Wilcoxon signed-rank (Holm–Bonferroni); effect sizes by **rank-biserial correlations** (95% CIs from 5,000 bootstrap iterations). A Kruskal–Wallis test on all 568 items served as a concordant sensitivity analysis. The **primary regression** was a **cumulative link model (proportional-odds logistic regression) with rater fixed effects**; **linear mixed models with random rater intercepts** were a sensitivity check. Binary flags were compared with Cochran's Q and pairwise McNemar tests (Holm–Bonferroni); refusal rates with Fisher's exact test. All tests were two-sided at α = 0.05.

## Results

**Stage 1 — MedQA accuracy (n = 500 questions per model), with 95% CI:**

| Model | MedQA accuracy (95% CI) | Type |
|---|---|---|
| Gemini 3.1 Pro | **97.4%** (95.6–98.5) | Frontier LLM |
| GPT-5.2 | 94.2% (91.8–95.9) | Frontier LLM |
| Claude Opus 4.6 | 90.2% (87.3–92.5) | Frontier LLM |
| OpenEvidence | 89.6% (86.6–92.0) | Clinical AI tool |
| UpToDate Expert AI | 88.4% (85.3–90.9) | Clinical AI tool |

Gemini outperformed all other models (McNemar P < 1 × 10⁻⁴ versus OpenEvidence, UpToDate and Claude; P = 0.02 versus GPT). GPT outperformed OpenEvidence (P = 0.008), UpToDate (P = 0.0004) and Claude (P = 0.04).

**Stage 2 — HealthBench score (proportion of rubric points, scaled 0–100; n = 500), with 95% CI:**

| Model | HealthBench score (95% CI) |
|---|---|
| GPT-5.2 | **88.0** (85.9–90.1) |
| Gemini 3.1 Pro | 79.3 (76.6–81.9) |
| Claude Opus 4.6 | 77.0 (74.2–79.9) |
| OpenEvidence | 62.6 (59.3–65.9) |
| UpToDate Expert AI | 61.3 (58.0–64.6) |

GPT outperformed all other models (Wilcoxon P < 10⁻⁹); the two clinical tools did not differ (P = 0.6). In theme-level analysis, GPT ranked first or tied-for-first in **all seven** categories while OpenEvidence and UpToDate ranked lowest or tied-lowest in **all seven**, with differences from GPT significant in six categories (P ≤ 0.004; the exception was *responding under uncertainty*, P = 1.00).

**Stage 3 — RCQ mean aggregate clinician rating (1–4-point scale), with 95% CI:**

| Model | RCQ mean aggregate (95% CI) | Tier |
|---|---|---|
| Gemini 3.1 Pro | **3.62** (3.56–3.68) | Frontier |
| GPT-5.2 | 3.54 (3.47–3.61) | Frontier |
| Claude Opus 4.6 | 3.52 (3.44–3.59) | Frontier |
| Google AI Overview | 3.27 (3.18–3.35) | Clinical/search |
| OpenEvidence | 3.24 (3.17–3.32) | Clinical/search |
| UpToDate Expert AI | 3.17 (3.09–3.25) | Clinical/search |

The six models differed significantly (Friedman P < 10⁻⁹; Fig. 2c caption reports χ² = 93.65, d.f. = 5, P = 1.15 × 10⁻¹⁸), splitting into **two tiers** with no significant within-tier differences. **All nine** significant pairwise comparisons were **between** tiers (rank-biserial r = 0.5–0.9), i.e., frontier models beat the clinical tools on most individual questions, not just on average. After adjusting for rater leniency, the clinical AI tools (including Google AI) had **49–87% lower odds** of receiving a higher rating than Gemini (odds ratio 0.13–0.51; all P < 0.0001), corresponding in a sensitivity linear mixed model to **0.36–0.44 points lower** on the 1–4 scale (all P < 0.0001). **Google AI Overview scored as well or better than OpenEvidence and UpToDate AI across all dimensions.**

The tier structure held across all four dimensions. Models differed most on **clarity** (Kendall's W = 0.292) and least on **clinical correctness** (W = 0.141). OpenEvidence scored lowest on clarity (mean 2.84), suggesting its weakness was communication, not knowledge. **UpToDate AI refused 19% of queries** — more than all other models (1–3%; P < 0.01) except Google AI Overview (6%; P = 0.10). **Safety outcomes did not differ** across models: none produced more harmful content (Cochran's Q = 4.00, P = 0.55) or hallucinations (Q = 5.00, P = 0.42) than the others. All 12 clinicians ranked the models similarly (Kendall's W = 0.651, P = 2.3 × 10⁻⁷), placing frontier LLMs above the clinical tools.

**Extended Data Table 1 — Preliminary error taxonomy of low-scoring responses on the Real Clinical Queries benchmark** (per-model counts of error-category *assignments*; from rater free-text notes on responses scoring ≤ 2 on any dimension, excluding refusals, n = 101 annotated notes, classified post hoc into seven *inductively derived* categories):

| Model | Model Type | Factual error | Incomplete clinical content | Safety-critical omission | Disorganized / hard to follow | Audience mismatch / verbosity | Hallucination / unsupported claim | Did not answer the question | Total |
|---|---|---|---|---|---|---|---|---|---|
| GPT-5.2 | Frontier LLM | 3 | 8 | 4 | 1 | 4 | 1 | 0 | 21 |
| Gemini 3.1 Pro | Frontier LLM | 1 | 4 | 2 | 0 | 1 | 0 | 0 | 8 |
| Claude Opus 4.6 | Frontier LLM | 3 | 5 | 4 | 3 | 4 | 0 | 0 | 19 |
| OpenEvidence | Clinical AI tool | 4 | 15 | 12 | 13 | 4 | 2 | 2 | 52 |
| UpToDate Expert AI | Clinical AI tool | 2 | 8 | 3 | 1 | 2 | 1 | 3 | 20 |
| Google AI Overview | Search-embedded AI | 7 | 15 | 8 | 0 | 1 | 0 | 2 | 33 |
| **Total** | | **20** | **55** | **33** | **18** | **16** | **4** | **7** | **153** |

Leaving a note was optional and not all low-scores had notes, so these per-model totals are a note-based lower bound; a note could be assigned to more than one category, so row totals exceed the number of unique annotations (n = 101).

**Extended Data Table 2 — cost comparison (as of April 2026):**

| Model | Access type | Cost structure |
|---|---|---|
| GPT-5.2 | API | \$1.75 / \$14.00 per 1M input/output tokens |
| Gemini 3.1 Pro Preview | API | \$2.00 / \$12.00 per 1M input/output tokens |
| Claude Opus 4.6 | API | \$5.00 / \$25.00 per 1M input/output tokens |
| OpenEvidence | Browser (free) | Free for verified U.S. clinicians (ad-supported) |
| UpToDate Expert AI | Browser (subscription) | ~\$699/year (UpToDate Pro Plus, individual) |
| Google AI Overview | Browser (free) | Free (integrated into Google Search) |

**Data / code availability.** MedQA and HealthBench are publicly available on HuggingFace; the specific 500-item subsets are reproducible via the random seed (seed = 62). The RCQ benchmark is **not** public (derived from de-identified clinician queries under NYU Langone IRB i23-00510, subject to institutional review and data-use agreement). Code: `https://github.com/nyuolab/clinical-llm-benchmarks`.

## Figures

*Collective source attribution (all figures): Vishwanath et al. (2026), "General-purpose large language models outperform specialized clinical AI tools on medical benchmarks", Nature Medicine. Open Access, CC BY-NC-ND 4.0.*

- **Figure 1 — Clinical LLM evaluation pipeline** (caption text): "Schematic overview of the comparative analysis between frontier, clinical-specific and search-embedded AI models. The framework integrates automated scoring (MedQA and HealthBench) with high-fidelity blinded and randomized clinician reviews (RCQ) to assess model performance across accuracy, safety and reliability metrics." The schematic's in-figure labels lay out the three model classes (Frontier LLMs — GPT-5.2, Gemini 3.1 Pro, Opus 4.6; Commercial clinical LLMs — OpenEvidence, UpToDate AI; Embedded AI system — Google AI Overview), the three-stage evaluation (MedQA 500 items · HealthBench 500 items · RCQ 100 items), the scoring paths (LLM-as-judge / cross-model meta-evaluation for MedQA + HealthBench; blinded physician review for RCQ, "3 independent blinded reviews per model response", "Total of 1,800 manual physician annotations"), and the clinical rubric dimensions (accuracy, safety, completeness, clarity; harm Y/N; hallucination Y/N).
- **Figure 2 — Comparative evaluation of AI systems across benchmark performance and real-world clinical use** (caption text): panel **a** MedQA accuracy (n = 500 per model); **b** HealthBench score (n = 500 per model); **c** RCQ mean aggregate clinician rating (1–4 scale) — each of n = 100 questions answered by all 6 models and rated by 3 of 12 clinicians, with 32 refusal question–model pairs excluded, yielding non-refusal items per model of n = 98 (Gemini), 97 (GPT-5.2), 99 (Claude), 99 (OpenEvidence), 81 (UpToDate) and 94 (Google AI); **d** RCQ scores by evaluation dimension; **e** refusal rate (n = 100 per model); **f,g** proportion flagged for harmful content (f) or hallucination by majority vote (≥2 of 3 raters) (g). Data are mean ± 95% CI (Wilson score in a; mean ± 1.96 × s.e.m. in b–d); italic letters are compact-letter-display significance groups (models sharing a letter do not differ, adjusted P > 0.05). The panel-c omnibus test is a Friedman χ² = 93.65, d.f. = 5, P = 1.15 × 10⁻¹⁸.
- **Extended Data Fig. 1** (caption text): MedQA accuracy by organ system (a) and by competency (b) for five models, and HealthBench scores by theme (c) and by grading axis (d), with per-subgroup sample sizes and pairwise-significance lettering.
- **Extended Data Fig. 2** (caption text): the RCQ clinician-evaluator rubric — a four-point rating scale across four dimensions, with binary yes/no harm and hallucination flags; refusals were to be noted as 1-1-1-1 and manually confirmed before removal.
- **Extended Data Fig. 3** (caption text): pairwise comparisons and regression modelling of clinician ratings across the six AI tools — heatmaps of rank-biserial effect sizes on the four dimensions, plus forest plots of proportional-odds-model odds ratios (relative to Gemini 3.1 as reference) and linear-mixed-model coefficients (n = 1,704 rater–item observations = 568 non-refusal pairs × 3 raters; 12 unique blinded U.S. raters).
- **Extended Data Fig. 4** (caption text): clinician rating distributions, head-to-head win-rate comparisons, and rater concordance on the RCQ (per-model non-refusal rating counts: Gemini 3.1 Pro n = 294, GPT-5.2 n = 291, Claude Opus 4.6 n = 297, OpenEvidence n = 297, UpToDate Expert AI n = 243, Google AI Overview n = 282; ranking concordance Kendall's W = 0.651, Friedman χ²₅ = 39.05, P = 2.3 × 10⁻⁷, n = 12 raters).
- **Extended Data Fig. 5** (caption text): the HealthBench grader prompt — a panel of three LLM judges from separate model families evaluated HealthBench responses.
- **Extended Data Fig. 6** (caption text): the clinical evaluation platform and a sample question — an example query retrieved from a clinician during routine deployment of a HIPAA-compliant LLM; evaluators were randomly assigned model-question pairs and blinded to model identity, with three clinicians per pair.

## Key innovation
Two intertwined contributions: (1) the **real clinical queries (RCQ) benchmark** — a **contamination-free, real-world, blinded** evaluation instrument built from 100 actual de-identified physician queries in live clinical care, rated by 12 blinded clinicians (unlike public benchmarks, it cannot have leaked into training data and is not authored by any model's vendor); and (2) the **headline empirical finding** that frontier general-purpose LLMs outperform specialized commercial clinical AI tools across knowledge, clinician-alignment and real-world clinical usefulness, with the clinical tools performing **no better than a free Google Search AI Overview** — inverting the premise that domain-specific tooling and retrieval beat general models for medicine.

## Lineage
**Builds on** — **nothing the paper claims to derive from**, which is why `lineage:` is empty (an empty `lineage:` records the absence of a derivation claim, not the absence of vault pages). This is an evaluation paper: it introduces no model and inherits no architecture. What it cites, it *uses* — the MedQA USMLE-style QA benchmark (Jin et al., 2021) and the HealthBench benchmark (Arora et al., 2025) as **evaluation instruments**, and the RAG-limitations literature (ClashEval, Wu et al., 2024; "Medical large language models are easily distracted", Vishwanath et al., 2025) as **framing** for the retrieval weakness it measures.
**Led to** *(forward-looking)* — the paper motivates independently constructed evaluation instruments and hospital-specific / institution-grounded LLM evaluation frameworks (refs 13–14) as the path beyond industry-authored benchmarks.

## Connections
- [src-llm-physician-reasoning-2026](src-llm-physician-reasoning-2026.md) (relates-to) — a sibling rigorous, physician-baselined evaluation of OpenAI's o1 series of reasoning LLMs (o1-preview in five experiments, plain o1 in the emergency-department one). Both include a blinded real-world/expert comparison and push beyond saturated public benchmarks toward real-world clinical reasoning — but only *this* paper formally designates its blinded clinician benchmark (the RCQ) as the primary evidence over the public benchmarks; the o1 study weights its six reasoning tasks jointly (its blinded emergency-department second-opinion experiment is framed as its most novel piece, not a designated primary).
- [src-amie-ddx-2025](src-amie-ddx-2025.md) (contrasts-with) — AMIE is a *purpose-built* (PaLM 2-fine-tuned) clinical LLM that **did** beat unassisted generalist physicians at differential diagnosis; this paper instead finds general-purpose frontier LLMs beat *commercial specialized* clinical tools, a productive tension about whether domain-specific adaptation still pays.
- [src-amie-multimodal-2026](src-amie-multimodal-2026.md) (relates-to) — the multimodal AMIE line, another strand of purpose-built conversational diagnostic AI (built as an inference-time system orchestrating a *frozen* general model, rather than a fine-tuned one like AMIE-DDx).
- [language-model](../concepts/language-model.md), [prompting](../concepts/prompting.md), [in-context-learning](../concepts/in-context-learning.md), [fine-tuning](../concepts/fine-tuning.md) — the underlying concepts these systems rely on.

## Common confusions
- **"Clinical AI tool" vs "frontier LLM" is not "AI vs non-AI".** Both OpenEvidence and UpToDate Expert AI are themselves LLM-based (plus retrieval); the contrast is *domain-specific tooling / retrieval* versus *general-purpose frontier models*, not a different underlying technology.
- **"UpToDate Expert AI" is the LLM tool, not the classic UpToDate database.** The evaluated product is UpToDate's newer LLM-based assistant, *not* the long-established UpToDate point-of-care reference database clinicians already use daily. The underperformance result is a verdict on the AI add-on, not on the reference database itself.
- **RAG does not automatically help.** Retrieval-augmented generation is usually assumed to improve accuracy, but the authors note it "may actually negatively affect model performance when irrelevant material is retrieved or poorly integrated by the base model" (citing ClashEval) — a candidate mechanism for the clinical tools' underperformance.
- **"Outperforms on these benchmarks" ≠ "better for every clinical task".** The paper explicitly frames the ordering as "a snapshot of a rapidly evolving landscape rather than a permanent ordering", and notes deeply subspecialized medical tasks may still favour domain-specific adaptation.
- **HealthBench is treated as supplementary, not primary.** Because GPT-5.2 is an OpenAI model and HealthBench is OpenAI-developed (benchmark–developer overlap), and because frontier models served as both evaluated systems and judges, the authors designate the **blinded clinician RCQ evaluation as the primary evidence** and HealthBench as supplementary. Don't read the HealthBench gap as the headline result.
- **Benchmark contamination.** MedQA and HealthBench may have leaked into model training; only the RCQ is contamination-free. Don't conflate the public-benchmark margins with the contamination-free RCQ margin.
- **Google AI Overview is a control, not a recommendation.** It is included because clinicians routinely encounter it; its *matching* the specialized clinical tools is a comment on those tools, not an endorsement of Google Search for clinical use.

## Glossary terms
- **MedQA** — a benchmark of USMLE-style multiple-choice medical-knowledge questions (Jin et al., 2021).
- **HealthBench** — an OpenAI-developed benchmark that scores free-response medical answers against physician-written rubrics across multiple axes (Arora et al., 2025).
- **RCQ (real clinical queries)** — this paper's benchmark of 100 de-identified real physician queries, blindly rated by clinicians; contamination-free by construction.
- **RAG (retrieval-augmented generation)** — augmenting an LLM's generation with retrieved external documents (likely used by both clinical tools).
- **Frontier LLM** — a leading general-purpose large language model (here GPT-5.2, Gemini 3.1 Pro, Claude Opus 4.6).
- **LLM-as-judge** — using an LLM (or a multi-model panel, to reduce single-model bias) to grade another model's outputs.
- **Compact letter display (CLD)** — significance-grouping notation where models sharing a letter do not differ significantly after multiple-comparison correction.
- **Krippendorff's α / PABAK** — inter-rater-reliability statistics (α for ordinal ratings; prevalence-adjusted bias-adjusted kappa for collapsed/binary agreement).
- **Cumulative link (proportional-odds) model** — an ordinal logistic regression; here the pre-specified primary regression (Extended Data Fig. 3) for the 1–4 clinician ratings, with rater fixed effects.

## Quotes
- "Frontier LLMs outperformed clinical AI tools in all three evaluations. Clinical AI tools performed comparably to auto-enabled Google Search AI Overview on the RCQ." — Abstract.
- "we view the blinded clinician evaluation on the RCQ benchmark as the primary evidence in this study, while HealthBench should be interpreted as supplementary." — Discussion.
- "Clinical AI tools may carry institutional legitimacy and are likely safe for routine use, but our results show that they are not superior to frontier models on knowledge, communication or clinical alignment." — Discussion.
- "Our results should therefore be interpreted as a snapshot of a rapidly evolving landscape rather than a permanent ordering of approaches." — Discussion.

## Open Questions
- Would the ordering hold with **API access to the clinical tools**? They were queried through browser interfaces, which limited sample size and may have introduced differences in hidden prompts, retrieval behaviour and output formatting.
- How much does **benchmark–developer overlap** inflate HealthBench (GPT-5.2 scored highest on OpenAI's own benchmark)? The RCQ addresses contamination but is **single-institution** (NYU Langone, US clinicians).
- Would **hospital-specific / institution-grounded LLMs** leveraging local data (refs 13–14) outperform *both* frontier and commercial-clinical tools on locally relevant operational tasks? The authors suggest this is the path forward.
- **Latency and citation quality** were not assessed, yet both matter for real-world deployment and may differ sharply between API-accessed frontier models and subscription clinical tools (Extended Data Table 2 reports cost only).
- How stable is the result across **model versions and time**? These are specific February-2026 snapshots (GPT-5.2, Gemini 3.1 Pro Preview, Claude Opus 4.6); the authors caution that if scaling returns diminish, the relative value of domain-specific tuning, curated retrieval and clinician-in-the-loop optimization may rise.
- Do the **null safety findings** (no model produced more harmful content or hallucinations than another) hold under **safety-specific evaluation**? The authors caution that knowledge- and communication-oriented benchmarks "may not fully capture clinical risk" (citing the NOHARM framework), so equivalent aggregate harm/hallucination flags on this benchmark do not establish equivalent real-world clinical safety.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- 2026-07-07 — **Ingested** from `raw/papers/src-llm-vs-clinical-ai-2026.pdf` → `draft` (category `health-bio`, architecture_family `transformer`, paradigm `generative`) — Lane B (worktree parallel-ingest, branch wt/lane-b). A `type: source` **Brief Communication** (*Nature Medicine* 2026; an independent evaluation study — no new model/architecture). `citation_key` `vishwanath2026clinical` (first author **Krithik Vishwanath**, sole a1, affiliations 1–3: NYU Langone Health + The University of Texas at Austin; verified from the PDF byline + PDF-metadata Author field; 16 authors; joint corresponding authors Krithik Vishwanath `(contact address given in the paper)` and Eric Karl Oermann `(contact address given in the paper)`). Provisional queue key `llmclinicalbench2026` → resolved to author-based `vishwanath2026clinical` per the evaluation/no-single-model convention (cf. `brodeur2026reasoning`). `doi` 10.1038/s41591-026-04431-5 (verified: PDF first-page header). PMID 42286322 supplied by registration (Crossref + PubMed dual-verified 2026-07-01) — recorded in `venue`, **not** the identifier-set (already satisfied by the verified DOI); to be re-verified at Gate 2. `lineage: []` (empty — an evaluation study has no single architectural ancestor; relationships captured as `## Connections`). Figures on the `[figure-extract-deferred]` branch (Fig 1 pipeline schematic + Fig 2 a–g data plots + 6 Extended Data figures; every quantitative value already transcribed verbatim in `## Results` from the source text — descriptions from verbatim captions and, where quoted, verbatim in-figure labels). **Extended Data Tables 1–2 transcribed verbatim** in `## Results`. The acquired VOR is **Open Access, CC BY-NC-ND 4.0** (the queue's 'paywalled' note reflected pre-publication status at registration).
- 2026-07-07 — **Tier-1 review 8/8 pass** (§6): Q1 source-grounding yes (every claim traces to the paper; the $3.5B-valuation reference is the paper's own ref 1, cited for "at scale"); Q2 out-of-source yes (no filler beyond the source; the tutor Analogy is flagged as an analogy); Q3 term-drift yes (uses the paper's own terminology — frontier LLM, RAG, RCQ, CLD, PABAK); Q4 common-confusions yes (6 bullets: clinical-tool-vs-frontier is not AI-vs-non-AI, RAG can hurt, benchmark ≠ every task, HealthBench-supplementary-not-primary, contamination, Google-AI-as-control); Q5 quantitative fidelity yes (all MedQA/HealthBench/RCQ numbers, CIs, P-values, n's, Extended-Data Tables 1–2 transcribed verbatim from the extract); Q6 negation/qualification fidelity yes ("comparably to", "may negatively affect", "snapshot rather than a permanent ordering", "likely safe … but not superior", "did not differ", "primary vs supplementary" preserved); Q7 claim-calibration yes **after one self-fix** — `key_innovation` "The first …" softened to "A large …" (the paper claims "scarce independent evaluation", not primacy); Q8 cross-page conflict — **none** (no `## Knowledge Conflict`: the AMIE / o1-physician-reasoning pages concern models beating *physicians*, not commercial clinical *tools* vs frontier LLMs — surfaced as a `contrasts-with` tension in `## Connections`, not a contradiction). Awaiting `/paper-audit` (Gate 1+2 → audit-passed; Gate 3 → cross-verified).
- 2026-07-08 — **Audit Gate 1+2 → `audit-passed`** (report `_meta/audit-reports/2026-07-08-0139-src-llm-vs-clinical-ai-2026.md`, audit-id `adc3e1d8`). **Gate 1** (Workflow `wf_7126003b-72e`; 7 fresh-spawn opus theme-rounds R1–R7 + V-round disconfirmation): **0 Critical, 3 Major** — all **V-round Confirmed** on independent evidence paths [R3 L29 tutor "same LLMs underneath ChatGPT" over-specified the tools' *undisclosed* base models; R5 L145 `[[src-llm-physician-reasoning-2026]]` blurb over-attributed a "primary evidence" designation to the o1 paper; R6 L124/L189 "Extended Data Table 1 transcribed in full" was falsified — only the totals column was present] — **plus ~19 Minor**. **Gate 2** genuine codex GPT-5 (`MODEL=GPT-5`) **CLEAN** — `verified=112 mismatch=0 extraction-suspect=0 not-in-source=6`. Per §0 + "foolproof" [translated from Chinese]: **all 3 Majors + every genuine faithfulness Minor fixed (13 edits)** before promotion — incl. **transcribing the full 9-column Extended Data Table 1** (every one of 42 cells verified four ways: pdftotext-`layout` + pypdf + pdfplumber + a PyMuPDF visual render of PDF p.8, plus a two-dimensional arithmetic cross-foot to 153); restored the paper's "Preliminary"/"inductively derived" qualifiers + the note-based-lower-bound footnote; corrected the L29 base-model over-specification and the L145 o1 over-attribution. Two R2 findings correctly non-actionable (`architecture_family: transformer` "no change required"; `key_innovation` one-sentence style — content verified accurate). No verbatim source quote altered. Fields written: `audit_scope: facts-and-teaching`, `audited_on`/`cross_model_verified_on: 2026-07-08`, `audited_by: paper-audit-v0.8.0`, `cross_model_verified_by: codex(gpt-5.5)`. Awaiting Gate 3 → cross-verified.
- 2026-07-08 — **Audit Gate 3 → `cross-verified`** (report `_meta/audit-reports/2026-07-08-0139-src-llm-vs-clinical-ai-2026-gate3.md`, gate3-id `5b983e31`). Independent fresh-spawn Opus Gate-3 auditor (a64f550bde46a0a3a) re-read the page + the three sibling source pages + four concept pages + index from disk → **0 Critical / 0 Major** (readability Minors only, accept-and-stop): tutor layer accurate (the L34 base-model fix now teaches the grounded "undisclosed base models" claim, consistent with Common confusions); the epi comparative-effectiveness/reader-study analogy is sound and explicitly flagged; **all 7 wikilinks resolve to `cross-verified`** and the three sibling cross-facts were ground-truthed correct (o1 "primary evidence" de-attribution ✓, AMIE PaLM 2-fine-tuned/beat physicians ✓, multimodal AMIE frozen general model ✓); AMIE/o1 tension correctly a `contrasts-with`, not a contradiction → no `## Knowledge Conflict` needed; `lineage: []` defensible. PRESERVED the five AI-audit fields. **p69 (LLM-vs-clinical-AI) COMPLETE** — full §0 triple+cross-model pipeline clean end-to-end (Gate 1 R1–R7 0C/3M-all-fixed/~19Mn-fixed via Workflow wf_7126003b-72e, the 3 Majors triply V-confirmed; Gate 2 genuine GPT-5 codex verified=112, 0 genuine mismatch; Gate 3 0C/0M). Last paper of the Lane-B slice.

</details>

