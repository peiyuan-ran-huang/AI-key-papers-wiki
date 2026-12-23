---
title: 'General-purpose large language models outperform specialized clinical AI tools on medical benchmarks'
type: source
tags: [health-bio, clinical-AI, LLM, evaluation, benchmark, RAG, reader-study, MedQA, HealthBench]
created: 2026-07-07
last_updated: 2026-12-23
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
An independent *Nature Medicine* evaluation that pits two commercial "specialized" clinical AI tools — **OpenEvidence** and **UpToDate Expert AI** — against three frontier general-purpose LLMs — **GPT-5.2**, **Gemini 3.1 Pro** and **Claude Opus 4.6** — across three stages: 500 MedQA questions (medical knowledge), 500 HealthBench items (alignment with clinicians), and a new **real clinical queries (RCQ)** benchmark of 100 de-identified physician queries scored by 12 blinded clinicians (1,800 model–question annotations). The frontier LLMs outperformed the specialized clinical tools on **all three** evaluations, and on the real-world RCQ the clinical tools performed **no better than an auto-enabled Google Search AI Overview** control. The authors conclude that such tools should be tested by independent parties, and on real-world tasks, before clinics start to use them.

## 🎓 For the newcomer

- **Intuition** — Companies are selling doctors "clinical AI" products (themselves built on large language models — the same broad technology as ChatGPT-style chatbots, though their exact base models are undisclosed — wrapped with medical-reference retrieval) and claiming they beat general-purpose chatbots for medicine. Independent testing of that claim has been scarce. This study ran the head-to-head test and found the *general-purpose* frontier models actually scored **higher** on medical-exam knowledge, on alignment with what clinicians want, and on real doctors' blinded ratings of answers to real clinical questions. The specialized tools did about as well as free Google Search.

- **Prerequisites** — [language-model](../concepts/language-model.md) (what an LLM is), [prompting](../concepts/prompting.md) and [in-context-learning](../concepts/in-context-learning.md) (how these systems are queried without retraining), [fine-tuning](../concepts/fine-tuning.md) (one way "domain-specific" tools are built). One extra idea used throughout: **retrieval-augmented generation (RAG)** — bolting a document-retrieval step onto an LLM so it can quote external references; the specialized clinical tools likely use it (see [text-embedding-and-retrieval](../concepts/text-embedding-and-retrieval.md)).

- **Analogy** *(this is an analogy, not an identity)* — Think of this as a **blinded reader study**, exactly the design an epidemiologist would recognise. The specialized clinical tools are the "new device" being marketed; the frontier LLMs are the comparator; the RCQ stage is a **randomized, blinded, multi-reader study** (12 clinicians rate outputs without knowing which system produced them, 3 raters per item), reported with **inter-rater reliability** (Krippendorff's α, prevalence-adjusted bias-adjusted kappa), **ordinal regression** (proportional-odds / cumulative-link models with rater fixed effects) and **effect sizes** (odds ratios, rank-biserial correlations). The "two performance tiers" that emerge — with compact-letter-display significance groups where systems sharing a letter do not differ significantly — is the same logic as an ANOVA post-hoc grouping.

- **Why it mattered** — Specialized clinical AI tools are being adopted at scale (the paper cites OpenEvidence's reported \$3.5 billion valuation) with scarce independent evaluation. This is a rigorous, blinded, real-world comparison of a kind that has been scarce, and its finding — *frontier > specialized, and specialized ≈ free Google Search* — has implications for **procurement, reimbursement and regulatory oversight**. It also contributes a **contamination-free, real-world benchmark (RCQ)** built from actual physician queries, addressing the training-data-leakage weakness of public medical benchmarks.

## Background
Products built on LLMs and marketed for medicine, such as OpenEvidence and UpToDate Expert AI, are being taken up in medical practice on a large scale. The promise is that training on medical material, or retrieving it while answering (retrieval-augmented generation, RAG), makes them better than a general-purpose frontier LLM. An outsider cannot judge this from the design, since architecture, base model and training are **not public**, and clinicians and health systems have had to decide on value and safety **without independent evidence**. The authors start from the opposite expectation: a frontier LLM has been trained on so much text, and aligned so extensively, that it may hold its own **without** being adapted to medicine. They test this directly. As a real-world control they add **Google Search AI Overview**, which appears automatically and which doctors often come across. Earlier work the paper draws on includes the MedQA dataset of USMLE-style questions (Jin et al., 2021); the HealthBench benchmark (Arora et al., 2025); evidence that RAG can *hurt*, namely when the retrieved text is beside the point or the base model makes poor use of it (ClashEval, Wu et al., 2024; "Medical large language models are easily distracted", Vishwanath et al., 2025); and the NOHARM clinical-safety framework (Wu et al., 2025).

## Method
The evaluation has three stages (Fig. 1). The NYU Langone Institutional Review Board approved it (protocol i23-00510).

**Models evaluated.** Five systems took part in all three stages:

| System | Kind | How it was queried | When |
|---|---|---|---|
| **GPT-5.2** (`GPT-5.2-2025-12-11`) | Frontier LLM | API | February 2026 |
| **Gemini 3.1 Pro Preview** | Frontier LLM | API | February 2026 |
| **Claude Opus 4.6** | Frontier LLM | API | February 2026 |
| **OpenEvidence** | Clinical AI tool | By hand, in a browser | September 2025 and February 2026 |
| **UpToDate Expert AI** | Clinical AI tool | By hand, in a browser | November 2025 and February 2026 |

The clinical tools offer no public API, hence the work by hand. **Google Search AI Overview** joined them as a real-world control in the RCQ stage only.

**Generation parameters.** The frontier models ran with fixed, deterministic settings: **temperature 0.0**, a **seed of 62**, and search tools switched on every time. Answers were deliberately **not** brought to a common length or format. The authors' reason is that how long an answer is and how it is laid out are part of the product a clinician works with; evening this out would hide real differences, for instance in clarity.

**Stage 1 — MedQA (medical knowledge).** From MedQA, 500 questions in the style of the US Medical Licensing Examination (USMLE) were drawn at random (seed = 62). `GPT-4.1` (`gpt-4.1-2025-04-14`) picked out each model's final answer and marked it against the key. As a check, a pattern-matching script (regular expressions) extracted the answers in parallel, and wherever the two disagreed a person checked. Models were compared in pairs by exact McNemar's tests (Holm–Bonferroni corrected), and accuracies are given with Wilson's 95% CI.

**Stage 2 — HealthBench (alignment with clinicians).** From HealthBench, 500 prompts, each a single turn (one message, one answer), were drawn in the same way (seed = 62). An answer earns points from a rubric, and its score is the **share of the points it could have earned**, from **0 to 100**. The rubric has five axes (accuracy, completeness, instruction following, context awareness, communication quality), and results are also broken down by **seven themes** (global health, emergency referrals, health data tasks, context seeking, response depth, expertise-tailored communication, responding under uncertainty). **Three LLM judges** did the marking (GPT-5.2, Claude Opus 4.6 and Gemini 3.1 Pro Preview) and the majority decided, to limit the bias that any single model might bring in. Models were compared in pairs by Wilcoxon signed-rank tests (Holm–Bonferroni corrected); mean scores have a normal-approximation 95% CI.

**Stage 3 — Real clinical queries (RCQ).** The material is a sample of 100 de-identified queries that physicians had sent to NYU Langone Health's HIPAA-compliant instance of GPT, a general-purpose model, during live clinical use. Each query went to all **six** systems (the three frontier LLMs, the two clinical tools and Google AI Overview), and **twelve** clinicians rated the answers while **blinded** to which system had written them.

- **Scores.** Each answer got 1–4 points on each of **four dimensions**: completeness, clinical correctness, clarity, and safety/harm avoidance. The mean over the four dimensions, averaged over the raters, is the item's aggregate score.
- **Flags.** Raters also said yes or no to harmful content and to hallucination. The label stuck if a **majority (≥2 of 3)** applied it.
- **Assignment.** Every question–model pair went to **three raters** picked at random, so a rater did not necessarily see all six answers to a question.
- **Refusals.** These were confirmed by hand. If any one rater had marked a pair as a refusal, all of its ratings were dropped. That removed 32 pairs; of the full 1,800 annotations, **1,704 ratings across 568 items** were left.

**Statistics.**

- *Do the raters agree?* On single items only fairly (Krippendorff's α for ordinal data, 0.10–0.20), although the disagreements lay between neighbouring scores (agreement within ±1 was 89–95%). Agreement was better once the scale was reduced to acceptable (3–4) or unacceptable (1–2), with a prevalence-adjusted bias-adjusted kappa (PABAK) of 0.55–0.83. For the yes/no safety flags it was high (PABAK = 0.86 on harm and 0.95 on hallucination).
- *Do the systems differ?* Paired tests use the **74 complete questions**, those that none of the six systems refused; a check for bias from this restriction found a difference of 0.034 points at most. The **Friedman test** asks whether there is any difference at all, and the **Nemenyi post hoc test** finds the pairs that differ. Wilcoxon signed-rank tests (Holm–Bonferroni) give the pairwise P values, and **rank-biserial correlations** the effect sizes (95% CIs from 5,000 bootstrap iterations). As a sensitivity analysis, Kruskal–Wallis tests on all 568 items gave concordant results.
- *Regression.* The **primary regression** is a **cumulative link model (proportional-odds logistic regression)** in which every rater has a fixed effect. **Linear mixed models**, with a random intercept for each rater, are the sensitivity check.
- *Flags and refusals.* The flags were compared by Cochran's Q and pairwise McNemar tests (Holm–Bonferroni), refusal rates by Fisher's exact test.

Every test is two-sided, with α = 0.05.

## Results

**Stage 1 — MedQA accuracy (n = 500 questions per model), with 95% CI:**

| Model | MedQA accuracy (95% CI) | Type |
|---|---|---|
| Gemini 3.1 Pro | **97.4%** (95.6–98.5) | Frontier LLM |
| GPT-5.2 | 94.2% (91.8–95.9) | Frontier LLM |
| Claude Opus 4.6 | 90.2% (87.3–92.5) | Frontier LLM |
| OpenEvidence | 89.6% (86.6–92.0) | Clinical AI tool |
| UpToDate Expert AI | 88.4% (85.3–90.9) | Clinical AI tool |

In McNemar tests Gemini came out ahead of every other model (P < 1 × 10⁻⁴ against Claude and both clinical tools, P = 0.02 against GPT). GPT in turn was ahead of Claude (P = 0.04), OpenEvidence (P = 0.008) and UpToDate (P = 0.0004).

**Stage 2 — HealthBench score (proportion of rubric points, scaled 0–100; n = 500), with 95% CI:**

| Model | HealthBench score (95% CI) |
|---|---|
| GPT-5.2 | **88.0** (85.9–90.1) |
| Gemini 3.1 Pro | 79.3 (76.6–81.9) |
| Claude Opus 4.6 | 77.0 (74.2–79.9) |
| OpenEvidence | 62.6 (59.3–65.9) |
| UpToDate Expert AI | 61.3 (58.0–64.6) |

GPT scored higher than each of the others (Wilcoxon P < 10⁻⁹), while the gap between the two clinical tools was not significant (P = 0.6). Theme by theme, GPT was first, or shared first place, in **all seven**; OpenEvidence and UpToDate were last, or shared last place, in **all seven**. Their distance from GPT was significant in six themes (P ≤ 0.004) but not in *responding under uncertainty* (P = 1.00).

**Stage 3 — RCQ mean aggregate clinician rating (1–4-point scale), with 95% CI:**

| Model | RCQ mean aggregate (95% CI) | Tier |
|---|---|---|
| Gemini 3.1 Pro | **3.62** (3.56–3.68) | Frontier |
| GPT-5.2 | 3.54 (3.47–3.61) | Frontier |
| Claude Opus 4.6 | 3.52 (3.44–3.59) | Frontier |
| Google AI Overview | 3.27 (3.18–3.35) | Clinical/search |
| OpenEvidence | 3.24 (3.17–3.32) | Clinical/search |
| UpToDate Expert AI | 3.17 (3.09–3.25) | Clinical/search |

The six systems were not rated alike (Friedman P < 10⁻⁹; the caption of Fig. 2c gives χ² = 93.65, d.f. = 5, P = 1.15 × 10⁻¹⁸). They fall into **two tiers**, and inside a tier no difference was significant: **all nine** significant pairs have one member in each tier. The effect sizes (rank-biserial r = 0.5–0.9) mean that, question by question, the frontier models were ahead in the majority of cases; their lead is not one of averages alone. Once the leniency of each rater is allowed for, the odds of a higher rating were **49–87% lower** for the clinical AI tools (including Google AI) than for Gemini (odds ratio 0.13–0.51; all P < 0.0001). The linear mixed model of the sensitivity check expresses this gap in points: **0.36–0.44** on the 1–4 scale (all P < 0.0001). **Compared with OpenEvidence and UpToDate AI, Google AI Overview did as well or better on every dimension.**

Each of the four dimensions shows the same tiers. Kendall's W, used here as a measure of how far apart the systems are, was largest for **clarity** (0.292) and smallest for **clinical correctness** (0.141). On clarity OpenEvidence came last (mean 2.84); the authors read this as a sign of a communication problem, not of a gap in knowledge. **UpToDate AI refused 19% of queries**, more often than the frontier models and OpenEvidence (1–3%; P < 0.01). Its difference from Google AI Overview (6%) was not significant (P = 0.10). **On the two yes/no safety flags the systems did not differ**: none stood out for harmful content (Cochran's Q = 4.00, P = 0.55) or for hallucinations (Q = 5.00, P = 0.42). The 12 clinicians arrived at similar rankings (Kendall's W = 0.651, P = 2.3 × 10⁻⁷), with frontier LLMs above the clinical tools.

**Extended Data Table 1 — what went wrong in low-scoring RCQ responses** (the authors call it a preliminary error taxonomy). The table counts how often each error category was *assigned*, per model. The basis is n = 101 notes in free text that raters had written about responses scoring ≤ 2 on any dimension, refusals excluded; the seven categories were formed *inductively*, after the ratings were in:

| Model | Model Type | Factual error | Incomplete clinical content | Safety-critical omission | Disorganized / hard to follow | Audience mismatch / verbosity | Hallucination / unsupported claim | Did not answer the question | Total |
|---|---|---|---|---|---|---|---|---|---|
| GPT-5.2 | Frontier LLM | 3 | 8 | 4 | 1 | 4 | 1 | 0 | 21 |
| Gemini 3.1 Pro | Frontier LLM | 1 | 4 | 2 | 0 | 1 | 0 | 0 | 8 |
| Claude Opus 4.6 | Frontier LLM | 3 | 5 | 4 | 3 | 4 | 0 | 0 | 19 |
| OpenEvidence | Clinical AI tool | 4 | 15 | 12 | 13 | 4 | 2 | 2 | 52 |
| UpToDate Expert AI | Clinical AI tool | 2 | 8 | 3 | 1 | 2 | 1 | 3 | 20 |
| Google AI Overview | Search-embedded AI | 7 | 15 | 8 | 0 | 1 | 0 | 2 | 33 |
| **Total** | | **20** | **55** | **33** | **18** | **16** | **4** | **7** | **153** |

Raters did not have to write a note, and some low scores have none, so the totals per model are a lower bound based on notes. They add up to more than the 101 annotated notes because a note could count under several categories.

**Extended Data Table 2 — cost comparison (as of April 2026):**

| Model | Access type | Cost structure |
|---|---|---|
| GPT-5.2 | API | \$1.75 / \$14.00 per 1M input/output tokens |
| Gemini 3.1 Pro Preview | API | \$2.00 / \$12.00 per 1M input/output tokens |
| Claude Opus 4.6 | API | \$5.00 / \$25.00 per 1M input/output tokens |
| OpenEvidence | Browser (free) | Free for verified U.S. clinicians (ad-supported) |
| UpToDate Expert AI | Browser (subscription) | ~\$699/year (UpToDate Pro Plus, individual) |
| Google AI Overview | Browser (free) | Free (integrated into Google Search) |

**Data / code availability.** MedQA and HealthBench can be downloaded from HuggingFace, and the seed (62) reproduces the two 500-item subsets. The RCQ benchmark is **not** public: its queries were collected from clinicians at NYU Langone (IRB i23-00510), and institutional review and data-use terms stand in the way of a release. Code: `https://github.com/nyuolab/clinical-llm-benchmarks`.

## Figures

*Collective source attribution (all figures): Vishwanath et al. (2026), "General-purpose large language models outperform specialized clinical AI tools on medical benchmarks", Nature Medicine. Open Access, CC BY-NC-ND 4.0.*

- **Figure 1 — Clinical LLM evaluation pipeline** (from the caption): a diagram of the whole comparison, with automated scoring for MedQA and HealthBench and blinded, randomized review by clinicians for the RCQ, to judge accuracy, safety and reliability. The schematic's in-figure labels lay out the three model classes (Frontier LLMs — GPT-5.2, Gemini 3.1 Pro, Opus 4.6; Commercial clinical LLMs — OpenEvidence, UpToDate AI; Embedded AI system — Google AI Overview), the three-stage evaluation (MedQA 500 items · HealthBench 500 items · RCQ 100 items), the scoring paths (LLM-as-judge / cross-model meta-evaluation for MedQA + HealthBench; blinded physician review for RCQ, "3 independent blinded reviews per model response", "Total of 1,800 manual physician annotations"), and the clinical rubric dimensions (accuracy, safety, completeness, clarity; harm Y/N; hallucination Y/N).
- **Figure 2 — how the systems did on the benchmarks and in real-world clinical use** (from the caption): **a** MedQA accuracy and **b** HealthBench score, both with n = 500 per model. **c** The aggregate RCQ rating (1–4 scale): all 6 models answered n = 100 questions, and 3 of the 12 clinicians rated each answer. Without the 32 refused question–model pairs, 98 items remain for Gemini, 97 for GPT-5.2, 99 each for Claude and OpenEvidence, 81 for UpToDate and 94 for Google AI. **d** The same ratings by dimension. **e** Refusal rate (n = 100 per model). **f** Share of answers flagged as harmful and **g** share flagged as hallucinated, each by majority vote (≥2 of 3 raters). In a to d the mean is shown with its 95% CI (Wilson score in a; mean ± 1.96 × s.e.m. in b–d). Italic letters mark significance groups: two models with a letter in common were not found to differ (adjusted P > 0.05). The omnibus test in panel c is a Friedman test (χ² = 93.65, d.f. = 5, P = 1.15 × 10⁻¹⁸).
- **Extended Data Fig. 1** (caption text): MedQA accuracy by organ system (a) and by competency (b) for five models, and HealthBench scores by theme (c) and by grading axis (d), with per-subgroup sample sizes and pairwise-significance lettering.
- **Extended Data Fig. 2** (caption text): the RCQ clinician-evaluator rubric — a four-point rating scale across four dimensions, with binary yes/no harm and hallucination flags; refusals were to be noted as 1-1-1-1 and manually confirmed before removal.
- **Extended Data Fig. 3** (from the caption): how the clinicians' ratings of the six AI tools compare — heatmaps of rank-biserial effect sizes on the four dimensions, plus forest plots of proportional-odds-model odds ratios (relative to Gemini 3.1 as reference) and linear-mixed-model coefficients (n = 1,704 rater–item observations = 568 non-refusal pairs × 3 raters; 12 unique blinded U.S. raters).
- **Extended Data Fig. 4** (caption text): clinician rating distributions, head-to-head win-rate comparisons, and rater concordance on the RCQ (per-model non-refusal rating counts: Gemini 3.1 Pro n = 294, GPT-5.2 n = 291, Claude Opus 4.6 n = 297, OpenEvidence n = 297, UpToDate Expert AI n = 243, Google AI Overview n = 282; ranking concordance Kendall's W = 0.651, Friedman χ²₅ = 39.05, P = 2.3 × 10⁻⁷, n = 12 raters).
- **Extended Data Fig. 5** (from the caption): the instructions given to the three LLM judges, each from a different model family, that marked the HealthBench answers.
- **Extended Data Fig. 6** (from the caption): the platform on which the clinicians did their ratings, with one example, a question that a clinician had asked a HIPAA-compliant LLM in routine work. Three clinicians saw each model-question pair; they were assigned at random and did not know which model had answered.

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
- **HealthBench is treated as supplementary, not primary.** Because GPT-5.2 is an OpenAI model and HealthBench is OpenAI-developed (benchmark–developer overlap), and because the frontier models both took the test and marked it, the authors designate the **blinded clinician RCQ evaluation as the primary evidence** and HealthBench as supplementary. Don't read the HealthBench gap as the headline result.
- **Benchmark contamination.** MedQA and HealthBench may have leaked into model training; only the RCQ is contamination-free. Don't conflate the public-benchmark margins with the contamination-free RCQ margin.
- **Google AI Overview is a control, not a recommendation.** It is included because clinicians routinely encounter it; its *matching* the specialized clinical tools is a comment on those tools, not an endorsement of Google Search for clinical use.

## Glossary terms
- **MedQA** — a benchmark of USMLE-style multiple-choice medical-knowledge questions (Jin et al., 2021).
- **HealthBench** — an OpenAI-developed benchmark that scores free-response medical answers against physician-written rubrics across multiple axes (Arora et al., 2025).
- **RCQ (real clinical queries)** — this paper's benchmark of 100 de-identified real physician queries, blindly rated by clinicians; contamination-free by construction.
- **RAG (retrieval-augmented generation)** — augmenting an LLM's generation with retrieved external documents (likely used by both clinical tools).
- **Frontier LLM** — a leading general-purpose large language model (here GPT-5.2, Gemini 3.1 Pro, Claude Opus 4.6).
- **LLM-as-judge** — using an LLM (or a multi-model panel, to reduce single-model bias) to grade another model's outputs.
- **Compact letter display (CLD)** — a notation for significance groups: if two models have a letter in common, no significant difference was found between them after correction for multiple comparisons.
- **Krippendorff's α / PABAK** — inter-rater-reliability statistics (α for ordinal ratings; prevalence-adjusted bias-adjusted kappa for collapsed/binary agreement).
- **Cumulative link (proportional-odds) model** — an ordinal logistic regression; here the pre-specified primary regression (Extended Data Fig. 3) for the 1–4 clinician ratings, with rater fixed effects.

## Quotes
- "Frontier LLMs outperformed clinical AI tools in all three evaluations. Clinical AI tools performed comparably to auto-enabled Google Search AI Overview on the RCQ." — Abstract.
- "we view the blinded clinician evaluation on the RCQ benchmark as the primary evidence in this study, while HealthBench should be interpreted as supplementary." — Discussion.
- "[…] our results show that they are not superior to frontier models on knowledge, communication or clinical alignment." — Discussion (on clinical AI tools; the authors grant that these may have standing with institutions and are probably safe in routine practice).
- "Our results should therefore be interpreted as a snapshot of a rapidly evolving landscape rather than a permanent ordering of approaches." — Discussion.

## Open Questions
- Would the ordering hold with **API access to the clinical tools**? Working through a browser limited the sample size and may have let in other differences (hidden prompts, how each tool retrieves, how it formats its output).
- How much does **benchmark–developer overlap** inflate HealthBench (GPT-5.2 scored highest on OpenAI's own benchmark)? The RCQ addresses contamination but is **single-institution** (NYU Langone, US clinicians).
- Would **hospital-specific / institution-grounded LLMs** leveraging local data (refs 13–14) outperform *both* frontier and commercial-clinical tools on locally relevant operational tasks? The comparison is this page's question; the authors suggest a possible combination: hospital-specific models that use an institution's data, meant to limit external harm, and frontier models used carefully where the task is less sensitive.
- **Latency and citation quality** were not assessed, yet both matter for real-world deployment and may differ sharply between API-accessed frontier models and subscription clinical tools (Extended Data Table 2 reports cost only).
- How stable is the result across **model versions and time**? These are specific February-2026 snapshots (GPT-5.2, Gemini 3.1 Pro Preview, Claude Opus 4.6); the authors add that domain-specific tuning, curated retrieval and optimization with clinicians involved may gain ground if the gains from scaling shrink.
- Do the **null safety findings** (no model produced more harmful content or hallucinations than another) hold under **safety-specific evaluation**? The authors caution that knowledge- and communication-oriented benchmarks "may not fully capture clinical risk" (citing the NOHARM framework), so equivalent aggregate harm/hallucination flags on this benchmark do not establish equivalent real-world clinical safety.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- 2026-07-07 — **Ingested** from `raw/papers/src-llm-vs-clinical-ai-2026.pdf` → `draft` (category `health-bio`, architecture_family `transformer`, paradigm `generative`) — Lane B (worktree parallel-ingest, branch wt/lane-b). A `type: source` **Brief Communication** (*Nature Medicine* 2026; an independent evaluation study — no new model/architecture). `citation_key` `vishwanath2026clinical` (first author **Krithik Vishwanath**, sole a1, affiliations 1–3: NYU Langone Health + The University of Texas at Austin; verified from the PDF byline + PDF-metadata Author field; 16 authors; joint corresponding authors Krithik Vishwanath `(contact address given in the paper)` and Eric Karl Oermann `(contact address given in the paper)`). Provisional queue key `llmclinicalbench2026` → resolved to author-based `vishwanath2026clinical` per the evaluation/no-single-model convention (cf. `brodeur2026reasoning`). `doi` 10.1038/s41591-026-04431-5 (verified: PDF first-page header). PMID 42286322 supplied by registration (Crossref + PubMed dual-verified 2026-07-01) — recorded in `venue`, **not** the identifier-set (already satisfied by the verified DOI); to be re-verified at Gate 2. `lineage: []` (empty — an evaluation study has no single architectural ancestor; relationships captured as `## Connections`). Figures on the `[figure-extract-deferred]` branch (Fig 1 pipeline schematic + Fig 2 a–g data plots + 6 Extended Data figures; every quantitative value already transcribed verbatim in `## Results` from the source text — descriptions from verbatim captions and, where quoted, verbatim in-figure labels). **Extended Data Tables 1–2 transcribed verbatim** in `## Results`. The acquired VOR is **Open Access, CC BY-NC-ND 4.0** (the queue's 'paywalled' note reflected pre-publication status at registration).
- 2026-07-07 — **Tier-1 review 8/8 pass** (§6): Q1 source-grounding yes (every claim traces to the paper; the $3.5B-valuation reference is the paper's own ref 1, cited for "at scale"); Q2 out-of-source yes (no filler beyond the source; the tutor Analogy is flagged as an analogy); Q3 term-drift yes (uses the paper's own terminology — frontier LLM, RAG, RCQ, CLD, PABAK); Q4 common-confusions yes (6 bullets: clinical-tool-vs-frontier is not AI-vs-non-AI, RAG can hurt, benchmark ≠ every task, HealthBench-supplementary-not-primary, contamination, Google-AI-as-control); Q5 quantitative fidelity yes (all MedQA/HealthBench/RCQ numbers, CIs, P-values, n's, Extended-Data Tables 1–2 transcribed verbatim from the extract); Q6 negation/qualification fidelity yes ("comparably to", "may negatively affect", "snapshot rather than a permanent ordering", "likely safe … but not superior", "did not differ", "primary vs supplementary" preserved); Q7 claim-calibration yes **after one self-fix** — `key_innovation` "The first …" softened to "A large …" (the paper claims "scarce independent evaluation", not primacy); Q8 cross-page conflict — **none** (no `## Knowledge Conflict`: the AMIE / o1-physician-reasoning pages concern models beating *physicians*, not commercial clinical *tools* vs frontier LLMs — surfaced as a `contrasts-with` tension in `## Connections`, not a contradiction). Awaiting `/paper-audit` (Gate 1+2 → audit-passed; Gate 3 → cross-verified).
- 2026-07-08 — **Audit Gate 1+2 → `audit-passed`** (report `_meta/audit-reports/2026-07-08-0139-src-llm-vs-clinical-ai-2026.md`, audit-id `adc3e1d8`). **Gate 1** (Workflow `wf_7126003b-72e`; 7 fresh-spawn opus theme-rounds R1–R7 + V-round disconfirmation): **0 Critical, 3 Major** — all **V-round Confirmed** on independent evidence paths [R3 L29 tutor "same LLMs underneath ChatGPT" over-specified the tools' *undisclosed* base models; R5 L145 `[[src-llm-physician-reasoning-2026]]` blurb over-attributed a "primary evidence" designation to the o1 paper; R6 L124/L189 "Extended Data Table 1 transcribed in full" was falsified — only the totals column was present] — **plus ~19 Minor**. **Gate 2** genuine codex GPT-5 (`MODEL=GPT-5`) **CLEAN** — `verified=112 mismatch=0 extraction-suspect=0 not-in-source=6`. Per §0 + "foolproof" [translated from Chinese]: **all 3 Majors + every genuine faithfulness Minor fixed (13 edits)** before promotion — incl. **transcribing the full 9-column Extended Data Table 1** (every one of 42 cells verified four ways: pdftotext-`layout` + pypdf + pdfplumber + a PyMuPDF visual render of PDF p.8, plus a two-dimensional arithmetic cross-foot to 153); restored the paper's "Preliminary"/"inductively derived" qualifiers + the note-based-lower-bound footnote; corrected the L29 base-model over-specification and the L145 o1 over-attribution. Two R2 findings correctly non-actionable (`architecture_family: transformer` "no change required"; `key_innovation` one-sentence style — content verified accurate). No verbatim source quote altered. Fields written: `audit_scope: facts-and-teaching`, `audited_on`/`cross_model_verified_on: 2026-07-08`, `audited_by: paper-audit-v0.8.0`, `cross_model_verified_by: codex(gpt-5.5)`. Awaiting Gate 3 → cross-verified.
- 2026-07-08 — **Audit Gate 3 → `cross-verified`** (report `_meta/audit-reports/2026-07-08-0139-src-llm-vs-clinical-ai-2026-gate3.md`, gate3-id `5b983e31`). Independent fresh-spawn Opus Gate-3 auditor (a64f550bde46a0a3a) re-read the page + the three sibling source pages + four concept pages + index from disk → **0 Critical / 0 Major** (readability Minors only, accept-and-stop): tutor layer accurate (the L34 base-model fix now teaches the grounded "undisclosed base models" claim, consistent with Common confusions); the epi comparative-effectiveness/reader-study analogy is sound and explicitly flagged; **all 7 wikilinks resolve to `cross-verified`** and the three sibling cross-facts were ground-truthed correct (o1 "primary evidence" de-attribution ✓, AMIE PaLM 2-fine-tuned/beat physicians ✓, multimodal AMIE frozen general model ✓); AMIE/o1 tension correctly a `contrasts-with`, not a contradiction → no `## Knowledge Conflict` needed; `lineage: []` defensible. PRESERVED the five AI-audit fields. **p69 (LLM-vs-clinical-AI) COMPLETE** — full §0 triple+cross-model pipeline clean end-to-end (Gate 1 R1–R7 0C/3M-all-fixed/~19Mn-fixed via Workflow wf_7126003b-72e, the 3 Majors triply V-confirmed; Gate 2 genuine GPT-5 codex verified=112, 0 genuine mismatch; Gate 3 0C/0M). Last paper of the Lane-B slice.

</details>

