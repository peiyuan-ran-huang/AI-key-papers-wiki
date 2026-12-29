---
title: "Self-consistency improves chain of thought reasoning in language models"
type: source
tags: [self-consistency, LLM, NLP, prompting, reasoning, chain-of-thought, in-context-learning, few-shot, decoding, sampling, arithmetic-reasoning, commonsense-reasoning]
created: 2026-06-26
last_updated: 2026-12-29
status: cross-verified
sources: [wang2023selfconsistency]
citation_key: wang2023selfconsistency
arxiv_id: "2203.11171"
year: 2023
category: agent
architecture_family: other
paradigm: other
key_innovation: "Replacing the single greedy-decoded chain of thought with 'self-consistency': sample a diverse set of reasoning paths from the model, then marginalize over them by majority vote on the final answer — a training-free, unsupervised, off-the-shelf decoding strategy (no fine-tuning, no verifier, no extra human annotation) that substantially improves arithmetic and commonsense reasoning (absolute gains in accuracy, e.g. GSM8K +17.9%, AQuA +12.2%, SVAMP +11.0%) and whose degree of agreement, which correlates with accuracy on GSM8K, may serve to estimate the model's uncertainty."
lineage: [stanovich2000individual, wei2022chain]
task: multi-step-reasoning
venue: "ICLR 2023 (arXiv:2203.11171)"
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Self-Consistency Improves Chain of Thought Reasoning in Language Models (2023)

## TL;DR
**Self-consistency** is a simple, training-free **decoding strategy** that improves [chain-of-thought (CoT)](src-cot-2022.md) prompting. Standard CoT prompting greedily decodes a *single* chain of thought and reads off its answer. Self-consistency instead **samples a diverse set of reasoning paths** from the same model (using ordinary temperature / top-k / nucleus sampling) and then **marginalizes over them by taking a majority vote** on the final answer — "sample-and-marginalize". The intuition: a hard problem usually admits several different correct ways of reasoning to the *same* answer, so if many sampled reasoning paths agree, that answer is more likely right. It is **entirely unsupervised**: no extra training, no fine-tuning, no verifier or re-ranker, no additional human annotation — it acts like a "self-ensemble" on top of one off-the-shelf model. Across four large language models (UL2-20B, LaMDA-137B, GPT-3-175B, PaLM-540B) it improves every arithmetic and commonsense benchmark, often by a large margin — the abstract's headline gains over CoT prompting are **GSM8K +17.9%, SVAMP +11.0%, AQuA +12.2%, StrategyQA +6.4%, ARC-challenge +3.9%** (absolute gains, i.e. percentage points of accuracy) — setting what was then a new state of the art on several tasks. As a bonus, the *degree* of agreement among paths (the "consistency") correlates with accuracy (shown on GSM8K), which suggests a way to estimate the model's uncertainty. The price is more computation: the main results sample 40 answers per question.

## 🎓 For the newcomer

- **Intuition** — When you ask a large language model a hard reasoning question with [chain-of-thought](src-cot-2022.md) prompting, it writes out one step-by-step solution and gives one answer. But it picks that single solution *greedily* (most-probable next word at each step), and a single greedy path can go down one wrong alley and commit to a wrong answer. Self-consistency's fix is almost embarrassingly simple: don't take just one solution — **ask the model the same question many times with randomness turned on**, so it produces *many different* step-by-step solutions, and then **let the answers vote**. Take whichever final answer shows up most often. The bet behind it is that there are usually many valid routes to the right answer (and they tend to land on the same number), whereas wrong routes tend to make different mistakes and scatter to different wrong answers — so the right answer wins the vote. You change *nothing* about the model or the prompt; you only change how you read off the answer (the "decoding"). That is why it can be used on an off-the-shelf model with no training (the paper tried four models).
- **Prerequisites** — [chain-of-thought prompting](src-cot-2022.md) (the method this sits on top of); [language model](../concepts/language-model.md) (a model that predicts the next token); [prompting](../concepts/prompting.md), [in-context learning](../concepts/in-context-learning.md) and [few-shot learning](../concepts/few-shot.md) (steering a frozen model purely through its input, **no weight updates**); the idea of **decoding / sampling** — *greedy decoding* always takes the single most probable next token, whereas *temperature / top-k / nucleus sampling* deliberately inject randomness to draw varied outputs; and the contrast with [fine-tuning](../concepts/fine-tuning.md) (self-consistency, like CoT, uses **none**).
- **Analogy** *(analogies — they illuminate, they are not identities)* —
  - **Self-consistency ↔ triangulation in epidemiology.** In epidemiology you trust a causal conclusion more when **several different approaches with different assumptions converge on the same answer** — a Mendelian randomization estimate, an RCT, and a confounder-adjusted cohort all pointing the same way (Lawlor's triangulation). Agreement across routes whose errors are *different* is itself evidence. Self-consistency makes a similar move inside one model: many distinct reasoning paths that converge on the same answer make that answer more credible, and the paper literally invokes "the human experience that if multiple different ways of thinking lead to the same answer, one has greater confidence that the final answer is correct." *(Disanalogy to flag: triangulation's power comes from designs chosen to have **uncorrelated** biases; self-consistency samples all its paths from **one** model, so they share that model's systematic blind spots — convergence here cannot rule out a shared, correlated error the way genuinely independent methods can. It reduces the *variance* of a single noisy sample, not the model's *bias*. Against greedy decoding, which has no randomness, the paper names another gain: sampling several paths avoids its "repetitiveness and local-optimality".)*
  - **Majority vote over paths ↔ bagging / a "self-ensemble".** Averaging many noisy estimators built from one source (bootstrap aggregating) cuts variance without needing several different models. The paper frames self-consistency exactly as a **"self-ensemble" on top of a single language model**, contrasting it with a true model-ensemble (training several different models and pooling them). *(Analogy only: bagging resamples data; self-consistency resamples the model's own stochastic decoding.)*
  - **"Marginalize out the reasoning path" ↔ integrating over a nuisance/latent variable.** The reasoning path is treated as a latent variable you don't ultimately care about; you sum over it to get the marginal vote for each candidate answer (just as you might integrate over imputations in multiple imputation, or over a nuisance parameter, to get the quantity you actually want). Here that integral reduces to a plain **majority vote**.
- **Why it mattered** — *Within this paper:* it showed that a big chunk of an LLM's latent reasoning ability is left on the table by greedy decoding, and can be recovered with no additional human annotation, no fine-tuning and no auxiliary verifier model (the prior way to get such gains, e.g. Cobbe et al., 2021), at the price of more computation, by sampling several solutions and voting. *External context, not claimed in this 2022/2023 paper:* "sample many reasoning chains and aggregate" became a foundational primitive of the LLM **reasoning/agent** era — the ancestor of majority-vote / self-consistency decoding in later reasoning systems, and one of the works from which the search-over-thoughts methods [Tree of Thoughts](src-tot-2023.md) and [LATS](src-lats-2023.md) grew. It is the immediate follow-up to [CoT](src-cot-2022.md), and the last version of that paper already cites it as "follow-up work".

## Background
By 2022, language models had shown "remarkable success across a range of NLP tasks," but their **reasoning** ability was "often seen as a limitation, which cannot be overcome solely by increasing model scale" (Rae et al., 2021; BIG-bench collaboration, 2021). [Chain-of-thought prompting](src-cot-2022.md) (Wei et al., 2022) had just shown that prompting a model to "generate a series of short sentences that mimic the reasoning process a person might employ" significantly improves multi-step reasoning. CoT prompting, however, reads off the answer by **greedy decoding** — a single, deterministic path, built by taking the most probable next token at each step (which need not give the most probable path as a whole).

The paper's starting observation is that **a complex reasoning problem typically has many valid routes to its correct answer** (Stanovich & West, 2000): "The more that deliberate thinking and analysis is required for a problem (Evans, 2010), the greater the diversity of reasoning paths that can recover the answer." Greedy decoding throws this away. Prior attempts to improve generation quality leaned on extra machinery — training a **verifier** to re-rank candidate solutions (Cobbe et al., 2021) or collecting human annotations to train a **re-ranker** (Thoppilan et al., 2022) — all of which "require either training an additional re-ranker or collecting additional human annotation." Self-consistency asks whether the model's *own* diverse samples, aggregated by agreement, can deliver the benefit with none of that overhead.

## Method
Self-consistency introduces **no architecture and no training**; it changes only how the answer is decoded from a CoT-prompted model. It has three steps (Figure 1):

1. **Prompt** a language model with a set of manually written [chain-of-thought](src-cot-2022.md) exemplars (the same few-shot prompts as Wei et al., 2022; for AQuA and ARC the authors wrote the reasoning in the exemplars themselves, Appendix A.3).
2. **Sample** — instead of greedily decoding a single path, sample from the model's decoder to generate a **diverse set of candidate reasoning paths**. Self-consistency "is compatible with most existing sampling algorithms", including temperature, top-k and nucleus sampling.
3. **Marginalize** — aggregate the answers by marginalizing out the sampled reasoning paths and **choosing the most consistent answer** (a majority vote over final answers).

**Formal statement.** Let the generated answers $`a_i`$ come from a fixed answer set, $`a_i \in \mathcal{A}`$, with $`i = 1, \dots, m`$ indexing the $`m`$ candidate outputs sampled from the decoder. Self-consistency introduces a **latent variable** $`r_i`$ — a sequence of tokens representing the **reasoning path** in the $`i`$-th output — and couples the generation of $`(r_i, a_i)`$ (generating $`r_i`$ is optional and used only to reach the answer $`a_i`$). After sampling multiple $`(r_i, a_i)`$, it **marginalizes over $`r_i`$ by taking a majority vote over $`a_i`$**:

```math
\arg\max_{a} \sum_{i=1}^{m} \mathbb{1}(a_i = a)
```

i.e. "the most 'consistent' answer among the final answer set." A task-dependent parser extracts $`a_i`$ — for arithmetic, the first numerical part after the model generates "The answer is "; for commonsense, the full string answer after "The answer is " (most outputs follow the format "{Reasoning paths}. The answer is X.").

**Weighted variants (and why majority vote suffices).** One can also *weight* each $`(r_i, a_i)`$ by $`P(r_i, a_i \mid \text{prompt}, \text{question})`$, taken either unnormalized or **length-normalized** (Equation 1, i.e. the exponential of the mean per-token log-probability, following Brown et al., 2020):

```math
P(r_i, a_i \mid \text{prompt}, \text{question}) = \exp\!\left( \tfrac{1}{K} \sum_{k=1}^{K} \log P(t_k \mid \text{prompt}, \text{question}, t_1, \dots, t_{k-1}) \right) \qquad (1)
```

where $`K`$ is the number of tokens in $`(r_i, a_i)`$. The paper finds (Table 1) that the plain **"unweighted sum" (majority vote) yields very similar accuracy to the "normalized weighted sum"** — because the model assigns each generation a similar normalized probability (it "regards those generations as 'similarly likely'", which also means, the paper adds, that the model is **not well calibrated** "and thus cannot distinguish well between correct solutions and wrong solutions"; page's own remark: an epidemiologist would call the second half poor discrimination). The *un*normalized weighted sum and the "weighted average" variant (the weighted sum divided by the number of paths that gave that answer) both do worse. So self-consistency uses the simple majority vote.

**What it is not.** Self-consistency is "entirely unsupervised, works off-the-shelf with pre-trained language models, requires no additional human annotation, and avoids any additional training, auxiliary models or fine-tuning." Unlike a model-ensemble (train several models, pool outputs), it "acts more like a 'self-ensemble' that works on top of a single language model." It "can be applied only to problems where the final answer is from a fixed answer set," though in principle it could extend to open-text generation "if a good metric of consistency can be defined" (e.g. whether two answers agree or contradict).

**Models and settings (§3.1).** Four transformer-based LMs of varying scale: **UL2-20B** (Tay et al., 2022; an open-sourced encoder-decoder model trained on a mixture of denoisers), **GPT-3-175B** (Brown et al., 2020; via the public Codex engines `code-davinci-001` and `code-davinci-002`), **LaMDA-137B** (Thoppilan et al., 2022; dense decoder-only), and **PaLM-540B** (Chowdhery et al., 2022; dense decoder-only, pre-trained on 780 billion tokens). The experiments are **few-shot, with no training or fine-tuning** (one additional study in §3.5 uses zero-shot CoT), using the same exemplars as CoT (8 manually written exemplars for arithmetic; 4–7 per commonsense task; in the main experiments the exceptions are AQuA and ARC, for which Appendix A.3 gives 4 exemplars each with reasoning written for this paper). Evaluation uses the test split where labels are available, the dev split for CommonsenseQA, and the question-only set from BIG-bench for StrategyQA. LaMDA-137B and PaLM-540B were not publicly available. **Sampling:** UL2-20B and LaMDA-137B use temperature $`T = 0.5`$ truncated at top-$`k`$ ($`k = 40`$); PaLM-540B uses $`T = 0.7`$, $`k = 40`$; GPT-3 uses $`T = 0.7`$ with no top-$`k`$ truncation. Main results sample **40 outputs per run** and are **averaged over 10 runs**.

## Results
*All values below are transcribed verbatim from the source (v4, the in-hand ICLR-2023 version); accuracy in %. Deltas in parentheses are the paper's own (self-consistency minus CoT-prompting), i.e. absolute differences in percentage points; the ± values of Table 1 (at most 0.5) are left out. The baseline throughout is chain-of-thought prompting with greedy decoding (Wei et al., 2022), "CoT-prompting".*

**Abstract headline gains** (self-consistency over CoT prompting): **GSM8K +17.9%, SVAMP +11.0%, AQuA +12.2%, StrategyQA +6.4%, ARC-challenge +3.9%.** (All five are found in the rows of **GPT-3 `code-davinci-002`** in Tables 2–3; GSM8K +17.9 holds for **PaLM-540B** (56.5→74.4) too. On StrategyQA and ARC-challenge the best result is PaLM-540B's: 81.6 (+6.3) and 88.7 (+3.5). Nor are all five headline gains the largest across models: on some tasks a different model improves more, e.g. GPT-3 `code-davinci-001` +14.7 on SVAMP and +10.6 on ARC-challenge, PaLM-540B +12.5 on AQuA. Each gain below is paired with its specific model.)

### Aggregation strategies (Table 1, PaLM-540B)
Majority vote ≈ normalized weighted sum; both beat greedy decoding (by a large margin on GSM8K/AQuA, a small one on CSQA/ARC-c) and far exceed the unnormalized/average variants.

| Aggregation on PaLM-540B | GSM8K | MultiArith | AQuA | SVAMP | CSQA | ARC-c |
|---|---|---|---|---|---|---|
| Greedy decode | 56.5 | 94.7 | 35.8 | 79.0 | 79.0 | 85.2 |
| Weighted avg (unnormalized) | 56.3 | 90.5 | 35.8 | 73.0 | 74.8 | 82.3 |
| Weighted avg (normalized) | 22.1 | 59.7 | 15.7 | 40.5 | 52.1 | 51.7 |
| Weighted sum (unnormalized) | 59.9 | 92.2 | 38.2 | 76.2 | 76.2 | 83.5 |
| Weighted sum (normalized) | 74.1 | 99.3 | 48.0 | 86.8 | 80.7 | 88.7 |
| **Unweighted sum (majority vote)** | **74.4** | **99.3** | **48.3** | **86.6** | **80.7** | **88.7** |

### Arithmetic reasoning (Table 2)
Self-consistency improves all four models, and the paper reports that the **gains grow with scale** (+3–6% for UL2-20B but +9–23% for LaMDA-137B and GPT-3); larger models that already score high on most tasks still gain +12–18% on tasks like AQuA and GSM8K and +7–11% on SVAMP and ASDiv. Previous SoTA: AddSub 94.9ᵃ, MultiArith 60.5ᵃ, ASDiv 75.3ᵇ, AQuA 37.9ᶜ, SVAMP 57.4ᵈ, GSM8K 35ᵉ/55ᵍ (ᵃ Roy & Roth 2015; ᵇ Lan et al. 2021; ᶜ Amini et al. 2019; ᵈ Pi et al. 2022; ᵉ GPT-3 175B fine-tuned with 7.5k examples, Cobbe et al. 2021; ᵍ GPT-3 175B fine-tuned + a 175B verifier, Cobbe et al. 2021).

| Model | Method | AddSub | MultiArith | ASDiv | AQuA | SVAMP | GSM8K |
|---|---|---|---|---|---|---|---|
| **UL2-20B** | CoT-prompting | 18.2 | 10.7 | 16.9 | 23.6 | 12.6 | 4.1 |
| | Self-consistency | 24.8 (+6.6) | 15.0 (+4.3) | 21.5 (+4.6) | 26.9 (+3.3) | 19.4 (+6.8) | 7.3 (+3.2) |
| **LaMDA-137B** | CoT-prompting | 52.9 | 51.8 | 49.0 | 17.7 | 38.9 | 17.1 |
| | Self-consistency | 63.5 (+10.6) | 75.7 (+23.9) | 58.2 (+9.2) | 26.8 (+9.1) | 53.3 (+14.4) | 27.7 (+10.6) |
| **PaLM-540B** | CoT-prompting | 91.9 | 94.7 | 74.0 | 35.8 | 79.0 | 56.5 |
| | Self-consistency | 93.7 (+1.8) | 99.3 (+4.6) | 81.9 (+7.9) | 48.3 (+12.5) | 86.6 (+7.6) | 74.4 (+17.9) |
| **GPT-3 `code-davinci-001`** | CoT-prompting | 57.2 | 59.5 | 52.7 | 18.9 | 39.8 | 14.6 |
| | Self-consistency | 67.8 (+10.6) | 82.7 (+23.2) | 61.9 (+9.2) | 25.6 (+6.7) | 54.5 (+14.7) | 23.4 (+8.8) |
| **GPT-3 `code-davinci-002`** | CoT-prompting | 89.4 | 96.2 | 80.1 | 39.8 | 75.8 | 60.1 |
| | Self-consistency | 91.6 (+2.2) | 100.0 (+3.8) | 87.8 (+7.6) | 52.0 (+12.2) | 86.8 (+11.0) | 78.0 (+17.9) |

(The std. dev. of self-consistency is ≤ 0.5 for all tasks, so it is omitted from Tables 2–3; see Figures 2, 7, 8 for std. dev. over varying numbers of paths.)

### Commonsense & symbolic reasoning (Table 3)
State of the art at publication on **5 of 6 tasks**, all but CSQA (for the two symbolic tasks the paper lists no earlier value). Symbolic tasks use the **out-of-distribution (OOD)** setting (prompt has 2-letter/2-flip examples, test has 4). Previous SoTA: CSQA 91.2ᵃ, StrategyQA 73.9ᵇ, ARC-e 86.4ᶜ, ARC-c 75.0ᶜ (ᵃ DeBERTaV3-large + KEAR, Xu et al. 2021b; ᵇ Chowdhery et al. 2022; ᶜ UnifiedQA-FT, Khashabi et al. 2020).

| Model | Method | CSQA | StrategyQA | ARC-e | ARC-c | Letter (4) | Coinflip (4) |
|---|---|---|---|---|---|---|---|
| **UL2-20B** | CoT-prompting | 51.4 | 53.3 | 61.6 | 42.9 | 0.0 | 50.4 |
| | Self-consistency | 55.7 (+4.3) | 54.9 (+1.6) | 69.8 (+8.2) | 49.5 (+6.8) | 0.0 (+0.0) | 50.5 (+0.1) |
| **LaMDA-137B** | CoT-prompting | 57.9 | 65.4 | 75.3 | 55.1 | 8.2 | 72.4 |
| | Self-consistency | 63.1 (+5.2) | 67.8 (+2.4) | 79.3 (+4.0) | 59.8 (+4.7) | 8.2 (+0.0) | 73.5 (+1.1) |
| **PaLM-540B** | CoT-prompting | 79.0 | 75.3 | 95.3 | 85.2 | 65.8 | 88.2 |
| | Self-consistency | 80.7 (+1.7) | 81.6 (+6.3) | 96.4 (+1.1) | 88.7 (+3.5) | 70.8 (+5.0) | 91.2 (+3.0) |
| **GPT-3 `code-davinci-001`** | CoT-prompting | 46.6 | 56.7 | 63.1 | 43.1 | 7.8 | 71.4 |
| | Self-consistency | 54.9 (+8.3) | 61.7 (+5.0) | 72.1 (+9.0) | 53.7 (+10.6) | 10.0 (+2.2) | 75.9 (+4.5) |
| **GPT-3 `code-davinci-002`** | CoT-prompting | 79.0 | 73.4 | 94.0 | 83.6 | 70.4 | 99.0 |
| | Self-consistency | 81.5 (+2.5) | 79.8 (+6.4) | 96.0 (+2.0) | 87.5 (+3.9) | 73.4 (+3.0) | 99.5 (+0.5) |

**Number of sampled paths (Figure 2).** Accuracy rises with the number of sampled reasoning paths (plotted for 1, 5, 10, 20, 40); "sampling a higher number (e.g., 40) of reasoning paths leads to a consistently better performance," though "in most cases the performance saturates quickly"; the authors suggest a small number of paths (e.g. 5 or 10) as a starting point to realize most of the gains at less cost (§5). With a single sampled path accuracy lies below greedy decoding.

### Self-consistency helps even when CoT *hurts* (Table 5, PaLM-540B)
Ye & Durrett (2022) showed CoT can sometimes hurt vs standard prompting. Here it does so on ANLI R1, e-SNLI and RTE; self-consistency exceeds standard prompting on these and on the other NLP tasks tested (ANLI R2/R3, and BoolQ and HotpotQA EM/F1, both closed-book).

| Method (PaLM-540B) | ANLI R1/R2/R3 | e-SNLI | RTE | BoolQ | HotpotQA (EM/F1) |
|---|---|---|---|---|---|
| Standard-prompting (no rationale) | 69.1 / 55.8 / 55.8 | 85.8 | 84.8 | 71.3 | 27.1 / 36.8 |
| CoT-prompting (Wei et al., 2022) | 68.8 / 58.9 / 60.6 | 81.0 | 79.1 | 74.2 | 28.9 / 39.8 |
| Self-consistency | 78.5 / 64.5 / 63.4 | 88.4 | 86.3 | 78.4 | 33.8 / 44.6 |

### Versus other decoding/ensembling approaches
- **Sample-and-rank (Figure 3, GPT-3 `code-davinci-001`):** sampling the same number of sequences and taking the **top-ranked by log-probability** improves accuracy as more sequences are sampled, but "the gain is much smaller compared to self-consistency."
- **Beam search (Table 6, UL2-20B):** self-consistency-with-sampling beats beam-search decoding and beats self-consistency-using-beam-search (in Table 6 from 5 paths on for AQuA and from 10 on for MultiArith), because beam search yields **lower diversity** (e.g. AQuA at 40 paths: beam-search top-beam 10.2, self-consistency-using-beam-search 24.2±0.5, self-consistency-using-sampling **26.9±0.5**). Diversity of the reasoning paths is the key.
- **Ensembles (Table 7, LaMDA-137B):** prompt-order-permutation and multi-prompt ensembles give "a much smaller gain." On GSM8K: CoT 17.1; ensemble (3 prompt sets) 18.6±0.5; ensemble (40 prompt permutations) 19.2±0.1; **self-consistency (40 paths) 27.7±0.2.**

### Additional studies (§3.5) & uncertainty
- **Robust to sampling strategy/parameters** (Figures 4-left, 6; PaLM-540B and LaMDA-137B) and **across model scales** (Figure 4-right, LaMDA models; all of this on GSM8K; gains are relatively lower for smaller models because some abilities, e.g. arithmetic, "only emerge when the model reaches a sufficient scale").
- **Robust to imperfect prompts** (Table 8, LaMDA-137B, GSM8K): swapping all reasoning-step numbers for random ones (keeping the final answer) drops greedy from 17.1 → 14.9, but +self-consistency recovers to 23.4.
- **Also helps when the reasoning paths are equations, but much less** (GSM8K, LaMDA-137B: 5.0 → 6.5 in Table 8, against 17.1 → 27.7 with natural-language paths in Table 2); the authors put the smaller gain down to equations being much shorter, which leaves less room for diversity. **It also works for zero-shot CoT** (Kojima et al., 2022): on GSM8K, PaLM-540B zero-shot CoT 43.0 → +self-consistency 69.2 (**+26.2%**).
- **Consistency as a confidence signal (Figure 5):** the "consistency" (% of decodes agreeing with the final aggregated answer) is "highly correlated with accuracy" on GSM8K, the only data set for which this is shown. The authors take this to suggest that consistency can give an uncertainty estimate, low consistency standing for low confidence — self-consistency "confers some ability for the model to 'know when it doesn't know'."

### Appendix highlights (faithfully ingested)
- **Robust to different prompt sets (Table 9, GSM8K PaLM-540B):** prompt set 1 (main text) CoT 56.5 → SC 74.4 (+17.9); set 2 CoT 54.6 → SC 72.1 (+17.5); set 3 CoT 54.0 → SC 70.4 (+16.4).
- **Model-ensembles are much worse (Table 10, GSM8K):** single PaLM-540B greedy/self-consistency = 56.5 / 74.4; ensembles by greedy-decoding + majority vote across models = LaMDA-137B + PaLM-540B 36.9±0.5; PaLM-540B + GPT-3(`code-davinci-001`,175B) 36.6±0.4; LaMDA-137B + GPT-3(`code-davinci-001`,175B) 16.0±0.8; LaMDA-137B + PaLM-540B + GPT-3(`code-davinci-001`,175B) 33.3±0.7 — "lower-capacity models drag down the performance of higher-capacity models." *(Transcribed from the visual table; the only model-ensemble lacking PaLM-540B scores lowest, 16.0.)*
- **Combinable with other ensembling (Table 11, GSM8K PaLM-540B):** different prompt sets ×40 = 58.9; prompt-permutation ×40 = 59.6; self-consistency ×40 = 74.4; self-consistency + different prompt sets = 75.4; self-consistency + prompt-permutation = 73.8.
- **Resources (A.2):** prompting-only inference — UL2 on TPU v3 (4 chips/8 cores); LaMDA-137B on TPU v3 (64 chips/128 cores); PaLM-540B on TPU v4 (192 chips/384 cores); GPT-3 via public API (128 max tokens, no frequency/presence penalty); most jobs 1–4 h per task (UL2/LaMDA) or about 2–12 h (PaLM), some tasks longer, but no more than 2 days each.

## Figures
*Figures pending backfill.* The paper's eight figures are: **Figure 1** — the method illustration (three steps: CoT-prompt → sample diverse paths → marginalize/majority-vote; the worked "Janet's ducks lay 16 eggs" example, no test results); **Figures 2, 7, 8** — accuracy vs number of sampled paths on LaMDA-137B / PaLM-540B (the 40-path endpoints are the values of Tables 2–3); **Figure 6** — the same for several sampling settings on LaMDA-137B; **Figure 3** — self-consistency vs sample-and-rank; **Figure 4** — (left) robustness to sampling strategy, (right) accuracy across model scales; **Figure 5** — the consistency-vs-accuracy correlation (the uncertainty-estimate result). Some results are given by the paper only as plots, without printed values, and are not transcribed here: accuracy at fewer than 40 paths (Figures 2, 7 and 8), other sampling settings (Figures 4 left and 6), smaller LaMDA models (Figure 4 right), sample-and-rank (Figure 3) and the scatter of Figure 5.

## Key innovation
**Self-consistency**: a "sample-and-marginalize" decoding strategy that replaces chain-of-thought's single greedy reasoning path with **many sampled reasoning paths aggregated by majority vote** over the final answer. Its conceptual contributions are: (1) reframing CoT decoding around the insight that a fixed-answer reasoning problem admits **many diverse correct routes**, so **agreement among sampled paths is signal**; (2) achieving large gains over CoT prompting (e.g. GSM8K +17.9%), often setting a new state of the art at publication, **with no training, no fine-tuning, no verifier or re-ranker, and no extra human annotation** — a pure inference-time "self-ensemble" over one off-the-shelf model, simpler than approaches that train a verifier or a re-ranker, and more accurate than the sample-and-rank, beam-search, prompt-ensemble and model-ensemble baselines; and (3) evidence, on GSM8K, that the *degree* of consistency can serve as an **uncertainty estimate**.

## Lineage

**Grew out of**

- Stanovich and West, 2000, Individual differences in reasoning: implications for the rationality debate? (`stanovich2000individual`; idea; no page here). For: Self-consistency: a decoding strategy that samples several reasoning paths and takes the most consistent answer. Kept: the intuition that a complex reasoning task usually admits several reasoning paths that reach the correct answer. Changed: turned into a decoding method for language models: many reasoning paths are sampled from one model, and the final answer on which most of them agree is taken. “Self-consistency leverages the intuition that complex reasoning tasks typically admit multiple reasoning paths that reach a correct answer (Stanovich & West, 2000).” (PDF p. 1)
- [Chain-of-thought prompting](src-cot-2022.md) (`wei2022chain`; method). For: self-consistency. Kept: prompting with worked examples so that the model writes a reasoning path before the answer. Changed: the single greedy answer is replaced by sampling many reasoning paths and taking the most frequent final answer. “In this paper, we introduce a novel decoding strategy called self-consistency to replace the greedy decoding strategy used in chain-of-thought prompting (Wei et al., 2022), that further improves language models’ reasoning performance by a signiﬁcant margin.” (PDF p. 1)

**Line of research**

- Taking samples from the decoder instead of always the most probable next token is credited to a group of known sampling methods (Ackley 1985, Ficler 2017, Fan 2018, Holtzman 2018 and 2020, Radford 2019), any of which can be used.

**Source not named**

- Majority vote over the sampled answers: no source; the paper likens it to the human experience that an answer reached in several ways deserves more confidence, and the method as a whole to a "self-ensemble".

**Led to**

- [Tree of Thoughts](src-tot-2023.md) (idea)
- [LATS](src-lats-2023.md) (method)
- [On-premise medical AI agents](src-onpremise-medical-agents-2026.md) (idea)

## Connections

- [src-cot-2022](src-cot-2022.md) (builds-on) Chain-of-thought prompting: Self-consistency keeps the worked examples that prompt the model to explain its reasoning. It replaces generation of a single reasoning path with sampling several paths and choosing the most frequent final answer.
- [src-gpt-2-2019](src-gpt-2-2019.md) (uses) GPT-2: To draw varied reasoning paths from a language model, the paper follows settings for random sampling similar to those suggested in the GPT-2 paper and in one other work.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: The paper tries self-consistency on GPT-3 using the public Codex engines code-davinci-001 and code-davinci-002.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: All the language models on which the authors try self-consistency are based on the Transformer. The method works on such finished models as they are, without training them further.
- [src-bert-2018](src-bert-2018.md) (compares-with) BERT: The paper compares self-consistency with a previous best result from a system that used DeBERTaV3-large, a later BERT variant.
- [fine-tuning](../concepts/fine-tuning.md) (contrasts-with) Fine-tuning: Fine-tuning updates a model through further training. Self-consistency aims to improve answers while keeping the pretrained model as it is.
- [language-model](../concepts/language-model.md) (applies) Language model: Self-consistency samples several lines of reasoning from a single trained language model and returns the final answer that appears most often.
- [llm-reasoning](../concepts/llm-reasoning.md) (applies) Reasoning in large language models: The paper offers a way to improve step-by-step reasoning in language models without training them further: the model works through a problem along several different paths, and the answer on which the paths agree most is taken.
- [prompting](../concepts/prompting.md) (applies) Prompting: Self-consistency starts from a prompt that makes the model write out its reasoning. The prompt stays as it is; what changes is how answers are drawn from the model and combined.
- [few-shot](../concepts/few-shot.md) (related) Few-shot learning: In the few-shot tests, self-consistency and the chain-of-thought baseline use the same worked examples. The paper also reports that self-consistency works with prompts that ask for reasoning without giving examples.
- [in-context-learning](../concepts/in-context-learning.md) (related) In-context learning: The models are used as they are, with a few worked examples in the prompt and no training. The paper also shows that self-consistency helps on common language tasks where adding reasoning to such examples had hurt performance.
- [llm-agent-lineage](../lineages/llm-agent-lineage.md) (treated-in) Lineage of language-model agents: Shows the descent of this work among related ones.
- [src-lats-2023](src-lats-2023.md) (led-to) LATS: A later paper whose core contribution grew out of this one.
- [src-onpremise-medical-agents-2026](src-onpremise-medical-agents-2026.md) (led-to) On-premise medical AI agents: A later paper whose core contribution grew out of this one.
- [src-tot-2023](src-tot-2023.md) (led-to) Tree of Thoughts: A later paper whose core contribution grew out of this one.
- [src-deepseek-r1-2025](src-deepseek-r1-2025.md) (later-work) DeepSeek-R1: A later paper that takes something from this work into its own.
- [src-engram-r-2025](src-engram-r-2025.md) (later-work) ENGRAM-R: A later paper that sets itself beside this work.
- [src-gpt-4v-2023](src-gpt-4v-2023.md) (later-work) GPT-4V: A later paper that takes something from this work into its own.
- [src-lets-verify-step-by-step-2023](src-lets-verify-step-by-step-2023.md) (later-work) Let's Verify Step by Step: A later paper that sets itself beside this work.
- [src-llama-2023](src-llama-2023.md) (later-work) LLaMA: A later paper that takes something from this work into its own.
- [src-llm-social-science-2026](src-llm-social-science-2026.md) (later-work) LLMs predicting social science experiments: A later paper that mentions this work.
- [src-personal-health-agent-2026](src-personal-health-agent-2026.md) (later-work) Personal health agent: A later paper that mentions this work.
- [src-plan-and-solve-2023](src-plan-and-solve-2023.md) (later-work) Plan-and-Solve Prompting: A later paper that takes something from this work into its own.
- [src-rap-2023](src-rap-2023.md) (later-work) RAP: A later paper that sets itself beside this work.
- [src-react-2022](src-react-2022.md) (later-work) ReAct: A later paper that takes something from this work into its own.

## Common confusions
- **`architecture_family: other`, `paradigm: other`, and `category: agent` — disclosed judgments (this page's classification calls).** Self-consistency introduces **no architecture** of its own and does **no training** — it is an inference-time *decoding strategy* over existing models. This page therefore files it **`architecture_family: other`** and **`paradigm: other`**, following [CoT](src-cot-2022.md), which is itself **`architecture_family: other`** + **`paradigm: other`** as an inference-time prompting method whose contribution is a *procedure*, not a network or a training regime. ([PPO](src-ppo-2017.md) is only a *partial* precedent: it is likewise **`architecture_family: other`**, but its **`paradigm`** is **`reinforcement-learning`** — PPO *is* a training regime — so it supports the architecture-family half here, not the paradigm half.) The considered alternative was **`architecture_family: transformer`**, since all four evaluated models (UL2, GPT-3, LaMDA, PaLM) are transformer LMs. **`category: agent`** (rather than `nlp`) is the class in which this wiki files papers on how language models reason, its parent [CoT](src-cot-2022.md) among them; it is not a claim that self-consistency is itself an agent. These judgments are recorded here rather than asserted silently.
- **Self-consistency vs chain-of-thought.** [CoT](src-cot-2022.md) is a **prompting** method (what you put in the exemplars); self-consistency is a **decoding** method (how you read the answer out). Self-consistency sits *on top of* CoT — it samples and votes over CoT outputs. They are complementary, not alternatives.
- **"Consistency" here means agreement of final answers across samples.** It does not mean that a chain is free of contradictions, or that the model's statements agree with each other. The paper itself speaks of "a slightly different notion of 'consistency'" from that of earlier work (§4).
- **"GPT-3" here means two Codex engines.** The GPT-3 rows come from `code-davinci-001` and `code-davinci-002`; do not set them beside the "GPT-3" numbers of another page without checking which model is meant there.
- **Self-consistency vs sample-and-rank.** Sample-and-rank also samples many sequences, but keeps the **single top-ranked one by log-probability**. Self-consistency ignores per-sequence likelihood and takes a **majority vote over final answers** — and does substantially better (Figure 3). (The paper separately notes the model's normalized likelihoods are poorly calibrated — see the aggregation result in Table 1.)
- **Self-consistency vs a model-ensemble.** A true ensemble trains/runs **several different models** and pools them. Self-consistency is a **"self-ensemble"**: many stochastic samples from **one** model. Model-ensembles here do *much worse* (Table 10) because weak models drag down strong ones.
- **Self-consistency vs beam search.** Both produce multiple candidates, but beam search optimizes for high-probability sequences and yields **low diversity**; self-consistency wants **diverse** paths, so sampling beats beam search (Table 6).
- **"Marginalize" is just a majority vote here.** Despite the latent-variable framing ($`\arg\max_a \sum_i \mathbb{1}(a_i=a)`$), the operative computation is to count which final answer appears most often. The length-normalized *weighted* vote (Eq. 1) gives very similar accuracy (Table 1), so the simple count is used.
- **The headline +X% gains come from one model's rows, and most are not the per-task maxima.** The abstract's GSM8K +17.9% / SVAMP +11.0% / AQuA +12.2% / StrategyQA +6.4% / ARC-challenge +3.9% are all found in the rows of GPT-3 `code-davinci-002` (GSM8K +17.9% also holds for PaLM-540B) — **not** the largest gain on each task, nor always the best result (PaLM-540B scores highest on StrategyQA and ARC-challenge). On several tasks a *different* configuration improves more: GPT-3 `code-davinci-001` gains **+14.7** on SVAMP and **+10.6** on ARC-challenge, and PaLM-540B **+12.5** on AQuA (only GSM8K +17.9 and StrategyQA +6.4 are themselves the per-task maxima). On GSM8K the smaller models gain less (UL2-20B +3.2, LaMDA-137B +10.6, PaLM-540B +17.9; GPT-3 `code-davinci-001`, 175B, gains only +8.8), but this is not a rule for every task: on ARC-challenge UL2-20B gains +6.8 and PaLM-540B +3.5, and on SVAMP LaMDA-137B gains +14.4 and PaLM-540B +7.6. A few cells gain ≈0 (Letter (4) on UL2/LaMDA, +0.0).
- **Needs a fixed answer set.** Self-consistency aggregates by counting identical final answers, so it applies to tasks with a discrete final answer (a number, a label, a multiple-choice letter). Extending it to open-ended generation would require a separate "consistency" metric (noted as future possibility, not done here).
- **Citation year (2023) vs slug year (2022).** This page's `citation_key`/`year` use the **ICLR 2023** venue year (the in-hand PDF is the ICLR-2023 camera-ready, v4); the filename slug `src-self-consistency-2022` keeps the **arXiv-v1 preprint year (March 2022)**, following the vault's preprint-vs-venue divergence convention (cf. [ResNet](src-resnet-2015.md) 2015/2016, [MoCo](src-moco-2019.md) 2019/2020). The last version of the CoT paper cites this work as follow-up work ("Wang et al., 2022a").

## Glossary terms
- **Self-consistency** — a decoding strategy: sample a diverse set of reasoning paths from a CoT-prompted model, then take the **majority-vote** final answer ("sample-and-marginalize").
- **Sample-and-marginalize** — the paper's name for the procedure: sample $`m`$ reasoning-path/answer pairs $`(r_i, a_i)`$, then marginalize out the path $`r_i`$ by voting over the answer $`a_i`$.
- **Reasoning path ($`r_i`$)** — the latent sequence of intermediate tokens (the chain of thought) in the $`i`$-th sampled output, used only to reach the final answer $`a_i`$.
- **Majority vote / marginalization** — $`\arg\max_a \sum_{i=1}^m \mathbb{1}(a_i = a)`$; pick the most frequent final answer across samples.
- **Greedy decoding** — deterministically take the most probable next token at each step (one path); the CoT baseline self-consistency replaces.
- **Temperature / top-k / nucleus sampling** — randomized decoding schemes (temperature $`T`$ flattens/sharpens the next-token distribution; top-k restricts to the $`k`$ most probable tokens; nucleus/top-p to the smallest set summing to probability $`p`$) used to generate diverse paths.
- **Sample-and-rank** — sample many sequences, keep the one with highest (log-)probability; a weaker baseline than self-consistency.
- **Self-ensemble** — aggregating many stochastic samples from a *single* model (contrast: a model-ensemble of several different models).
- **Length-normalized probability (Eq. 1)** — the length-normalized sequence probability of $`(r_i, a_i)`$ (the *exponential* of its mean per-token log-probability), used in the (optional) weighted vote; majority vote gives very similar accuracy.
- **Consistency (as confidence)** — the fraction of sampled decodes that agree with the final aggregated answer; it correlates with accuracy (shown on GSM8K), which suggests its use as an uncertainty estimate.
- **Out-of-distribution (OOD) symbolic setting** — prompt exemplars have 2-letter/2-flip cases, test cases have 4 (tests length generalization).

## Quotes
- "We propose a new decoding strategy, self-consistency, to replace the naive greedy decoding used in chain-of-thought prompting. It first samples a diverse set of reasoning paths instead of only taking the greedy one, and then selects the most consistent answer by marginalizing out the sampled reasoning paths." (Abstract)
- "Self-consistency leverages the intuition that a complex reasoning problem typically admits multiple different ways of thinking leading to its unique correct answer." (Abstract)
- "We hypothesize that correct reasoning processes, even if they are diverse, tend to have greater agreement in their final answer than incorrect processes." (Section 2)
- "Self-consistency is entirely unsupervised, works off-the-shelf with pre-trained language models, requires no additional human annotation, and avoids any additional training, auxiliary models or fine-tuning." (Section 1)
- "It acts more like a 'self-ensemble' that works on top of a single language model." (Section 1)
- "One can use low consistency as an indicator that the model has low confidence; i.e., self-consistency confers some ability for the model to 'know when it doesn't know'." (Section 3.5)
- "One limitation of self-consistency is that it incurs more computation cost. In practice people can try a small number of paths (e.g., 5 or 10) … as in most cases the performance saturates quickly." (Section 5)

## Open Questions
- **Bias vs variance.** Self-consistency reduces the *variance* of a single sampled chain, but every path is drawn from the same model and shares its systematic biases (the triangulation disanalogy). When the model is *consistently* wrong (a shared blind spot), majority vote will confidently return the wrong answer — and the consistency signal would (mis)report high confidence. How often does that happen, and can it be detected without a separate, differently-biased verifier?
- **Compute cost.** Sampling 40 paths means 40 decodes in place of one, so roughly 40× the inference cost (page's own arithmetic). The paper suggests 5 or 10 paths as a starting point to get most of the gain — but how does the accuracy/compute trade-off scale on harder tasks and newer models, and when is a trained verifier cheaper at equal accuracy?
- **Calibration.** The paper finds the normalized probabilities of the paths close to each other, so that weighting changes little, and reads this as poor calibration. Does the consistency-as-confidence signal, shown on GSM8K only, stay reliable across tasks, and can it be calibrated into actual probabilities?
- **Beyond fixed answers.** Extending self-consistency to open-ended generation needs a "consistency" metric between free-text answers (agreement/contradiction). What metric, and does the variance-reduction benefit survive?
- **Faithfulness of the reasoning paths.** The paper itself flags (§5; Ethics Statement) that the model can reach the *correct* final answer through an **incorrect or nonsensical reasoning path** — e.g. its Table-4 StrategyQA example, where the two intermediate population figures are "not exactly correct" yet the final answer is right — and notes that "further work is needed to better ground models' rationale generations." Page's own inference: because self-consistency aggregates only the *final answers*, it neither detects nor penalises an unfaithful rationale; the agreement signal speaks to the answer, not to whether the reasoning that produced it is sound. This matters wherever the reasoning *trace* (not just the answer) must be trusted — including the owner's bias-assessment use-case below.
- **Relevance to the owner's domain (bridge note):** self-consistency *resembles* triangulation, with a majority vote in place of a judgement across designs — and triangulation is a core epidemiological idea. For LLM-assisted research tasks with a discrete output (e.g. "is this study at high risk of bias: yes/no", extracting a numeric effect estimate, classifying a study design), running the model several times and taking the majority answer *may* improve reliability, at several times the cost of a single run, and the agreement rate *may* help to pick out items for human review. This is this page's own suggestion: the paper tested no such task and showed the link between agreement and accuracy on GSM8K only, so both uses would need validation against human judgements first. **But the key caveat is the bias-vs-variance one above**: unlike genuine epidemiological triangulation (designs chosen for *uncorrelated* biases), self-consistency's paths share one model's biases, so high consistency must not be read as validity. A candidate `wiki/concepts/` bridge page: "self-consistency / majority-vote decoding as variance-reduction (and its limits vs true triangulation)."

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-26 — **Ingested** from `raw/papers/src-self-consistency-2022.pdf` → `draft` (category `agent`, architecture `other`, paradigm `other`). The second `agent`-batch (batch 2) page, immediate successor to [CoT](src-cot-2022.md); `year` `2023` (ICLR venue) vs slug `2022` (arXiv-v1 preprint) is a deliberate preprint-vs-venue divergence.
- 2026-06-26 — **`draft → audit-passed`** (Gate 1+2 substantive adversarial + genuine cross-model; audit-id `24cc9019`; report `_meta/audit-reports/2026-06-26-0931-src-self-consistency-2022.md`). Gate 1 = 7 fresh-spawn Opus theme-rounds R1–R7 + V-rounds → 1 Critical / 2 Major / 8 applied + 4 deferred Minor → needs-fix. The **Critical (C1)**: the page mis-cited [PPO](src-ppo-2017.md) as a `paradigm: other` precedent for filing self-consistency `other`/`other`; PPO's paradigm is `reinforcement-learning`, so the cited precedent was corrected to [CoT](src-cot-2022.md) (genuinely `other`/`other`), with PPO retained only as a partial (architecture-family) precedent. The **2 Major**: a "best per-task absolute gains" mislabel of the abstract headline gains (they are the SoTA-achieving-config gains, *not* per-task maxima — GPT-3 `code-davinci-001` +14.7 SVAMP / +10.6 ARC-c and PaLM-540B +12.5 AQuA exceed them); and Tree-of-Thoughts misattributed to "Wang et al." (corrected → Yao et al., 2023). Gate 2 codex(gpt-5.5)/MODEL=GPT-5 returned **CLEAN** on both the initial run (`verified=56 mismatch=0`) and the post-FIX-1 re-run (`verified=120 mismatch=0`); the 3 EXTRACTION-SUSPECT items (the majority-vote equation + Eq. 1 math-glyph loss; the Table-10 `-layout` last-column displacement) were **blind-adjudicated** by a fresh-spawn Opus render-transcriber → **all 3 `resolved-in-favour`** (reconciliation 3 = 3; the page's equations and all 5 Table-10 rows match the visual render exactly; never edited toward the corrupt extract). **FIX-1** applied 11 edits (the Critical + both Major + 8 source-verified Minors, incl. a new "Faithfulness of the reasoning paths" Open Question); 4 completeness-only Minors deferred. A blind post-FIX-1 edit-integrity re-verification returned **all 11 edits faithful + 4 regression checks clean**.
- 2026-06-26 — **`audit-passed → ai-verified`** (Gate 3 teaching/coherence/lineage; gate3-id `edb7d4cc`; report `_meta/audit-reports/2026-06-26-0947-src-self-consistency-2022-gate3.md`). 3 fresh-spawn Opus lenses (teaching-accuracy / links-lineage / cross-page-coherence) all **pass**, 0 Critical / 0 Major; the 6 Gate-3 Minors were all non-blocking and declined (documented) to avoid the Gate-3-overreach trap seen on the CoT sibling. An additional **orthogonal "foolproof" [translated from Chinese] confirmation pass** (3 independent fresh-spawn Opus critics — whole-page faithfulness, independent number/identifier/attribution re-derivation, adversarial teaching attack — each on a different evidence path) returned 0 Critical / 0 Major but caught **2 confirmed-real Minor over-statements the page had authored**: a Table-1 gloss "both far exceed greedy" (true only on GSM8K/AQuA, a small margin on CSQA/ARC-c) and a "population figures are wrong" overstatement of the paper's hedged "not exactly correct"; **FIX-2** repaired both (the gloss now scopes the margin; the hedge now quotes the paper's "not exactly correct"). Five AI-audit fields preserved; `ai-verified` is the autonomous loop's ceiling (`canonical` = an optional later human-review step).

</details>

