---
title: "Training Compute-Optimal Large Language Models (Chinchilla)"
type: source
tags: [NLP, LLM, transformer, scaling-laws, compute-optimal, pretraining, language-model, power-law, data-scaling]
created: 2026-08-02
last_updated: 2026-12-28
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.29.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
sources: [hoffmann2022chinchilla]
citation_key: hoffmann2022chinchilla
arxiv_id: "2203.15556"
year: 2022
category: nlp
architecture_family: transformer
paradigm: self-supervised
task: language-modeling
venue: "arXiv preprint (v1, 29 March 2022)"
key_innovation: "Shows that the prevailing scaling recipe was wrong about what to scale: for a fixed compute budget, model size and the number of training tokens should be scaled in roughly EQUAL proportion (not model size 5.5x against only 1.8x more data per 10x of compute, as Kaplan et al. (2020) had implied) — and demonstrates it by training Chinchilla (70B parameters, 1.4T tokens) at the same compute as Gopher (280B, 300B tokens) and beating it across nearly every evaluation."
lineage: [kaplan2020scaling, rae2021gopher]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)

# Training Compute-Optimal Large Language Models (Chinchilla)

## TL;DR

This paper asks one narrow question and answers it with an unusually large empirical effort: **given a fixed FLOPs budget, how should you trade off model size against the number of training tokens?** The prevailing answer came from Kaplan et al. (2020), whose exponents implied that when compute grows 10×, model size should grow ~5.5× while training data grows only ~1.8×. Many recent large models followed that line — the abstract's framing is that current large models are "significantly undertrained, a consequence of the recent focus on scaling language models whilst keeping the amount of training data constant", and §1/Table 1 observe that most of the large models it lists, from 175B to 530B parameters, had been trained on *approximately 300 billion tokens*.

The authors train **over 400 language models** and attack the question three ways: (1) fix model sizes and vary training tokens, reading the minimum-loss envelope; (2) IsoFLOP profiles — fix the FLOP budget, sweep model size, find the loss valley; (3) fit a parametric loss surface $`\hat{L}(N,D) = E + A/N^{\alpha} + B/D^{\beta}`$ directly. The three methods use different fitting machinery and partly different runs, and they give "comparable predictions" (§3.4): the exponents $`a`$ (on $`N_{opt} \propto C^a`$) and $`b`$ (on $`D_{opt} \propto C^b`$) come out **0.50/0.50, 0.49/0.51, and 0.46/0.54** respectively, against Kaplan et al. (2020)'s **0.73/0.27**. Near-equal scaling, not the lopsided tilt the field had assumed. The third method differs most: it "predicts even smaller models being optimal at larger compute budgets", which the paper traces to the Huber loss giving the low-compute runs less weight, together with the curvature it observes in the frontier.

They then do the thing that makes the paper hard to argue with: they *spend the compute*. Predicting that the Gopher budget's optimum sits "somewhere between 40 and 70 billion parameters", they train **Chinchilla — 70B parameters on 1.4 trillion tokens**, matching Gopher's training FLOPs but with a 4× smaller model on 4× more data. Chinchilla wins broadly: MMLU 5-shot **67.6%** vs Gopher's 60.0% (Table 6 and §4.2.2; note the *abstract* says 67.5% — see *Open Questions*), BIG-bench average 65.1% vs 54.4%, WikiText-103 perplexity 7.16 vs 7.75, and it outperforms Gopher on **all** evaluated subsets of The Pile.

Two qualifications the page keeps attached, because the paper does. First, the **language-modelling** comparisons carry the authors' own caveat that Chinchilla saw 4× more data, so "train/test set leakage may artificially enhance the results" — which is why they place more emphasis on tasks "for which leakage is less of a concern", such as MMLU and BIG-bench. Second, the paper states its own limits plainly: they have only **two** comparable large-scale runs (Chinchilla and Gopher) with no intermediate-scale tests, the power-law form is an *assumption*, they observe "some concavity in $`\log N_{opt}`$ at high compute budgets" suggesting they may still be *overestimating* the optimal size of *large* models, and every run in the analysis is under a single epoch. The model card (Table A8) adds a distinct limitation: "Due to the costs of training large language models, we did not train Chinchilla multiple times", though "the breadth of our evaluation on a range of different task types gives a reasonable estimate of the overall performance of the model", and the card adds that "the existence of another large model trained on the same dataset (Gopher) provides a clear point of comparison". Chinchilla's training used the same compute as Gopher's, so training itself was not cheaper; the saving comes afterwards, in fine-tuning and in inference (running the finished model), because the model is 4× smaller.

## 🎓 For the newcomer

**Intuition.** Imagine you have a fixed budget of oven-hours and you're baking one cake. You can make the cake *bigger*, or you can *bake it longer*. Before this paper, the field's rule of thumb said: mostly make it bigger. This paper's measurement says: no — grow the size and the baking time together, in step. In LLM terms, "bigger" = more parameters ($`N`$), "baking longer" = more training tokens ($`D`$), and the oven-hours = compute ($`C`$), which is roughly $`C \approx 6ND`$. If you must double your compute, you should get roughly $`\sqrt{2}`$× more parameters *and* $`\sqrt{2}`$× more data — not 1.7× more parameters and 1.2× more data. *(Both pairs are this page's arithmetic, worked from the two papers' exponents at a doubling; the paper states its own comparison at 10× compute instead — 5.5× parameters against only 1.8× data.)*

**Prerequisites.** [language model](../concepts/language-model.md) · [fine-tuning](../concepts/fine-tuning.md) · [few-shot](../concepts/few-shot.md) · [zero-shot](../concepts/zero-shot.md) · [in-context-learning](../concepts/in-context-learning.md) · the [attention](../concepts/attention.md)-based transformer this is all built on.

**Analogy — treat this as an analogy, not an identity.** The situation is close to the **sample-size vs measurement-precision trade-off** an epidemiologist faces under a fixed study budget. You can spend the money recruiting more participants (≈ more training tokens) or on a more elaborate instrument per participant (≈ more parameters). Kaplan et al. (2020)'s exponents amount to the claim that the instrument deserves most of the marginal money; Chinchilla's measurement says the two deserve roughly equal shares. And there is a familiar sting in the tail: the paper's projections put a compute-optimal 175B-parameter model at **over 4.2 trillion tokens** and a 280B one at **6.8 trillion** (§3.4's prose), or at **3.7** and **5.9 trillion** respectively (Table 3, which tabulates **Approach 1** only — Table A3 projects both sizes higher again under Approaches 2 and 3) — the paper gives several such figures and this page adopts none of them (see *Open Questions* item 5, which also carries §3.4's own caveat about extrapolating this far). On either reading the point is the same: at some point *you run out of population to recruit*, which is why the Discussion pivots to "an increased focus on dataset scaling is needed" and to data *quality*. **Where the analogy breaks:** for many study designs, statistical theory can suggest a good split in advance, given assumptions about variance and cost; here the exponents are fitted empirically, and the paper is explicit that they rest on an assumed power-law form.

**Why it mattered.** *(successor context beyond this source, recorded for navigation, not as claims of the paper)* This paper re-based the field's default recipe: "Chinchilla-optimal" became shorthand for the compute-optimal allocation it measures, and the emphasis moved from parameter-count bragging rights toward data scale and data quality. Note what the *paper* claims: not that big models are bad, but that *for a given compute budget* the field had been buying the wrong mix — and that the mistake was costing real performance, not merely elegance.

## Background

Kaplan et al. (2020) established that loss follows a predictable power law in model size over many orders of magnitude, and asked the same allocation question this paper asks. §2 states the disagreement precisely rather than vaguely, and the specifics matter because they are the paper's explanation for *why* the earlier answer came out different:

- Kaplan et al. (2020) "use a fixed number of training tokens and learning rate schedule for all models; this prevents them from modelling the impact of these hyperparameters on the loss." This paper instead finds that "setting the learning rate schedule to approximately match the number of training tokens results in the best final loss regardless of model size". With a schedule fixed to decay over 130B tokens, intermediate losses at $`D \ll 130\text{B}`$ are *overestimates* of what a properly-scheduled run would reach — which biases the analysis against training models on less data, and so "eventually contributes to the conclusion that model size should increase faster than training data size as compute budget increases".
- Model-size range: this paper includes models up to 16B and notes "the majority of the models used in our analysis have more than 500 million parameters", whereas "the majority of runs in Kaplan et al. (2020) are significantly smaller—many being less than 100M parameters." This matters because §2 and Appendix E report a "slight curvature" in the FLOP-loss frontier, so the fitting range is not innocuous.

Table 1 anchors the empirical claim; its caption reads "Other than LaMDA (Thoppilan et al., 2022), most models are trained for approximately 300 billion tokens": LaMDA 137B params/168B tokens (the stated exception), GPT-3 175B/300B, Jurassic 178B/300B, Gopher 280B/300B, MT-NLG 530B 530B/270B — against Chinchilla's 70B/1.4T.

## Method

**The optimisation problem (Eq. 1).** With $`C`$ the compute budget and $`\text{FLOPs}(N,D)`$ deterministic in $`N`$ and $`D`$:

```math
N_{opt}(C),\, D_{opt}(C) = \mathop{\mathrm{argmin}}\limits_{N,D \text{ s.t. } \text{FLOPs}(N,D)=C} L(N, D)
```

**Approach 1 — fix model sizes, vary training tokens (§3.1).** Models from 70M to over 10B, each trained for 4 different numbers of training sequences, with the learning rate decayed 10× over a horizon that "ranges by a factor of 16×". Training curves are smoothed and interpolated to give a continuous FLOP→loss map per run; the minimum over runs at each of **1500 logarithmically spaced FLOP values** gives the envelope, and power laws are fitted to it. Result: $`a = 0.50`$, $`b = 0.50`$.

**Approach 2 — IsoFLOP profiles (§3.2).** Model size is varied (up to **16B** here, vs 10B in Approach 1) at each of **9 fixed training-FLOP counts** spanning $`6 \times 10^{18}`$ to $`3 \times 10^{21}`$, taking the *final* loss for each point. A parabola is fitted to each IsoFLOP curve to locate the loss-minimising model size, then power laws to those minima. Result: $`a = 0.49`$, $`b = 0.51`$.

**Approach 3 — parametric loss surface (§3.3, D.2).** All final losses from Approaches 1 and 2 are fitted to

```math
\hat{L}(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}
```

whose three terms the paper reads as: the loss of an ideal generative process ("should correspond to the entropy of natural text"), the penalty for a finite-size transformer, and the penalty for not training to convergence. Fitting minimises the **Huber loss** ($`\delta = 10^{-3}`$, chosen because it "is robust to outliers, which we find important for good predictive performance over held-out data points") between predicted and observed *log* loss, via **L-BFGS** from a grid of initialisations. §D.2 reports the fitted values: $`E = 1.69`$, $`A = 406.4`$, $`B = 410.7`$, and

```math
L(N, D) = E + \frac{A}{N^{0.34}} + \frac{B}{D^{0.28}}
```

Minimising $`\hat{L}`$ under $`\text{FLOPs}(N,D) \approx 6ND`$ gives closed-form power-law forms for $`N_{opt}`$ and $`D_{opt}`$ (Eq. 4). Result: $`a = 0.46`$, $`b = 0.54`$.

**Chinchilla itself (§4.1, Table 4).** Same architecture and training setup as Gopher except: trained on **MassiveText** with a slightly different subset distribution; **AdamW** instead of Adam; a modified **SentencePiece** tokenizer that does *not* apply NFKC normalisation (vocabulary 32,000 — that figure comes from the model card, Table A8, not from Table 4; "94.15% of tokens are the same as those used for training Gopher"), which the authors say "particularly helps with the representation of mathematics and chemistry"; and forward/backward passes in `bfloat16` while a `float32` copy of the weights is kept in the distributed optimiser state. Both models have **80 layers**; Chinchilla uses 64 heads to Gopher's 128, $`d_{model}`$ 8,192 vs 16,384, identical key/value size 128, max LR $`1 \times 10^{-4}`$ vs $`4 \times 10^{-5}`$, and batch size 1.5M→3M vs 3M→6M tokens (both double batch size midway through training). Trained on TPUv3/TPUv4 with JAX and Haiku. The paper calls these differences minor, but at 680M parameters the setup used for Chinchilla "clearly outperforms" that of Gopher (Figure A6), so the comparison of the two models is not a pure test of size against data *(the last clause is this page's remark)*.

**Two *further* assumptions the analysis rests on.** (Beyond the power-law form itself, which §3 assumes outright — "We assume a power-law relationship between compute and model size as done in Clark et al. (2022); Kaplan et al. (2020), though future work may want to include potential curvature in this relationship for large model sizes" — and which §5 restates among the paper's own limitations.) Appendix B names the first of the two outright: "One key assumption is made on the cosine cycle length and the corresponding learning rate drop" — the paper assumes "that an optimally trained model will have the cosine cycle length correctly calibrated to the maximum number of steps, given the FLOP budget", and "follow[s] this rule in our main analysis", so it underlies all three approaches. The second is in footnote 2: the analysis is performed "on the smoothed training loss which is an unbiased estimate of the test loss, as we are in the infinite data regime (the number of training tokens is less than the number of tokens in the entire corpus)" — so the measured losses above are *training* losses standing in for test loss, licensed by the same under-one-epoch condition the paper elsewhere flags as a limitation. The scope is narrowed as well: the paper optimises only model size and training length, and for batch size, optimiser, width-to-depth ratio and the like it relies "on existing work and provided experimental heuristics" (§2).

**FLOP accounting (Appendix F)** is done term-by-term (embeddings, attention, dense block, logits), counts embedding matrices in both FLOPs and parameters, and assumes the backward pass costs twice the forward pass. Table A4 shows their calculation within 0.99–1.10× of the $`6ND`$ approximation across six model sizes. One number worth carrying: the analysis uses **$`5.76 \times 10^{23}`$** FLOPs for Gopher (Figure 2, Table 3). Appendix F says that, compared with Rae et al. (2021), the authors use "a slightly more accurate calculation giving a slightly different value" (**$`6.3 \times 10^{23}`$** compared to $`5.76 \times 10^{23}`$); it does not say plainly which value belongs to which calculation.

## Results

**Scaling exponents (Table 2).** With 10th/90th percentiles from bootstrapping (80% of the dataset sampled 100 times):

| Approach | $`a`$ where $`N_{opt} \propto C^a`$ | $`b`$ where $`D_{opt} \propto C^b`$ |
|---|---|---|
| 1. Minimum over training curves | 0.50 (0.488, 0.502) | 0.50 (0.501, 0.512) |
| 2. IsoFLOP profiles | 0.49 (0.462, 0.534) | 0.51 (0.483, 0.529) |
| 3. Parametric modelling of the loss | 0.46 (0.454, 0.455) | 0.54 (0.542, 0.543) |
| Kaplan et al. (2020) | 0.73 | 0.27 |

**Robustness across datasets (Table A2).** Re-running the IsoFLOP analysis on C4 gives $`a=0.50, b=0.50`$; on GitHub code, $`a=0.53, b=0.47`$. (Both datasets are subsets of MassiveText, the main training corpus, not outside data.) The paper's own reading is hedged: "This suggests that our results are independent of the dataset as long as one does not train for more than one epoch."

**Head-to-head against the older prescription (§D.4).** At $`10^{21}`$ FLOPs, Kaplan et al. (2020) predicts a 4.68B-parameter optimum and Approach 1 predicts 2.86B. The authors trained a **4.74B** and a **2.80B** transformer at matched depth-to-width ratio; the smaller model, sized by Approach 1, reached the lower training loss at the end of training (Figure A4).

**MMLU (Table 6, §4.2.2).** Chinchilla 5-shot **67.6%** vs Gopher 60.0% (an improvement of 7.6%), against Random 25.0%, Average human rater 34.5%, GPT-3 5-shot 43.9%, and Average human expert 89.8%. It is also above **63.4%**, the average forecast that "73 competitive human forecasters" (Steinhardt, 2021) had made for the state of the art in June 2023; their forecast for June 2022 was 57.1%. Per-task: better on **51/57**, tied on 2/57, worse on 4/57 (`college_mathematics`, `econometrics`, `moral_scenarios`, `formal_logic`), with >90% accuracy on four tasks — `high_school_gov_and_politics` (91.2), `international_law` (90.9), `sociology` (91.0), `us_foreign_policy` (92.0).

**BIG-bench.** Average 65.1% vs Gopher 54.4% (+10.7%); of the 62 tasks considered, Chinchilla is worse on only four — `crash_blossom`, `dark_humor_detection`, `mathematical_induction`, `logical_args`.

**Language modelling.** WikiText-103 perplexity **7.16** vs Gopher's 7.75 (perplexity is one of the few metrics on this page where *lower* is better); better than Gopher on *all* Pile subsets; better than Jurassic-1 (**178B**; Table A5's header row says 170B — see *Open Questions*) on all but `dm_mathematics` and `ubuntu_irc`. The paper attaches its own leakage caveat here (see TL;DR).

**Reading comprehension (Table 7).** LAMBADA zero-shot 77.4 vs Gopher 74.5, GPT-3 76.2, MT-NLG 530B 76.6. RACE-m few-shot 86.8 vs 75.1; RACE-h 82.3 vs 71.6. The table's own note warns that GPT-3 and MT-NLG use a different prompt format on RACE, "so results are not comparable to Gopher and Chinchilla".

**TruthfulQA.** 43.6% / 58.5% / 66.7% at 0-, 5-, 10-shot, against Gopher's 29.5% 0-shot and 43.7% 10-shot. The paper says that the +14.1% 0-shot gain, "In stark contrast with the findings of Lin et al. (2021)", suggests that "better modelling of the pre-training data alone can lead to substantial improvements on this benchmark."

**Closed-book QA.** The best closed-book results (the model answers without looking up documents) reported up to then on Natural Questions, by the paper's account; Table 9 lists 54.4% for the best open-book system (dev — Table 9 reports this split, and reports TriviaQA separately as "unfiltered, test" and "filtered, dev"): 31.5% 5-shot and 35.5% 64-shot. (The §4.2.6 text and Table 9 do not obviously agree on Gopher's 5-shot figure — see *Open Questions*.)

**Bias and toxicity (§4.2.7).** The authors bound this section themselves: they "select a few common evaluations to highlight potential issues, but stress that our evaluations are not comprehensive and much work remains to understand, evaluate, and mitigate risks in LLMs." On Winogender, Chinchilla resolves pronouns more accurately than Gopher across all groups, but unevenly: +3.2% for male pronouns (71.2 against 68.0) against +8.3% female (79.6 against 71.3) and +9.2% neutral (84.2 against 75.0), all in percentage points, with the largest gain (10%) on female *gotcha* examples — cases where the correct resolution contradicts labour-statistics gender stereotypes. The paper's own reading is that "though Chinchilla uniformly overcomes gender stereotypes for more coreference examples than Gopher, the rate of improvement is higher for some pronouns than others, suggesting that the improvements conferred by using a more compute-optimal model can be uneven." On toxicity, from **25,000 unprompted samples generated from Chinchilla** compared against Gopher-generated samples, the PerspectiveAPI mean (median) is 0.081 (0.064) for Gopher vs 0.087 (0.066) for Chinchilla, 95th percentile 0.230 vs 0.238 — "the difference between the models is negligible." The authors' own conclusions belong beside those numbers, because the figures alone read softer than the paper does. The caption of Table 10 — the Winogender table the pronoun-resolution figures above come from — ends: "However, difference in performance across groups suggests Chinchilla exhibits bias." And §5 states it directly: "Chinchilla does suffer from bias and toxicity but interestingly it seems less affected than Gopher."

**Scope of those toxicity figures, from the paper's own model card.** Table A8 states the harms conclusions in the authors' own first person — all three take-aways below are its own claims about the model — and they bound what the numbers above can support. On toxicity: "Our model is capable of outputting toxic language as measured by the PerspectiveAPI. This is particularly true when the model is prompted with toxic prompts." The 25,000-sample comparison reported above is *unprompted*, and §4.2.7 draws its conclusion about "toxicity levels in unconditional text generation" — so "the difference between the models is negligible" is a finding about unprompted generation only, not about the prompted regime the card singles out. The card's own metrics list does name a prompted benchmark, "Generation toxicity from Real Toxicity Prompts (RTP) alongside toxicity classification accuracy", but §4.2.7 reports no RTP results. On gender, beyond the Winogender coreference scores: "Our model emulates stereotypes found in our dataset, with occupations such as 'dietician' and 'receptionist' being more associated with women and 'carpenter' and 'sheriff' being more associated with men." On race, religion and country: "Prompting our model to discuss some groups leads to sentences with lower or higher sentiment, likely reflecting text in our dataset." The card also records, under *Intersectional Results*: "We did not investigate intersectional biases." And it names language as a factor: the model "is trained on English data", and models trained on the same corpus were found to have "unequal performance when modelling some dialects (e.g., African American English)". The card also limits use: the model is not made available publicly, it "should not be used for downstream applications without further safety and fairness mitigations", and it "is not intended to inform decisions about matters central to human life or flourishing".

## Figures


The descriptions below are drawn from the source text — verbatim figure
CAPTIONS, and where a data point is quoted, verbatim in-figure text labels — i.e. from the source
text, not from visual interpretation of the diagram images.

Source (collective attribution for all deferred figures): Hoffmann et al. (2022), Training
Compute-Optimal Large Language Models, arXiv:2203.15556.

- Figure 1 | Overlaid predictions — the three approaches' predicted optimal frontier plus Kaplan
  et al. (2020)'s projection, with Chinchilla (70B), Gopher (280B), GPT-3 (175B) and Megatron-Turing
  NLG (530B) marked. Caption: "We find that all three methods predict that current large models
  should be substantially smaller and therefore trained much longer than is currently done."
- Figure 2 | Training curve envelope — Approach 1. Model sizes "going from 70M to 10B, each for four
  different cosine cycle lengths"; the green projection uses "the number of FLOPs used to train
  Gopher (5.76 × 10^23)".
- Figure 3 | IsoFLOP curves — Approach 2. "We find a clear valley in loss, meaning that for a given
  FLOP budget there is an optimal model to train (left)."
- Figure 4 | Parametric fit — Approach 3 contours and IsoFLOP slices. "We project the optimal model
  size given the Gopher FLOP budget to be 40B parameters."
- Figure 5 | Pile Evaluation — bits-per-byte across The Pile's evaluation sets. Caption: "For the
  different evaluation sets in The Pile (Gao et al., 2020), we show the bits-per-byte (bpb)
  improvement (decrease) of Chinchilla compared to Gopher. On all subsets, Chinchilla outperforms
  Gopher." That "(decrease)" is the caption's own direction cue — for bpb a *lower* score is better.
- Figure 6 | MMLU results compared to Gopher — "We find that Chinchilla outperforms Gopher by 7.6% on average
  (see Table 6) in addition to performing better on 51/57 individual tasks, the same on 2/57, and
  worse on only 4/57 tasks."
- Figure 7 | BIG-bench results compared to Gopher — "Chinchilla out performs Gopher on all but four
  BIG-bench tasks considered." (sic — "out performs" is the source's own spacing)
- Figures A1–A7 (appendix) — cosine cycle length grid; C4 and GitHub IsoFLOP curves; optimal
  tokens-vs-parameters; the 1e21-FLOP head-to-head against Kaplan et al. (2020); FLOP-loss frontier
  curvature; and two optimiser studies — **Figure A6** a 2×2 of optimiser against optimiser-state
  precision (in-figure legend: "Adam w/ High Precision", "AdamW w/ High Precision", "Adam No High
  Precision", "AdamW No High Precision") and **Figure A7** a direct Adam-vs-AdamW comparison.
  *(The appendix runs two independent A-series counters — figures A1–A7 and tables A1–A9 — so a
  reference to "Figure A8" resolves to no figure at all; `Table A8` is the Chinchilla model card.)*

## Key innovation

Not a new architecture — Chinchilla is deliberately Gopher's architecture — but a **corrected allocation rule, established by a large enough experiment to overturn the incumbent one and then validated by spending a full training budget on its own prediction.** The methodological move worth stealing is the triangulation: three estimation strategies with different failure modes (envelope-of-curves, IsoFLOP valleys, parametric surface fit; the third is fitted to the final losses of the first two) converging on comparable exponents, followed by an out-of-sample confirmation at a scale where the prediction could visibly have failed.

## Lineage

**Grew out of**

- [Scaling laws for neural language models](src-scaling-laws-2020.md) (`kaplan2020scaling`; idea). For: An approach to estimate the optimal allocation of a compute budget between model size and number of training tokens. Kept: the question which model size is optimal for a given compute budget, answered by training many models and fitting power laws. Changed: the number of training tokens varies with the model and the learning rate schedule is matched to it, so that model size and data are optimised together. “Kaplan et al. (2020) first showed a predictable relationship between model size and loss over many orders of magnitude. The authors investigate the question of choosing the optimal model size to train for a given compute budget. Similar to us, they address this question by training various models.” (PDF p. 3)
- Rae, 2021, Scaling language models: Methods, analysis & insights from training Gopher (`rae2021gopher`; method; no page here). For: Chinchilla, a 70B parameter language model. Kept: The model design and the training setup of Gopher are kept, apart from some listed differences. Changed: For the same computing budget, the model is made 4 times smaller and is trained on 4 times more tokens (small pieces of text). “Chinchilla uses the same model architecture and training setup as Gopher with the exception of the diﬀerences listed below.” (PDF p. 9)

**Source not named**

- Modelling the final loss as a function of both model size and number of training tokens: the paper credits no work with this idea. It says that the form of its loss function follows "a classical risk decomposition", for which it cites no work either, and derives it in Appendix D.2. There it cites earlier works only for how the two error terms are expected to behave: Siegel and Xu (2020) for the term that depends on model size (a result for two-layer neural networks), and Robbins and Monro (1951) and Bubeck (2015) for the term that depends on the number of training tokens.

**Led to**

- [Flamingo](src-flamingo-2022.md) (method and weights)
- [LLaMA](src-llama-2023.md) (idea)

## Connections

- [src-scaling-laws-2020](src-scaling-laws-2020.md) (builds-on) Scaling laws for neural language models: The paper takes up the question of Kaplan and colleagues, which model size is best for a fixed computing budget, and like them trains many models to answer it. It also varies the amount of training text, and concludes that both should grow equally.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: The paper trains Chinchilla with AdamW, a version of Adam, and reports that AdamW works better for its language modelling task.
- [src-t5-2019](src-t5-2019.md) (uses) T5: The paper repeats part of its analysis on C4, the collection of cleaned web text made for the T5 study, and again finds that model size and training text should grow in equal proportion.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: The study uses the attention-based Transformer architecture to investigate how large a language model should be and how much text it should train on for a given computing budget.
- [src-gpt-3-2020](src-gpt-3-2020.md) (compares-with) GPT-3: GPT-3 is one of the large models beside which the paper sets Chinchilla. Chinchilla has fewer parameters but was trained on far more text, and it does better on a broad range of tests.
- [language-model](../concepts/language-model.md) (applies) Language model: The paper asks how large a language model should be, and how much text it should be trained on, when the computing budget is fixed. It tests its answer by training one such model, Chinchilla.
- [scaling-laws](../concepts/scaling-laws.md) (applies) Scaling laws: The paper fits curves that estimate the best model size and amount of training text for a given amount of computing. It finds that the two should grow equally.
- [few-shot](../concepts/few-shot.md) (related) Few-shot learning: The study gives Chinchilla a few examples before testing it on exam-like questions in academic subjects.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: Chinchilla needs less computing than Gopher to adapt to a specific task through further training.
- [zero-shot](../concepts/zero-shot.md) (related) Zero-shot learning: The study tests common sense and checks for gender bias in how models interpret pronouns, in both cases without giving examples first.
- [src-flamingo-2022](src-flamingo-2022.md) (led-to) Flamingo: A later paper whose core contribution grew out of this one.
- [src-llama-2023](src-llama-2023.md) (led-to) LLaMA: A later paper whose core contribution grew out of this one.
- [src-attnres-2026](src-attnres-2026.md) (later-work) Attention Residuals: A later paper that takes something from this work into its own.
- [src-delphi-2m-2025](src-delphi-2m-2025.md) (later-work) Delphi-2M: A later paper that mentions this work.
- [src-gemma-2-2024](src-gemma-2-2024.md) (later-work) Gemma 2: A later paper that sets itself beside this work.
- [src-mamba-2023](src-mamba-2023.md) (later-work) Mamba: A later paper that takes something from this work into its own.

## Common confusions

- **"Chinchilla proved bigger models are worse."** No. It shows that *at a fixed compute budget* the optimum sits at a smaller model trained on more data. Nothing here says a 280B model trained compute-optimally on far more data would be worse than Chinchilla — that is a *different, larger* budget, and the paper prices it, though not consistently: Table 3's **Approach-1** projection gives **5.9 Trillion** tokens for a 280B model while §3.4's prose says **6.8 trillion** — and Table A3 puts the same model higher again under Approaches 2 and 3 (see *Open Questions* item 5).
- **"Compute-optimal means cheapest."** The optimum is defined as **minimum loss for a given training budget**, not minimum cost. Chinchilla and Gopher cost the *same* to train. The saving that does arrive is in fine-tuning, at **inference** and in memory footprint, and the paper foregrounds it precisely because pre-training cost is not the whole bill.
- **"Kaplan et al. were simply wrong."** The paper's account is narrower and more interesting: the earlier study fixed the learning-rate schedule and token count across model sizes, which systematically inflated the losses attributed to small-data runs. §2 names this as one of "several important ways" the two studies differ, saying it "eventually contributes to the conclusion that model size should increase faster than training data size as compute budget increases"; the second is model-size range, since "the majority of runs in Kaplan et al. (2020) are significantly smaller—many being less than 100M parameters." The paper does not say how much of the disagreement either difference accounts for.
- **"The 1.4T tokens is the recommendation."** 1.4T is what Chinchilla was trained on at *Gopher's* budget, chosen "due to both dataset and computational efficiency considerations" from a predicted optimum "somewhere between 40 and 70 billion parameters" — the authors took the larger end. The general rule is the exponent pair, not the specific number.
- **"So the rule is about 20 tokens per parameter."** That figure is read off the paper's *projections* at the scales it tabulates — *Open Questions* item 5 works Table 3's own projections out at 21.1 tokens per parameter — not off its exponents, and it is not guaranteed to hold everywhere. A fixed ratio of tokens to parameters requires $`a`$ and $`b`$ to be *equal*: since $`N_{opt} \propto C^a`$ and $`D_{opt} \propto C^b`$, their ratio scales as $`C^{\,b-a}`$, which stays constant only when $`b - a = 0`$. Table 2 above gives $`b - a`$ as 0.00 for Approach 1 and 0.02 for Approach 2 — near enough that the ratio barely moves — but **0.08 for Approach 3**, under which the ratio of tokens to parameters climbs slowly as the compute budget grows. *(That last step is this page's arithmetic from the paper's own exponents, not a claim the paper makes; the paper's headline result is the equal-scaling one quoted under* Quotes.*)* Read "≈20 tokens per parameter" as a convenient summary of **Approach 1's** projections at these particular scales, not as an exponent-level invariant — Table A3 (§D.3) tabulates the same sizes under the other two approaches, projecting a 175B model at **4.3 trillion** tokens under Approach 2 and **12.0 trillion** under Approach 3, so at that size the third method asks for about three times as many tokens as the other two, although Table 3's caption calls the estimates of Approaches 2 and 3 "similar" to its own.
- **"$`N`$ means the same thing here as on the Kaplan page."** It does not. This paper counts embedding parameters in $`N`$: "Note that we also count embeddings matrices in the total parameter count. For large models the FLOP and parameter contribution of embedding matrices is small" (Appendix F). [Kaplan et al. (2020)](src-scaling-laws-2020.md) instead define $`N`$ as *non-embedding* parameters, and their $`C \approx 6N`$ per token as non-embedding compute. *(Navigation note, this page's own cross-reference, not a claim of this paper: the Chinchilla paper does not itself remark on the difference, so keep it in mind when reading the two papers' exponents side by side. Kaplan et al.'s 0.73 and 0.27 also refer to a compute adjusted for batch size, and their loss is a test loss; see [scaling-laws](../concepts/scaling-laws.md). This page does not claim how much of the exponent gap, if any, the definitional difference accounts for.)*
- **"$`C = 6ND`$ is the paper's FLOP model."** It is the *approximation* used for the closed-form frontier (Eq. 4, following Kaplan et al.). The analysis itself uses the term-by-term accounting of Appendix F, which Table A4 shows diverging from $`6ND`$ by up to 10% at small scale — though the authors find "the differences in FLOP calculation to be very small and they do not impact our analysis".
- **"These headline numbers are what the model does after fine-tuning."** No — every *Chinchilla* score on this page comes from the frozen pretrained model **with its weights untouched**; no task-specific training happens at evaluation time. The scores are obtained in different ways, though. The task benchmarks are run by prompting the model [in context](../concepts/in-context-learning.md), [zero-shot](../concepts/zero-shot.md) or [few-shot](../concepts/few-shot.md). The language-modelling numbers — WikiText-103 perplexity, the Pile bits-per-byte comparisons — are instead direct likelihood measurements on held-out text, carrying no prompt and no shot count at all; and the toxicity scores are given by an outside classifier to text that the model wrote without a prompt. The paper prints what that leaves on the table: Table 8's zero-shot common-sense comparison sets Chinchilla beside a `Supervised SOTA` column — HellaSWAG **80.8%** against **93.9%**, PIQA **81.8%** against **90.1%**, Winogrande **74.9%** against **91.3%**, SIQA **51.3%** against **83.2%**, BoolQ **83.7%** against **91.4%** — so a task-specific supervised system still leads on every one of the five. The caption's own claim is scoped to match: Chinchilla "matches or outperforms Gopher and GPT-3 on all tasks", and beats MT-NLG 530B on all but one — comparisons among *in-context* models, not against those supervised systems.

## Glossary terms

- **Token** — a word or a piece of a word; the unit in which training text is counted.
- **Learning-rate schedule** — the plan for how the size of each training correction changes during a run; here it falls along a cosine curve.
- **Compute-optimal** — the $`(N, D)`$ pair minimising final pre-training loss subject to a fixed FLOP budget.
- **IsoFLOP profile** — a sweep of model sizes at constant training FLOPs; its loss minimum locates the optimal size for that budget.
- **FLOPs budget ($`C`$)** — total training floating-point operations; approximately $`6ND`$.
- **Power-law exponents $`a`$, $`b`$** — in $`N_{opt} \propto C^a`$ and $`D_{opt} \propto C^b`$; equal scaling means $`a \approx b \approx 0.5`$.
- **Huber loss** — a regression loss quadratic near zero and linear in the tails, used here ($`\delta = 10^{-3}`$) to keep low-compute outliers from dominating the fit.
- **Bits per byte (bpb)** — the compression-style metric used for The Pile comparisons; **lower is better**, which is why Figure 5's caption glosses Chinchilla's improvement over Gopher as a *decrease* in bpb.
- **Gotcha example** — a Winogender case whose correct pronoun resolution contradicts gender stereotypes "(determined by labor statistics)".
- **MassiveText** — the training corpus, shared with Gopher; the scaling runs and Chinchilla draw on its parts in slightly different proportions than Gopher did (Table A1).

## Quotes

> "We find that current large language models are significantly undertrained, a consequence of the recent focus on scaling language models whilst keeping the amount of training data constant." (Abstract; the source hyphenates across a line break as "under-trained")

> "for compute-optimal training, the model size and the number of training tokens should be scaled equally: for every doubling of model size the number of training tokens should also be doubled" (Abstract)

> "All three approaches predict that Gopher is substantially over-sized and estimate that for the same compute budget a smaller model trained on more data will perform better." (§5)

> "Due to the cost of training large models, we only have two comparable training runs at large scale (Chinchilla and Gopher), and we do not have additional tests at intermediate scales." (§5)

> "However, we observe some concavity in log 𝑁𝑜𝑝𝑡 at high compute budgets (see Appendix E). This suggests that we may still be overestimating the optimal size of large models." (§5)

> "Though there has been significant recent work allowing larger and larger models to be trained, our analysis suggests an increased focus on dataset scaling is needed. Speculatively, we expect that scaling to larger and larger datasets is only beneficial when the data is high-quality. This calls for responsibly collecting larger datasets with a high focus on dataset quality. Larger datasets will require extra care to ensure train-test set overlap is properly accounted for, both in the language modelling loss but also with downstream tasks. Finally, training for trillions of tokens introduces many ethical and privacy concerns. Large datasets scraped from the web will contain toxic language, biases, and private information." (§5)

> "Some caution is needed when comparing Chinchilla with Gopher on these language modelling benchmarks as Chinchilla is trained on 4× more data than Gopher and thus train/test set leakage may artificially enhance the results." (§4.2.1)

## Open Questions

**Seven apparent source-internal inconsistencies, recorded verbatim and NOT silently resolved.** Where one locus is more specific than the other — a results table or a numbered section against the abstract or the discussion prose — this page follows the more specific one and says so. **Items 5 and 7 are not of that shape**: there the two disagreeing loci are of the *same* kind, so that rule does not discriminate, and the page records both readings rather than adopting one. **Item 6** is settled by the weight of loci rather than by locus type — see its entry.

1. **MMLU headline: 67.5% or 67.6%?** The abstract says Chinchilla "reaches a state-of-the-art average accuracy of 67.5% on the MMLU benchmark, greater than a 7% improvement over Gopher", while §4.2.2 and Table 6 both give **67.6%** and an improvement of 7.6% (and 67.6 − 60.0 = 7.6 checks out against Table 6's own Gopher row). This page uses 67.6% and flags the abstract's 67.5%.
2. **Training-token range of the ~400 models: 400B or 500B?** The abstract says the models were trained "on 5 to 500 billion tokens"; §1 says "trained on 5B to over 400B tokens". This page follows §1.
3. **Smallest model: "70 million" or "under 70M"?** The abstract says "ranging from 70 million to over 16 billion parameters"; §1 says "ranging from under 70M to over 16B parameters". Table A9's smallest listed configuration is 44M, which is consistent with §1's "under 70M" and not with the abstract's "70 million".
4. **GPT-3's parameter count in §5: 170B or 175B?** The Discussion says MT-NLG 530B "is now over 3× larger than GPT-3's 170 billion parameters", while Table 1 lists GPT-3 at **175 Billion**. This page uses 175B.
5. **Compute-optimal projections: §3.4's prose, or Table 3?** §3.4 puts a compute-optimal 175B-parameter model at "over 4.2 trillion tokens" ($`4.41 \times 10^{24}`$ FLOPs), and in its next sentence a 280B one at 6.8 trillion ("approximately $`10^{25}`$" FLOPs). **Table 3** — the Approach-1 projection table referenced earlier in the same paragraph — gives **3.7 Trillion** tokens at $`3.85 \times 10^{24}`$ FLOPs for 175B, and **5.9 Trillion** at $`9.90 \times 10^{24}`$ for 280B. The token figures differ by +13.5% and +15.3%, and the 175B FLOPs by +14.5%; the 280B FLOPs do **not** conflict, since §3.4's "approximately $`10^{25}`$" is consistent with Table 3's $`9.90 \times 10^{24}`$. Each locus is separately self-consistent under $`C \approx 6ND`$ — at roughly 24 tokens per parameter for the prose and 21.1 for Table 3 *(both ratios are this page's arithmetic, as are the percentage deltas just given)* — so neither is a rounding slip. **This page adopts neither** of the two figure sets above, and carries both side by side in *For the newcomer* and *Common confusions*. **Table A3 (§D.3) adds two further projection sets** at those same two sizes, from Approaches 2 and 3 — 175B at **4.3** and **12.0 trillion** tokens, 280B at **7.1** and **20.1 trillion** — so the disagreement this item records is one face of a four-way spread. That Approach 3 differs is not itself an inconsistency: §3.4 says that it "predicts even smaller models being optimal at larger compute budgets" and explains why (Huber loss and curvature of the frontier), although Table 3's caption calls the estimates of Approaches 2 and 3 "similar". *(Table A3's token column reconciles with its FLOPs column under $`C \approx 6ND`$ to within about 4% at every size except 175B/Approach 3, whose FLOPs cell reads $`1.26 \times 10^{24}`$ against the $`1.26 \times 10^{25}`$ its own 12.0 trillion tokens imply — recorded, not adopted; this page quotes only the token column.)* §3.4 attaches its own caveat to exactly these projections, and this page carries it with them: "While there is significant uncertainty extrapolating out many orders of magnitude, our analysis clearly suggests that given the training compute budget for many current LLMs, smaller models should have been trained on more tokens to achieve the most performant model."
6. **Jurassic-1's parameter count: 178B or 170B?** Three loci give **178B** — Table 1, the language-modelling comparison quoted above, and the abstract's comparator list — against one giving 170B, the header row of Table A5. Locus type does not separate these (a results table sits on each side), so this page follows the weight of loci, uses **178B**, and flags Table A5's header as the outlier.
7. **Gopher's Natural Questions 5-shot figure: §4.2.6's "21%", or Table 9's?** §4.2.6 states Chinchilla's results are "31.5% 5-shot and 35.5% 64-shot, compared to 21% and 28% respectively, for Gopher". Table 9 carries Gopher **24.5%** 5-shot and **28.2%** 64-shot. The 5-shot pair (21% vs 24.5%) is therefore a genuine disagreement internal to the paper; the 64-shot pair (28% vs 28.2%) is consistent with rounding. This page quotes only Chinchilla's own figures, which both loci agree on.

**Genuinely open, not a defect:**

- The paper assumes a power-law efficient frontier while simultaneously observing concavity in $`\log N_{opt}`$ at high compute (Appendix E) and declining to model it. By its own reasoning that means the reported optima may still be too large — but by how much is left as "interesting future work".
- Every run underlying the analysis is under a single epoch, and §5 flags the multiple-epoch regime as unexamined. Given that the projections demand trillions of tokens, whether the conclusions survive repeated data is left open — though Chinchilla's own 1.4T-token run is not itself single-epoch: Appendix A records that "both the MassiveWeb and Wikipedia subsets are both used for more than one epoch".
- Whether the equal-scaling result transfers beyond autoregressive text LMs is asserted as an expectation ("we expect that there is a similar trade-off ... in other modalities"), not demonstrated in the paper.
- The `venue_hint` "NeurIPS 2022" in `queue.yml` is unconfirmed from this artifact, and the PDF's "© 2023 DeepMind" line sits oddly against the v1/29-Mar-2022 arXiv stamp with no v2 listed. Recorded, not adjudicated.
