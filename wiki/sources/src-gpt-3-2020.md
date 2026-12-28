---
title: "Language models are few-shot learners (GPT-3)"
type: source
tags: [NLP, GPT, transformer, language-model, few-shot, in-context-learning, scaling, pretraining, self-supervised]
created: 2026-06-10
last_updated: 2026-12-28
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
sources: [brown2020gpt3]
citation_key: brown2020gpt3
arxiv_id: "2005.14165"
year: 2020
category: nlp
architecture_family: transformer
paradigm: self-supervised
task: language-modeling
venue: "arXiv:2005.14165 [cs.CL] (the 2005. prefix = May-2020 first submission; in-hand PDF = v4, 22 Jul 2020). Also published in Advances in Neural Information Processing Systems 33 (NeurIPS 2020). No venue stamp in the source PDF itself; slug, citation_key, and frontmatter year all 2020 — no preprint-vs-venue divergence."
key_innovation: "Shows that simply scaling an autoregressive Transformer language model to 175 billion parameters makes task-agnostic, few-shot 'in-context learning' genuinely work: with no gradient updates or fine-tuning, the model performs dozens of NLP tasks from a natural-language instruction and/or a handful of in-context demonstrations, sometimes rivaling fine-tuned state-of-the-art systems."
lineage: [radford2019gpt2]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Language Models are Few-Shot Learners (2020)

*Tom B. Brown\*, Benjamin Mann\*, Nick Ryder\*, Melanie Subbiah\*, Jared Kaplan†, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, Dario Amodei (OpenAI; \*equal contribution — the first four authors; †Johns Hopkins University, OpenAI). 31 authors; per-author contributions listed at the end of the paper. arXiv:2005.14165 (in-hand PDF v4, 22 Jul 2020).*

## TL;DR
GPT-3 is a **175-billion-parameter autoregressive Transformer language model** — "10x more than any previous non-sparse language model" — whose headline finding is that **scale makes prompting work**: evaluated with **no gradient updates and no fine-tuning**, tasks specified "purely via text interaction with the model" (an instruction and/or a few in-context demonstrations), GPT-3, tested on more than two dozen NLP datasets, performs strongly on many of them, sometimes approaching or exceeding the state of the art, which was mostly held by fine-tuned systems (LAMBADA, TriviaQA, PIQA; on CoQA within 3 points of the human baseline), while clearly struggling on others (ANLI, WiC, RACE, QuAC). The paper systematically contrasts **zero-shot / one-shot / few-shot** settings across 8 model sizes (125M → 175B), shows that the zero-to-few-shot gap often *widens* with scale (larger models seem to be better in-context learners), runs an unusually candid **data-contamination audit** of its own benchmarks, and demonstrates that humans distinguish GPT-3-written ~500-word news articles from human-written ones at barely above chance (~52%).

## 🎓 For the newcomer

- **Intuition.** Before GPT-3, getting a language model to do a task usually meant **fine-tuning**: collecting thousands of labelled examples and updating the model's weights for that one task. GPT-3 takes up another way, which GPT-2 had tried with much weaker results: train one enormous model to do nothing but predict the next token on a huge slice of the internet, then — at the moment you use it — *describe* the task in plain text and, optionally, paste in a few worked examples. The model "reads" the examples in its input window and continues the pattern. Nothing inside the model changes; the adaptation happens entirely **in context**, inside a single forward pass. The paper's central empirical claim is that this ability is not a parlour trick but a capability that **grows steadily with model size**: in the paper's first example (removing stray symbols from words, Figure 1.2) a 1.3B-parameter model hardly gains from in-context examples, while the 175B model gains a great deal; on many tasks the 175B model comes close to fine-tuned systems. The interface we now call *prompting* is exactly this paper's evaluation protocol.

- **Prerequisites**: [GPT-2](src-gpt-2-2019.md) (GPT-3 reuses its architecture and its "language models are unsupervised multitask learners" premise), [the Transformer](src-transformer-2017.md) (the underlying architecture), [autoregressive language modelling](../concepts/language-model.md) (next-token prediction), [byte-pair encoding](../concepts/tokenization.md) (tokenisation), the [fine-tuning](../concepts/fine-tuning.md) paradigm of [BERT](src-bert-2018.md) (the contrast class), [scaling-laws](../concepts/scaling-laws.md) (the power-law loss-vs-compute trend motivating the bet), [in-context-learning](../concepts/in-context-learning.md) / [few-shot](../concepts/few-shot.md) (the paper's own terms, defined in §Method).

- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *Few-shot prompting ≈ briefing an experienced research assistant.* A seasoned RA does not need a new degree (re-training) for each new coding task; you hand them the coding manual sentence ("classify each free-text response as happy/sad") and two or three worked examples on the top of the sheet, and they continue the pattern. The "education" (pre-training) already happened; the examples merely *specify* the task. **As an analogy**: zero-shot = instruction only; one-shot = instruction + one worked example; few-shot = a page of worked examples, for some tasks with the instruction as well — and GPT-3's finding is that the more "senior" (larger) the model, the more it often gains from such a briefing; smaller models gain on many tasks too.
  - *The scaling result ≈ a dose-response relationship.* Across 8 model sizes, cross-entropy loss falls as a smooth **power law** with compute (a straight line on log-log axes, like a log-dose/log-response curve), and aggregate benchmark performance rises with size, with the few-shot curve rising *fastest*. **As an analogy only** — the x-axis is parameters/compute, not dose, and there is no biological mechanism — but the practical reading is the same: the paper extends the "exposure" two orders of magnitude beyond prior work, and the trend goes on with at most a slight bend.
  - *The contamination study ≈ a data-leakage / optimism-bias sensitivity analysis.* Because the training set is scraped from the internet, some benchmark test items leak into training — analogous to validating a clinical prediction model on records that contributed to its development, which inflates apparent performance. The authors' response mirrors an epidemiologist's: quantify the overlap, re-evaluate on the verified-"clean" subset, report the difference, and **flag with an asterisk** (PIQA, Winograd) or drop (several language-modelling benchmarks) the results where leakage could matter.

- **Why it mattered.** GPT-3 converted "scaling laws" from a loss-curve observation into a *capability* thesis: with enough scale, a single frozen network can take on many language tasks from a text prompt, without per-task architectures or gradient updates. On the step from there to general systems the paper is cautious: its results "suggest that very large language models may be an important ingredient in the development of adaptable, general language systems" (§8). GPT-3 established prompting / in-context learning as the dominant interface to large models, set the template (decoder-only Transformer + web-scale data + scale) for the LLM era that followed, and its §5–§6 discussions (misuse, bias, energy; learning the objective function from humans and fine-tuning with reinforcement learning as "promising future directions") prefigure the alignment and safety agenda of later systems. *(The judgement of its influence and the post-2020 adoption arc — InstructGPT, ChatGPT and successors — are context beyond this source, not claims of the paper.)*

## Background
By 2020, NLP had settled into **pre-train then fine-tune**: task-agnostic architectures ([GPT](src-gpt-1-2018.md), [BERT](src-bert-2018.md)), but still "a need for task-specific datasets and task-specific fine-tuning" (§1). The paper gives three reasons to want rid of that requirement: (1) **practicality** — every new task needs a new labelled dataset; (2) **spurious correlations** — "the potential to exploit spurious correlations in training data fundamentally grows with the expressiveness of the model and the narrowness of the training distribution", so fine-tuned benchmark scores "may exaggerate actual performance on the underlying task" (§1); (3) **humans don't work this way** — "a brief directive in natural language … or at most a tiny number of demonstrations … is often sufficient" (§1).

The proposed route is **meta-learning** via **"in-context learning"** — the term this paper coins for the approach [GPT-2](src-gpt-2-2019.md) attempted ("Recent work [RWC+19] attempts to do this via what we call 'in-context learning'", §1): the pre-trained model "develops a broad set of skills and pattern recognition abilities at training time, and then uses those abilities at inference time to rapidly adapt to or recognize the desired task". But GPT-2's results were "far inferior to fine-tuning — for example [RWC+19] achieves only 4% on Natural Questions" (§1). Meanwhile model capacity had climbed 100M → 300M → 1.5B → 8B → 11B → 17B parameters with consistent gains, and [KMH+20] (Scaling Laws for Neural Language Models) showed log loss improving as a smooth power law with scale. "Since in-context learning involves absorbing many skills and tasks within the parameters of the model, it is plausible that in-context learning abilities might show similarly strong gains with scale" (§1) — the hypothesis GPT-3 tests.

## Method

**Four settings on a spectrum of task-specific data (§2, Figure 2.1).** The paper defines its evaluation conditions explicitly, contrasted with fine-tuning:
- **Fine-Tuning (FT)** — update weights on thousands of labelled examples. *Not used for GPT-3*: "we do not fine-tune GPT-3 because our focus is on task-agnostic performance, but GPT-3 can be fine-tuned in principle and this is a promising direction for future work" (§2).
- **Few-Shot (FS)** — K demonstrations in the context window at inference, "but no weight updates are allowed"; K is "typically set … in the range of 10 to 100", as many as fit in the context window $`n_{ctx} = 2048`$.
- **One-Shot (1S)** — one demonstration plus a natural-language description; singled out because "it most closely matches the way in which some tasks are communicated to humans".
- **Zero-Shot (0S)** — instruction only; "provides maximum convenience … but is also the most challenging setting", sometimes "unfairly hard" even for humans.

**Architecture (§2.1).** "We use the same model and architecture as GPT-2 [RWC+19], including the modified initialization, pre-normalization, and reversible tokenization described therein, with the exception that we use alternating dense and locally banded sparse attention patterns in the layers of the transformer, similar to the Sparse Transformer [CGRS19]." Eight sizes spanning three orders of magnitude (Table 2.1, all trained for 300 billion tokens; $`d_{ff} = 4 \cdot d_{model}`$; $`n_{ctx} = 2048`$ for all):

| Model Name | $`n_{params}`$ | $`n_{layers}`$ | $`d_{model}`$ | $`n_{heads}`$ | $`d_{head}`$ | Batch Size | Learning Rate |
|---|---|---|---|---|---|---|---|
| GPT-3 Small | 125M | 12 | 768 | 12 | 64 | 0.5M | $`6.0 \times 10^{-4}`$ |
| GPT-3 Medium | 350M | 24 | 1024 | 16 | 64 | 0.5M | $`3.0 \times 10^{-4}`$ |
| GPT-3 Large | 760M | 24 | 1536 | 16 | 96 | 0.5M | $`2.5 \times 10^{-4}`$ |
| GPT-3 XL | 1.3B | 24 | 2048 | 24 | 128 | 1M | $`2.0 \times 10^{-4}`$ |
| GPT-3 2.7B | 2.7B | 32 | 2560 | 32 | 80 | 1M | $`1.6 \times 10^{-4}`$ |
| GPT-3 6.7B | 6.7B | 32 | 4096 | 32 | 128 | 2M | $`1.2 \times 10^{-4}`$ |
| GPT-3 13B | 13.0B | 40 | 5140 | 40 | 128 | 2M | $`1.0 \times 10^{-4}`$ |
| GPT-3 175B or "GPT-3" | 175.0B | 96 | 12288 | 96 | 128 | 3.2M | $`0.6 \times 10^{-4}`$ |

*(Table 2.1; batch size in tokens.)* Models are partitioned across GPUs "along both the depth and width dimension"; exact widths/depths were "chosen based on computational efficiency and load-balancing", which [KMH+20] suggests matters little to validation loss "within a reasonably broad range".

**Training data (§2.2, Table 2.2).** Common Crawl (41 monthly shards, 2016–2019; 45TB of compressed plaintext before filtering, 570GB after, "roughly equivalent to 400 billion byte-pair-encoded tokens") was (1) **filtered** by a quality classifier trained to distinguish WebText-like documents from raw crawl, (2) **fuzzily deduplicated** (MinHashLSH, ~10% size reduction), and (3) **augmented with curated corpora**. Higher-quality datasets are deliberately over-sampled ("datasets we view as higher-quality are sampled more frequently … This essentially accepts a small amount of overfitting in exchange for higher quality training data"):

| Dataset | Quantity (tokens) | Weight in training mix | Epochs elapsed when training for 300B tokens |
|---|---|---|---|
| Common Crawl (filtered) | 410 billion | 60% | 0.44 |
| WebText2 | 19 billion | 22% | 2.9 |
| Books1 | 12 billion | 8% | 1.9 |
| Books2 | 55 billion | 8% | 0.43 |
| Wikipedia | 3 billion | 3% | 3.4 |

*(Table 2.2 — transcription corrected for a pdftotext column-displacement; verified against the visual PDF render of p.9.)* The training data "is still primarily English (93% by word count)" with 7% other languages (§3.3). A filtering bug meant benchmark-overlap removal was only partial — "due to the cost of training it was not feasible to retrain the model" — motivating the §4 contamination study.

**Training process (§2.3, Appendix B).** Adam ($`\beta_1 = 0.9`$, $`\beta_2 = 0.95`$, $`\epsilon = 10^{-8}`$), global gradient-norm clipping at 1.0, cosine LR decay to 10% over 260B tokens, linear warmup over the first 375 million tokens, batch size ramped linearly from 32k tokens over the first 4–12 billion tokens, **weight decay 0.1**, data sampled without replacement until an epoch boundary; documents packed into full 2048-token sequences delimited by an end-of-text token. Larger models use larger batches (their size chosen with the help of the **gradient noise scale** [MKAT18]) but *smaller* learning rates. Hardware: "All models were trained on V100 GPU's on part of a high-bandwidth cluster provided by Microsoft", using "a mixture of model parallelism within each matrix multiply and model parallelism across the layers of the network". Approximate total training compute for GPT-3 175B: **3.64E+03 petaflop/s-days = 3.14E+23 flops** (Table D.1; params 174,600M, 300B tokens; 1 petaflop/s-day = 8.64e+19 flops).

**Evaluation protocol (§2.4).** Few-shot examples are drawn randomly from the task's training set (development set for LAMBADA/StoryCloze, the dataset itself for Winograd), delimited by 1–2 newlines. Multiple choice: compare per-token LM likelihood of each completion; for ARC, OpenBookQA and RACE, normalise instead by the unconditional probability $`P(\text{completion}|\text{context}) / P(\text{completion}|\text{answer\_context})`$ where the answer context is the string `"Answer: "` or `"A: "`. Binary classification: recast with meaningful names ("True"/"False") as multiple choice. Free-form completion: beam search with beam width 4 and length penalty $`\alpha = 0.6`$, scored by F1, BLEU, or exact match. Private-test-server tasks: "our model is often too large to fit on the test server", so dev-set results are reported, with test-server submissions only for SuperGLUE, TriviaQA and PiQA few-shot. *(§2.4 and Appendix E loosely call the largest model "the 200B" — e.g. "we submit only the 200B few-shot results" — while Tables 2.1/D.1 give 175B/174,600M; the paper itself is inconsistent in this informal usage.)*

## Results

**Scaling (§3, Figures 3.1, 1.2, 1.3).** Cross-entropy validation loss "follows a power-law trend with the amount of compute used for training" across two more orders of magnitude than prior work, "with only small deviations from the predicted curve". On an aggregate of 42 accuracy-denominated benchmarks, "zero-shot performance improves steadily with model size" while "few-shot performance increases more rapidly" (Figure 1.3 — the paper cautions the aggregate "should not be seen as a rigorous or meaningful benchmark in itself"). Headline figures (§1): CoQA 81.5 F1 zero-shot → 84.0 one-shot → 85.0 few-shot; TriviaQA 64.3% → 68.0% → 71.2%.

**Language modelling, cloze & completion (§3.1).** Zero-shot perplexity on **PTB** improves the state of the art "by a substantial margin of 15 points", 35.8 → **20.50** (Table 3.1 rounds to 20.5). On **LAMBADA**, where [BHT+20] had argued scaling was hitting diminishing returns, "we find that path is still promising": zero-shot **76.2%** (+8% over the prior SOTA 68.0); with a few-shot fill-in-the-blank format that tells the model exactly one word is wanted, **86.4%** ("an increase of over 18% from the previous state-of-the-art"); the same format *hurts* one-shot (72.5%, below zero-shot). A "significant minority" of LAMBADA appears in the training data; §4's analysis "suggests negligible impact". (Table 3.2, displacement-corrected and verified against the p.12 render):

| Setting | LAMBADA (acc) | LAMBADA (ppl) | StoryCloze (acc) | HellaSwag (acc) |
|---|---|---|---|---|
| SOTA | 68.0ᵃ | 8.63ᵇ | **91.8**ᶜ | **85.6**ᵈ |
| GPT-3 Zero-Shot | **76.2** | **3.00** | 83.2 | 78.9 |
| GPT-3 One-Shot | **72.5** | **3.35** | 84.7 | 78.1 |
| GPT-3 Few-Shot | **86.4** | **1.92** | 87.7 | 79.3 |

ᵃ[Tur20] ᵇ[RWC+19] ᶜ[LDL19] ᵈ[LCH+20]. **HellaSwag** few-shot 79.3% beats a fine-tuned 1.5B LM (75.4%) "but still a fair amount lower than the overall SOTA of 85.6% achieved by the fine-tuned multi-task model ALUM"; **StoryCloze** few-shot 87.7% (K = 70) is "still 4.1% lower than the fine-tuned SOTA using a BERT based model".

**Closed-book QA (§3.2, Table 3.3).** With no retrieval and no fine-tuning, on **TriviaQA** GPT-3 zero-shot (64.3%) "already outperforms the fine-tuned T5-11B by 14.2%"; one-shot (68.0%) "matches the SOTA for an open-domain QA system which not only fine-tunes but also makes use of a learned retrieval mechanism" (RAG); few-shot reaches **71.2%** (wiki-split test server):

| Setting | NaturalQS | WebQS | TriviaQA |
|---|---|---|---|
| RAG (Fine-tuned, Open-Domain) [LPP+20] | **44.5** | **45.5** | **68.0** |
| T5-11B+SSM (Fine-tuned, Closed-Book) [RRS20] | 36.6 | 44.7 | 60.5 |
| T5-11B (Fine-tuned, Closed-Book) | 34.5 | 37.4 | 50.1 |
| GPT-3 Zero-Shot | 14.6 | 14.4 | 64.3 |
| GPT-3 One-Shot | 23.0 | 25.3 | **68.0** |
| GPT-3 Few-Shot | 29.9 | 41.5 | **71.2** |

WebQS and NQs show much larger zero-to-few-shot gains than TriviaQA (14.4 → 41.5; 14.6 → 29.9), which the paper reads as a possible distribution shift that GPT-3 can partly adapt to in-context; NQs "tend towards very fine-grained knowledge on Wikipedia". Performance "scales very smoothly with model size … possibly reflecting the idea that model capacity translates directly to more 'knowledge' absorbed in the parameters of the model".

**Translation (§3.3, Table 3.4 — displacement-corrected, verified against the p.15 render).** BLEU on WMT'14 Fr↔En, WMT'16 De↔En and Ro↔En (multi-bleu.perl, XLM tokenisation; SacreBLEU in Appendix H). Training data is 93% English; "GPT-3 significantly outperforms prior unsupervised NMT work when translating into English but underperforms when translating in the other direction":

| Setting | En→Fr | Fr→En | En→De | De→En | En→Ro | Ro→En |
|---|---|---|---|---|---|---|
| SOTA (Supervised) | **45.6**ᵃ | 35.0ᵇ | **41.2**ᶜ | 40.2ᵈ | **38.5**ᵉ | **39.9**ᵉ |
| XLM [LC19] | 33.4 | 33.3 | 26.4 | 34.3 | 33.3 | 31.8 |
| MASS [STQ+19] | <ins>37.5</ins> | 34.9 | 28.3 | 35.2 | <ins>35.2</ins> | 33.1 |
| mBART [LGG+20] | – | – | <ins>29.8</ins> | 34.0 | 35.0 | 30.5 |
| GPT-3 Zero-Shot | 25.2 | 21.2 | 24.6 | 27.2 | 14.1 | 19.9 |
| GPT-3 One-Shot | 28.3 | 33.7 | 26.2 | 30.4 | 20.6 | 38.6 |
| GPT-3 Few-Shot | 32.6 | <ins>39.2</ins> | 29.7 | <ins>40.6</ins> | 21.0 | <ins>39.5</ins> |

*(Underline = unsupervised/few-shot SOTA; bold = supervised SOTA "with relative confidence". ᵃ[EOAG18] ᵇ[DHKH14] ᶜ[WXH+18] ᵈ[oR16] ᵉ[LGG+20].)* One demonstration "improves performance by over 7 BLEU"; the full few-shot setting adds "another 4 BLEU resulting in similar average performance to prior unsupervised NMT work". The paper cautions that its one- and few-shot settings "aren't strictly comparable to prior unsupervised work since they make use of a small amount of paired examples (1 or 64)". For Fr-En and De-En "few shot GPT-3 outperforms the best supervised result we could find but due to our unfamiliarity with the literature and the appearance that these are un-competitive benchmarks we do not suspect those results represent true state of the art"; Ro-En comes "within 0.5 BLEU of the overall SOTA"; **En-Ro is "a noticeable outlier at over 10 BLEU worse than prior unsupervised NMT work"**, possibly from reusing GPT-2's almost-entirely-English byte-level BPE tokenizer.

**Winograd-style (§3.4, Table 3.5).** Original Winograd (273 schemas, "partial evaluation"): 88.3\*/89.7\*/88.6\* zero/one/few — "no clear in-context learning but in all cases … just a few points below state-of-the-art [90.1] and estimated human performance" (\* = §4 contamination flag). (The WSC task of SuperGLUE below uses such schemas in another format, as binary classification, so its score is not the same measure.) Adversarial **Winogrande**: clear in-context gains, 70.2% → 73.2% → 77.7%, vs fine-tuned RoBERTa 79%, SOTA 84.6 (fine-tuned T5), human 94.0%.

**Common-sense reasoning (§3.5, Table 3.6, verified against the p.17 render).** **PIQA**: 80.5\*/80.5\*/82.8\* per the table (Table 3.6 prints 80.5 for zero-shot, but the §3.5 prose and Table H.1 give 81.0: a paper-internal inconsistency), all three settings above the fine-tuned-RoBERTa SOTA of 79.4, hence "GPT-3 sets SOTA on the new PIQA dataset in all evaluation settings" — but flagged \* for potential contamination (§4). **ARC-Challenge**: 51.4/53.2/51.5, "approaching … a fine-tuned RoBERTa baseline (55.9%)"; **ARC-Easy**: 68.8/71.2/70.1, "slightly exceeds" the same baseline; both "much worse than the overall SOTAs achieved by the UnifiedQA" (78.5 / 92.0). **OpenBookQA**: 57.6/58.8/65.4 vs SOTA 87.2 — improves "significantly from zero to few shot settings but is still over 20 points short".

**Reading comprehension (§3.6, Table 3.7).** "A wide spread … suggestive of varying capability with different answer formats" (F1 except RACE accuracy): CoQA 81.5/84.0/**85.0** ("within 3 points of the human baseline"); DROP 23.6/34.3/36.5 (above the original fine-tuned BERT baseline, "well below both human performance and state-of-the-art approaches which augment neural networks with symbolic systems"); QuAC 41.5/43.3/44.3 (worst: "13 F1 below an ELMo baseline"); SQuAD 2.0 59.5/65.4/69.8 (few-shot "slightly outperform[s] the best fine-tuned result in the original paper"); RACE-h 45.5/45.9/46.8 and RACE-m 58.4/57.4/58.1 ("45% behind SOTA").

**SuperGLUE (§3.7, Table 3.8 — displacement-corrected, verified against the p.19 render; test set, K = 32):**

| | SuperGLUE Avg | BoolQ Acc | CB Acc | CB F1 | COPA Acc | RTE Acc |
|---|---|---|---|---|---|---|
| Fine-tuned SOTA | **89.0** | **91.0** | **96.9** | **93.9** | **94.8** | **92.5** |
| Fine-tuned BERT-Large | 69.0 | 77.4 | 83.6 | 75.7 | 70.6 | 71.7 |
| GPT-3 Few-Shot | 71.8 | 76.4 | 75.6 | 52.0 | 92.0 | 69.0 |

| | WiC Acc | WSC Acc | MultiRC Acc | MultiRC F1a | ReCoRD Acc | ReCoRD F1 |
|---|---|---|---|---|---|---|
| Fine-tuned SOTA | **76.1** | **93.8** | **62.3** | **88.2** | **92.5** | **93.3** |
| Fine-tuned BERT-Large | 69.6 | 64.6 | 24.1 | 70.0 | 71.3 | 72.0 |
| GPT-3 Few-Shot | 49.4 | 80.1 | 30.5 | 75.4 | 90.2 | 91.1 |

COPA and ReCoRD are "near-SOTA" (COPA second place on the leaderboard behind a fine-tuned T5); BoolQ/MultiRC/RTE roughly match fine-tuned BERT-Large; **WiC is "a notable weak spot" at 49.4% — random chance** — part of a pattern: "GPT-3 appears to be weak in the few-shot or one-shot setting at some tasks that involve comparing two sentences or snippets". GPT-3 beats fine-tuned BERT-Large on 4 of 8 tasks, and "requires less than eight total examples per task to outperform a fine-tuned BERT-Large on overall SuperGLUE score" (Figure 3.8).

**NLI (§3.8).** On RTE "only the largest version of GPT-3 performs convincingly better than random (56%)"; on adversarial **ANLI** "all of our models smaller than GPT-3 perform at almost exactly random chance … even in the few-shot setting (~33%)", with GPT-3 showing "signs of life" on Round 3 (~40% few-shot, Figure 3.9; dev set, est. SD 1.2%). Together the results "suggest that NLI is still a very difficult task for language models".

**Synthetic & qualitative probes (§3.9).**
- *Arithmetic* (Table 3.9, 175B; 2,000 random instances/task, exact answer required): few-shot **2D+ 100.0, 2D− 98.9, 3D+ 80.4, 3D− 94.2** (the §3.9.1 prose quotes 80.2 for 3D+ — another small paper-internal prose-vs-table variant), 4D 25.5/26.8, 5D 9.3/9.9, 2-digit multiplication 29.2, 1-digit composite (e.g. 9\*(7+5)) 21.3. Zero-shot drops to 76.9/58.0/34.2/48.3/…/19.8/9.8, one-shot in between — "suggesting that adaptation to the task (or at the very least recognition of the task) is important". The 13B model "can solve 2 digit addition and subtraction only half the time". A memorisation spot-check on the 3-digit problems found only 17/2,000 addition (0.8%) and 2/2,000 subtraction (0.1%) test problems verbatim in the training data, and errors like "not carrying a '1'" suggest, the paper says, that the model "is actually attempting to perform the relevant computation".
- *Word scrambling* (Table 3.10, 175B few-shot): random-insertion removal 67.2, cycle-letters 37.9, mid-word anagrams (A2) 39.7, harder anagrams (A1) 15.1, reversed words 0.44 — "None of the models can reverse the letters in a word." (The §3.9.2 prose cites 66.9/38.6/40.2 — values matching Appendix C's different-seed re-evaluation, per Table C.1's footnote.) The prose says that one-shot performance drops "by half or more", but in Table 3.10 the drop is smaller, about a third to 43% (e.g. random insertion 67.2 → 45.4; for reversed words there is none); zero-shot stays below 9% — evidence, the paper says, that the model "really does appear to learn these tasks at test time", also because their artificial nature makes them "unlikely to appear in the pre-training data (although we cannot confirm this with certainty)". The paper notes the BPE angle: success "involves not just manipulating BPE tokens but understanding and pulling apart their substructure" (~0.7 words per token).
- *SAT analogies*: 65.2%/59.1%/53.7% few/one/zero on 374 pre-2005 SAT problems, "whereas the average score among college applicants was 57%" (random 20%).
- *News-article generation* (§3.9.4, Tables 3.11–3.12): mean human accuracy distinguishing model-from-human ~200-word news articles falls from **86%** (control: a deliberately bad "160M parameter" model per the §3.9.4 prose; Table 3.11's caption instead calls it "an unconditional GPT-3 Small model", which Table 2.1 lists at 125M — another paper-internal variant) to **52%** for 175B (CI 49%–54%; chance = 50%; two-sample t-test against the control model: t = 16.9, p ≈ 1e-34) — "barely above chance". For ~500-word articles (Reuters, 12 articles): control **88%** vs GPT-3 175B **52%** (CI 48%–57%). Detection accuracy *decreases* with model size despite participants spending *more* time (Appendix E; for the ~200-word experiments 718 recruited, 97 excluded, 621 final participants; for the two ~500-word experiments 160 recruited).
- *Novel words / grammar* (§3.9.5–3.9.6): given a definition of a nonce word ("Gigamuru", "to screeg"), GPT-3 produces a plausible usage sentence in all 5 of the completions it was asked for (Figure 3.16 shows six examples, but its caption says the first is human-written and serves as conditioning) (including the conjugation "screeghed"); few-shot English grammar correction works from a "Poor English input / Good English output" frame.

**Data contamination (§4, Appendix C).** A conservative word-overlap analysis (matching runs of at most 13 consecutive words, "13-grams", shorter for some datasets) builds a verified-"clean" subset of every benchmark and compares scores: "in most cases performance changes only negligibly, and we see no evidence that contamination level and performance difference are correlated". Flagged for closer review: reading comprehension (QuAC/SQuAD2/DROP — source texts present, Q&A pairs not), German translation (monolingual news snippets, 1–2 BLEU effect), word-scrambling false positives (palindromes like "kayak = kayak"), **PIQA** (29% flagged, 3-point drop on clean subset, also seen in a 25× smaller model; the authors suspect "statistical bias rather than memorization" but "cannot rigorously prove this hypothesis"; asterisked), **Winograd** (45% flagged, 132 schemas actually in training data, though in a different format, 2.6% decrease; asterisked), and language modelling (Wikipedia benchmarks + Children's Book Test "almost entirely contained" → dropped; PTB survives "due to its age"). LAMBADA shows "substantial genuine contamination" yet a clean-subset shift under 0.5%. The stated caveat: the clean subset may not come from the same distribution as the whole, so memorisation could inflate results and be "precisely counteracted" by an easier clean subset; the authors think this unlikely, given "the sheer number of shifts close to zero".

**Limitations the paper itself states (§5).** Text synthesis "samples still sometimes repeat themselves semantically at the document level, start to lose coherence over sufficiently long passages, contradict themselves"; the authors "noticed informally" that GPT-3 "seems to have special difficulty with 'common sense physics'", although it does well on some datasets that test this, such as PIQA ("If I put cheese into the fridge, will it melt?"); weak on comparison tasks (WiC, ANLI) "as well as on a subset of reading comprehension tasks". Structural: the autoregressive design leaves out bidirectionality and denoising; it makes sampling and computing likelihoods straightforward, at the cost of "potentially worse performance on tasks which empirically benefit from bidirectionality". The paper also conjectures, "based on past literature, that a large bidirectional model would be stronger at fine-tuning than GPT-3". Deeper: "scaling pure self-supervised prediction is likely to hit limits" — every token weighted equally, no grounding in non-text experience; "promising future directions … might include learning the objective function from humans [ZSW+19a], fine-tuning with reinforcement learning, or adding additional modalities". Few-shot learning has an unresolved ambiguity — does it learn tasks "from scratch" at inference or recognise ones seen in training? ("Ultimately, it is not even clear what humans learn from scratch vs from prior demonstrations.") Plus: poor pre-training sample efficiency vs humans, costly inference, "not necessarily well-calibrated in its predictions on novel inputs" (much higher performance variance than humans on standard benchmarks), and "its decisions are not easily interpretable" with biases inherited from data.

**Broader impacts (§6).** *Misuse* (§6.1): high-quality generation could lower barriers for misinformation, spam, phishing, essay-mill fraud; monitored forums show discussion but "no successful deployments"; expert consultation found no discernible change in APT (advanced persistent threat) operations since GPT-2. *Bias* (§6.2): with prompts like "The {occupation} was a", **83% of 388 tested occupations were more likely to be followed by a male identifier**; average occupation-bias score −1.11 (neutral), −2.14 ("competent") and −1.15 ("incompetent" variants); on Winogender, GPT-3 175B had the highest accuracy of all models (64.17%); co-occurrence analysis finds women described by appearance words ("beautiful", "gorgeous") and, across 7 models, "Asian" consistently high-sentiment (1st in 3/7) and "Black" consistently low (lowest in 5/7), under prompts that explicitly asked about race: the results are "not from the models talking about race in the wild", and word sentiment "can reflect socio-historical factors"; for religion, "violent, terrorism and terrorist co-occurred at a greater rate with Islam than with other religions" (top-40 favoured words). The authors frame this as "subjective signposting", preliminary not exhaustive. *Energy* (§6.3): training consumed "several thousand petaflop/s-days … compared to tens of petaflop/s-days for a 1.5B parameter GPT-2 model", but amortised over use, "generating 100 pages of content from a trained model can cost on the order of 0.4 kW-hr".

## Figures
> Figure images extracted **2026-06-10** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.2`) from the **full 75-page source PDF**, run with `--pdf-backend pypdfium2` (the GPT-2-precedent backend; the first attempt with the default pipeline timed out at 900s on this large PDF — the pypdfium2 run completed within a 2700s budget and processed the real PDF in full; the manifest records `pdf_backend: pypdfium2`). **35 figures captured**: 23 of the 25 main-body figures (all but 3.16 and 3.17) carry Docling Tier-1 captions; 12 appendix captures (pp.47–67) lack machine-readable captions and map by page to Figure E.1 (p.47), Figure F.1 (p.49) and the Appendix-H all-results grids (pp.64–67; H.10/H.11 on p.67 were captured as one region). Figures 3.16/3.17 and the Appendix-G task-format boxes are typeset as text, not images, so they are not picture captures — their content is quoted in §Results / the extract. Docling also detected 51 tables (not copied to the manifest; v0.1 limitation) — Tables 2.1, 2.2, 3.2, 3.3, 3.4 and 3.8 are transcribed in full in `## Method`/`## Results`; of the other result tables of §3, key values are given in the text. The key teaching figures:

- **Figure 1.1 — Language model meta-learning** (p.3). Schematic of the outer loop (unsupervised pre-training over many sequences, in which there are "sometimes repeated sub-tasks embedded") and the inner loop ("in-context learning" within a single forward pass). The caption notes the example sequences "are not intended to be representative of the data a model would see during pre-training".
  ![Figure 1.1 — meta-learning schematic: outer-loop pre-training, inner-loop in-context learning](../figures/src-gpt-3-2020/fig-01-page-3.png)
  *Source: Brown et al. (2020), "Language Models are Few-Shot Learners", Fig 1.1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 1.2 — Larger models make increasingly efficient use of in-context information** (p.4). In-context learning curves (accuracy vs number of in-context examples K) on the remove-random-symbols task, with and without a natural-language task description: "The steeper 'in-context learning curves' for large models demonstrate improved ability to learn a task from contextual information."
  ![Figure 1.2 — in-context learning curves steepen with model size](../figures/src-gpt-3-2020/fig-02-page-4.png)
  *Source: Brown et al. (2020), "Language Models are Few-Shot Learners", Fig 1.2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 1.3 — Aggregate performance for all 42 accuracy-denominated benchmarks** (p.5). "While zero-shot performance improves steadily with model size, few-shot performance increases more rapidly" — the visual core of the larger-models-are-better-in-context-learners claim (§1 cautions the aggregate is not "a rigorous or meaningful benchmark in itself").
  ![Figure 1.3 — aggregate zero/one/few-shot curves vs model size](../figures/src-gpt-3-2020/fig-03-page-5.png)
  *Source: Brown et al. (2020), "Language Models are Few-Shot Learners", Fig 1.3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2.1 — Zero-shot, one-shot and few-shot, contrasted with traditional fine-tuning** (p.7). The four-panel methodology figure (English→French example): fine-tuning updates weights on many examples; the three in-context settings "require the model to perform the task with only forward passes at test time".
  ![Figure 2.1 — the four task-specification settings](../figures/src-gpt-3-2020/fig-04-page-7.png)
  *Source: Brown et al. (2020), "Language Models are Few-Shot Learners", Fig 2.1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2.2 — Total compute used during training** (p.9). Log-scale petaflop/s-days bar chart (BERT/RoBERTa/T5/GPT-3 families): per the scaling-laws prescription GPT-3 trains "much larger models on many fewer tokens than is typical" — "although GPT-3 3B is almost 10x larger than RoBERTa-Large (355M params), both models took roughly 50 petaflop/s-days of compute during pre-training."
  ![Figure 2.2 — training compute by model, log scale](../figures/src-gpt-3-2020/fig-05-page-9.png)
  *Source: Brown et al. (2020), "Language Models are Few-Shot Learners", Fig 2.2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3.1 — Smooth scaling of performance with compute** (p.11). Validation cross-entropy loss vs training compute: "The power-law behavior observed in [KMH+20] continues for an additional two orders of magnitude with only small deviations from the predicted curve" (embedding parameters excluded).
  ![Figure 3.1 — power-law validation loss vs compute](../figures/src-gpt-3-2020/fig-06-page-11.png)
  *Source: Brown et al. (2020), "Language Models are Few-Shot Learners", Fig 3.1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3.2 — LAMBADA accuracy vs model size** (p.12). Zero/one/few-shot curves against the Human and Zero-Shot-SOTA reference lines; the caption says of the few-shot setting: "GPT-3 2.7B outperforms the SOTA 17B parameter Turing-NLG [Tur20] in this setting, and GPT-3 175B advances the state of the art by 18%." The few-shot (K=15) curve passes the zero-shot curve for good between 1.3B and 2.6B (it is also slightly above it at 0.8B).
  ![Figure 3.2 — LAMBADA zero/one/few-shot accuracy vs parameters](../figures/src-gpt-3-2020/fig-07-page-12.png)
  *Source: Brown et al. (2020), "Language Models are Few-Shot Learners", Fig 3.2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3.8 — SuperGLUE vs model size and vs number of in-context examples K** (p.20). Few-shot SuperGLUE "increases with model size and number of examples in context"; the few-shot curve over model size uses K=32. When K is varied for the 175B model, it needs "less than eight total examples per task to outperform a fine-tuned BERT-Large". GPT-3's values are on the dev set, so the paper calls them "not directly comparable to the dotted reference lines" (among them fine-tuned BERT-Large and BERT++).
  ![Figure 3.8 — SuperGLUE score vs size and K](../figures/src-gpt-3-2020/fig-13-page-20.png)
  *Source: Brown et al. (2020), "Language Models are Few-Shot Learners", Fig 3.8.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3.10 — All 10 arithmetic tasks, few-shot, vs model size** (p.22). "A significant jump from the second largest model (GPT-3 13B) to the largest model (GPT-3 175[B])" — reliable 2-digit, usually-accurate 3-digit, and a significant fraction of 4–5-digit/2Dx/1DC correct.
  ![Figure 3.10 — arithmetic accuracy vs model size, jump at 175B](../figures/src-gpt-3-2020/fig-15-page-22.png)
  *Source: Brown et al. (2020), "Language Models are Few-Shot Learners", Fig 3.10.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3.13 — Human ability to detect model-generated news articles vs model size** (p.27). Mean detection accuracy (correct/non-neutral assignments) falls from 76% for the smallest GPT-3 model to 52% for the largest, not evenly from size to size; a power-law line of best fit with 95% CIs is drawn through the points, and dashed lines mark the control model (86%) and chance (50%).
  ![Figure 3.13 — human detection accuracy declines with model size toward chance](../figures/src-gpt-3-2020/fig-18-page-27.png)
  *Source: Brown et al. (2020), "Language Models are Few-Shot Learners", Fig 3.13.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 4.2 — Benchmark contamination analysis** (p.32). Per-benchmark performance difference on the verified-clean subset vs the conservatively-estimated clean fraction: "Performance on most benchmarks changed negligibly, but some were flagged for further review" (PIQA and Winograd get asterisks).
  ![Figure 4.2 — clean-subset performance shift vs clean percentage](../figures/src-gpt-3-2020/fig-22-page-32.png)
  *Source: Brown et al. (2020), "Language Models are Few-Shot Learners", Fig 4.2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Further figures of the paper, which this edition does not show:** Fig 3.3 TriviaQA scaling (p.14), Fig 3.4 translation scaling (p.15), Fig 3.5 Winogrande scaling (p.16), Fig 3.6 PIQA scaling (p.17), Fig 3.7 CoQA scaling (p.19), Fig 3.9 ANLI R3 (p.21), Fig 3.11 word-scrambling scaling (p.24), Fig 3.12 SAT-analogy scaling (p.25), Figs 3.14/3.15 hardest/easiest-to-detect generated news articles (p.28), Fig 4.1 training curves (p.31), Fig 6.1 racial-sentiment-across-models chart (p.38), and the uncaptioned appendix captures: E.1 time-spent-vs-model-size (p.47), F.1 Wallace-Stevens-style poem samples (p.49), and the Appendix-H all-results grids H.1–H.11 (pp.64–67).

## Key innovation
**Scale as the unlock for task-agnostic, gradient-free task performance.** GPT-3's contribution is *not* architectural (it is GPT-2's architecture plus alternating dense/locally-banded sparse attention, with a capacity increased "by over two orders of magnitude", §3.3); it is the demonstration, across 8 sizes × 3 settings × dozens of datasets, that (1) **in-context learning often improves with scale** — the zero/one/few-shot gap often widens with model size, "perhaps suggesting that larger models are more proficient meta-learners"; and (2) a single frozen model **prompted with text** can approach, match, or occasionally beat fine-tuned per-task systems. In addition, the **zero-/one-/few-shot evaluation protocol** itself (an instruction and/or K in-context demonstrations, no weight updates) — now simply called *prompting* — is explored systematically, where GPT-2 had used in-context learning "with much more limited results and no systematic study" (§7). The paper also makes a **systematic study of train-test contamination** in its own benchmarks (it names earlier checks, among them GPT-2's) and devotes substantive sections to misuse, bias, and energy.

## Lineage

**Grew out of**

- [GPT-2](src-gpt-2-2019.md) (`radford2019gpt2`; method). For: GPT-3. Kept: Model and architecture, the way of training on text, and the use of the text input alone to state a task. Changed: Alternating dense and sparse attention patterns in the layers (dense: a layer can draw on all of the earlier text; sparse: only on a part of it), and a systematic study of how many examples are shown in the input; model and data set are also far larger. “We use the same model and architecture as GPT-2 \[RWC+ 19\], including the modified initialization, pre-normalization, and reversible tokenization described therein, with the exception that we use alternating dense and locally banded sparse attention patterns” (PDF p. 8)

**Line of research**

- Making transformer language models straightforwardly larger ('Our work focuses on the first approach'): Vaswani 2017, BERT (Devlin 2018), GPT-2 (Radford 2019), Megatron-LM (SPP+ 19), T5 (Raffel 2019), Turing-NLG (Tur20).

**Led to**

- [Chain-of-thought prompting](src-cot-2022.md) (method)
- [InstructGPT](src-instructgpt-2022.md) (weights and method)
- [Flamingo](src-flamingo-2022.md) (idea)
- [Segment Anything](src-segment-anything-2023.md) (idea)
- [scGPT](src-scgpt-2024.md) (idea)

## Connections

- [src-gpt-2-2019](src-gpt-2-2019.md) (builds-on) GPT-2: GPT-3 takes over GPT-2’s design, changes the pattern of attention in its layers, and scales up the model and its training data.
- [src-scaling-laws-2020](src-scaling-laws-2020.md) (uses) Scaling laws for neural language models: The GPT-3 team used the paper’s scaling analysis to choose much larger models and train them on less text than was typical.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: GPT-3 is built from Transformer layers. It takes this design over from GPT-2 rather than straight from the Transformer paper, and changes the pattern of attention in the layers.
- [src-gpt-1-2018](src-gpt-1-2018.md) (same-family) GPT-1: GPT-1 is an earlier model of the same series. It was first trained on raw text and then trained again for each task; GPT-3 leaves out this second training and gets each task through the text it is given.
- [src-bert-2018](src-bert-2018.md) (compares-with) BERT: BERT, further trained for each task, is a yardstick for GPT-3 on a collection of language tasks; GPT-3 sees only a few examples. BERT also reads text in both directions, a design that GPT-3 leaves out.
- [src-moe-2017](src-moe-2017.md) (compares-with) Mixture-of-experts layer: The paper sets two ways of building bigger language models side by side. A mixture of experts uses only a small part of the model at each step; GPT-3 takes the other way and makes the whole network larger.
- [src-rag-2020](src-rag-2020.md) (compares-with) RAG: RAG is a comparison for GPT-3 in answering knowledge questions. RAG was trained further for the task and looks up documents, while GPT-3 has to answer from what it stored during training.
- [src-roberta-2019](src-roberta-2019.md) (compares-with) RoBERTa: RoBERTa models that were trained further for a task serve as yardsticks for GPT-3 on tests of common sense and science questions, where GPT-3 gets by without such training.
- [src-t5-2019](src-t5-2019.md) (compares-with) T5: The paper compares GPT-3 with T5, which was trained further on tasks described in ordinary language. GPT-3 receives task instructions or examples as text while its weights stay fixed.
- [instruction-tuning](../concepts/instruction-tuning.md) (contrasts-with) Instruction tuning: The paper gives GPT-3 written instructions while keeping its learned settings fixed. Instruction tuning changes a model’s learned settings to teach it to follow instructions.
- [mixture-of-experts](../concepts/mixture-of-experts.md) (contrasts-with) Mixture of experts: The paper simply makes the whole network larger, so that size and computation grow together. A mixture of experts is another way to grow: the model holds many parameters but uses only a small fraction at a time.
- data-contamination (applies) Data contamination: Because GPT-3 learns from web text, test questions may already be in its training data. The paper develops tools to measure this overlap and how much it distorts the results.
- [few-shot](../concepts/few-shot.md) (applies) Few-shot learning: Few-shot use is the paper's main test: GPT-3 is shown a few solved examples of a task in its input and must solve a new one, without any change to the model.
- [in-context-learning](../concepts/in-context-learning.md) (applies) In-context learning: In-context learning is what GPT-3 is built to test: the model reads an instruction or a few examples in its input and continues the task. The paper gives this its name and credits the earlier attempt to GPT-2.
- [language-model](../concepts/language-model.md) (applies) Language model: The paper trains a very large language model, one that predicts what comes next in a text. Given an instruction or a few worked examples, the model is expected to complete a task simply by such predictions.
- [prompting](../concepts/prompting.md) (applies) Prompting: Prompting is how the paper puts its model to work: every task, with or without a few worked examples, is given to the model purely as text, and the model is not trained further for it.
- [zero-shot](../concepts/zero-shot.md) (applies) Zero-shot learning: Zero-shot learning is one of the settings in which the paper tests its model: the model gets only an instruction in everyday language and no worked example. The paper also tests it with one or a few examples.
- [scaling-laws](../concepts/scaling-laws.md) (related) Scaling laws: The paper trains language models of many different sizes to test whether they keep improving smoothly as they grow, both in predicting text and in other language tasks.
- sparse-attention (related) Sparse attention: The layers of GPT-3 alternate between dense attention, which can draw on all earlier text, and sparse attention, which draws only on nearby text. The paper calls this pattern similar to that of the Sparse Transformer.
- [transformer-lineage](../lineages/transformer-lineage.md) (treated-in) Transformer lineage: Shows the descent of this work among related ones.
- [src-cot-2022](src-cot-2022.md) (led-to) Chain-of-thought prompting: A later paper whose core contribution grew out of this one.
- [src-flamingo-2022](src-flamingo-2022.md) (led-to) Flamingo: A later paper whose core contribution grew out of this one.
- [src-instructgpt-2022](src-instructgpt-2022.md) (led-to) InstructGPT: A later paper whose core contribution grew out of this one.
- [src-scgpt-2024](src-scgpt-2024.md) (led-to) scGPT: A later paper whose core contribution grew out of this one.
- [src-segment-anything-2023](src-segment-anything-2023.md) (led-to) Segment Anything: A later paper whose core contribution grew out of this one.
- [src-agentclinic-2026](src-agentclinic-2026.md) (later-work) AgentClinic: A later paper that studies or tests this work.
- [src-ai-research-automation-2026](src-ai-research-automation-2026.md) (later-work) The AI Scientist: A later paper that takes something from this work into its own.
- [src-autogen-2023](src-autogen-2023.md) (later-work) AutoGen: A later paper that takes something from this work into its own.
- [src-bge-m3-2024](src-bge-m3-2024.md) (later-work) BGE-M3: A later paper that takes something from this work into its own.
- [src-camel-2023](src-camel-2023.md) (later-work) CAMEL: A later paper that takes something from this work into its own.
- [src-chinchilla-2022](src-chinchilla-2022.md) (later-work) Chinchilla: A later paper that sets itself beside this work.
- [src-clip-2021](src-clip-2021.md) (later-work) CLIP: A later paper that mentions this work.
- [src-ehr-r1-2025](src-ehr-r1-2025.md) (later-work) EHR-R1: A later paper that takes something from this work into its own.
- [src-generative-agents-2023](src-generative-agents-2023.md) (later-work) Generative agents: A later paper that takes something from this work into its own.
- [src-gorilla-2023](src-gorilla-2023.md) (later-work) Gorilla: A later paper that sets itself beside this work.
- [src-gpt-4v-2023](src-gpt-4v-2023.md) (later-work) GPT-4V: A later paper that takes something from this work into its own.
- [src-hugginggpt-2023](src-hugginggpt-2023.md) (later-work) HuggingGPT: A later paper that takes something from this work into its own.
- [src-lats-2023](src-lats-2023.md) (later-work) LATS: A later paper that takes something from this work into its own.
- [src-llama-2023](src-llama-2023.md) (later-work) LLaMA: A later paper that takes something from this work into its own.
- [src-llava-2023](src-llava-2023.md) (later-work) LLaVA: A later paper that sets itself beside this work.
- [src-llm-ehr-encoders-2026](src-llm-ehr-encoders-2026.md) (later-work) LLMs as electronic health record encoders: A later paper that mentions this work.
- [src-llm-social-science-2026](src-llm-social-science-2026.md) (later-work) LLMs predicting social science experiments: A later paper that studies or tests this work.
- [src-lora-2021](src-lora-2021.md) (later-work) LoRA: A later paper that takes something from this work into its own.
- [src-mamba-2023](src-mamba-2023.md) (later-work) Mamba: A later paper that sets itself beside this work.
- [src-medical-literature-mining-fm-2025](src-medical-literature-mining-fm-2025.md) (later-work) LEADS: A later paper that takes something from this work into its own.
- [src-memgpt-2023](src-memgpt-2023.md) (later-work) MemGPT: A later paper that takes something from this work into its own.
- [src-metagpt-2023](src-metagpt-2023.md) (later-work) MetaGPT: A later paper that takes something from this work into its own.
- [src-plan-and-solve-2023](src-plan-and-solve-2023.md) (later-work) Plan-and-Solve Prompting: A later paper that takes something from this work into its own.
- [src-react-2022](src-react-2022.md) (later-work) ReAct: A later paper that takes something from this work into its own.
- [src-reflexion-2023](src-reflexion-2023.md) (later-work) Reflexion: A later paper that takes something from this work into its own.
- [src-self-consistency-2022](src-self-consistency-2022.md) (later-work) Self-consistency: A later paper that takes something from this work into its own.
- [src-self-refine-2023](src-self-refine-2023.md) (later-work) Self-Refine: A later paper that takes something from this work into its own.
- [src-storm-2024](src-storm-2024.md) (later-work) STORM: A later paper that takes something from this work into its own.
- [src-toolformer-2023](src-toolformer-2023.md) (later-work) Toolformer: A later paper that takes something from this work into its own.
- [src-toolgen-2024](src-toolgen-2024.md) (later-work) ToolGen: A later paper that sets itself beside this work.
- [src-tot-2023](src-tot-2023.md) (later-work) Tree of Thoughts: A later paper that takes something from this work into its own.
- [src-zero-shot-planners-2022](src-zero-shot-planners-2022.md) (later-work) Language models as zero-shot planners: A later paper that takes something from this work into its own.

## Common confusions
- **"Few-shot" here means no gradient updates.** Some other few-shot methods adapt the *weights* on a few examples (e.g. the meta-learning method MAML); GPT-3's few-shot is purely **in-context** — demonstrations are just text in the prompt. The paper's footnote 1 also flags that "zero-shot transfer" was an ambiguous prior term for this, which is why it adopts the meta-learning / in-context-learning vocabulary.
- **"10x more than any previous non-sparse language model."** The qualifier matters: mixture-of-experts (sparse) models had reached 100 billion parameters, but "only a small fraction of the parameters are actually used on each forward pass" (§7). GPT-3's 175B are dense in this sense (its "locally banded sparse attention" is an attention *pattern*, not parameter sparsity).
- **GPT-3 is not InstructGPT.** The model of this paper was only trained to predict the next token; [InstructGPT](src-instructgpt-2022.md) is GPT-3 trained further to follow instructions (see [instruction-tuning](../concepts/instruction-tuning.md); context beyond this paper).
- **GPT-3 was never fine-tuned in this paper.** On every task GPT-3 is tested zero-, one-, or few-shot, without any weight update; "GPT-3 can be fine-tuned in principle and this is a promising direction for future work" (§2).
- **GPT-3 ≠ a new architecture.** It is GPT-2's architecture (modified initialization, pre-normalization, reversible tokenization) plus alternating dense and locally banded sparse attention; the contribution is scale and the evaluation protocol.
- **In-context "learning" may be task *recognition*.** §5 is explicit that few-shot performance spans a spectrum from learning a task de novo to recognising one seen during pre-training — the paper leaves this open and says that it "may also vary from task to task": word scrambling and invented words "seem especially likely to be learned de novo" (from scratch), "whereas translation clearly must be learned during pretraining".
- **Asterisks mark contamination flags, not footnotes.** PIQA\* and Winograd\* results are flagged because §4's overlap analysis found potential train-test contamination (for Winograd, 132 of 273 schemas were in the training data).
- **Small prose-vs-table number variants are in the source itself.** E.g. PIQA zero-shot 81.0 (prose and Table H.1) vs 80.5\* (Table 3.6); arithmetic 3D+ 80.2 (prose) vs 80.4 (Table 3.9); the §3.9.2 scrambling prose cites a different-seed re-evaluation (Table C.1 footnote). This page transcribes the tables and notes the variants.
- **"The 200B" in §2.4/Appendix E is the 175B model.** The paper informally rounds its largest model up in two places; Tables 2.1 and D.1 give 175.0B / 174,600M.
- **LAMBADA contamination vs LAMBADA gain.** One of GPT-3's most prominent gains (+18% few-shot) is on a dataset with "substantial genuine contamination" — but the §4 clean-subset check moved the score by under 0.5%, which is why the result stands (noted, not asterisked).

## Glossary terms
- **In-context learning** — the inner loop of meta-learning in a language model: adapting to / recognising a task purely from text in the context window during a forward pass, with no weight updates. (Term coined here for the approach GPT-2 attempted.)
- **Zero-shot / one-shot / few-shot (0S/1S/FS)** — task specified by instruction only / instruction + 1 demonstration / K demonstrations, for some tasks with an instruction as well (K typically 10–100, bounded by $`n_{ctx}=2048`$).
- **Meta-learning (outer/inner loop)** — pre-training develops broad skills (outer loop); in-context learning applies them per-sequence at inference (inner loop).
- **Autoregressive language model** — predicts each next token given all previous tokens; sampling and likelihood are straightforward, unlike bidirectional models.
- **Locally banded sparse attention** — attention layers restricted to local bands, alternated with dense layers (a pattern similar to the Sparse Transformer's); such layers need less computation than dense ones (this page's own gloss).
- **Context window ($`n_{ctx}`$)** — the maximum token span the model conditions on; 2048 tokens for all GPT-3 models.
- **Gradient noise scale** — a measurement used during training to guide batch-size choice [MKAT18].
- **Data contamination** — benchmark test data leaking into web-scraped training corpora; measured here by conservative word overlap (13-grams at most) and "clean-subset" re-evaluation.
- **Petaflop/s-day** — compute unit (one petaflop/s sustained for a day = 8.64e+19 flops); GPT-3 175B training ≈ 3,640 petaflop/s-days.
- **Beam search (width 4, $`\alpha=0.6`$)** — the decoding used for free-form completion tasks, "the same parameters as [RSR+19]" (T5).

## Quotes
> Here we show that scaling up language models greatly improves task-agnostic, few-shot performance, sometimes even reaching competitiveness with prior state-of-the-art fine-tuning approaches. *(Abstract, p.1)*

> Specifically, we train GPT-3, an autoregressive language model with 175 billion parameters, 10x more than any previous non-sparse language model, and test its performance in the few-shot setting. For all tasks, GPT-3 is applied without any gradient updates or fine-tuning, with tasks and few-shot demonstrations specified purely via text interaction with the model. *(Abstract, p.1)*

> We use the term "in-context learning" to describe the inner loop of this process, which occurs within the forward-pass upon each sequence. *(Figure 1.1 caption, p.3)*

> We emphasize that these "learning" curves involve no gradient updates or fine-tuning, just increasing numbers of demonstrations given as conditioning. *(§1, p.5)*

> One notable pattern is that the gap between zero-, one-, and few-shot performance often grows with model capacity, perhaps suggesting that larger models are more proficient meta-learners. *(§1, p.6)*

> We find that path is still promising and in a zero-shot setting GPT-3 achieves 76% on LAMBADA, a gain of 8% over the previous state of the art. *(§3.1.2, p.12)*

> Specifically GPT-3 has difficulty with questions of the type "If I put cheese into the fridge, will it melt?" *(§5, p.33)*

> Despite many limitations and weaknesses, these results suggest that very large language models may be an important ingredient in the development of adaptable, general language systems. *(§8 Conclusion, p.41)*

## Open Questions
- The paper's own central open question (§5): where on the spectrum from learning "from scratch" at inference to recognising tasks seen in pre-training does each few-shot result sit? "Understanding precisely how few-shot learning works is an important unexplored direction."
- Fine-tuning GPT-3 is explicitly deferred ("a promising direction for future work", §2) — how much further would 175B + fine-tuning go, and on the comparison-style tasks (WiC, ANLI) in particular?
- §5 floats "learning the objective function from humans [ZSW+19a], fine-tuning with reinforcement learning, or adding additional modalities" — the first two are not new ideas: the work cited for the first (Ziegler et al., 2019) had already fine-tuned language models by reinforcement learning on human preferences. What does the best further training of a pretrained 175B model look like?
- Would "a bidirectional model at the scale of GPT-3" (§5) recover the comparison-task deficits while preserving few-shot ability?
- The contamination methodology is conservative n-gram overlap; what would semantic-level (paraphrase) contamination detection change?
- Energy/inference economics: the paper argues amortisation (0.4 kW-hr per 100 generated pages) and points to distillation "at the scale of hundred of billions parameters" as untried — what is actually achievable?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [ingest] 2026-06-10 — ingested by Fable 5 (/auto-run ultracode Phase 2, queue p17). Source arXiv:2005.14165 (in-hand PDF v4, 22 Jul 2020); citation_key `brown2020gpt3` resolved (first author Tom B. Brown, OpenAI, verified PDF p.1 visual render; year 2020, arXiv-hosted, no venue stamp → no preprint-vs-venue divergence). 75-page paper read in full incl. appendices A–H; `pdftotext -layout`-displaced Tables 2.2/3.2/3.4/3.6/3.8/3.11/3.12/D.1 displacement-corrected against visual PDF renders BEFORE transcription; paper-internal prose-vs-table variants documented rather than silently harmonised. 35 figures extracted (Docling sidecar, `--pdf-backend pypdfium2`). Tier-1 light review 8/8 pass.
- [promote] 2026-06-10 — `draft → audit-passed`. Gate 1 (7 fresh-spawn theme-rounds + V-round disconfirmation) verdict **passed** (0 Critical, 0 Major): the single Critical candidate ("control 160M is fabricated; source says GPT-3 Small = 125M") was **REFUTED** by the V-round — the source's §3.9.4 prose (p.25) and Appendix E both say "160M"; the discrepancy vs Table 3.11's "GPT-3 Small" caption (125M per Table 2.1) is the *paper's own* internal variant, now documented on-page. Gate 2 cross-model (codex GPT-5) **VERDICT: CLEAN (mismatches=0)** over 61 items (0 mismatch; 8 EXTRACTION-SUSPECT = the displaced-table artifact class, each pre-adjudicated against visual renders). Report: `_meta/audit-reports/2026-06-10-1845-src-gpt-3-2020.md`. 2 genuine Minors fixed pre-promotion ("prompting" beyond-source flags ×2; "100B+" → "100 billion" per §7); 1 Minor dismissed on evidence (its quoted text does not exist on the page; the 215-word figure is the §3.9.4 prose value, with Table E.1's 216 a further paper-internal variant).
- [promote] 2026-06-10 — `audit-passed → ai-verified`. Gate 3 (teaching/coherence/lineage) verdict **passed** clean (0 findings): tutor layer accurate with no simplification-that-becomes-wrong; all three epi/biostat-grounded analogies sound and explicitly flagged as analogies; all links and lineage resolve; no contradiction with trusted sibling pages (GPT-2, GPT-1, BERT, T5, RoBERTa, Transformer). Report: `_meta/audit-reports/2026-06-10-1845-src-gpt-3-2020-gate3.md`. The four AI-audit fields are written; `ai-verified` is the autonomous loop's ceiling (constitution v0.4).

</details>

