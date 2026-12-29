---
title: "Visual instruction tuning (LLaVA)"
type: source
tags: [LLaVA, LMM, multimodal, vision-language, instruction-tuning, visual-instruction-tuning, GPT-4, CLIP, Vicuna, ScienceQA, NLP, CV]
created: 2026-06-16
last_updated: 2026-12-29
status: cross-verified
sources: [liu2023llava]
citation_key: liu2023llava
arxiv_id: "2304.08485"
year: 2023
category: multimodal
architecture_family: transformer  # LLaVA = a frozen CLIP ViT-L/14 vision encoder (a Transformer) + a single trainable linear projection + the Vicuna LLM (a Transformer decoder); the contribution and the parameter bulk are transformer-based. The vision encoder is a frozen feature extractor, not a co-equal jointly-trained CNN tower (same reasoning as the Flamingo / DALL-E pages).
paradigm: multimodal  # an end-to-end-trained large multimodal model (LMM), trained by autoregressive instruction-tuning on GPT-4-generated vision-language instruction data. "multimodal" marks the cross-modal vision-language character (cf. the BLIP / Flamingo pages); the underlying training objective is generative (autoregressive next-token), the alternative reading.
task: visual-instruction-following
venue: "NeurIPS 2023"
key_innovation: "Introduces visual instruction tuning — using language-only GPT-4 to generate 158K multimodal instruction-following examples from COCO image annotations (captions + bounding boxes), then training LLaVA, a simple end-to-end large multimodal model that connects a frozen CLIP ViT-L/14 vision encoder to the Vicuna LLM through a single trainable linear projection, via a two-stage procedure (feature-alignment pre-training, then end-to-end instruction fine-tuning) — yielding strong multimodal chat ability and, when fine-tuned on ScienceQA instead and ensembled with GPT-4, a new state of the art (92.53%) there."
lineage: [chiang2023vicuna, touvron2023llama]
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Visual instruction tuning (LLaVA) (2023)

## TL;DR
LLaVA (**L**arge **L**anguage **a**nd **V**ision **A**ssistant) extends **instruction tuning** — a recipe that helped to turn base LLMs into ChatGPT-style assistants — into the **vision-language** world; its authors call it "the first attempt" to do so. *(Context, not from the paper: MultiInstruct, arXiv 2212.10773, had applied instruction tuning to multimodal tasks in December 2022.)* Its two ideas are: (1) a **data trick** — use *language-only* GPT-4 (which cannot see images) to turn ordinary image annotations (captions + bounding-box coordinates) into 158K multimodal "instruction-following" examples (questions and answers *about* images); and (2) a **deliberately simple model** — bolt a frozen [CLIP](src-clip-2021.md) vision encoder onto the **Vicuna** LLM through just **one trainable linear layer**, then fine-tune end-to-end on that generated data. The result is a multimodal chatbot with surprisingly good visual reasoning. In a separate fine-tuning run, on the questions of the ScienceQA benchmark itself, LLaVA reaches 90.92% accuracy there, and a new state-of-the-art **92.53%** when ensembled with GPT-4. The authors also built two evaluation sets, called "LLaVA-Bench", and released the generated instruction data, the code, the model checkpoints and a visual chat demo. (Later context, not from the paper: many open multimodal language models that followed took this design as their starting point.)

## 🎓 For the newcomer

- **Intuition.** By early 2023, two recipes worked separately. In language, *instruction tuning* (fine-tuning an LLM on lots of "instruction → good answer" examples, as in InstructGPT/ChatGPT and the open Alpaca/Vicuna effort) had turned raw text-predictors into helpful assistants. In vision-language, models could caption or score images, but they followed user *instructions* poorly. LLaVA asks: can we just *instruction-tune a model that can also see*? The obstacle is data — there was little data of the kind "look at this image and follow this instruction". LLaVA's clever workaround: the version of GPT-4 that the authors could use as a teacher took in **only text**, so they describe each image to it *in words* — the **captions** that come with the image plus the list of **object bounding boxes** (each box is four numbers giving an object's location) — and ask GPT-4 to invent rich questions and answers about the scene. GPT-4 never sees the picture, but from the symbolic description it writes conversations, detailed descriptions, and multi-step reasoning. That becomes the training data. The model itself is intentionally minimal: take a frozen, already-good image encoder (CLIP's vision tower), pass its output through a single **linear projection** so the image becomes a sequence of "tokens" the language model can read, and let the **Vicuna** language model do the rest. Train in two stages — first teach only the little projection layer to line images up with the LLM's word space, then fine-tune the projection *and* the LLM together on the instruction data.
- **Prerequisites**: [CLIP](src-clip-2021.md) (LLaVA's frozen vision encoder is CLIP's ViT-L/14 image tower), [the Transformer](src-transformer-2017.md) (the substrate of both the vision encoder and the Vicuna LLM), [GPT-3](src-gpt-3-2020.md) and **instruction tuning** (the language-side paradigm LLaVA ports — InstructGPT/ChatGPT, and the open Alpaca/Vicuna LLaMA-based assistants, descend from this), [language modelling](../concepts/language-model.md) (the autoregressive next-token objective LLaVA trains with), [fine-tuning](../concepts/fine-tuning.md) (training a ready-trained network further) and **frozen pretrained parts** (reusing a network without changing its weights), **knowledge distillation** in a loose sense (here GPT-4 acts as a "teacher" that generates training data for another model, the student).
- **Analogy** (grounded in epidemiology / biostatistics — *these are analogies, meant to illuminate, not exact identities*):
  - **Describing the image to a text-only GPT-4 via captions + boxes** ↔ like building a model on a **structured data extract / derived variables** instead of the raw record: you hand the "teacher" a curated symbolic summary (coordinates, labels) rather than the pixels, much as one might hand an analyst a tidy covariate table abstracted from raw clinical notes rather than the notes themselves. The teacher's output quality is bounded by how faithfully that symbolic summary captures the scene (analogy).
  - **The single linear projection W** ↔ like a **link / alignment function** that re-expresses one instrument's output in the units of another — analogous to fitting a simple linear calibration that maps measurements from one assay onto the scale of a second, established assay so the two can be used together, while leaving both underlying instruments untouched (analogy; it fits the first training stage only, since in the second the language model is adjusted too).
  - **Two-stage training (freeze almost everything first, then unfreeze)** ↔ like a **staged modelling strategy**: first estimate only the linking parameter with everything else held fixed (a constrained sub-model to establish alignment), then relax and jointly refine. When this first stage is skipped, the paper measures a 5.11-point drop on ScienceQA; the authors take that as a sign that the stage helps to align the image features while preserving the pre-trained knowledge (analogy).
- **Why it mattered.** LLaVA showed that a **strikingly simple** design — one frozen vision encoder + one linear layer + an open LLM — fine-tuned on **machine-generated** instruction data, could produce a capable, ChatGPT-like *visual* assistant. The authors released the generated instruction data, the code, the model checkpoints and a visual chat demo. *Later context, not from the paper:* this openness made LLaVA a common **starting point and baseline** for the multimodal language models that followed (LLaVA-1.5 among them), and two of its working methods spread with it: letting a **strong language model write multimodal training data**, and letting **GPT-4 act as an automatic judge** of open-ended answers, an idea that the paper itself takes from Vicuna.

## Background
Two lines of work set the stage (§1–2). In **computer vision**, the community had built many "language-augmented" foundation models (e.g. [CLIP](src-clip-2021.md), detection/segmentation/captioning models), but in this line "each task is solved independently by one single large vision model, with the task instruction implicitly considered in the model design," and "language is only utilized to describe the image content," giving "models that usually have a fixed interface with limited interactivity and adaptability to the user's instructions" (§1).

In **NLP**, by contrast, large language models such as [GPT-3](src-gpt-3-2020.md), T5, PaLM, and OPT had been turned into instruction-followers via **instruction tuning** (InstructGPT/ChatGPT, FLAN-T5, OPT-IML), and recent open efforts (LLaMA → Alpaca, Vicuna, GPT-4-LLM) used "machine-generated high-quality instruction-following samples to improve the LLM's alignment ability." But "this line of work is text-only" (§1). Other large multimodal models existed — [Flamingo](src-flamingo-2022.md) (the "GPT-3 moment in the multimodal domain"), BLIP-2, FROMAGe, KOSMOS-1, PaLM-E, and the open OpenFlamingo and LLaMA-Adapter — yet "they are not explicitly tuned with vision-language instruction data, and their performance in multimodal tasks usually falls short compared to language-only tasks" (§2). LLaVA's stated goal is to fill exactly that gap: bring **instruction tuning** to the language-image multimodal space, "the first attempt to extend instruction-tuning to the language-image multimodal space, to pave the way towards building a general-purpose visual assistant" (§1). (The paper notes visual instruction tuning is *different from* visual prompt tuning: the former aims to improve instruction-following, the latter the parameter-efficiency of adaptation.)

## Method

LLaVA has two halves: a **GPT-assisted data-generation pipeline** and a **simple model trained in two stages**.

### GPT-assisted visual instruction data (§3)
Because the GPT-4 and ChatGPT that the authors used accept **only text**, they encode each image symbolically with two representations so a text-only model can "see" it: **(i) Captions** (descriptions of the scene from various perspectives) and **(ii) Bounding boxes** (each box localises an object as the concept plus four spatial coordinates, e.g. `person: [0.681, 0.242, 0.774, 0.694]`). Using **COCO** images and these symbolic inputs, with a few hand-written seed examples for in-context learning (the only human annotations made during the data collection), they prompt GPT-4/ChatGPT to produce **three types** of instruction-following data:
- **Conversation** — a multi-turn Q&A dialogue about the visible content (object types, counts, actions, locations, relative positions); only questions with definite answers.
- **Detailed description** — a rich, comprehensive description prompted by a randomly sampled "describe in detail" instruction.
- **Complex reasoning** — in-depth, step-by-step reasoning questions and answers building on the visual content.

In total they collect **158K** unique language-image instruction-following samples: **58K** conversations, **23K** detailed descriptions, and **77K** complex reasoning. In early experiments they found that GPT-4 consistently gave higher-quality data than ChatGPT (e.g. better spatial reasoning).

### Architecture (§4.1)
For an input image $`X_v`$, a **pre-trained, frozen CLIP visual encoder ViT-L/14** produces visual features $`Z_v = g(X_v)`$ (the grid features before and after the last Transformer layer are considered). A **single trainable linear projection matrix $`W`$** converts $`Z_v`$ into language embedding tokens $`H_v`$ that share the dimensionality of the LLM's word-embedding space:

```math
H_v = W \cdot Z_v, \quad \text{with } Z_v = g(X_v) \qquad (1)
```

The LLM is **Vicuna**, denoted $`f_\phi(\cdot)`$ and parameterised by $`\phi`$, "as it has the best instruction following capabilities in language tasks among publicly available checkpoints." The paper stresses that "our simple projection scheme is lightweight, which allows us to iterate data centric experiments quickly," and explicitly contrasts it with "more sophisticated schemes to connect the image and language representations … such as gated cross-attention in [Flamingo](src-flamingo-2022.md) and Q-former in BLIP-2," left as future work.

### Training (§4.2)
For each image, the multi-turn data $`(X_q^1, X_a^1, \dots, X_q^T, X_a^T)`$ is organised into a single sequence; all answers are the assistant's response. The instruction at turn $`t`$ (Equation 2) is the question $`X_q^t`$, except in the first turn, where the image $`X_v`$ is concatenated with the question in a randomly chosen order (`[X_q^1, X_v]` or `[X_v, X_q^1]`). For a sequence of length $`L`$, the model is trained on the standard autoregressive objective over the assistant's answer tokens $`X_a`$ (Equation 3):

```math
p(X_a \mid X_v, X_{\text{instruct}}) = \prod_{i=1}^{L} p_\theta\!\left(x_i \mid X_v,\, X_{\text{instruct},\lt i},\, X_{a,\lt i}\right) \qquad (3)
```

with the system message set following **Vicuna-v0** and `<STOP> = ###` (Table 2; the loss is computed only on the assistant's answer tokens and stop positions). Training proceeds in **two stages**:

- **Stage 1 — Pre-training for feature alignment.** CC3M is filtered to **595K** image-text pairs (naive caption-as-answer expansion → single-turn data). Both the **visual encoder and the LLM are frozen**; only the **projection matrix $`W`$** is trained ($`\theta = W`$), maximising Eq. (3). This aligns the image features $`H_v`$ with the LLM's word embeddings — "training a compatible visual tokenizer for the frozen LLM."
- **Stage 2 — Fine-tuning end-to-end.** The visual encoder stays frozen, but **both the projection $`W`$ and the LLM $`\phi`$** are updated ($`\theta = \{W, \phi\}`$). Two use cases: a **Multimodal Chatbot** fine-tuned on the 158K instruction data, and **ScienceQA** (each example organised as a single-turn conversation: question + context as instruction, reasoning + answer as the target).

## Results

All numbers below are transcribed verbatim from the source.

**Setup.** All models are trained on **8× A100** GPUs following Vicuna's hyperparameters. Pre-training on the filtered CC-595K subset: **1 epoch, learning rate 2e-3, batch size 128**. Fine-tuning on LLaVA-Instruct-158K: **3 epochs, learning rate 2e-5, batch size 32** (Appendix C adds: Adam, no weight decay, cosine LR with 3% warmup, BF16/TF32, and FSDP + gradient checkpointing during fine-tuning; pre-training completes within 4 h, 158K fine-tuning within 10 h, ScienceQA fine-tuning within 4 h). On ScienceQA the best model uses the **13B** Vicuna; a 7B variant is also reported.

**Multimodal chatbot (§5.1).** On out-of-domain examples from the GPT-4 paper (e.g. the "Extreme Ironing" image, Table 3), LLaVA — though "trained with a small multimodal instruction-following dataset (~80K unique images)" — "demonstrates quite similar reasoning results with multimodal GPT-4," accurately *following* the user's instruction where BLIP-2 and OpenFlamingo mostly just *describe* the scene.

**Quantitative chat evaluation.** A text-only GPT-4 acts as judge, scoring each answer on helpfulness/relevance/accuracy/detail (scale 1–10), and LLaVA's answers are reported as **relative scores** against reference answers that the text-only GPT-4 writes from a ground-truth description of the image in words: captions + boxes for LLaVA-Bench (COCO), a detailed description written by hand for LLaVA-Bench (In-the-Wild).

*Table 4 — LLaVA-Bench (COCO) ablation over training data (relative score, %; difference vs full data in parentheses):*

| Training data | Conversation | Detail description | Complex reasoning | All |
|---|---|---|---|---|
| Full data | 83.1 | 75.3 | 96.5 | **85.1** |
| Detail + Complex | 81.5 (−1.6) | 73.3 (−2.0) | 90.8 (−5.7) | 81.9 (−3.2) |
| Conv + 5% Detail + 10% Complex | 81.0 (−2.1) | 68.4 (−7.1) | 91.5 (−5.0) | 80.5 (−4.4) |
| Conversation | 76.5 (−6.6) | 59.8 (−16.2) | 84.9 (−12.4) | 73.8 (−11.3) |
| No Instruction Tuning | 22.0 (−61.1) | 24.0 (−51.3) | 18.5 (−78.0) | 21.5 (−63.6) |

Instruction tuning improves the model's instruction-following "by over 50 points"; adding a little detailed-description and complex-reasoning data adds 7 points overall; all three types together give the best **85.1%**. (LLaVA-Bench (COCO) = 30 images from COCO-Val-2014 × 3 question types = 90 questions, which were generated with the same pipeline as the training data.)

*Table 5 — LLaVA-Bench (In-the-Wild), relative scores (mean ± std):*

| Method | Conversation | Detail description | Complex reasoning | All |
|---|---|---|---|---|
| OpenFlamingo | 19.3 ± 0.5 | 19.0 ± 0.5 | 19.1 ± 0.7 | 19.1 ± 0.4 |
| BLIP-2 | 54.6 ± 1.4 | 29.1 ± 1.2 | 32.9 ± 0.7 | 38.1 ± 1.0 |
| LLaVA | 57.3 ± 1.9 | 52.5 ± 6.3 | 81.7 ± 1.8 | 67.3 ± 2.0 |
| LLaVA† | 58.8 ± 0.6 | 49.2 ± 0.8 | 81.4 ± 0.3 | 66.7 ± 0.3 |

LLaVA outperforms BLIP-2 (**+29%** in the paper's notation, a difference in points: 67.3 against 38.1) and OpenFlamingo (**+48%**: 67.3 against 19.1); it reaches **81.7%** on complex reasoning and **67.3%** overall relative to the text-only GPT-4, which the paper treats as an "approximate theoretical upper bound". (LLaVA-Bench (In-the-Wild) = 24 diverse images with 60 questions — indoor/outdoor, memes, paintings, sketches.) In the first three rows ± is the spread over three inference runs. The **LLaVA†** row is not another model: there one given set of LLaVA answers was judged three times by GPT-4, and the authors conclude that the judge is consistent. The paper flags a failure case: on the "filled fridge" image, LLaVA answers *yes* to whether strawberry-flavoured yogurt is present (it holds yogurt and strawberries, but no strawberry-flavoured yogurt), indicating it sometimes perceives the image as a "bag of patches."

**ScienceQA (§5.2).** ScienceQA has **21k** multimodal multiple-choice questions (3 subjects, 26 topics, 127 categories, 379 skills; train/val/test = **12726 / 4241 / 4241**). LLaVA (visual features before the last layer, predict-reasoning-then-answer, 12 epochs) reaches **90.92%**, "quite close to the SoTA 91.68%" (MM-CoT_Large). Prompting GPT-4 with 2-shot in-context learning gives **82.69%** (a **7.52%** absolute gain over the 75.17% of GPT-3.5 with chain-of-thought). Two LLaVA+GPT-4 ensembles: **(i) GPT-4 complement** (use LLaVA whenever GPT-4 declines) → **90.97%**; **(ii) GPT-4 as judge** (re-prompt GPT-4 to adjudicate disagreements) → a new **SoTA 92.53%**. The authors explain that some of these questions can be answered without the image, which is why a judge that cannot see still helps. "To the best of our knowledge, this is the first time that GPT-4 is used for model ensembling."

*Table 7 — Accuracy (%) on ScienceQA (Average column):* Human 88.40 · GPT-3.5 73.97 · GPT-3.5 w/ CoT 75.17 · LLaMA-Adapter 85.19 · MM-CoT_Base 84.91 · MM-CoT_Large **91.68** · GPT-4 (text-only) 82.69 · **LLaVA 90.92** · LLaVA+GPT-4 (complement) 90.97 · **LLaVA+GPT-4 (judge) 92.53**. (Category columns: NAT/SOC/LAN = natural/social/language science; TXT/IMG/NO = text/image/no context; G1-6/G7-12 = grade bands.)

*Table 8 — Design-choice ablations on ScienceQA (%; difference vs best variant):* visual features **before** the last layer 90.92 vs **last** layer 89.96 (**−0.96**); predict-answer-first 89.77 (**−1.15**; the table lists it under last-layer features, where the reasoning-first model has 89.96); training from scratch (skip pre-training) 85.81 (**−5.11**); 7B model 89.84 (**−1.08** vs the 13B's 90.92). On reasoning order: answer-first reaches its best 89.77% at 12 epochs, while reasoning-first reaches 89.77% already at 6 epochs but with no further gain — "CoT-like reasoning-first strategy can largely improve convergence, but contributes relatively little to the final performance." The 5.11-point drop from skipping pre-training shows its importance for aligning features while preserving pre-trained knowledge; the 1.08-point drop at 7B shows the value of model scale.

**Broader impact / risks (Appendix A).** LLaVA inherits some of the issues of its base models (CLIP, LLaMA/Vicuna): possible **hallucinations** ("outputs that aren't grounded in facts or input data", a concern for critical uses such as medical) and **biases** transferred from the vision encoder and the language decoder. The authors also call its evaluation challenging, since it involves both language and visual tasks, and say that the degree of invented visual content and the understanding of fine detail still need to be evaluated. They add that energy use may become a concern when the pre-training data or the model is scaled up. In the conclusion (§6) they call the paper an "initial step" that mainly focuses on real-life tasks. Released with two safeguards: an **OpenAI moderation filter** on input text and an **NSFW filter** on uploaded images.

## Figures

> **Coverage note.** Docling extracted **19 captures** for this paper (`raw/fig-01`…`fig-19`); **all 19 were visually inspected**. All seven of the paper's real figures (Fig 1–7) are captured, with no blank and no duplicate captures. Most captures are screenshots of the paper's qualitative chat examples (Tables 1/3/6/9/10/14/15/16 and Figures 2–6); several are **split sub-panels or image-only fragments** of one example — e.g. Figure 2's website demo is split across four captures (`fig-07` sketch / `fig-08` code / `fig-09` rendered-before / `fig-10` rendered-after), the photograph of Table 14 is captured alone (`fig-17`), and Tables 15 and 16 have one capture each (`fig-18`, `fig-19`). The captures embedded below are the pedagogically essential ones (architecture diagram, one instruction-data example, the data-filtering chart, and the sketch→website demo); **each embedded image was visually verified against the source render** before description, and the numbers given below for Figure 7 (108,182 / 31,423) were read from the legend of the plot, the only place where the paper gives them. The remaining captures (qualitative chat screenshots — Tables 3/6/9/10/14/15/16 and Figures 3–6) are retained under `raw/` but not individually embedded; the full per-capture inventory is recorded in this ingest's audit trail.

![Figure 1 — LLaVA network architecture](../figures/src-llava-2023/fig-02-page-4.png)
*Source: Liu et al. (2023), Visual Instruction Tuning, Fig 1, p.4.* The image $`X_v`$ enters a **Vision Encoder** producing features $`Z_v`$, which a **Projection $`W`$** maps to visual tokens $`H_v`$; these, together with the language-instruction tokens $`H_q`$ (from $`X_q`$), feed the **Language Model $`f_\phi`$**, which generates the **Language Response $`X_a`$**. The single linear projection $`W`$ is the only image-to-language connector — the deliberate simplicity at the heart of LLaVA.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Table 1 — one instruction-following data example](../figures/src-llava-2023/fig-01-page-3.png)
*Source: Liu et al. (2023), Visual Instruction Tuning, Table 1, p.3.* The (abbreviated) symbolic input given to the text-only GPT-4 — **Context type 1: Captions** and **Context type 2: Boxes** (object label + four coordinates) — and the three response types GPT-4 produces from it (**conversation**, **detailed description**, **complex reasoning**). The actual image is shown only for the reader's reference; GPT-4 never sees it. (The full version is Table 14, p.23.)
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 7 — CC3M noun-phrase statistics before/after filtering](../figures/src-llava-2023/fig-16-page-21.png)
*Source: Liu et al. (2023), Visual Instruction Tuning, Fig 7, p.21.* Frequency (log scale) of unique noun-phrases, ordered by descending frequency, for **CC3M (108,182 unique noun-phrases)** vs the **filtered subset (31,423)**. The filtering (keep noun-phrases with frequency ≥ 3, cap each at 100 captions) yields ~595K image-text pairs, a smaller set that still covers well the concepts that occur at least three times — the Stage-1 pre-training set.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 2 (input) — user's hand-drawn website sketch](../figures/src-llava-2023/fig-07-page-16.png) ![Figure 2 (output) — the rendered interactive website](../figures/src-llava-2023/fig-10-page-16.png)
*Source: Liu et al. (2023), Visual Instruction Tuning, Fig 2, p.16.* A memorable qualitative demo of LLaVA's multimodal instruction-following: from a **hand-drawn sketch** ("My Joke Website / [Funny Joke] / [push to reveal punchline]", left) LLaVA generates HTML/JS/CSS that works after a minor error is fixed and renders to the **interactive page** (right) that, after the button is clicked, reveals the punchline "Why was the math book sad? Because it had too many problems." (The authors see room for improvement, for example revealing the punchline only when the button is clicked, to better reflect what the user wanted.) This is one capture-pair from Figure 2, which the extractor split into four sub-panels (sketch / code / rendered-before / rendered-after).
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
**Visual instruction tuning**: the combination of (1) a **data-generation trick** — bootstrapping multimodal instruction-following data by feeding a *language-only* GPT-4 the symbolic form of an image (captions + bounding boxes) and having it author conversations, descriptions, and reasoning chains — and (2) a **minimalist architecture** — a frozen [CLIP](src-clip-2021.md) ViT-L/14 vision encoder connected to the Vicuna LLM by a **single trainable linear projection**, trained in two stages (feature-alignment pre-training of the projection only, then end-to-end instruction fine-tuning). The paper frames this as the **first attempt to extend instruction tuning to the language-image multimodal space**, and the authors released the generated instruction data, the code, the model checkpoints and a visual chat demo. The paper also uses **GPT-4 as an automatic judge** of open-ended multimodal answers, an idea inspired by Vicuna, and as an **ensembling** partner that lifts ScienceQA to a new SoTA.

## Lineage

**Grew out of**

- [Vicuna](src-vicuna-2023.md) (`chiang2023vicuna`; weights). For: LLaVA: Large Language and Vision Assistant, a large multimodal model. Kept: the trained chatbot model as the language half of LLaVA, and its conversation format. Changed: it receives image features through a new projection layer and is trained further on instructions about images. “We develop a large multimodal model (LMM), by connecting the open-set visual encoder of CLIP \[40\] with the language decoder Vicuna \[9\], and fine-tuning end-to-end on our generated instructional vision-language data.” (PDF p. 2)
- [LLaMA](src-llama-2023.md) (`touvron2023llama`; weights). For: LLaVA: Large Language and Vision Assistant, a large multimodal model. Kept: The trained language model: the part of LLaVA that produces the text is named as LLaMA/Vicuna. Changed: The language model is connected with an image encoder (CLIP), whose weights stay unchanged, and is trained further, together with the connecting layer, on instructions about images. “As LLaVA is built upon LLaMA, Vicuna, and CLIP, it inherits some of the issues associated with LLMs and vision encoders.” (PDF p. 14)

**Undecided**

- Gilardi, 2023, ChatGPT outperforms crowd-workers for text-annotation tasks. For: The paper says that it was inspired by the success of GPT models in text annotation, for which it cites this study, and proposes to use ChatGPT/GPT-4 to collect its own data on images. Against: The paper cites the study only for the success of such models and does not name any step of its procedure that is taken over.

**Line of research**

- Instruction tuning of language models, 'the idea' borrowed for images: Ouyang 2022 (InstructGPT), Wang 2022 (Benchmarking generalization via in-context instructions on 1,600+ language tasks) and Wang 2022 (Self-Instruct), cited as [37, 52, 51].
- Tuning on machine-generated instruction data, extended here from text to images: Alpaca, Vicuna and GPT-4-LLM, named together ('this line of work is text-only').

**Source not named**

- The way in which image encoder and language model are connected (one trained linear layer) and the two-stage training: no source is given.

## Connections

- [src-llama-2023](src-llama-2023.md) (builds-on) LLaMA: LLaVA builds on LLaMA for its language part. The authors connect Vicuna, the language model that they choose, to the image encoder of CLIP and train it further, together with the connecting layer, on instructions about images; the image encoder stays unchanged.
- [src-vicuna-2023](src-vicuna-2023.md) (builds-on) Vicuna: The language half of LLaVA is Vicuna: LLaVA connects this trained language model with an image encoder and trains it further on instructions about pictures. The way of having GPT-4 judge the quality of answers is also inspired by Vicuna.
- [src-clip-2021](src-clip-2021.md) (uses) CLIP: The part of LLaVA that sees is the image encoder of CLIP, taken over as it was trained. It turns a picture into features for the language model, and its weights stay unchanged when LLaVA is trained.
- [src-cot-2022](src-cot-2022.md) (uses) Chain-of-thought prompting: For a test with science questions, LLaVA is trained to give its reasons first and then the answer, a strategy the paper likens to chain-of-thought. This made training faster but added little to the final result.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: The image encoder that LLaVA takes over ready-trained from CLIP contains Transformer layers. The authors try the picture's features from before and from after the last of these layers.
- [src-vit-2020](src-vit-2020.md) (uses) ViT: LLaVA reads images with a ready-trained Vision Transformer, the image part of CLIP, and connects what it extracts to a language model.
- [src-blip-2022](src-blip-2022.md) (compares-with) BLIP: LLaVA performs better than BLIP-2, a later version of BLIP, on its test of following instructions about images. The authors report that BLIP-2 tends to describe the picture instead of responding to the instruction.
- [src-flamingo-2022](src-flamingo-2022.md) (compares-with) Flamingo: Both connect an image model with a language model. LLaVA does it with one simple layer that translates image features into the space of word representations, and names Flamingo's gated cross-attention as a more sophisticated connection that it leaves for future work.
- [src-gpt-3-2020](src-gpt-3-2020.md) (compares-with) GPT-3: LLaVA, an assistant for images and text, is set beside GPT-3.5, a later version of GPT-3, in a test with science questions, where GPT-3.5 answers with and without written-out reasoning.
- [vision-language-pretraining](../concepts/vision-language-pretraining.md) (contrasts-with) Vision-language pretraining: Vision-language pretraining learns from large collections of images paired with texts. The paper's fine-tuning differs from this: a language model, joined to an image model whose weights stay fixed, is tuned on generated examples of instructions about images.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: LLaVA is fine-tuned on its generated instructions about images. This further training updates the language model and the layer connecting it to the image encoder, whose weights stay fixed.
- [instruction-tuning](../concepts/instruction-tuning.md) (applies) Instruction tuning: Instruction tuning trains language models to follow instructions given in everyday language. LLaVA extends it from text to images: the model learns to answer instructions about a picture, on examples generated with the help of the text-only GPT-4.
- [language-model](../concepts/language-model.md) (applies) Language model: LLaVA keeps the usual training goal of a language model, which is to predict a text piece by piece. What it has to predict here are the answers of the assistant, given the picture and the instruction.
- knowledge-distillation (related) Knowledge distillation: LLaVA calls GPT-4 its strong teacher, because GPT-4 creates examples of instructions and answers for the training, and mentions distillation from a teacher to a student model as a related idea that was studied for other tasks, such as image classification.
- [vision-language-model-designs](../comparisons/vision-language-model-designs.md) (treated-in) Vision-language model designs: Sets this work beside others on the same question.
- [src-gpt-4v-2023](src-gpt-4v-2023.md) (later-work) GPT-4V: A later paper that mentions this work.
- [src-medical-world-models-2026](src-medical-world-models-2026.md) (later-work) Medical world models: A later paper that mentions this work.
- [src-medrsi-2026](src-medrsi-2026.md) (later-work) MedRSI: A later paper that sets itself beside this work.
- [src-open-medical-vlm-2026](src-open-medical-vlm-2026.md) (later-work) MedGemma: A later paper that sets itself beside this work.
- [src-platonic-representation-jepa-2026](src-platonic-representation-jepa-2026.md) (later-work) Platonic Representation Hypothesis with JEPAs: A later paper that takes something from this work into its own.
- [src-prism2-2026](src-prism2-2026.md) (later-work) PRISM2: A later paper that takes something from this work into its own.

## Common confusions
- **LLaVA vs CLIP.** CLIP is a dual-encoder that *scores* image-text similarity (no generation); LLaVA **uses CLIP's frozen vision encoder** as a component and adds an LLM that **generates** text. LLaVA is not a contrastive model.
- **"Instruction tuning" is fine-tuning, not in-context prompting.** Unlike [Flamingo](src-flamingo-2022.md)'s few-shot prompting (no weight updates), LLaVA **updates weights** (the projection in Stage 1; projection + LLM in Stage 2).
- **The teacher GPT-4 is text-only.** The GPT-4 that *generates the training data* never sees the images — it works from captions + bounding boxes. ("Multimodal GPT-4" appears only as a qualitative comparison target.)
- **158K samples ≠ 158K images.** The 158K instruction samples come from COCO images; the chatbot is described as trained on "∼80K unique images," and multiple instruction samples can derive from one image.
- **The chatbot vs the ScienceQA model.** Both go through Stage 1. In Stage 2 the chatbot is fine-tuned on the 158K generated examples, the other model on ScienceQA. The LLaVA-Bench scores belong to the first, the ScienceQA accuracies to the second.
- **Relative score vs accuracy.** 85.1% on LLaVA-Bench (COCO) does not mean that 85.1% of the answers were right: it sets the judge's rating of LLaVA's answers against its rating of reference answers that a text-only GPT-4 wrote from a description of the image. "+29%" over BLIP-2 on LLaVA-Bench (In-the-Wild) is a difference in points of the same kind of score (67.3 against 38.1). The ScienceQA figures are accuracies, the share of questions answered correctly.
- **"End-to-end" and "from scratch" in this paper.** End-to-end means that the projection and the language model are trained together; the image encoder stays frozen throughout. "Training from scratch" in Table 8 means without Stage 1, not without the ready-trained CLIP and Vicuna.
- **LLaVA the model vs LLaVA-Bench the benchmarks.** The paper releases *both* a model (LLaVA) and two evaluation sets (LLaVA-Bench (COCO) and LLaVA-Bench (In-the-Wild)).
- **Projection vs Q-Former vs gated cross-attention.** LLaVA's image-to-language connector is a **single linear layer** — deliberately simpler than BLIP-2's Q-Former or Flamingo's gated cross-attention (both named in the paper as richer alternatives left to future work).
- **Several "GPT-4" roles.** The text-only GPT-4 is the **data generator**, writes the **reference answers** for the chat evaluation, is the automatic **judge** there, and on ScienceQA is both a **competitor** (82.69% alone) and an **ensembling partner** — distinct uses that share a name.

## Glossary terms
- **LLaVA** — Large Language and Vision Assistant; the end-to-end large multimodal model introduced here.
- **LMM (large multimodal model)** — the paper's term for a large model that jointly handles vision and language (its multimodal analogue of "LLM").
- **Visual instruction tuning** — instruction-tuning a vision-capable model on (image, instruction, response) data so it follows user instructions about images.
- **Projection $`W`$ / projection layer** — the single trainable linear matrix mapping CLIP visual features $`Z_v`$ into the LLM's word-embedding space as visual tokens $`H_v`$.
- **Vicuna** — the open LLaMA-based instruction-tuned LLM used as LLaVA's language model.
- **LLaVA-Instruct-158K** — the GPT-4-generated instruction-following dataset (58K conversation + 23K detailed description + 77K complex reasoning).
- **LLaVA-Bench (COCO) / (In-the-Wild)** — the two evaluation benchmarks released (90 and 60 questions respectively).
- **Feature-alignment pre-training (Stage 1)** — training only the projection $`W`$ on filtered CC-595K with the encoder and LLM frozen.
- **GPT-4-as-judge** — using text-only GPT-4 to rate answers from 1 to 10 (reported as a score relative to a GPT-4 reference, in %) and to adjudicate ScienceQA ensembling.

## Quotes
- "We present the first attempt to use language-only GPT-4 to generate multimodal language-image instruction-following data." (Abstract)
- "By instruction tuning on such generated data, we introduce LLaVA: **L**arge **L**anguage **a**nd **V**ision **A**ssistant, an end-to-end trained large multimodal model that connects a vision encoder and an LLM for general-purpose visual and language understanding." (Abstract)
- "We make GPT-4 generated visual instruction tuning data, our model, and code publicly available." (Abstract)
- "Note that our simple projection scheme is lightweight, which allows us to iterate data centric experiments quickly." (§4.1, p.4)
- "When fine-tuned on Science QA, the synergy of LLaVA and GPT-4 achieves a new state-of-the-art accuracy of 92.53%." (Abstract)
- "To the best of our knowledge, this is the first time that GPT-4 is used for model ensembling." (§5.2, pp.8–9)

## Open Questions
- **How much of the gain is data vs architecture?** LLaVA keeps the architecture deliberately trivial (one linear layer) and attributes its results to the GPT-4-generated instruction data. The follow-up "improved baselines" paper (LLaVA-1.5, [32]) changes the connecting layer *(later context, not from the paper)* — how far does the simple-projection choice actually hold up?
- **Reliance on GPT-4 for both data and evaluation.** The training data and the primary chat metric both come from GPT-4, raising a circularity question the paper partly acknowledges (it notes GPT-4-based evaluation is "consistent and accurate in our study" but its robustness elsewhere is future work).
- **"Bag of patches" failures.** The authors read the strawberry-yogurt failure as a sign that LLaVA at times sees the parts of an image without grasping how they belong together. Separately, they say that naming the yogurt's brand needs high-resolution images and wide knowledge. How much of either comes from the frozen image encoder is not tested in the paper *(this page's own question)*.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-16 — `draft → audit-passed` (Gate 1+2 passed; audit-id fb728152; report `_meta/audit-reports/2026-06-16-0450-src-llava-2023.md`). Ingest Tier-1 light review 8/8 pass, 2 flagged and fixed in-place (FIX-A claim-calibration "most iconic" softened; FIX-B BLIP / BLIP-2 connector precision). Gate 1 = 7 fresh-spawn Opus theme-rounds (R1–R7): 0 Critical, 0 Major, 11 Minor. R4's 1 Minor (Key-innovation "first work to bring" → the paper's hedged "first attempt to extend instruction tuning to the language-image multimodal space") fixed in-place; the other 10 Minors were optional polish whose verbatim text was lost when the runtime emptied the round transcripts (disclosed in report, non-blocking, verdict-neutral). No V-round (0 Critical / Major). Gate 2 = codex(gpt-5.5) / GPT-5 cross-model: 150 verified, 0 mismatch, 0 extraction-suspect, 5 not-in-source (all benign: 19-capture count, BLIP cross-ref arXiv id 2201.12086, 3 acknowledgement grants the page omits) → VERDICT CLEAN. Five AI-audit fields written; `__ingest_review` block removed.
- 2026-06-16 — `audit-passed → ai-verified` (Gate 3 passed; gate3-id 2faa16cb; report `_meta/audit-reports/2026-06-16-0500-src-llava-2023-gate3.md`). Gate 3 = independent fresh-spawn Opus over 4 dimensions (teaching-accuracy / analogy-soundness / link-lineage / cross-page-coherence): 0 Critical, 0 Major, 0 Minor → PASS. The ingest Tier-1 Q2 STANDING NOTE (historical-baseline framing) was explicitly CLEARED. Five AI-audit fields preserved. LLaVA reaches the AI-trust terminal — the autonomous loop's ceiling (`canonical` = an optional later human-review step).
- [maintenance] 2026-06-20 — `## Wiki Log` backfilled for cross-page consistency (`/auto-run`): this page had reached `ai-verified` without an on-page Wiki Log, whereas 26/29 source pages carry one recording their status-transition history. The two transition entries above are reconstructed **verbatim** from the global `wiki/log.md` events and the named audit reports — no substantive content (claim, number, identifier, attribution, figure, or lineage link) about the paper changed. Per the §6 editor-requeue duty this non-cosmetic edit bumps `last_updated` → 2026-06-20 and appends a stale-reverify entry to `_meta/ingest-pipeline/pending-verification-queue.md`; the five AI-audit fields are PRESERVED and `cross_model_verified_on` is NOT refreshed (remains 2026-06-16). The resulting `last_updated > cross_model_verified_on` lint soft-warn (Check 17) is expected and advisory.
- [reaudit] 2026-06-21 — recovery-sweep full re-audit (this session), draining the 2026-06-20 `## Wiki Log` backfill `stale-reverify` entry **and** adding a reciprocal GPT-4V backlink (the deferred OTHER-page item flagged by the `src-gpt-4v-2023` re-audit). **Gate 1+2 `bwtlqbqly`**: Gate 1 R1–R7 = 0 Critical / 1 Major / 9 non-blocking Minor; **R6 = 5/5 figures re-verified** against the source PDF renders (Fig 1 architecture, Table 1, Fig 7 noun-phrase stats 108,182/31,423, Fig 2 sketch→website — all faithful). Gate 2 codex(gpt-5.5)/MODEL=GPT-5 **VERDICT CLEAN** (verified=125, 0 mismatch, **4 EXTRACTION-SUSPECT** all class-(a) math-glyph-loss on Eqs. 1/2/3 + the $`f_\phi`$ notation — blind-adjudicated resolved-in-favour by an independent render witness, reconciliation 4=4, every equation's canonical form confirmed against the visual render; 9 benign not-in-source). **Gate 3 `a5c65453`**: PASS (0 Critical / 0 Major / 2 Minor) — teaching accurate, all three epi/biostat analogies sound + explicitly flagged, all wikilinks resolve (4 concept-page placeholders declared), the new `[[src-gpt-4v-2023|contrasts-with]]` Connections entry + updated Lineage Led-to note read correctly and are reciprocal with the GPT-4V page, no cross-page contradiction. **Edits this drain** (re-audit-process + sanctioned reciprocal-backlink, exempt from the §6 editor-requeue duty): (1) added the `[[src-gpt-4v-2023|contrasts-with]]` `## Connections` entry; (2) updated the `## Lineage` Led-to note (GPT-4V is now a vault page — a contrasts-with sibling that cites LLaVA, not a descendant); (3) the R5-Major fix — the `## Open Questions` GPT-4V cross-link no longer says "once GPT-4V is ingested" (it is); (4) R1/R7 quote-fidelity — restored the source's "~" in "(~80K unique images)"; (5) R1 table-fidelity — marked the second Table-5 row `LLaVA†` + noted the dagger (GPT-4 judge queried 3×). Two findings DISCONFIRMED at source: the Vicuna "90%* ChatGPT quality" phrase IS the title of the paper's ref [9] (faithful), and the Fig-2 "minor manual fix" matches the figure caption's "works after fixing a minor error". No number, identifier, or attribution changed. `audited_on` + `cross_model_verified_on` refreshed 2026-06-16 → 2026-06-21; `last_updated` → 2026-06-21 (the content edits); five AI-audit fields preserved; status unchanged (`ai-verified`). The `pending-verification-queue.md` entry marked **resolved**. Deferred OTHER-page reciprocity (not this page's defect): `src-flamingo-2022` still has stale "revisit when LLaVA/GPT-4V ingested" notes + no LLaVA backlink. Reports: `_meta/audit-reports/2026-06-21-0508-src-llava-2023-reaudit.md`, `_meta/audit-reports/2026-06-21-0509-src-llava-2023-gate3-reaudit.md`.

</details>

