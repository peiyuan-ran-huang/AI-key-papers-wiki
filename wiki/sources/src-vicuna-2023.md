---
title: "Vicuna: an open-source chatbot impressing GPT-4 with 90%* ChatGPT quality"
type: source
tags: [NLP, LLM, instruction-tuning, fine-tuning, chatbot, evaluation]
created: 2026-10-06
last_updated: 2026-10-21
status: cross-verified
sources: [chiang2023vicuna]
citation_key: chiang2023vicuna
url: https://www.lmsys.org/blog/2023-03-30-vicuna/
year: 2023
category: nlp
architecture_family: transformer
paradigm: supervised
key_innovation: "Adapt a LLaMA base model to multi-turn chat using user-shared ChatGPT conversations, with economical training infrastructure and an explicitly preliminary GPT-4-based evaluation."
lineage: []
task: conversational-language-modeling
venue: LMSYS Org blog
source_kind: publisher-web-post
source_captured_on: 2026-10-06
audit_scope: facts-and-teaching
audited_on: 2026-10-21
audited_by: paper-audit-v0.21.0
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 2026-10-21 (mixed route: GPT ingest + Claude Step-6 FIX-1..2): codex(gpt-6.1-sol) + claude(claude-opus-5-5), report _meta/audit-reports/2026-10-21-0724-src-vicuna-2023.md
cross_model_verified_on: 2026-10-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Vicuna: An Open-Source Chatbot Impressing GPT-4 with 90%* ChatGPT Quality (2023)

> This page digests the Vicuna Team's LMSYS blog dated March 30, 2023, from a fixed archive of the publisher's blog page captured from `www.lmsys.org` on 2026-10-06 (UTC). The captured blog includes two passages that say they were written after the post, both pointing to a separate LLM-as-a-judge paper; the archive does not date the rest of the text, so its wording is the wording at capture. It is a publisher blog with a preliminary evaluation, not that later paper.

## TL;DR

Vicuna-13B fine-tunes a LLaMA base model on approximately 70K user-shared ChatGPT conversations from ShareGPT, adapting the training recipe to multi-turn conversations and longer sequences. The team also presents distributed serving and uses GPT-4 to compare chatbot responses. Its headline quality claim is qualified by the authors as a non-scientific evaluation needing further rigorous study; it does not establish general factual reliability, safety, or clinical validity. Source: blog, introduction, Overview, Training, Serving, How To Evaluate a Chatbot?, and Limitations.

## 🎓 For the newcomer

- **Intuition.** Start with an existing language model, then train it further on examples of people conversing with an assistant. Vicuna learns from the assistant responses while the conversation provides context. Training the chatbot and judging its answers are separate activities: the GPT-4 judge assesses outputs after training. This distinction follows the blog's Training and evaluation sections and the workflow in Figure 2.
- **Prerequisites.** [Language model](../concepts/language-model.md); [fine-tuning](../concepts/fine-tuning.md); [instruction tuning](../concepts/instruction-tuning.md); [prompting](../concepts/prompting.md). These are navigation aids. The evidence for this particular recipe is the Vicuna source; the instruction-tuning concept page has its own declared grounding limitations.
- **Analogy (epidemiology; explanatory only).** Imagine adapting a previously fitted model using worked examples of the target task, then asking a reviewer to grade its outputs. The reviewer grade and validity in a target population answer different questions. This is an analogy, not an equivalence to a statistical refit or evidence of clinical performance. It illustrates the blog's distinction between supervised adaptation and an evaluator the authors say is not yet rigorous.
- **Why it mattered.** The team presents Vicuna-13B as “an open-source chatbot backed by an enhanced dataset and an easy-to-use, scalable infrastructure”. Its stated motivation is that “the training and architecture details of ChatGPT remain unclear, hindering research and open-source innovation in this field”. The Release section says the team will share the training, serving, and evaluation code in its first release and that it has released the Vicuna-13B weights; it adds, “There is no plan to release the dataset.” The team also proposes a GPT-4-based assessment that it says is not yet a rigorous approach. Separately, after listing Vicuna's own limitations (reasoning and mathematics, identifying itself, the factual accuracy of its outputs, and insufficient optimization for safety, toxicity, and bias), the Limitations section ends: “we anticipate that Vicuna can serve as an open starting point for future research to tackle these limitations.” This page makes no priority claim about inventing instruction tuning or automated judging.

## Background

The blog frames Vicuna as a research response to ChatGPT, whose training and architecture details it says remain unclear. It credits inspiration from Meta LLaMA and Stanford Alpaca, but describes different roles: LLaMA supplies the base model; Alpaca supplies the training scripts and recipe that Vicuna enhances; user-shared ChatGPT conversations supply Vicuna's adaptation data. These roles should not be collapsed into a single claim that Vicuna trains an Alpaca checkpoint or uses Alpaca's data. Source: Overview and Training.

**Source identity.** The canonical citation is the publisher's `@misc` entry, with Wei-Lin Chiang first in the citation author order, year 2023, and the blog URL as locator. The team list is explicitly alphabetical and is not the evidence for first-author position. The registry's `chiang2023vicuna` key follows that citation. The later paper *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* has its own arXiv identifier, `2306.05685`; that identifier is not assigned to this blog. Source: Citation and later editorial additions.

**Classification.** `nlp` describes the language-chatbot task. `supervised` describes the fine-tuning stage, explicitly labelled as supervised instruction fine-tuning in Figure 2; it does not classify LLaMA's upstream pretraining. `transformer` records the named LLaMA base family, corroborated by the base paper's [Architecture section](https://arxiv.org/html/2302.13971v1#S2.SS2), rather than a new architecture claimed by this blog. Architectural details and results from the base paper are not imported here.

## Method

### Conversational data and training loss

The team collects approximately 70K user-shared conversations from ShareGPT.com using public APIs. It converts conversation HTML back to Markdown, filters some inappropriate or low-quality samples, and splits long conversations into segments fitting the maximum context length. The blog describes multi-turn training with the fine-tuning loss computed solely on chatbot outputs. It does not give a mathematical loss formula or a complete preprocessing specification; none is reconstructed here. Source: Training.

### Longer sequences and economical training

The reported recipe expands maximum context length from 512 in Alpaca to 2048, using gradient checkpointing and FlashAttention to address memory pressure. The workflow summary reports PyTorch FSDP training on 8 A100 GPUs in one day. These are the reported setup and modifications, not a causal ablation identifying which change explains the response quality. Source: Overview, Training, and Figure 2.

For cost control, the authors use SkyPilot managed spot instances with recovery from preemptions and automatic zone switching. The Training section reports reducing 7B training cost from `$500` to around `$140`, and 13B cost from around `$1K` to `$300`. These figures concern fine-tuning under the reported conditions; they are not the cost of creating LLaMA's base model or a present-day quotation. The same section calls the dataset **40x larger** and sequence length **4x**; it does not specify a denominator/unit for the dataset multiplier. In particular, the 40x statement is not rewritten as the ratio of 70K conversations to 52K Alpaca samples in Table 1.

### Serving and release

The serving system supports multiple models and distributed GPU workers across on-premise and cloud resources. A fault-tolerant controller and SkyPilot managed spot support cheaper spot instances; the authors describe it as “currently a lightweight implementation” and say they are working on integrating more of their latest research into it. The Release section says the team will share the training, serving, and evaluation code in its first release and that it has released the Vicuna-13B weights; it states there is no plan to release the dataset. Source: Serving and Release.

The captured License section describes the demo as a non-commercial research preview subject to LLaMA's model license, OpenAI-generated data terms, and ShareGPT privacy practices; it separately describes the code as Apache License 2.0. The post's opening summary says instead that “The code and weights, along with an online demo, are publicly available for non-commercial use.” This page records both statements and resolves neither. They are the captured wording, which the archive does not date. The title's open-source wording does not erase these restrictions, and this page does not assert present-day licensing permission.

### GPT-4-based evaluation

The blog describes eight question categories, ten selected questions per category, and 80 questions overall. Through prompt engineering, GPT-4 generates diverse, challenging questions “that baseline models struggle with”, and it compares responses from LLaMA, Alpaca, ChatGPT, Bard, and Vicuna. For each question and baseline, both answers are combined into one prompt; GPT-4 assesses helpfulness, relevance, accuracy, and detail, supplies an explanation, and assigns scores on a scale of 10. Scores are summed separately for each baseline–Vicuna pair. Source: Overview and How To Evaluate a Chatbot?

**Captured evaluation interface.** The publisher's evaluation data use the key `gpt35` for the ChatGPT baseline; no primary file in the archive names the ChatGPT model version. The capture-time rendered text of the interface, which corroborates but cannot overrule the primary files, labels that baseline “ChatGPT-3.5” and Vicuna's card “Assistant #2 (Vicuna-13b, our model)”. Each stored score pair lists the baseline's score first and Vicuna's second, matching the GPT-4 reviews' Assistant 1 / Assistant 2 order and the interface's “Assistant #2 (Vicuna, our model)” card. The JSON contains 80 question records and four baseline keys; each question also has Vicuna's answer. Its nine category labels split coding and math into separate groups, with seven coding and three math questions. This preserves a difference between the blog's eight-category description and the captured interface, rather than silently changing the blog. These counts are an inventory of publisher JSON, not new performance estimates.

The publisher JSON preserves the answers, GPT-4 assessments, and score pairs for every question. For illustration, question 1 asks for a Hawaii travel blog: the Alpaca–Vicuna pair is scored 7.0 and 10.0; the GPT-4 explanation says the former “provided a brief overview of the travel blog post but did not actually compose the blog post as requested”, while the latter composed one. The ChatGPT–Vicuna pair for that same question is scored 9.0 and 9.0. This is an example of what the judge values and of pair-specific scoring, not an independent factual check of the travel narratives. Answer transcripts and explanations are model outputs and are not adopted as facts about their subjects.

## Results

All numbers below are the publisher's preliminary results, with its qualifications retained. Source: blog Tables 1–2, evaluation prose, and Figure 3.

### Table 1: the source's comparison of training resources

| Model Name | LLaMA | Alpaca | Vicuna | Bard/ChatGPT |
|---|---|---|---|---|
| Dataset | Publicly available datasets (1T token) | Self-instruct from davinci-003 API (52K samples) | User-shared conversations (70K samples) | N/A |
| Training code | N/A | Available | Available | N/A |
| Evaluation metrics | Academic benchmark | Author evaluation | GPT-4 assessment | Mixed |
| Training cost (7B) | 82K GPU-hours | $500 (data) + $100 (training) | $140 (training) | N/A |
| Training cost (13B) | 135K GPU-hours | N/A | $300 (training) | N/A |

The table mixes pretraining resources and fine-tuning costs, GPU-hours and currency, and tokens, samples, and conversations. Preserve those units; it is not a controlled comparison of total development costs. `N/A` is the source table's entry, not evidence that a resource does not exist.

### Table 2: total scores assessed by GPT-4

| Baseline | Baseline Score | Vicuna Score |
|---|---|---|
| LLaMA-13B | 513.0 | 694.0 |
| Alpaca-13B | 583.0 | 704.0 |
| Bard | 664.0 | 655.5 |
| ChatGPT | 693.0 | 638.0 |

Each row is a separate pairwise comparison over 80 questions. Vicuna's differing totals are retained; they are not replaced by a single baseline-independent score. The blog reports Vicuna's total score as **92%** of ChatGPT's. That aggregate score ratio differs from the reported **45%** of questions on which Vicuna is rated better than or equal to ChatGPT. Figure 3's ChatGPT row shows **14** Vicuna wins, **22** ties, and **44** losses. The headline's **90%*** wording is a third, broadly phrased claim: the post says that preliminary GPT-4-based evaluations, “summarized in Figure 1, show that Vicuna achieves 90%* capability of Bard/ChatGPT”, and its asterisk carries the explicit non-scientific qualification. It is not a clinical accuracy rate or a general probability of answering correctly.

The blog reports GPT-4 prefers Vicuna to LLaMA and Alpaca in **more than 90%** of questions, and describes competitive performance against ChatGPT/Bard under this setup. It also reports that GPT-4 is not very good at judging coding/math tasks and that the assessment framework is not yet rigorous or mature. No confidence intervals, human-validation result, clinical evaluation, or general reliability estimate is supplied for these claims in this blog. The absence statement is scoped to the captured blog, not the team's later research.

### Limits of the reported result

The Limitations section describes weak reasoning/mathematics, possible problems identifying the model itself and ensuring factual accuracy, and insufficient optimization to guarantee safety or mitigate toxicity/bias. The demo uses OpenAI moderation to filter inappropriate user inputs; this does not establish that generated outputs are safe or correct. The evaluation discussion adds that the chatbots compared still face limitations, “such as struggling with basic math problems or having limited coding ability”. It also names training/test data contamination and the cost of creating new benchmarks, but as limits of existing open benchmarks that motivate the GPT-4 framework, not as limits of Vicuna. These limitations remain attached to the apparent conversational quality.

## Figures

The blog has three numbered figures. Figures 2 and 3 below are unchanged publisher PNGs copied from the immutable website archive; both were visually inspected. Figure 1 remains linked to its archived SVG, with reproduction/visual verification deferred. The unnumbered decorative Vicuna image and the demo video are retained in the raw archive and are not counted as additional scientific figures. Two source tables are transcribed in Results.

**Figure 1: Relative Response Quality Assessed by GPT-4\*.** Archived SVG. [figure-extract-deferred] This entry uses only the blog's figure-caption text and its statement that Figure 1 summarises the preliminary GPT-4-based evaluations behind the 90%* claim; no visual interpretation or in-figure value is asserted. The asterisk belongs to the source's evaluation qualification.

Source: Chiang et al. (2023), *Vicuna: An Open-Source Chatbot Impressing GPT-4 with 90%\* ChatGPT Quality*, Fig. 1.

*Figure omitted in the public edition; see Figure 2 in the [original paper](https://www.lmsys.org/blog/2023-03-30-vicuna/).*

**Figure 2: Workflow Overview.** The viewed image runs from user-shared conversations to supervised instruction fine-tuning on LLaMA, then branches to serving and evaluation. It labels FastChat serving, GPT-4 assessment, and SkyPilot cloud execution. This separates the training stage from the judge.

Source: Chiang et al. (2023), *Vicuna: An Open-Source Chatbot Impressing GPT-4 with 90%\* ChatGPT Quality*, Fig. 2.

*Figure omitted in the public edition; see Figure 3 in the [original paper](https://www.lmsys.org/blog/2023-03-30-vicuna/).*

**Figure 3: Response Comparison Assessed by GPT-4.** The viewed stacked bars show Vicuna wins, ties, and losses against LLaMA-13B, Alpaca-13B, Bard, and ChatGPT. The labels are outcome counts over questions, not the summed scores in Table 2 or the 92% ratio derived from them. The source's preliminary-evaluation caveat applies to the figure as well.

Source: Chiang et al. (2023), *Vicuna: An Open-Source Chatbot Impressing GPT-4 with 90%\* ChatGPT Quality*, Fig. 3.

## Key innovation

The source's practical contribution is the combination of conversational examples, a recipe adapted for multi-turn outputs and longer contexts, and training/serving infrastructure intended to make research chatbots affordable. It also proposes a GPT-4-based framework to automate chatbot assessment, while explicitly leaving rigorous evaluation unresolved. The blog does not claim a new base architecture or establish clinically reliable reasoning.

## Lineage

**Training-recipe constituent: Stanford Alpaca (withheld).** The Training section says “Our training recipe builds on top of Stanford’s alpaca with the following improvements”, and the improvements it lists change Alpaca's own recipe: the loss is adjusted for multi-turn conversations, and “we expand the max context length from 512 in alpaca to 2048”. Overview says the same of the artifact: “we enhanced the training scripts provided by Alpaca to better handle multi-turn conversations and long sequences.” Read together, these sentences describe Alpaca's training scripts and settings as modified and reused in Vicuna's recipe, not as an absent design idea. Under the vault's constituent-first role test (`_meta/decisions/0024` Q1, asked before Q2), that is a constituent, so `taori2023alpaca` is withheld from `lineage`. The owner's 2026-09-24 rulings (`_meta/decisions/0024` § Applied case, 2026-09-24) decided the analogous shape for a named architecture that a paper modifies and trains itself; they are the nearest precedent and do not by their terms decide a training recipe. The withholding rests on the sentences above. Q2 is not reached: its condition that the component's described mechanism does not contain the work fails, because the recipe contains Alpaca's scripts. Overview's sentence “Inspired by the Meta LLaMA and Stanford Alpaca project” is preserved; it names no idea of Alpaca's from which Vicuna's design came, it gives the same predicate to the base model, and under `_meta/decisions/0024` no such word decides a role by itself. Elsewhere the blog uses Alpaca as a comparator (Table 1 and the GPT-4 evaluation) and cites “the evaluation dataset used in Stanford’s Alpaca, self-instruct” as a benchmark that, it says, “can be effectively answered by SOTA chatbots”. The key would denote [Taori et al.'s official 2023 Alpaca source](https://crfm.stanford.edu/2023/03/13/alpaca.html). Alpaca is linked as a connection; it is a forward reference to a page the vault does not have. This is a role judgment on the source's sentences, not a claim that Alpaca was unimportant.

**Base-model ingredient: LLaMA.** Overview (“By fine-tuning a LLaMA base model on user-shared conversations collected from ShareGPT.com”) and Training (“Vicuna is created by fine-tuning a LLaMA base model”) describe the model being adapted. Overview's inspiration sentence is preserved, but the named model is present as a constituent. Under the same role test (`_meta/decisions/0024` Q1), `touvron2023llama` is withheld from `lineage`; fine-tuning a constituent does not turn it into an absent idea-source. [LLaMA (uses-base-model)](src-llama-2023.md) remains an explicit connection. This is a role judgment on the source's sentences, not a claim that LLaMA was unimportant.

**Other roles.** ShareGPT supplies data; GPT-4 is the judge and a question-generation tool; ChatGPT/Bard are comparators and ChatGPT conversations supply training examples. Gradient checkpointing, FlashAttention, and SkyPilot are described as implementation tools. Those statements are not converted into per-work ancestor keys. The quoted/role evidence comes from the complete captured blog, especially Overview, Training, Serving, and How To Evaluate a Chatbot?.

**Later work.** The captured editorial additions explicitly say the team extended the GPT-4 evaluation idea into [*Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*](https://arxiv.org/abs/2306.05685), a separate later paper whose title/identifier were checked at arXiv. This records the source's own led-to statement; it imports none of that paper's results into Vicuna's blog evaluation.

## Connections

- [src-llama-2023](src-llama-2023.md) (uses-base-model) — the blog's named pretrained model being fine-tuned; the linked page is a separate source.
- src-alpaca-2023 (uses) — Alpaca's training scripts and recipe, which the blog says it enhanced (multi-turn loss; context length from 512 to 2048); also a comparator in Table 1 and the GPT-4 evaluation.
- [fine-tuning](../concepts/fine-tuning.md) (uses) — the described adaptation of an existing language model.
- [instruction-tuning](../concepts/instruction-tuning.md) (illustrates) — Figure 2 explicitly describes supervised instruction fine-tuning; the linked concept page's own scope/caveats remain in force.
- [language-model](../concepts/language-model.md) (uses) — background vocabulary for the chatbot's underlying model.
- [prompting](../concepts/prompting.md) (uses) — instructions to GPT-4 for question generation and pairwise assessment.

## Common confusions

- **Score ratio, wins/ties, and accuracy.** Table 2's 92% and the blog's 45% have different definitions. Neither establishes clinical accuracy or general factual truthfulness.
- **Training assistant and evaluation judge.** ChatGPT conversations supply adaptation examples; GPT-4 generates evaluation questions and assesses outputs. Figure 2 depicts the supervised training and assessment as separate stages.
- **Base model and adapted chatbot.** Vicuna fine-tunes LLaMA; a comparison with LLaMA is not a claim that the two are the same artifact.
- **Code release and unrestricted use.** The captured License section separately states code licensing (Apache License 2.0) and non-commercial demo/model-related constraints, while the opening summary calls the code and weights available for non-commercial use; the title's open-source wording does not settle legal permissions.
- **Blog and later evaluation paper.** The linked MT-Bench/Chatbot Arena paper is not the identifier or scientific evidence for this March 2023 post.
- **Corpus counts.** Approximately 70K conversations is not a token count, and the source's 40x multiplier is not explained by dividing it by Alpaca's 52K samples.

## Glossary terms

- **Supervised instruction fine-tuning:** the Figure 2 training stage, using conversation examples and loss on chatbot outputs; see [instruction-tuning](../concepts/instruction-tuning.md).
- **Multi-turn conversation:** context spanning successive user/assistant exchanges, which the recipe adapts its loss to handle.
- **Pairwise judge:** GPT-4 assesses two model answers to one question together under a prompted rubric.
- **Total score:** the sum of the GPT-4 scores obtained by each model across the 80 questions within one baseline–Vicuna comparison pair, giving two totals per pair, as defined in the blog.
- **Managed spot training:** the SkyPilot route described as using cheaper spot instances with recovery from preemptions and automatic zone switching.
- **FSDP:** PyTorch's distributed-training component named in Overview; its mechanics are not defined by this source.
- **FastChat:** the training/serving/evaluation code project linked by the team and named in Figure 2.

## Quotes

> “Further rigorous evaluation is needed.”

— Asterisk footnote beneath the introductory image, captured blog.

> “solely on the chatbot's output”

— Training, Multi-turn conversations bullet, captured blog.

## Open Questions

- How well does the GPT-4 rubric agree with reliable human evaluation, especially for coding and mathematics, where the authors report judge limitations?
- How should a standardized chatbot benchmark address the source's concerns about contamination, hallucinations, and benchmark-development cost?
- Which training modifications account for which gains? This blog provides no isolated ablation resolving that question.
- What precisely is counted by the Training section's 40x dataset statement? The captured post does not supply its measurement basis.
- How were the filtered conversation corpus and its quality controls implemented in full? The source gives a summary and says there is no plan to release the dataset.
- What additional safeguards or validation would be needed for any health-research application? This is a reader's application question, not a clinical-use claim supported by the blog.
