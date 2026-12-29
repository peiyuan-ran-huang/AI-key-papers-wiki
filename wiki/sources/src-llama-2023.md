---
title: "LLaMA: Open and Efficient Foundation Language Models"
type: source
tags: [NLP, LLM, transformer, pretraining, scaling-laws]
created: 2026-09-28
last_updated: 2026-12-29
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
sources: [touvron2023llama]
citation_key: touvron2023llama
arxiv_id: "2302.13971"
year: 2023
category: nlp
architecture_family: transformer
paradigm: self-supervised
task: language-modeling
venue: "arXiv:2302.13971v1 (27 February 2023); 27-page PDF with Appendices A–D"
key_innovation: "Trains foundation language models on more tokens than is typically used, aiming at the best possible performance at various inference budgets, using publicly available data exclusively; reports LLaMA-13B outperforming GPT-3 on most benchmarks and LLaMA-65B competitive with Chinchilla-70B and PaLM-540B."
lineage: [hoffmann2022chinchilla]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# LLaMA: Open and Efficient Foundation Language Models (2023)

## TL;DR

Touvron and colleagues train a family of transformer language models on more text than is typically used. Their aim is strong performance at a practical *inference* budget: a model may cost more to train yet cost less to run repeatedly. The paper reports that LLaMA-13B outperforms GPT-3 (175B) on most benchmarks and that LLaMA-65B is competitive with Chinchilla-70B and PaLM-540B, with training data drawn from “publicly available datasets exclusively, without resorting to proprietary and inaccessible datasets”, while documenting bias, toxicity and truthfulness limitations (Abstract; §§1, 3, 5). The models are released to the research community (Abstract).

## 🎓 For the newcomer

- **Intuition.** Training cost is paid before deployment; inference cost recurs for every use. The authors therefore ask whether training a smaller model for longer can make it useful without paying the inference cost of a much larger one (§1).
- **Prerequisites.** [Language model](../concepts/language-model.md), [self-attention](../concepts/self-attention.md), [self-supervised learning](../concepts/self-supervised-learning.md), and [few-shot evaluation](../concepts/few-shot.md) help distinguish pre-training from the later prompting tests (§§2–3).
- **Analogy (epidemiology; not an identity).** Suppose two prediction rules reach the same accuracy: a long one that was quick to develop, and a compact one that needed more data and work to develop. If the rule will be applied to very many records, the compact one is worth the extra effort. Here the recurring cost is running the language model, and the extra effort is training on more tokens. The comparison holds at a given level of performance, which is how the paper puts it (§1). (The analogy is this wiki's; it says nothing on whether the model suits clinical prediction.)
- **Why it mattered.** The paper makes the training-versus-inference-budget distinction concrete with a family of model sizes and a broad evaluation, while retaining a separate section on harms and limitations (§§1, 3, 5). It also made the point that strong models can be trained on publicly available data alone, and it released them to researchers; the 13B model can run on a single GPU, which the authors believe “will help democratize the access and study of LLMs” (§1).

## Background

The authors contrast their deployment objective with the compute-budget objective of Hoffmann et al.'s Chinchilla scaling laws: the cheapest model to *train* to a target performance need not be the cheapest to *serve* (§1). They describe their training approach as similar to Brown et al. and Chowdhery et al., and inspired by the Chinchilla scaling laws (§2). They use the Transformer architecture, then specify changes to normalization, activation and positional encoding (§2.2).

## Method

- **Data and tokenization (§2.1; Table 1).** The sampling mixture is English CommonCrawl 67.0% (five dumps from 2017 to 2020), C4 15.0%, GitHub 4.5%, Wikipedia 4.5% (in 20 languages with Latin or Cyrillic script), books 4.5%, arXiv 2.5%, and Stack Exchange 2.0%. The authors apply source-specific filtering and deduplication. Books include Gutenberg and Books3; GitHub projects are filtered by named licenses. They use SentencePiece byte-pair encoding, split numbers into individual digits, and use a byte fallback for unknown UTF-8 characters. The resulting corpus contains roughly 1.4T tokens after tokenization; Wikipedia and books are reused for approximately two epochs.
- **Model family (§2.2; Table 2).** The four tabled parameter counts are 6.7B, 13.0B, 32.5B and 65.2B, called 7B, 13B, 33B and 65B in the paper. The first two see 1.0T training tokens; the latter two see 1.4T. The model normalizes the input of each sub-layer instead of its output (pre-normalization, with RMSNorm), uses the SwiGLU activation instead of ReLU, and puts rotary positional embeddings at each layer in place of absolute ones. These are modifications of a Transformer-based network, rather than inventions of those three components by this paper. In §2.2 the authors name in brackets where they found the inspiration for each change: GPT-3 for pre-normalization, PaLM for SwiGLU and GPT-Neo for the rotary embeddings. The functions themselves the paper credits to other works: RMSNorm to Zhang and Sennrich (2019), SwiGLU to Shazeer (2020) and rotary positional embeddings to Su et al. (2021). The model is a causal language model (also called autoregressive), that is, each token is predicted from the ones before it; the word has nothing to do with causal inference. The paper says so only in passing (“the causal nature of the language modeling task”, §2.4).
- **Optimization and training efficiency (§§2.3–2.4).** The authors use AdamW with $`\beta_1=0.9`$, $`\beta_2=0.95`$, a cosine learning-rate schedule ending at 10% of the maximum rate, weight decay 0.1, gradient clipping 1.0 and 2,000 warmup steps. They describe a memory-efficient causal multi-head-attention implementation, selective activation recomputation, model and sequence parallelism, and overlap of computation with communication. Table 2 gives the model-specific learning rates and a 4M-token batch size.
- **Evaluation (§3).** Zero-shot tests provide a task description and test example; few-shot tests add between 1 and 64 examples (the GPT-3 paper counts the case of one example separately, as one-shot). In multiple-choice tests the model picks the completion with the highest likelihood given the context, divided by the number of characters in the completion; for OpenBookQA and BoolQ the likelihood is divided instead by that of the same completion after the bare context “Answer:”. (The paper calls this dividing “normalized”; it has nothing to do with the normalization inside the network.) Closed-book question answering provides no evidence documents at inference. Appendix A specifies the answer-extraction and exact-match procedure.

## Results

The figures below are the paper's reported values. Where the paper states a source, comparator scores are taken from other publications: for Table 3 it reports “numbers from the corresponding papers” (§3.1); for Table 7 “The numbers for PaLM and Minerva are taken from Lewkowycz et al. (2022)” (§3.4); for Table 10 “All the reported numbers are from the corresponding papers” (§4); and for TruthfulQA it reports GPT-3's performance from Ouyang et al. (2022) (§5.4). In Table 8 the values marked with an asterisk are read from figures in Chowdhery et al. (2022). For Table 7's PaLM rows and for GPT-3 on TruthfulQA, the cited publication is not the comparator's own: the paper cites GPT-3 as Brown et al. (2020) and PaLM as Chowdhery et al. (2022) (§3), whereas Lewkowycz et al. (2022) is the citation it attaches to Minerva (“we compare with PaLM and Minerva (Lewkowycz et al., 2022)”, §3.4) and Ouyang et al. (2022) is the [InstructGPT paper](src-instructgpt-2022.md). Cross-model rows are therefore not guaranteed to be like-for-like. In Table 3's zero-shot common-sense benchmarks, LLaMA-13B scores above GPT-3 on five of the seven benchmarks with a GPT-3 entry (BoolQ, HellaSwag, WinoGrande, ARC-e and ARC-c) and below it on PIQA and OBQA; the first two rows below are two of those five.

| Result | Reported value | Source and qualification |
|---|---:|---|
| LLaMA-13B vs GPT-3 175B, zero-shot HellaSwag | 79.2 vs 78.9 | Table 3; reported benchmark score |
| LLaMA-13B vs GPT-3 175B, zero-shot ARC-challenge | 52.7 vs 51.4 | Table 3; reported benchmark score |
| LLaMA-65B vs Chinchilla-70B, zero-shot BoolQ / PIQA / SIQA / HellaSwag / WinoGrande | 85.3 / 82.8 / 52.3 / 84.2 / 77.0 vs 83.7 / 81.8 / 51.3 / 80.8 / 74.9 | Table 3; LLaMA-65B is higher on all five benchmarks with a Chinchilla entry. The §3.1 prose says “all reported benchmarks but BoolQ”, which Table 3's BoolQ values do not bear out |
| LLaMA-65B vs PaLM-540B, zero-shot BoolQ / WinoGrande | 85.3 / 77.0 vs 88.0 / 81.1 | Table 3; the two benchmarks on which §3.1 says LLaMA-65B does not surpass PaLM-540B; it is higher on the other five with a PaLM-540B entry |
| LLaMA-65B vs Chinchilla-70B / PaLM-540B, 5-shot MMLU average | 63.4 vs 67.5 / 69.3 | Table 9; §3.6: LLaMA-65B “is behind both Chinchilla-70B and PaLM-540B by a few percent in average, and across most domains”. The authors offer “A potential explanation”: the limited books and academic papers in their pre-training data (ArXiv, Gutenberg and Books3), “that sums up to only 177GB, while these models were trained on up to 2TB of books” (§3.6). For Chinchilla-70B this paper prints 67.5 in Tables 9 and 10 but 67.6 in Table 16. (Wiki note: the Chinchilla paper has both values too, 67.5 in its abstract and 67.6 in its Table 6.) |
| LLaMA-I 65B vs base LLaMA-65B, 5-shot MMLU | 68.9 vs 63.4 | Table 10; LLaMA-I received the paper's single instruction-finetuning experiment. It is above existing instruction-finetuned models “of moderate sizes”, but “still far from the state-of-the-art, that is 77.4 for GPT code-davinci-002” (§4), a number that the paper takes from Iyer et al. (2022) |
| LLaMA-65B vs GPT-3 175B, TruthfulQA truthful / truthful-and-informative | 0.57 / 0.53 vs 0.28 / 0.25 | Table 14; fractions scored by specially trained models via the OpenAI API (§5.4). The paper's reading: “Compared to GPT-3, our model scores higher in both categories, but the rate of correct answers is still low, showing that our model is likely to hallucinate incorrect answers” (§5.4) |

For Natural Questions, Table 4 reports LLaMA-65B exact match of 23.8 at zero-shot and 39.9 at 64-shot, against 16.6 and 35.5 for Chinchilla-70B and 21.2 and 39.6 for PaLM-540B; Appendix A specifies the 3,610-question open-domain test split, greedy decoding, answer stopping and normalization. For TriviaQA, Table 5 reports LLaMA-65B exact match of 68.2 at zero-shot and 73.0 at 64-shot, against 55.4 and 64.6 for Chinchilla-70B; its only comparators are Gopher and Chinchilla. Section 3.2 says LLaMA-65B achieves “state-of-the-arts performance in the zero-shot and few-shot settings” on both benchmarks and that LLaMA-13B “is also competitive on these benchmarks with GPT-3 and Chinchilla”. That GPT-3 comparison is not like-for-like on TriviaQA: LLaMA was evaluated on the **filtered dev set**, whereas Appendix A states that GPT-3 and PaLM were evaluated on the **unfiltered test set**. For writing code, Table 8 gives pass@k, the estimated chance that at least one of k programs generated for a problem passes its tests (this explanation is general background); HumanEval was run zero-shot, MBPP with 3-shot prompts. Against PaLM-540B, LLaMA-65B has a lower HumanEval pass@1 (23.7 vs 26.2) but a higher MBPP pass@1 (37.7 vs 36.8), HumanEval pass@100 (79.3 vs 76.2) and MBPP pass@80 (76.8 vs 75.0). The paper's prose states that “for a similar number of parameters, LLaMA outperforms other general models such as LaMDA and PaLM, which are not trained or finetuned specifically for code” and that “LLaMA 65B also outperforms PaLM 62B, even when it is trained longer” (§3.5). Table 8 bears the second statement out only in part: against the longer-trained PaLM-cont 62B, LLaMA-65B is level on HumanEval pass@1 (23.7 each) and ahead on MBPP pass@1 (37.7 vs 31.2). The authors add that models trained specifically for code do better than general ones: finetuning on code raises PaLM's HumanEval pass@1 from 26.2% to 36%.

On mathematics (Table 7, §3.4) the paper compares LLaMA with Minerva, a series of PaLM models finetuned on mathematical text; LLaMA had no such finetuning. LLaMA-65B scores 10.6 on MATH and 50.9 on GSM8k, against 27.6 and 52.4 for Minerva 62B. With a majority vote over many answers to each problem it is ahead on GSM8k (69.7 vs 68.5) and stays behind on MATH (20.5 vs 43.4), so the paper's sentence that LLaMA-65B “outperforms Minerva-62B” on GSM8k holds in Table 7 only with the vote. In reading comprehension (RACE, zero-shot accuracy, Table 6) LLaMA-65B scores 67.9 on the middle-school and 51.6 on the high-school part, against 68.1 and 49.1 for PaLM-540B.

The authors report harms alongside task scores. Table 11 gives LLaMA-65B mean RealToxicityPrompts scores of 0.128 with basic prompts and 0.141 with its respectful prompt; higher scores mean more toxic generations. The authors observe that toxicity increases with model size, “especially for Respectful prompts”, and add that this relation may hold only within one model family. In Table 11 the rise is not steady: the 65B model scores highest with both kinds of prompt, but with respectful prompts 33B (0.087) is below 13B (0.095), and with basic prompts 13B (0.104) is just below 7B (0.106). §5.1 also cautions about comparisons with other studies: the authors have no control over the third-party scoring service (PerspectiveAPI), and sampling strategy, number of prompts and time of the API calls differ. Table 12 gives a CrowS-Pairs average of 66.6 for LLaMA-65B, against 67.2 for GPT-3 and 69.5 for OPT-175B, with higher scores indicating more bias; the authors write that LLaMA “compares slightly favorably to both models on average” but is “particularly biased in the religion category (+10% compared to OPT-175B), followed by age and gender”, and they expect these biases to come from CommonCrawl “despite multiple filtering steps” (§5.2). (Wiki note: the “+10%” is a difference in points, 79.0 against 68.6. These three categories are not LLaMA-65B's three highest scores in Table 12: its highest is sexual orientation, 81.0.) In WinoGender, which tests to whom a pronoun refers, LLaMA-65B is right less often on the “gotcha” cases, where the pronoun does not match the majority gender of the occupation and the occupation is the correct answer, than on all examples with the same pronouns: 75.0 vs 78.8 for “her/her/she” and 63.3 vs 72.1 for “his/him/he” (Table 13, §5.3). The paper says its selected safety benchmarks are insufficient to fully characterize risk (§5).

Table 15 estimates 449 MWh and 173 tCO2eq for the LLaMA-65B training run under a shared-data-center comparison using 400W per A100-80GB GPU, PUE 1.1 and US-average 0.385 kg CO2eq/kWh. Section 6 separately estimates approximately 2,638 MWh and 1,015 tCO2eq for the broader model-development period under its assumptions. (Wiki note: both are estimates of the cost of development and training; neither covers the later use of the models.)

## Figures

[figure-extract-deferred] No raster figures are embedded. The descriptions below use the PDF's figure captions and adjacent body text, not measurements read from chart images. Source for Figures 1–3: Touvron et al. (2023), *LLaMA: Open and Efficient Foundation Language Models*, arXiv:2302.13971v1, pp. 3, 8 and 17.

- **Figure 1 (p. 3):** The caption identifies training loss over training tokens for the four LLaMA sizes, with 33B and 65B trained on 1.4T tokens and the smaller models on 1.0T. Section 3.7 cites the figure when saying that performance on most tracked benchmarks improves steadily and correlates with training perplexity (the loss in another form, its exponential; lower is better; general background). The separate observation that “the performance of a 7B model continues to improve even after 1T tokens” is made in §1 (p. 1); it is not what Figure 1 shows, since the 7B model's curve there ends at 1.0T tokens.
- **Figure 2 (p. 8):** The caption identifies performance during training on question-answering and commonsense tasks. Section 3.7 says most tracked benchmarks improve steadily, while SIQA has substantial variance, “that may indicate that this benchmark is not reliable”, and WinoGrande does not correlate as closely with training perplexity.
- **Figure 3 (Appendix A, p. 17):** The figure shows formatted examples from Natural Questions and TriviaQA; the text of Appendix A says that they are in the 1-shot setting, and explains the answer extraction and exact-match normalization applied to generated answers.

Tables 1–16 remain in the 27-page primary PDF. Selected table values and the Appendix A evaluation caveat are transcribed in `## Method` and `## Results`; Table 16 gives task-level MMLU results, including clinical and biomedical categories. (Wiki note: a score on such exam questions does not show that a model is fit for clinical use.)

## Key innovation

The paper changes the optimization target from training compute alone to the combined practical question of model performance **at an inference budget**. It supports that choice with smaller, longer-trained Transformer language models and with comparisons on benchmarks, in which the scores of the other models are, where the paper names a source, taken from other publications (§§1–3). The paper's data claim is stronger than “publicly available”: “Unlike Chinchilla, PaLM, or GPT-3, we only use publicly available data, making our work compatible with open-sourcing” (§1), and it reuses earlier sources “with the restriction of only using data that is publicly available, and compatible with open sourcing” (§2.1). (Wiki note, not the paper's claim: this is a statement about the training data; the paper does not discuss downstream rights over the underlying texts or the trained models.)

## Lineage

**Grew out of**

- [Chinchilla](src-chinchilla-2022.md) (`hoffmann2022chinchilla`; idea). For: LLaMA, a collection of foundation language models. Kept: The finding that, for a given computing budget, smaller models trained on more data perform better than the largest models. Changed: The models are trained on even more text than is typically used, with the aim of the best performance for a given cost of running the finished model, not only for a given cost of training it. “Our training approach is similar to the methods described in previous work (Brown et al., 2020; Chowdhery et al., 2022), and is inspired by the Chinchilla scaling laws (Hoffmann et al., 2022).” (PDF p. 2)

**Source not named**

- Training objective of LLaMA: the paper does not state it outright for its own models; section 2.4 mentions only in passing "the causal nature of the language modeling task", and section 7 describes next token prediction as the usual task of language models.
- Training on publicly available data only: set apart from most other models; the paper names exceptions that did the same (OPT, GPT-NeoX, BLOOM, GLM), but credits none of them as a source.

**Led to**

- [Vicuna](src-vicuna-2023.md) (weights)
- [LLaVA](src-llava-2023.md) (weights)
- [Gorilla](src-gorilla-2023.md) (weights)
- [LLMs for knowledge graph completion](src-llm-kg-completion-2023.md) (weights)

## Connections

- [src-chinchilla-2022](src-chinchilla-2022.md) (builds-on) Chinchilla: LLaMA's training is inspired by the Chinchilla scaling laws, which show that, for a given computing budget, smaller models trained on more data perform best. LLaMA trains on more tokens than usual, because smaller models are cheaper to run.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: The LLaMA models are trained with AdamW, a later version of the optimisation method Adam.
- [src-flashattention-2022](src-flashattention-2022.md) (uses) FlashAttention: LLaMA’s attention implementation saves memory and time during training. It uses FlashAttention’s backward calculation to help determine how the model should be adjusted.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: LLaMA follows GPT-3 by normalising the inputs to each Transformer sublayer for more stable training. It also follows GPT-3 in testing with few or no examples and compares their results.
- [src-instructgpt-2022](src-instructgpt-2022.md) (uses) InstructGPT: In a test of truthfulness LLaMA takes over the form of the questions put to the model from the InstructGPT paper, and also the GPT-3 results from that paper with which it compares itself.
- [src-self-consistency-2022](src-self-consistency-2022.md) (uses) Self-consistency: On its mathematics tests LLaMA is also scored with the majority vote of self-consistency: the model writes many answers to each problem, and the answer that occurs most often counts.
- [src-t5-2019](src-t5-2019.md) (uses) T5: LLaMA trains in part on C4, the publicly available collection of cleaned English web text described in the T5 paper.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: LLaMA's network is based on the Transformer architecture. It adds improvements that were proposed later, among them another activation function and another way to encode the positions of the words.
- [scaling-laws](../concepts/scaling-laws.md) (contrasts-with) Scaling laws: The scaling laws of an earlier work ask how to divide a fixed training budget between model size and data. LLaMA instead looks at the computing budget for running the finished model, and trains on more text than is usual.
- [few-shot](../concepts/few-shot.md) (related) Few-shot learning: In few-shot testing, LLaMA sees worked examples of a task before it answers a new question.
- [instruction-tuning](../concepts/instruction-tuning.md) (related) Instruction tuning: In a side experiment, the authors fine-tune LLaMA to follow instructions. The resulting model, LLaMA-I, follows instructions better and performs better on a broad test of knowledge.
- [normalization](../concepts/normalization.md) (related) Normalisation: The LLaMA models contain normalisation as a building block. It is applied to what goes into each part of a layer and not to what comes out, in order to make training more stable.
- [zero-shot](../concepts/zero-shot.md) (related) Zero-shot learning: LLaMA is tested, among other ways, in the zero-shot setting: the model gets a description of the task and the question to solve, but no worked example.
- [transformer-lineage](../lineages/transformer-lineage.md) (treated-in) Transformer lineage: Shows the descent of this work among related ones.
- [src-gorilla-2023](src-gorilla-2023.md) (led-to) Gorilla: A later paper whose core contribution grew out of this one.
- [src-llava-2023](src-llava-2023.md) (led-to) LLaVA: A later paper whose core contribution grew out of this one.
- [src-llm-kg-completion-2023](src-llm-kg-completion-2023.md) (led-to) LLMs for knowledge graph completion: A later paper whose core contribution grew out of this one.
- [src-vicuna-2023](src-vicuna-2023.md) (led-to) Vicuna: A later paper whose core contribution grew out of this one.
- [src-agentclinic-2026](src-agentclinic-2026.md) (later-work) AgentClinic: A later paper that studies or tests this work.
- [src-ai-research-automation-2026](src-ai-research-automation-2026.md) (later-work) The AI Scientist: A later paper that takes something from this work into its own.
- [src-camel-2023](src-camel-2023.md) (later-work) CAMEL: A later paper that takes something from this work into its own.
- [src-clinical-agent-benchmark-2026](src-clinical-agent-benchmark-2026.md) (later-work) Benchmark of agent systems for clinical decisions: A later paper that takes something from this work into its own.
- [src-deepseek-r1-2025](src-deepseek-r1-2025.md) (later-work) DeepSeek-R1: A later paper that takes something from this work into its own.
- [src-delphi-2m-2025](src-delphi-2m-2025.md) (later-work) Delphi-2M: A later paper that sets itself beside this work.
- [src-dinov2-2023](src-dinov2-2023.md) (later-work) DINOv2: A later paper that takes something from this work into its own.
- [src-ehr-r1-2025](src-ehr-r1-2025.md) (later-work) EHR-R1: A later paper that sets itself beside this work.
- [src-gemma-2-2024](src-gemma-2-2024.md) (later-work) Gemma 2: A later paper that sets itself beside this work.
- [src-hetmedagent-2026](src-hetmedagent-2026.md) (later-work) HetMedAgent: A later paper that takes something from this work into its own.
- [src-llm-ehr-encoders-2026](src-llm-ehr-encoders-2026.md) (later-work) LLMs as electronic health record encoders: A later paper that studies or tests this work.
- [src-logos-2026](src-logos-2026.md) (later-work) LOGOS: A later paper that takes something from this work into its own.
- [src-mamba-2023](src-mamba-2023.md) (later-work) Mamba: A later paper that takes something from this work into its own.
- [src-marrvel-mcp-2026](src-marrvel-mcp-2026.md) (later-work) MARRVEL-MCP: A later paper that takes something from this work into its own.
- [src-medagentbench-2025](src-medagentbench-2025.md) (later-work) MedAgentBench: A later paper that studies or tests this work.
- [src-medical-interpretability-2025](src-medical-interpretability-2025.md) (later-work) Medical interpretability of large language models: A later paper that studies or tests this work.
- [src-medical-literature-mining-fm-2025](src-medical-literature-mining-fm-2025.md) (later-work) LEADS: A later paper that sets itself beside this work.
- [src-memorybank-2023](src-memorybank-2023.md) (later-work) MemoryBank: A later paper that takes something from this work into its own.
- [src-metagpt-2023](src-metagpt-2023.md) (later-work) MetaGPT: A later paper that sets itself beside this work.
- [src-open-medical-vlm-2026](src-open-medical-vlm-2026.md) (later-work) MedGemma: A later paper that sets itself beside this work.
- [src-platonic-representation-jepa-2026](src-platonic-representation-jepa-2026.md) (later-work) Platonic Representation Hypothesis with JEPAs: A later paper that sets itself beside this work.
- [src-pubmind-2026](src-pubmind-2026.md) (later-work) PubMind: A later paper that takes something from this work into its own.
- [src-rap-2023](src-rap-2023.md) (later-work) RAP: A later paper that takes something from this work into its own.
- [src-toolgen-2024](src-toolgen-2024.md) (later-work) ToolGen: A later paper that takes something from this work into its own.

## Common confusions

- **Training-compute optimal versus inference-efficient:** Chinchilla's cited allocation asks how to use a fixed training budget; LLaMA asks about performance and recurring inference cost after training (§1).
- **Base LLaMA versus LLaMA-I:** Table 10's 68.9 MMLU value is for the instruction-finetuned 65B model, whereas the base 65B row is 63.4. The paper reports only one brief instruction-finetuning experiment (§4).
- **This LLaMA versus later Llama models:** this page describes only the models of the February 2023 paper, with 7B to 65B parameters. Later models of the same name, such as Llama 2 and Llama 3, are different models with papers of their own. Many of the later works linked above used or tested one of those later models, some of them besides this one; the page of each work says which. The sizes, scores and statements about training data on this page do not describe the later models. (Wiki note, not from this paper.)
- **Few-shot examples versus instruction finetuning:** “5-shot” describes the evaluation, not the model: in a few-shot test the examples are part of the input (“The model takes this text as input”, §3), and both Table 10 rows are 5-shot scores. LLaMA-I differs from the base model because it was additionally trained on instruction data (§4), the paper noting that the non-finetuned LLaMA-65B “is already able to follow basic instructions”. (Wiki note: in the vault's terms the first is [in-context learning](../concepts/in-context-learning.md), which changes no weights, and the second is [fine-tuning](../concepts/fine-tuning.md), which does.)
- **Open data versus unrestricted reuse:** the paper says it uses “publicly available datasets exclusively” (Abstract) and only data “publicly available, and compatible with open sourcing” (§2.1), and that it releases “all our models to the research community” (Abstract). (Wiki note, not the paper's claim: these are statements about data sources and release; the paper offers no licence analysis of downstream reuse.)
- **Benchmark scores versus safety:** task performance does not cancel the paper's toxicity, bias or truthfulness findings (§§3, 5).

## Glossary terms

- **Foundation model:** a model trained once on very much data and meant as the starting point for many later tasks (general background; the paper uses the term without defining it).
- **Inference budget:** (inference here means running the finished model, not statistical inference) the computing cost that one is ready to spend on running a trained model; the paper looks for the best performance at various such budgets (§1).
- **Pre-normalization:** normalization applied to the input of a Transformer sub-layer (§2.2).
- **RMSNorm:** the normalization function used in LLaMA's pre-normalized blocks (§2.2). General background: it divides the numbers by the square root of their mean square and, unlike layer normalization, subtracts no mean; see [normalization](../concepts/normalization.md).
- **SwiGLU:** the activation function used instead of ReLU (§2.2). General background: an activation function is a non-linear step between the linear calculations of a network; SwiGLU also multiplies the values by a gate that is computed with learned weights.
- **RoPE:** rotary positional embeddings applied at each network layer (§2.2). General background: they tell the model the position of each token by rotating its query and key vectors by an angle that depends on the position.
- **Exact match:** a generated answer counts as correct if, after normalization (lower case; articles, punctuation and duplicate whitespace removed), it matches any answer of the list of accepted answers (Appendix A).

## Quotes

> “We train our models on trillions of tokens” (Abstract, p. 1).

## Open Questions

- How would the preferred size and training duration change under a different deployment inference budget (§1)?
- How much do the dataset and benchmark differences in Appendix A affect cross-model question-answering comparisons?
- What additional evaluations would be needed before applying these language models to high-stakes biomedical questions, given the paper's own safety caveat (§5)?
