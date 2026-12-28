---
title: "DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning"
type: source
tags: [LLM, RL, reasoning, post-training, distillation]
created: 2026-11-27
last_updated: 2026-12-28
status: cross-verified
sources: [guo2025deepseekr1]
citation_key: guo2025deepseekr1
doi: "10.1038/s41586-025-09422-z"
year: 2025
category: rl
architecture_family: transformer
paradigm: reinforcement-learning
task: language-model-reasoning
venue: Nature
key_innovation: "Outcome-based reinforcement learning on a pretrained base model elicited longer and more reflective reasoning behaviour, which a multistage pipeline combined with supervised data and preference alignment."
lineage: [hinton2015distilling, grattafiori2024llama3, deepseekai2024deepseekv3, qwenteam2024qwen25, shao2024deepseekmath]
audit_scope: facts-and-teaching
audited_on: 2026-12-16
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-16
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning (2025)

## TL;DR

Guo et al. trained DeepSeek-R1-Zero by rewarding a pretrained language model's answer correctness and output format. Its mathematics scores increased and its responses grew longer during training. DeepSeek-R1 added supervised examples and rewards from learned preference models to improve how the model communicates and follows instructions.

## 🎓 For the newcomer

- **Intuition** — Give the model a problem and let it try several answers. Score each attempt with an answer key or tests. Update the model so that it more often produces attempts that scored well among its tries for that question. The model generates the intermediate work itself. The final R1 pipeline also teaches the model to present its work readably and respond to requests for which checking a single right answer is difficult.
- **Prerequisites** — A [language-model](../concepts/language-model.md) assigns probabilities to possible continuations. [Chain-of-thought prompting](src-cot-2022.md) elicits intermediate steps at generation time. [Proximal policy optimization](src-ppo-2017.md) provides context for updating a policy while limiting the effect of large probability changes. [Self-consistency](src-self-consistency-2022.md) aggregates answers from multiple sampled attempts. Supervised [fine-tuning](../concepts/fine-tuning.md) continues training a pretrained model on example inputs and outputs.
- **Analogy** — Imagine comparing several pipelines on a simulated cohort where the true effect is known. You can score each pipeline's final estimate against the known effect without supplying a reference sequence of analytic decisions. In R1-Zero, the model is the system learning from such scores. In epidemiology, the truth needed for that scoring is usually unavailable in the observed data. A readable explanation also gives no guarantee that an estimate is valid.
- **Why it mattered** — The experiment showed that a strong pretrained checkpoint can improve on verifiable reasoning tasks through reward-based practice without a supervised reasoning warm-up. The final pipeline and smaller distilled models illustrate different ways to use the resulting trajectories.

## Background

The paper distinguishes reasoning elicited by prompting from reasoning reinforced during post-training. Conventional supervised fine-tuning (SFT) trains on provided input–output pairs. The R1-Zero experiment asks what can be learned by skipping SFT before reinforcement learning (RL) and using scored attempts from the model itself. The authors frame this as a way to let the model explore solution strategies beyond the demonstrations supplied in conventional SFT. DeepSeek-V3 Base is the starting checkpoint. The instructed DeepSeek-V3 has a separate role in data preparation and judging. The authors state that the pretraining data contain a substantial amount of mathematics and code, indicating that the base model “has been exposed to a significant volume of reasoning trace data”. They add that some web pages in those data hold OpenAI-model-generated answers, which may have passed on knowledge from other models indirectly. The comparison concerns post-training (main article, p. 633 and Supplementary Information §1). This page uses the Nature version of record and its journal Supplementary Information.

## Method

**Backbone.** DeepSeek-R1 uses the DeepSeek-V3 Base language model. The supplement describes its [mixture-of-experts](src-moe-2017.md) architecture with multi-head latent attention. Supplementary Table 5 lists **671B** total parameters and **37B** activated parameters for R1. The training procedure is the contribution examined here.

**Group Relative Policy Optimization (GRPO).** For a question $`q`$, sample $`G`$ outputs $`\{o_1,\ldots,o_G\}`$ from the old policy $`\pi_{\theta_{\mathrm{old}}}`$. Score them with rewards $`\{r_1,\ldots,r_G\}`$. For each output, use the group-standardized advantage (Methods, Eq. (3)).

```math
A_i = \frac{r_i-\mathop{\mathrm{mean}}\nolimits(\{r_1,\ldots,r_G\})}
           {\mathop{\mathrm{std}}\nolimits(\{r_1,\ldots,r_G\})}.
```

The objective averages a clipped surrogate over outputs and subtracts a KL-divergence term weighted by $`\beta`$ (Methods, Eqs. (1)–(2)). The surrogate uses the smaller of the probability ratio $`\pi_\theta(o_i\mid q)/\pi_{\theta_{\mathrm{old}}}(o_i\mid q)`$ times $`A_i`$ and the same advantage times the ratio clipped to $`[1-\epsilon,1+\epsilon]`$. For the first RL stage of DeepSeek-R1, Methods sets $`\epsilon`$ to **10**. The KL term compares $`\pi_\theta`$ with $`\pi_{\mathrm{ref}}`$. The group scores replace the separate learned value model used to estimate advantages in the PPO comparison. The reference policy still supplies the KL comparison (Extended Data Fig. 2, Supplementary Information §1.3).

**DeepSeek-R1-Zero.** Start RL directly from DeepSeek-V3 Base. A prompt template separates the reasoning trace and final answer. The rule-based reward is $`\mathrm{Reward}_{\mathrm{rule}}=\mathrm{Reward}_{\mathrm{acc}}+\mathrm{Reward}_{\mathrm{format}}`$, with equal weight on accuracy and format. Examples of scoring include matching a mathematical result and running code against predefined test cases. The reward does not grade the intermediate steps of the reasoning trace. The reported learning rate is $`3\times 10^{-6}`$, KL coefficient **0.001** and rollout temperature **1**. Methods reports **16** outputs per question, **32** unique questions per update, and **10,400** training steps. The maximum rollout length rises from **32,768** to **65,536** tokens at the **8.2k** step. Treat changes near that point as changes during a run with a length-budget intervention (Methods, “Training details of DeepSeek-R1-Zero”).

**DeepSeek-R1.** Figure 2 distinguishes the following training paths.

1. **Dev1.** SFT on DeepSeek-V3 Base with a small cold-start set of long reasoning traces. The authors sampled and filtered R1-Zero traces, then refined the traces for readability and language consistency with human input and DeepSeek-V3.
2. **Dev2.** Apply reasoning-focused RL to Dev1 using rule-based rewards and a language consistency reward. The language term is the proportion of target-language words in the chain of thought (Methods, Eq. (7)).
3. **Dev3.** Sample reasoning trajectories from the first-stage RL checkpoint and retain correct, readable outputs. Supplement these with general-purpose and software-engineering examples. Run SFT on DeepSeek-V3 Base using the resulting data. Supplementary Table 2 reports **804745** samples across mathematics, code, STEM, logic and general tasks. For the non-reasoning SFT data the authors “adopt the DeepSeek-V3 pipeline and reuse portions of the SFT dataset of DeepSeek-V3” (Supplementary Information §2.3.3).
4. **R1.** Apply a second RL stage to Dev3. Reasoning cases retain rule-based feedback. General cases use a helpfulness or safety reward model as applicable, with a format term. The helpfulness model scores the final summary, and the safety model evaluates the full response. The language consistency term also contributes (Methods, Eqs. (8)–(10)). The authors report **1,700** updates, with general instruction data and preference rewards included only in the final **400** updates. They found that more steps with the model-based preference reward may lead to reward hacking.

**Distillation.** The authors train Qwen and Llama student checkpoints by SFT on the curated data described in Supplementary Information §2.3.3. Supplementary Table 3 identifies the student initializations and learning rates. The reported distilled checkpoints use SFT alone (§§2.4.3 and 6).

## Results

**R1-Zero training trajectory.** For AIME 2024, the article reports an initial **15.6%** and final **77.9%** mean pass@1. Its **86.7%** self-consistency result is reported with the cons@16 curve in Fig. 1a. Figure 1b measures average output length on the training set. The paper reports longer outputs and more examples of reflective language during training. Table 1 provides one illustrative response. Extended Data Fig. 1 counts chosen words in generated text, a measure that can co-vary with output length.

**Checkpoint comparison.** Selected rows from main Table 2, p. 636. Metrics and values follow the table. The original boldface significance annotations are omitted here. The LiveCodeBench problems date from August 2024 to January 2025 (Supplementary Information §4.1).

| Benchmark (metric) | R1-Zero | R1 Dev1 | R1 Dev2 | R1 Dev3 | R1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMLU-Pro (EM) | 68.9 | 74.1 | 83.8 | 83.1 | 84.0 |
| IF-Eval (Prompt Strict) | 46.6 | 71.7 | 72.0 | 78.1 | 83.3 |
| GPQA Diamond (Pass@1) | 75.8 | 66.1 | 70.7 | 71.2 | 71.5 |
| AlpacaEval 2.0 (LC-winrate) | 24.7 | 50.1 | 55.8 | 62.1 | 87.6 |
| Arena-Hard (GPT-4-1106) | 53.6 | 77.0 | 73.2 | 75.6 | 92.3 |
| LiveCodeBench (Pass@1-COT) | 50.0 | 57.5 | 63.5 | 64.6 | 65.9 |
| Codeforces (Rating) | 1,444 | 1,534 | 1,687 | 1,746 | 2,029 |
| SWE-bench Verified (Resolved) | 43.2 | 39.6 | 44.6 | 45.6 | 49.2 |
| Aider-Polyglot (Acc.) | 12.2 | 6.7 | 25.6 | 44.8 | 53.3 |
| AIME 2024 (Pass@1) | 77.9 | 59.0 | 74.0 | 78.1 | 79.8 |
| MATH-500 (Pass@1) | 95.9 | 94.2 | 95.9 | 95.4 | 97.3 |
| CNMO 2024 (Pass@1) | 88.1 | 58.0 | 73.9 | 77.3 | 78.8 |

Relative to R1-Zero, Dev1 scores higher on IF-Eval and Arena-Hard and lower on AIME 2024. After the final RL stage, the gains on AlpacaEval 2.0 and Arena-Hard stand out relative to Dev3. GPQA Diamond and CNMO 2024 illustrate dimensions where R1-Zero scores higher than final R1. These are checkpoint comparisons across distinct training paths. Supplementary Table 5 reports R1 and OpenAI o1-1217 at **79.8** and **79.2** on AIME 2024 (Pass@1), **65.9** and **63.4** on LiveCodeBench (Pass@1-COT), and **71.5** and **75.7** on GPQA Diamond (Pass@1). The supplement uses official reports for o1-1217 (§4.1). The authors acknowledge that their data filtering cannot rule out paraphrased test items, so benchmarks released before 2024 may be contaminated (§4.1). On AIME 2025, which they describe as released after R1's training, R1 averages **11.3** of 15 and o1-1217 **12.0** of 15 (§5.2 and Supplementary Table 10).

**Sampling protocol.** Supplementary Information §4.1 describes a maximum generation length of **32,768** tokens, a temperature of **0.6**, and top-p **0.95** for the sampled evaluations it discusses. The reported pass@1 estimator averages the correctness indicators of multiple sampled responses. For AIME and GPQA the supplement specifies **64** responses, for MATH and Codeforces **16**, and for LiveCodeBench **8**. The AIME 2024 analysis for final R1 reports **79.8%** pass@1, **90.0%** pass@64 and **86.7%** with majority voting (§5.4). Pass@64 measures whether at least one attempt succeeds. The consensus rule selects the most frequent answer. It does not inspect an answer key at selection time.

**Controls and resource use.** In the ablation on DeepSeek-R1-Distill-Qwen-7B, adding the reward stabilized language consistency and left mathematics performance comparable, with a slight decrease on the coding benchmark (Supplementary Information §2.6 and Fig. 5). Supplementary Fig. 4 shows what the authors call reward hacking with their helpfulness reward model: the reward score rose while Codeforces pass@1 declined (§2.5). Supplementary Table 4 reports **101K** H800 GPU hours for R1-Zero, **5K** for SFT data creation and **41K** for R1, totaling **147K** and **$294K** at the assumed **$2** per GPU hour. The table has no column for the preparatory experiments with a 30B model on A100 GPUs (§2.4.4) or for pretraining DeepSeek-V3 Base.

**Distillation versus RL.** Supplementary Table 13 compares methods at the 32B scale. DeepSeek-R1-Distill-Qwen-32B scores **72.6** (AIME 2024 pass@1), **94.3** (MATH pass@1), **62.1** (GPQA Diamond pass@1) and **57.2** (LiveCodeBench pass@1). Qwen2.5-32B-Zero scores **47.0**, **91.6**, **55.0** and **40.2**, respectively. The result is specific to the models, data and RL procedure tested. Supplementary Table 14 separately reports AIME gains from direct RL on Qwen2-Math-7B relative to its instructed model. The authors ran that experiment before the release of OpenAI o1, to ensure that the base model had not been exposed to reasoning trajectories (§6.1). Their early RL attempts with a 7B dense model and a 16B mixture-of-experts model, by contrast, “consistently failed to yield meaningful improvements” on AIME. They conclude that RL from a base model is “highly dependent on the underlying model capacity” (§7.1).

**Limits.** The main article discusses weak structured output, the absence of native tool use in the evaluated model, overthinking on simple questions, language mixing, prompting sensitivity, and limited gains on software-engineering tasks. It also names a limit of the method itself: pure RL depends on reliable reward signals, and scaling it to complex tasks that no reliable reward model can evaluate, such as writing, “remains an open challenge” (p. 637). Supplementary Information §7.2 records unsuccessful attempts with learned stepwise rewards and iterative search. On safety, the article says that R1 can be subject to jailbreak attacks, and that further fine-tuning of a public model could compromise its protections. It rates the model's inherent safety as generally moderate, comparable with GPT-4o (2024-05-13), and higher when a risk-control system is added (p. 636). On the in-house test questions combined with jailbreak prompts, **85.9%** of R1's responses were unsafe without that system and **4.3%** with it (Supplementary Table 8). With the system, **87.3%** were rejections.

## Figures

[figure-extract-deferred] No figures are embedded here. The descriptions below follow the captions and the rendered pages, and no panel values are estimated from the images.

**Source attribution.** Guo et al. (2025), *DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*, main, Extended Data and Supplementary Information figures listed below.

- **Main Fig. 1** tracks AIME accuracy and average training-set response length for R1-Zero across policy updates. **Main Fig. 2** shows the R1-Zero, Dev1/Dev2 and Dev3/R1 paths. In the latter path Dev3 is fine-tuned from DeepSeek-V3 Base on reasoning samples drawn from Dev2 and on non-reasoning data.
- **Extended Data Fig. 1** shows selected reflective-term frequencies, with a separate panel for “wait”. **Extended Data Fig. 2** depicts grouped output samples, their scalar rewards and relative advantages, with a reference-policy comparison. **Extended Data Table 1** illustrates exact-answer grading for AIME.
- **Supplementary Figs. 1–3** show the PPO/GRPO workflow comparison, their comparison on MATH in the tested setup, and the distributed RL training components.
- **Supplementary Figs. 4–7** show reward versus Codeforces performance, the language consistency ablation, R1-Zero accuracy by MATH difficulty, and reflective-word counts during training.
- **Supplementary Figs. 8–10** compare R1 and R1-Zero with human reference scores under the stated benchmark protocols, then show historical Chatbot Arena rankings under style control and across evaluation dimensions.
- **Supplementary Figs. 11–12** give the in-house safety taxonomy and multilingual safety performance with model and risk-control evaluations identified.
- **Supplementary Figs. 13–16** compare DeepSeek-V3 and DeepSeek-R1 on MMLU by broad subject group and on MMLU-Pro by subject, compare R1 with GPT-4o 0513 on mathematical problems by category, and show correct-answer thinking-token length as difficulty increases. Fig. 16 uses pass@1 to represent difficulty.

## Key innovation

The study combines an outcome-verifiable RL experiment on a pretrained model with a practical path from the resulting trajectories to a more usable model. The pure-RL branch demonstrates the role of reward-guided exploration. The training pipeline of the final R1 also uses SFT, filtering and preference signals to cover requirements beyond verifiable reasoning.

## Lineage

**Grew out of**

- [Knowledge distillation (the 2015 paper)](src-knowledge-distillation-2015.md) (`hinton2015distilling`; method). For: Distilled smaller models (DeepSeek-R1-Distill). Kept: Distillation: a smaller model learns from the output of a larger one. Changed: The small models are fine-tuned on a large set of reasoning answers written by DeepSeek-R1. “we adopt a model distillation approach, a well-established technique for efficient knowledge transfer that has demonstrated strong empirical performance in prior work (Busbridge et al, 2025; Hinton et al, 2015)” (supplement, PDF p. 53)
- AI@Meta, 2024, Llama 3.1 model card (`grattafiori2024llama3`; weights; no page here). For: Distilled smaller models (DeepSeek-R1-Distill). Kept: The weights and architecture of the open Llama models (3.1 with 8B, and 3.3 with 70B parameters). Changed: They are fine-tuned on reasoning answers generated with DeepSeek-R1. “we fine-tune open-source foundation models such as Qwen (Qwen, 2024a) and LLaMA (Touvron et al, 2023; AI@Meta, 2024) using a curated dataset” (supplement, PDF p. 53)
- DeepSeek-AI, 2024, DeepSeek-V3 technical report (`deepseekai2024deepseekv3`; weights; no page here). For: DeepSeek-R1-Zero; DeepSeek-R1 and its multistage learning framework. Kept: The pre-trained base model DeepSeek-V3-Base, with its weights and architecture. Changed: It is trained further: with reinforcement learning alone for DeepSeek-R1-Zero, and with alternating supervised fine-tuning and reinforcement learning for DeepSeek-R1. “we build on DeepSeek-V3 Base \[8\] and use Group Relative Policy Optimization (GRPO) \[9\] as our RL framework” (PDF p. 1)
- Qwen, 2024, Qwen2.5: a party of foundation models (`qwenteam2024qwen25`; weights; no page here). For: Distilled smaller models (DeepSeek-R1-Distill). Kept: The weights and architecture of the open Qwen2.5 models (general and mathematics versions). Changed: They are fine-tuned on reasoning answers generated with DeepSeek-R1. “we fine-tune open-source foundation models such as Qwen (Qwen, 2024a) and LLaMA (Touvron et al, 2023; AI@Meta, 2024) using a curated dataset” (supplement, PDF p. 53)
- Shao, 2024, DeepSeekMath: pushing the limits of mathematical reasoning in open language models (GRPO) (`shao2024deepseekmath`; method; no page here). For: RL framework that brings out reasoning without human-labelled reasoning traces; DeepSeek-R1-Zero; DeepSeek-R1 and its multistage learning framework. Kept: Group Relative Policy Optimization, the reinforcement learning algorithm that compares a group of sampled answers with one another instead of training a separate value model. Changed: It is applied at large scale directly to a base model, with rule-based rewards for correct answers and format and without a preceding supervised stage. “we build on DeepSeek-V3 Base \[8\] and use Group Relative Policy Optimization (GRPO) \[9\] as our RL framework” (PDF p. 1)

**Source not named**

- DeepSeek-R1 and its multistage learning framework: no source is given for rejection sampling, or for the sequence of supervised and reinforcement learning stages as a whole.
- RL framework that brings out reasoning without human-labelled reasoning traces: the rule-based reward for accuracy and format is presented without a source.

## Connections

- [src-knowledge-distillation-2015](src-knowledge-distillation-2015.md) (builds-on) Knowledge distillation (the 2015 paper): Distillation passes the knowledge of a large model on to a small one. DeepSeek-R1 applies this idea to reasoning: smaller open models are fine-tuned on answers written by DeepSeek-R1 and released beside it.
- [src-cot-2022](src-cot-2022.md) (uses) Chain-of-thought prompting: The paper credits the work on chain-of-thought prompting with prompting models to write intermediate steps before a final answer. Its own model uses long chains of such steps to refine its reasoning, which is strengthened by reinforcement learning without reasoning examples labelled by people.
- [src-lets-verify-step-by-step-2023](src-lets-verify-step-by-step-2023.md) (uses) Let's Verify Step by Step: The paper tests smaller models trained from DeepSeek-R1 on the MATH-500 problems credited to the paper Let's Verify Step by Step. It avoids learned models that reward each reasoning step, citing the risk of manipulation and the cost of retraining.
- [src-llama-2023](src-llama-2023.md) (uses) LLaMA: Two of the smaller models released with DeepSeek-R1 start from later versions of LLaMA, Llama 3.1 and Llama 3.3, and are fine-tuned on reasoning answers that DeepSeek-R1 wrote.
- [src-self-consistency-2022](src-self-consistency-2022.md) (uses) Self-consistency: The paper uses self-consistency on a mathematics competition benchmark. The model answers each problem several times, and the most frequent answer counts, which can improve performance.
- [src-instructgpt-2022](src-instructgpt-2022.md) (compares-with) InstructGPT: The paper names InstructGPT as an example of training first on human-written answers and then with reinforcement learning. DeepSeek-R1-Zero skips the first stage to give the model more room to explore ways of reasoning.
- [src-ppo-2017](src-ppo-2017.md) (compares-with) PPO: DeepSeek-R1 uses GRPO, which estimates how well answers did from scores within a group. The paper compares it with PPO, which typically uses a separate model to predict future rewards and requires extra tuning.
- [llm-reasoning](../concepts/llm-reasoning.md) (applies) Reasoning in large language models: The paper brings out reasoning in a language model by training it with rewards. The reward depends only on whether the final answer is correct, and habits such as checking its own work emerge during this training.
- [preference-optimisation](../concepts/preference-optimisation.md) (applies) Preference optimisation: Besides reasoning, the training of DeepSeek-R1 also steers the model towards what people prefer. For general questions, separate reward models that capture human preferences supply the signal for this.
- [mixture-of-experts](../concepts/mixture-of-experts.md) (related) Mixture of experts: The model from which the paper starts its training is a mixture of experts. Only a small part of its adjustable numbers is therefore active for each piece of text that it processes.
- [src-aging-biology-benchmark-2026](src-aging-biology-benchmark-2026.md) (later-work) Open benchmark for AI in aging biology: A later paper that studies or tests this work.
- [src-ai-co-scientist-2026](src-ai-co-scientist-2026.md) (later-work) Co-Scientist: A later paper that sets itself beside this work.
- [src-ehr-r1-2025](src-ehr-r1-2025.md) (later-work) EHR-R1: A later paper that sets itself beside this work.
- [src-open-medical-vlm-2026](src-open-medical-vlm-2026.md) (later-work) MedGemma: A later paper that sets itself beside this work.
- [src-pubmind-2026](src-pubmind-2026.md) (later-work) PubMind: A later paper that takes something from this work into its own.
- [src-xunzi-2026](src-xunzi-2026.md) (later-work) XunZi: A later paper that sets itself beside this work.

## Common confusions

- **Pure RL versus all of R1.** On this page “pure RL” means the direct post-training experiment on DeepSeek-V3 Base (R1-Zero). The article also applies the phrase to DeepSeek-R1 (p. 637). Final R1 includes supervised training and general preference alignment. Both depend on a pretrained checkpoint.
- **This RL versus RLHF.** In reinforcement learning from human feedback (RLHF), as in [InstructGPT](src-instructgpt-2022.md), a model is first fine-tuned on demonstrations and then optimized against a reward model trained on human rankings. R1-Zero has no SFT stage, and its rewards are rules that check the answer and the format. Final R1 combines rule-based rewards with learned reward models, and DeepSeek-V3, not human raters, judged the preference pairs for its helpfulness model (Methods, “Helpful reward model”). People still took part elsewhere, for example in preparing supervised data.
- **GRPO versus PPO.** GRPO and the clipped form of PPO both limit the policy ratio. GRPO scores each output against its group, while PPO usually estimates the advantage with a learned value model. GRPO adds the KL term directly to the loss, while PPO applies it as a penalty at each token (Supplementary Information §1.3).
- **Output scoring versus step supervision.** A format rule and a correct final answer can reward a response without grading each intermediate inference. Reflective words in generated text are behavioural measurements.
- **Pass@1 versus vote or pass@k.** Estimating one-sample accuracy from repeated draws, selecting a plurality/majority answer and checking if any of several draws succeeds answer different questions.
- **Learned reward versus evaluation score.** A reward model guides optimization. Separate held-out tasks can show whether the learned preferences transfer to the target evaluation.

## Glossary terms

- **Group Relative Policy Optimization (GRPO)** — an RL algorithm that samples several outputs per question and rewards each relative to the group, without a learned value model.
- **Rollout** — a response sampled from the policy during training.
- **Advantage** — in this implementation, the relative score of a response within its group for a question, scaled by the group's reward variability.
- **Rejection sampling for SFT data** — generate candidate responses for a prompt, retain acceptable examples and use them as targets for supervised training.
- **Language consistency reward** — the share of words in the reasoning trace in the target language.
- **Reward hacking** — training increases the measured reward by exploiting weaknesses of the scoring procedure, potentially at the expense of the intended task.
- **Distillation** — training a student on curated outputs from a teacher. Here the students are fine-tuned on generated responses, not on the teacher's output probabilities.

## Quotes

> “Wait, wait. Wait. That’s an aha moment I can flag here.”

Generated response excerpt from an intermediate R1-Zero checkpoint, reproduced by the authors in Table 1, p. 635.

> “the provision of hard reasoning questions, a reliable verifier and sufficient computational resources for RL”

Main article, p. 636, “Conclusion, limitation and future work”, on where the authors believe the key to unlocking the reasoning potential of pretrained checkpoints lies, rather than in large-scale human annotation.

## Open Questions

- Can robust reward signals for long-form, open-ended tasks support more RL updates without degrading held-out performance?
- Can the model allocate fewer thinking tokens to easy prompts while preserving the gains on difficult prompts?
- How much of the reported generalization carries over to genuinely novel tasks, to languages beyond the two emphasized during training, and to multi-turn settings underrepresented in the SFT data?
- Which gains in software engineering become possible if evaluation costs can be reduced enough to support larger-scale training?
