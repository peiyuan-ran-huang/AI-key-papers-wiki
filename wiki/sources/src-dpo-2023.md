---
title: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"
type: source
tags: [DPO, NLP, RLHF, preference-learning, alignment, fine-tuning, language-model]
created: 2026-11-28
last_updated: 2026-12-28
status: cross-verified
sources: [rafailov2023dpo]
citation_key: rafailov2023dpo
doi: "10.52202/075280-2338"
year: 2023
category: nlp
architecture_family: other
paradigm: supervised
task: language-model-preference-tuning
venue: "Advances in Neural Information Processing Systems 36 (NeurIPS 2023), Main Conference Track"
key_innovation: "Reparameterizes reward through the optimal policy relative to a reference policy, yielding a pairwise preference loss that trains the policy directly."
lineage: [bradley1952paired, ziegler2019finetuning]
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: claude(claude-opus-5-5)
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an Anthropic Claude model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Direct Preference Optimization: Your Language Model is Secretly a Reward Model (2023)

## TL;DR

Direct Preference Optimization (DPO) fine-tunes a language model on pairs of answers ranked for the same prompt. It scores each answer by how its probability changes relative to a reference model and uses those scores to predict which answer is preferred. The preference-training step learns from a fixed dataset without fitting a separate reward model or running a reinforcement-learning loop.

## 🎓 For the newcomer

- **Intuition** — Suppose two answers to the same question are available and a reviewer prefers the first. DPO compares how much the model being trained favors each answer relative to a fixed starting model. It then adjusts the model to make the reviewer's choice more likely under that comparison. This repeats across many labeled pairs.
- **Prerequisites** — A [language-model](../concepts/language-model.md) assigns probabilities to candidate responses. In [fine-tuning](../concepts/fine-tuning.md), those probabilities change as the model learns from new data. The [src-instructgpt-2022](src-instructgpt-2022.md) page explains the reward-modeling and policy-optimization stages that DPO replaces.
- **Analogy** — Think of paired review of two summaries of the same epidemiology study. A reviewer can pick the clearer summary without giving either summary an absolute quality score. A prompt-specific shift applied to both scores would leave the ordering intact. The analogy illustrates paired comparisons and does not imply that a preference estimates clinical validity.
- **Why it mattered** — The authors showed how to fit the response policy in the preference-training step using one likelihood on existing pairs. In the experiments this made a simpler training procedure competitive with the tested reward-model-based methods.

## Background

The NeurIPS 2023 conference PDF lists Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, and Chelsea Finn (p. 1). The NeurIPS landing page lists Manning before Ermon. The separate proceedings supplement starts with author contributions and continues the printed pagination from pp. 15–27. It contains the mathematical derivations, training settings, evaluation prompts and examples.

Section 3 reviews the RLHF workflow of supervised fine-tuning on demonstrations, fitting a reward model to ranked outputs, and optimizing a policy against the learned reward. A KL-divergence penalty discourages the policy from moving too far from its reference. For a prompt $`x`$ with two candidate completions $`y_1`$ and $`y_2`$, the Bradley–Terry model expresses the preference probability as $`\sigma(r^*(x,y_1)-r^*(x,y_2))`$, where $`r^*`$ is a latent reward and $`\sigma`$ is the logistic sigmoid (Eq. 1).

## Method

**From reward to policy (§§3–4, Eqs. 3–6; Appendix A.1–A.2).** The starting objective trades expected reward against $`\beta\,\mathbb D_{\mathrm{KL}}[\pi_\theta(\cdot\mid x)\,\Vert\,\pi_{\mathrm{ref}}(\cdot\mid x)]`$. For fixed reward $`r`$ and reference policy $`\pi_{\mathrm{ref}}`$, the optimal nonparametric policy in Eq. 4 is

```math
\pi_r(y\mid x)=\frac{\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)}{Z(x)},
\qquad Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta).
```

Solving for $`r`$ gives $`\beta\log[\pi_r(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)]+\beta\log Z(x)`$ (Eq. 5). In a paired comparison the two answers share $`x`$, so the $`\beta\log Z(x)`$ terms cancel from the reward difference. The preference likelihood can therefore be expressed with policy probabilities and the fixed reference policy probabilities.

**Training loss (§4, Eq. 7; Appendix B).** For offline data $`\mathcal D`$ of triples $`(x,y_w,y_l)`$, $`y_w`$ is the preferred completion and $`y_l`$ is the dispreferred completion. DPO minimizes

```math
\mathcal L_{\mathrm{DPO}}(\pi_\theta;\pi_{\mathrm{ref}})
=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D}\left[
\log\sigma\!\left(
\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right)\right].
```

The implicit reward for a completion is $`\hat r_\theta(x,y)=\beta\log[\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)]`$. In the gradient in §4, the within-pair log-probability difference is weighted by $`\sigma(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w))`$ with an overall factor of $`\beta`$. The gradient gives greater weight to a pair whose dispreferred completion is scored too highly. The training signal concerns relative scores within a pair.

**Equation discrepancy.** Appendix A.4 prints the loser–winner order inside the sigmoid in Eq. 21, reversing the winner–loser order of Eq. 7. Its displayed final gradient also reverses the order inside the weighting sigmoid relative to §4. The loss above follows Eq. 7 and the Appendix B code, and the weight follows direct differentiation of Eq. 7.

**Reference policy and implementation (§4; Appendix B).** Use the supervised fine-tuned (SFT) policy as $`\pi_{\mathrm{ref}}`$ when available. When the original SFT policy is unavailable, the authors fit a reference to the preferred completions by maximum likelihood to reduce the mismatch with the distribution that generated the comparisons. Preferences can be collected before training or reused from an existing dataset. The defaults in Appendix B are $`\beta=0.1`$, batch size 64, and [Adam](src-adam-2014.md) with learning rate 1e-6, warmed up linearly from 0 to 1e-6 over 150 steps. TL;DR uses $`\beta=0.5`$, with the other listed parameters held fixed.

**Reward equivalence (§5.1; Appendix A.3, A.5–A.6).** Adding a function of $`x`$ to every completion's reward leaves the conditional preference distribution and the optimal policy unchanged. Theorem 1 and Proposition 1 show that, with $`\pi_{\mathrm{ref}}(y\mid x)>0`$ on prompt–completion pairs and $`\beta>0`$, each reward equivalence class has a unique representative in the policy-log-ratio form for that reference and $`\beta`$. Appendix A.3 extends the likelihood to Plackett–Luce rankings. The representational result concerns the assumed preference and policy model. Empirical recovery with finite data and a parameterized policy depends on the data and fit.

## Results

### Controlled sentiment (IMDb, §§6–6.1 and Appendix C.1)

A classifier supplied the reward for positive sentiment and ranked completions from fine-tuned GPT-2-large. Appendix C.1 reports prompts of 2–8 tokens, 4 completions for 25000 prefixes and 6 preference pairs per prefix. The authors evaluated held-out prompts using classifier reward and sequence-level KL from the reference. In the reported sweep of 22 runs across the compared settings, DPO had a better reward–KL frontier than PPO, including PPO with access to the classifier reward (PPO-GT). This is evidence about the controlled setting and the compared runs.

### Reddit TL;DR summarization and Anthropic-HH dialogue (§6.2, Appendix C.2 and D.1–D.2)

- **Reddit TL;DR.** DPO, PPO and Preferred-FT fine-tuned the same GPT-J SFT model. Against the test-set reference summaries, GPT-4 judged DPO the winner approximately 61% of the time at a sampling temperature of 0.0. PPO's best was 57% at 0.0. The methods were tested at temperatures from 0.0 to 1.0. The separate human comparison against PPO appears below.
- **Anthropic-HH.** The authors selected single-step interactions from the test split and used the preferred test-set completion as the comparison answer. They started from Pythia-2.8B and fitted its reference policy on chosen completions. Their DPO model was comparable to or better than Best of 128 at the best temperatures reported for the compared methods. The available PPO model did not beat base Pythia-2.8B under the prompts and sampling temperatures they found. The authors treated Best of 128 as a rough proxy for PPO-level performance in this setting.
- **Evaluation protocol.** The paper used gpt-4-0314 with randomly ordered candidate responses. The concise summarization prompt also asks the evaluator to penalize irrelevant detail. The dialogue prompt asks which response is more helpful. The appendix shows examples with different winners, including a case in Table 10 where GPT-4 judged the dataset's preferred answer more accurate even though it gave the wrong sum.

### Transfer to CNN/DailyMail (§6.3, Table 1)

The policies trained on Reddit TL;DR were tested on CNN/DailyMail articles. The GPT-4 (C) prompt was adapted to news articles, and the comparator was the dataset's reference summary. The win rates below are proportions.

| Algorithm | Temp 0 | Temp 0.25 |
|---|---:|---:|
| DPO | 0.36 | 0.31 |
| PPO | 0.26 | 0.23 |

### Human and GPT-4 judgments of Reddit TL;DR (§6.4, Table 2; Appendix D.3)

Every comparison used PPO at temperature 0 as its comparator. DPO and SFT samples used temperature 0.25. PPO-1 used temperature 1.0. The following row labels and values follow Table 2. The agreement rows are per-judgment percentages.

| Table 2 metric | DPO | SFT | PPO-1 |
|---|---:|---:|---:|
| N respondents | 272 | 122 | 199 |
| GPT-4 (S) win % | 47 | 27 | 13 |
| GPT-4 (C) win % | 54 | 32 | 12 |
| Human win % | 58 | 43 | 17 |
| GPT-4 (S)-H agree | 70 | 77 | 86 |
| GPT-4 (C)-H agree | 67 | 79 | 85 |
| H-H agree | 65 | - | 87 |

Appendix D.3 describes 275 DPO–PPO judgments and 200 PPO–PPO judgments, and 125 sampled SFT comparisons with one human assigned per comparison. It reports 25 volunteers, with one late volunteer excluded from the final analysis, and says tied judgments were omitted. Table 2's row labeled “N respondents” is retained as printed. Appendix D.3 reports volunteer headcount separately. The main paper chose GPT-4 (C) for the main §6.2 results because the authors judged its win rates generally more representative of the human win rates. The agreement check covers those sampled TL;DR comparisons.

## Figures

[figure-extract-deferred] Descriptions follow the source captions. The dialogue comparator for Fig. 3 is clarified from §6.2.

Source attribution — Rafailov et al. (2023), *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, main Figs. 1–3 and supplementary Figs. 4–5.

- **Fig. 1 (p. 2)** — The separate reward-model and RL stages in the conventional workflow versus direct policy fitting with a preference-classification objective.
- **Fig. 2 (p. 7)** — Left, the sentiment reward–KL frontier. Right, GPT-4 win rates against human-written TL;DR reference summaries as the sampling temperature changes.
- **Fig. 3 (p. 8)** — Left, GPT-4 win rates on single-turn Anthropic-HH. Right, the win rates across training at different temperatures. The caption uses “chosen summaries” on the left, while §6.2 identifies the dialogue comparators as the test set's preferred completions.
- **Fig. 4 (supplement, p. 23)** — Best of N comparisons with $`N=\{1,4,16,64,128\}`$. The caption says performance plateaus after roughly 64–128 samples.
- **Fig. 5 (supplement, p. 27)** — The SurveyMonkey interface used to collect paired summary preferences.

## Key innovation

The reference policy makes it possible to describe an optimal policy as a reward-induced shift in response probabilities. Rearranging that relationship turns the reward differences needed for a pairwise likelihood into differences of policy log ratios. This lets one fit the language model directly on labeled pairs and retain a theoretical link to KL-regularized reward maximization.

## Lineage

**Grew out of**

- Bradley and Terry, 1952, Rank analysis of incomplete block designs (Bradley-Terry model) (`bradley1952paired`; method; no page here). For: Direct Preference Optimization (DPO). Kept: The Bradley-Terry model of pairwise preferences: the probability that one answer is preferred follows from the difference of two rewards. Changed: The reward is replaced by an expression of the language model itself (change of variables), so that fitting the preference model trains the policy directly. “DPO relies on a theoretical preference model (such as the Bradley-Terry model; \[5\]) that measures how well a given reward function aligns with empirical preference data” (PDF p. 2)
- Ziegler, 2020, Fine-tuning language models from human preferences (`ziegler2019finetuning`; method; no page here). For: Direct Preference Optimization (DPO). Kept: The objective of reinforcement learning from human feedback: maximise a learned reward while a KL penalty keeps the model close to the reference model. Changed: The objective is no longer optimised by reinforcement learning with a separate reward model, but rewritten into a classification loss on the preference data. “We review the RLHF pipeline in Ziegler et al. (and later \[38, 1, 26\])” (PDF p. 3)

**Line of research**

- The closed-form optimal policy of the KL-constrained reward objective, from which DPO is derived: Peters and Schaal 2007, Peng 2019, Korbak 2022, Go 2023 ("Following prior work [29, 28, 17, 15]").
- Raising a learned reward while a penalty keeps the model close to a reference model (the KL-constrained objective), trained with the method PPO: Ziegler 2020, Stiennon 2022, Bai 2022 (Helpful and Harmless), Ouyang 2022 ("prior works [48, 38, 1, 26]"); Ziegler 2020 is also named on its own, as the work whose procedure the paper reviews.

## Connections

- [src-gpt-2-2019](src-gpt-2-2019.md) (uses) GPT-2: To test whether DPO can steer the tone of film review text, the authors use a large GPT-2 model trained further on film reviews as their reference.
- [src-instructgpt-2022](src-instructgpt-2022.md) (compares-with) InstructGPT: InstructGPT trains a reward model on human preferences and then improves the language model with reinforcement learning. DPO pursues the same training goal, but skips both steps and trains the language model directly on the preference data.
- [src-ppo-2017](src-ppo-2017.md) (compares-with) PPO: The paper compares DPO with PPO, a common reinforcement learning method, and reports better performance for DPO in the comparison.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: DPO is a way of fine-tuning: it takes an already trained language model and trains it further on pairs of answers of which people preferred one, so that it more often gives the preferred kind of answer.
- [preference-optimisation](../concepts/preference-optimisation.md) (applies) Preference optimisation: Direct Preference Optimization trains a language model directly on human preferences. It needs neither a separate model that scores the answers nor reinforcement learning, which is training by trial and reward.
- [src-constitutional-ai-2022](src-constitutional-ai-2022.md) (cites) Constitutional AI: The paper cites Constitutional AI as an example of creating extra preference data for goals such as harmlessness with little human supervision: a language model makes the judgements, guided by criteria that people wrote down as a text.

## Common confusions

- **Preference training and supervised fine-tuning on demonstrations** — The SFT or Preferred-FT stage estimates the likelihood of a target response. DPO takes supervision from the paired winner and loser and uses both log probabilities relative to the reference. See [fine-tuning](../concepts/fine-tuning.md).
- **DPO and PPO-based RLHF** — DPO shares the KL-regularized reward objective that motivates the derivation. Its training loss fits comparisons on a fixed dataset, while the PPO workflow described in §3 samples from the current policy to optimize a learned reward. See [src-instructgpt-2022](src-instructgpt-2022.md) and [src-ppo-2017](src-ppo-2017.md).
- **Implicit reward and absolute quality** — The same within-prompt preferences can arise from different rewards that differ by a prompt-level offset. A higher win rate under a given evaluator measures that comparison protocol. Appendix D.2 illustrates how an evaluator can still prefer a factually wrong answer.

## Glossary terms

- **Reference policy** — The fixed conditional distribution $`\pi_{\mathrm{ref}}`$ against which the trained model's log probabilities are compared.
- **Bradley–Terry model** — A paired comparison model in which the probability of preferring the first option is the sigmoid of the difference in its latent score and the second option's score.
- **KL divergence** — A directional measure of discrepancy between probability distributions, used here from the trained policy to the reference.
- **Partition function** — The prompt-dependent normalizer that makes the reward-reweighted reference probabilities sum to one.
- **Best of N** — A test-time method that samples N responses and picks the one with the highest score from a learned reward model.

## Quotes

- “the policy network represents both the language model and the reward.” — §4, p. 4.
- “the win rates computed by GPT-4 are impacted by the prompt” — §7, p. 10.

## Open Questions

- How well does the preference-trained policy generalize across larger shifts than Reddit TL;DR to CNN/DailyMail, and where does self-labeling help with unlabeled prompts (§7)?
- Does the dip late in training in Fig. 3 right reflect reward over-optimization (§7)?
- How do the observed results scale beyond the models studied here, which the authors report as up to 6B parameters, or transfer to other generative modalities (§7)?
- How should automated preference prompts be validated for tasks or populations where the criteria differ from those in the sampled TL;DR comparisons (§§6.4 and 7)?
