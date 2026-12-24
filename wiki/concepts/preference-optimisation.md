---
title: "Preference optimisation: training a language model towards what people prefer"
type: concept
tags: [RLHF, RLAIF, PPO, DPO, GRPO, RL, LLM, NLP, alignment, preference-learning, fine-tuning]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [schulman2017ppo, ouyang2022instructgpt, bai2022constitutional, rafailov2023dpo, guo2025deepseekr1]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Preference optimisation: training a language model towards what people prefer

> **Status: `cross-verified`.** A `concept` page synthesised from the five source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*.

## TL;DR

A language model learns first to continue text. That is not the same as giving the answer a person wants. Preference optimisation changes such a model with judgements of one simple kind: *of these two answers, this one is better*. This page follows two routes. *The grouping is this page's reading.*

- **Through a reward model.** A second model learns from the comparisons to give every answer a score, the *reward*. The language model is then trained by trial and error to write answers that score well. InstructGPT does this with comparisons made by people. Constitutional AI has the same structure but lets a model, guided by written principles, make the comparisons about harmlessness. The final DeepSeek-R1 uses learned rewards as one part of a longer training.
- **Directly.** Direct Preference Optimization (DPO) trains the language model on the comparisons themselves. It needs no separate reward model and no trial-and-error stage.

Whichever route is taken, the model learns the preferences of whoever made the comparisons. A preferred answer can still be wrong, biased or harmful. *(Both sentences are this page's reading.)*

## 🎓 For the newcomer

- **Intuition.** It is hard to write down a rule for a good answer. It is easier to look at two answers and say which one is better. The methods on this page turn many such judgements into a training signal.
- **Prerequisites.** A [language model](language-model.md) gives probabilities to possible continuations of a text. Its input text is the **prompt**. The model's **weights** are the numbers that training has set. A **token** is a small piece of text, such as a word or a part of a word. **Pretraining** is the first, long training on a large body of text; [fine-tuning](fine-tuning.md) trains such a model further. In *reinforcement learning* a model improves by trial and error: it acts, gets a reward, and makes well-rewarded actions more likely. The rule by which it chooses its actions is called the **policy**. On this page the policy is the language model itself, and an action is what it writes. In model names, "B" stands for billion parameters, and parameters is another word for weights. *(The short explanations of weights, token and pretraining are general background, not taken from the cited pages.)*
- **Analogy 1: a surrogate outcome** *(an illustration, not an identity; the InstructGPT source page uses it too)*. You want to improve an outcome that is hard to measure at scale. So you build a surrogate from a sample in which the outcome was judged, and you optimise the surrogate. The reward model is such a surrogate: it stands in for the judge, who is a person or, in some of the works below, another model. The known danger comes with it. Push hard enough on the surrogate, and it can move away from the outcome you care about.
- **Analogy 2: matched pairs** *(this page's own illustration)*. In a matched case-control study, everything that the two members of a pair share drops out of a conditional logistic regression, and only their differences count. The comparisons here work in a similar way. Both answers belong to the same prompt, and only the difference between their scores matters. The analogy ends there. A logistic regression estimates a few coefficients that a reader can interpret; here the "coefficients" are the weights of a whole network.
- **Why it matters** *(this page's reading)*. A model trained in this way has been shaped by particular people, instructions and scoring rules. To judge its answers, a reader should know who compared the answers, what they were told to prefer, and what was not checked.

## The works at a glance

| Work | Who compares the answers | What learns from the comparisons | How the language model is then changed |
|---|---|---|---|
| [InstructGPT](../sources/src-instructgpt-2022.md) (2022) | people hired for the task | a reward model | reinforcement learning with PPO |
| [Constitutional AI](../sources/src-constitutional-ai-2022.md) (2022) | for harmlessness, a model guided by written principles; for helpfulness, people | a reward model (the paper says *preference model*) | reinforcement learning |
| [DPO](../sources/src-dpo-2023.md) (2023) | whoever labelled the data set; in one of its tests, a classifier for positive sentiment | the language model itself | in the same step |
| [DeepSeek-R1](../sources/src-deepseek-r1-2025.md) (2025), final stage | for helpfulness, a related language model (DeepSeek-V3) | a reward model for helpfulness | reinforcement learning with GRPO, together with a reward model for safety and rewards from fixed rules |

*The choice of columns is this page's reading. [PPO](../sources/src-ppo-2017.md) (2017), the fifth source, is an algorithm for reinforcement learning. It is explained below as a tool of the first route. GRPO is explained in the section on DeepSeek-R1.*

## The route through a reward model

### The three steps of InstructGPT

[InstructGPT](../sources/src-instructgpt-2022.md) (Ouyang et al., 2022) starts from GPT-3, a large language model that had only been pretrained. The paper says that predicting the next token of a web page is "different from the objective 'follow the user's instructions helpfully and safely'". It uses *reinforcement learning from human feedback* (RLHF). According to the paper, this technique was "originally developed for training simple robots in simulated environments and Atari games", and was then applied to summarising text. InstructGPT applies it to a broad range of language tasks, in three steps.

1. **Learn from examples.** People write good answers to prompts, and GPT-3 is fine-tuned on them. This is *supervised fine-tuning* (SFT). About 13,000 training prompts were used.
2. **Learn a reward.** For one prompt the model writes several answers, between 4 and 9, and people rank them. A reward model learns from all pairs in each ranking, ties left out. It is built from a language model whose last layer is replaced, so that it gives one number instead of text. About 33,000 training prompts were used.
3. **Optimise against the reward.** The SFT model gets a prompt and writes an answer. The reward model scores the answer. The language model is updated so that its answers score higher. About 31,000 training prompts were used.

Steps 2 and 3 can be repeated with new comparisons. In practice, most of the compared answers were written by the supervised models of step 1.

**How a comparison becomes a score.** The reward model gives answer $`y_1`$ the score $`r_1`$ and answer $`y_2`$ the score $`r_2`$. The probability that $`y_1`$ is preferred is then modelled as

```math
P(y_1 \text{ preferred}) = \sigma(r_1 - r_2), \qquad \sigma(z) = \frac{1}{1+e^{-z}}.
```

The DPO paper gives this formula in its review of RLHF and calls it the Bradley–Terry model; the InstructGPT reward model is trained with the same expression. Its *training loss*, the quantity that training makes small, is the negative logarithm of this probability for the answer that people preferred. The function $`\sigma`$ is the logistic function known from logistic regression. *(Its formula is general mathematics, not taken from the cited pages.)* Only the difference between the two scores counts, so the scores have no natural zero point.

### Two brakes in step 3

The third step uses [PPO](../sources/src-ppo-2017.md) (proximal policy optimization; Schulman et al., 2017). The 2017 paper tested it on simulated robots and Atari games. In methods of this family, an update that is too large can ruin the policy. PPO therefore compares the new policy with the one that produced the current batch of attempts. It looks at a ratio: how much more, or less, likely the new policy makes the action that was taken. Once this ratio has moved further than a set margin in the rewarded direction, the training objective stops rising. This is called *clipping*; there is then no gain in pushing further. PPO's authors describe the aim as the reliability of an earlier method, TRPO (trust region policy optimization), with a much simpler procedure.

InstructGPT adds a second brake. The reward is reduced when the language model moves away from the SFT model of step 1. The distance is measured by the *KL divergence*, a measure of how much two probability distributions differ. In the paper's words:

> "In addition, we add a per-token KL penalty from the SFT model at each token to mitigate over-optimization of the reward model." (InstructGPT, Section 3.5)

Over-optimization means pushing the score up so hard that the answers no longer get better with it. This is the danger of the surrogate from the analogy above.

The two brakes are easy to confuse. PPO's margin limits the incentive for a large change in *one update*, measured from the previous policy. The KL penalty holds back the *whole training*, measured from a fixed starting point. (The PPO paper also tests a KL penalty of its own, as an alternative to clipping. It is measured from the previous policy and is not the one meant here.)

### What InstructGPT reported

The labelers hired for the project compared answers to prompts that users had sent to OpenAI's programming interface. At the size of 175B, they preferred InstructGPT to GPT-3 in 85 ± 3% of cases, and to GPT-3 with a prompt of worked examples in 71 ± 4% (the ± values are 95% confidence intervals). They also preferred the answers of the InstructGPT model with 1.3B parameters to those of GPT-3 with 175B. The authors add a caution: the prompts were written for InstructGPT models, which probably puts GPT-3 at a disadvantage. On prompts that had been sent to GPT-3 models, the results did not change significantly, although the InstructGPT models did slightly worse there at the larger sizes. A separate group of labelers, who had produced no training data, had similar preferences; the paper calls this a preliminary experiment.

Training the 175B model by reinforcement learning took 60 petaflops/s-days, a unit of computing work; training GPT-3 had taken 3,640. The supervised 175B model is listed separately, at 4.9. These figures count computing only, not the collection of human data.

## Feedback from a model instead of a person

[Constitutional AI](../sources/src-constitutional-ai-2022.md) (Bai et al., 2022) changes who makes one part of the comparisons: a model that follows written principles, the "constitution". There are two stages.

1. **Critique and revise.** An assistant that was trained to be helpful answers prompts designed to provoke harmful replies (the paper calls them red-team prompts; the explanation is general background, not taken from the cited pages). It then criticises its own answer in the light of a principle and rewrites it, several times. A pretrained model is fine-tuned on the revisions, together with helpful answers.
2. **Compare.** The model from the first stage writes two answers to a prompt. A separate *feedback model* reads a principle and says which answer is more harmless. These labels train the reward model, together with comparisons of helpfulness that people made. Reinforcement learning then works as in RLHF: the paper says that the rest of the pipeline "is exactly the same as RLHF".

The paper reports 182,831 comparisons for harmlessness labelled by the model and 135,296 for helpfulness labelled by people. Learning from such machine labels is called *reinforcement learning from AI feedback* (RLAIF).

Crowdworkers then compared the trained assistants. In these comparisons, the models trained with AI feedback were more harmless than the tested RLHF models at comparable helpfulness, on parts of the observed trade-off between the two. The instructions matter here: for answers that were similarly harmless, the workers had been told to prefer the less evasive one. The authors say that this probably lowered the harmlessness scores of the RLHF model trained for both helpfulness and harmlessness, and raised those of the RLHF model trained for helpfulness only. The comparisons used to train the first of these came from an earlier period, when workers were simply asked for the more harmless answer. The plot that shows this trade-off (Figure 2) leaves out the error bars.

People do not disappear from this method. They designed the principles, gave the feedback that trained the first helpful assistant, supplied the comparisons of helpfulness, wrote part of the prompts and some examples, and judged the results. For harmlessness, what changes is where their judgement enters: once, as a written rule, and not label by label. *(The last sentence is this page's reading.)*

## The direct route: DPO

[Direct Preference Optimization](../sources/src-dpo-2023.md) (Rafailov et al., 2023) starts from the same kind of goal: a high reward without moving far from a fixed *reference* model, usually the SFT model. In formal terms, the goal is the expected reward minus $`\beta`$ times the KL divergence from the reference. The number $`\beta`$ sets the weight of this brake.

The authors use a mathematical property of this goal. For any given reward, the best policy can be written as a formula. Turned round, the formula gives the reward that belongs to a policy. For a prompt $`x`$ and an answer $`y`$ it is

```math
\beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \; + \; \text{a term that depends only on } x,
```

where $`\pi`$ is the policy and $`\pi_{\text{ref}}`$ the reference. In words, leaving the second term aside: an answer has a high reward if the policy makes it more likely than the reference does. In a comparison both answers have the same prompt, so the second term cancels. What is left can be put into the formula $`\sigma(r_1 - r_2)`$ from above. The language model can then be trained directly to predict which answer was preferred. As the paper puts it, “the policy network represents both the language model and the reward.”

| | Reward-model route, as in InstructGPT | DPO |
|---|---|---|
| Separate reward model | yes | no; the score is computed from the language model and the reference |
| Are new answers written during the preference training? | yes, in step 3 | no; the set of comparisons is fixed |
| What holds the model near its starting point? | a KL penalty in the reward | the reference inside the score |
| Networks in use in the last step | four: the language model, the fixed SFT model, the reward model and a *value function* (a helper that estimates the expected reward) | two: the language model and the fixed reference |

*The table is this page's summary of the two source pages.* DPO does not remove everything. It still needs comparisons, and it still needs a reference model. If the SFT model is not available, the authors first train a reference on the preferred answers.

**What the paper reports.** In a test on summaries of Reddit posts, DPO and PPO started from the same SFT model. A language model, GPT-4, judged whether each summary was better than the human-written summary in the data set. (The paper calls this a reference summary; it has nothing to do with the reference model above.) DPO's summary was judged better about 61% of the time; PPO's, at its best setting, 57% of the time. People also compared the two methods directly and chose the DPO summary in 58% of the judgements, ties left out. *(The two results come from different comparisons, with different settings for DPO, and cannot be combined.)* The study used models of up to 6B parameters. The authors warn that “the win rates computed by GPT-4 are impacted by the prompt”; a win rate says how often one side was judged better.

## Preference rewards as one part of training: DeepSeek-R1

[DeepSeek-R1](../sources/src-deepseek-r1-2025.md) (Guo et al., 2025) is mainly about training on questions whose answers a rule can check, such as a correct result in mathematics. That part is described in [llm-reasoning](llm-reasoning.md). Many requests have no answer that a rule can check. For these, the last training stage of the final model adds learned reward models, one for helpfulness and one for safety. The comparisons for the helpfulness model were judged by DeepSeek-V3, not by human raters. This is a related model: R1 itself starts from its base version. The cited page does not say what the safety model learned from.

The stage uses GRPO (Group Relative Policy Optimization) instead of PPO. Both use a clipped ratio. The main difference lies in how an answer is judged to be better than expected. PPO, in the paper's comparison, uses a separately trained value model for this (the *value function* in the table above). GRPO lets the model write several answers to the same question and compares each reward with the average of the group, scaled by how much the rewards in the group vary.

The preference rewards were used only in the last 400 of the 1,700 updates of this stage. The authors found that more steps with them may lead to *reward hacking*, the same family of problem as over-optimization: the measured reward rises because the model exploits weaknesses of the scoring. In one of their figures, the score from the helpfulness model rose while the results on Codeforces, a set of programming test problems, fell. *(The explanation of Codeforces is general background.)*

## What can go wrong

- **The score is not the goal.** The reward model is an imperfect copy of its judges. In InstructGPT a test left out one group of labelers at a time; on the choices of the group left out, the reward model was right in 69.6 ± 0.9% of cases, against 72.4 ± 0.4% on the groups it was trained on. The paper calls this a small decrease. If training pushes too hard, the model can learn the weaknesses of the score. The KL penalty in InstructGPT is meant to limit this. This page reads the short preference phase in DeepSeek-R1 in the same way. In Constitutional AI, long training could produce overly harsh answers or repeated reassurance.
- **A gain in one place can cost something in another.** Step 3, when it used PPO without any of the original pretraining data, lowered the performance on several public language tests. The InstructGPT paper calls this an "alignment tax". Mixing some of that data into the updates reduced the losses, but the models still lagged behind GPT-3 on some of the tests. The paper uses *alignment* for making a model act as its users intend; the word does not mean that the model is safe in every sense. Unless the paper says otherwise, the name InstructGPT means the models trained with this mixture.
- **Whose preferences?** InstructGPT learned from about 40 contractors. These labelers agreed with one another in 72.6 ± 1.5% of cases. The paper says that the group "is clearly not representative", and that most comparisons were labelled by one person only. It states the limit openly: "We are not claiming that researchers, the labelers we hired, or our API customers are the right source of preferences."
- **Preferred is not the same as true, fair or safe.** The InstructGPT paper reports small gains in truthfulness (except for its smallest model). Its introduction words the same gain more strongly, as "about twice as often" as GPT-3, and the paper does not reconcile the two. Toxicity, measured by an automatic score, fell a little when the model was told to be respectful. Without that instruction the advantage disappeared, and when told to be toxic the models were much more toxic than GPT-3. And on the paper's own measure of bias, the models were "not less biased than GPT-3". The authors also write that in most cases their models follow the user's instruction "even if that could lead to harm in the real world". The DPO paper shows a case in which GPT-4, used as a judge, found an answer more accurate although it contained a wrong sum.

## Common confusions

- **Preference optimisation and DPO.** This page uses *preference optimisation* for every method that trains on comparisons. *(This is the page's own usage; none of the five source pages defines the term.)* Direct Preference Optimization is one such method.
- **RLHF and PPO.** RLHF is the whole procedure with human comparisons and a reward model. PPO is one algorithm for its last step. The InstructGPT paper sometimes uses "RLHF" for the last step alone.
- **RLHF and RLAIF.** The difference is who labels the comparisons. In Constitutional AI both kinds are used together.
- **Feedback model and reward model.** In Constitutional AI the feedback model compares two answers and produces labels. The reward model is trained on those labels, and on human ones, and gives the scores for reinforcement learning.
- **Reward from a rule and reward from preferences.** A rule can check a sum. A reward learned from comparisons predicts what a judge would prefer. DeepSeek-R1 uses both.
- **Preference optimisation and instruction tuning.** Step 1 of InstructGPT learns from examples of good answers. In the sense of the page [instruction-tuning](instruction-tuning.md) this is instruction tuning, although the paper does not use that term. Preference optimisation begins where answers are *compared*.
- **A "win rate" is not a quality score.** It says how often one model's answers were preferred to those of a stated opponent, by a stated judge. Win rates against different opponents or from different judges should not be set side by side. *(The last sentence is this page's advice.)*

## Connections

- [src-constitutional-ai-2022](../sources/src-constitutional-ai-2022.md) (grounded-in) Constitutional AI: A model uses written principles to compare answers. Those judgements train a preference model, whose scores then reward the language model during further training.
- [src-deepseek-r1-2025](../sources/src-deepseek-r1-2025.md) (grounded-in) DeepSeek-R1: DeepSeek-R1 uses rule-based rewards for reasoning data and learned preference rewards for general data. The paper warns that extended training on learned rewards can encourage the model to exploit weaknesses in the scoring.
- [src-dpo-2023](../sources/src-dpo-2023.md) (grounded-in) DPO: The paper shows how to train a language model directly to match human preferences without fitting a separate reward model or training by trial and error.
- [src-instructgpt-2022](../sources/src-instructgpt-2022.md) (grounded-in) InstructGPT: The paper is the source for the route through a reward model: people say which of several answers they prefer, a second model learns to predict this, and the language model is then trained to score well with it.
- [src-ppo-2017](../sources/src-ppo-2017.md) (grounded-in) PPO: PPO learns by trial and error. Its clipping rule limits the benefit a training update gets from changing the chances of actions too much.
- [fine-tuning](fine-tuning.md) (kind-of) Fine-tuning: Preference optimisation is fine-tuning that uses feedback about which answers people prefer, such as judgements comparing possible answers.
- [instruction-tuning](instruction-tuning.md) (contrasts-with) Instruction tuning: Instruction tuning can teach from examples of suitable answers. Preference optimisation uses feedback about which answers are preferred, often as a later training step.
- [language-model](language-model.md) (related) Language model: Preference optimisation changes a trained language model so that it gives more of the kinds of answers people prefer.
- [llm-reasoning](llm-reasoning.md) (related) Reasoning in large language models: Reasoning training can reward answers that pass a correctness check. Preference optimisation rewards desirable responses, and a model can train on both kinds of feedback.

## Open questions (declared gaps)

- **Which route is better?** The cited pages do not settle it. The DPO paper compares its method with PPO on a few tasks and with models of up to 6B parameters. DeepSeek-R1, the newest work here, uses learned reward models and reinforcement learning for part of its training.
- **How should principles or judges be chosen?** The Constitutional AI and InstructGPT papers both leave this open.
- **When does the score stop being a good guide?** The InstructGPT paper describes the problem and a way to limit it. The DeepSeek-R1 paper reports it and used preference rewards only briefly, which this page reads as a limit. The Constitutional AI paper reports side effects of long training and, like the DPO paper, leaves the question open. The cited pages give no general rule for when to stop.
- **What came later?** Variants of DPO and later alignment methods are not covered.
- **Does it carry over to health research?** This page draws no conclusion about clinical or epidemiological use. The InstructGPT paper names medical diagnoses among the examples of domains in which language models "should be deployed only with great care, or not at all".
