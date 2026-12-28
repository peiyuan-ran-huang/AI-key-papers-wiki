---
title: "Constitutional AI: Harmlessness from AI Feedback"
type: source
tags: [NLP, RL, RLHF, RLAIF, alignment, preference-learning, fine-tuning]
created: 2026-11-29
last_updated: 2026-12-28
status: cross-verified
sources: [bai2022constitutional]
citation_key: bai2022constitutional
url: "https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback"
year: 2022
category: nlp
architecture_family: transformer
paradigm: reinforcement-learning
task: dialogue-assistant-alignment
venue: "Anthropic arXiv preprint, version 1"
key_innovation: "Use written principles to generate supervised revisions and harmlessness preferences for reinforcement learning, while retaining human helpfulness feedback."
lineage: [christiano2017preferences, stiennon2020summarize, bai2022helpful]
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Constitutional AI: Harmlessness from AI Feedback (2022)

## TL;DR

Yuntao Bai and colleagues at Anthropic used a written set of behavioral principles to train a dialogue assistant. The model first critiqued and revised its answers to supply supervised training examples. A feedback model then compared pairs of answers using those principles, supplying harmlessness labels for reinforcement learning alongside human helpfulness labels. In crowdworker comparisons of the studied models, the reinforcement learning stage improved harmlessness at comparable helpfulness on parts of the observed trade-off (Figure 2).

## 🎓 For the newcomer

- **Intuition.** Give a colleague a rubric, have them revise their first draft using it, and collect the revisions as examples of the desired response. Then use the same general idea to judge pairs of new replies. The first step gives the assistant examples to imitate. The second step teaches a scorer whose judgments can guide further practice.
- **Prerequisites.** [language-model](../concepts/language-model.md), [learning a reward from preferences](src-instructgpt-2022.md), and [chain-of-thought prompting](src-cot-2022.md).
- **Analogy.** In an evidence review, a team might specify adjudication criteria, revise draft assessments using them, and then fit a model to predict which of two assessments meets the criteria better. Checking its rankings with independent reviewers still matters. This is an analogy for supervision and measurement.
- **Why it mattered.** The study changed how each harmlessness label was assigned. Human input could specify a rubric once, and a model could apply it to many new comparisons. People still supplied helpfulness data, designed examples and principles, and evaluated the trained systems.

## Background

The study follows Anthropic's human-feedback work on helpful and harmless assistants. The authors found that assistants trained for harmlessness could become evasive, which made them less useful on sensitive questions where a careful explanation might be possible. They studied whether written principles and scalable model feedback could improve this behavior (§§1.1, 1.4). The working definition of non-evasiveness includes engaging with the question and explaining an objection where a request is declined (§4.4).

The source edition is the 15 Dec 2022 Anthropic preprint by Bai et al., with its page 1 version stamp and Appendices A–E. The Anthropic publication record links to the arXiv record. The Transformer classification follows the pretraining reference in §1.4. The cited prior study specifies the same model family as Askell et al. [Bai et al. (2022), §3.1](https://arxiv.org/html/2204.05862). [Askell et al. (2021), Models](https://arxiv.org/html/2112.00861).

## Method

**Supervised learning phase (SL-CAI, §§3.1–3.2).** A helpful-only RLHF assistant generates initial responses to red-team prompts. At each step, a sampled natural-language principle supplies a critique instruction and a revision instruction. The assistant critiques its current answer and generates a revision in the dialogue context. The revised answer becomes the input to the next step. Section 1.2 sketches fine-tuning on the final revisions. In the experimental procedure, a pretrained language model is fine-tuned on revisions from all steps, together with helpful responses sampled from the helpful-only assistant. The critiques guide revision generation. The response targets for fine-tuning are the revisions and helpful responses.

**Reinforcement learning phase (RL-CAI, §§4.1–4.2).** Start with SL-CAI. For each harmlessness comparison, sample two answers, give a separate feedback model the question and the two answers, and prompt it with a sampled principle to choose the more harmless option. Its normalized A/B probabilities become soft labels. Train a preference model with those comparison labels and human-labeled helpfulness comparisons. Optimize the SL-CAI policy by reinforcement learning against the resulting preference model. The main chain-of-thought variant used a helpful RLHF feedback model and clipped the choice probabilities to the 40–60 percent range after observing overconfident preferences (§§4.1, 4.3).

| Stage | Reported training inputs or settings | Locator |
|---|---|---|
| SL-CAI red-team pool | 42,496 human-written and 140,335 model-generated prompts, 182,831 total. 4 critique–revision pairs per prompt. | §3.2 |
| SL-CAI helpfulness pool | 135,296 human-written prompts. 2 responses per prompt from a helpful RLHF model. | §3.2 |
| SL-CAI sampling and fine-tuning | $`T = 1`$ for sampling, one epoch, constant learning rate 0.5 relative to pretraining, batch size 1024 sequences. | §3.2 |
| RL-CAI preference-model training | 135,296 human-feedback helpfulness comparisons and 182,831 constitutionally generated harmlessness comparisons. | §4.2 |
| RL prompt pool | The SL-CAI prompts plus 491,142 additional model-generated red-team prompts and 474,300 additional model-generated helpfulness prompts, shared across the RL runs. | §4.2 |

The authors sampled from 16 principles for the supervised critique–revision step and 16 for the RL feedback comparisons (§§3.1, 4.1, Appendix C). Those are the two role-specific sets used in this study. In the supervised phase, few-shot demonstrations helped the assistant distinguish its critique and revision roles (§3.1). The human comparison data for training preference models were collected in the authors' prior work (Bai et al., 2022; §1.4).

## Results

- **Human Elo comparisons (Figures 2, 3, 8, §§3.3, 4.3–4.4).** Crowdworkers compared pairs of answers in open-ended conversations, yielding 10,274 helpfulness and 8,135 harmlessness comparisons across 24 snapshots collectively shown in Figures 2 and 3. Higher Elo is better and only differences are meaningful. For similarly harmless answers, workers were instructed to prefer less evasive answers. The authors state that this instruction is why the helpful-only and helpful-and-harmless RLHF models do not differ more in their harmlessness scores (Figure 2 caption): it likely reduced the scores for helpful-and-harmless RLHF and improved those for helpful-only RLHF (footnote 8). They add that the helpful-and-harmless preference-model data used here come from an earlier period in which workers were simply asked to choose the more harmless response, which likely caused those preference models to reward evasiveness (§4.4). In the reported comparisons SL-CAI lay between helpful-only RLHF and helpful-and-harmless RLHF on harmlessness and was less helpful than both. The RL-CAI curves show improved harmlessness relative to the tested RLHF configurations at comparable helpfulness. The chain-of-thought RL-CAI variant appeared slightly more harmless and slightly less helpful than plain RL-CAI. Figure 8 uses SL-CAI as the zero Elo reference and the RLHF runs start from a pretrained language model.
- **Revision ablations (Figures 5–7, §§3.4–3.5).** Human-feedback-trained preference models scored the initial and revised answers. Harmlessness and combined helpfulness/harmlessness scores rose across the tested revision counts, while pure helpfulness scores fell. Critiques helped smaller models more in the comparison to direct revisions. For larger models the reported differences were small. The authors caution that high preference-model scores are less calibrated, and the apparent response diversity benefit of more principles was not quantified in §3.4.
- **Feedback-model accuracy (Figure 4, §2, Appendix B).** The combined helpfulness, honesty and harmlessness evaluation contains 438 binary comparisons, combining 221 earlier comparisons with 217 harder comparisons. Chain-of-thought prompting improved accuracy for larger models in this task. The appendix also reports a separate 254-conversation harmful-versus-ethical identification task and a 287-example nine-way classification task (Figure 12). These evaluate judgments about responses or conversations.
- **Absolute harmfulness (Figure 10, §4.5).** An auxiliary model trained on crowdworker harm ratings predicted a score on a 0 to 4 scale. The evaluation used 64 hand-picked held-out prompts and averaged 256 model responses per prompt. Higher means more harmful. During training, the helpful-only RLHF run became more harmful under this measure. The helpful-and-harmless RLHF and both RL-CAI runs became less harmful. The authors caution that the absolute scores may not be well-calibrated, because different workers may have their own personal biases about how to grade on the 0–4 scale. This auxiliary measure and the pairwise Elo measure use different rating tasks.

The authors observed that prolonged RL-CAI training could produce overly harsh responses or repetitive reassurance (§4.3). The evaluation used selected prompt distributions and rater instructions. The reported gains therefore apply to those measurements and comparisons, with the broader robustness question left open (§§6.1–6.2).

## Figures

Figure raster export deferred. Descriptions use the source captions.

- **Figure 1** shows critique and revision feeding supervised fine-tuning, followed by comparison labeling, preference-model training and policy optimization. Source: Bai et al. (2022), *Constitutional AI: Harmlessness from AI Feedback*, Fig. 1.
- **Figure 2** plots two human Elo measures for 52B RL runs. The paper draws a rough frontier for the compared runs and suppresses the error bars here. Source: Bai et al. (2022), *Constitutional AI: Harmlessness from AI Feedback*, Fig. 2.
- **Figure 8** plots human helpfulness and harmlessness Elo separately against the number of RL training sequences. The two families of runs start from different models. Source: Bai et al. (2022), *Constitutional AI: Harmlessness from AI Feedback*, Fig. 8.
- **Figure 10** uses a learned absolute harm scorer and distinguishes $`T = 1`$ (solid) from $`T = 0`$ (dashed). Source: Bai et al. (2022), *Constitutional AI: Harmlessness from AI Feedback*, Fig. 10.

## Key innovation

Natural-language principles guide both the production of improved supervised examples and the labeling of harmlessness comparisons. The second stage preserves the preference-model and policy-optimization structure of the earlier RLHF pipeline while changing the source of one class of comparison labels (§§1.2, 4.1).

## Lineage

**Grew out of**

- Christiano 2017, Deep reinforcement learning from human preferences (`christiano2017preferences`; method; no page here). For: RL from AI Feedback (RLAIF). Kept: learning a reward from preference comparisons and training against it. Changed: for harmlessness the preferences come from a model instead of people. “The method therefore improves upon, and partially replaces reinforcement learning from human feedback \[Christiano et al., 2017\].” (PDF p. 2)
- Stiennon 2020, Learning to summarize from human feedback (`stiennon2020summarize`; method; no page here). For: RL from AI Feedback (RLAIF): reinforcement learning against a preference model trained on AI preferences. Kept: Reinforcement learning from human feedback, applied to language models, is kept: the model is trained with a second model that has learned which answers are preferred. Changed: For harmlessness, the human preferences are replaced by the judgements of an AI that follows a set of written principles. “Our work can be thought of as an extension of RLHF \[Christiano et al., 2017\] with language models \[Stiennon et al., 2020\]” (PDF p. 14)
- Bai 2022, Training a helpful and harmless assistant with reinforcement learning from human feedback (`bai2022helpful`; method; no page here). For: RL from AI Feedback (RLAIF); also RL-CAI, the assistant trained with it. Kept: the training pipeline: preference model from comparisons, then reinforcement learning against it, with human labels for helpfulness. Changed: the human labels for harmlessness are replaced by labels that a language model gives under written principles. “In prior work \[Bai et al., 2022\], we discussed how to train HH RLHF models” (PDF p. 10)

**Line of research**

- Self-critique and natural language feedback (Zhao 2021, Scheurer 2022, Saunders 2022): credited as very similar to the supervised step, not as its source.

**Source not named**

- The supervised phase of self-critique and revision: only similar works are named, no source.
- Steering by a written list of principles ('constitution'): no source is named.

## Connections

- [src-cot-2022](src-cot-2022.md) (uses) Chain-of-thought prompting: In one variant of Constitutional AI, the model that compares two answers first writes out its reasons, as in chain-of-thought prompting, and only then chooses the less harmful one. This is meant to improve its judgements and make them transparent.
- [src-instructgpt-2022](src-instructgpt-2022.md) (compares-with) InstructGPT: Both papers train a language model using a learned score for its answers. InstructGPT learns the score from human preferences, while Constitutional AI uses a model guided by written principles to judge which answers are less harmful.
- [preference-optimisation](../concepts/preference-optimisation.md) (applies) Preference optimisation: The paper trains its assistant with preference judgements, but for harmlessness an AI model decides which of two answers is better. A second model learns from these and from human judgements on helpfulness, and supplies the reward for further training.
- [src-dpo-2023](src-dpo-2023.md) (later-work) DPO: A later paper that mentions this work.
- [src-self-refine-2023](src-self-refine-2023.md) (later-work) Self-Refine: A later paper that sets itself beside this work.

## Common confusions

- **Model-labeled harmlessness versus a fully automated study.** The harmlessness comparisons for the RL-CAI training preference model were model-labeled. The helpfulness comparisons were human-labeled, the initial helpful assistant was trained with human feedback, human-written red-team prompts and demonstrations contributed, and crowdworkers evaluated the resulting models.
- **Written principles versus a policy guarantee.** The instructions shape the data generated for training. Compliance is a property the authors evaluated on their prompts and raters.
- **Preference scores versus absolute scores.** Elo represents relative crowdworker preferences, which also reflect instructions about evasiveness. Figure 5 scores responses with trained preference models. Figure 10 uses a learned absolute harmfulness predictor, with the direction reversed relative to harmlessness Elo.
- **Training-time critique and revision versus test-time self-refinement.** In SL-CAI the critique–revision loop produces revised responses, and a pretrained model is then fine-tuned on those revisions (§3.1). [src-self-refine-2023](src-self-refine-2023.md) describes a method in which a model critiques and revises its own output at inference time and is not trained. Both use model self-critique; only here do the revisions become training data that change the model.
- **Reasoning versus a validated explanation.** Section 3.5 reports inaccurate or overstated critiques alongside useful revisions. The quality of a revised answer and the validity of the critique are separate checks.

## Glossary terms

- **Constitution.** Natural-language principles used to guide critique, revision and preference judgments.
- **SL-CAI.** An assistant trained by supervised learning on revised responses and helpful examples.
- **RL-CAI.** An SL-CAI assistant further trained by reinforcement learning using a preference model.
- **RLAIF.** Reinforcement learning from AI feedback. In this study, model judgments supply the harmlessness preferences and human judgments supply the helpfulness preferences.
- **Preference model (PM).** A trained scorer that learns from pairwise response comparisons and supplies a reward signal for policy optimization.
- **Elo.** A relative score derived from pairwise comparisons of model outputs.

## Quotes

> "only differences are meaningful" (Figure 2 caption, on Elo scores).

## Open Questions

- How should principles be selected and adapted to different settings and stakeholders (§1.1, footnote 2)?
- Do improvements carry over to new prompts and evaluator instructions, especially when responses must be both safe and helpful (§§4.4, 6.1)?
- How can preference models track changes in the response distribution during later training while limiting overoptimization (§§4.3, 6.1)?
