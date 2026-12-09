---
title: "Constitutional AI: Harmlessness from AI Feedback"
type: source
tags: [NLP, RL, RLHF, RLAIF, alignment, preference-learning, fine-tuning]
created: 2026-11-29
last_updated: 2026-11-29
status: draft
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
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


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

The authors sampled from 16 principles for the supervised critique–revision step and 16 for the RL feedback comparisons (§§3.1, 4.1, Appendix C). Those are the two role-specific sets used in this study. In the supervised phase, few-shot demonstrations helped the assistant distinguish its critique and revision roles (§3.1).

## Results

- **Human Elo comparisons (Figures 2, 3, 8, §§3.3, 4.3–4.4).** Crowdworkers compared pairs of answers in open-ended conversations, yielding 10,274 helpfulness and 8,135 harmlessness comparisons across 24 snapshots collectively shown in Figures 2 and 3. Higher Elo is better and only differences are meaningful. For similarly harmless answers, workers were instructed to prefer less evasive answers. In the reported comparisons SL-CAI lay between helpful-only RLHF and helpful-and-harmless RLHF on harmlessness and was less helpful than both. The RL-CAI curves show improved harmlessness relative to the tested RLHF configurations at comparable helpfulness. The chain-of-thought RL-CAI variant appeared slightly more harmless and slightly less helpful than plain RL-CAI. Figure 8 uses SL-CAI as the zero Elo reference and the RLHF runs start from a pretrained language model.
- **Revision ablations (Figures 5–7, §§3.4–3.5).** Human-feedback-trained preference models scored the initial and revised answers. Harmlessness and combined helpfulness/harmlessness scores rose across the tested revision counts, while pure helpfulness scores fell. Critiques helped smaller models more in the comparison to direct revisions. For larger models the reported differences were small. The authors caution that high preference-model scores are less calibrated, and the apparent response diversity benefit of more principles was not quantified in §3.4.
- **Feedback-model accuracy (Figure 4, §2, Appendix B).** The combined helpfulness, honesty and harmlessness evaluation contains 438 binary comparisons, combining 221 earlier comparisons with 217 harder comparisons. Chain-of-thought prompting improved accuracy for larger models in this task. The appendix also reports a separate 254-conversation harmful-versus-ethical identification task and a 287-example nine-way classification task (Figure 12). These evaluate judgments about responses or conversations.
- **Absolute harmfulness (Figure 10, §4.5).** An auxiliary model trained on crowdworker harm ratings predicted a score on a 0 to 4 scale. The evaluation used 64 hand-picked held-out prompts and averaged 256 model responses per prompt. Higher means more harmful. During training, the helpful-only RLHF run became more harmful under this measure. The helpful-and-harmless RLHF and both RL-CAI runs became less harmful. The authors caution that workers may interpret the ends of the scale differently. This auxiliary measure and the pairwise Elo measure use different rating tasks.

The authors observed that prolonged RL-CAI training could produce overly harsh responses or repetitive reassurance (§4.3). The evaluation used selected prompt distributions and rater instructions. The reported gains therefore apply to those measurements and comparisons, with the broader robustness question left open (§§6.1–6.2).

## Figures

Figure raster export deferred. Descriptions use the source captions. Figures 2, 8 and 10 were also checked against guarded renders.

- **Figure 1** shows critique and revision feeding supervised fine-tuning, followed by comparison labeling, preference-model training and policy optimization. Source: Bai et al. (2022), *Constitutional AI: Harmlessness from AI Feedback*, Fig. 1.
- **Figure 2** plots two human Elo measures for 52B RL runs. The paper draws a rough frontier for the compared runs and suppresses the error bars here. Source: Bai et al. (2022), *Constitutional AI: Harmlessness from AI Feedback*, Fig. 2.
- **Figure 8** plots human helpfulness and harmlessness Elo separately against the number of RL training sequences. The two families of runs start from different models. Source: Bai et al. (2022), *Constitutional AI: Harmlessness from AI Feedback*, Fig. 8.
- **Figure 10** uses a learned absolute harm scorer and distinguishes $`T = 1`$ (solid) from $`T = 0`$ (dashed). Source: Bai et al. (2022), *Constitutional AI: Harmlessness from AI Feedback*, Fig. 10.

## Key innovation

Natural-language principles guide both the production of improved supervised examples and the labeling of harmlessness comparisons. The second stage preserves the preference-model and policy-optimization structure of the earlier RLHF pipeline while changing the source of one class of comparison labels (§§1.2, 4.1).

## Lineage

- **Builds on Christiano et al. (2017), *Deep Reinforcement Learning from Human Preferences*.** The paper calls its own method an improvement on and partial replacement for that RLHF framework (§1). [NeurIPS record](https://proceedings.neurips.cc/paper/2017/hash/d5e2c0adad503c91f91df240d0cd4e49-Abstract.html).
- **Builds on Stiennon et al. (2020), *Learning to summarize from human feedback*.** Section 5 identifies the language-model form of preference-based RL as part of the approach being extended. [arXiv record](https://arxiv.org/abs/2009.01325).
- **Builds on Bai et al. (2022), *Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback*.** Section 4 explicitly extends that prior pipeline by changing the source of harmlessness comparisons. Prior helpfulness data and the pretrained models are inputs to the new pipeline. [arXiv record](https://arxiv.org/abs/2204.05862).
- Section 5 also frames the paper as a follow-up to earlier assistant research by Askell et al. (2021) and Bai et al. (2022). Section 4 gives the per-work extension warrant for Bai et al. Chain-of-thought prompting is used to implement the feedback procedure (§4.1).

## Connections

- [src-instructgpt-2022](src-instructgpt-2022.md) also uses a preference model to guide policy training. Constitutional AI Section 5 names it as related work.
- [src-cot-2022](src-cot-2022.md) explains the prompting technique used in the reasoning variant of RL-CAI.
- [src-dpo-2023](src-dpo-2023.md) provides a separate approach to optimizing a policy from preferences. Compare how the feedback is obtained with how the preferences enter the training objective.

## Common confusions

- **Model-labeled harmlessness versus a fully automated study.** The harmlessness comparisons for the RL-CAI training preference model were model-labeled. The helpfulness comparisons were human-labeled, the initial helpful assistant was trained with human feedback, human-written red-team prompts and demonstrations contributed, and crowdworkers evaluated the resulting models.
- **Written principles versus a policy guarantee.** The instructions shape the data generated for training. Compliance is a property the authors evaluated on their prompts and raters.
- **Preference scores versus absolute scores.** Elo represents relative crowdworker preferences, which also reflect instructions about evasiveness. Figure 5 scores responses with trained preference models. Figure 10 uses a learned absolute harmfulness predictor, with the direction reversed relative to harmlessness Elo.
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

