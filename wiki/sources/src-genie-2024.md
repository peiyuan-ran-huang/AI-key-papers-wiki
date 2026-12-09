---
title: "Genie: Generative Interactive Environments"
type: source
tags: [world-model, video-generation, latent-actions, transformer, RL]
created: 2026-11-29
last_updated: 2026-11-29
status: draft
sources: [bruce2024genie]
citation_key: bruce2024genie
arxiv_id: "2402.15391"
url: "https://proceedings.mlr.press/v235/bruce24a.html"
year: 2024
category: rl
architecture_family: transformer
paradigm: generative
task: action-controllable-video-generation
venue: "ICML 2024, PMLR 235"
key_innovation: "Genie learns a small set of actions from video alone and lets a player choose one to steer each new frame."
lineage: [menapace2021playable]
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Genie: Generative Interactive Environments (2024)

## TL;DR

Genie learns to turn a still image into a playable sequence by watching gameplay videos without access to the players' button presses. It learns a small vocabulary of changes between frames. A player can then choose one of those codes at each step and see the model's predicted next frame. The experiments test short-term control. The authors report that longer interactions can lose consistency (§§2, 5).

## 🎓 For the newcomer

- **Intuition.** Imagine watching someone play a platform game with the controller hidden. If the character repeatedly moves left, right or up, you might invent a few buttons of your own to describe what you saw. Genie learns its own buttons by asking which small piece of extra information best helps it predict what happened next. The button names in the examples are human interpretations.
- **Prerequisites.** [Self-attention](../concepts/self-attention.md) lets different parts of a frame inform one another. [Self-supervised learning](../concepts/self-supervised-learning.md) explains how the observed next frame can provide a training target. A *codebook* is the finite list from which the model selects a representation.
- **Analogy (epidemiology).** An analyst might group pairs of visits by recurring changes in a patient's measurements while the treatment record is hidden. The groups could help reconstruct the next visit. Attributing one group to a particular treatment would require evidence about which treatment was actually given. The distinction recurs when the researchers translate Genie's learned buttons into a real game's commands.
- **Why it mattered.** The same video collection can teach a model both what a scene looks like and how a user might steer it. This opens up gameplay recordings that lack controller logs. The paper tests that idea in platformers and trains a separate model on robot videos (§3).

## Background

An action-conditioned world model normally learns from recordings paired with commands. A video generator can learn what a plausible continuation looks like while offering little control over the next individual frame. Bruce and colleagues ask whether a model can discover a usable control interface from the pictures themselves. Their main training material is 2D platformer gameplay. They curated it for image quality and clear gameplay, using 10k hand-rated videos to train a filtering classifier. These ratings concern clip quality. Players' actual moves were unlabelled (§§1–3, Appendix B).

## Method

1. **Encode what is on screen.** The video tokenizer converts frames into discrete visual tokens. Its transformer attends across patches within a frame and through time at corresponding positions. A causal mask limits temporal attention to the current and earlier frames. The tokenizer learns to reconstruct the video and is trained first (§§2–2.1, Fig. 4).
2. **Infer a change that helps predict the next frame.** During training the latent action encoder sees the history and the observed next frame. A lightweight decoder sees the history and the inferred code and tries to reconstruct that next frame. Vector quantization restricts the main model to 8 possible action codes. The decoder has to account for many transitions using this same small menu (§2.1, Fig. 5).
3. **Learn the environment's response.** A separate dynamics model learns from the video tokens and the inferred actions. It predicts the next frame's tokens with a masked-token cross-entropy objective. The action input is an additive embedding, and gradients from the dynamics prediction stop at the action representation. This model and the pixel-input latent action model train together after the tokenizer (§2.1).
4. **Play.** Starting with an image, the player chooses a code. The dynamics model uses its codebook embedding and the preceding visual tokens to generate the next frame's tokens, which the tokenizer decodes. The player can change the action on the next step. Time advances a frame at a time, while MaskGIT iteratively fills tokens *within* each predicted frame. Gameplay uses the learned action codebook. The action encoder and its training decoder are unnecessary when the player supplies the codes (§2.2).

## Results

The main Platformers model used 6.8M curated 16-second clips (30k hours in §3). In the size sweep, larger dynamics models reached lower final training loss. The batch-size experiment also found lower loss with larger batches (§3.1, Fig. 9). The paper calls the final model 11B and reports 10.7B parameters in total, including a 10.1B dynamics model. It reports training on 942B tokens (§3.1). In a separate 580M comparison, training on 55M original videos gave FVD 61.4, while training on the curated 6.8M gave 54.8 (Appendix B, Table 4).

**Visual fidelity and control answer different questions.** Lower Fréchet Video Distance (FVD) means better distributional video fidelity on this comparison. For control, the authors compare two predictions of the same real frame: one using actions inferred from the observed sequence, the other using randomly sampled actions. They subtract the second prediction's peak signal-to-noise ratio from the first's and evaluate the difference at frame $`t=4`$. A larger $`\Delta_t\mathrm{PSNR}`$ means that choosing the inferred actions improved reconstruction more (§3). Table 2 shows why both metrics matter.

| Latent action model input | Dataset | Parameters | FVD ↓ | $`\Delta_t\mathrm{PSNR}`$ ↑ |
|---|---|---:|---:|---:|
| Token input | Platformers | 2.3B | 38.8 | 1.33 |
| Pixel input (Genie) | Platformers | 2.5B | 40.1 | 1.91 |
| Token input | Robotics | 1B | 257.8 | 1.65 |
| Pixel input (Genie) | Robotics | 1B | 136.4 | 2.07 |

Pixel input improved the control measure on both datasets. Token input had the better Platformers FVD. The two Platformers rows also differ in parameter count. In the tokenizer comparison (Table 3), ST-ViViT had FVD 81.4 and control score 1.66, compared with 114.5 and 1.39 for spatial-only ViT and 272.7 and 1.37 for C-ViViT.

**Imitation in CoinRun.** A frozen latent action model assigned codes to expert videos. A policy learned to predict those codes from observations. To execute them in CoinRun, the researchers used expert sequences with real action labels to map each code to possible environment commands. That final mapping uses no information about the current observation. The authors report adaptation with as few as 200 expert labels and performance comparable to an oracle trained directly on real actions. Figure 15 plots the percentage of levels solved on the easy and hard settings, using 100 samples averaged over 5 seeds with 95% confidence intervals. The paper gives no exact solved percentage in the caption (§3.3, Appendix E).

**Robotics reporting discrepancy.** The opening of §3.2 describes a 1.3B Robotics model. The robotics-specific paragraph on the same page describes a 2.5B model and reports test FVD 82.7. The text does not explain how the two size descriptions relate. The 1B Robotics rows in Table 2 belong to a separate input ablation.

**Operating limits.** The authors report 16 frames of memory, unrealistic generated futures and an interaction rate around 1 FPS (§5). Appendix F gives a separate, smaller CoinRun training example using a random policy to collect 10M transitions and a codebook of 6 actions (Table 16).

## Figures

[figure-extract-deferred] Figures are described from the proceedings captions, with no embedded images. The robotics reference and CoinRun comparison were also checked on the guarded page images. Source for Figures 1–17: Bruce et al. (2024), *Genie: Generative Interactive Environments*.

- **Figures 1–2** show trajectories from different prompts. Figure 1 pairs generated art and a hand-drawn sketch with user-chosen actions. Figure 2 adds a photograph and compares what two selected action codes do.
- **Figures 3–5** distinguish the training pipeline (3), the spatial and temporal attention layers (4), and the model that infers an action from frames during training (5).
- **Figures 6–8** separate the video tokenizer (6), the masked-token dynamics predictor (7), and the inference loop in which the user supplies the action (8).
- **Figure 9** plots training loss across model sizes and batch sizes. Its middle panel averages the final 300 updates. It measures optimization during training.
- **Figures 10–11** show a prompt and its continuation after repeating an action four times (10) and different amounts of apparent foreground and background motion in a parallax example (11).
- **Figures 12–13** show a generated robot trajectory involving a deformable object (12) and repeated action codes applied from three different robot starting frames (13). The Robotics paragraph on p. 6 points to Fig. 17, but the Robotics panel is Fig. 13. Fig. 17 is labelled Platformers.
- **Figures 14–15** show two generated trajectories starting from an unseen RL environment image (14) and the comparison of latent-action imitation, oracle imitation and random actions on CoinRun (15).
- **Figures 16–17** give more human-steered image-prompt examples (16) and compare the effects of repeating each selected Platformers action five times from four different starting frames (17).

## Key innovation

The action code has two jobs. In training, it helps explain the change between two observed frames. During play, choosing the same code steers the next prediction before that frame exists. Restricting the number of codes makes the learned interface small enough for a person to explore.

## Lineage

**Builds on** Playable Video Generation (Menapace et al., 2021, bibliographic forward reference). Section 4 explicitly describes Genie as generalizing the earlier playable-video approach beyond domain-specific, static examples to environments created from new prompts.

Section 1 says Genie “builds upon ideas from state-of-the-art video generation models” and names Gupta et al. (MaskViT) and Villegas et al. (Phenaki) together. Section 4 compares their approaches. The paper also credits Xu et al. as inspiration for its spatiotemporal architecture and explicitly identifies their ST-transformer as a component it uses. MaskGIT supplies the masked-token prediction mechanism and VQ-VAE the discrete representation objective (§§2–2.1, 4). **Led to:** the paper proposes broader agent training as future work (§5).

## Connections

- [World Models](src-world-models-2018.md) supplies the family context in §4. Genie's question is how to supply the action input when the training videos contain no command logs.
- [Vision Transformer](src-vit-2020.md) explains attention over image patches. Genie's tokenizer also attends along the time dimension.
- [Self-supervised learning](../concepts/self-supervised-learning.md) helps explain why the next observed frame supplies a target even when nobody labels the player's move.

## Common confusions

- **A code that looks like “jump” and a recorded jump command.** The code gains its interpretation from its effects across examples. CoinRun still needs real labels to translate learned codes into game commands (Appendix E).
- **An image prompt and a language input.** For text-prompted examples, a text-to-image system first supplies an image. The Genie inference loop starts from visual input (§2.2, Fig. 10).
- **Training frame rate and play speed.** Platformers clips were sampled at 10 FPS. The implemented generator operated around 1 FPS (§§3, 5).
- **A convincing short clip and a validated simulator.** A jump-like motion or a deforming bag shows what this generator can depict. The authors report hallucinated futures and difficulty maintaining a consistent environment over longer histories (§5).

## Glossary terms

- **Latent action** — a learned discrete code for a transition that helps predict a later frame from its history.
- **Video token** — one element of the compressed visual representation of a frame. Many such tokens describe the frame on which one selected action operates.
- **Dynamics model** — the component that predicts future visual tokens conditioned on earlier tokens and actions.
- **Behavioral cloning** — training a policy to imitate a demonstrator's choices. In the latent-action experiment the initial targets are inferred action codes.

## Quotes

> “the mapping from latent to real contains no information about the current observation.” — §3.3, p. 7.

> “as few as 200 expert labels.” — Appendix E.1, p. 19.

## Open Questions

How could the model keep track of an environment after an object has been out of view for longer than its memory window? Which learned action meanings would survive a change of game or robot without fresh expert labels? The paper establishes examples of short-term consistency and tests a labelled mapping on CoinRun. Transfer of that mapping to a new environment remains open.

