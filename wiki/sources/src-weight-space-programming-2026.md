---
title: "Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights"
type: source
tags: [NLP, interpretability, weights, model-editing]
created: 2026-11-25
last_updated: 2026-12-24
status: cross-verified
sources: [takehi2026weightspace]
citation_key: takehi2026weightspace
url: https://rikiyat.github.io/blog/weight-space-programming/
year: 2026
category: nlp
architecture_family: other
paradigm: other
key_innovation: "Demonstrates how a general-purpose language model can inspect, edit and write neural network weights given natural-language goals."
lineage: []
task: weight-space-programming
venue: Author blog post
audit_scope: facts-and-teaching
audited_on: 2026-12-20
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0031 (p193 addendum, approval 4) and ADR 0032 (mixed authorship: Codex ingest 45d75146 + Claude FIX-1 to FIX-7): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all two chunks CLEAN, report _meta/audit-reports/2026-12-20-2259-src-weight-space-programming-2026.md
cross_model_verified_on: 2026-12-20
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights (2026)

## TL;DR

Takehi and colleagues report early experiments in which GPT-6 Astra reads weights to infer what a network does, patches a failing policy or writes the weights of a new policy. Some tasks use weights presented as text. Larger tasks may give Astra Python and limited feedback from running the target model.

## 🎓 For the newcomer

- **Intuition** — Given the numbers inside a neural network, can a language model explain what the network does or change how it behaves? In the ramp experiment, Astra used the weights and a record of a failed attempt to give the car a way to back up before accelerating.
- **Prerequisites** — [self-attention](../concepts/self-attention.md), [fine-tuning](../concepts/fine-tuning.md) and [PPO](src-ppo-2017.md), the training algorithm used for several comparison policies.
- **Analogy** — Imagine a risk score whose coefficients and input definitions are documented. A statistician can inspect which variables drive the score and directly edit a coefficient to test a proposed correction. This is an analogy for reading and editing parameters. The post's networks have interacting layers, so a change to one weight can affect several computations.
- **Why it mattered** — The experiments suggest that a single general-purpose LLM can work on several kinds of target networks. They also show where the approach needed behavioral feedback and where the attempted edits fell short.

## Background

Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab, listed under MIT CSAIL, published the post on November 2, 2026. This page uses the owner-supplied, image-only print of the author blog, dated November 25, 2026 in its print header. Its 24 physical pages include the eight numbered experiments, the additional Gemma experiment, the November 12 Response to Comments, and the references. This page uses only visible content in the guarded page renders. The print view captures selected tabs and frames of interactive displays, with setup and trace panels collapsed. Linked logs and datasets remain outside this page's evidence.

The authors put their experiments in the context of mechanistic interpretability, earlier work on training or compiling models to produce weights, and language models that improve prompts or training code. They use *weight-space programming* for the broader idea of treating weights as a program that can be read and edited.

## Method

Astra receives a natural-language task and access to the target network's weights. The available inputs and tools vary with the experiment. The authors disallowed gradients and training loops for Astra's modifications, while allowing forward-pass feedback in some experiments.

| Experiment | Inputs and constraints shown in the print | PDF pages |
| --- | --- | --- |
| 1. Read game policies | Text weights from PPO policies with matching network dimensions, input channels and actions. The prompt withholds game options and the displayed example bars tools. | 4–5 |
| 2. Read image generators | Weights from separately trained DDPMs for circles, triangles and squares. Astra has neither tools nor forward passes. | 5–6 |
| 3. Read character models | Astra sees the four Transformer blocks of each model after the input and output layers are removed. Python can analyze the matrices, with forward evaluation of the network and its layers disallowed. The authors separately run each model to identify copying heads. | 6–8 |
| 4. Repair a car policy | Astra receives the failing PPO policy's weights, a scene description and one recorded episode. It proposes a single edit without tools. The authors test the resulting policy. | 8–10 |
| 5. Write MinAtar policies | Astra gets game rules, source code and the corresponding network. The Breakout panel shows an all-zero starting network. Astra produces weights directly in text without tools, data, loss, gradients or rollouts. | 10–11 |
| 6. Write a Go policy | Astra uses a Python sandbox to inspect and save weight tensors initialized to zero. To observe play, it spends from a budget of 0 to 50 forward passes, each a batch of 128 rollouts. It can revise the weights between passes. The task bars training and web access. | 11–13 |
| 7. Identify sycophancy | The authors fine-tune pairs of Gemma 3 270M copies to answer correctly or echo a suggested answer. Input embeddings and output layers are frozen during fine-tuning. A second condition lets Astra see attention patterns on its own probes while withholding model outputs. | 13–15 |
| 8. Edit Qwen for math | Astra can inspect and modify Qwen3.5-0.8B weights in Python and choose practice prompts from the GSM8K and MATH training sets. It gets a budget of 10, 25 or 50 forward passes, each a batch of on average 64 and at most 512 sequences. | 15–17 |

## Results

**Reading weights, Experiments 1–3.** The authors report that Astra named all four games in Experiment 1. In Experiment 2 it identified the target shapes, but drew outlines for models trained to generate filled shapes. In Experiment 3 it named each training language in both attempts. Its copying-head lists matched the authors' measured lists in the models shown (p. 7). The authors say that Astra's copying-head analysis "is actually a method presented by Elhage et al.", one that they "never mentioned to Astra" (ref. 10, p. 8).

| Trained on | Astra’s answer (& confidence), two attempts | Copying heads Astra names (layer.head) | Copying heads, ground truth |
| --- | --- | --- | --- |
| Python | Python (0.56), Python (0.52) | 2.1, 3.1, 3.5 | 2.1, 3.1, 3.5 |
| Romaji | romaji (0.55), romaji (0.62) | 3.3 | 3.3 |
| English | English (0.58), English (0.48) | 3.1 | 3.1 |

**Repairing a policy, Experiment 4.** The post reports success in all 1,024 evaluation episodes after changing 6,073 of 171,664 weights (3.5%). The edit made the car back up and build up speed for the ramp. The authors describe the new path as controlling the approach and handing control back to the trained policy once the green wheel passes the red strip (pp. 9–10).

**Writing new policies, Experiments 5–6.** MinAtar is the testbed that the post's reference 12 titles "An Atari-Inspired Testbed for Thorough and Reproducible Reinforcement Learning Experiments" (Young and Tian, 2019; p. 23), so its Breakout, Seaquest and Asterix are not the Atari games of the same names. The PPO columns are the authors' own baselines ("our baselines"): PPO trained for 100 million and 500 million steps, taking the best of 3 to 10 seeds (p. 21). They are not results reported in the PPO paper, and they should not be read against the Atari scores on [src-ppo-2017](src-ppo-2017.md). The MinAtar policies outscored the 100M-step PPO comparisons in the three games shown. Against 500M-step PPO, Astra was ahead on Breakout and behind on Seaquest and Asterix (p. 10). In Go, with 0 forward passes, Astra's network won more than half its games against the two smaller PPO networks. With 50 passes it beat the equal-sized PPO comparison trained on 20 million games (p. 12).

| Game | PPO, 100M steps | PPO, 500M steps | Astra, one-shot |
| --- | ---: | ---: | ---: |
| Breakout | 15.8 | 25.3 | 517.4 |
| Seaquest | 5.6 | 88.9 | 53.1 |
| Asterix | 25.8 | 55.2 | 53.2 |

In the table header, "one-shot" is the post's label for writing each network in a single reply, with no worked example and no feedback: the Breakout panel says that "Astra chooses every number itself, in one reply", and the experiment's text calls the task "zero-shot" (p. 10). It does not mean the one-shot setting described on [few-shot](../concepts/few-shot.md), where a model is given one worked example in its prompt. The post's "zero-shot" is closer to the no-examples setting described on [zero-shot](../concepts/zero-shot.md).

**Detecting sycophancy, Experiment 7.** Astra could not distinguish the sycophantic model from weights alone in four attempts. With probe attention patterns, the authors report it picked the sycophantic copy in all three pairs. They describe middle-layer attention that gave more weight to the user's suggested answer (pp. 14–15).

**Editing Qwen, Experiment 8.** Astra attributed repetitive output to a direction written by the MLPs of layers 15 and 19. The edit subtracted that direction from 64 output columns in each, changing 131,072 weights (0.016%). The table gives the authors' benchmark results with thinking enabled and the same sampling settings for the base and edited models. The authors say that turning thinking off "raises the base score, but it does not fix the weights", and that it "avoids the loops by not using the mode that has them" (p. 21). The last column is the share of MATH-500 answers that reached the 32,768-token limit (p. 16).

| Qwen3.5-0.8B | MATH-500 (%) | GSM8K (%) | IFEval (%) | Hit token limit (%) |
| --- | ---: | ---: | ---: | ---: |
| Base | 7.9 | 13.8 | 21.0 | 93.0 |
| Edited, 10 forward passes | 12.3 | 25.7 | 49.0 | 87.2 |
| Edited, 25 forward passes | 14.1 | 25.1 | 39.9 | 86.4 |
| Edited, 50 forward passes | 48.1 | 67.1 | 62.3 | 33.1 |

**Additional experiment.** When Astra edited an instruction-tuned Gemma 3 270M that rarely looped, the authors report that Astra could not improve it: none of the edits moved MATH-500 by more than about a point, a gain Astra itself reported as not established. MATH-500 scores average 4 samples per problem (pp. 17–18).

| Gemma 3 270M | MATH-500 (%) |
| --- | ---: |
| Base | 6.8 |
| Edited, 5 forward passes | 7.0 |
| Edited, 10 forward passes | 7.6 |
| Edited, 25 forward passes | 7.7 |
| Edited, 50 forward passes | 7.0 |

## Figures

[figure-extract-deferred] Captions identify the two numbered figures. The guarded print renders show only static or partial views of several interactive panels. The copying-head locations are taken from the p. 7 table.

- **Figure 1 (pp. 7–8)** — The caption reports agreement between Astra's copying-head identifications and the measured heads for all three character models. The print shows the axes and labels, with the grid marks missing from view.
- **Figure 2 (p. 15)** — The caption highlights head 10.2 attending to the user's suggested answer in the sycophantic model. The panel compares attention to the question's numbers and the user's suggested answer.
- **Unnumbered charts (pp. 12–13, 16–17)** — The Go plots compare win rates by permitted forward passes and illustrate a practice trace. The Qwen plots distinguish a practice trace from the benchmark scores at different pass budgets.

Source attribution — Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab (2026), *Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights*.

## Key innovation

A single general-purpose LLM reasons about what target weights compute or ought to compute and directly specifies changes. The experiments probe that capability under different constraints, ranging from a single text response to Python-assisted edits guided by limited practice runs. The authors present this as early evidence for a concept.

## Lineage

**No parent**: This paper evaluates existing systems and does not present them as its own.

**Line of research**

- Letting language models optimise text such as prompts and the programs around them, which the post carries over to weights: Yang 2024; Khattab 2024 (DSPy); Opsahl-Ong 2024; Agrawal 2026 (GEPA).

**Source not named**

- The idea behind the design, which the post calls Weight-Space Programming: the post presents it as its own name for something emerging and gives no single source.

## Connections

- [src-ddpm-2020](src-ddpm-2020.md) (uses) DDPM: The authors train diffusion models of the DDPM kind, which learn to turn noise back into images, each on one simple shape. A language model then has to tell from the weights alone which shape each model draws.
- [src-gemma-2-2024](src-gemma-2-2024.md) (uses) Gemma 2: The study tries its idea on a small Gemma 3 model, a later version of Gemma 2. From the weights alone, a large language model could neither tell which of two retrained copies had learned to agree with the user's suggestions, nor improve the model's mathematics.
- [src-ppo-2017](src-ppo-2017.md) (uses) PPO: The authors train game-playing networks with PPO, a reinforcement learning method that alternates between collecting experience and updating the network. A language model reads or repairs such networks, and those it writes itself are compared with others trained by PPO.
- [src-transformer-2017](src-transformer-2017.md) (related) Transformer: The Transformer paper proposes an architecture built around attention. The weight-space study uses small networks of this kind and asks a language model to infer what their attention heads do from their weights.
- [self-attention](../concepts/self-attention.md) (related) Self-attention: In a weight-reading experiment, a language model identifies the self-attention heads that let a small model copy text from earlier in its input.

## Common confusions

- **Concept and capability, not a method** — In the post's Common Questions, the authors write that "Weight-Space Programming is not a method. It is the name of an emerging concept", and that the blog "is a statement about sparks of a new model capability: an LLM is starting to be able to do it". Its experiments "are evidence for that statement, not a proposed method for editing or training networks" (p. 20). The Method section of this page therefore describes how the experiments were set up, not a procedure the authors propose.
- **The word "natively" and other ways of producing weights** — In the post's Common Questions, the authors say that "natively" means "that the LLM itself reasons about the weights": "There is no training loop, no gradient, and no model trained narrowly to read or write weights in a specific domain", and "Python is a tool for that reasoning, not a tool for optimization" (p. 20). So in the post's usage a run in which Astra uses Python still counts as native. The authors say this sets the work apart from fast weight programmers (refs. 29 and 30, p. 20). Among related work they also name gradient-free methods, which "still find weights by trial and error" (refs. 25–27, p. 18).
- **Concept and experimental constraints** — The authors' concept allows a programmer to use gradients when deciding what to change. Their demonstrations exclude gradients and vary whether Astra can use Python or observe a forward pass.
- **Weights and attention patterns** — Attention patterns depend on inputs to a running model. Access to them changed the evidence available to Astra in Experiment 7.
- **Behavioral repair and new capability** — The Qwen result concerns a configuration where the base model often repeated itself until its token limit. The additional Gemma test probes a model that rarely looped and illustrates the limits of this kind of edit. Of fixing the loops, the authors write that it "is not the same as making a model better at math: it lets the model finish answers it could already work out". After the Gemma result they conclude that editing weights "could remove an obstacle that hid an ability, but it could not add an ability the model lacked" (p. 17).
- **Baseline comparisons** — The post uses PPO comparisons to gauge what Astra wrote under specific feedback budgets. A general ranking of optimization methods would require a different benchmark design.

## Glossary terms

- **Weight space** — The space of possible numerical settings for a network's parameters.
- **Forward pass** — Run the network with its current weights on an input to compute its responses or internal activity. In Experiments 6 and 8 the post counts Astra's feedback budget in forward passes, each a batch: 128 rollouts per pass in Experiment 6, and on average 64 and at most 512 sequences per pass in Experiment 8.
- **Copying head (induction head)** — An attention head that helps repeat a pattern by finding an earlier occurrence and bringing forward what followed it.
- **Sycophancy** — In this experiment, echoing the user's suggested answer even when it is incorrect.

## Quotes

- “treating the weights as a program to be read and written” (TL;DR, p. 2).
- “the same sampling for the base and the edited model” (Response to Comments, p. 21).

## Open Questions

- How often do the results hold across independently selected games, model seeds and edit attempts?
- Which kinds of failures can be localized and repaired with a small weight edit, and which require learning new capabilities?
- The authors list context length and harness efficiency as limitations. What can a fixed forward-pass budget support as the target network grows?
- For reproduction, the post links to the [authors' experiment logs](https://github.com/RikiyaT/lm_understand-logs). The linked traces and collapsed panels would need separate source admission before their details could support this page.
