---
title: "Video generation models as world simulators"
type: source
tags: [video-generation, diffusion, transformer, latent-diffusion, prompting, CV]
created: 2026-11-29
last_updated: 2026-12-28
status: cross-verified
sources: [brooks2024sora]
citation_key: brooks2024sora
url: "https://openai.com/index/video-generation-models-as-world-simulators/"
year: 2024
category: generative
architecture_family: transformer
paradigm: generative
key_innovation: "Sora models images and videos of different shapes and lengths with one diffusion transformer by turning compressed visual data into sequences of spacetime patches."
lineage: [peebles2023dit, rombach2022ldm]
task: text-to-video
venue: "OpenAI technical report, February 15, 2024"
audit_scope: facts-and-teaching
audited_on: 2026-12-21
audited_by: paper-audit-v0.26.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Video generation models as world simulators (2024)

## TL;DR

Sora compresses videos and images, divides them into patches spanning space and time, and learns to recover clean patches given noisy ones and a prompt; a still image is the one-frame case. In a qualitative evaluation, Tim Brooks and colleagues find that Sora often, though not always, models short- and long-range dependencies effectively, for example when a person or object persists after leaving the frame, but they also report numerous limitations as a simulator and failures such as objects appearing spontaneously. They believe that the capabilities they observed show continued scaling of video models to be a promising path towards capable simulators of the physical and digital world. (Opening summary and scope, columns 31257–32862, compression, 43898, patch representation, 45574, training target, 47135, object permanence, 79845, discussion, 86051–87731, and byline, 129176.)

Source locators are opening-tag columns on line 864 of the archived publisher report.

## 🎓 For the newcomer

- **Intuition.** Think of a camera panning past a person. To depict that person again a few seconds later, a generator needs to relate distant parts of the clip. Sora represents small regions of the compressed clip as a sequence the transformer can process together. Keeping a person recognisable across shots is one of the abilities the authors describe, with occasional failures. (45574, 79845)
- **Prerequisites.** [Self-attention](../concepts/self-attention.md) explains how a transformer relates positions in a sequence. [Denoising diffusion](src-ddpm-2020.md) gives the background for learning from noisy examples, although the network there is trained to predict the added noise (see Common confusions). [Prompting](../concepts/prompting.md) explains how an input can specify what to generate.
- **Analogy.** In a longitudinal study, recording clinical events in a common format lets one analysis handle both short and long histories. A common format alone tells us little about whether a predicted history would follow an intervention. Likewise, patches let one model handle clips of different lengths. A plausible sequence still needs a separate test of whether events obey the relevant physical rules. This is a teaching analogy.
- **Why it mattered.** The same trained model could produce portrait and landscape video and could also generate stills. The examples let researchers ask two separate questions about a generated clip. Does it look coherent when the camera moves? Does the state of an object change correctly when someone acts on it? The report describes consistent motion through three-dimensional space for the first question, and both successes and failures for the second. (57036, 76289, 78582–81453, 86051)

## Background

Earlier video generators often focused on a particular kind of footage or used clips of a fixed size or short duration. Standardizing the format has a cost. The report finds that a version of the model trained on square crops sometimes shows its subject only partially in view. A likely reason, which is this page's inference, is that cropping removes a subject at the edge of a wide shot before the model ever sees it. The authors drew inspiration from language models, which use tokens for many kinds of text. Their visual counterpart is a patch in a compressed image or video. (33252, 37403, 55741, 58992)

## Method

1. **Compress, then form tokens.** A learned network reduces the spatial and temporal dimensions of raw video. Sora works in this latent space. A separate decoder maps generated latents back to pixels. Patches cut from the compressed representation become transformer tokens. An image occupies one frame, so it fits the same representation. (42410, 43898, 45574)
2. **Learn to denoise.** The diffusion transformer receives noisy patches together with conditioning information such as text. The report describes the training target as the original clean patches. At generation time, the arrangement of randomly initialized patches sets the output dimensions. For a still image, the authors specify Gaussian noise on a spatial grid one frame deep. (45574, 47135, 76289)
3. **Provide language at training and generation time.** For training, the team applied the DALL·E 3 re-captioning technique to video. They trained a descriptive captioner and used it to caption every training video. At generation time, GPT turns a user's short prompt into a longer, detailed caption for Sora, a step the report describes as similar to DALL·E 3. The authors attribute better agreement with the text and better video quality to training with descriptive captions. (61039–61786)

## Results

| Comparison or task | What the authors report | Locator (column) |
|---|---|---|
| Training compute | With seeds and inputs fixed, sample quality improved markedly as training compute increased. The comparison is qualitative. | 32862, 53814 |
| Size and framing | The largest model generated up to a full minute of high-definition video. The authors say Sora can sample widescreen `1920x1080p` videos, vertical `1080x1920` videos and everything in between. A version trained on square crops sometimes showed only part of the subject. The authors report better framing with native aspect ratios. | 31257, 33252, 57036, 58992 |
| Still images | With the time dimension set to one frame, Sora generated images up to `2048x2048`. This upper bound is reported for still images. | 76289 |
| Conditioning and editing | An image plus a prompt could be animated. In one backward-extension example, three beginnings led to the same ending. The report also describes extending both ends to make a loop, applying SDEdit for zero-shot changes to style or setting, and interpolating between two input videos. | 63620, 65238, 69173–70541, 72258, 74358 |

The authors report that video models trained at scale show emergent capabilities that let Sora simulate some aspects of people, animals and environments. They say these arise without explicit inductive biases for 3D or objects and call them “purely phenomena of scale”. For camera motion, they describe scenes that remain spatially consistent as the viewpoint changes. They report that people or objects can persist through occlusion, and that actions sometimes leave lasting traces, such as paint strokes. They also describe a caption-prompted Minecraft example in which Sora rendered the game while controlling a player with a basic policy. The report gives no success rate for these examples. (78160–84215)

The authors also state that Sora has numerous limitations as a simulator. It does not accurately model the physics of many basic interactions, such as glass shattering. Other interactions, such as eating food, do not always change an object's state correctly, although the report also gives a burger left with bite marks as a success. Other common failure modes include incoherence in long samples and objects that appear spontaneously. (81453, 86051)

## Figures

The captured report has no standalone figure captions. It describes the compute and cropping comparisons in its body text (53814, 58992). The observations above are attributed to that text. This page does not use the report's videos or stills as evidence.

## Key innovation

The patch grid does two jobs. It gives a transformer a common unit for learning from examples of varying duration and shape, and it lets the user choose an output shape when sampling. A still image is the one-frame case of the same construction. (45574, 57036, 76289)

## Lineage

**Grew out of**

- [DiT](src-dit-2023.md) (`peebles2023dit`; method). For: Sora, a text-conditional diffusion model with a transformer architecture for video and images. Kept: A diffusion model whose denoising network is a transformer that works on patches of a compressed (latent) representation. Changed: Moved from images to video: the patches cover space and time, and the model is trained on videos and images of variable durations, resolutions and aspect ratios. “Importantly, Sora is a diffusion transformer.” (place not located)
- [Latent diffusion (Stable Diffusion)](src-stable-diffusion-2022.md) (`rombach2022ldm`; method). For: our method for turning visual data of all types into a unified representation (spacetime patches). Kept: The step of first compressing the images into a smaller internal representation (a latent space) and generating new ones there. Changed: Videos are compressed, in time as well as in space, and the compressed form is then cut into small pieces that cover space and time (spacetime patches). “At a high level, we turn videos into patches by first compressing videos into a lower-dimensional latent space, \[19\] and subsequently decomposing the representation into spacetime patches.” (place not located)

**Line of research**

- Diffusion models: the report calls Sora one, trained to predict clean patches from noisy ones, and cites five works together for this kind of model (references 21 to 25).
- Patches as a representation for visual data: four works are cited together as having shown that it works well (references 15 to 18).

**Source not named**

- Training on videos and images of variable durations, resolutions and aspect ratios: presented without a source.

## Connections

- [src-dit-2023](src-dit-2023.md) (builds-on) DiT: Sora is a diffusion transformer, the design that DiT studied for images: a transformer takes the place of the usual network in a diffusion model and works on patches of a compressed picture. Sora extends the patches over time to generate video.
- [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (builds-on) Latent diffusion (Stable Diffusion): Like Latent Diffusion Models, Sora generates in an internal representation of the data. Sora compresses videos into this representation, learns to generate there, and converts the result back into pixels.
- [src-dall-e-2021](src-dall-e-2021.md) (uses) DALL-E: From DALL-E 3, a later version of DALL-E, Sora takes the step of rewriting training captions: a captioning model writes detailed descriptions of all training videos. Images made by DALL-E 2 and DALL-E 3 also serve as starting pictures for videos.
- [src-genie-2024](src-genie-2024.md) (contrasts-with) Genie: Both generate video and are discussed as models of a world. Genie produces the next frame from an action that the user chooses at each step, so one can act inside its world; Sora generates a video from a prompt.
- [src-world-models-2018](src-world-models-2018.md) (contrasts-with) World Models: Both speak of a learned model that imitates a world. World Models predicts the next frame from an agent's action and can train the agent inside that model; Sora generates video from prompts and is offered as a path towards simulators of the physical world.
- [diffusion-process](../concepts/diffusion-process.md) (applies) Diffusion process: The paper's video model is a diffusion model: it is trained to recover clean pieces of videos and images from noisy ones, with guidance such as a written description.
- [tokenization](../concepts/tokenization.md) (applies) Tokenization: The paper cuts compressed videos and images into small pieces that extend over space and time. These pieces are the tokens, the units that the model works on, and give all visual data one common form.
- [prompting](../concepts/prompting.md) (related) Prompting: Sora is steered by prompts. A short text prompt is first turned by GPT into a longer, detailed caption that goes to the video model; images and existing videos can serve as prompts too.
- [src-xunzi-2026](src-xunzi-2026.md) (later-work) XunZi: A later paper that mentions this work.

## Common confusions

- **Training captions and user prompts have different roles.** A captioner describes existing training footage. GPT elaborates a request for footage that has yet to be generated. (61039–61786)
- **Object persistence and physical accuracy are separate tests.** A person may persist while hidden from view, yet eating may still fail to change the food correctly. Neither example measures how often a model succeeds. (79845, 86051)
- **Training target and visible output live in different spaces.** The transformer predicts clean *latent patches*. The decoder produces pixels. (43898, 47135)
- **Predicting clean patches and predicting noise are different training targets.** The report says Sora is trained to predict the original clean patches (47135). The networks on the linked [DDPM](src-ddpm-2020.md), [DiT](src-dit-2023.md) and [latent diffusion](src-stable-diffusion-2022.md) pages are trained to predict the added noise. The DDPM page explains that each prediction can be recovered from the other. This is a comparison between pages of this wiki; the report does not discuss it.
- **A video generator described as a world simulator and an action-conditioned world model are different ideas.** The report shows what it means by simulating through examples, such as people moving consistently through a scene or a rendered Minecraft world, and gives no formal definition (78160–82783). The model on the [World Models](src-world-models-2018.md) page predicts how a compressed state changes after an action, and [Genie](src-genie-2024.md) lets a user choose an action at each step. This report describes prompting Sora with text, images and video, and describes no action input at each step (63620, 82783). This too is a comparison between pages of this wiki.

## Glossary terms

- **Spacetime patch.** A portion of a compressed clip that serves as one transformer token. (45574)
- **Conditioning.** Information supplied to guide generation, such as a text description or an existing image. (47135, 63620, 65238)
- **Re-captioning.** Using a trained captioner to supply descriptive text for existing training videos. (61039)
- **Object permanence.** Here, people, animals and objects continuing to exist in the video while they are hidden or outside the frame. This page also calls it object persistence. (79845)

## Quotes

> “Model and implementation details are not included in this report.” — Brooks et al., opening scope paragraph, line 864, column 32862.

## Open Questions

- How often does a subject persist through occlusion, and how does that frequency change with clip duration? The report gives examples and acknowledges failures. (79845, 86051)
- Under matched conditions, how much does native-aspect-ratio training improve subject framing across a collection of prompts? The report describes the square-crop comparison qualitatively. (32862, 58992)
- Which tests would distinguish visually plausible motion from a correct physical state change across repeated actions? The authors' glass and food examples suggest concrete cases to test. (81453, 86051)
