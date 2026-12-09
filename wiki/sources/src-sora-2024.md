---
title: "Video generation models as world simulators"
type: source
tags: [video-generation, diffusion, transformer, latent-diffusion, prompting, CV]
created: 2026-11-29
last_updated: 2026-12-09
status: draft
sources: [brooks2024sora]
citation_key: brooks2024sora
url: "https://openai.com/index/video-generation-models-as-world-simulators/"
year: 2024
category: generative
architecture_family: transformer
paradigm: generative
key_innovation: "Sora models images and videos of different shapes and lengths with one diffusion transformer by turning compressed visual data into sequences of spacetime patches."
lineage: []
task: text-to-video
venue: "OpenAI technical report, February 15, 2024"
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Video generation models as world simulators (2024)

## TL;DR

A still image is a one-frame case of the same representation Sora uses for video. Sora compresses each example, divides it into patches spanning space and time, and learns to recover clean patches given noisy ones and a prompt. Tim Brooks and colleagues report that Sora sometimes keeps track of a subject that leaves the frame, yet can also make objects appear spontaneously. These observations motivate their proposal to study video generators as simulators. The evidence in the report is qualitative. (Opening summary and scope, columns 31257–32862, patch representation, 45574, object persistence, 79845, discussion, 86051, and byline, 129176.)

Source locators are opening-tag columns on line 864 of the archived publisher report.

## 🎓 For the newcomer

- **Intuition.** Think of a camera panning past a person. To depict that person again a few seconds later, a generator needs to relate distant parts of the clip. Sora represents small regions of the compressed clip as a sequence the transformer can process together. Keeping a person recognisable across shots is one of the abilities the authors describe, with occasional failures. (45574, 79845)
- **Prerequisites.** [Self-attention](../concepts/self-attention.md) explains how a transformer relates positions in a sequence. [Denoising diffusion](src-ddpm-2020.md) gives the background for learning from noisy examples. [Prompting](../concepts/prompting.md) explains how an input can specify what to generate.
- **Analogy.** In a longitudinal study, recording clinical events in a common format lets one analysis handle both short and long histories. A common format alone tells us little about whether a predicted history would follow an intervention. Likewise, patches let one model handle clips of different lengths. A plausible sequence still needs a separate test of whether events obey the relevant physical rules. This is a teaching analogy.
- **Why it mattered.** The same trained model could produce portrait and landscape video and could also generate stills. The examples let researchers ask two separate questions about a generated clip. Does it look coherent when the camera moves? Does the state of an object change correctly when someone acts on it? The report gives cases where the answers can differ. (57036, 76289, 78582–81453, 86051)

## Background

Earlier video generators often focused on a particular kind of footage or used clips of a fixed size or short duration. This creates a practical problem. A square crop can remove a subject at the edge of a wide shot before the model ever sees it. The authors drew inspiration from language models, which use tokens for many kinds of text. Their visual counterpart is a patch in a compressed image or video. (33252, 37403, 55741, 58992)

## Method

1. **Compress, then form tokens.** A learned network reduces the spatial and temporal dimensions of raw video. Sora works in this latent space. A separate decoder maps generated latents back to pixels. Patches cut from the compressed representation become transformer tokens. An image occupies one frame, so it fits the same representation. (42410, 43898, 45574)
2. **Learn to denoise.** The diffusion transformer receives noisy patches together with conditioning information such as text. The report describes the training target as the original clean patches. At generation time, the arrangement of randomly initialized patches sets the output dimensions. For a still image, the authors specify Gaussian noise on a spatial grid one frame deep. (45574, 47135, 76289)
3. **Provide language at training and generation time.** For training, the team applied the DALL·E 3 re-captioning technique to video. They trained a descriptive captioner and used it to caption every training video. At generation time, GPT could expand a user's short prompt into a detailed caption for Sora. The authors attribute better agreement with the text and better video quality to training with descriptive captions. (61039–61786)

## Results

| Comparison or task | What the authors report | Locator (column) |
|---|---|---|
| Training compute | With seeds and inputs fixed, samples improved as training compute increased. The comparison is qualitative. | 32862, 53814 |
| Size and framing | The largest model generated up to a full minute of high-definition video. The authors give widescreen `1920x1080p` and vertical `1080x1920` as video examples. A version trained on square crops sometimes showed only part of the subject. The authors report better framing with native aspect ratios. | 33252, 57036, 58992 |
| Still images | With the time dimension set to one frame, Sora generated images up to `2048x2048`. This upper bound is reported for still images. | 76289 |
| Conditioning and editing | An image plus a prompt could be animated. In one backward-extension example, three beginnings led to the same ending. The report also describes extending both ends to make a loop, applying SDEdit for zero-shot changes to style or setting, and interpolating between two input videos. | 63620, 65238, 69173–70541, 72258, 74358 |

For camera motion, the authors describe scenes that remain spatially consistent as the viewpoint changes. They report that people or objects can persist through occlusion, and that actions sometimes leave lasting traces, such as paint strokes. They also describe a caption-prompted Minecraft example in which Sora rendered the game while controlling a player with a basic policy. The report gives no success rate for these examples. It describes errors in glass shattering and in how food changes after a bite, as well as incoherence in longer samples. (78582–84215, 86051)

## Figures

The approved archive contains no standalone visible captions. The report describes the compute and cropping comparisons in its body text (53814, 58992). The observations above are attributed to that text. Videos and stills were outside the draft's evidence scope.

## Key innovation

The patch grid does two jobs. It gives a transformer a common unit for learning from examples of varying duration and shape, and it lets the user choose an output shape when sampling. A still image is the one-frame case of the same construction. (45574, 57036, 76289)

## Lineage

**Builds on.** The authors write, “We take inspiration from large language models” (37403, references 13 and 14). The inspiration is attributed collectively to the language-model approach. The same paragraph cites earlier visual patch representations together (references 15–18). The report identifies Sora's backbone as a diffusion transformer (47135, reference 26), credits DALL·E 3 with the re-captioning procedure applied to the video training set (61039, reference 30), and applies SDEdit to an editing task (72258, reference 32). These are specific architectural and procedural relationships. The admitted text supplies no individual claim of derivation beyond those uses.

**Led to.** Brooks and colleagues propose continued scaling as a research direction for physical and digital simulation (84215, 87731). The report leaves that proposal open.

## Connections

- [DiT](src-dit-2023.md) offers an image-generation comparison for understanding the diffusion transformer. Sora's tokens can also span time. (45574, 47135)
- [Latent diffusion](src-stable-diffusion-2022.md) gives background on running generation in a compressed representation and decoding the result to pixels. Sora compresses time as well as space. (42410, 43898)
- [Prompting](../concepts/prompting.md) helps distinguish a user's request from the expanded caption that can reach the video model. (61786)

## Common confusions

- **Training captions and user prompts have different roles.** A captioner describes existing training footage. GPT elaborates a request for footage that has yet to be generated. (61039–61786)
- **Object persistence and physical accuracy are separate tests.** A person may retain their appearance through an occlusion while another sample mishandles the state change caused by eating. Neither example measures how often a model succeeds. (79845, 81453, 86051)
- **Training target and visible output live in different spaces.** The transformer predicts clean *latent patches*. The decoder produces pixels. (43898, 47135)

## Glossary terms

- **Spacetime patch.** A portion of a compressed clip that serves as one transformer token. (45574)
- **Conditioning.** Information supplied to guide generation, such as a text description or an existing image. (47135, 63620, 65238)
- **Re-captioning.** Using a trained captioner to supply descriptive text for existing training videos. (61039)
- **Object permanence.** Here, the ability to preserve a subject's identity while it is hidden or outside the frame. (79845)

## Quotes

> “Model and implementation details are not included in this report.” — Brooks et al., opening scope paragraph, line 864, column 32862.

## Open Questions

- How often does a subject retain its identity after occlusion, and how does that frequency change with clip duration? The report gives examples and acknowledges failures. (79845, 86051)
- Under matched conditions, how much does native-aspect-ratio training improve subject framing across a collection of prompts? The report describes the square-crop comparison qualitatively. (32862, 58992)
- Which tests would distinguish visually plausible motion from a correct physical state change across repeated actions? The authors' glass and food examples suggest concrete cases to test. (81453, 86051)

