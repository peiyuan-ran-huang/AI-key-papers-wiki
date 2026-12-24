---
title: "Diffusion process: making new data by learning to remove noise, step by step"
type: concept
tags: [diffusion, generative, score-matching, latent-diffusion, guidance, flow-matching, image-generation]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [ho2020ddpm, song2019ncsn, rombach2022ldm, peebles2023dit, brooks2024sora, hu2026elf, deng2026drifting, abramson2024alphafold3]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Diffusion process: making new data by learning to remove noise, step by step

> **Status: `cross-verified`.** A `concept` page synthesised from the eight source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*. Standard knowledge that the cited pages use without defining it is marked as *general background*.

## TL;DR

A **diffusion model** learns to make new data, for example images, by learning to undo damage.

- **The way down is fixed.** Random noise is mixed into a real image, a little more at each step, until almost only noise is left. Nothing is learned here.
- **The way back is learned.** A network sees a noisy image. In the basic form it is trained to say what noise is in it.
- **Making something new.** Start from pure noise and let the network guide many small steps back. The start is random, so each run can end at a different image.

Later systems keep this idea and change the details. They run it on a compressed image, steer it with a class or a text, or apply it to video, text or atom positions. As this page draws it, two recent models mark the border of the idea: ELF moves from noise to text along a *flow*, and the Drifting model needs only one step.

**Border with a neighbouring page.** [gan-vs-vae-vs-diffusion](../comparisons/gan-vs-vae-vs-diffusion.md) compares diffusion with two other families of image generators. This page explains how diffusion itself works.

## 🎓 For the newcomer

- **Intuition.** Imagine a film of a photo that slowly turns into the "snow" of an old television. Running the film forward is easy: you only add snow. Now train a network to run it backward, one small step at a time. If it can do this for many photos, you can give it a screen with nothing but fresh snow. Step by step it will "find" a photo that never existed.
- **Prerequisites** *(general background)*. *Noise* here means random numbers drawn from a normal distribution. A *network* is a calculation with many adjustable numbers, called parameters. *Training* means adjusting them so that an error, called the *loss*, becomes smaller. A *sample* is one new item that the model makes. An image is a long list of numbers, one for each colour value of each pixel.
- **Analogy from epidemiology** *(an illustration, not an identity)*. Adding noise is like adding measurement error with a known variance. The network learns what error to expect in a value that it sees. The analogy has two limits. In DDPM, the paper that the next section follows, each step also shrinks the value a little, which ordinary measurement error does not do. And measurement error is added to a true value that exists. When an image model starts from pure noise, there is no true image behind it to find. The model draws a new one.
- **Why it matters** *(this page's reading)*. The large task of drawing an image is split into many small tasks of removing some noise. There is plenty of material to practise on, because anyone can add noise to a real image and then knows the right answer.

## How it works in four moves

This section follows DDPM (*Denoising Diffusion Probabilistic Models*, 2020), whose recipe several of the later pages here take up. The idea is older: the DDPM page credits it to Sohl-Dickstein et al. (2015), who were inspired by a part of physics called nonequilibrium thermodynamics.

1. **Add noise.** DDPM uses 1,000 steps. Each step shrinks the image values slightly and adds a little normal noise. The amounts are set in advance, small at first and larger later. After the last step the image is close to pure noise.
2. **Take the shortcut.** Many small doses of normal noise add up to one larger dose. So a noisy image at any step can be made in one calculation from the clean image. This makes training cheap: there is no need to run through all the steps before it.
3. **Train the network.** Take a real image, pick a step at random, mix in the noise for that step, and ask the network which noise was mixed in. Compare the answer with the true noise and adjust the network. The network is also told which step it is looking at.
4. **Go back.** Start from pure noise. At each step, let the network predict the noise, remove a part of it, and add a little fresh noise. Repeat until the first step is reached. In the very last step no fresh noise is added.

### Why small steps, and why the result is new

*The explanations in this part are this page's reading, built on the facts named in it.*

- **Small steps keep the way back simple.** The DDPM paper chose small doses so that a step back has about the same form as a step forward, a normal distribution.
- **From strong noise the original cannot be known.** Many different clean images could lie behind the same very noisy one. A network that is trained on the average squared error then tends towards an average of the possible answers *(general background)*. One DDPM figure fits this. It shows the guesses at the final image on the way back: they go from a blur to a sharp picture, large features first and fine details last. In a longer version of the figure the very first guesses still look like noise, because at that point the guess is nearly worthless.
- **Chance decides what comes out.** The starting noise is random, and so is the fresh noise at each step. In DDPM's test on faces, runs that split only after some steps shared features such as hair colour and pose. Runs that split right at the start differed clearly.
- **New does not mean unrelated to the training data.** The network knows only what its training images taught it. The latent diffusion paper warns that generative models "can also reveal their training data", and says that it was not yet fully understood how far this applies to diffusion models of images.

## The same in the paper's notation

| Symbol | Meaning in DDPM |
|---|---|
| $`x_0`$ | the clean image |
| $`x_t`$ | the image after $`t`$ noising steps |
| $`\epsilon`$ | the noise: random numbers from a normal distribution with mean 0 and variance 1 |
| $`\beta_t`$ | the variance of the noise added in step $`t`$. It rises in a straight line from 0.0001 to 0.02 |
| $`\bar\alpha_t`$ | the product of all $`(1-\beta_s)`$ up to step $`t`$. Its square root is the factor by which the clean image is multiplied. It falls towards 0 |
| $`\epsilon_\theta(x_t, t)`$ | the network's prediction of the noise. $`\theta`$ stands for its parameters |

The shortcut of move 2 is

```math
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon .
```

The training goal of move 3 is the average squared difference between $`\epsilon`$ and $`\epsilon_\theta(x_t,t)`$. The paper calls this simplified goal $`L_{\text{simple}}`$.

**A small example with invented numbers** *(this page's own)*. Take one pixel with the clean value $`x_0=1`$. Let $`\bar\alpha_t=0.64`$, and let the noise drawn be $`\epsilon=0.5`$. Then $`x_t=0.8\times1+0.6\times0.5=1.1`$. The network sees only 1.1 and the step number.

- If it answers 0.5, the clean value can be worked out exactly: $`(1.1-0.6\times0.5)/0.8=1`$.
- If it answers 0.3, the squared error is $`(0.5-0.3)^2=0.04`$, and the clean value would be put at $`(1.1-0.6\times0.3)/0.8=1.15`$.

The sampler does not jump to such an estimate. One step back in move 4 is

```math
x_{t-1}=\frac{1}{\sqrt{1-\beta_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\right)+\sigma_t z .
```

It removes a part of the predicted noise, undoes the shrinking of that step, and adds fresh noise $`z`$, except in the last step. The size $`\sigma_t`$ of the fresh noise is fixed in advance in DDPM.

## What the network is asked to predict

Once the noisy value and the noise level are known, a prediction of the noise can be turned into a prediction of the clean value, and the other way round, as in the example. The cited papers still choose differently.

| Model | What is made noisy | What the network predicts |
|---|---|---|
| [NCSN, Noise Conditional Score Network (2019)](../sources/src-ncsn-2019.md) | images | the *score*, a direction towards more probable images (see below) |
| [DDPM (2020)](../sources/src-ddpm-2020.md) | images | the noise |
| [Latent diffusion, LDM (2022)](../sources/src-stable-diffusion-2022.md) | a compressed image | the noise |
| [DiT, Diffusion Transformer (2023)](../sources/src-dit-2023.md) | a compressed image | the noise, and also the variance of each step back |
| [Sora (2024)](../sources/src-sora-2024.md) | pieces of a compressed video or image | the clean pieces |
| [ELF (2026)](../sources/src-elf-2026.md) | vectors that stand for the [tokens](tokenization.md) of a text, its words and parts of words | the clean vectors |

The choice makes a difference to the result, even though one form can be calculated from the other:

- The DDPM authors report that predicting the clean image directly gave worse samples early in their experiments. The paper's table for a set of small photographs, CIFAR-10, tests another alternative: predicting the average of the next step back. With the full training goal (the likelihood bound, see *Common confusions*) and fixed variances, the two did about equally well. With the simplified goal, predicting the noise did much better and gave the best image scores of the comparison.
- In ELF's tests the order was different. Predicting the clean vectors stayed stable when the vectors became longer, and predicting the noise broke down. These tests used a separate network to turn the vectors back into words. In its normal design, ELF does this with the same network.

So the best target depends on the setting *(this page's reading)*.

## The score view: following the slope

NCSN (2019) reaches a similar method from another side. Picture all possible images as a landscape in which probable images lie high. The **score** is the slope of this landscape at a given point, more exactly the slope of the logarithm of the probability density. It tells how to change each pixel so that the image becomes more probable.

- **Training.** Noise is added to a real image. The target points from the noisy image back to the clean one. With enough capacity, the best network learns the slope for the noisy images as a whole, not only for the single pair.
- **Sampling.** Start from random values. Take many small moves up the slope, each with some fresh random noise. This is called *Langevin dynamics*. NCSN starts with the slopes for strong noise and passes to weaker noise in turn. Its image experiments use ten noise levels with 100 moves each.
- **Why several noise levels?** Between groups of real images there are regions with almost no data, so the slope is hard to learn there. Strong noise blurs the groups into each other and fills the gaps. In the paper's comparison, a version with only one, weak noise level gave poor images.

The two views meet. The noise that DDPM predicts points away from the shrunken clean image, and NCSN's target points towards the clean image. Up to a factor and the sign they carry the same information *(this page's arithmetic from the two formulas)*. The DDPM paper says that its training goal resembles NCSN's kind of training over many noise levels, and that its sampling resembles Langevin dynamics. They remain different models. NCSN adds noise without shrinking the image, and makes many moves at each noise level. DDPM learns one step back for each step down.

A warning for readers from statistics: in likelihood theory, the *score* is the slope with respect to the parameters of a model. Here it is the slope with respect to the data.

## Diffusion in a compressed space

An image has very many numbers, and every step has to process all of them. **Latent diffusion** first trains a separate pair of networks, an *autoencoder*: one part compresses the image, the other restores it. The compressed version is called the *latent*. The autoencoder is then left unchanged, and the diffusion model is trained on latents only. At the end, one pass through the restoring part turns the new latent into an image.

- In one example of the page, an image of 512×512×3 numbers becomes a latent of 64×64×4, which is 48 times fewer. The noising and the training goal stay those of DDPM.
- How strong the compression should be was tested on ImageNet, a large photograph collection. Without compression, training was far slower. When each side was made 32 times smaller, too much was lost. Factors from 4 to 16 worked well.
- The price is accuracy in detail. The authors call the loss of quality very small for their models with factor 4. They still say that "their reconstruction capability can become a bottleneck for tasks that require fine-grained accuracy in pixel space."

DiT works with the ready-made autoencoder of Stable Diffusion, the later release of the latent diffusion design. It changes the network that predicts the noise, and not the diffusion idea. The usual network was a *U-Net*, a convolutional network shaped like a "U". DiT takes a *transformer*, the type of network that also powers language models. Sora compresses video in space and also in time.

## Steering: conditions and guidance

**A condition** tells the model what to make. The network gets it as an extra input at each step. In latent diffusion, a text enters through [cross-attention](cross-attention.md), and an image that must match place by place, such as a low-resolution version, is laid next to the noisy input. DiT feeds in the class, such as a kind of animal, together with the step number.

**Guidance** makes the model follow the condition more strongly. In the form called *classifier-free guidance*, as DiT uses it, the class is left out at random during training. The network thus learns to predict with and without it. When an image is made, both predictions are calculated at each step. The result is moved from the prediction without the class towards the one with it, and then beyond. A number $`s`$, the guidance scale, sets how far. With $`s=1`$ the model samples as usual.

*An example with invented numbers (this page's own):* for one value the network predicts 0.3 without the class and 0.5 with it. With $`s=1.5`$, the value used is $`0.3+1.5\times(0.5-0.3)=0.6`$.

What guidance does can be seen in DiT's results for its largest model on ImageNet, at 256×256 pixels:

| | FID (lower is better) | Precision | Recall |
|---|---:|---:|---:|
| without guidance | 9.62 | 0.67 | 0.67 |
| with guidance, $`s=1.50`$ | 2.27 | 0.83 | 0.57 |

*FID measures how far a set of generated images is from a set of real ones. Precision asks whether the generated images look real, recall whether the variety of the real images is covered (general background).* So the images became more convincing, and part of the variety was lost *(this page's reading)*.

## How many steps?

- **Steps in training and steps in use are two numbers.** The latent diffusion models are trained with 1,000 noise steps, but images are made with 10 to 500 across the paper's experiments, by a faster sampling method called DDIM. DiT is trained with 1,000 and evaluated with 250.
- **The steps run one after the other.** The latent diffusion authors call their sampling "still slower than that of GANs". GANs are another family of image generators, which make an image in one pass.
- **More steps do not replace a larger network.** In a DiT test, a smaller model with 1,000 steps had a worse FID (25.9, from 10,000 images) than a larger model with 128 steps (23.7), although it used about five times as much computation for each image.
- **A model can be trained to need fewer steps.** In *distillation*, a second model learns to do in one step what the first did in several. This is further training, after the first model is finished. ELF's authors tried this down to a single step. Below 8 steps the results were still worse than with 8 to 32 steps.

## Two neighbours that mark the border

**ELF: a flow from noise to text.** ELF shares much with diffusion. It mixes noise into data, trains a network on the mixture, starts from noise, and improves the whole sequence over several steps. Its authors place it among the *continuous diffusion language models*. The mathematics is another one, called **Flow Matching**. The mixture is a straight line between noise and data, $`z_t=t\,x+(1-t)\,\epsilon`$. By default, the clean vectors for training come from a separate language network that was trained before. From the predicted clean vectors ELF calculates a *velocity*, the direction and speed along this line, and follows it. This can be done without fresh noise on the way, although the paper also uses a variant that adds some. Time runs the other way: in ELF, $`t=0`$ is noise and $`t=1`$ is data. Only at the end are the vectors turned into words.

**Drifting: one step, no way back.** The Drifting model also turns random noise into an image, with a network of the DiT type. It does not walk back through noise levels. The repeated work lies in the training: the generated images are compared with real ones, and each is pulled towards nearby real images and pushed away from nearby generated ones. The finished network makes an image in one call. In the models that work on latents, the restoring part of the autoencoder then runs as well. The authors present this as another way to train and not as a shortened diffusion model. In their ImageNet table for models that work on latents, the best Drifting model has the lowest FID of the listed one-step methods, 1.54. A listed method with many steps has 1.42. For ImageNet, the authors report that they could not make the method work without a further pretrained network that supplies features for the comparison.

| | DDPM | ELF | Drifting |
|---|---|---|---|
| Starts from random noise | yes | yes | yes |
| Learns from | real images mixed with noise | vectors of real texts mixed with noise | a comparison of its own images with real ones |
| Several steps to make a sample | yes | yes; after distillation fewer, down to one with poorer results | no, one |

*The choice of these three questions is this page's reading.*

## Beyond images

The recipe needs data that can be written as numbers, so that noise can be added to them *(this page's reading)*. Sora applies it to video. Its report says that "Model and implementation details are not included in this report." ELF applies a related recipe to text, through vectors that stand for the tokens. AlphaFold 3 applies it to the positions of atoms: its diffusion part starts from a cloud of noisy positions and arrives at a proposed structure for a group of molecules that the user names. It is trained to recover the positions.

## Common confusions

- **"Diffusion" names the way down.** The word describes the spreading of noise. New data come from the reverse process.
- **The predicted noise is the whole noise.** In DDPM the network predicts all the noise that separates the noisy image from the clean one, not only the dose of the last step. The sampler then removes only a part of it in each step.
- **The noise is not learned, and the amounts are not learned in DDPM.** Only the way back is trained.
- **The simplified goal is not the exact likelihood bound.** DDPM is built on a *bound*: a value that can be calculated and that the likelihood cannot fall below *(general background)*. The model with the best images was trained on the simplified goal. Training on the full bound gave better values for the likelihood, but poorer images.
- **The same letter can mean different things.** In DDPM, $`\epsilon`$ is the noise. In NCSN, it is a setting for the size of the moves.
- **A new network is not a new diffusion process.** DiT replaces the network and keeps the forward process of DDPM.
- **A convincing sample is not a fact** *(this page's reading)*. The model draws something that resembles its training data. Sora's authors report that it does not model many basic physical interactions accurately, such as glass shattering. The ELF page notes that its scores are no guarantee of a factually correct text.

## Connections

- [src-alphafold3-2024](../sources/src-alphafold3-2024.md) (grounded-in) AlphaFold 3: The paper is the source for diffusion applied to molecules: the model is trained to turn noisy atom positions into the true ones. In use it starts from random noise and removes it repeatedly until a structure results.
- [src-ddpm-2020](../sources/src-ddpm-2020.md) (grounded-in) DDPM: The paper describes a fixed process that gradually adds noise to data. A model learns to reverse the process step by step and can generate high-quality samples.
- [src-dit-2023](../sources/src-dit-2023.md) (grounded-in) DiT: The paper is the source for exchanging the network inside a diffusion model: a transformer takes the place of the usual U-Net. It also explains guidance, which pushes the images more strongly towards the requested class.
- [src-drifting-2026](../sources/src-drifting-2026.md) (grounded-in) Generative modeling via drifting: The paper compares repeated denoising during generation with a method that learns a changing mapping during training. Once trained, the generator produces a sample in a single step.
- [src-elf-2026](../sources/src-elf-2026.md) (grounded-in) ELF: ELF uses diffusion to generate text in a space where pieces of text are represented by numbers. It follows a continuous path from noise and converts the result back to text only at the end.
- [src-ncsn-2019](../sources/src-ncsn-2019.md) (grounded-in) NCSN: The paper is the source for the score view: a network learns in which direction data become more probable, at several levels of noise. A random starting point is then moved that way while the noise is lowered.
- [src-sora-2024](../sources/src-sora-2024.md) (grounded-in) Sora: The report is the source for diffusion applied to video: the video is compressed and cut into small pieces, noise is mixed in, and the model is trained to predict the clean pieces.
- [src-stable-diffusion-2022](../sources/src-stable-diffusion-2022.md) (grounded-in) Latent diffusion (Stable Diffusion): The paper runs diffusion on a compact representation of an image, which saves computation. Text can guide the result through cross-attention.
- [cross-attention](cross-attention.md) (related) Cross-attention: Some latent diffusion models use cross-attention to bring information from a text prompt into the image representation as the model removes noise.
- [gan-vs-vae-vs-diffusion](../comparisons/gan-vs-vae-vs-diffusion.md) (related) GAN, VAE and diffusion: The comparison sets diffusion beside adversarial networks and variational autoencoders to show how different kinds of models learn to generate images.

## Open questions (declared gaps)

- **How do faster samplers such as DDIM work?** The cited pages name DDIM but do not explain it.
- **How many steps are enough, and which target is best?** The pages give the choices of single papers, for different data and different networks.
- **How often does a diffusion model repeat training images?** The DDPM, NCSN, latent diffusion and Drifting pages describe searches for the nearest training images, shown as example pictures. They give no rate.
- **How does diffusion behave on patient data?** None of the eight cited pages reports a test on patient records or medical images.
