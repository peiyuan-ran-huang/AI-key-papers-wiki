---
title: "GAN, VAE and diffusion: three families of generative image models"
type: comparison
tags: [GAN, VAE, diffusion, generative, image-generation, likelihood, score-matching, CV]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [goodfellow2014gan, kingma2013vae, ho2020ddpm, song2019ncsn, karras2019stylegan, rombach2022ldm, peebles2023dit]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
compares: [src-gan-2014, src-vae-2013, src-ddpm-2020, src-ncsn-2019, src-stylegan-2019, src-stable-diffusion-2022, src-dit-2023]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# GAN, VAE and diffusion: three families of generative image models

> **Status: `cross-verified`.** A `comparison` page synthesised from the vault's `cross-verified` source pages (the seven it `compares:`); it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is *inherited* rather than freshly run (`cross_model_verified_by: provenance-chain`, carried from the seven cited pages; no independent-model pass is made on this page itself). Facts and numbers come from those pages. A sentence marked *this page's reading* is a grouping or comparison made here, not a statement of any paper. A sentence marked *general background* is standard knowledge that the cited pages use without defining it.

## In short

A generative image model learns from a collection of images and then makes new ones. The three families here differ in what the network is trained to do (*this page's reading*):

- **GAN** (generative adversarial network). One network makes images from random noise. A second network tries to tell them from real ones. The first learns by trying to fool the second.
- **VAE** (variational autoencoder). One network turns an image into a short code, and another turns a code back into an image. A penalty keeps the codes close to a simple known distribution, so that new codes can be drawn from it.
- **Diffusion.** Noise is added to real images in many small steps. A network learns to undo the noise. A new image is made by starting from pure noise and removing it step by step.

The families also differ in what can be said about *likelihood*: how probable the real data are under the model (*general background*). A GAN has no explicit likelihood. A VAE is trained on a bound on it, and the diffusion model DDPM on a simplified form of such a bound.

The papers report different measures on different data sets, so this page does not rank the families. The border between them is not sharp either: the later latent diffusion model uses an *autoencoder*, a pair of networks that compresses an image and restores it, and trains it partly like a GAN.

**Border with a neighbouring page.** [two-stage-text-to-image-generation](two-stage-text-to-image-generation.md) compares two systems that make images from a text caption. This page is about the three ways of learning to generate, without the text part.

## 🎓 For the newcomer

- **Intuition.** Imagine three ways to learn to forge a painting. In the first, an inspector judges each attempt, and the forger improves until the inspector can no longer tell. In the second, the forger learns to describe any painting in a few numbers and to repaint it from them, and then makes up new numbers. In the third, the forger practises removing dirt from ever dirtier copies, and in the end "cleans" a canvas that holds nothing but dirt. (A picture to help the memory, not a description of the mathematics. The GAN paper itself uses counterfeiters and police.)
- **Words used below.** *Noise* here means random numbers. A *latent code* is a small set of numbers that stands for an image. *Sampling* means making a new image with the trained model. The *prior* is the simple distribution from which the starting numbers are drawn, often a normal distribution.
- **Two scores for generated images.** The *Inception score* is better when it is higher. It asks whether a trained image network recognises clear objects in the images, and many different ones. The *FID* (Fréchet Inception Distance) is better when it is lower. It compares a set of generated images with a set of real images, using features from such a network. Both describe a whole set and not one image (*general background*).
- **Three analogies from epidemiology (analogies, not identities).** They come from the source pages.
  - *GAN.* The inspector network is like a classifier in a case-control study that separates real from generated images. At the ideal end of training it does no better than a coin flip, like a test with an AUC of 0.5. The GAN's criterion is not an ROC analysis, however.
  - *VAE.* The penalty on the codes is like shrinkage in a penalized regression. It pulls each code towards the prior.
  - *Diffusion.* Adding noise is like a measurement-error model with a known error variance at each step, and the network learns to reverse the error. The training goal is not a measurement-error likelihood, however.
- **Why it matters.** The family decides which questions a paper can answer. If a model has no explicit likelihood, its authors must judge it in another way, for example by looking at samples or by a score such as FID (*this page's reading*).

## The seven papers at a glance

The grouping into families is this page's. NCSN and DDPM are different models, but the DDPM paper connects their training goals, so they stand side by side.

| Paper | Family | What the network learns | How a new image is made |
|---|---|---|---|
| [GAN (2014)](../sources/src-gan-2014.md) | GAN | A generator tries to fool a discriminator, which gives the probability that an image is real | Random noise goes through the generator |
| [StyleGAN (2019)](../sources/src-stylegan-2019.md) | GAN | The same kind of game. Only the generator is redesigned | The random code is turned into settings ("styles") that steer every layer. The image grows from a fixed learned start, and extra noise is added at each layer |
| [VAE (2013)](../sources/src-vae-2013.md) | VAE | An encoder and a decoder, trained together on a lower bound of the likelihood | A code is drawn from the prior and decoded |
| [NCSN (2019)](../sources/src-ncsn-2019.md) | Score-based, close to diffusion | The *score*: the direction in image space in which the log density of noisy images rises, at several noise levels | Many small moves along the score, each with some random noise, from the highest noise level to the lowest |
| [DDPM (2020)](../sources/src-ddpm-2020.md) | Diffusion | The noise that was mixed into an image | 1,000 denoising steps, starting from pure noise |
| [LDM (2022)](../sources/src-stable-diffusion-2022.md) | Diffusion, with an autoencoder | The same goal as DDPM, but on compressed images | Denoising in the compressed space, then one pass through a decoder |
| [DiT (2023)](../sources/src-dit-2023.md) | Diffusion, with an autoencoder | Noise prediction as in DDPM, and also the variance of each step, with a transformer as the network | As for LDM, with 250 steps in its evaluation |

LDM stands for latent diffusion model. The design was later released, trained on a larger data set and with another text encoder, as Stable Diffusion.

## What each family learns

**GAN: a game between two networks.** The discriminator is trained to label real and generated images correctly. The generator is trained against it. In theory, with unlimited capacity, the best outcome is reached exactly when the generated distribution equals the real one. The paper says that this is no guarantee for the networks that are trained in practice. StyleGAN keeps this game and changes the generator: "We do not modify the discriminator or the loss function in any way, and our work is thus orthogonal to the ongoing discussion about GAN loss functions, regularization, and hyperparameters."

**VAE: a bound that can be optimised.** The likelihood of an image would need an average over all codes that could have produced it, and this cannot be computed in the cases the paper is aimed at. The VAE therefore maximises a *lower bound*, a quantity that is never larger than the log-likelihood. The bound has two parts: how well the image is rebuilt from its code, and the penalty that keeps the codes near the prior. The encoder and the decoder are learned together. The paper's technical step is to write the random code as a fixed calculation plus outside noise, so that ordinary gradient methods can train the encoder.

**Diffusion: a fixed way down and a learned way back.** In DDPM the noising process is fixed in advance and has nothing to learn. Only the way back is learned. Like the VAE, DDPM is a latent-variable model (one that explains an image by hidden variables) trained with a variational bound. The paper itself stresses the difference: its noising process, which stands where the VAE has its encoder, has no parameters. The authors found that a simplified version of the bound gave better images. It asks the network for the noise in the image and drops the weights of the single terms.

**Score-based models: a neighbour of diffusion.** NCSN learns how the log density of noisy images changes with each pixel. This slope is called the *score*. In statistical inference the same word means the slope with respect to the parameters of a model. Its loss needs no discriminator. The authors say that "our training and sampling methods are decoupled from each other". The DDPM paper shows that a certain weighted form of this kind of training is the same as training a sampler that resembles the one NCSN uses. The two remain different models. NCSN makes repeated moves at each noise level, while DDPM learns one step back for each step of the noising process.

## How they sample, and what it costs

- **GAN:** one pass through the generator. The discriminator is not needed to make images.
- **VAE:** one draw from the prior, then the decoder.
- **NCSN:** ten noise levels with 100 updates each in its image experiments.
- **DDPM:** 1,000 steps in all experiments, one after the other.
- **LDM:** between 10 and 500 steps with a faster sampler, across the paper's experiments. The steps run on a compressed image and are therefore cheaper. The authors still call sampling "still slower than that of GANs".
- **DiT:** 250 steps in its evaluation. The paper reports that more computation at sampling time cannot make up for too little computation in the network itself.

## What each can say about likelihood

| Model | Position | What the paper reports |
|---|---|---|
| GAN | No explicit form of the distribution | A substitute: a density is fitted to generated samples, and the log-likelihood of the test data is computed under it (a *Parzen window* estimate). The authors warn that the method "has somewhat high variance and does not perform well in high dimensional spaces but it is the best method available to our knowledge" |
| VAE | A lower bound on the log-likelihood | The bound itself, and an estimated likelihood for small models with three latent variables |
| DDPM | A variational bound | At most 3.75 bits per dimension on CIFAR-10 test images for the model with the best images. The unit is the average code length for one colour value of one pixel, and lower is better (*general background*). "Despite their sample quality, our models do not have competitive log likelihoods compared to other likelihood-based models" |
| NCSN | The network gives the score directly. No model of the density is trained first | Inception score and FID only (see below) |

StyleGAN, LDM and DiT are not in this table, because their pages give no likelihood value.

The DDPM authors add that their likelihoods are better than those reported for two other types of model, energy-based models and score matching, with a method called annealed importance sampling.

Good images and a good likelihood are not the same thing (*this page's reading*). For DDPM, training on the full bound gave the better code length, which is a measure of likelihood, and training on the simplified goal gave the better images.

## What the papers report as results

Each row is a comparison printed in one paper. The rows differ in data set, image size and conditions, so they must not be read against each other. Inside a row, the values of rival models can also come from earlier reports, as in DDPM's LSUN table, and not from new runs under equal conditions. The first two rows are likelihood-type measures and not measures of image quality.

| Paper | Data and measure | Result reported in that paper |
|---|---|---|
| GAN | MNIST digits and the Toronto Face Database, Parzen window log-likelihood ± standard error (higher is better) | 225 ± 2 on digits, the highest of four models. 2057 ± 26 on faces, second to 2110 ± 50. Of the sample pictures the authors make "no claim that these samples are better than samples generated by existing methods", and believe them to be "at least competitive with the better generative models in the literature" |
| VAE | MNIST digits and Frey Face, lower bound | Learned faster and reached a better solution than the older wake-sleep algorithm in all experiments. The results are curves, not one headline score |
| StyleGAN | FFHQ faces at 1024×1024, FID | 4.40 for the best version, against 5.25 for the tuned traditional generator |
| NCSN | CIFAR-10, unconditional | Inception score 8.87 ± .12, the highest of the unconditional models shown. FID 25.32, while two other unconditional models had lower values (18.9 and 21.7) |
| DDPM | CIFAR-10, unconditional | FID against the training set 3.17, against 3.26 for StyleGAN2 + ADA, the GAN with the lowest value among the unconditional models in the table. On the Inception score the order is reversed: 9.46 ± 0.11 for DDPM and 9.74 ± 0.05 for StyleGAN2 + ADA |
| DDPM | LSUN photographs at 256×256, FID | StyleGAN had the lower FID in all three categories. For bedrooms it had 2.65, against 4.90 for DDPM's larger model |
| LDM | Faces at 256×256, FID | 5.11 on CelebA-HQ, a new best value at the time. On FFHQ 4.98, where StyleGAN had 4.16 and ProjectedGAN 3.08 |
| DiT | ImageNet, images of a requested class, with guidance, FID | At 256×256: 2.27, against 2.30 for StyleGAN-XL. At 512×512: 3.04, against 2.41 for StyleGAN-XL |

StyleGAN2 + ADA, ProjectedGAN and StyleGAN-XL are GANs of other papers. *Unconditional* means that the model is not told what to draw. *Guidance* is a setting used at sampling time that pushes the image towards the requested class. Without it, DiT's FID at 256×256 was 9.62.

**How to read the table** (*this page's reading*):

- Which family has the lower FID depends on the data set and the image size, even inside one paper. DDPM has a lower FID than the unconditional GANs in its CIFAR-10 table and a higher one than StyleGAN on LSUN. DiT has a lower FID than StyleGAN-XL at one image size and a higher one at the other.
- The order can also depend on the measure, as DDPM's CIFAR-10 row shows.
- The same name does not always carry the same number. StyleGAN has an FID of 4.40 on FFHQ at 1024×1024 in its own paper and 4.16 on FFHQ in the LDM paper's table for 256×256 images.
- One score does not cover everything. The LDM paper credits its likelihood-based training for better *precision* and *recall* than GANs in its unconditional comparisons. Precision asks whether the generated images look real, and recall asks whether the variety of the real images is covered (*general background*).

## Weaknesses and limits named on the cited pages

- **GAN.** There is no explicit representation of the distribution. The two networks must be kept in step. If the generator is trained too much without the discriminator, it can map too many noise values to the same image and lose variety. The paper calls this "the Helvetica scenario", and it is now called *mode collapse*.
- **StyleGAN.** During training, FID kept improving while the latent space became more entangled, which means that single features of the image became harder to separate.
- **VAE.** The paper estimates the likelihood itself for models with three latent variables, a small code, for which its estimator works well. A general remark on the cited VAE page, not a measurement in the 2013 paper, is that VAE samples are often blurrier, while GAN samples are sharper but GAN training is less stable.
- **NCSN.** Sampling with a finite number of steps is approximate. The authors leave out the correction for this error and assume that it is negligible when the step size is small and the number of steps is large.
- **DDPM.** The likelihoods are not competitive with those of other likelihood-based models. For the model with the best images, more than half of the lossless code length, the number of bits needed to store an image exactly, describes details that cannot be seen.
- **LDM.** Sampling is slower than with a GAN. The autoencoder can become a bottleneck where fine accuracy in single pixels is needed, and the authors say that the use of such models "can be questionable when high precision is required".

## Where the families meet

- **LDM uses ideas of all three** (*this page's reading*). An autoencoder first compresses the image. One of its two variants carries a slight penalty towards a normal distribution, "similar to a VAE". The autoencoder is also trained with a discriminator, as in a GAN. It works on patches of the image and helps to avoid blurred reconstructions. A diffusion model then does the generating.
- **The autoencoder in LDM is not a generator.** A VAE makes images by drawing codes from its prior. In LDM the autoencoder only compresses and restores.
- **DiT changes the network, not the family.** It takes over the pretrained autoencoder from Stable Diffusion and replaces the usual [U-Net](../sources/src-u-net-2015.md) by a [transformer](../sources/src-transformer-2017.md). In the authors' words, "the U-Net inductive bias is not crucial to the performance of diffusion models". An *inductive bias* is an assumption about images that is built into the design of a network.
- **An open point.** The LDM authors write that how far their mixture of adversarial and likelihood-based training misrepresents the data is an important research question.

## Common confusions

- **"Generative model" does not mean GAN.** All three families are generative.
- **The noise in a GAN and the noise in diffusion do different jobs.** In the 2014 GAN, one draw of noise is the input that becomes the image. In diffusion, noise is also what the network learns to remove (*this page's reading*).
- **A bound is not the likelihood.** A VAE's lower bound and DDPM's bound limit the likelihood from one side. A GAN's Parzen window value is a different thing again: an estimate made from samples.
- **Diffusion runs in two directions.** The word names the noising. Images are made by the reverse process.
- **StyleGAN and StyleGAN-XL are different models.** DiT is compared with StyleGAN-XL, a later, scaled-up model, and not with the 2019 StyleGAN.
- **LDM and Stable Diffusion are not the same.** The paper describes the design. Stable Diffusion is the later release.

## What these pages do not answer

- No cited page reports a test in which a GAN, a VAE and a diffusion model were trained on the same data under the same conditions and scored in the same way.
- The seven papers are about natural images, faces and digits. They do not show how the families compare on medical images.
- They do not settle whether FID agrees with what a human observer, or a clinical use, would need.
- How much of a result comes from the family and how much from the size of the network or the training time is not separated here.

## Connections

- [src-ddpm-2020](../sources/src-ddpm-2020.md) (grounded-in) DDPM: The paper describes training a model to reverse noise added in stages. It reports high-quality images, although competing models assigned higher probabilities to the test images.
- [src-dit-2023](../sources/src-dit-2023.md) (grounded-in) DiT: The paper is the source for the point that the network inside a diffusion model can be exchanged: a transformer takes the place of the usual U-Net, and the U-Net's built-in assumptions turn out not to be crucial.
- [src-gan-2014](../sources/src-gan-2014.md) (grounded-in) GAN: The paper is the source for the first family: one network makes images, a second judges whether an image is real or made, and the first is trained to make the second err.
- [src-ncsn-2019](../sources/src-ncsn-2019.md) (grounded-in) NCSN: The paper is the source for a close neighbour of diffusion: a network learns in which direction data become more probable, at several levels of noise. Random starting points are then moved that way while the noise is lowered.
- [src-stable-diffusion-2022](../sources/src-stable-diffusion-2022.md) (grounded-in) Latent diffusion (Stable Diffusion): The paper is the source for diffusion on compressed images, which lowers the cost of computation. It also states a limit: because the steps run one after another, making an image is still slower than with a GAN.
- [src-stylegan-2019](../sources/src-stylegan-2019.md) (grounded-in) StyleGAN: StyleGAN redesigns the image generator and keeps the judging network and training objective. An internal code sets the style at each layer that applies image filters.
- [src-vae-2013](../sources/src-vae-2013.md) (grounded-in) VAE: The encoder estimates which codes could represent an item, and the decoder estimates which items could come from a code. Training encourages the encoder's distribution of possible codes to stay close to one chosen beforehand.
- [diffusion-process](../concepts/diffusion-process.md) (treats) Diffusion process: Diffusion is one of the three families: a network learns to remove noise step by step and so turns pure noise into a new image. The comparison sets it beside GANs and VAEs, which learn in other ways.
- [src-transformer-2017](../sources/src-transformer-2017.md) (related) Transformer: The paper describes the Transformer and tests it on translation. DiT uses this kind of network to remove noise in a diffusion model.
- [src-u-net-2015](../sources/src-u-net-2015.md) (related) U-Net: U-Net compresses and then expands image information to locate structures. Diffusion models have used this kind of network to remove noise.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: VAEs can map images to points in a space of numerical codes. Both VAEs and GANs can also generate images from points in such a space.
- [two-stage-text-to-image-generation](two-stage-text-to-image-generation.md) (related) Two-stage text-to-image generation: Both comparisons are about making new images. One sets three ways of learning to generate side by side; the other sets two systems side by side, DALL-E and latent diffusion, that draw an image from a written caption.
