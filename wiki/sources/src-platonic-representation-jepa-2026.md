---
title: "Proving and Improving the Platonic Representation Hypothesis with JEPAs"
type: source
tags: [SSL, JEPA, ViT, multimodal, alignment, representation-learning]
created: 2026-11-25
last_updated: 2026-12-27
status: cross-verified
sources: [balestriero2026platonic]
citation_key: balestriero2026platonic
arxiv_id: "2610.39302"
url: "https://arxiv.org/abs/2610.39302v1"
year: 2026
venue: "arXiv preprint"
category: vit-ssl
architecture_family: transformer
paradigm: self-supervised
task: cross-modal-representation-alignment
key_innovation: "Derives sufficient conditions for separately trained JEPAs to agree up to an orthogonal map and tests how the choice of positive views changes cross-modal alignment."
lineage: [haochen2021spectral, lecun2022path, wang2022chaos, huh2024platonic, balestriero2025lejepa]
audit_scope: facts-and-teaching
audited_on: 2026-12-11
audited_by: paper-audit-v0.25.0; claude-opus-5-5 (Claude Code orchestrator)
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-11
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Proving and Improving the Platonic Representation Hypothesis with JEPAs (2026)

## TL;DR

Randall Balestriero and Yann LeCun show that, at population optima in an idealized finite world, separately trained joint-embedding predictive architectures (JEPAs) can recover the same representation up to an orthogonal change of coordinates. The sufficient condition is that their positive pairs induce the same distribution over world states and that the common objective has a unique solution up to that change of coordinates. Text experiments with LeJEPA find that pairing different descriptions of one image improves alignment with independently trained vision encoders.

## 🎓 For the newcomer

- **Intuition.** Imagine describing a dog on a beach from two independent accounts. The wording changes while the scene remains. Training on such pairs encourages the encoder to retain features the accounts share. Two masked copies of one account can still share its writer's choice of words. Which pairs the model learns to bring together can therefore change what it represents.
- **Prerequisites.** [Embedding spaces](../concepts/embedding-space.md) represent observations as vectors. [Self-supervised learning](../concepts/self-supervised-learning.md) supplies a training signal through the data. [Data augmentation](../concepts/data-augmentation.md) makes transformed observations, and [contrastive learning](../concepts/contrastive-learning.md) provides another example of a learning objective built around positive pairs.
- **Analogy.** In a measurement study, two assessors independently rating the same patient can help distinguish agreement about the patient from one assessor's recording habits. Two recodings of the same assessor's form can preserve those habits. This analogy illustrates the pair construction. It assumes nothing about measurement error in actual clinical data.
- **Why it mattered.** The paper turns a question about scale into a question about training design. It gives a testable prediction about which views should improve alignment and demonstrates how independently trained encoders can be composed with a fitted map.

## Background

The Platonic Representation Hypothesis (PRH) asks whether models trained on different modalities converge to similar representations of the same world. Huh et al. observed that the representations of vision and language models become increasingly similar as models scale, and hypothesized that they converge to a shared statistical model of reality (this paper, §§1 and 6, ref. [22]). Balestriero and LeCun study which training conditions make agreement provable. Their experiments use LeJEPA and separately train or freeze vision and text encoders. The admitted source is the [version-pinned arXiv preprint](https://arxiv.org/abs/2610.39302v1), dated 29 October 2026, including Appendices A–C.

## Method

### Matching positive-pair distributions

Let $`z\in\mathcal{Z}`$ be a state in a finite world with $`p(z)>0`$. Modality $`m`$ observes $`x=g_m(z)`$, with $`g_m`$ injective. Its pairs are drawn from a symmetric law $`\pi_m`$ with both marginals $`p`$. The population objective compares embeddings directly through the identity predictor (§2.1, Eq. 1):

```math
\mathcal{L}_m(f)=\mathbb{E}_{(z,z')\sim\pi_m}\ell(f(g_m(z)),f(g_m(z')))+\Omega(f).
```

Both terms are orthogonally invariant. The anti-collapse term $`\Omega`$ depends on the distribution of the embeddings. By Lemma 1, the injective rendering rewrites the objective as $`\mathcal{L}_{\pi_m}(f\circ g_m)`$ on states. If all $`\pi_m`$ coincide and the common objective has one orbit of minimizers, Theorem 1 gives $`f_m^\star\circ g_m=Q_m h^\star`$ for a single world embedding $`h^\star`$ and $`Q_m\in O(k)`$ for each modality. The map from modality $`m'`$ to $`m`$ is $`Q_mQ_{m'}^\top`$ (Eq. 2). Here the authors' term *rotation* includes orthogonal matrices with determinant $`-1`$.

For squared distance with centered, whitened embeddings, Proposition 1 solves the common problem spectrally. With $`\Pi_{zz'}=\pi(z,z')`$, $`D=\mathop{\mathrm{diag}}\nolimits(p)`$ and $`K_\pi=D^{-1/2}\Pi D^{-1/2}`$, the embedding uses the first $`k`$ eigenvectors after the constant direction, divided coordinatewise by $`\sqrt{p(z)}`$. The gap $`\mu_k>\mu_{k+1}`$ fixes the top subspace, leaving its orthonormal basis free to rotate. Appendix A.2 derives this by maximizing a sum of Rayleigh quotients to minimize the loss. Theorem 2 bounds the best-rotation root-mean-square error when the two pair laws differ but share $`p`$. The upper bound increases with $`\|K_{\pi_1}-K_{\pi_2}\|`$ and decreases with the eigengap of the reference kernel $`K_{\pi_2}`$ (§2.2, Eq. 3, Appendix A.3).

### What the views preserve

Good views draw observations with independent modality-specific nuisances from states linked by the world kernel. A simple example is two captions of the same image. Bad views are corruptions of one observation and can retain shared nuisance, such as one caption's wording. For a centered, whitened encoder let $`C_f=\mathop{\mathrm{Cov}}\nolimits(\mathbb{E}[f(x)\mid z])`$ and $`\rho(f)=\mathop{\mathrm{tr}}\nolimits(C_f^{1/2})/k`$. Under conditional independence of the modalities' nuisances, Theorem 3 gives a lower bound on the **mean squared** residual after the best rotation of $`2k(1-\min_m\rho(f_m))`$ (§2.3, Eq. 4). Under the spectral gap in Proposition 3, independent good views remove nuisance directions from the optimum. For separable, stationary bad-view corruptions with a gap at the selected dimension, at least one nuisance direction enters the spectral solution exactly when the largest retained nuisance eigenvalue $`\beta_1`$ exceeds the $`k`$-th retained state eigenvalue $`\alpha_k`$.

Theorem 4 treats a symmetric law of positive pairs $`W_m`$ on observations. It compares the observation-level spectral solution with that of the induced state kernel $`\pi_{W_m}`$. Its approximation requires the $`k`$-th state eigenvalue to exceed both the next state eigenvalue and the leading nuisance eigenvalue. State–nuisance coupling controls the residual, and the two modalities' residuals add to the state-kernel mismatch bound (Appendix A.4). The experiments use SIGReg, which targets an isotropic Gaussian in expectation over projection directions. Uniqueness for the full-distribution constraint remains an assumption. The practical experiments test the theorem’s predictions in approximate settings and fall outside its exact assumptions. The results concern finite worlds, population optima and the identity predictor. Lossy observations and learned action-conditioned predictors are open extensions (§§2.1, 6 and 7).

### Next-token prediction and evaluation

Proposition 4 writes the linear-head next-token loss as $`-\langle h(c),w_y\rangle+\log\sum_v\exp\langle h(c),w_v\rangle`$ (Eq. 6). The context encoder $`h`$ and the token table $`w`$ supply the two embeddings. The log-partition acts as the anti-collapse term in this generalized objective. It depends on the token table but not on the target token $`y`$. With full-support conditionals and enough dimension, the factorization is invariant under invertible linear changes of basis and the corresponding inverse-transpose transformation of the token table. The argument that prefix–continuation pairs retain document style is a hypothesis tested empirically here. The spectral nuisance result in Proposition 3 assumes a single encoder and does not give that conclusion for next-token prediction (§2.4, Appendix A.5).

The Flickr30k setup trains a ViT-S/16 on crops and BERT-based text encoders on caption views, masked spans or causal next-token prediction. The text JEPAs compare every view with the mean of two global views and apply SIGReg. The caption-view and masked-span branches both trim and mask text, with view origins assigned across captions of an image or within one caption, respectively (§3, Appendix B). Mutual 10-NN measures the overlap of nearest-neighbor sets without fitting a map. Retrieval uses R@1 and R@5 after fitting a map on separate pairs. WIT-1024 is the evaluation benchmark of Huh et al. (ref. [22]): 1,024 Wikipedia images paired with their captions, on which none of the paper's models is trained (§4.1). "WIT" in the tables and results below means this benchmark. The WIT-1024 benchmark in Appendix B clips and normalizes features and reports the maximum score over layer pairs. Appendix C also measures unbiased linear CKA.

## Results

**Flickr30k with a separately trained image JEPA.** Table 1 reports final backbone features on 1,000 test pairs. Uncertainties are half-ranges across three seeds. The retrieval map is fitted on validation pairs.

| Text objective | Mutual 10-NN | R@1 | R@5 |
| --- | ---: | ---: | ---: |
| Good-view JEPA | .062±.003 | .044±.002 | .133±.004 |
| Bad-view JEPA | .047±.001 | .027±.002 | .095±.003 |
| Next-token | .042±.001 | .021±.002 | .077±.005 |
| Next-token, caption pairs | .043±.001 | .023±.003 | .083±.008 |

The matched-caption next-token control shows that having information about the grouping alone gave a much smaller gain than using the captions as JEPA positives. Appendix C, Table 6 estimates $`\rho`$ on the top 32 whitened directions as .804±.003, .655±.005 and .608±.001 for good views, bad views and next-token prediction, respectively. The corresponding measured mean squared errors against DINOv2 ViT-B are 33.5, 39.4 and 40.3. With frozen DINOv2 on Flickr, removing span trimming lowers R@1 from .246 to .185 (Table 8). Some configurations collapse, and the reported means in that ablation exclude collapsed seeds. On MSR-VTT, training image and text JEPAs with good views gives mutual 10-NN .067 versus .059 with good text views only, .043 with good image views only and .039 with neither. The image effect reverses on R@5 (Table 13).

**Web-text scaling.** With the same 109M text encoder and the same corpus family, the good-view run reaches WIT mutual 10-NN .109 after 21.6M samples. The next-token run reaches .111 after 900M samples. The paper reports 42 times fewer samples and 14 times fewer tokens for this comparison. The two checkpoints use different quantities of unique images, learning rates and batch sizes, and the paper scored no earlier checkpoint of that next-token run (§4.2, Fig. 1).

| Text encoder | WIT, DINOv2-B mutual 10-NN | WIT, DINOv2-B CKA | WIT, CLIP-H mutual 10-NN | COCO, DINOv2-B mutual 10-NN |
| --- | ---: | ---: | ---: | ---: |
| Good-view JEPA, 109M | .184 | .507 | .230 | .161 |
| Next-token, 109M | .111 | — | .146 | — |
| Bad-view JEPA, 109M | .088 | — | .116 | — |
| Qwen2.5-72B | .154 | .418 | .210 | .108 |
| Llama-3-70B | .151 | .380 | .206 | .113 |
| CLIP B/32 text | .124 | .339 | .159 | .132 |
| all-mpnet-base-v2 | .118 | .390 | .159 | .156 |

These are Table 3 values from models trained on 900M samples from the texts of 940M images for the three 109M rows. Dashes indicate unmeasured outcomes. The bad-view result is from one seed. The .184 mean is for three seeds following the selected effective SIGReg weight. An additional good-view run at twice the effective weight scored .121, and averaging all four gives .168 (§4.3, Appendix C and Table 14). The authors selected the weight after observing WIT scores. Recap-DataComp includes two image-captioner recaptions per image, and therefore carries information from prior image–text training. When good views use an alt-text and a text-only paraphrase, WIT mutual 10-NN is .060 versus .055 for bad views of the alt-text, and .107 for the alt-text with two recaptions on the same image set (Table 7). Appendix C identifies at least 43 of 1,024 WIT captions among the training alt-texts and reports changes of at most .002 among nine checked models when those pairs are removed. Hyperparameters were tuned only for the good-view JEPA. The bad-view JEPA and next-token baselines use the same recipe and were not tuned (§§3.2 and 7). The large-model comparisons are specific to the alignment and retrieval metrics used.

**Predicting alignment.** Equation 7 models Flickr R@1 as $`a+d\log M+b\log(1+q^\alpha M^\beta N^\gamma/c)`$, with $`M`$ samples seen, $`N`$ unique images behind the texts and $`q`$ the probability of a good-view item. A fit over 45 grid cells predicts the 85 new runs with RMSE .0093, compared with .0096 for the difference between two seed runs estimated from repeated cells. On extrapolation to 320M samples, the model predicts .455 at $`q=1`$ while the observed R@1 is .418. The recipe-specific fit has poorly identified exponents and lacks a term for repeated data (§4.4, Appendix C).

**Captioning and zero-pair fitting.** A decoder is trained on frozen text embeddings with noise matched to the residual of the fit. For captioning, one rectangular map with orthonormal rows connects frozen image embeddings to that text space. With the map fitted on 30k Flickr pairs, frozen DINOv2 ViT-g and DINOv3 ViT-L, a Qwen2.5-1.5B decoder fine-tuned on text and consensus decoding, COCO CIDEr is .838 (Table 10). In the separate zero-pair experiment, the authors use the method of Schnaus et al. (ref. [54]) to match the geometry of disjoint COCO train2014 image and caption pools. They test on 40,504 val2014 pairs and on zero-shot classification (Table 4).

| Text encoder | FOSCTTM | CIFAR-10 top-1 (%) | CIFAR-100 top-5 (%) | ImageNet-100 top-5 (%) |
| --- | ---: | ---: | ---: | ---: |
| Good-view JEPA, 109M | .018 | 86.0 | 67.2 | 64.4 |
| Bad-view JEPA, 109M | .026 | 78.1 | 55.3 | 46.7 |
| Next-token, 109M | .287 | 25.5 | 19.9 | 20.3 |
| Qwen3-8B, rerun | .018 | 83.4 | 61.7 | 47.6 |
| CLIP B/32 text | .006 | 84.0 | 67.0 | 68.7 |

The methods are compared over different numbers of runs. The 109M good-view and next-token rows each summarize three training seeds crossed with five alignment seeds, and the other rows shown here each summarize five alignment runs. Lower FOSCTTM is better. The zero-pair fit leaves the provenance of the pretrained encoders and the grouping of training captions by image intact (Appendix C).

## Figures

[figure-extract-deferred] Raster export is deferred. The numbered figure descriptions below follow the printed captions.

Source for the descriptions: Randall Balestriero and Yann LeCun (2026), *Proving and Improving the Platonic Representation Hypothesis with JEPAs*, Figs. 1–15.

- **Figs. 1–4.** Fig. 1 sketches separate image and text learning from a common world and compares WIT alignment against samples seen. Fig. 2 plots spectral error after rotation against the theoretical bound. Fig. 3 depicts how four objectives link observations within and across scenes. Fig. 4 varies corruption reach and observations per world state in a synthetic world.
- **Figs. 5–8.** Fig. 5 tracks fit-free alignment and mapped retrieval during Flickr training. Fig. 6 relates cross-modal correlation along principal directions to text variance. Fig. 7 compares trimming and other training choices with frozen DINOv2. Fig. 8 varies views on both sides of the MSR-VTT experiment.
- **Figs. 9–11.** Fig. 9 compares web-text scales and vision encoders. Fig. 10 shows selected COCO captions from the demo configuration. Fig. 11 compares the fitted scaling law with predictions registered before training and the runs after training.
- **Figs. 12–15.** Fig. 12 compares synthetic text data with separated and overlapping classes. Fig. 13 varies decoder noise and number of fitted pairs. Fig. 14 visualizes image and text embeddings with t-SNE. Fig. 15 illustrates the retrieved captions and true-caption ranks for selected Flickr images.

## Key innovation

The paper makes the distribution of positive pairs explicit as the condition governing theoretical alignment. It connects differences in the induced state kernels to a spectral error bound and relates modality-specific nuisance to an irreducible residual. Its controlled comparisons change the text views or objective while holding the source texts and encoder scale fixed within the stated experiments.

## Lineage

**Grew out of**

- HaoChen 2021, Provable Guarantees for Self-Supervised Deep Learning with Spectral Contrastive Loss (`haochen2021spectral`; method; no page here). For: Platonic Representation Theorem and its theory of positive views. Kept: the analysis by a graph that joins samples whose augmentations overlap, and the spectral embedding of that graph as what a model learns. Changed: world states take the place of classes, and a consequence across modalities is added (Theorem 4). “In the augmentation-graph analyses of contrastive learning, such overlaps are what connect samples of one class \[19, 66\]” (PDF p. 5)
- LeCun 2022, A Path Towards Autonomous Machine Intelligence (`lecun2022path`; idea; no page here). For: Platonic Representation Theorem and its theory of positive views. Kept: the joint-embedding predictive architecture: predict the embedding of one view from that of another, with a term against collapse. Changed: the predictor is taken as the identity, and the class of models becomes the object of a theorem on several modalities. “For the self-supervised objectives used in practice, and in particular for Joint-Embedding Predictive Architectures (JEPAs) \[4, 30\], there is no proof” (PDF p. 2)
- Wang 2022, Chaos Is a Ladder: A New Theoretical Understanding of Contrastive Learning via Augmentation Overlap (`wang2022chaos`; method; no page here). For: Platonic Representation Theorem and its theory of positive views. Kept: the idea that overlapping augmented views connect the samples of one class. Changed: world states take the place of classes, and a consequence across modalities is added (Theorem 4). “In the augmentation-graph analyses of contrastive learning, such overlaps are what connect samples of one class \[19, 66\]” (PDF p. 5)
- Huh 2024, Position: The Platonic Representation Hypothesis (`huh2024platonic`; idea; no page here). For: Platonic Representation Theorem and its theory of positive views. Kept: the claim that models trained on different modalities come to represent one shared world in the same way. Changed: from an observed tendency with an idealised argument to a proved statement for JEPAs, with the condition on the positive pairs under which it holds. “The Platonic Representation Hypothesis (PRH) conjectures that they do as they scale, but without a proof it offers neither a guarantee nor a recipe. We turn the hypothesis into a theorem.” (PDF p. 1)
- Balestriero & LeCun 2025, LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics (`balestriero2025lejepa`; method; no page here). For: Good-view JEPAs (positives are two observations of one scene), among them the 109M-parameter text JEPA whose results the abstract gives. Kept: The learning objective of LeJEPA: two views of one thing are to get the same description, and a second term keeps the descriptions spread out. Changed: The two views are two observations of one scene, for example two captions of one image, instead of two altered copies of a single observation. “We strive for simplicity and thus adopt a unified recipe: image and text encoders are trained separately, each with the same LeJEPA objective \[4\] (invariance to the mean of two global views, plus SIGReg with λ = 0.02), projector, optimizer and schedule, using stable-pretraining.” (PDF p. 7)

**Line of research**

- Spectral view of self-supervised learning (a mathematical analysis of what a model learns without labels), which 'underlies Proposition 1': Balestriero & LeCun 2022, Belkin & Niyogi 2003, HaoChen 2021; HaoChen 2021 is also named apart from the other two, for the analysis of how overlapping views (altered copies of the samples) connect samples.
- Role of the model class in what augmentations connect, part of the background of Theorem 4: Cabannes 2023, Kiani 2022, Saunshi 2022.

## Connections

- [src-adam-2014](src-adam-2014.md) (uses) Adam: The study uses AdamW, a variant of Adam, to adjust model weights during training.
- [src-bert-2018](src-bert-2018.md) (uses) BERT: The study trains text encoders with BERT’s design from scratch, varying how it pairs texts for training. It also uses a causal version of that design that can only look back at earlier text.
- [src-clip-2021](src-clip-2021.md) (uses) CLIP: The study uses frozen CLIP image encoders to measure how closely text models agree with vision models. Its text JEPA also agrees more closely with DINOv2 than CLIP’s text encoder does.
- [src-dinov2-2023](src-dinov2-2023.md) (uses) DINOv2: The study mainly measures text encoders against frozen DINOv2 image representations. Its captioning experiments also use DINOv2 and DINOv3, connecting a frozen image encoder to a language model through a learned linear map.
- [src-ijepa-2023](src-ijepa-2023.md) (uses) I-JEPA: The study checks its ranking of text models against I-JEPA, an image encoder trained on blocks of the same image. I-JEPA aligns less closely with the text models than DINOv2 does.
- [src-llava-2023](src-llava-2023.md) (uses) LLaVA: For each Recap-DataComp image, the text JEPA learns from the original web description and two captions generated by LLaVA based on LLaMA-3-8B.
- [src-mae-2021](src-mae-2021.md) (uses) MAE: MAE, an image model trained by reconstructing pixels, is one of the frozen vision encoders used to check whether the ranking of the text models depends on the vision model. It does not.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: The paper trains a Transformer that writes captions: from text alone it learns to rebuild a caption out of the numerical summary that the paper's own text model made of it.
- [src-vit-2020](src-vit-2020.md) (uses) ViT: The study trains a Vision Transformer image encoder using different crops of the same image as views that the model learns to match.
- [src-llama-2023](src-llama-2023.md) (compares-with) LLaMA: The study compares its text JEPA with Llama 3 and reports that the much smaller JEPA performs better in that comparison.
- [src-sentence-bert-2019](src-sentence-bert-2019.md) (compares-with) Sentence-BERT: The study compares its text model with all-mpnet-base-v2, for which it cites Sentence-BERT. Its model scores higher on one test and equally well on the other.
- [contrastive-learning](../concepts/contrastive-learning.md) (contrasts-with) Contrastive learning: Spectral contrastive learning is one of the objectives that fit the study's theory. The study trains its encoders with another one, LeJEPA, which asks views to match the mean of two views and pushes the representations toward a bell-shaped distribution.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (applies) Self-supervised learning: The paper proves for an idealised setting that JEPAs, networks trained by self-supervision, learn the same representation up to a rotation when trained separately on images and on texts, provided that each learns from pairs of views of one scene, such as two photographs or two captions.

## Common confusions

- **What "JEPA" means here.** In this paper a JEPA is an encoder trained with Eq. 1: a prediction term that compares the two embeddings of a positive pair directly, through the identity predictor, plus an anti-collapse term. JEPAs used as world models, which predict one embedding from the other through a learned predictor that is often conditioned on an action, are outside the analysis (§2.1). Under this definition spectral contrastive learning and whitened MSE fit the form, and VICReg and Barlow Twins fit it in a whitened hard-constraint limit (Appendix A.1). DINOv2, whose positives are crops of one photograph, counts as a bad-view JEPA (§2.3). The vault's [src-ijepa-2023](src-ijepa-2023.md) page follows I-JEPA's usage, in which a joint-embedding predictive architecture predicts the embedding of a target from a context, and joint-embedding architectures that align transformed views form a separate family.
- **Matching neighbors and fitting a map.** Mutual 10-NN compares geometry without fitting. Image-to-caption retrieval measures ranks after fitting a map in the paired retrieval experiments. Both are different from proving exact agreement at a population optimum.
- **Equal-dimensional rotation and the captioner map.** Proposition 2 identifies a square orthogonal map from $`k`$ paired states whose embeddings span $`\mathbb{R}^k`$. The applications can have different dimensions, and then fit a rectangular map with orthonormal rows. Higher-order geometry can inform an unpaired fit even though the first two whitened moments alone cannot select a rotation.
- **Text-only encoder training and zero-pair alignment.** The former describes the inputs to the text network. The latter describes the data used to fit the map in §5.2. Grouped captions and recaptioning still contribute supervision through the construction of the text views.
- **JEPAs and contrastive learning.** Both learn from positive pairs. The JEPA objective of Eq. 1 has a prediction term on positive pairs and an anti-collapse term $`\Omega`$ that depends only on the distribution of the embeddings. The paper notes that spectral contrastive learning can be written in this same general form (§2.1), so the form itself does not set JEPAs apart from contrastive learning. Huh et al.'s argument for the PRH used an idealized contrastive learner, and earlier identifiability results for contrastive learning across modalities were obtained for jointly trained models. This paper instead trains each modality separately (§§1 and 6).
- **[Data augmentation](../concepts/data-augmentation.md) and good views.** Augmentations such as two crops of one photograph or two maskings of one sentence produce bad views in the paper's sense, because they are corruptions of a single observation. Good views are two observations of world states that the world itself relates, such as two photographs or two descriptions of one scene. By this definition DINOv2, and the paper's own image encoders outside the MSR-VTT experiment, are bad-view JEPAs, because their positives are crops of one photograph (§§2.3 and 7).
- **WIT-1024 and CLIP's WIT.** In this paper WIT means the 1,024-pair Wikipedia benchmark of Huh et al., used only for evaluation. On [src-clip-2021](src-clip-2021.md), WIT instead names CLIP's WebImageText training set of 400 million image–text pairs.
- **Bad views are defined relative to cross-modal agreement.** A detail that differs between observations can still matter for a task in one modality. The paper's example is camera viewpoint (§2.3).

## Glossary terms

- **Positive view.** An observation or its transformation paired with another view by the training objective.
- **World kernel.** The pair distribution over states induced by the selected positives.
- **Orthogonal Procrustes.** A least-squares fit of an orthogonal map between paired embeddings.
- **SIGReg.** The LeJEPA regularizer used to push embeddings toward a common isotropic Gaussian target across projections.
- **Scene-explained fraction.** The paper's square-root covariance summary $`\rho(f)`$ for the state-dependent component of a whitened embedding.
- **FOSCTTM.** Fraction of samples closer than the true match. Smaller values indicate better alignment in the zero-pair benchmark.

## Quotes

> The key assumption is uniqueness up to rotation

§2.1, discussion after Theorem 1, p. 3.

## Open Questions

- Can a corresponding identifiability result cover lossy observations and learned action-conditioned predictors (§§2.1 and 6)?
- When does the experimental LeJEPA objective identify a unique rotation orbit under its full-distribution constraint (§§2.1 and 7)?
- How well do independently observed views transfer to audio, actions or larger-scale vision, and how does the empirical fit change when data is repeatedly sampled (§§3.3, 4.4 and 7)?
