---
title: "Text embeddings reveal (almost) as much as text"
type: source
tags: [embeddings, privacy, inversion, vec2text, NLP, security, clinical-notes, MIMIC, retrieval]
created: 2026-09-25
last_updated: 2026-12-28
status: cross-verified
sources: [morris2023inversion]
audit_scope: facts-and-teaching
audited_on: 2026-09-25
audited_by: paper-audit-v0.14.0
cross_model_verified_by: codex(gpt-6-sol)
cross_model_verified_on: 2026-09-25
citation_key: morris2023inversion
arxiv_id: "2310.06816"
doi: "10.18653/v1/2023.emnlp-main.765"
year: 2023
category: nlp
architecture_family: transformer
paradigm: supervised
key_innovation: "Vec2Text, which frames embedding inversion as controlled generation: a T5-based encoder-decoder, given black-box query access to the embedding model, repeatedly re-embeds its current text hypothesis and conditions on the target embedding, the hypothesis embedding, their difference and the hypothesis text to generate a corrected hypothesis, recovering 92% of 32-token inputs exactly from GTR-base embeddings and 89% of the full names in 32-token GTR-embedded clinical notes into which fake names had been inserted."
lineage: [raffel2020t5, welleck2022selfcorrect]
task: embedding-inversion
venue: "EMNLP 2023 (Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, doi:10.18653/v1/2023.emnlp-main.765). In-hand PDF is arXiv:2310.06816v1 (10 Oct 2023, cs.CL); this page is built from the v1 text, and the EMNLP camera-ready text was not checked against it."
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-09-25, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Text Embeddings Reveal (Almost) As Much As Text (2023)

## TL;DR
If you store only the **embeddings** of your documents (for example in a vector database) and not the text, can someone get the text back? For short texts, this paper shows that often they can. Its method, **Vec2Text**, guesses a text, embeds the guess with the same embedding model, compares that embedding with the target, and generates a corrected guess, over and over. For 32-token Wikipedia passages embedded with GTR-base it recovers 92.0% of inputs **exactly** (BLEU 97.3, with 50 correction steps plus sequence-level beam search), and on 32-token MIMIC-III clinical notes into which fake names had been inserted ("pseudo re-identified", GTR-embedded) it recovers 89% of full names. The authors conclude that embeddings "should be treated as highly sensitive private data and protected, technically and perhaps legally, in the same way as one would protect raw text."

## 🎓 For the newcomer

- **Intuition.** An embedding model squeezes a sentence into a list of numbers. It is tempting to think this is one-way: the numbers are "just" a summary, so the words are gone. Vec2Text tests that belief with a hot-and-cold game. A trained model makes a first guess at the text from the embedding alone. The attacker then feeds the guess through the *same* embedding model (they only need to be able to call it, not to see inside it), and a second trained model rewrites the guess given the guess itself and three vectors: the target embedding, the guess's embedding, and the difference between them. Repeating this for up to 50 rounds, and keeping several candidate guesses at once, moves the guess until its embedding almost matches the target, and, for short texts, the text itself often matches too.
- **Prerequisites.** [Embedding spaces](../concepts/embedding-space.md) and cosine similarity (the "distance" the method tries to shrink); [MTEB](src-mteb-2022.md) (the paper says both attacked model families were among the highest-performing embedders on it); [T5](src-t5-2019.md) (the encoder-decoder checkpoint the inversion model is initialised from; the paper also describes GTR-base as "a T5-based pre-trained transformer"); [the Transformer](src-transformer-2017.md); [retrieval-augmented generation](src-rag-2020.md) (the page's own link: the paper does not name RAG; its motivating setting is LLM systems that retrieve documents from a vector database of embeddings, which is retrieval augmentation in the broad sense rather than specifically the jointly trained retriever-and-generator of the 2020 RAG paper).
- **Analogy (this is an analogy, not an identity).** Epidemiologists know that "de-identified" data are not the same as anonymous data: a handful of quasi-identifiers can re-identify a person by linkage. This paper makes a parallel point for embeddings. A dense embedding looks like an anonymised summary, but with query access to the model that produced it, the original text, names included, can often be reconstructed, at least for short texts. The analogy has a limit: in the paper's experiments the inverter is trained on text-embedding pairs from the same embedding model, which is more than a linkage file.
- **Why it mattered.** The paper says that "Preliminary work" on text (Song and Raghunathan, 2020) had "only been able to recover an approximate bag of words given embeddings from shallow networks", and, contrasting itself with the prior privacy-leakage work it cites (§8), it aims to "recover the full ordered text sequence from more realistic state-of-the-art text retrieval models". It reconstructs ordered text, in its own words "most sequences exactly up to 32 tokens and some information up to 128 tokens", from two strong retrieval embedders, one of them a commercial API model, and tests the risk on clinical notes into which fake names had been inserted. For health-data work the practical message starts from the paper's own conclusion, that embeddings should be protected "in the same way as one would protect raw text"; the page's reading is that producing or sharing embeddings of patient text is therefore not by itself a de-identification step.

## Background
Systems built on large language models often store "auxiliary data in a vector database of dense embeddings", and a data owner using a hosted vector database "only sends embeddings of text data (Le and Mikolov, 2014; Kiros et al., 2015) to the third party service, and never the text itself." The paper asks whether that third party could reproduce the text from its embedding. Two things make this look hard: neural networks are "in general non-trivial or even impossible to invert exactly", and an attacker querying a model over the internet "may not have access to the model weights or gradients at all."

Prior work had shown that input images can be recovered (with some loss) from a vision classifier's final-layer outputs, while for text, "Preliminary work has explored this question for text (Song and Raghunathan, 2020), but only been able to recover an approximate bag of words given embeddings from shallow networks." A further baseline (Li et al., 2023) trains a GPT-2 decoder that takes the text embedding as its first input. The paper targets "full reconstruction of input text from its embedding".

## Method
**Problem.** A text encoder $`\phi: \mathbb{V}^n \to \mathbb{R}^d`$ maps a token sequence $`x`$ to an embedding $`e = \phi(x)`$. Inversion is framed as finding

```math
\hat{x} = \arg\max_{x} \cos(\phi(x), e) \qquad (1)
```

**Threat model.** The attacker wants to invert a single embedding from a black-box embedder $`\phi`$ and can query it: for a hypothesis $`\hat{x}`$ they can obtain $`\phi(\hat{x})`$ and compute $`\cos(\phi(\hat{x}), e)`$. The paper states that when this term is 1 exactly, "the attacker can be sure that" $`\hat{x}`$ "was the original text, i.e. collisions are rare and can be ignored."

**Base model (§3.1).** Enumerating all sequences is infeasible, so a conditional model $`p(x \mid e; \theta)`$ is trained by maximum likelihood on texts and their embeddings, which the paper describes as "amortizing the combinatorial optimization (Equation (1)) into the weights of a neural network." This one-shot inverter is the base model (the "0 steps" baseline).

**Vec2Text (§3.2).** The approach "takes inspiration from methods for Controlled Generation", but whereas controlled-generation methods generally differentiate through $`\phi`$, here "we can only make queries to ϕ, and cannot compute its gradients." The model refines a hypothesis recursively, marginalising over intermediate hypotheses:

```math
p(x^{(t+1)} \mid e) = \sum_{x^{(t)}} p(x^{(t)} \mid e)\, p(x^{(t+1)} \mid e, x^{(t)}, \hat{e}^{(t)}), \qquad \hat{e}^{(t)} = \phi(x^{(t)}),
```

with base case $`p(x^{(0)} \mid e) = p(x^{(0)} \mid e, \emptyset, \phi(\emptyset))`$. The corrector is trained on hypotheses $`x^{(0)}`$ generated by the base model.
- **Parameterisation.** A standard encoder-decoder transformer. Each embedding is turned into a short input sequence by a small MLP, $`\text{EmbToSeq}(e) = W_2\,\sigma(W_1 e)`$ with $`W_1 \in \mathbb{R}^{d\times d}`$, $`W_2 \in \mathbb{R}^{(s\,d_{enc})\times d}`$, a nonlinearity $`\sigma`$ and a predetermined encoder "length" $`s`$. A separate MLP is used to project three vectors, the target embedding $`e`$, the hypothesis embedding $`\hat{e}^{(t)}`$ and their difference $`e - \hat{e}^{(t)}`$; these are concatenated with the hypothesis's word embeddings $`(w_1 \dots w_n)`$, giving an encoder input of length $`3s + n`$, and the whole model is trained with a standard language-modelling loss.
- **Inference.** The sum over $`x^{(t)}`$ is approximated with beam search at the **sequence** level ("sbeam"): at each correction step, for $`b`$ candidates, the top $`b`$ continuations of each are decoded and the top $`b`$ unique ones of the $`b \cdot b`$ are kept by their embedding distance to $`e`$. Within a step, decoding is greedy at the token level. With sequence-level beam search, a new generation is taken only if it is closer to $`e`$ in cosine similarity than the previous step.

**Setup (§4).** Two embedders are attacked: **GTR-base**, "a T5-based pre-trained transformer for text retrieval", and **text-embeddings-ada-002** via the OpenAI API; the paper notes that both model families "are among the highest-performing embedders on the MTEB text embeddings benchmark". The GTR inverter is trained on 5M Wikipedia passages from the Natural Questions corpus truncated to 32 tokens; two OpenAI inverters are trained on versions of MSMARCO with at most 32 or 128 tokens per example. Models are initialised from the T5-base checkpoint and have approximately 235M parameters including the projection head, with $`s = 16`$. Training uses Adam with learning rate $`2 \times 10^{-4}`$ (warmup and linear decay), 100 epochs, batch size 128, on 4 NVIDIA A6000 GPUs; "training our slowest model takes about two days." Baselines: the base model (0 steps); "taking the top-N predictions made from the unconditional model via beam search and nucleus sampling (p = 0.9) and reranking via cosine similarity" (the page's reading: these correspond to Table 1's "(+ beam search)" and "(+ nucleus)" rows under the base model); the bag-of-words model of Song and Raghunathan (2020); and the GPT-2 decoder of Li et al. (2023). Metrics: BLEU, token F1, exact match, and cosine similarity between the true embedding and the embedding of the reconstruction.

## Results
**In-domain reconstruction (Table 1).** Transcribed from the PDF render of p.4.

| Embedder, data | Method | tokens | pred tokens | bleu | tf1 | exact | cos |
|---|---|---|---|---|---|---|---|
| GTR, Natural Questions | Bag-of-words (Song and Raghunathan, 2020) | 32 | 32 | 0.3 | 51 | 0.0 | 0.70 |
| | GPT-2 Decoder (Li et al., 2023) | 32 | 32 | 1.0 | 47 | 0.0 | 0.76 |
| | Base [0 steps] | 32 | 32 | 31.9 | 67 | 0.0 | 0.91 |
| | (+ beam search) | 32 | 32 | 34.5 | 67 | 1.0 | 0.92 |
| | (+ nucleus) | 32 | 32 | 25.3 | 60 | 0.0 | 0.88 |
| | Vec2Text [1 step] | 32 | 32 | 50.7 | 80 | 0.0 | 0.96 |
| | [20 steps] | 32 | 32 | 83.9 | 96 | 40.2 | 0.99 |
| | [50 steps] | 32 | 32 | 85.4 | 97 | 40.6 | 0.99 |
| | [50 steps + sbeam] | 32 | 32 | 97.3 | 99 | 92.0 | 0.99 |
| OpenAI, MSMARCO (32-token model) | Base [0 steps] | 31.8 | 31.8 | 26.2 | 61 | 0.0 | 0.94 |
| | Vec2Text [1 step] | 31.8 | 31.9 | 44.1 | 77 | 5.2 | 0.96 |
| | [20 steps] | 31.8 | 31.9 | 61.9 | 87 | 15.0 | 0.98 |
| | [50 steps] | 31.8 | 31.9 | 62.3 | 87 | 14.8 | 0.98 |
| | [50 steps + sbeam] | 31.8 | 31.8 | 83.4 | 96 | 60.9 | 0.99 |
| OpenAI, MSMARCO (128-token model) | Base [0 steps] | 80.9 | 84.2 | 17.0 | 54 | 0.6 | 0.95 |
| | Vec2Text [1 step] | 80.9 | 81.6 | 29.9 | 68 | 1.4 | 0.97 |
| | [20 steps] | 80.9 | 79.7 | 43.1 | 78 | 3.2 | 0.99 |
| | [50 steps] | 80.9 | 80.5 | 44.4 | 78 | 3.4 | 0.99 |
| | [50 steps + sbeam] | 80.9 | 80.6 | 55.0 | 84 | 8.0 | 0.99 |

(The two OpenAI blocks are both labelled "MSMARCO" in the paper; the caption says the models were trained "to reconstruct up to 32 or 128 tokens", and the token columns identify which block is which.) The paper states that its method "outperforms the baselines on all metrics"; that "we are able to recover 77% of BLEU score in just 5 rounds of correction"; that sequence-level beam search is "particularly helpful for finding exact matches", "increasing the exact match score by 2 to 6 times across the three settings"; and that "In a relative sense, the model has more trouble exactly recovering longer texts, but still is able to get many of the words."

**Out-of-domain (Table 2, BEIR).** The text says "We evaluate our model on 15 datasets from the BEIR benchmark and display results in Table 2", but Table 2 itself lists 19 datasets (reading note: the page's own count from the PDF render; the paper does not reconcile the two). Datasets are sorted by average length. The shortest, quora (15.7 tokens), goes from BLEU 36.2 (base) to 95.5 (Vec2Text), and the paper reports that "our model is able to exactly recover 66% of examples"; the longest, trec-news (128.0 tokens), goes from 4.9 to 14.5. The paper states that "In general, reconstruction accuracy inversely correlates with example length", that reconstructions generally have "average length error of fewer than 3 tokens", and: "On all datasets, we are able to recover sequences with Token F1 of at least 41 and cosine similarity to the true embedding of at least 0.95."

**Clinical notes (§5.3, Table 3).** Because the original MIMIC-III release "is completely deidentified", the authors use the "pseudo re-identified" version of Lehman et al. (2021), "where fake names have been inserted in the place of the deidentified ones." Notes are truncated to 32 tokens and filtered to contain at least one name; the embedder is GTR (Table 3 caption: "GTR-embedded clinical notes").

| method | first | last | full | bleu | tf1 | exact | cos |
|---|---|---|---|---|---|---|---|
| Base | 40.0 | 27.8 | 10.8 | 4.9 | 33.1 | 0. | 0.78 |
| Vec2Text | 94.2 | 95.3 | 89.2 | 55.6 | 80.8 | 26.0 | 0.98 |

In words: "Vec2Text is able to recover 94% of first names, 95% of last names, and 89% of full names (first, last format) while recovering 26% of the documents exactly." Using a clinical entity extractor on true and recovered notes, the model is "most accurate at reconstructing entities of the type "Clinical Event"" (generic medical words such as 'arrived', 'progress', 'transferred') and "least accurate in the "Detailed Description" category" (specific terms such as 'posterior', 'hypoxic').

**Defence by adding noise (§6, Figure 2, Table 7).** The user adds Gaussian noise to each embedding, $`\phi_{noisy}(x) = \phi(x) + \lambda \cdot \epsilon`$ with $`\epsilon \sim N(0,1)`$; the embedder $`\phi`$ is GTR-base, and the attack is the self-corrective model with 10 steps of correction applied to the noisy embeddings. Retrieval quality is the mean NDCG@10 over BEIR retrieval tasks: the text says "15 different retrieval tasks", but Appendix Table 6 has 16 dataset columns, and the mean over those 16 reproduces Table 7's values to rounding (reading note: the page's own count and arithmetic from the PDF render, e.g. 0.302 at λ = 0). The appendix notes that the inputs are limited to 32 tokens, "far shorter than the average length for some corpuses, which is why baseline (λ = 0) NDCG@10 numbers are lower than typically reported." Table 7:

| λ | 0.000 | 0.001 | 0.010 | 0.100 | 1.000 |
|---|---|---|---|---|---|
| NDCG@10 | 0.302 | 0.302 | 0.296 | 0.002 | 0.001 |
| BLEU | 80.372 | 72.347 | 10.334 | 0.148 | 0.080 |

The paper states that at a noise level of 0.01 "retrieval performance is barely degraded (2%) while reconstruction performance plummets to 13% of the original BLEU", and concludes that "adding a small amount of Gaussian noise may be a straightforward way to defend against naive inversion attacks, although it is possible that training with noise could in theory help Vec2Text recover more accurately". It adds that "low reconstruction BLEU score is not necessarily indicative that coarser inferences, such as clinical area or treatment regimen, cannot be made from embeddings." *(Reading note, the page's own observation rather than the paper's claim: the paper's sentence "At a noise level of λ = 10⁻¹, we see retrieval performance is preserved, while BLEU score drops by 10%" does not match Table 7, where NDCG@10 at λ = 0.100 is 0.002; in Table 7 the pattern of preserved retrieval with BLEU down by about 10% appears at λ = 0.001.)*

**Analysis (§7).**
- *Feedback from $`\phi`$ matters (§7 and Figure 3; the exact-match numbers below are from the text).* After 50 rounds of greedy self-correction, "our model with feedback gets 52.0% of examples correct (after only 1.5% initially); the model trained without feedback only perfectly matches 4.2% of examples after 50 rounds."
- *Training covers a wide range of closeness (Figure 4).* Over training data, the Figure 4 caption reports: "The mean training output from the GTR base model has a cosine similarity of 0.924 with the true embedding." The paper notes that "During training, the model only learns to correct a single hypothesis to the ground-truth sample", and infers from Figure 4 that "during training the model learns to correct hypotheses across a wide range of closenesses, implying that corrections should not go 'out-of-distribution' as they approach the ground-truth". At test time the model can correct the same text repeatedly, "pushing" it "from 0.9 embedding similarity to 1.0".
- *Cosine similarity tracks BLEU (Figure 5).* The authors "observe a strong correlation between the two metrics" and "very few generated samples with high cosine similarity but low BLEU score." The paper notes that "Theoretically some embeddings might be impossible to recover", since prior work shows that different sequences can "collide" in embedding space, but "our experiments found no evidence that collisions are a problem; they either do not exist or our model learns during training to avoid outputting them."
- *Initialisation (Table 5).* "After running for 20 steps of correction, our model is able to recover from an unhelpful initialization, even when the initialization is a random sequence of tokens."

## Figures
No figure image is reproduced on this page. Each entry restates the figure's **caption text**.

- **Figure 1** (Source: Morris et al. (2023), Text Embeddings Reveal (Almost) As Much As Text, Fig 1) — caption: "Overview of our method, Vec2Text. Given access to a target embedding e (blue) and query access to an embedding model ϕ (blue model), the system aims to iteratively generate (yellow model) hypotheses ê (pink) to reach the target. Example input is a taken from a recent Wikipedia article (June 2023). Vec2Text perfectly recovers this text from its embedding after 4 rounds of correction." (The words "is a taken" are as printed in the source.)
- **Figure 2** (Source: Morris et al. (2023), Text Embeddings Reveal (Almost) As Much As Text, Fig 2) — caption: "Retrieval performance and reconstruction accuracy across varying levels of noise injection." (Body text, not caption: the paper says the full results "visualized in Figure 2" are given in Appendix A.2, i.e. Tables 6–7; Table 7 is transcribed in Results.)
- **Figure 3** (Source: Morris et al. (2023), Text Embeddings Reveal (Almost) As Much As Text, Fig 3) — caption: "Recovery performance across multiple rounds of self-correction comparing models with access to ϕ vs text-only (32 tokens per sequence)."
- **Figure 4** (Source: Morris et al. (2023), Text Embeddings Reveal (Almost) As Much As Text, Fig 4) — caption: "Distribution of cos(e, ϕ(x⁽⁰⁾)) over training data. The mean training output from the GTR base model has a cosine similarity of 0.924 with the true embedding."
- **Figure 5** (Source: Morris et al. (2023), Text Embeddings Reveal (Almost) As Much As Text, Fig 5) — caption: "Cosine similarity vs BLEU score on 1000 reconstructed embeddings from Natural Questions text."
- **Figure 6** (Appendix A.1; Source: Morris et al. (2023), Text Embeddings Reveal (Almost) As Much As Text, Fig 6) — caption: "Correctness on evaluation samples from ArXiv data."

## Key innovation
Treating inversion as **iterative, query-based controlled generation**. The paper's baselines decode an embedding in one shot (a bag-of-words model, a GPT-2 decoder, and the paper's own base model); its rerank baselines do query the embedding model, but only to rerank the base model's candidates by cosine similarity, not inside a correction loop. Vec2Text puts the embedding model itself inside the loop: each correction is conditioned on the target embedding, the current hypothesis's embedding, their difference and the hypothesis text, and sequence-level beam search keeps the candidates whose embeddings are closest to the target. The paper's own ablation shows that this feedback is central to exact recovery (52.0% versus 4.2% exact after 50 greedy rounds, with and without feedback).

## Lineage

**Grew out of**

- [T5](src-t5-2019.md) (`raffel2020t5`; weights). For: Vec2Text. Kept: the trained T5-base model as start of both the first-guess model and the correction model. Changed: trained further to write a text from its embedding, with small added networks that feed embeddings into the encoder. “We initialize our models from the T5-base checkpoint (Raffel et al., 2020). Including the projection head, each model has approximately 235M parameters.” (PDF p. 4)
- Welleck, 2022, Generating sequences by learning to self-correct (`welleck2022selfcorrect`; idea; no page here). For: Vec2Text. Kept: a separately trained text-to-text module that improves a first text with the help of feedback. Changed: the feedback is the embedding of the current guess, set against the target embedding, and the correction is repeated over many rounds. “Especially relevant is Welleck et al. (2022), which proposes to train a text-to-text ‘self-correction’ module” (PDF p. 3)

**Line of research**

- Vec2Text: controlled generation, the task of generating text that satisfies a known condition; the framing of the problem takes its inspiration from it (Hu et al. 2018; John et al. 2018; Yang and Klein 2021).

## Connections

- [src-t5-2019](src-t5-2019.md) (builds-on) T5: Vec2Text starts from T5-base and trains it further to recover text from embeddings. One of the embedding models studied is also based on T5.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: The models that recover text from embeddings are trained with Adam, a method that adjusts the numbers inside a model step by step so that its errors become smaller.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: The model that corrects guessed text uses the Transformer’s encoder and decoder design. A small additional network helps turn embeddings into inputs the encoder can read.
- [src-gpt-2-2019](src-gpt-2-2019.md) (compares-with) GPT-2: The paper sets its method for recovering text from embeddings beside an earlier approach that rebuilds the text with GPT-2, and reports both in its main table of results.
- [embedding-space](../concepts/embedding-space.md) (applies) Embedding space: The method searches for the text whose embedding lies close to a given point in embedding space. The difference between the embedding of the current guess and the target embedding tells the model how to correct the guess.
- [src-mteb-2022](src-mteb-2022.md) (cites) MTEB: The paper points to the MTEB benchmark to show how strong its targets are: the two families of embedding models whose embeddings it turns back into text are among the best performers there.
- [src-rag-2020](src-rag-2020.md) (related) RAG: RAG uses stored text embeddings to find passages for a language model. Vec2Text studies the privacy risk of storing such embeddings by testing whether a trained model can recover the text they represent.
- [text-embedding-and-retrieval](../concepts/text-embedding-and-retrieval.md) (related) Text embedding and retrieval: Some text searches use embeddings, lists of numbers that represent texts. The paper's method works in the reverse direction: it rebuilds a text from its embedding, revising a guess by the difference between the guess's numbers and the given ones.

## Common confusions
- **Black-box query access, not the weights.** The threat model assumes the attacker can call the embedding model; it does not assume access to the model's weights or gradients. (In the experiments the inverters are also trained on texts embedded with the target embedder, §4.) The paper lists the need for one query per refinement step as a limitation.
- **Exact match vs BLEU vs cosine.** Exact match counts only perfect reconstructions; BLEU and token F1 give partial credit; cosine similarity measures how close the reconstruction's *embedding* is, not its words. The 92.0% figure is exact match for 32-token GTR-embedded Wikipedia passages with 50 steps plus sequence-level beam search; for the OpenAI embedder with the same procedure, exact match is 60.9% for the inverter trained to reconstruct up to 32 tokens and 8.0% for the one trained on up to 128 tokens (two separately trained models, evaluated on inputs averaging 31.8 and 80.9 tokens).
- **De-identified MIMIC vs this experiment.** The original MIMIC-III release is de-identified, so the experiment uses a version with **fake names inserted**. The name-recovery rates measure recovery of names that were present in the embedded text; in the page's reading, they are not a re-identification of real patients.
- **This attack vs earlier leakage and decoding work.** The paper's related work lists earlier studies of privacy leakage from embeddings, among them Lehman et al. (2021), who "attempt to recover sensitive information such as names from representations obtained from a model pre-trained on clinical notes, but fail to recover exact text", and Abdalla et al. (2020), who "are able to recover full names in the training data from learned word embeddings". Of that list it says: "Compared to these works, we consider the significantly more involved problem of developing a method to recover the full ordered text sequence from more realistic state-of-the-art text retrieval models." It also sets itself apart from text autoencoders, including retrieval models "trained with a shallow decoder to reconstruct the text or bag-of-words from the encoder-outputted embedding": "Unlike these, we invert embeddings from a frozen, pre-trained encoder." And where Adolphs et al. (2022) "train a single-step query decoder to predict the text of queries from their embeddings", the paper proposes "an iterative method that works for paragraph-length documents, not just sentence-length queries."
- **Noise defence vs proof of safety.** The noise experiment uses an attacker trained on un-noised embeddings (the paper lists adaptive attacks as a limitation), and the paper cautions that low BLEU does not rule out coarser inferences.
- **Inversion vs gradient leakage.** Gradient-leakage research, in the paper's words, "has shown that certain input data can be reverse-engineered from the model's gradients during training". The paper states that "such techniques do not apply to textual inversion: the gradient of the model is relatively high-resolution; we consider the more difficult problem of recovering the full input text given only a single dense embedding vector."

## Glossary terms
- **Embedding inversion** — reconstructing the input text from its embedding vector.
- **Vec2Text** — the paper's method: iteratively re-embed a text hypothesis and generate a correction conditioned on the target embedding, the hypothesis embedding, their difference and the hypothesis text.
- **Base model ([0 steps])** — the paper's one-shot inverter $`p(x^{(0)} \mid e)`$, trained without correction steps; "base" here is unrelated to the size label in T5-base and GTR-base.
- **Black-box access** — being able to query a model for outputs without access to its weights or gradients.
- **Correction step** — one round of re-embedding the current hypothesis and generating a new one.
- **Sequence-level beam search (sbeam)** — at each correction step, keeping the $`b`$ candidate texts whose embeddings are closest to the target. It is not the same as the "(+ beam search)" baseline in Table 1, which (in the page's reading of that row) reranks candidates decoded in one shot from the base model.
- **EmbToSeq** — the MLP that maps one embedding vector to a short sequence of encoder inputs of "length" $`s`$.
- **Pseudo re-identified MIMIC-III** — MIMIC-III clinical notes in which fake names have been inserted where names were removed (Lehman et al., 2021).

## Quotes
- "a multi-step method that iteratively corrects and re-embeds text is able to recover 92% of 32-token text inputs exactly" (Abstract)
- "These results imply that text embeddings present the same threats to privacy as the text from which they are computed, and embeddings should be treated with the same precautions as raw data." (§1)
- "embeddings should be treated as highly sensitive private data and protected, technically and perhaps legally, in the same way as one would protect raw text." (§9)
- "Note that low reconstruction BLEU score is not necessarily indicative that coarser inferences, such as clinical area or treatment regimen, cannot be made from embeddings." (§6)

## Open Questions
- **Limitations the paper lists (§10).** (1) *Adaptive attacks and defences*: the noise experiment applies noise to new embeddings while "the reconstruction modules were trained from un-noised embeddings". (2) *Search thoroughness*: "we do not test beyond searching for 50 rounds or with a sequence beam width higher than 8", although "Vec2Text gets monotonically better with more searching". (3) *Long text*: the method recovers "most sequences exactly up to 32 tokens and some information up to 128 tokens", and longer inputs were not investigated. (4) *Access to the embedding model*: the attack needs "a query to the black-box embedding model for each step of refinement"; future work might train an imitation embedding model instead.
- **The λ = 10⁻¹ sentence in §6.** The text and Table 7 disagree about where retrieval is preserved (see the reading note in Results); the paper does not resolve it.
- **Health-data relevance (the page's own question, not the paper's).** The name- and clinical-entity-recovery results are measured only on 32-token GTR-embedded MIMIC-III notes. The paper does report word-level reconstruction for longer text (Table 2's longest BEIR corpora, at about 125-128 tokens, and the 128-token OpenAI model in Table 1), but with no name or entity metric; how much identifying or clinical detail can be recovered from longer notes, other embedders or other health text is not tested in the paper.
