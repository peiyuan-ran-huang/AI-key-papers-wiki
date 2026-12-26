---
title: "Mamba: Linear-time sequence modeling with selective state spaces"
type: source
tags: [NLP, SSM, state-space-model, selective-scan, sequence-modeling, long-context, attention-free, hardware-aware]
created: 2026-08-03
last_updated: 2026-12-26
status: cross-verified
sources: [gu2023mamba]
citation_key: gu2023mamba
arxiv_id: "2312.00752"
year: 2023
category: nlp
architecture_family: other
paradigm: self-supervised
task: sequence-modeling
key_innovation: "Make the state-space model's parameters functions of the input — a selection mechanism that lets the model choose what to remember or forget per token — and recover the lost efficiency with a hardware-aware parallel scan that keeps the expanded state in GPU SRAM, giving a linear-time architecture with no attention and no MLP blocks."
lineage: [vaswani2017attention, gu2021lssl, gu2022s4, hua2022gau, dao2023h3, smith2023s5]
audit_scope: facts-and-teaching
audited_on: 2026-08-03
audited_by: paper-audit-v0.10.1
cross_model_verified_by: codex(gpt-5.6-sol)
cross_model_verified_on: 2026-08-03
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-08-03, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)

# Mamba: Linear-time sequence modeling with selective state spaces

## TL;DR

Transformers are effective on language because attention compresses nothing: it keeps its whole context window and looks at all of it, which is exactly why it costs quadratic time to train and needs a growing KV cache at inference. Structured state space models (SSMs) invert that trade: a fixed-size recurrent state gives constant-time-per-step inference, and training scales linearly or near-linearly in sequence length rather than quadratically — though pre-Mamba SSMs reached that by training in the *convolutional* mode, at $`O(BLD\log(L))`$, not by running the recurrence. Until this paper they nonetheless underperformed attention on discrete modalities like text. Mamba's diagnosis is that the culprit is **linear time invariance** — an SSM whose parameters are constant across time cannot decide, on the basis of *what the current token is*, whether to keep it or discard it. The fix is a **selection mechanism**: make $`\Delta`$, $`\boldsymbol{B}`$ and $`\boldsymbol{C}`$ functions of the input. That breaks the equivalence to a convolution, so the model can no longer be trained the fast way — and the paper's second contribution is a **hardware-aware parallel scan** (kernel fusion + parallel scan + recomputation) that keeps the expanded state in fast GPU SRAM instead of materialising it in HBM. The resulting block drops both attention and the MLP, and the paper reports Mamba as "the first attention-free model to match the performance of a very strong Transformer recipe (Transformer++)".

> **Note on version.** This page describes **arXiv:2312.00752v2 (31 May 2024)**, the copy in `raw/papers/`, not the v1 of December 2023 that the intake queue's `venue_hint` records. The page slug and `citation_key` keep 2023 (the year of first publication), but every quotation, number and section reference on this page is to **v2**. The two are not interchangeable: v2 cites FlashAttention-2 as "Dao 2024", a reference that did not exist when v1 was posted.

## 🎓 For the newcomer

**Intuition.** Imagine reading a long document and having to answer a question at the end. A Transformer's strategy is to keep as much of the document as fits inside a fixed *context window* and re-read whatever it needs from there — nothing inside that window is compressed or summarised away, but the re-reading cost grows with the square of the window's length, and whatever falls outside the window it cannot see at all. The paper names both of those as drawbacks of attention: "an inability to model anything outside of a finite window, and quadratic scaling with respect to the window length" (§1). A recurrent model's strategy is to keep a fixed-size notebook: read one word, update the notebook, throw the word away. Cheap, but everything depends on the notebook being a good summary. The problem with the older state-space models is that they updated the notebook the *same way for every word* — the update rule was fixed in advance and could not depend on what the word actually was. So they could not decide that "um" is worth discarding and a name is worth keeping. Mamba's change is to let the input choose the update rule: the model looks at the current token and decides how much to write down, how much to keep, and how much to forget. That one change is why it works on text.

**Prerequisites.** [Autoregressive language modelling](../concepts/language-model.md), because that is the setting the headline *language* numbers are measured in (the paper also reports genomics and audio, and its speech-generation result is an FID, not a perplexity); [self-attention](../concepts/self-attention.md), because the paper is written throughout as a contrast with it and the KV cache is the thing being eliminated; and a rough sense of what a recurrence is — a rule that turns (previous state, current input) into (new state, current output).

**Analogy (this is an analogy, not an identity).** A fixed-rule SSM is like a note-taker following a rigid template — write down every fifth word regardless of content. A selective SSM is like a note-taker who reads each word first and then decides whether it is worth the ink. The analogy breaks down in an important place: the "decision" is not discrete. Nothing is literally dropped; $`\Delta`$, $`\boldsymbol{B}`$ and $`\boldsymbol{C}`$ are continuous functions of the input that up- or down-weight how much a token influences the state, and the paper describes the limiting cases ($`g_t \to 0`$, $`\Delta_t \to \infty`$) as *mechanisms* the model can approach, not switches it flips.

**Why it mattered.** Almost every language model in this vault is a Transformer, and Mamba is the first here to reach comparable language-modelling quality **with no attention at all** — which is the sharper claim, and the one that holds. Read the comparable-quality half at the scale actually tested, though: the scaling curves run from $`\approx 125M`$ to $`\approx 1.3B`$ parameters and the downstream table tops out at Mamba-2.8B, and §5 says so against itself — "Our empirical evaluation is limited to small model sizes, below the threshold of most strong open source LLMs". It is not the vault's first non-Transformer language model: [Evo 2](src-evo2-2026.md) is a genomic one built on StripedHyena 2, but that architecture *contains* attention, so Mamba remains the attention-free entry point. Its practical draw is that inference cost per token does not grow with how much text has already been read — a property that matters most for exactly the long-sequence settings (genomics, audio, long documents) where Transformers are most expensive.

## Background

The paper opens by naming the monoculture it is arguing against: foundation models "are almost universally based on the Transformer architecture and its core attention module", and while "many subquadratic-time architectures such as linear attention, gated convolution and recurrent models, and structured state space models (SSMs) have been developed to address Transformers' computational inefficiency on long sequences", these "have not performed as well as attention on important modalities such as language".

§2 sets up the object being modified. A structured SSM (S4) is defined by four parameters $`(\Delta, \boldsymbol{A}, \boldsymbol{B}, \boldsymbol{C})`$ and maps a sequence through a latent state in two stages. ("Latent state" is the paper's own phrase — §2 writes of "an implicit latent state $`h(t)`$" — but for a reader who first met the term in statistics it points the wrong way; see *Common confusions* below on how far this sense of "state" sits from the probabilistic one.) The continuous system is

```math
h'(t) = \boldsymbol{A}h(t) + \boldsymbol{B}x(t), \qquad y(t) = \boldsymbol{C}h(t) \qquad (1)
```

and **discretization** converts the "continuous parameters" $`(\Delta, \boldsymbol{A}, \boldsymbol{B})`$ into "discrete parameters" $`(\overline{\boldsymbol{A}}, \overline{\boldsymbol{B}})`$ by a rule such as zero-order hold:

```math
\overline{\boldsymbol{A}} = \exp(\Delta\boldsymbol{A}), \qquad \overline{\boldsymbol{B}} = (\Delta\boldsymbol{A})^{-1}(\exp(\Delta\boldsymbol{A}) - \boldsymbol{I}) \cdot \Delta\boldsymbol{B} \qquad (4)
```

After discretization the model can be computed **either** as a linear recurrence (2) **or** as a global convolution (3), and the paper notes the standard practice: "the model uses the convolutional mode (3) for efficient parallelizable training … and switched into recurrent mode (2) for efficient autoregressive inference".

That dual computation is only available because of a property the paper names and then attacks — **linear time invariance**: "the model's dynamics are constant through time. In other words $`(\Delta, \boldsymbol{A}, \boldsymbol{B}, \boldsymbol{C})`$, and consequently $`(\overline{\boldsymbol{A}}, \overline{\boldsymbol{B}})`$ as well, are fixed for all time-steps." The paper states plainly that this was not a choice but a constraint: "Thus far, all structured SSMs have been LTI (e.g. computed as convolutions) because of fundamental efficiency constraints", and "a core insight of this work is that LTI models have fundamental limitations in modeling certain types of data".

Two terminological notes the paper makes explicitly, both worth carrying. First, "state space model" is used here in a deliberately narrow sense: the term "has a very broad meaning" spanning MDPs, Kalman filters, HMMs and more, but "Throughout this entire paper we use the term 'SSM' to refer exclusively to the class of structured SSMs or S4 models". Second, structured SSMs are "so named because computing them efficiently also requires imposing structure on the $`\boldsymbol{A}`$ matrix", and the structure used here is diagonal.

## Method

**The selection mechanism (§3.2).** The change is described as almost embarrassingly small: "The main difference is simply making several parameters $`\Delta`$, $`\boldsymbol{B}`$, $`\boldsymbol{C}`$ functions of the input, along with the associated changes to tensor shapes throughout. In particular, we highlight that these parameters now have a length dimension $`L`$, meaning that the model has changed from time-invariant to time-varying." Concretely the paper chooses $`s_B(x) = \mathrm{Linear}_N(x)`$, $`s_C(x) = \mathrm{Linear}_N(x)`$, $`s_\Delta(x) = \mathrm{Broadcast}_D(\mathrm{Linear}_1(x))`$ and $`\tau_\Delta = \mathrm{softplus}`$.

Note **what is not made selective**: $`\boldsymbol{A}`$ stays a plain parameter. The paper gives its reason later, in §3.5.2's *Interpretation of* $`\boldsymbol{A}`$ paragraph and marks it as a hypothesis rather than a result — "while the $`\boldsymbol{A}`$ parameter could also be selective, it ultimately affects the model only through its interaction with $`\Delta`$ via $`\overline{\boldsymbol{A}} = \exp(\Delta\boldsymbol{A})`$ … Thus selectivity in $`\Delta`$ is enough to ensure selectivity in $`(\overline{\boldsymbol{A}}, \overline{\boldsymbol{B}})`$, and is the main source of improvement. We hypothesize that making $`\boldsymbol{A}`$ selective in addition to (or instead of) $`\Delta`$ would have similar performance, and leave it out for simplicity."

The cost of the change is stated immediately: "This loses the equivalence to convolutions (3) with implications for its efficiency".

**The hardware-aware algorithm (§3.3).** Having given up the convolution, the paper has to make the recurrence fast. It uses "three classical techniques: kernel fusion, parallel scan, and recomputation", resting on two observations — that the naive recurrent computation uses $`O(BLDN)`$ FLOPs against the convolution's $`O(BLD\log(L))`$ "and the former has a lower constant factor", so "for long sequences and not-too-large state dimension $`N`$, the recurrent mode can actually use fewer FLOPs"; and that the real obstacles are "the sequential nature of recurrence, and the large memory usage".

The memory half is solved by moving where the state lives: "instead of preparing the scan input $`(\overline{\boldsymbol{A}}, \overline{\boldsymbol{B}})`$ of size `(B, L, D, N)` in GPU HBM (high-bandwidth memory), we load the SSM parameters $`(\Delta, \boldsymbol{A}, \boldsymbol{B}, \boldsymbol{C})`$ directly from slow HBM to fast SRAM, perform the discretization and recurrence in SRAM, and then write the final outputs of size `(B, L, D)` back to HBM." The sequential half is solved by a "work-efficient parallel scan algorithm". Backpropagation would ordinarily require storing every intermediate state, so "the intermediate states are not stored but recomputed in the backward pass when the inputs are loaded from HBM to SRAM". The paper's summary of the result is a comparison worth keeping precise: "the fused selective scan layer has the same memory requirements as an optimized transformer implementation with FlashAttention."

**The architecture (§3.4).** Figure 3's caption gives the clearest statement of what the block folds together: it "combines the H3 block, which is the basis of most SSM architectures, with the ubiquitous MLP block of modern neural networks. Instead of interleaving these two blocks, we simply repeat the Mamba block homogenously." Relative to its two parents, the same caption is exact: "Compared to the H3 block, Mamba replaces the first multiplicative gate with an activation function. Compared to the MLP block, Mamba adds an SSM to the main branch."

The parameter budget is dominated by the projections, not the SSM: with expansion factor $`E`$, "most of the parameters ($`3ED^2`$) are in the linear projections ($`2ED^2`$ for input projections, $`ED^2`$ for output projection) while the inner SSM contributes less". The paper fixes $`E = 2`$ and uses "two stacks of the block to match the $`12D^2`$ parameters of a Transformer's interleaved MHA (multi-head attention) and MLP blocks" — so the comparison to a Transformer layer is parameter-matched by construction. The block is repeated, interleaved with standard normalization and residual connections, to form the Mamba architecture. The activation is SiLU / Swish, chosen "so that the Gated MLP becomes the popular 'SwiGLU' variant".

**Why the gating connection matters (§3.5.1).** The paper proves that the familiar RNN gate is a special case of selection. Theorem 1: "When $`N = 1`$, $`\boldsymbol{A} = -1`$, $`\boldsymbol{B} = 1`$, $`s_\Delta = \mathrm{Linear}(x)`$, and $`\tau_\Delta = \mathrm{softplus}`$, then the selective SSM recurrence (Algorithm 2) takes the form $`g_t = \sigma(\mathrm{Linear}(x_t))`$, $`h_t = (1 - g_t)h_{t-1} + g_t x_t`$." This is not presented as a coincidence but as the justification for the specific choices of $`s_\Delta`$ and $`\tau_\Delta`$ made back in §3.2, and the paper is careful to credit its antecedent: it "is an improvement of Gu, Johnson, Goel, et al. (2021, Lemma 3.1) generalizing to the ZOH discretization and input-dependent gates".

**Real vs complex (§3.6).** Most prior SSMs use complex-valued states. Mamba uses "real values as the default, which work well for all but one of our tasks" — the exception being the audio experiment of §4.4.1, where the paper explicitly switched back to complex.

## Results

**Synthetic tasks (§4.1, motivated in §3.1).** Two tasks motivate the whole design — both defined in §3.1, whose wording the next two quotations use: Selective Copying, which "modifies the popular Copying task (Arjovsky, Shah, and Bengio 2016) by varying the position of the tokens to memorize", and Induction Heads, "a well-known mechanism hypothesized to explain the majority of in-context learning abilities of LLMs (Olsson et al. 2022)". On Selective Copying the paper reports that "Table 1 confirms that gated architectures such as H3 and Mamba only partially improve performance, while the selection mechanism (modifying S4 to S6) easily solves this task, particularly when combined with these more powerful architectures." The induction-heads models are trained at sequence length $`2^8 = 256`$ and tested "on increasing sequence lengths of $`2^6 = 64`$ up to $`2^{20} = 1048576`$", so the claim being tested there is extrapolation to, in the paper's own words, "4000× longer than it saw during training". Table 1 is a genuine typeset table and its accuracies are reproduced here, because they show the paper's point more directly than its prose does — what moves the number is swapping the S4 layer for S6 **within a fixed architecture** (18.3 → 97.0 with no gate, 57.0 → 99.7 in H3, 56.4 → 99.8 in Mamba), while swapping architecture at a fixed S4 layer only partially improves things (18.3 with no gate; 57.0 for H3; 56.4 for Mamba):

| Model | Arch. | Layer | Acc. |
|---|---|---|---|
| S4 | No gate | S4 | 18.3 |
| – | No gate | S6 | 97.0 |
| H3 | H3 | S4 | 57.0 |
| Hyena | H3 | Hyena | 30.1 |
| – | H3 | S6 | 99.7 |
| – | Mamba | S4 | 56.4 |
| – | Mamba | Hyena | 28.4 |
| Mamba | Mamba | S6 | 99.8 |

Table **2** is a plot and its data points are not in the text layer — but its caption redirects to a full appendix table ("Full numbers in Table 11"), and **Table 11** is readable text giving induction-heads accuracy for all six models at every length each was tested at — the three attention baselines run out of memory beyond $`2^{14}`$, so six of its fifteen length columns carry no accuracy for them (see `## Figures` for what is and is not extractable here).

**Language modelling (§4.2).** Models are sized to "mirror GPT3 specifications", trained on the Pile, following "the training recipe described in Brown et al. (2020)". Baselines include the plain GPT-3 architecture and "the strongest Transformer recipe we know of (here referred to as Transformer++), based on the PaLM and LLaMa architectures". Under "the standard Chinchilla (Hoffmann et al. 2022) protocol, on models from $`\approx 125M`$ to $`\approx 1.3B`$ parameters", the headline claim is that "Mamba is the first attention-free model to match the performance of a very strong Transformer recipe (Transformer++) that has now become standard, particularly as the sequence length grows."

The paper flags a gap in its own scaling figure rather than leaving it to be noticed: "full results on context length 8k are missing for the RWKV and RetNet baselines … because of a lack of efficient implementations leading to out-of-memory or unrealistic computation requirements." And the range over which "as the sequence length grows" is actually evidenced is narrower than that sentence suggests: Figure 4 has exactly **two** panels, at sequence lengths **2048 and 8192**, so the scaling claim rests on 2k and 8k — and the 8k panel is the one for which, in the paper's own words, "full results ... are missing" for RWKV and RetNet — both are named in its legend, and how much of either curve is actually drawn cannot be read from any text layer. (A nearby sentence, "all attention models were only tested up to sequence length $`2^{14} = 16384`$ due to memory limitations", is easy to attach to this claim and does not belong to it: it closes §4.1.2 and describes the *induction heads* baselines — the positional-encoding variants of attention, which are Table 2's legend, not Figure 4's. Nor does either bound mean the paper stops comparing against attention: §4.5's speed benchmark runs against FlashAttention-2 far beyond both.)

On zero-shot downstream evaluation (Table 3), against Pythia and RWKV "which were trained with the same tokenizer, dataset, and training length (300B tokens) as our models", the paper's summary is "For each model size, Mamba is best-in-class on every single evaluation result, and generally matches baselines at twice the model size." The largest Mamba, Mamba-2.8B, reaches a **63.3** average across the six accuracy columns, against **59.1** for Pythia-2.8B and **59.6** for RWKV-3B; it also exceeds GPT-J-6B (**63.0**) and OPT-6.7B (**62.9**), both more than twice its size. One measurement caveat is recorded in the same paragraph: "Mamba and Pythia are trained with context length 2048, while RWKV was trained with context length 1024."

**DNA (§4.3).** Pretraining on HG38, "a single human genome with about 4.5 billion tokens (DNA base pairs) in the training split". Scaling by model size from "$`\approx 200K`$ to $`\approx 40M`$ parameters" at a deliberately short context — the paper says the short length was chosen "To advantage the baselines" — still gives Mamba an edge: "at the largest model size of $`\approx 40M`$ parameters, the curve shows that Mamba can match the Transformer++ and HyenaDNA models with roughly 3× to 4× fewer parameters." Note the hedge in the paper's own wording: *the curve shows*, not a measured pair of matched models.

**Audio (§4.4).** On YouTubeMix, "4 hours of solo piano music, sampled at a rate of 16000 Hz", increasing training sequence length from $`2^{13} = 8192`$ to $`2^{20} \approx 10^6`$: "Both Mamba and the SaShiMi (S4+MLP) baseline improve consistently with longer context lengths; Mamba is better throughout, and the gap widens at longer lengths." On SC09 speech generation, "A small Mamba model outperforms the state-of-the-art (and much larger) GAN- and diffusion- based models."

**Speed and memory (§4.5).** "Our efficient SSM scan is faster than the best attention implementation that we know of (FlashAttention-2 (Dao 2024)) beyond sequence length 2K, and up to 20-40× faster than a standard scan implementation in PyTorch. Mamba achieves 4-5× higher inference throughput than a Transformer of similar size, since without the KV cache it can use much higher batch sizes." The illustrative case given is that "a Mamba-6.9B (untrained) would have higher inference throughput than a 5× smaller Transformer-1.3B" — note **untrained**: this is a throughput measurement on an architecture at that size, not a quality claim about a Mamba-6.9B model.

**Ablations (§4.6).** All at "$`\approx 350M`$ models at Chinchilla token counts". Table 7 isolates which parameters need to be selective, and the ordering is the paper's main evidence for Theorem 1's emphasis on $`\Delta`$ (perplexity, lower is better):

| Selective $`\Delta`$ | Selective $`\boldsymbol{B}`$ | Selective $`\boldsymbol{C}`$ | Perplexity |
|---|---|---|---|
| ✗ | ✗ | ✗ | 10.93 |
| ✗ | ✓ | ✗ | 10.15 |
| ✗ | ✗ | ✓ | 9.98 |
| ✓ | ✗ | ✗ | 9.81 |
| ✓ | ✓ | ✓ | 8.71 |

Any single selective parameter beats none; $`\Delta`$ alone (9.81) beats $`\boldsymbol{B}`$ alone or $`\boldsymbol{C}`$ alone; and all three together (8.71) go further than any single one alone. The two steps are in fact almost equal in size — no selectivity to the best single parameter is a gain of 1.12, and that single parameter to all three a further 1.10 — so the table shows selectivity mattering roughly as much again beyond $`\Delta`$ as it does at $`\Delta`$, which is what the caption means by "$`\Delta`$ is the most important parameter (Theorem 1), but using multiple selective parameters together synergizes."

## Figures

No figures have been extracted to `wiki/source-figures/src-mamba-2023/` for this page. Two extraction facts are recorded here because they bound what any future figure work — and any audit — can rely on.

**The figures' interior labels are shifted — in poppler only.** Extracted with `pdftotext`, labels *inside* this paper's **plotted** figures (4–10) come out under a font-subset encoding that maps each letter to another (`7GERZW'SRZSPYXMSR` for `Scan vs Convolution`, `1EQFE` for `Mamba`, `8IWX7IUYIRGI0IRKXL` for `Test Sequence Length`, with U+0004 standing in for each space -- the literals above are printed with those separators removed for legibility, so searching for them verbatim returns a false zero). Figure **captions** are clean in every extractor, and so are the three *schematic* figures (1–3), which are drawn in the document fonts — `pdftotext` reads "Selective State Space Model", "Discretize", "Selection Mechanism", "GPU SRAM", "Gated MLP" straight out of them. The hazard belongs to the matplotlib-rendered plots, not to *every* figure. **This is a property of poppler, not of the paper**: PyMuPDF decodes all three of those strings correctly, and reads Figure 5's axis ticks as ordinary numbers. So figure-interior text *is* recoverable — with the right extractor. No figure-interior number is transcribed on this page all the same, because a value read from one extractor that another renders as nonsense has no second witness to check it against, and this vault's numbers are held to cross-witness agreement.

**Which tables are readable, corrected.** An earlier draft of this page stated that Tables 1 and 2 alike were plots with no data points in any extractor. That was wrong about **Table 1**, which is a genuine typeset table whose eight accuracies appear in all three witnesses, and it is now transcribed in `## Results`. **Table 2** is a plot, but its caption redirects to **Table 11**, a readable appendix table carrying the full induction-heads numbers. **Tables 9 and 10** are printed side by side, and both poppler modes interleave their rows — but PyMuPDF reads them as two clean sequential blocks, so they are recoverable and cross-checkable like any other table. Nothing is transcribed from them here only because this page does not need them. **Figure 6** likewise redirects to a readable table of its own ("Numerical results in Table 13"). The error is recorded rather than quietly corrected because of how it arose: a single search run just after the Table 1 caption returned the *neighbouring plot's* shifted labels, and that one negative result was generalised into a claim about every extractor.

Attribution for any figure later extracted: `Source: Gu & Dao (2023), Mamba: Linear-Time Sequence Modeling with Selective State Spaces, Fig N`.

## Key innovation

Letting the state-space parameters depend on the input, and then paying the engineering cost that makes that affordable. The two halves are inseparable and the paper is explicit that the second exists only because of the first — selection "prevents the use of efficient convolutions", so "we design a hardware-aware parallel algorithm in recurrent mode". The paper counts the architecture as a **third** contribution rather than a consequence of the first two, and its Introduction lists it that way under a bolded **Architecture** heading: "We simplify prior deep sequence model architectures by combining the design of prior SSM architectures (Dao, Fu, Saab, et al. 2023) with the MLP block of Transformers into a single block, leading to a simple and homogenous architecture design (Mamba) incorporating selective state spaces." The block therefore *carries* selective SSMs, but the paper does not derive the simplification from them. §3.4 credits a different source for the idea: the fold "is inspired by the gated attention unit (GAU) (Hua et al. 2022), which did something similar for attention". Nothing about the merge requires selectivity; H3 already contained an SSM.

## Lineage

**Grew out of**

- [Transformer](src-transformer-2017.md) (`vaswani2017attention`; method). For: Mamba, a simplified architecture without attention or MLP blocks. Kept: The MLP block of the Transformer, one of the two building blocks that a Transformer repeats. Changed: The block is merged with the design of earlier state space models (models that carry a running memory along the sequence) into a single block, and attention is left out. “We simplify prior deep sequence model architectures by combining the design of prior SSM architectures (Dao, Fu, Saab, et al. 2023) with the MLP block of Transformers into a single block” (PDF p. 2)
- Gu, 2021, Combining Recurrent, Convolutional, and Continuous-time Models with the Linear State Space Layer (LSSL) (`gu2021lssl`; method; no page here). For: Selective state space models (selection mechanism: the SSM parameters depend on the input). Kept: The structured state space model (a model that carries a running memory along a sequence), which the paper credits to this work together with S4, and a mathematical result of this work. Changed: Several parameters of the model now depend on the input, and the mathematical result is generalised to gates that depend on the input. “S4 (Gu, Goel, and Ré 2022; Gu, Johnson, Goel, et al. 2021) introduced the first structured SSM” (PDF p. 25)
- Gu, 2022, Efficiently Modeling Long Sequences with Structured State Spaces (S4) (`gu2022s4`; method; no page here). For: Selective state space models. Kept: the structured state space layer: a latent state updated by the four parameters, with discretization and a structured state matrix. Changed: the step size and the input and output matrices become functions of the input, and the layer is computed with a scan instead of a convolution. “we sometimes abbreviate selective SSMs as S6 models, because they are S4 models with a selection mechanism and computed with a scan” (PDF p. 9)
- Hua, 2022, Transformer Quality in Linear Time (gated attention unit, GAU) (`hua2022gau`; idea; no page here). For: Mamba, a simplified architecture. Kept: the idea of merging the sequence-mixing block and the MLP block into a single gated block. Changed: the merged block holds a state space layer instead of attention. “simplify this architecture by combining these two components into one, which is stacked homogenously (Figure 3). This is inspired by the gated attention unit (GAU) (Hua et al. 2022), which did something similar for attention” (PDF p. 7)
- Dao, 2023, Hungry Hungry Hippos (H3) (`dao2023h3`; method; no page here). For: Mamba, a simplified architecture. Kept: the H3 block, a state space layer inside a gated block with a local convolution. Changed: it is merged with the MLP block into one block that is repeated, the first multiplicative gate is replaced by an activation function, and the inner layer is the selective one. “We simplify prior deep sequence model architectures by combining the design of prior SSM architectures (Dao, Fu, Saab, et al. 2023) with the MLP block of Transformers into a single block” (PDF p. 2)
- Smith, 2023, Simplified State Space Layers for Sequence Modeling (S5) (`smith2023s5`; idea; no page here). For: A hardware-aware algorithm that computes the selective model recurrently with a scan. Kept: the state space model is computed recurrently with a parallel scan. Changed: unlike S5, the layer keeps the SISO (single-input single-output) dimensions. “S5 (Smith, Warrington, and Linderman 2023) independently discovered the diagonal SSM approximation, and is the first S4 model to be computed recurrently with the parallel scan.” (PDF p. 25)

**Line of research**

- Parallel scan for linear recurrences (computing many steps of a running update at the same time): Blelloch 1990, Martin and Cundy 2018, Smith et al. 2023 (S5); S5 is also named on its own, as the first model of the S4 family that is computed in this way.
- Diagonal structure of the state matrix: Gu, Gupta et al. 2022, Gupta et al. 2022, Smith et al. 2023.

**Source not named**

- Hardware-aware algorithm: kernel fusion and recomputation are called 'classical techniques' without a source.

## Connections

- [src-transformer-2017](src-transformer-2017.md) (builds-on) Transformer: Mamba combines the Transformer’s MLP block with the design of earlier state space models to make a single block. The paper compares the resulting attention-free architecture with a standard Transformer.
- [src-chinchilla-2022](src-chinchilla-2022.md) (uses) Chinchilla: When comparing models of different sizes, the paper follows the Chinchilla protocol by increasing the amount of training text roughly in proportion to model size.
- [src-llama-2023](src-llama-2023.md) (uses) LLaMA: Mamba uses a recipe inspired by PaLM and LLaMA that changes how the network normalises values. The paper also compares Mamba with Transformer baselines trained using recipes based on LLaMA.
- [src-u-net-2015](src-u-net-2015.md) (uses) U-Net: For sound, Mamba takes over the design of an earlier model, SaShiMi, which has a U-Net frame that condenses the signal in stages, and puts its own building blocks into it.
- [src-flashattention-2022](src-flashattention-2022.md) (compares-with) FlashAttention: Mamba’s scan runs faster than FlashAttention-2 on long sequences. The paper reports that the scan uses as much memory as an optimised Transformer with FlashAttention.
- [src-gpt-3-2020](src-gpt-3-2020.md) (compares-with) GPT-3: The paper compares Mamba with a Transformer built like GPT-3. It also takes the model sizes for its scaling experiments from the GPT-3 specification.
- [src-evo2-2026](src-evo2-2026.md) (contrasts-with) Evo 2: Both model long stretches of DNA with networks other than a plain Transformer. Evo 2 mixes convolutions with attention, while Mamba works without attention and tries DNA as one of several fields.
- [self-attention](../concepts/self-attention.md) (contrasts-with) Self-attention: Self-attention stores the whole context when generating a sequence one step at a time. Mamba uses a smaller state and selects which information to remember or discard.
- [language-model](../concepts/language-model.md) (applies) Language model: The paper trains Mamba as a language model that predicts text one token after another, and shows with it that a model without attention can match Transformers.
- [src-bahdanau-attention-2014](src-bahdanau-attention-2014.md) (cites) Bahdanau attention: Mamba cites the work of Bahdanau and co-authors for the attention layer, the core of the Transformer, which Mamba itself does without.
- [src-lstm-1997](src-lstm-1997.md) (cites) LSTM: Mamba names the LSTM as an example of the original gating in recurrent networks, which controls whether an input enters the memory. Its own selection mechanism is inspired by and closely related to such gating.
- [in-context-learning](../concepts/in-context-learning.md) (related) In-context learning: The paper tests whether Mamba can recall and copy a pattern it saw earlier in a sequence. It connects this ability to how language models learn from examples in their prompts.
- [zero-shot](../concepts/zero-shot.md) (related) Zero-shot learning: The paper tests Mamba’s language models on several tasks without giving them worked examples at test time. It compares their results with those of open models of similar size.
- [src-eagle-2026](src-eagle-2026.md) (later-work) EAGLE: A later paper that takes something from this work into its own.
- [src-kimi-k3-2026](src-kimi-k3-2026.md) (later-work) Kimi K3: A later paper that sets itself beside this work.
- [src-llm-memory-survey-2026](src-llm-memory-survey-2026.md) (later-work) Survey of memory for large language models: A later review that describes this work.

## Common confusions

- **"Mamba-3B" and "Mamba-2.8B" are the same model.** The abstract says "our Mamba-3B model outperforms Transformers of the same size"; Table 3 calls the same model **Mamba-2.8B** — and Table 3 is the only place in the paper it is named. The abstract is rounding. There is no separate 3-billion-parameter model in this paper.
- **"5× higher throughput" and "4-5× higher inference throughput" are the same measurement, differently rounded.** The abstract says "5× higher throughput than Transformers"; §4.5 says "4-5× higher inference throughput than a Transformer of similar size". Figure 8's caption reverts to "5×", and §1's contributions bullet gives a fourth variant which is neither — "5× generation throughput". Quote §4.5 when precision matters. The same bullet rounds Pythia-2.8B to "Pythia-3B" and Pythia-6.9B to "Pythia-7B", so the rounding is the paper's habit throughout, not an artefact of the abstract.
- **The 20-40× and the 4-5× are unrelated numbers.** The first is the *training-side scan kernel* against a naive PyTorch scan; the second is *end-to-end inference throughput* against a Transformer. Figure 8's caption compresses the first to "40×". They are not two views of one speedup.
- **Mamba is not faster than attention at every length.** The claim is bounded: faster than FlashAttention-2 "beyond sequence length 2K". Below that the comparison is not claimed.
- **Mamba-6.9B is untrained.** §4.5's illustration uses a Mamba-6.9B only as a throughput measurement; no 6.9B model was trained or evaluated for quality in this paper.
- **Dropping the MLP is not the same as dropping attention.** The architecture removes both, but for different reasons: attention is *replaced* by the selective SSM, while the MLP is *absorbed* — the Mamba block is the H3 block and the MLP block fused, not the H3 block with the MLP deleted.
- **$`\boldsymbol{A}`$ is not selective.** Three of the four SSM parameters become input-dependent; $`\boldsymbol{A}`$ stays a plain parameter, and the paper's reason for this is an explicit hypothesis ("We hypothesize that … would have similar performance"), not a measured result.
- **"SSM" in this paper is narrower than the term's ordinary meaning — and different in kind, not only in membership.** The paper spends a paragraph on this: MDPs, Kalman filters and HMMs are all state space models in the general sense, but here "SSM" means structured S4-family models only. That is the easy half. The harder difference is what "state" *is*. In statistics and epidemiology a state space model is probabilistic: the state is an unobserved **random** variable, the observation of it carries noise, and using the model means *inference* — filtering or smoothing towards a distribution over states. Equation (1) here has none of that. There is no noise term, no likelihood over states and no filtering step; the state is a learned deterministic hidden vector inside a network layer, and "latent" means only that it is not the layer's output. The resemblance is not a coincidence of names — §1 names "classical state space models (Kalman 1960)" as an inspiration for the class — which is exactly why the two senses are so easy to run together.
- **Real-valued is the default, but not universal.** The audio pretraining experiment of §4.4.1 is the one place the paper switches to a complex parameterization, and it says so explicitly.
- **The DNA "3× to 4× fewer parameters" is read off a curve.** The paper's own wording is "the curve shows that Mamba can match …", not a matched-pair measurement.
- **`architecture_family: other`, not `rnn-lstm`.** A selective SSM computes as a recurrence and Theorem 1 shows a gated RNN is a special case of it, which makes `rnn-lstm` tempting. But the paper positions structured SSMs as their own class — "broadly related to RNNs, and CNNs, and classical state space models" — and the trained model is neither an RNN nor an LSTM. `other` is the honest enum.

## Glossary terms

- **Selection mechanism** — making three of the four SSM parameters ($`\Delta`$, $`\boldsymbol{B}`$, $`\boldsymbol{C}`$) functions of the input, so the model's behaviour at a timestep depends on the content of that timestep. The paper's general definition: "the context-aware ability to focus on or filter out inputs into a sequential state."
- **Linear time invariance (LTI)** — the property that a model's dynamics are constant across timesteps. The constraint Mamba removes.
- **S6** — the paper's abbreviation for a selective SSM, defined in Remark 3.1: "S4 models with a selection mechanism and computed with a scan."
- **Selective scan** — the operation that computes the time-varying recurrence as a scan rather than a convolution, which is what selectivity forces. It is a recurrence with a fast implementation rather than a CUDA artifact: the paper's *fused* selective scan layer is that operation plus kernel fusion, a parallel scan and recomputation (§3.3.2, Appendix D).
- **HBM / SRAM** — the two levels of GPU memory the hardware-aware algorithm moves work between; HBM is large and slow, SRAM small and fast.
- **Discretization** — converting the continuous parameters $`(\Delta, \boldsymbol{A}, \boldsymbol{B})`$ into discrete $`(\overline{\boldsymbol{A}}, \overline{\boldsymbol{B}})`$; zero-order hold is the rule used here.
- **Transformer++** — the paper's name for its strongest Transformer baseline, "based on the PaLM and LLaMa architectures (e.g. rotary embedding, SwiGLU MLP, RMSNorm instead of LayerNorm, no linear bias, and higher learning rates)".

## Quotes

> "We identify that a key weakness of such models is their inability to perform content-based reasoning, and make several improvements." (Abstract)

> "We integrate these selective SSMs into a simplified end-to-end neural network architecture without attention or even MLP blocks (Mamba)." (Abstract)

> "attention is both effective and inefficient because it explicitly does not compress context at all. This can be seen from the fact that autoregressive inference requires explicitly storing the entire context (i.e. the KV cache), which directly causes the slow linear-time inference and quadratic-time training of Transformers." (§3.1)

> "efficient models must have a small state, while effective models must have a state that contains all necessary information from the context." (§3.1)

> "Mamba is the first attention-free model to match the performance of a very strong Transformer recipe (Transformer++) that has now become standard, particularly as the sequence length grows." (§4.2.1)

> "Our empirical evaluation is limited to small model sizes, below the threshold of most strong open source LLMs … It remains to assess whether Mamba still compares favorably at these larger sizes." (§5)

> "the selection mechanism overcomes their weaknesses on discrete modalities such as text and DNA; but this conversely can impede their performance on data that LTI SSMs excel on." (§5)

## Open Questions

- **Does it hold at scale?** The last limitation §5 raises against itself: evaluation stops "below the threshold of most strong open source LLMs", and RWKV and RetNet have been "evaluated at the 7B parameter scale and beyond". The paper adds that "scaling SSMs may involve further engineering challenges and adjustments to the model that are not discussed in this paper", so this is an acknowledged gap, not an oversight.
- **Selection may cost as much as it buys, on the right data.** §5's "No Free Lunch: Continuous-Discrete Spectrum" is a limitation the paper raises against itself: prior (LTI) structured SSMs have "a strong inductive bias toward continuous-time data modalities", and selection "conversely can impede their performance on data that LTI SSMs excel on". The audio ablations are offered as the place this tradeoff is examined.
- **Do the Transformer affordances transfer?** §5 lists fine-tuning, adaptation, prompting, in-context learning, instruction tuning, RLHF and quantization as an ecosystem built around Transformers, and asks "whether Transformer alternatives such as SSMs have similar properties and affordances" — an open question in the paper, and a direct one for this vault, since [fine-tuning](../concepts/fine-tuning.md), [prompting](../concepts/prompting.md), [in-context-learning](../concepts/in-context-learning.md) and [instruction-tuning](../concepts/instruction-tuning.md) all currently describe a Transformer world.
- **Would a selective $`\boldsymbol{A}`$ help?** Left untested by the paper's own account, on a stated hypothesis of "similar performance".
- **The SSM lineage is missing from this vault.** S4, S4D, HiPPO, H3, Hyena, RWKV, RetNet and SaShiMi are all load-bearing comparisons in this paper and none has a vault page, so a reader cannot currently follow the argument's other side inside this wiki. This is the largest gap this page opens.
- **Some of this paper's numbers live only inside figures.** The curve values in Figures 4, 5, 6, 7, 9, 10 and in Figure 8's left panel are in no text layer at all — only their axis ticks, axis labels, panel titles, legends and OOM markers are — so a reader who wants them must read them off the PDF. Figure 8's *right* panel is the exception among the plots: its bar labels are present as text. Every table is recoverable with the right extractor, though for Table 2 that means its redirect rather than the plot itself: Table 1 is plain text and is transcribed above, Table 2 and Figure 6 redirect to readable appendix tables (11 and 13), Tables 9–10 come out cleanly in PyMuPDF though both poppler modes interleave them, and PyMuPDF also decodes the figure-interior labels that `pdftotext` scrambles.
- **v1 versus v2.** This page describes v2 throughout. v1 predates the FlashAttention-2 reference and the 31 May 2024 revision date, so any claim here should be attributed to v2 specifically.
