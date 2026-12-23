---
title: "Outrageously large neural networks: the sparsely-gated mixture-of-experts layer (MoE)"
type: source
tags: [MoE, LSTM, NLP, conditional-computation, sparsity, gating, scaling, machine-translation, language-modeling]
created: 2026-08-03
last_updated: 2026-12-23
status: cross-verified   # Gate 1 `passed` at audit #11 (0 Critical / 0 Major / 8 Minor deduped, seven fresh-spawn Opus theme-rounds); Gate 2 discharged by an independent model family (83 atoms, 77 source-verified, 6 excluded by construction, 0 genuine mismatches); Gate 3 `passed` (0 Critical / 0 Major / 1 Minor). Eleven Gate-1 audits and ten fix passes reached this. The carried Minors are all accuracy-neutral and are recorded in `wiki/log.md`; Minors do not block promotion.
audit_scope: facts-and-teaching
audited_on: 2026-08-19
audited_by: paper-audit-v0.10.1
cross_model_verified_by: codex(gpt-5.6-sol)
cross_model_verified_on: 2026-08-19
sources: [shazeer2017moe]
citation_key: shazeer2017moe
arxiv_id: "1701.06538"
year: 2017
category: nlp
architecture_family: rnn-lstm   # taxonomy bucket for the models actually trained, not a claim about the contribution: every neural model this paper trains is an LSTM stack (§5.1 "two stacked LSTM layers with a MoE layer between them"; §5.3 a modified GNMT), the only non-neural models it trains itself being the Kneser-Ney 5-gram baselines of Appendix D (results quoted from other authors, such as Table 2's phrase-based PBMT row, are not this paper's models). The MoE layer itself is a feed-forward component and is architecture-agnostic — §Common confusions #3 and §Open Questions Q1 spell this out.
paradigm: supervised   # taxonomy bucket; the paper never labels its own paradigm. It trains everything "jointly by back-propagation" (§1.2) on two tasks: machine translation (parallel corpora — unambiguously supervised, matching the `supervised` value on this vault's [[wiki/sources/src-transformer-2017.md]] and [[wiki/sources/src-bahdanau-attention-2014.md]]) and language modeling (next-word prediction, which later work — and this vault's own cross-verified [[wiki/concepts/language-model.md]] — calls self-supervised; the vault's other `task: language-modeling` pages are themselves split, with the tally and the pages named in §Open Questions Q2). The enum admits one value; see §Open Questions Q2.
task: [language-modeling, machine-translation]
venue: "arXiv preprint (v1, 23 Jan 2017); the v1 header reads \"Under review as a conference paper at ICLR 2017\""
key_innovation: A sparsely-gated mixture-of-experts layer whose trainable gating network routes each example to only a handful of up to thousands of feed-forward expert sub-networks, so model capacity can grow by more than 1000x at nearly constant computation per example.
lineage: [eigen2013factored]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-08-19, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer (2017)

## TL;DR

Shazeer and colleagues at Google Brain (with Krzysztof Maziarz of Jagiellonian University) attack a specific bottleneck: a neural network's capacity to absorb information is limited by its parameter count, but making every parameter participate in every example makes training cost grow with capacity. **Conditional computation** — activating only part of the network per example — had been proposed as the escape, but, in the paper's words, "there are significant algorithmic and performance challenges" and no prior work had "demonstrated massive improvements in model capacity, training time, or model quality."

Their answer is the **Sparsely-Gated Mixture-of-Experts (MoE) layer**: a set of `n` expert networks (each a small feed-forward net) plus a trainable **gating network** that emits a *sparse* `n`-dimensional weight vector. Where a gate value is zero, that expert is simply not computed. With **Noisy Top-K Gating** they keep only the top `k` gate values (setting the rest to −∞ before the softmax), add tunable Gaussian noise to help load-balancing, and train the gate by ordinary back-propagation alongside everything else.

The engineering is as much of the contribution as the equation. Three problems had to be solved: the **shrinking batch problem** (each expert sees only ~`kb/n` of a batch, solved by mixing data and model parallelism so each expert sees ~`kbd/n` across `d` devices), **network bandwidth** (solved by keeping experts stationary and making each expert's hidden layer large enough that compute dominates transfer), and **expert imbalance** (solved by two soft-constraint losses, `L_importance` and `L_load`).

Applied convolutionally (the same MoE at every timestep) between two stacked LSTM layers, MoE layers of up to **137 billion parameters** deliver, per the abstract, "greater than 1000x improvements in model capacity with only minor losses in computational efficiency on modern GPU clusters." On the 1-Billion-Word benchmark even the *fastest* of the paper's three high-capacity ≈4-billion-parameter MoE models — the Table-1 set, not the 137-billion-parameter family, which is not among the models reported on this benchmark — beats the previous best published result "(when controlling for the number of training epochs), despite requiring only 6% of the computation"; on a 100-billion-word Google News corpus a 68-billion-parameter MoE cuts perplexity 39% below a computationally matched baseline; on WMT'14 En→Fr and En→De it gains 1.34 and 1.12 BLEU over the GNMT baselines.

## 🎓 For the newcomer

**Intuition.** A neural network stores what it knows in its parameters, so more parameters means more it can know. The trouble is that in a normal network *every* parameter is used for *every* input, so doubling what the model knows doubles the cost of every single prediction. This paper's idea is to keep an enormous pool of small sub-networks — called **experts** — but consult only two or four of them for any given input. A small extra network, the **gating network**, looks at the input and decides which experts to wake up. Everything the gating network doesn't select is never computed at all, so the bill is for the handful you used, not the thousands you own. That is why the paper can claim a model with 137 billion parameters that still costs about as much per word as a small one.

The hard part is not the idea — the paper dates it "more than two decades ago", to Jacobs et al. (1991) and Jordan & Jacobs (1994) (see *Lineage*) — but making it actually run fast on real hardware. Most of this paper is about the three ways it goes wrong in practice and how to fix each one.

**Prerequisites.** [language model](../concepts/language-model.md) · [softmax](../concepts/softmax.md) · [attention](../concepts/attention.md) (used by the translation models, via GNMT) · a working idea of what a feed-forward layer and back-propagation are · perplexity and BLEU as evaluation metrics (both defined in *Glossary terms*).

**Analogy (this is an analogy, not a claim from the paper).** Think of a very large hospital with 2,048 specialist clinics and a triage desk. In a conventional network, every patient would be seen by *all* 2,048 specialists and their opinions averaged — thorough, but the cost per patient scales with the size of the hospital. The MoE arrangement instead has the triage desk read the referral and send each patient to just four specialists, whose opinions are then combined with weights reflecting the triage desk's confidence. The hospital's total expertise keeps growing as you hire more specialists, while the cost of treating any one patient stays flat.

Two places the analogy breaks down, and they matter. First, the triage desk here is *learned end-to-end*, not a fixed protocol — it is trained by the same back-propagation as everything else, so routing and expertise co-evolve. Second, a real hospital does not collapse if one clinic is popular, whereas this system does: the gating network tends to keep picking the same few experts, which then train faster and get picked even more. The paper calls this self-reinforcing and spends the whole of §4 and Appendix A adding penalty terms to prevent it. Do not carry the analogy past those two points.

**Why it mattered.** This is the paper that made conditional computation work at scale. Its own conclusion claims the milestone plainly: "This work is the first to demonstrate major wins from conditional computation in deep networks." Its own statements about what might come next stay general — the trillion-parameter goal quoted under *Method*, a suspicion that "even more powerful models may involve applying a MoE recurrently" (§3.1), and a closing hope that conditional computation "may help in other domains as well, provided sufficiently large training sets" (§6). None of them names a successor architecture, and *Lineage* records that the later sparse-MoE line is not asserted from this source.

## Background

Exploiting scale in both training data and model size, the paper notes, "has been central to the success of deep learning," with gains demonstrated across text, images and audio. But for models where the entire model is activated for every example, this "leads to a roughly quadratic blow-up in training costs, as both the model size and the number of training examples increase," and advances in computing power "fall short of meeting such demand."

Conditional computation — where "large parts of a network are active or inactive on a per-example basis" — had been proposed by many authors (the paper cites Davis & Arel 2013; Bengio et al. 2013; Eigen et al. 2013; Ludovic Denoyer 2014; Cho & Bengio 2014; Bengio et al. 2015; Almahairi et al. 2015). Gating decisions in that literature "may be binary or sparse and continuous, stochastic or deterministic," trained by various reinforcement-learning and back-propagation schemes.

The paper's diagnosis of why none of it had delivered is an explicit five-item list:

- **GPUs are far faster at arithmetic than at branching**, so fine-grained gating fights the hardware.
- **Large batch sizes are critical for performance**, and conditional computation shrinks the batch reaching each conditionally-active chunk.
- **Network bandwidth can be a bottleneck** — a GPU cluster "may have computational power thousands of times greater than the aggregate inter-device network bandwidth," which is precisely why embedding layers, "which can be seen as a form of conditional computation, are handicapped by this very problem."
- **Extra loss terms** may be needed to achieve the desired sparsity, and these "can affect both model quality and load-balancing."
- **Model capacity matters most on very large data sets**, whereas the existing conditional-computation literature worked on image sets "consisting of up to 600,000 images", of which the paper says "it is hard to imagine that the labels of these images provide a sufficient signal to adequately train a model with millions, let alone billions of parameters."

On mixtures of experts specifically, the paper is careful about what is new. The approach dates to Jacobs et al. (1991) and Jordan & Jacobs (1994) and has since been built with SVM, Gaussian-process, Dirichlet-process and deep-network experts, in hierarchical and infinite variants. Crucially, "the works above concern top-level mixtures of experts. The mixture of experts is the whole model." Eigen et al. (2013) introduced using multiple MoEs *as parts of* a deep model, and "also allude in their conclusion to the potential to introduce sparsity." This paper positions itself against that: where Eigen et al. used two stacked MoEs allowing two sets of gating decisions, "our convolutional application of the MoE allows for different gating decisions at each position in the text. We also realize sparse gating and demonstrate its use as a practical way to massively increase model capacity."

## Method

### The MoE layer

The layer consists of `n` expert networks `E_1, ⋯, E_n` and a gating network `G` whose output is a sparse `n`-dimensional vector. The experts are themselves neural networks with their own parameters; in principle they need only share input and output sizes, but in this paper's experiments they are "feed-forward networks with identical architectures, but with separate parameters."

Writing `G(x)` and `E_i(x)` for the outputs of the gating network and the `i`-th expert on input `x`, the layer's output is

```math
y = \sum_{i=1}^{n} G(x)_i E_i(x) \qquad (1)
```

The saving follows directly: "Wherever `G(x)_i = 0`, we need not compute `E_i(x)`." In the experiments there are "up to thousands of experts, but only need to evaluate a handful of them for every example." When `n` is very large the branching factor is reduced with a **two-level hierarchical MoE**, in which a primary gating network chooses a sparse combination of "experts", each itself a secondary mixture-of-experts with its own gating network (Appendix B).

### Gating

The non-sparse baseline is **Softmax Gating** (Jordan & Jacobs, 1994) — multiply the input by a trainable weight matrix and take a softmax:

```math
G_\sigma(x) = \mathrm{Softmax}(x \cdot W_g) \qquad (2)
```

**Noisy Top-K Gating** adds two things to this: sparsity and noise. Before the softmax, tunable Gaussian noise is added, then only the top `k` values are kept, the rest set to −∞ "(which causes the corresponding gate values to equal 0)". The noise magnitude per component is controlled by a second trainable matrix `W_noise`:

```math
G(x) = \mathrm{Softmax}(\mathrm{KeepTopK}(H(x), k)) \qquad (3)
```

```math
H(x)_i = (x \cdot W_g)_i + \mathrm{StandardNormal}() \cdot \mathrm{Softplus}((x \cdot W_{noise})_i) \qquad (4)
```

```math
\mathrm{KeepTopK}(v, k)_i = \begin{cases} v_i & \text{if } v_i \text{ is in the top } k \text{ elements of } v. \\ -\infty & \text{otherwise.} \end{cases} \qquad (5)
```

The paper is candid about the theoretical status of this construction: "While this form of sparsity creates some theoretically scary discontinuities in the output of gating function, we have not yet observed this to be a problem in practice."

Training is by "simple back-propagation, along with the rest of the model." If `k > 1`, the gate values for the top `k` experts have nonzero derivatives with respect to the gating network's weights, and gradients also back-propagate through the gating network to its inputs. The paper flags the contrast with Bengio et al. (2015), "who use boolean gates and a REINFORCE-style approach to train the gating network."

### The three performance problems

**Shrinking batch.** If the gate picks `k` of `n` experts per example, then for a batch of `b` examples each expert receives a much smaller batch of approximately `kb/n` examples, which "causes a naive MoE implementation to become very inefficient as the number of experts increases." The fix is to make the original batch as large as possible — though "batch size tends to be limited by the memory necessary to store activations between the forwards and backwards passes" — by three routes:

- *Mixing data parallelism and model parallelism.* Standard layers and the gating network are distributed data-parallel, but only **one shared copy of each expert** is kept. Each expert receives a combined batch drawn from all the data-parallel input batches, so the same devices act as data-parallel replicas and model-parallel shards at once. Over `d` devices each processing batch size `b`, each expert now receives approximately `kbd/n` examples — "a factor of `d` improvement in expert batch size." This lets the number of experts (hence parameters) grow simply by adding devices, holding per-device memory, bandwidth and step time constant. The paper states an explicit ambition here: "It is our goal to train a trillion-parameter model on a trillion-word corpus. We have not scaled our systems this far as of the writing of this paper, but it should be possible by adding more hardware."
- *Taking advantage of convolutionality.* Since the same MoE is applied at each time step of the previous layer, waiting for that layer to finish lets all time steps be processed as one large batch.
- *Increasing batch size for a recurrent MoE.* Applying a MoE recurrently would break the convolutional trick; the paper points to Gruslys et al. (2016) for reducing stored activations at the cost of recomputation.

**Network bandwidth.** Because experts are stationary and gating parameters few, most communication is sending expert inputs and outputs. For computational efficiency, "the ratio of an expert's computation to the size of its input and output must exceed the ratio of computational to network capacity of the computing device. For GPUs, this may be thousands to one." Since the expert's weight matrices have sizes `input_size × hidden_size` and `hidden_size × output_size`, that ratio equals the hidden-layer size — so efficiency can be bought simply by using a larger hidden layer, or more hidden layers.

**Balancing expert utilization.** The gating network "tends to converge to a state where it always produces large weights for the same few experts," and the imbalance is self-reinforcing because favoured experts train faster and are then selected more. Before giving its own answer, §4 records two prior responses to that same phenomenon: Eigen et al. (2013), who "describe the same phenomenon, and use a hard constraint at the beginning of training to avoid this local minimum", and Bengio et al. (2015), who "include a soft constraint on the batch-wise average of each gate". The paper then opens a new paragraph — "We take a soft constraint approach" — and defines two losses of its own. It places itself in the soft-constraint *category* rather than adopting Bengio's loss (see *Lineage*).

The **importance** of an expert relative to a batch is the batchwise sum of its gate values; the loss is the squared coefficient of variation of the importance values, scaled by a hand-tuned factor:

```math
\mathrm{Importance}(X) = \sum_{x \in X} G(x) \qquad (6)
```

```math
L_{importance}(X) = w_{importance} \cdot CV(\mathrm{Importance}(X))^2 \qquad (7)
```

Equal importance is not enough, because "one expert may receive a few examples with large weights, and another may receive many examples with small weights," which causes memory and performance problems on distributed hardware. So a second loss `L_load` targets the *number of examples* each expert receives. Since that count is discrete and not differentiable, Appendix A defines a smooth estimator: `P(x, i)` is the probability that `G(x)_i` is nonzero given a fresh draw of the noise on element `i` alone, which works out to

```math
P(x,i) = \Phi\!\left(\frac{(x \cdot W_g)_i - \mathrm{kth\_excluding}(H(x), k, i)}{\mathrm{Softplus}((x \cdot W_{noise})_i)}\right) \qquad (9)
```

where `Φ` is the CDF of the standard normal distribution and `kth_excluding(v, k, i)` is the `k`-th highest component of `v` excluding component `i`. Then `Load(X)_i = Σ_{x∈X} P(x,i)` (10), and

```math
L_{load}(X) = w_{load} \cdot CV(\mathrm{Load}(X))^2 \qquad (11)
```

This is the stated reason the gating function needs noise at all: the smoothness "allows us to back-propagate gradients through the estimator. This is the purpose of the noise term in the gating function." To avoid out-of-memory errors from an initially lopsided load, `W_g` and `W_noise` are initialized to all zeros, "which yields no signal and some noise."

### Architectures used in the experiments

For the **1-Billion-Word language-modeling** models (Appendix C.1): five layers — word embedding, an LSTM layer, the MoE layer, a second LSTM layer, and a softmax layer — with embedding, LSTM and MoE input/output dimensionality all 512. Dropout is applied to every non-softmax layer output, and the previous layer's output is added to the layer output, a residual connection that "encourages gradient flow (He et al., 2015)". Each expert is a feed-forward network with one ReLU-activated hidden layer of size 1024 and an output layer of size 512, so each expert contains `[512 ∗ 1024] + [1024 ∗ 512] = 1M` parameters. Models used flat MoE layers with 4, 32 and 256 experts and hierarchical ones with 256, 1024 and 4096 experts (named MoE-4 … MoE-4096-h); the hierarchical first-level branching factor was 16, "corresponding to the number of GPUs in our cluster." Noisy-Top-K gating used `k = 4` for flat layers and `k = 2` at each level of the hierarchical ones — so "each example is processed by exactly 4 experts for a total of 4M ops/timestep," with the two LSTM layers contributing 2M each for the intended total of 8M. Training: 16 K40 GPUs, batches of roughly 300,000 words and — "in the interest of time" — 10 epochs (27,000 steps), 12–16 hours per model (18 hours for MoE-4, "since all the expert computation was performed on only 4 of 16 GPUs"), Adam, learning rate warmed up linearly over the first 1000 steps then decayed as the inverse square root of step number, and `w_importance = w_load = 0.1`.

For the **100-billion-word** models (Appendix D): a flat 32-expert layer plus hierarchical layers of 256, 1024, 4096, 16384, 65536 and 131072 experts, first-level branching factors 32, 32, 64, 128, 256 and 256 respectively. Trained on 32 Tesla K40 GPUs — except the last two models, on 64 and 128 GPUs "so as to have enough memory for all the parameters" — with batches of approximately 2.5 million words, once through about 100 billion words. Two memory optimizations made up to 1 billion parameters per GPU possible: expert hidden-layer activations are recomputed on the backwards pass rather than stored, and the optimizer state is shrunk by setting `β₁ = 0` (dropping the first-moment estimator) and replacing the second-moment matrix with a factored approximation built from row-wise and column-wise averages.

For **machine translation** (Appendix E): a modified GNMT (Wu et al., 2016) with encoder and decoder LSTM layers reduced "from 9 and 8 to 3 and 2 respectively", MoE layers inserted in the encoder (between layers 2 and 3) and the decoder (between layers 1 and 2). All layers have input/output dimensionality 512; LSTM layers have 2048 hidden units with a 512-dimensional output projection; residual connections surround all LSTM and MoE layers. A shared source and target vocabulary of 32K wordpieces is used. For the single-language-pair models, each expert has one hidden layer of size 2048 with ReLU, giving `[512 ∗ 2048] + [2048 ∗ 512] = 2M` parameters. For the single-language-pair models, flat MoE layers use `k = 4`, hierarchical ones `k = 2` per level, so again "each input is processed by exactly 4 experts in each MoE layer" — Appendix E's own wording (see *Common confusions* #1). The single-language-pair models use the **strictly-balanced gating** function of Appendix F rather than noisy top-k; the multilingual model uses noisy-top-k in **non-hierarchical** MoE layers with `n = 512` experts and `k = 2` and a larger expert hidden layer of 8192, which "doubles the amount of computation in the MoE layers, raising the computational budget of the entire model from 85M to 102M ops/timestep." Training used Adam, a learning rate warmed up over 2000 steps, held constant for 8000 more, then decayed as the inverse square root of the step number; `DropProb = 0.4` for the single-language-pair models (the paper states no dropout setting for the multilingual model); up to 64 GPUs; roughly 16000 words per GPU per batch; and `w_importance = w_load = 0.01`.

Appendix F's **strictly balanced gating** was adopted because "due to some peculiarities in our infrastructure which have since been fixed, at the time we ran some of the machine translation experiments, our models ran faster if every expert received exactly the same batch size." It multiplies the softmax gate component-wise by a sparse mask and renormalizes (16); the batchwise mask keeps the top `m = k|X|/n` values *per expert across the batch* rather than the top `k` per example, and, because a batchwise function needs modification at inference — which the paper says its own experiments suggest and attributes also to (Ioffe & Szegedy, 2015) — a vector `T` of per-expert thresholds is trained with an auxiliary loss (20) to approximate it. Appendix G records that the models also use a cheaper attention function than GNMT's, `A(x_i, y_j) = Σ_d V_d \tanh((x_i U)_d)\tanh((y_j W)_d)` instead of `Σ_d V_d \tanh((x_i U)_d + (y_j W)_d)`, allowing multiple source and target time steps to be computed together with optimized matrix multiplications; "we found little difference in quality between the two functions."

## Results

### 1-Billion-Word Language Modeling Benchmark (§5.1, Appendix C)

The dataset (Chelba et al., 2013) consists of shuffled unique sentences from news articles, "totaling approximately 829 million words, with a vocabulary of 793,471 words." The previous best published results (Jozefowicz et al., 2016) used stacked LSTM layers whose parameter counts "vary from 2 million to 151 million."

Holding computation roughly fixed at about 8 million multiply-and-adds per training example per timestep in the forward pass, excluding the softmax layer — the metric the paper names **ops/timestep** — and varying only capacity, the paper reports that "the model with 4 always-active experts performed (unsurprisingly) similarly to the computationally-matched baseline models, while the largest of the models (4096 experts) achieved an impressive 24% lower perplexity on the test set."

Table 7 (Appendix C) gives the full comparison. Selected rows, verbatim — columns are test perplexity at 10 epochs, test perplexity (final), ops/timestep in millions, parameters excluding embedding and softmax in millions, total parameters in billions, `DropProb`, and observed TFLOPS per GPU:

| Model | Test ppl (10 epochs) | Test ppl (final) | ops/timestep (M) | #Params excl. embed. & softmax (M) | Total #Params (B) | DropProb | TFLOPS/GPU |
|---|---|---|---|---|---|---|---|
| LSTM-2048-512* | 45.0 | 43.7 | 9.4 | 9.4 | 0.8 | 0.1 | 0.61 |
| LSTM-2048-512 | 44.7 | | 9.4 | 9.4 | 0.8 | 0.1 | 1.21 |
| 4xLSTM-512 | 46.0 | | 8.4 | 8.4 | 0.8 | 0.1 | 1.07 |
| MoE-1-Wide | 46.1 | | 8.4 | 8.4 | 0.8 | 0.1 | 1.29 |
| MoE-1-Deep | 45.7 | | 8.4 | 8.4 | 0.8 | 0.1 | 1.29 |
| MoE-4 | 45.0 | | 8.4 | 8.4 | 0.8 | 0.1 | 0.52 |
| MoE-32 | 39.7 | | 8.4 | 37.8 | 0.9 | 0.1 | 0.87 |
| MoE-256 | 35.7 | | 8.6 | 272.9 | 1.1 | 0.1 | 0.81 |
| MoE-256-h | 36.0 | | 8.4 | 272.9 | 1.1 | 0.1 | 0.89 |
| MoE-1024-h | 34.6 | | 8.5 | 1079.0 | 1.9 | 0.2 | 0.90 |
| MoE-4096-h | 34.1 | | 8.9 | 4303.4 | 5.1 | 0.2 | 0.74 |
| 2xLSTM-8192-1024* | 34.7 | 30.6 | 151.0 | 151.0 | 1.8 | 0.25 | 1.09 |
| MoE-34M | 31.3 | | 33.8 | 4313.9 | 6.0 | 0.3 | 1.22 |
| MoE-143M | 28.0 | | 142.7 | 4371.1 | 6.0 | 0.4 | 1.56 |

(Rows marked `*` are from Jozefowicz et al., 2016. Blank cells are blank in the source table. Table 7 lists `LSTM-2048-512` twice: the starred row is the published model from Jozefowicz et al., 2016, and the unstarred row is this paper's own re-run of it, which Appendix C.1 says was done "to account for differences in training regimen".)

Two more MoE models with the same high capacity (4 billion parameters) but larger computation budgets — MoE-34M and MoE-143M, with 34M and 143M ops/timestep — are summarized against the previous best published result in Table 1: best published 34.7 (10 epochs) / 30.6 (100 epochs) at 151 million parameters excluding embedding and softmax, 151 million ops/timestep, 59 hours on 32 k40s, 1.09 TFLOPS/GPU; the Low-Budget MoE 34.1 at 4303 million parameters and 8.9 million ops/timestep, 15 hours on 16 k40s, 0.74; the Medium-Budget MoE 31.3 at 4313 million parameters and 33.8 million ops/timestep, 17 hours on 32 k40s, 1.22; the High-Budget MoE 28.0 at 4371 million parameters and 142.7 million ops/timestep, 47 hours on 32 k40s, 1.56. The paper's summary: "Even the fastest of these models beats the best published result (when controlling for the number of training epochs), despite requiring only 6% of the computation." Comparing after 10 epochs, the larger of the two "has a lower test perplexity by 18%."

On computational efficiency: models were trained with TensorFlow on "clusters containing 16-32 Tesla K40 GPUs", and TFLOPS/GPU is computed by dividing the floating-point operations for one training batch by observed step time and GPU count — a count that, unlike ops/timestep, includes the backwards pass and the importance-sampling-based softmax training and counts a multiply-and-add as two operations. The paper states: "For all of our MoE models, the floating point operations involved in the experts represent between 37% and 46% of the total." The authors' own baseline models with no MoE ranged 1.07–1.29 TFLOPS/GPU; their low-computation MoE models 0.74–0.90 "except for the 4-expert model which did not make full use of the available parallelism"; their highest-computation MoE model reached 1.56, "likely due to the larger matrices." The paper's own reading of these: "These numbers represent a significant fraction of the theoretical maximum of 4.29 TFLOPS/GPU claimed by NVIDIA." Which models the first of those ranges covers is not stated where the range is given. Setting aside the starred rows quoted from Jozefowicz et al., 2016, the reading consistent with Table 7 above is the four that Appendix C.1 lists as "computationally-matched baseline models with no sparsity" — `4xLSTM-512` at 1.07, the re-run `LSTM-2048-512` at 1.21, and `MoE-1-Wide` and `MoE-1-Deep` at 1.29 each. The last two carry `MoE-` names but each is described as a MoE layer consisting of a single expert, which is why the paper groups them with the baselines that have no sparsity. That the range is the authors' *own* is load-bearing: `2xLSTM-8192-1024*` also has no MoE and its 1.09 sits inside the range, but it is a published model quoted from Jozefowicz et al., 2016 rather than one the authors trained. `MoE-4` sits outside the range at 0.52.

### 100-Billion-Word Google News corpus (§5.2, Appendix D)

Because returns on the 1-billion-word corpus appeared to diminish "as the number of parameters in the MoE layer exceeds 1 billion," the authors built a similar training set of shuffled unique sentences from Google's internal news corpus, "totalling roughly 100 billion words," and again held computation near 8 million ops/timestep while varying experts from 32 up to 131072 — "up to 137 billion parameters in the MoE layer."

Training over the full 100 billion words, "test perplexity improves significantly up to 65536 experts (68 billion parameters), dropping 39% lower than the computationally matched baseline, but degrades at 131072 experts, possibly a result of too much sparsity." The gap between the 10-billion-word and 100-billion-word curves widens with capacity, which "demonstrates (unsurprisingly) that increased model capacity helps more on larger training sets." Even at 65536 experts — "99.994% layer sparsity" — computational efficiency "stays at a respectable 0.72 TFLOPS/GPU."

Table 8 in full (test perplexity at .1 epochs and 1 epoch, ops/timestep in millions, parameters excluding embedding and softmax in millions, total parameters in billions, observed TFLOPS/GPU):

| Model | Test ppl (.1 epochs) | Test ppl (1 epoch) | ops/timestep (M) | #Params excl. embed. & softmax (M) | Total #Params (B) | TFLOPS/GPU |
|---|---|---|---|---|---|---|
| Kneser-Ney 5-gram | 67.1 | 45.3 | 0.00001 | | 76.0 | |
| 4xLSTM-512 | 54.5 | 47.0 | 8.4 | 8.4 | 0.1 | 1.23 |
| MoE-32 | 48.5 | 40.4 | 8.4 | 37.8 | 0.1 | 0.83 |
| MoE-256-h | 42.8 | 35.3 | 8.4 | 272.9 | 0.4 | 1.11 |
| MoE-1024-h | 40.3 | 32.7 | 8.5 | 1079.0 | 1.2 | 1.14 |
| MoE-4096-h | 38.9 | 30.9 | 8.6 | 4303.4 | 4.4 | 1.07 |
| MoE-16384-h | 38.2 | 29.7 | 8.8 | 17201.0 | 17.3 | 0.96 |
| MoE-65536-h | 38.2 | 28.9 | 9.2 | 68791.0 | 68.9 | 0.72 |
| MoE-131072-h | 39.8 | 29.2 | 9.7 | 137577.6 | 137.7 | 0.30 |

(Blank cells are blank in the source table. `Kneser-Ney 5-gram` is the table's first row and is a non-neural comparator rather than one of this paper's neural models — see the footnote recorded immediately below.)

The paper flags the largest model's efficiency itself, then explains it: "It is notable that the measured computational efficiency of the largest model (0.30 TFLOPS/GPU) is very low compared to the other models. This is likely a result of the fact that, for purposes of comparison to the other models, we did not increase the training batch size proportionally to the number of GPUs." A footnote records that the corpus was originally 130 billion words, that the neural models saw at most 100 billion, and that the Kneser-Ney 5-gram comparators were trained over 13 billion and 130 billion words respectively, "giving them a slight advantage over the other reported results."

### Machine translation (§5.3–5.4, Appendix E)

Benchmarks were WMT'14 En→Fr and En→De, "whose training sets have 36M sentence pairs and 5M sentence pairs, respectively", with newstest2014 as test set and newstest2012 + newstest2013 combined as development set; a Google Production English-to-French dataset was also tested. Each MoE layer contained up to 2048 experts of about two million parameters each, "adding a total of about 8 billion parameters to the models."

The headline: "Our approach achieved BLEU scores of 40.56 and 26.03 on the WMT'14 En→Fr and En→De benchmarks. As our models did not use RL refinement, these results constitute significant gains of 1.34 and 1.12 BLEU score on top of the strong baselines in (Wu et al., 2016). The perplexity scores are also better." On the Google Production dataset "our model achieved 1.01 higher test BLEU score even after training for only one sixth of the time."

Table 2 (WMT'14 En→Fr newstest2014) reads: MoE with 2048 Experts — test perplexity 2.69, test BLEU 40.35, 85M ops/timestep, 8.7B total parameters, 3 days on 64 k40s; the same with longer training — 2.63, 40.56, 85M, 8.7B, 6 days on 64 k40s; GNMT — 2.79, 39.22, 214M, 278M, 6 days on 96 k80s; GNMT+RL — 2.96, 39.92, 214M, 278M, 6 days on 96 k80s; and BLEU-only comparators PBMT 37.0, LSTM (6-layer) 31.5, LSTM (6-layer+PosUnk) 33.1, DeepAtt 37.7, DeepAtt+PosUnk 39.2.

For **multilingual** translation, the paper repeats the experiment of Johnson et al. (2016), who trained a single GNMT on a combined dataset of twelve language pairs, using one MoE-augmented model on the same dataset and the same number of training examples ("about 3 billion sentence pairs"). The MoE model "achieves 19% lower perplexity on the dev set than the multilingual GNMT model" (3.35 against 4.14). "On BLEU score, the MoE model significantly beats the multilingual GNMT model on 11 of the 12 language pairs (by as much as 5.84 points), and even beats the monolingual GNMT models on 8 of 12 language pairs." The single exception against the multilingual baseline is English → Korean at −1.79, which the paper attributes to "severe overtraining, as for the rarer language pairs a small number of real examples were highly oversampled in the training corpus." Table 5 also records the resource comparison: 278M parameters per model for GNMT-Mono and 278M for GNMT-Multi against 8.7B for MoE-Multi, 212M ops/timestep for both GNMT variants against 102M for the MoE, and training times of 21 days on 96 k20s for GNMT-Multi against 12 days on 64 k40s for MoE-Multi.

### Load balancing (Appendix A)

Models with the MoE-256 architecture were trained for 10 epochs under different loss weightings; Table 6 reports test perplexity, the coefficients of variation of Importance and Load, and the ratio of the most overloaded expert's load to the mean:

| `w_importance` | `w_load` | Test Perplexity | CV(Importance(X)) | CV(Load(X)) | max(Load(X))/mean(Load(X)) |
|---|---|---|---|---|---|
| 0.0 | 0.0 | 39.8 | 3.04 | 3.01 | 17.80 |
| 0.2 | 0.0 | 35.6 | 0.06 | 0.17 | 1.47 |
| 0.0 | 0.2 | 35.7 | 0.22 | 0.04 | 1.15 |
| 0.1 | 0.1 | 35.6 | 0.06 | 0.05 | 1.14 |
| 0.01 | 0.01 | 35.7 | 0.48 | 0.11 | 1.37 |
| 1.0 | 1.0 | 35.7 | 0.03 | 0.02 | 1.07 |

The paper's reading: "All the combinations containing at least one the two losses led to very similar model quality, where having no loss was much worse. Models with higher values of `w_load` had lower loads on the most overloaded expert."

### Expert specialization (Appendix E, Table 9)

The authors report that "the experts indeed become highly specialized by syntax and/or semantics," illustrating with three of the 2048 encoder experts from the WMT'14 En→Fr model, whose top-gated contexts cluster around innovation/research vocabulary (Expert 381), the pattern the paper describes as one where "the indefinite article 'a' introduces the direct object in a verb phrase indicating importance or leadership" (Expert 752 — "plays a core", "plays a critical", "play a leading", "assume a leadership"), and speed/rapidity terms (Expert 2004 — "with rapidly growing", "to swift ly", "the fast est").

## Figures

Figures were extracted with the Docling sidecar; the manifest is at `wiki/source-figures/src-moe-2017/manifest.json`. All five capture PNGs were viewed before this section was written. **Coverage: 4 of the paper's 4 labeled figures are captured**, across 5 images, because Figure 2 was split into two captures while Figure 4 was captured whole.

Two extractor quirks are disclosed here rather than silently passed on:

- **Figure 2 is split across two captures.** `fig-02-page-6.png` holds only its left panel and `fig-03-page-6.png` only its right panel; the paper prints them as one two-panel figure under one caption.
- **`fig-03-page-6.png` carries wrong metadata in the manifest.** Its `fig_label` reads `Figure 1` and its `caption` is a `caption_tier: 3` page-adjacency fallback that quotes body prose ("MoE Models: Our models consist of two stacked LSTM layers…"), not a caption at all. On viewing, the image is unambiguously Figure 2's **right** panel — test perplexity against computational budget, with a blue `L` series legended "LSTM Models" above a green `M` series legended "MoE Models". The label and caption in the manifest are extractor artifacts and should not be trusted for this entry.

Docling additionally detected 9 tables (the paper has Tables 1–9), which the wrapper does not yet copy into the manifest — a documented v0.1 limitation. Table content on this page is transcribed from the text layer instead.

**Figure 1** (p.2) — `raw/fig-01-page-2.png`. Caption, verbatim: "Figure 1: A Mixture of Experts (MoE) layer embedded within a recurrent language model. In this case, the sparse gating function selects two experts to perform computations. Their outputs are modulated by the outputs of the gating network." The viewed image has two parts: at left, two unrolled timesteps of a recurrent stack in which a box labelled `MoE layer` sits between pink recurrent layers; at right, a magnified `MoE layer` panel containing a row of boxes `Expert 1`, `Expert 2`, `Expert 3`, `…`, `Expert n-1`, `Expert n` and, below them, a green `Gating Network` box. The layer input feeds the gating network, and also runs up to a routing junction from which the two experts shaded dark as the selected pair (`Expert 2` and `Expert n-1`) are driven — but the input is not that junction's only feed. **Three** edges leave the `Gating Network` box, not the two its labels suggest. Two of them carry the in-figure labels `G(x)₂` and `G(x)ₙ₋₁` and run round to the `×` nodes, where they modulate those two experts' outputs before a `+` node combines them. The third is unlabelled: a short diagonal leaving the top of the gating box and rising to that routing junction, i.e. the edge by which the gate contributes the *selection* rather than the weighting. Reading only the two labelled wires therefore attributes the choice of experts to the layer input alone, which the figure does not show. *Source: Shazeer et al. (2017), Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer, Fig 1.*

**Figure 2** (p.6) — `raw/fig-02-page-6.png` (left panel) and `raw/fig-03-page-6.png` (right panel). Caption, verbatim: "Figure 2: Model comparison on 1-Billion-Word Language-Modeling Benchmark. On the left, we plot test perplexity as a function of model capacity for models with similar computational budgets of approximately 8-million-ops-per-timestep. On the right, we plot test perplexity as a function of computational budget. The top line represents the LSTM models from (Jozefowicz et al., 2016). The bottom line represents 4-billion parameter MoE models with different computational budgets." The viewed left panel plots `Test Perplexity` against a logarithmic `Model Parameters Excluding Embedding and Softmax` axis spanning roughly 10⁷ to 10¹⁰, with three legended series — `Baseline Models`, `Flat MoE Models` and `Hierarchical MoE Models`. The two MoE series fall as capacity grows, the flat one from about 45 (MoE-4) and the hierarchical one continuing to about 34 (MoE-4096-h); the four `Baseline Models` markers are unconnected: three sit near 46, above the left end of the flat series, while the fourth (LSTM-2048-512 — specifically this paper's re-run, the 44.7 row of Table 7 above, not the starred published row at 45.0) sits just below MoE-4's 45.0. So the descent is not one curve from 46, and MoE-4 does not beat every computationally-matched baseline, which matches the paper's own report that "the model with 4 always-active experts performed (unsurprisingly) similarly to the computationally-matched baseline models". The viewed right panel plots `Test Perplexity` against `Computational Budget (ops/timestep)` from about 10⁶ to 10⁸, with the `LSTM Models` series lying above the `MoE Models` series throughout. *Source: Shazeer et al. (2017), Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer, Fig 2.*

**Figure 3** (p.7) — `raw/fig-04-page-7.png`. Caption, verbatim: "Figure 3: Language modeling on a 100 billion word corpus. Models have similar computational budgets (8 million ops/timestep)." The viewed image plots `Test Perplexity` against a logarithmic `Model Parameters Excluding Embedding and Softmax` axis reaching about 10¹¹, with two legended series, `After Training on 10B words` above `After Training on 100B words`. Both fall with capacity and **both** turn upward at their rightmost point — the degradation at 131072 experts the text describes — the upper (10B-word) curve markedly the more so, matching this page's Table 8 transcription: 38.2 → 39.8 in the `.1 epochs` column against 28.9 → 29.2 in the `1 epoch` column. *Source: Shazeer et al. (2017), Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer, Fig 3.*

**Figure 4** (p.18) — `raw/fig-05-page-18.png`, both panels in one capture. Caption, verbatim: "Figure 4: Perplexity on WMT'14 En→Fr (left) and Google Production En→Fr (right) datasets as a function of number of words processed. The large differences between models at the beginning of training are due to different batch sizes. All models incur the same computational budget (85M ops/timestep) except the one with no experts." The viewed image is two side-by-side plots of `Perplexity` against `Number of source words processed` (left axis to 9×10⁹, right to about 2×10¹⁰), each with four legended series `#Experts=0`, `#Experts=32`, `#Experts=512`, `#Experts=2048`; the no-expert series sits highest in both panels after the early, batch-size-dominated region the caption flags. *Source: Shazeer et al. (2017), Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer, Fig 4.*

## Key innovation

A **sparsely-gated** mixture-of-experts layer used as a *general-purpose component inside* a larger network, rather than as the whole model. The gating network is trained by ordinary back-propagation together with the rest of the network, emits a genuinely sparse weight vector via Noisy Top-K Gating, and is kept from collapsing onto a few favourites by two auxiliary soft-constraint losses. Combined with the data-plus-model-parallelism scheme that restores usable expert batch sizes, this decouples parameter count from per-example computation, yielding the paper's claim of "greater than 1000x improvements in model capacity with only minor losses in computational efficiency."

## Lineage

**Builds on.**

- *Mixture-of-experts itself*: Jacobs et al. (1991) and Jordan & Jacobs (1994), introduced "more than two decades ago" relative to this paper. Jordan & Jacobs is also the source of the Softmax Gating baseline in equation (2). It is **not** the source this paper gives for the hierarchical formulation: where the paper builds its own two-level hierarchical MoE (§2, Appendix B) it cites nobody, and the only hierarchical expert configuration it attributes anywhere is in related work, to Yao et al. (2009).
- *MoE as a component of a deep model* — **`eigen2013factored`, the sole `lineage:` entry since 2026-08-25, and the one place this paper predicates a derivation of its own work on a named predecessor.** §1.3 names the proposer and then derives from it in consecutive sentences: "**Eigen et al. (2013) introduce the idea of using multiple MoEs with their own gating networks as parts of a deep model.**" … "**Our work builds on this use of MoEs as a general purpose neural network component.** While Eigen et al. (2013) uses two stacked MoEs allowing for two sets of gating decisions, our convolutional application of the MoE allows for different gating decisions at each position in the text. We also realize sparse gating…" Subject *our work*, verb *builds on*, object a **named artifact** whose proposer the adjacent sentence identifies, followed by the paper's own stated deltas — §2's named-artifact clause, which emits one key per named proposer. The key is a **forward reference**: Eigen et al. has no vault page, which §2 says governs only whether a key *resolves*, never whether it is *written*. Eigen et al. (2013) is what the paper credits with introducing "the idea of using multiple MoEs with their own gating networks as parts of a deep model" and with alluding to sparsity in its conclusion. This paper's stated deltas are per-position gating decisions and actually realizing sparse gating. §4 then credits Eigen et al. (2013) a second time and for something different: with describing "the same phenomenon" of self-reinforcing expert imbalance, and with answering it by "a hard constraint at the beginning of training to avoid this local minimum" — the alternative this paper declines in favour of its two soft-constraint losses (see *Method*).
- *Conditional computation*: Bengio et al. (2013) for gradients through stochastic neurons and the "occasionally-sensitive" behaviour of noisy rectifiers, and Bengio et al. (2015), from which this paper explicitly diverges by training the gate with back-propagation rather than boolean gates and REINFORCE. Bengio et al. (2015) is *also* the paper's own cited precedent for the **balancing** approach it adopts, and the two relations differ in kind, so neither is collapsed into the other here. §4 records that they "include a soft constraint on the batch-wise average of each gate", and the paper then opens a new paragraph with "We take a soft constraint approach". The alignment is with the soft-constraint **category**, not with Bengio's loss: the paper goes on to define its own `L_importance` and `L_load` and never says it uses theirs. Footnote 1 marks the same distance from the other side, itemising two further Bengio losses this paper says it does not need — one controlling per-example sparsity, "which we do not need since it is enforced by the fixed value of k", and one encouraging diversity of gate values, which it finds arises anyway "as the experts specialize (in a virtuous cycle)".
- *Residual connections*: [src-resnet-2015](src-resnet-2015.md) — **`he2016resnet` WITHDRAWN 2026-08-25.** He et al. (2015) is cited at exactly two prose sites, and both instantiate a component rather than derive from a work: Appendix C.1, "This residual connection encourages gradient flow (He et al., 2015)", and Appendix E, "We add residual connections around all LSTM and MoE layers to encourage gradient flow (He et al., 2015)". §2 excludes a component the paper instantiates off the shelf "however central they are to the system that was built". **The superseded justification is quoted rather than deleted, because it states the defect outright**: it read "This is the one ancestor **with a page in this vault** that the paper uses *substantively* rather than in passing, and it is the sole entry in the `lineage:` frontmatter field **for that reason**" — the abolished in-vault-only convention, naming itself as the reason for the key. The typed `builds-on` verb was **cut**, not replaced (Convention 12).
- *LSTM*: Hochreiter & Schmidhuber (1997), with Gers et al. (2000), as the recurrent backbone the MoE layer is inserted between.
- *The translation system*: Wu et al. (2016)'s GNMT, which supplies the architecture, the wordpiece vocabulary, the beam search and the attention mechanism whose function this paper modifies in Appendix G.
- *Benchmarks and baselines*: Chelba et al. (2013) for the 1-Billion-Word benchmark, Jozefowicz et al. (2016) for the previous state of the art it is measured against, and Johnson et al. (2016) for the multilingual setup it repeats.

A note on what is deliberately **not** in `lineage:`. [src-bahdanau-attention-2014](src-bahdanau-attention-2014.md) is cited by this paper, but only once and in passing — as one item in a list of demonstrations that scale helps on text (§1.1). The models' attention follows GNMT's encoder–decoder arrangement (Appendix E), but the attention function they use is this paper's own: Appendix G replaces GNMT's equation (21) with its own equation (22), "for performance reasons". Recording Bahdanau as a "builds-on" would overstate what the paper claims, so it appears under *Connections* instead.

**Led to.** The sparse-MoE line of work that followed is outside this page's source and is not asserted here. The paper's own forward-looking statements stay general: the stated goal "to train a trillion-parameter model on a trillion-word corpus", which it explicitly had not reached; a suspicion that "even more powerful models may involve applying a MoE recurrently" (§3.1); and a closing hope that conditional computation "may help in other domains as well, provided sufficiently large training sets" (§6). None of them names a successor architecture.

## Connections

- [src-resnet-2015](src-resnet-2015.md) — supplies the residual connections used around the LSTM and MoE layers; a component instantiated off the shelf, so the typed `builds-on` verb was cut with the `lineage:` key on 2026-08-25 (see *Lineage*).
- [src-bahdanau-attention-2014](src-bahdanau-attention-2014.md) (related-to) — cited here only in passing (see *Lineage*). This paper's translation models take their encoder–decoder attention from GNMT (Wu et al., 2016), whose attention function Appendix G modifies "for performance reasons"; whether that function descends specifically from Bahdanau's is not something this paper or this vault's sources establish, so no descent is asserted here.
- [src-transformer-2017](src-transformer-2017.md) (contrasts-with) — published later in the same year and **not cited by this paper**. The contrast is instructive rather than genealogical: both papers attack the cost of scaling sequence models, but the Transformer replaces recurrence with attention while this paper keeps the LSTM backbone and makes the *width* conditional. The pairing of the two ideas came later and is not part of this source. This vault's [src-transformer-2017](src-transformer-2017.md) records the citation running the other way: Vaswani et al. list this paper as a baseline in their Table 2, at the same 26.03 (En→De) and 40.56 (En→Fr) BLEU reported here — a head-to-head comparison, not a line of descent.
- [softmax](../concepts/softmax.md) (uses) — under **Noisy Top-K Gating** (§2.1) the gating network is a softmax over expert scores, with the top-k mask applied *before* the softmax. That ordering is not universal across this paper's models. The single-language-pair translation models — the ones behind the 40.56 En→Fr and 26.03 En→De BLEU quoted under *Results* — instead "use the strictly-balanced gating function described in Appendix F", where the softmax runs *first* (15) and a sparse mask is applied to its output and renormalised (16); and that mask is not a top-k mask at all, but keeps the top `m = k|X|/n` values *per expert across the batch*, so each example is routed to an *average* of `k` experts (see *Common confusions* #1).
- [attention](../concepts/attention.md) (related-to) — used by the translation models; Appendix G replaces GNMT's additive attention function with a cheaper multiplicative-in-tanh variant.
- [language-model](../concepts/language-model.md) (applies-to) — two of the four experimental sections are language modeling.
- [mixture-of-experts](../concepts/mixture-of-experts.md) (see-also) — the concept page on models that use only a few of their parts for each input.

## Common confusions

1. **A mixture of experts is not an ensemble.** An ensemble runs every member and averages; the whole point here is that experts with zero gate value are *never computed*. The output is a weighted sum (equation 1), which looks ensemble-like, but the sum is sparse: at most `k` nonzero terms under Noisy Top-K Gating. The bound is a hard cap only there — under Appendix F's strictly-balanced gating, used by the single-language-pair translation models, the batchwise mask keeps `m = k|X|/n` values per expert, "so that each example is sent to an *average* of `k` experts."
2. **"137 billion parameters" is capacity, not work done per example.** That figure is the size of the MoE layer in the largest 100-billion-word model; each example still activates only a handful of experts, and the model's budget stays near 8–9.7 million ops/timestep. Conflating the two reverses the paper's entire claim.
3. **The MoE layer here lives between LSTM layers, not inside a Transformer.** Every neural network this paper trains is LSTM-based; the only non-neural models it trains itself are the Kneser-Ney 5-gram baselines of Appendix D. Results quoted from other authors are not this paper's models at all — Table 2's PBMT row (Durrani et al., 2014) is a phrase-based statistical system, not a neural one. The frontmatter `architecture_family: rnn-lstm` records that fact about the experiments; the layer itself is architecture-agnostic. The paper is explicit about this and treats it as what the contribution *is*, introducing it as "a new type of general purpose neural network component" (§1.2); the narrow part is the experiments, not the layer — "While the introduced technique is generic, in this paper we focus on language modeling and machine translation tasks, which are known to benefit from very large models."
4. **`L_importance` and `L_load` are different losses solving different failures.** Importance equalizes the *gate-weight mass* an expert receives; load equalizes the *number of examples* it receives. The paper introduces the second precisely because the first is insufficient: "one expert may receive a few examples with large weights, and another may receive many examples with small weights."
5. **`k = 2` in a two-level hierarchical MoE means four experts, not two.** It is `k = 2` at *each* level, so "each example is processed by exactly 4 experts."
6. **ops/timestep and TFLOPS/GPU are not comparable quantities.** ops/timestep counts multiply-and-adds in the forward pass and excludes the softmax layer; the TFLOPS figures include the backwards pass and the importance-sampled softmax training and count a multiply-and-add as two operations. The paper states this difference explicitly.
7. **The reported 24% and 39% perplexity reductions are against computationally matched baselines**, not against the best published model. The comparisons against the best published result belong to two *different* MoE models, and conflating them overstates both: the "6% of the computation" claim is the Low-Budget MoE (8.9 against 151 ops/timestep), while the 18% lower perplexity at 10 epochs is the High-Budget MoE-143M (28.0 against 34.7).
8. **Noise in the gate is not regularization for its own sake.** It exists to make the load estimator smooth and therefore differentiable — "the smoothness allows us to back-propagate gradients through the estimator. This is the purpose of the noise term in the gating function."
9. **The single-language-pair translation results do not use Noisy Top-K Gating.** They use the strictly-balanced gating of Appendix F, adopted for an infrastructure reason "which ha[s] since been fixed". Of the translation models, only the multilingual one uses noisy-top-k. That is a fact about the translation experiments, not about the paper as a whole: the six 1-Billion-Word MoE models of Appendix C.1 (MoE-4 through MoE-4096-h) use Noisy-Top-K gating, `k = 4` for flat layers and `k = 2` at each level of the hierarchical ones (see *Method*). The four computationally-matched baselines trained alongside them are a separate set, and Appendix C.1 states no gating function for them.

## Glossary terms

- **Conditional computation** — an arrangement in which "large parts of a network are active or inactive on a per-example basis", so capacity and per-example cost can be decoupled.
- **Expert** — one of the `n` sub-networks in a MoE layer; in this paper's experiments always a feed-forward network, and in every model but one with a single ReLU hidden layer. The exception is MoE-1-Deep, whose single expert has four ReLU-activated hidden layers of size 1024 (Appendix C.1); its Table-7 row appears under *Results*.
- **Gating network** — the small trainable network `G` producing the sparse weight vector that selects and weights experts.
- **Noisy Top-K Gating** — the paper's gating function: add tunable Gaussian noise, keep the top `k` values, set the rest to −∞, then softmax.
- **Hierarchical MoE** — a two-level arrangement in which a primary gate selects among groups, each group itself a MoE with its own gate; used to keep the branching factor manageable when `n` is very large.
- **Importance** — the batchwise sum of an expert's gate values; the quantity `L_importance` equalizes.
- **Load** — a smooth, differentiable estimate of the number of examples an expert receives; the quantity `L_load` equalizes.
- **Coefficient of variation (CV)** — standard deviation divided by mean; both balancing losses are the squared CV of their target quantity, scaled by a hand-tuned weight.
- **ops/timestep** — the paper's computation metric: multiply-and-adds per training example per timestep in the forward pass, excluding the softmax layer.
- **Shrinking batch problem** — the effect whereby each expert in a naive MoE receives only about `kb/n` of a batch of `b`, destroying the batch efficiency large-batch training depends on.
- **Data parallelism / model parallelism** — replicating the model across devices and splitting batches, versus splitting the model itself across devices; this paper's scheme uses the same devices for both roles simultaneously.
- **Perplexity** — the language-modeling metric reported throughout; lower is better.
- **BLEU** — the translation metric; here "tokenized BLEU score as computed by the multi-bleu.pl script" from Moses. Higher is better.
- **Wordpiece** — the sub-word vocabulary unit (Schuster & Nakajima, 2012) used to handle rare words, with a shared 32K source/target vocabulary.
- **Strictly balanced gating** — the Appendix F alternative that keeps the top `m = k|X|/n` values per expert across a batch, forcing every expert to receive exactly the same number of examples.

## Quotes

> "The capacity of a neural network to absorb information is limited by its number of parameters."
> — Abstract

> "In this work, we address these challenges and finally realize the promise of conditional computation, achieving greater than 1000x improvements in model capacity with only minor losses in computational efficiency on modern GPU clusters."
> — Abstract

> "While these ideas are promising in theory, no work to date has yet demonstrated massive improvements in model capacity, training time, or model quality."
> — §1.1 Conditional Computation

> "The works above concern top-level mixtures of experts. The mixture of experts is the whole model."
> — §1.3 Related Work on Mixtures of Experts

> "While this form of sparsity creates some theoretically scary discontinuities in the output of gating function, we have not yet observed this to be a problem in practice."
> — §2.1 Gating Network

> "We have observed that the gating network tends to converge to a state where it always produces large weights for the same few experts. This imbalance is self-reinforcing, as the favored experts are trained more rapidly and thus are selected even more by the gating network."
> — §4 Balancing Expert Utilization

> "It is our goal to train a trillion-parameter model on a trillion-word corpus. We have not scaled our systems this far as of the writing of this paper, but it should be possible by adding more hardware."
> — §3.1 The Shrinking Batch Problem

> "Even the fastest of these models beats the best published result (when controlling for the number of training epochs), despite requiring only 6% of the computation."
> — §5.1

> "This work is the first to demonstrate major wins from conditional computation in deep networks."
> — §6 Conclusion

## Open Questions

- **Q1 — `architecture_family` is a taxonomy call, not a source claim.** The enum offers `cnn / transformer / rnn-lstm / gan / vae / diffusion / hybrid / other`. Every neural model this paper trains is an LSTM stack (the only non-neural models it trains itself are the Kneser-Ney 5-gram baselines built for the 100-billion-word corpus — see the footnote recorded under *Results*), which is why `rnn-lstm` is recorded; but the *contribution* is a feed-forward gated layer that is not recurrent at all, and the paper says the technique "is generic". `hybrid` is a defensible alternative reading. The choice and its basis are stated here so an auditor can overrule it on the record rather than having to reconstruct the reasoning.
- **Q2 — `paradigm: supervised` is likewise forced by a single-valued enum.** The paper never labels its own paradigm. Its machine-translation half is plainly supervised and matches the `supervised` value this vault assigns to the other MT papers; its language-modeling half is what later work calls self-supervised — as does this vault's own [language-model](../concepts/language-model.md) — and the vault's other `task: language-modeling` pages are themselves split, two `self-supervised` ([src-gpt-3-2020](src-gpt-3-2020.md), [src-chinchilla-2022](src-chinchilla-2022.md)) against one `generative` ([src-gpt-2-2019](src-gpt-2-2019.md)) as of 2026-08-19, a tally a sibling ingest lane can move, so no vault precedent settles it. No single enum value covers a paper that does both.
- **Q3 — the theoretical status of the top-k discontinuity is left open by the paper itself**, which reports only that the "theoretically scary discontinuities" were not observed to cause problems in practice. No analysis is offered.
- **Q4 — why quality degrades at 131072 experts is not established.** The paper offers "possibly a result of too much sparsity" and does not test the hypothesis.
- **Q5 — the two balancing losses are not disentangled.** Table 6 shows that any nonzero weighting of either loss recovers most of the quality, but the experiment does not separate which failure mode each loss is actually preventing at the reported settings.
- **Q6 — Tables 3 and 4 could not be transcribed cell-by-cell.** In the `pdftotext -layout` text layer both tables have displaced columns, with values landing on adjacent rows, so specific cells (notably the MoE row's perplexity figures for En→De and for Google Production En→Fr) cannot be read off reliably. This page therefore reports only the En→De and Google-Production numbers the running prose states directly — 26.03 BLEU, the 1.12 BLEU gain, and the 1.01 higher test BLEU — and omits the ambiguous cells rather than guessing them. A later pass against the rendered PDF could recover them.
- **Q7 — venue.** The v1 PDF header reads "Under review as a conference paper at ICLR 2017", so this page records the arXiv preprint as the source of record. The registry's `venue_hint` names ICLR 2017, but acceptance is not evidenced by this PDF and is not asserted here.

