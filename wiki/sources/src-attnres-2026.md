---
title: "Attention Residuals"
type: source
tags: [NLP, LLM, attention, residuals, pretraining, scaling, MoE]
created: 2026-10-05
last_updated: 2026-12-28
status: cross-verified
sources: [chen2026attnres]
citation_key: chen2026attnres
arxiv_id: "2603.15031"
year: 2026
category: nlp
architecture_family: hybrid
paradigm: self-supervised
key_innovation: "Replace fixed residual accumulation with input-dependent softmax attention over depth, using block summaries and system optimizations to make the mechanism practical at scale."
lineage: [bahdanau2015neural, he2016resnet, vaswani2017attention, milakov2018softmax]
audit_scope: facts-and-teaching
audited_on: 2026-10-19
audited_by: paper-audit-v0.20.0
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-19
task: language-modeling
venue: "arXiv technical report, v1 (2026-03-16)"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Attention Residuals (2026)

**Source and scope.** The title page credits **Kimi Team**. Appendix A lists Guangyu Chen first, with Yu Zhang and Jianlin Su also marked as equal contributors; project leaders appear last. The author-based key `chen2026attnres` follows that individual-author ordering and the [official repository's citation](https://github.com/MoonshotAI/Attention-Residuals#citation), rather than replacing the team attribution. The [canonical arXiv listing](https://arxiv.org/abs/2603.15031) confirms the title, identifier and v1 submission date. This page uses the supplied v1 PDF, SHA-256 `444673994328f7be8aee9d96fb240596b6f254f06ebaa53a2673413a244198c9`. Its 21 pages, including references and Appendices A–B, were read through the annotation-safe route. Locators use printed PDF pages.

**Classification and limits.** `category: nlp` follows the language-model experiments; `architecture_family: hybrid` follows the hybrid KDA/MLA model in §5. `paradigm: self-supervised` is the ingest classification of the reported language-model pretraining; this report does not give a standalone definition of its training objective. The contribution changes residual information flow, rather than introducing a new sequence-attention kernel. No separate scientific supplement is named in the supplied report; the live official repository provides the report and illustrative pseudocode. Its software was not executed. Source-internal ambiguities are identified below.

## TL;DR

Attention Residuals (**AttnRes**) lets each layer choose a weighted mixture of earlier layer outputs, replacing the fixed sum in standard residual connections. **Full AttnRes** retains individual outputs; **Block AttnRes** compresses groups of outputs into sums and attends across those summaries. In the reported language-model experiments, the block version lowers validation loss and matches or improves the listed downstream scores, with extra memory and communication managed by dedicated system optimizations.

## 🎓 For the newcomer

- **Intuition.** An ordinary residual stream carries a running sum: every earlier layer contributes with unit weight. AttnRes keeps earlier representations available as distinct sources and computes how much each should contribute to the next layer's input. Block AttnRes makes this cheaper by retaining group summaries instead of every individual output (§§2–3).
- **Prerequisites.** [Attention](../concepts/attention.md) explains queries, keys and weighted values; [Softmax](../concepts/softmax.md) explains the normalized weights; [Residual connections](src-resnet-2015.md) supplies the original additive mechanism. Here attention selects among **network-depth sources for one token**, rather than among different tokens.
- **Analogy — explicitly an analogy.** Imagine successive stages of a health-data analysis producing intermediate representations. Instead of handing the next stage an indiscriminate sum of all previous outputs, retain those outputs and compute a weighted blend suited to that stage and input. Grouping them into summaries resembles retaining stage-group summaries when storage is limited. This illustrates information aggregation only: the weights are learned similarities, not inverse-variance weights, causal effects, or a statistical estimand.
- **Why it mattered.** The report treats depth-wise aggregation as a learnable part of the model and pairs the idea with infrastructure for large-scale training and inference. Its experiments support the proposed mechanism in the tested language models; they do not establish a universal replacement for every residual network or an evaluated biomedical application.

## Background

For the paper's single-token notation, $`h_l`$ is the input to layer $`l`$, $`h_1`$ is the embedding, and $`f_l`$ is that layer's transformation. Each attention sublayer and each MLP counts as an individual **layer**; a Transformer block contains both (§2, p. 3).

Standard residuals use $`h_l=h_{l-1}+f_{l-1}(h_{l-1})`$. Expanding this yields the embedding plus all earlier outputs with unit coefficients. The authors argue that under **PreNorm**, which they call the dominant paradigm, this unweighted accumulation makes hidden-state magnitudes grow as $`O(L)`$ with depth and dilutes each layer's relative contribution, while a single aggregate cannot selectively retrieve individual earlier outputs (§§1–2, 7; see the PreNorm/PostNorm entry under Common confusions). Highway-style gates and multi-stream recurrences relax parts of this structure; direct cross-layer methods offer another route. The report motivates AttnRes through a parallel between recurrence over sequence positions and recurrence over network depth.

## Method

### Full AttnRes: softmax over depth

For one token and input layer $`l`$, the values and keys are the embedding or earlier transformation outputs:

```math
q_l=w_l,\qquad k_i=v_i=
\begin{cases}
h_1 & i=0,\\ 
f_i(h_i) & 1\leq i\leq l-1.
\end{cases}
```

The paper defines $`\phi(q,k)=\exp\!\left(q^\top\mathop{\mathrm{RMSNorm}}\nolimits(k)\right)`$ and

```math
\alpha_{i\to l}=\frac{\phi(q_l,k_i)}{\sum_{j=0}^{l-1}\phi(q_l,k_j)},
\qquad h_l=\sum_{i=0}^{l-1}\alpha_{i\to l}\,v_i.
```

These are Eqs. 2–4 (p. 4, visually checked). $`w_l\in\mathbb{R}^d`$ is one learned **pseudo-query vector per layer**. It is independent of the current input after training, while the keys are input-dependent outputs, making the resulting weights input-dependent. RMSNorm acts on the **keys** in the scorer; values remain the outputs being mixed. Do not substitute the Transformer's scaled-dot-product formula for this equation.

Full AttnRes requires $`O(L^2d)`$ arithmetic and $`O(Ld)`$ stored outputs per token. In vanilla training those outputs overlap the activations already retained for backpropagation. With activation recomputation and pipeline parallelism, however, keeping and transmitting them introduces additional storage and communication costs (§3.1).

### Block AttnRes: sums within blocks, attention across them

Partition the $`L`$ layers into blocks $`B_n`$ and form $`b_n=\sum_{j\in B_n}f_j(h_j)`$ (Eq. 5). Let $`b_n^i`$ denote the evolving partial sum within the current block and $`b_0=h_1`$ the embedding. The first layer of block $`n`$ attends to $`b_0,\ldots,b_{n-1}`$; subsequent layers also attend to $`b_n^{i-1}`$. The final output aggregates all completed block representations (§3.2, Eq. 6, pp. 4–5).

The block summaries reduce the stored cross-depth representations and communication from $`O(Ld)`$ to $`O(Nd)`$. $`N=L`$ recovers Full AttnRes; the paper describes $`N=1`$ as standard residual connections with the embedding isolated as a separate source. That description should not be read as literal equality to the usual unit-weight update at every setting. Similarly, zero-initialized pseudo-queries produce an equal-weight **average**, not a unit-weight sum. Zero initialization is required by the authors to avoid training volatility (§5).

### Training and inference infrastructure

- **Cross-stage caching (§4.1):** a pipeline stage retains previously received block representations and later receives only the incremental history. With $`P`$ physical stages and $`V`$ virtual stages, the reported peak per-transition communication scaling falls from $`O(PV)`$ to $`O(P)`$. Measured end-to-end training overhead under pipeline parallelism is **less than 4%**; without it, the authors describe overhead as negligible (pp. 6–7).
- **Two-phase inference (§4.2, Algorithm 1):** batch the fixed pseudo-queries in a block against preceding representations, then process the evolving intra-block sum sequentially. Online softmax merges these contributions exactly; batching the earlier-source lookups does not remove the sequential layer computations. The reported inference latency overhead is **less than 2% on typical inference workloads** (pp. 7–8).
- **Long-context prefill (§4.2):** sequence-shard cached representations over tensor-parallel devices and integrate the merge with their communication path. For the report's **128K-token, 8-block** example, it states **15 GB**, reduced to **roughly 1.9 GB per device** and **under 0.3 GB per device** with chunked prefill, e.g. **16K** chunks (p. 8). These are the stated example costs, not universal memory guarantees.
- **Appendix B (p. 21):** scheduling Full AttnRes in groups batches reads but keeps individual layer sources; it does **not** turn the architecture into Block AttnRes. With $`S=L/N`$, the derivation gives per-layer reads $`(S+N-2)d`$, writes $`2d`$, and total I/O $`(S+N)d`$, excluding the layer transformation's internal I/O. Table 1's typical setting $`L=128`$, $`N=8`$, $`S=16`$, $`m=4`$ gives residual-mechanism I/O **3d** for standard residuals, **34d** for mHC, **24d** for Full AttnRes and **5.5d** for Block AttnRes (pp. 8, 21).

### Experimental model and training recipe

The host model follows Kimi Linear, interleaving Kimi Delta Attention (**KDA**) and Multi-Head Latent Attention (**MLA**) in a **3:1** ratio, each followed by an MoE feed-forward layer. The report says the residual mechanism is the only architectural modification; depth, hidden dimensions, expert routing and MLP structure are unchanged (§5).

The main model has **27 Transformer blocks (54 layers)**, **8 out of 256 routed experts plus 1 shared expert**, **48B total / 3B activated parameters**, and **6 layers per AttnRes block**: **9 blocks plus the embedding**, hence **10 depth-wise sources**. Pretraining uses a **4096-token** window, Muon, a WSD schedule and an **8M-token** global batch. A **1T-token** phase is followed by **approximately 400B** high-quality tokens; afterward sequence length extends to **32K tokens** (§5.2, p. 9). Figure 5 analyzes the **1T-token** training phase, whereas Table 3 compares models after the reported pretraining recipe; these are different evidence scopes.

## Results

### Scaling experiments: selected columns from Table 2

All scaling runs use **8192-token** context. Activated parameter counts exclude embeddings. Within each size group the baseline-selected hyperparameters are shared across variants (§5.1; Table 2, p. 9). The table below preserves the reported values; omitted configuration columns remain in the original.

| Activated parameters | Training tokens | Baseline loss | Block AttnRes loss | Full AttnRes loss | mHC(-lite) loss |
|---|---|---|---|---|---|
| 194M | 38.7B | 1.931 | 1.909 | 1.899 | 1.906 |
| 241M | 45.4B | 1.895 | 1.875 | 1.874 | 1.869 |
| 296M | 62.1B | 1.829 | 1.809 | 1.804 | 1.807 |
| 436M | 87.9B | 1.766 | 1.746 | 1.737 | 1.747 |
| 528M | 119.0B | 1.719 | 1.693 | 1.692 | 1.694 |

The fitted curves are baseline $`\mathcal{L}=1.891\times C^{-0.057}`$, Block $`\mathcal{L}=1.870\times C^{-0.058}`$, and Full $`\mathcal{L}=1.865\times C^{-0.057}`$, where $`C`$ is compute in PFLOP/s-days (§5.1; $`\mathcal{L}`$ distinguishes loss from the depth symbol $`L`$ used above). At **5.6 PFLOP/s-days**, the fitted comparison gives **1.692** versus **1.714**, described as a **1.25× compute advantage** (pp. 8–9). These fitted values are not the measured final-row values. Table 2 also prevents a universal “Full beats mHC” reading: at **241M**, mHC(-lite)'s **1.869** is lower than Full's **1.874** despite the surrounding broad prose comparison.

### Main-model downstream scores: Table 3, p. 10

Both columns follow the same reported pretraining recipe and Kimi Linear evaluation protocol. Benchmark labels and numbers below match the printed table; §5.2's list calls the MMLU-Pro evaluation **MMLU-Pro Hard** and its prose calls the Math result **Minerva Math**.

| Benchmark | Baseline | AttnRes |
|---|---|---|
| MMLU | 73.5 | 74.6 |
| MMLU-Pro | 52.2 | 52.2 |
| GPQA-Diamond | 36.9 | 44.4 |
| BBH | 76.3 | 78.0 |
| ARC-Challenge | 64.6 | 65.7 |
| HellaSwag | 83.2 | 83.4 |
| TriviaQA | 69.9 | 71.8 |
| GSM8K | 81.7 | 82.4 |
| MGSM | 64.9 | 66.1 |
| Math | 53.5 | 57.1 |
| CMath | 84.7 | 85.1 |
| HumanEval | 59.1 | 62.2 |
| MBPP | 72.0 | 73.9 |
| CMMLU | 82.0 | 82.9 |
| C-Eval | 79.6 | 82.5 |

Thus the table shows **matching or better** scores, with a tie on MMLU-Pro, rather than a strict increase on every task. The authors highlight multi-step reasoning and code improvements and hypothesize a benefit from better depth-wise information flow; that interpretation is not a separately established causal mechanism.

### Component ablations: Table 4, pp. 11–12

These share hyperparameters and compute budget in the **16-head** scaling configuration. Table 4's caption calls it a “16-layer model”, while Table 2 lists **16 Transformer blocks** and the report's notation counts attention and MLP separately. This naming mismatch is retained as a source ambiguity; it is not silently converted into a different experiment.

| Variant | Validation loss |
|---|---|
| Baseline (PreNorm) | 1.766 |
| DenseFormer | 1.767 |
| mHC | 1.747 |
| Full AttnRes | 1.737 |
| Full, input-dependent query | 1.731 |
| Full, input-independent mixing | 1.749 |
| Full, sigmoid | 1.741 |
| Full, without RMSNorm | 1.743 |
| Sliding-window aggregation, embedding plus 8 recent outputs | 1.764 |
| Block AttnRes, S = 4 | 1.746 |
| Block, multihead H = 16 | 1.752 |
| Block, without RMSNorm | 1.750 |

An input-dependent query improves loss but adds a $`d\times d`$ projection per layer and sequential memory access during decoding, explaining the default fixed learned query. Removing key normalization or competitive softmax worsens the tested loss. The sliding-window comparison supports retaining distant history through summaries rather than only recent individual outputs (§5.3).

### Architecture and learned-weight analysis

At fixed compute **approximately $`6.5\times10^{19}`$ FLOPs** and **approximately $`2.3\times10^8`$ active parameters**, the **25-configuration** sweep reports lower AttnRes loss in every configuration, by **0.019–0.063**. The optimum shifts from $`d_{\mathrm{model}}/L_b\approx60`$ with **1.847** to approximately **45** with **1.802**, suggesting a preference for deeper, narrower models under that budget. The authors explicitly caution that this is **not directly a deployment recommendation**, because extra depth raises sequential inference latency (§5.4.1, pp. 12–13).

Figure 5 reports more bounded output magnitudes and more uniform gradient magnitudes during the main model's 1T-token phase. Figure 8's token-averaged weights show locality, retained embedding weight and selective longer-range connections; the block version preserves these patterns (§5.4.2). Averaging over tokens summarizes the weights; it does not make the mechanism input-independent.

## Figures

**[figure-extract-deferred]** No tracked image crops are embedded. The inventory below paraphrases the verbatim captions in the safe extract; it makes no claim about unread pixel values. Key equations and Tables 2–4 were additionally inspected in safe page renders. Source: Kimi Team / Chen et al. (2026), *Attention Residuals*, Figures 1–9, Tables 1–5 and Algorithm 1.

- **Figure 1 (p. 1):** overview of standard residuals, Full AttnRes and Block AttnRes.
- **Figure 2 (p. 5):** PyTorch-style pseudocode maintaining completed blocks and the current partial sum; code is source material, not executed here.
- **Figure 3 (p. 6):** cache-based communication example with physical ranks and virtual stages, transmitting incremental blocks.
- **Figure 4 (p. 9):** fitted scaling curves comparing baseline, full and block variants.
- **Figure 5 (p. 10):** validation loss, output magnitude and gradient magnitude during training.
- **Figure 6 (p. 11):** validation loss as block size changes.
- **Figure 7 (p. 12):** fixed-budget depth/width/head sweep; cell values are validation losses.
- **Figure 8 (p. 13):** token-averaged depth-attention distributions before attention and MLP sublayers.
- **Figure 9 (p. 15):** structured depth-mixing matrices; the caption specifies **unnormalized** AttnRes scores, not final attention probabilities.
- **Tables 1–5:** residual I/O (p. 8), scaling configuration/loss (p. 9), downstream scores (p. 10), component ablation (p. 11), and residual-mechanism taxonomy (p. 14). Results transcribes selected columns of Table 2 and the score/loss columns of Tables 3–4.
- **Algorithm 1 (p. 7):** batched inter-block attention followed by sequential intra-block attention and an online-softmax merge.

## Key innovation

The conceptual change is **content-dependent selection across depth** instead of fixed accumulation. The practical change is **block-level storage plus caching and batched inference lookups**, retaining most of the tested full variant's gains while reducing the extra costs under large-scale execution. These are separate contributions: the scheduling optimization in Appendix B can accelerate Full AttnRes without changing its sources into block summaries.

The structured-matrix analysis (§6.2; Table 5) casts older residual recurrences as depth-wise linear-attention forms and AttnRes as softmax attention over depth. This is the authors' formal perspective; it does not claim that an ordinary residual layer performs sequence self-attention or that the theory proves universal performance gains.

## Lineage

**Grew out of**

- [Bahdanau attention](src-bahdanau-attention-2014.md) (`bahdanau2015neural`; idea). For: Attention Residuals (AttnRes), with its scalable variant Block AttnRes: softmax attention over the outputs of preceding layers in place of the fixed residual sum. Kept: Attention: each step draws on all earlier steps, with weights that depend on the data, instead of relying on one running summary. Changed: Attention runs over the layers of a network instead of over the positions of a text. “For sequence modeling, the Transformer improved upon RNNs by replacing recurrence with attention \[3, 52\], allowing each position to selectively access all previous positions with data-dependent weights. We propose the same methodology for depth” (PDF p. 3)
- [ResNet](src-resnet-2015.md) (`he2016resnet`; method). For: AttnRes. Kept: every layer's input is built from the sum of the outputs of earlier layers; plain residual sums remain inside the blocks of Block AttnRes. Changed: fixed unit weights replaced by learned, input-dependent softmax attention weights over earlier layer outputs. “Standard residual connections \[12\] are the de facto building block of modern LLMs” (PDF p. 2)
- [Transformer](src-transformer-2017.md) (`vaswani2017attention`; idea). For: AttnRes. Kept: replacing a recurrence that compresses the past into one state by softmax attention over all earlier states. Changed: applied over the layers of a network instead of the positions of a sequence; one learned query vector per layer. “For sequence modeling, the Transformer improved upon RNNs by replacing recurrence with attention \[3, 52\], allowing each position to selectively access all previous positions with data-dependent weights. We propose the same methodology for depth” (PDF p. 3)
- Milakov, 2018, Online normalizer calculation for softmax (`milakov2018softmax`; method; no page here). For: System optimisations for Block AttnRes. Kept: computing a softmax in pieces whose results can be merged exactly. Changed: used to merge attention over finished blocks with attention inside the current block. “a two-phase inference strategy that amortizes cross-block attention via online softmax \[31\]” (PDF p. 2)

**Line of research**

- AttnRes: prior recurrence-based residual variants (Highway, HC/mHC, DDL and others), which the paper says it generalises as a class; the variants stand together in a table and in the analysis, no single one is named as source.

**Source not named**

- cross-stage caching of block representations under pipeline parallelism: no source given.
- Block AttnRes, grouping of layers into blocks: no source given.

**Led to**

- [Kimi K3](src-kimi-k3-2026.md) (method)

## Connections

- [src-bahdanau-attention-2014](src-bahdanau-attention-2014.md) (builds-on) Bahdanau attention: Attention Residuals draw on earlier work on attention for sequences, including Bahdanau attention, and carry the idea over to selecting among outputs from earlier network layers.
- [src-resnet-2015](src-resnet-2015.md) (builds-on) ResNet: Attention Residuals replace the equal-weight sum of earlier layer outputs in ResNet-style residual connections with learned attention weights. The block variant keeps ordinary residual sums within each block.
- [src-transformer-2017](src-transformer-2017.md) (builds-on) Transformer: The Transformer replaced step-by-step processing of a sequence by attention, so that each position can select from all earlier ones. Attention Residuals propose the same for the depth of a network: each layer selects from the outputs of all earlier layers.
- [src-chinchilla-2022](src-chinchilla-2022.md) (uses) Chinchilla: In its scaling experiments, the report uses a power-law fit cited to the Chinchilla paper to relate prediction loss on held-out data to training computation.
- [src-moe-2017](src-moe-2017.md) (uses) Mixture-of-experts layer: The models in which Attention Residuals are tested contain mixture-of-experts layers, in which only a few of many specialised sub-networks work on each input. The paper leaves this part of the design unchanged.
- [src-scaling-laws-2020](src-scaling-laws-2020.md) (uses) Scaling laws for neural language models: The report trains models of several sizes and fits a power law linking prediction loss on held-out data to training computation. It cites Scaling Laws for Neural Language Models for the fit.
- [attention](../concepts/attention.md) (applies) Attention: Attention Residuals apply attention across network layers, using learned weights that depend on the input to combine outputs from earlier layers.
- [residual-connection](../concepts/residual-connection.md) (applies) Residual connection: The paper redesigns the residual connection. The standard form adds up the results of all layers with equal, fixed weights; the proposed form learns how much weight each earlier layer should get.
- [softmax](../concepts/softmax.md) (applies) Softmax: Softmax turns the scores that a layer gives to the outputs of earlier layers into weights that add up to one. Because the sources compete for weight, the choice among them is sharper; replacing softmax by a sigmoid gave worse results.
- [mixture-of-experts](../concepts/mixture-of-experts.md) (related) Mixture of experts: The model in which the paper tries out its method is a mixture of experts. This part of the design is taken over unchanged; only the connections between the layers are modified.
- [normalization](../concepts/normalization.md) (related) Normalisation: The paper notes that one way of placing normalisation, a rescaling step, lets the numbers inside the network grow without limit. Its own method also uses such a step, so that differences in size do not bias its attention weights.
- [src-kimi-k3-2026](src-kimi-k3-2026.md) (led-to) Kimi K3: A later paper whose core contribution grew out of this one.

## Common confusions

- **PreNorm versus PostNorm.** The dilution argument is stated for **PreNorm**, which the report calls the dominant paradigm: it “restores a clean identity path yet introduces unbounded magnitude growth”. **PostNorm**, which the report cites to Vaswani et al. [52], instead “maintains bounded magnitudes but distorts gradients”, because normalization repeated on the residual path compounds into gradient vanishing at depth (§§1, 7; pp. 2, 16). The linked [Transformer page](src-transformer-2017.md) describes that original post-norm form, $`\text{LayerNorm}(x+\text{Sublayer}(x))`$. So the dilution argument is not a claim about the original Transformer's residual; the report positions AttnRes as avoiding both PreNorm's magnitude growth and PostNorm's repeated scale contraction.
- **Depth attention versus sequence attention.** AttnRes mixes earlier-layer sources for one token; it coexists with the model's KDA/MLA sequence mixing.
- **Input-dependent weights versus input-dependent query.** The default query is a learned vector; input-dependent keys still make the weights dynamic. Projecting the query from hidden state is a separate ablation.
- **RMS-normalized keys versus normalized values.** The scorer normalizes keys; the values in Eqs. 3–4 remain the representations being aggregated.
- **Uniform average versus standard residual sum.** Zero-query initialization gives uniform softmax weights. The usual residual update has unit coefficients, with different overall scaling.
- **A Transformer block versus an AttnRes block.** The first contains attention and MLP; the second groups multiple such individual sublayers for depth aggregation. The main model uses 27 of the first and 9 of the second.
- **Full inference scheduling versus Block architecture.** Grouped scheduling does not compress Full AttnRes's individual sources (Appendix B).
- **Depth histories versus conversation memory.** Stored block representations are model-internal depth sources, not a retrieval database of earlier user conversations.
- **Compute-equivalent loss versus guaranteed savings.** The 1.25× statement comes from fitted scaling curves in the tested compute range; reported wall-clock overhead and deployment latency are separate quantities.
- **A deeper optimum versus a deployment prescription.** The architecture sweep fixes its training budget and expressly retains the sequential-latency trade-off.

## Glossary terms

- **Pseudo-query:** the layer-specific learned vector $`w_l`$ used to score earlier depth representations.
- **Depth source:** an embedding, earlier-layer output, completed block sum, or current-block partial sum available to the aggregation.
- **PreNorm dilution:** the report's term for diminishing relative layer contributions under PreNorm, where unweighted residual accumulation makes hidden-state magnitudes grow as $`O(L)`$ with depth.
- **Block representation:** the sum of transformation outputs within an AttnRes block.
- **Inter-block attention:** selection across completed block representations and the embedding.
- **Intra-block partial sum:** the evolving sum of outputs already computed in the current block.
- **Online-softmax merge:** combining attention contributions and their normalization statistics while preserving equivalence to joint attention.
- **Depth mixing matrix:** the report's matrix of effective earlier-source weights; §6.2 uses semiseparable structure to compare recurrences with direct access.

## Quotes

- “the pseudo-query $`w_l`$ is a learned parameter decoupled from the layer's forward computation” (§3.1, p. 4; mathematical typography normalized).
- “this preference for depth does not directly translate to a deployment recommendation” (§5.4.1, p. 13).

## Open Questions

- **Complexity wording:** §3.2 states block computation as $`O(N^2)`$, while §7 states $`O(LN)`$ and the method applies aggregation to each layer. The report does not fully reconcile those accounting conventions; this page avoids equating them.
- **Model-count wording:** Table 4/Figure 6 say “16-layer”, while the scaling configuration and Figure 8 distinguish Transformer blocks from individual attention/MLP layers. Which count was intended in each caption?
- **Generalization:** The experiments cover specific language-model configurations, budgets and kernels. The future directions the authors name are narrower: finer-grained block sizes or Full AttnRes as future hardware alleviates memory constraints (§5.3, p. 11; Conclusion, p. 16), future interconnect improvements that would make Full AttnRes's $`O(Ld)`$ communication practical (§3.1, p. 4), and “more expressive yet memory-efficient (e.g. linear-complexity) alternatives” to softmax depth attention (§6.1, p. 14). These are stated directions, not verified improvements.
- **Benchmark evidence:** Table 3 supplies point scores without per-row uncertainty estimates or repeated-seed results. This page does not infer statistical uncertainty, independent replication or clinical benefit.
- **Hardware scope:** The report gives bounded overhead claims and illustrative prefill costs, but “typical inference workloads” is not a complete deployment workload/hardware specification.
