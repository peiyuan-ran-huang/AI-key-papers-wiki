---
title: "Kimi K3: Open Frontier Intelligence"
type: source
tags: [LLM, MoE, NLP, multimodal, long-context, linear-attention, hybrid-attention, reinforcement-learning, agents, open-weights, technical-report]
created: 2026-09-25
last_updated: 2026-12-26
status: cross-verified
sources: [kimiteam2026k3]
audit_scope: facts-and-teaching
audited_on: 2026-11-02
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-02
citation_key: kimiteam2026k3   # the p.1 byline names only the corporate "Kimi Team"; arXiv lists "Kimi Team" first, followed by individual contributors. The corporate name is used as the surname token, the way the paper cites its own team's reports ("Kimi Team. Kimi K2: Open Agentic Intelligence", ref. [59]). Appendix A lists contributors "in alphabetical order based on their last names", so its first name is NOT a first author and was not used.
arxiv_id: "2607.24653"
url: "https://github.com/MoonshotAI/Kimi-K3"
year: 2026
category: multimodal   # the paper calls K3 "a native multimodal Mixture-of-Experts model" (§1) and says it "is natively multimodal: text, images, and videos are processed by a single shared backbone" (§2.4), with language and vision "jointly optimized from the start of training" (§3.3) and a separate vision benchmark block (Table 2). Against: arXiv primary class is cs.CL, most reported benchmarks are text, coding or agentic, and the intake filed it `nlp` provisionally. Contested; `nlp` is the live alternative.
architecture_family: hybrid   # the backbone mixes two sequence-mixing families: 69 Kimi Delta Attention layers (a gated delta-rule linear recurrence) and 24 Gated MLA (softmax-attention) layers (Table 1, "Hybrid KDA–MLA"), with a ViT vision encoder at the input.
paradigm: multimodal   # the report describes "a native multimodal training strategy in which language and vision are jointly optimized from the start of training" (§3.3). Alternatives: `self-supervised` (pre-training is a single next-token prediction objective: "visual and textual tokens are interleaved within a single next-token prediction objective", §3.3) and `reinforcement-learning` (post-training "highlights reinforcement learning", Abstract). The enum admits one value.
key_innovation: "A 2.8T-parameter open-weight native multimodal Mixture-of-Experts model (104B activated, 1M-token context) whose backbone combines Kimi Delta Attention in a 3:1 hybrid with Gated MLA, Attention Residuals across depth, and a Stable LatentMoE with 16 of 896 routed experts per token, which the report credits, together with refined training and data recipes, with an approximately 2.5x improvement in overall scaling efficiency over Kimi K2."
lineage: [kimiteam2025kimik2, zhang2025kimilinear, kimiteam2025kimik15, elango2026latentmoe, chen2026attnres, kimiteam2026kimik25]
task: language-modeling
venue: "Moonshot AI technical report. This page is built from the GitHub-hosted PDF (raw/papers/src-kimi-k3-2026.pdf: 47 pp., pdfTeX, created 2026-07-28, 1,795,077 bytes). The same title is on arXiv as 2607.24653 (v1 27 Jul 2026, 1,724 KB; v2 7 Aug 2026, 1,042 KB; cs.CL; first author 'Kimi Team'); only the arXiv v2 abstract was compared with the in-hand PDF (it matches in substance), and the body of neither arXiv version was checked against it. No peer-reviewed version of record was found as of 2026-09-25 (the arXiv record carries no journal reference)."
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Kimi K3: Open Frontier Intelligence (2026)

## TL;DR
Kimi K3 is Moonshot AI's open-weight large language model with built-in vision: a Mixture-of-Experts (MoE) network with 2.8 trillion parameters in total, of which about 104 billion are used for each token, and a context window of one million tokens. Its backbone mixes a cheap recurrent form of attention (Kimi Delta Attention) with periodic full attention, lets each layer look back selectively at earlier 12-layer blocks (Attention Residuals), and spreads each token over 16 of 896 small experts. After pre-training it is trained with reinforcement learning on coding, agentic and general tasks at several "reasoning-effort" levels. The report says that while its "overall performance still trails" Claude Fable 5 and GPT-5.6 Sol, it "consistently outperforms other open and proprietary models evaluated in our suite", and it releases the full weights.

## 🎓 For the newcomer
- **Intuition.** A large language model predicts the next token from everything before it. Two things get expensive as models and inputs grow: the model's size, and the cost of looking back over a very long input. K3 attacks both. For size, it is a *Mixture-of-Experts*: the network holds 896 small "expert" sub-networks per layer, but a router sends each token to only 16 of them (plus 2 always-on shared experts), so most of the 2.8T parameters sit idle for any one token. For long inputs, three of every four attention layers are *Kimi Delta Attention* (KDA), which keeps a fixed-size running memory instead of re-reading every earlier token; the fourth layer is full (global) softmax attention (Gated MLA), so the model can still connect any two distant tokens. A third idea, *Attention Residuals*, changes how information flows up through the layers: instead of simply adding every layer's output onto one running total, each layer takes a weighted mix of what came before (the token embedding, each completed earlier block and the running sum of its own block; here a "block" is an AttnRes block of 12 consecutive layers (a layer here is one attention layer with its MoE feed-forward network), not the 4-layer unit of three KDA layers and one full-attention layer described above), with softmax weights that score each of those earlier outputs against a learned query vector; because the earlier outputs depend on the input, the weights change with the input rather than being fixed numbers. Images and video go through the same backbone as text from the first training step, which is what the report means by "native" vision. Finally, reinforcement learning teaches the model to carry out long tasks with many tool calls.
- **Prerequisites.** [The Transformer](src-transformer-2017.md) and [self-attention](../concepts/self-attention.md) (each token weighs every token of the same sequence, itself included; in a next-token model like K3 it is masked, so a token sees only itself and earlier tokens; its cost grows with input length); [softmax](../concepts/softmax.md) (how attention weights are normalised); [the sparsely-gated Mixture-of-Experts layer](src-moe-2017.md) (routing each token to a few experts); [residual connections](src-resnet-2015.md) (adding a layer's input to its output, which [Attention Residuals (AttnRes)](src-attnres-2026.md) replaces with input-dependent softmax weights over earlier layers, computed from a learned query); [language models](../concepts/language-model.md) and [self-supervised pre-training](../concepts/self-supervised-learning.md) by next-token prediction; [scaling laws](src-scaling-laws-2020.md) (the fitted relationship between compute and loss that the "2.5×" claim is stated in); [reinforcement learning after pre-training](src-instructgpt-2022.md); [vision-language pre-training](../concepts/vision-language-pretraining.md).
- **Analogy (this is an analogy, not an identity).** Think of a large referral network. Every patient (token) is seen by two general practitioners (the shared experts) and is referred to 16 of 896 specialists (routed experts), chosen by a triage rule (the router). The network employs a huge number of clinicians, but any one patient uses only a small fraction of them, so the cost per patient stays manageable. The report's Quantile Balancing is like setting each clinic's referral threshold so that every clinic gets its target caseload, rather than letting a few popular clinics be overwhelmed and others sit empty. Kimi Delta Attention is like a running patient summary that is updated at each visit (fixed size, cheap to carry forward), while the periodic full-attention layers are like a full chart review that can pull up any earlier note. The analogy breaks in several places: the "specialists" are learned matrices with no fixed specialty, the router is trained jointly with them, and the running summary is overwritten by a learned rule, not written by a clinician.
- **Why it mattered.** The report presents K3 as a bid to close the gap between open-weight and the strongest proprietary models by scaling the pre-trained model itself, not only test-time reasoning; its introduction says many recent open models "remain within or slightly above the 1T-class parameter regime". It calls K3 "the world’s first open 3T-class model" (§8; this is the report's own claim, not checked here). For a health-data reader, the practical point is that the weights are released, so a model of this class could in principle be run inside an institution's own infrastructure; the report itself says nothing about clinical use.

## Background
The introduction frames two axes of scaling: investing more computation before deployment "by training larger models on more data [55, 46]" (refs [55] Kaplan et al., [46] Hoffmann et al.), and test-time computation through reasoning models and reinforcement learning (OpenAI o-series, Anthropic extended thinking, DeepSeek-R1 [41], Kimi K1.5 [119], and the Kimi K2.5 Agent Swarm [60]). It argues that "while the open-source model ecosystem has advanced rapidly on the second axis, it has progressed slowly on the first: many recent models remain within or slightly above the 1T-class parameter regime", and that open-source progress "risks converging while the gap to the strongest proprietary systems widens". K3 therefore pursues "both scaling axes together to the frontier: scaling the pre-trained foundation to unprecedented 3T-class parameters while scaling reinforcement learning, reasoning effort, and long-horizon interaction at 1M context length."

The immediate predecessors are the team's own models: Kimi K2 [59] (the comparison point for the scaling-efficiency claim, and the source of the Muon optimizer setup and weight-clipping mechanism), Kimi K2.5 [60] (vision pathway, vision data taxonomy, RL algorithm), and Kimi Linear [64] (where Kimi Delta Attention and the KDA/MLA hybrid design come from). Kimi Delta Attention "extends the delta-rule recurrence [106, 139] with a channel-wise forget gate [64]"; Multi-head Latent Attention (MLA) was "introduced in DeepSeek-V2 [28]"; LatentMoE is ref. [32]; the shared/routed-expert layout follows DeepSeekMoE [23].

## Method

### Architecture (§2)
The design goal is to "scale information flow along three complementary dimensions: sequence length, network depth, and model width".

**Hybrid attention (§2.1).** "Each block contains 3 KDA layers followed by 1 Gated MLA layer, giving a 3:1 mixing ratio", repeated through the backbone, with "An additional Gated MLA layer is placed at the end of the backbone, ensuring that the final layer always performs global attention." Table 1 gives the result as 69 KDA + 24 MLA layers (93 layers).

- *Kimi Delta Attention.* For one head with query/key $`q_t, k_t \in \mathbb{R}^{d_k}`$, value $`v_t \in \mathbb{R}^{d_v}`$ and recurrent state $`S_t \in \mathbb{R}^{d_k \times d_v}`$, KDA "applies channel-wise decay before the delta-rule update" (Eq. 1): $`S_t = (I - \beta_t k_t k_t^\top)\,\mathrm{Diag}(\alpha_t)\,S_{t-1} + \beta_t k_t v_t^\top`$, $`\tilde o_t = S_t^\top q_t`$, where $`\alpha_t \in (0,1)^{d_k}`$ is "the channel-wise one-step retention factor" and $`\beta_t \in (0,1)`$ "controls the delta-rule write strength". Training uses Kimi Linear's chunkwise-parallel form (recurrent across chunks, parallel within a chunk).
- *K3's two changes to KDA.* (1) **Lower-bounded decay.** Kimi Linear's negative-Softplus log-decay is unbounded, so the reciprocal cumulative decay in the chunkwise form "can grow without bound and overflow in finite precision". K3 "instead uses a scaled sigmoid to bound the log-decay from below" (Eq. 5): $`g_t^h = g_{\min}\,\mathrm{Sigmoid}(e^{A_h} z_t^h) \in (g_{\min}, 0)^{d_k}`$, with $`g_{\min} = -5`$ fixed (§2.1.1). The report states that every retention factor then exceeds $`e^{-5} \approx 6.7 \times 10^{-3}`$ and that "the cumulative log-decay over a 16-token tile lies in (−80, 0)", which keeps the rescaling within the BF16 range and "allows both diagonal and off-diagonal tiles to use dense Tensor Core matrix multiplications". (2) **Full-rank gate.** The output gate changes "from the low-rank parameterization used by Kimi Linear [64] to an input-dependent full-rank projection" (Eq. 6).
- *Gated MLA.* MLA "compresses the key–value representation of each token into a low-dimensional latent vector" to reduce the KV cache. "Unlike Kimi K2 and Kimi K2.5, Kimi K3 follows the hybrid design of Kimi Linear [64] and applies No Position Encoding (NoPE) to all MLA layers"; the KDA layers provide "position-sensitive and recency-aware sequence mixing". MLA also gets a full-rank, input-dependent, channel-wise output gate (Eq. 7), and the attention output is kept in FP32 during training, following ref. [99], to correct biased rounding in flash attention.

**Attention Residuals (§2.2).** "Standard residual connections [44] compress all prior information into a single state" ($`h_l`$) "over depth"; AttnRes [58] "applies the same methodology to depth: each layer selectively retrieves representations from all preceding layers rather than accumulating them uniformly." Each layer has a learnable pseudo-query $`w_l`$ and attends, with a softmax over $`q^\top \mathrm{RMSNorm}(k)`$, to the embedding and earlier layer outputs (Eqs. 8–9). To cut memory, **Block AttnRes** sums layer outputs within a block and attends over block-level representations only, dropping memory and communication overhead from $`O(Ld)`$ to $`O(Nd)`$. "Empirically, N ≈ 8 recovers most of the benefit across model scales [58]; for Kimi K3, we partition its layers into 8 blocks with 12-layer size, giving a partial final block and 9 total blocks when counting the embedding layer."

**Stable LatentMoE (§2.3).** LatentMoE [32] lets routed experts "operate in a compact latent space of width ℓ" while shared experts keep a full-width path. "This enables Kimi K3 to scale channel mixing to 896 routed experts with 16 active experts per token, corresponding to a sparsity of 56." At this sparsity and scale the vanilla design showed "exploding internal activations in the routed branch", and balancing nearly $`10^3`$ experts exceeds the regime where existing bias updates behave well. Three fixes:
- **Normalized LatentMoE (§2.3.1):** an RMSNorm between expert aggregation and the up-projection, $`y = \sum_{j=1}^{N_s} E_j^{\text{shared}}(x) + W^{\uparrow}\,\mathrm{RMSNorm}(u)`$ (Eq. 11), with $`N_s = 2`$ shared experts in every layer. "Beyond stabilizing training, the additional RMSNorm consistently improves validation loss and downstream benchmarks."
- **SiTU-GLU (§2.3.2):** because "both multiplicative factors in SwiGLU are unbounded", the report proposes Sigmoid Tanh Unit GLU, which applies the smooth cap $`\beta \tanh(x/\beta)`$ to the linear factor of the Swish gate and to the up branch (Eq. 12), with "β1 = 4 for the gate branch and β2 = 25 for the up branch", giving the bound $`\|\text{SiTU-GLU}(x)\|_\infty \le \beta_1\beta_2 = 100`$ (App. B, Eq. 19). It "matches SwiGLU to first order around the origin" and recovers SwiGLU as β1, β2 → ∞.
- **Quantile Balancing (§2.3.3, App. C–D):** K3 "adopts auxiliary-loss-free routing [30]", balancing load with an expert-specific bias $`b_j`$ added to the router score only for Top-k selection. Instead of the original small sign-step bias update, QB "sets each expert bias from the router-score quantile that matches its target load [112]": with target load $`q = mk/n`$, the new bias is $`-\mathrm{quantile}_{1-k/n}`$ of the margins $`s_{:,j} - \alpha^{(t)}`$, then mean-centred (Eq. 14). The update takes effect only on the next step, and "The final bias is frozen at inference." App. C derives it as exact coordinate minimisation of the dual of a maximum-score balanced assignment, and notes that a SignSGD step on the same objective recovers the auxiliary-loss-free sign update. In practice the quantile is read from a per-expert histogram pooled by one all-reduce; with B = 1000 bins the estimation error is at most a few $`10^{-3}`$, and "we observe no measurable residual load imbalance" (App. D).

**Native vision (§2.4).** "Kimi K3 is natively multimodal: text, images, and videos are processed by a single shared backbone within one context, with no post-hoc modality-alignment stage." The vision encoder, MoonViT-V2, is trained "entirely from scratch with next-token prediction" rather than initialised from a contrastive model such as SigLIP, chiefly "for training stability": the SigLIP-initialised MoonViT-3D "shows persistently higher gradient norms with frequent spikes" (Fig. 6). The report finds "MoonViT-V2 matches the SigLIP-initialized baseline across vision evaluations, indicating that contrastive pre-training is unnecessary as an initialization for multimodal language models at scale." MoonViT-V2 is "a 27-layer vision transformer with roughly 0.4B parameters" (Table 1: 401M, patch size 14, 12 heads); images and videos share parameters, and a 2 × 2 pixel-shuffle "reduces the number of visual tokens by a factor of four, keeping inputs of up to 3584 × 3584 pixels affordable within the 1M-token context."

**Per-Head Muon (§2.5).** "Following Kimi K2, Kimi K3 adopts Muon [54] as the optimizer for its matrix parameters"; for attention projections the momentum is orthogonalised per head rather than for the whole matrix, which "yields more balanced learning dynamics across heads and improves training stability at larger scales".

**Table 1 — Architectural comparison** (transcribed from the rendered p.11; the `pdftotext -layout` extract of this table is column-shifted and was not used):

| | Kimi K2 | Kimi K3 | Δ |
|---|---|---|---|
| Architecture | MoE | MoE | – |
| #Layers | 61 | 93 | ↑ 52% |
| Total Parameters | 1.04T | 2.78T | ↑ 167% |
| Activated Parameters | 32.6B | 104.2B | ↑ 220% |
| Hidden Dimension | 7,168 | 7,168 | = |
| Latent MoE Dimension | – | 3584 (0.5×) | – |
| MoE Hidden Dimension per Expert | 2,048 | 3,072 | ↑ 50% |
| Routed Experts | 384 | 896 | ↑ 133% |
| Experts Active per Token | 8 | 16 | ↑ 100% |
| Shared Experts | 1 | 2 | ↑ 100% |
| Attention Heads | 64 | 96 | ↑ 50% |
| Number of Dense Layers | 1 | 1 | = |
| Vocabulary Size | 160K | 160K | = |
| Training Context Length | 128K | 1M | 8× |
| Attention Mechanism | MLA | Hybrid KDA–MLA | – |
| Activation Function | SwiGLU | SiTU-GLU | – |
| Attention-Layer Composition | 61 MLA | 69 KDA + 24 MLA | – |
| Number of MTP Layers | 1 layer | 1 layer | = |
| Total Parameters of ViT | - | 401M | - |
| #ViT Layers | - | 27 layers | - |
| Patch Size of ViT | - | 14 | - |
| #Attention Heads of ViT | - | 12 | - |

The report gives the size both as "2.8T parameter" / "104 billion activated parameters" (Abstract) and as 2.78T / 104.2B (Table 1); both are quoted as written. The report's "3T-class" is a size class (the model has 2.78T parameters), not a separate count.

### Pre-training (§3)
- **Data (§3.1).** A curated corpus over "four primary text domains—Web Text, Code, Mathematics, and Knowledge—together with a large-scale vision corpus" (captions, interleaved image–text, OCR, perception, video, visual coding). Pipelines "build on those developed for Kimi K2 [59] and refined in Kimi K2.5 [60]"; knowledge and mathematics corpora are rephrased following K2's recipe; programmatic multimodal data couple code with rendered visuals "including SVG, 3D assets, Webpage, Game, and CAD schematics". **The report does not state a total pre-training token count**: listing every number-plus-"tokens" phrase in the full text (such as "8k tokens", "400K tokens" and "1M tokens", which shows the search finds such phrases) turns up context lengths, cache sizes and throughputs but no corpus or training total, and "trillion tokens" does not occur; it mentions only a tokens-per-parameter ratio (TPP) retuned by scaling-law studies and a "training-token budget" in its schedule comparison, with no number.
- **Scaling law (§3.2).** Dedicated scaling-law studies retune "the batch size, learning rate, tokens-per-parameter ratio (TPP) and the model shape"; on held-out OOD validation data "these improvements collectively deliver an approximately 2.5× gain in overall scaling efficiency over Kimi K2" (Fig. 7). The study "consistently favors cosine decay over Warmup Stable Decay (WSD)", with the comparison made under independently searched optimal hyperparameters for each schedule.
- **Recipe (§3.3).** "language and vision are jointly optimized from the start of training"; Per-Head Muon with K2's weight-clipping mechanism, QB load balancing, "a cosine learning rate schedule with a 1% linear warmup. Weight decay is set to 0.1 throughout." Pre-training starts at 8k context and is extended to 64k.
- **Long context (§3.4).** With NoPE in the MLA layers, positional information is carried by KDA's gating and decay, so "the model extrapolates directly to 1M-token contexts without any positional-encoding modification". A four-stage curriculum grows the window "from 8K to 64K tokens during pre-training, and from 256K to 1M tokens during the cooldown phase". Long data are cleaned (deduplication, perceptual hashing for video, quality filters), upsampled, and supplemented by synthesised tasks built "by carefully permuting and concatenating multimodal documents and sub-tasks, so that the embedded tasks can be solved only by attending to information scattered across the full 1M-token context."

### Post-training (§4)
- **Pipeline (§4.1).** SFT as a cold start, then RL to build "specialized domain experts at varying reasoning effort", then Multi-Teacher On-Policy Distillation (MOPD) into one model. SFT data are serialised with an "XTML-based chat template" (App. F), and quantisation-aware training with "MXFP4 weights and MXFP8 activations" is applied from SFT onward.
- **RL (§4.1.2).** Three domains — general tasks, general agents, coding agents — crossed with reasoning efforts {low, high, max} "yields a total of nine expert models". Rollouts use a partial-rollout scheme: generation pauses once a fraction λ of the N × K trajectories completes, and paused rollouts resume next iteration; a per-token regularisation lets the policy optimiser tolerate the resulting stale, off-policy data. Reasoning effort is trained by per-problem token budgets: trajectories whose total tokens exceed τ · b0(x) get reward −1, and τ is annealed to obtain high- and low-effort experts. Non-verifiable tasks use an agentic generative reward model with tournament-style binary comparisons and a length-based verbosity control.
- **MOPD (§4.1.3).** The per-token reward is the clipped log-ratio between the chosen teacher expert and the student (Eq. 15). Finer top-k distillation objectives showed "no clear advantage in either convergence speed or final performance in our setting."
- **Deployment-aware training (§4.1.4).** MoE expert weights in MXFP4 with MXFP8 activations, non-expert parts in higher precision, with QAT "throughout the entire post-training stage"; rollout and training share the quantisation scheme. The pre-trained multi-token-prediction layer is fine-tuned into an EAGLE-3-style speculative-decoding draft model, unrolled "for seven steps during training", fusing features from "the 1st, 4th, and final AttnRes blocks", and trained with the LK loss [105] (the negative log of the acceptance rate, Eq. 16).
- **Environments (§4.2).** A "unified white-box RL environment" composes agent harnesses from configurable modules so training is not tied to one harness (it can instantiate Kimi Code, Claude Code, Codex, OpenClaw and Hermes). Tasks come from a knowledge-graph-guided synthesis pipeline, verifiable agentic problems (search, professional work, visual reasoning with a Python sandbox), GPU kernel optimisation (rewards for correctness and speed; "matching it yields a reward of 0.5"; a hacking-detection system penalises strategies "such as CUDA graph replay, input caching, and precision reduction"), personal-assistant tasks in mock apps where "A single rollout may involve up to thousands of tool calls and millions of context tokens", Autonomous Execution Tasks with independent verifiers, and web development.

### Infrastructure (§5)
- **KDA systems (§5.1).** FlashKDA, a CUTLASS-based chunkwise kernel; intra-device SM-level context parallelism for long prefill; and KDA Context Parallelism (KCP), which splits each rank's effect on the recurrent state into a cumulative transition matrix and a locally generated state (Eq. 17), so that "KCP requires only a fixed-size all-gather for recurrent-state synchronization and achieves linear compute scaling". Footnote 2: "The construction builds on DeltaNet context parallelism [143]."
- **Pre-training at 3T class (§5.2).** MoonEP gives every expert-parallel rank exactly S × K tokens using dynamically planned redundant experts; the report proves "a balanced plan always exists with at most E/R redundant experts per rank and that this bound is essentially tight" (App. E). Perfect balance allows zero-copy communication and static shapes. Memory measures include a unified activation manager (recomputation, FP8 quantisation and offload as composable storage policies), a gradient rewrite for MoE "Inspired by SonicMoE [42]", checkpointed Block AttnRes, remote activation offload across pipeline ranks, CPU-offloaded ZeRO-2 gradient shards, and peer-to-peer Muon orthogonalisation. ViT computation is scheduled into pipeline bubbles.
- **1M-context agentic RL (§5.3).** Co-located RL keeps "each 1M-context Kimi K3 RL experiment within a few hundred GPUs"; an external CPU KV-cache pool with write-back retention, an auto-throttling rollout scheduler, and reuse of gradient buffers for reference-model weights. The AgentENV microVM sandbox (Firecracker-based) supports incremental checkpointing with "checkpoint and resume latencies as low as 133 ms and 49 ms", pause/resume (the agent may wait on inference for "as much as 98% of the sandbox lifetime"), fork and snapshot, and "a memory overcommit ratio of up to 6.5×". "Throughout Kimi K3’s training and evaluation, a total of 51,219,741 sandboxes across 1,505,678 images were created."
- **Serving (§5.4).** A KDA-aware prefix cache packs KDA states into the same paged pool as the MLA KV cache and decouples 512-token hash blocks from coarse physical blocks (whose size would otherwise be forced to "1024–6144 tokens"), so "any shared prefix is reusable at any 512-token boundary". Speculative decoding with KDA caches only the draft tokens' projected inputs and replays them on-chip (a design "independently proposed in the concurrent work ReplaySSM [25]"). Fleet scheduling pins sessions to a primary and a secondary cluster by consistent hashing, and uses budget-based admission control because "a typical coding input carries a prefix of 400K tokens but requires a prefill increment of only 4K tokens" and request costs span "roughly three orders of magnitude".

## Results

**Evaluation settings (§6.1.2–6.1.3).** Baselines: Claude Fable 5, GPT-5.6 Sol, Claude Opus 4.8, GPT-5.5 (proprietary) and GLM-5.2 (open weight). "All models are evaluated at maximum reasoning effort, except GPT-5.5, which uses the “xhigh” setting." "The results of Claude Fable 5 include fallback behaviors and the results of GPT-5.6 Sol include potential cyberguards." All K3 evaluations use reasoning effort max and temperature 1.0, with top-p 0.95 for single-step tasks and 1.0 for agentic tasks. Coding models run under Kimi Code, Claude Code or Codex harnesses; on Terminal-Bench 2.1 the best score across harnesses is reported. Other settings stated: DeepSWE reports the v1.1 tasks (K3 "attains 67.3 with the mini-SWE-agent harness" on the official leaderboard); SWE-Marathon uses "an H20-calibrated branch of the official tasks as of July 9, 2026, prior to the final v1.1 release" (GPU-task Docker images, performance gates and reference oracles recalibrated for H20; correctness and anti-cheat validators unchanged), and "Claude Fable 5 hits fallbacks on 35% of the tasks"; PostTrainBench (K3, Claude Fable 5 and GPT-5.6 Sol only) uses the official Harbor implementation, "averaged over three runs on H20 GPUs (instead of H100 in the official setting)"; "FrontierSWE dominance scores are recomputed from raw scores using the official evaluation script as of July 16, 2026"; for WorldVQA, where the report observes "consistent refusal behavior across models", it enforces "an answer via prompt engineering" (Table 2 labels the row "WorldVQA ForceAnswer"); MCP-Atlas uses the 500-task public subset with a 100-turn limit and Gemini 3.1 Pro as judge; AutomationBench uses the 600-task public subset; "For BrowseComp we adopt a context-compaction strategy triggered at 300K tokens; evaluated with the full 1M-token context window and no context management, Kimi K3 achieves 90.4%." Vision scores are averaged over three runs (ZeroBench-main five). Several scores are **cited from third parties** rather than run by the authors: GDPval-AA v2, AA-Briefcase, τ3-Banking, Harvey Lab-AA, APEX-Agents, SciCode, AA-LCR and CritPt from Artificial Analysis "as of July 23, 2026"; CorpFin v2, Finance Agent v2 and Legal Research Bench from Vals AI; Agents' Last Exam from its leaderboard (as of July 23, 2026); Toolathlon-Verified and JobBench from their leaderboards (as of July 24, 2026).

**Table 2 — main comparison** (transcribed from the `pdftotext -raw` text of p.27, checked against the page render; "HLE-Full, MMMU-Pro, CharXiv (RQ), Math-Vision, and ZeroBench" cells give "the scores without and with tool augmentation (general tools for HLE-Full, Python for the vision benchmarks), in that order"; † "On the official Agents’ Last Exam leaderboard, the Claude Fable 5 entry runs at xhigh effort with 40% of tasks annotated as downgraded."):

| Benchmark | Kimi K3 (max) | Claude Fable 5 (max, w/ fallback) | GPT-5.6 Sol (max) | Claude Opus 4.8 (max) | GPT-5.5 (xhigh) | GLM-5.2 (max) |
|---|---|---|---|---|---|---|
| *Reasoning & Knowledge* | | | | | | |
| GPQA Diamond | 93.5 | 92.6 | 94.1 | 91.0 | 93.5 | 91.2 |
| CritPt | 23.4 | 28.6 | 32.3 | 20.9 | 27.1 | 20.9 |
| AA-LCR | 74.7 | 70.0 | 73.7 | 67.7 | 74.3 | 71.3 |
| HLE-Full | 43.5 / 56.0 | 53.3 / 63.0 | 44.5 / 58.0 | 49.8 / 57.9 | 41.4 / 52.2 | - |
| *Coding* | | | | | | |
| DeepSWE | 67.5 | 70.0 | 73.0 | 59.0 | 67.0 | 46.2 |
| ProgramBench | 77.8 | 76.8 | 77.6 | 71.9 | 70.8 | 63.7 |
| Terminal-Bench 2.1 | 88.3 | 88.0 | 88.8 | 84.6 | 83.4 | 82.7 |
| FrontierSWE | 81.2 | 86.6 | 71.3 | 66.7 | 64.9 | 67.3 |
| SWE-Marathon | 42.0 | 35.0 | 39.0 | 40.0 | 14.0 | 13.0 |
| PostTrainBench | 36.6 | 41.4 | 34.6 | 34.1 | 28.4 | 34.3 |
| MLS-Bench-Lite | 48.3 | 49.9 | 46.2 | 42.8 | 35.5 | 40.4 |
| SciCode | 58.7 | 60.2 | 56.1 | 53.5 | 56.1 | 50.5 |
| *Agentic* | | | | | | |
| BrowseComp | 91.2 | 88.0 | 90.4 | 84.3 | 84.4 | - |
| DeepSearchQA (F1) | 95.0 | 94.2 | - | 93.1 | - | - |
| ResearchRubrics | 76.2 | - | 73.8 | 73.5 | 64.0 | 71.1 |
| GDPval-AA v2 (Elo) | 1686 | 1747 | 1736 | 1593 | 1491 | 1510 |
| Toolathlon-Verified | 76.5 | 77.9 | 74.9 | 76.2 | 73.5 | 59.9 |
| MCPMark-Verified | 94.5 | 87.4 | 92.9 | 76.4 | 92.9 | - |
| MCP-Atlas | 84.2 | 84.7 | 83.6 | 83.6 | 82.8 | 82.6 |
| AutomationBench | 30.8 | 29.1 | 29.7 | 27.2 | 22.7 | 12.9 |
| JobBench | 54.3 | 57.4 | 45.4 | 48.4 | 38.3 | 43.4 |
| AA-Briefcase (Elo) | 1548 | 1583 | 1495 | 1354 | 1158 | 1260 |
| Agents’ Last Exam | 28.3 | 25.7† | 29.6 | 27.0 | 26.6 | 20.4 |
| APEX-Agents | 41.0 | 43.3 | 39.9 | 39.4 | 38.5 | 35.6 |
| OfficeQA Pro | 63.3 | 69.9 | 63.2 | 63.9 | 60.9 | 41.4 |
| SpreadsheetBench 2 | 34.8 | 34.7 | 32.4 | 31.6 | 29.1 | 28.1 |
| OSWorld-Verified | 84.8 | 85.0 | 83.0 | 83.4 | 79.0 | - |
| OSWorld 2.0 | 58.3 | 66.1 | 62.6 | 55.7 | 49.5 | - |
| SaaS-Bench | 60.1 | - | 61.4 | 56.1 | 43.8 | - |
| τ3-Banking | 33.4 | 26.8 | 33.0 | 27.6 | 31.3 | 26.8 |
| Harvey Lab-AA | 94.6 | 93.6 | 87.2 | 91.1 | 86.3 | 91.0 |
| CorpFin v2 | 71.6 | 71.8 | 64.4 | 66.7 | 68.4 | 66.1 |
| Finance Agent v2 | 54.4 | 56.3 | 53.8 | 53.9 | 51.8 | 49.7 |
| Legal Research Bench | 44.2 | 49.5 | 48.1 | 43.8 | 40.4 | 31.3 |
| *Vision* | | | | | | |
| WorldVQA ForceAnswer | 51.0 | 56.7 | 41.8 | 39.1 | 38.5 | - |
| OmniDocBench | 91.1 | 89.8 | 85.8 | 87.9 | 89.4 | - |
| PerceptionBench | 58.5 | 57.2 | 59.7 | 47.2 | 55.8 | - |
| Video-MME (w/ sub) | 90.0 | - | 89.5 | 86.0 | 89.3 | - |
| MMVU | 82.1 | - | 81.2 | 79.2 | 81.7 | - |
| BabyVision w/ Python | 85.7 | 90.5 | 88.9 | 81.2 | 83.6 | - |
| MMMU-Pro | 81.6 / 83.4 | 81.2 / 86.5 | 83.0 / 84.6 | 78.9 / 82.7 | 81.2 / 83.2 | - |
| CharXiv (RQ) | 84.8 / 91.3 | 88.9 / 93.5 | 84.6 / 89.1 | 80.5 / 89.9 | 84.1 / 89.0 | - |
| Math-Vision | 94.3 / 97.8 | 94.8 / 98.6 | 95.8 / 97.8 | 86.7 / 97.1 | 92.2 / 96.8 | - |
| ZeroBench-main (pass@5) | 23.0 / 41.0 | 23.0 / 46.0 | 17.0 / 35.0 | 17.0 / 34.0 | 22.0 / 41.0 | - |

(The table's bold/underline marks for best and second-best are not reproduced.) The report's own summary (§6.1.4): K3 "closely trails the strongest proprietary models, Claude Fable 5 and GPT-5.6 Sol, while consistently outperforming Claude Opus 4.8, GPT-5.5, and GLM-5.2 across the benchmark suite." The table itself shows exceptions to "consistently": for example CritPt (K3 23.4 vs GPT-5.5 27.1), HLE-Full (K3 43.5 / 56.0 vs Opus 4.8 49.8 / 57.9), GPQA Diamond (a tie with GPT-5.5 at 93.5) and OfficeQA Pro (63.3 vs Opus 4.8 63.9). The report states the reasoning gap itself: "a gap remains on research-level tasks" (HLE-Full and CritPt), "indicating that research-level reasoning remains a key direction for improvement." Highlights it draws: best ProgramBench score (77.8%); SWE-Marathon 42.0%, "7 points ahead of Claude Fable 5"; FrontierSWE second (81.2%, "as of July 16, 2026") behind Claude Fable 5 (86.6%); state-of-the-art on BrowseComp (91.2%), DeepSearchQA (95.0% F1), ResearchRubrics, MCPMark-Verified, AutomationBench, SpreadsheetBench 2, τ3-Banking and Harvey Lab-AA (best among the Table 2 models; Claude Fable 5 has no ResearchRubrics score and neither GPT model a DeepSearchQA score); third on GDPval-AA v2 and second on AA-Briefcase; Math-Vision 94.3% rising to 97.8% with Python tools; highest OmniDocBench (91.1%).

**In-house benchmarks (§6.2.1, Table 3; from the p.29 render and raw text).** "-" means "scores not yet included in this report". Footnotes: a "13 fallbacks and 1 refusal out of 80 tasks"; b "10 refusals out of 80 tasks"; c "3 refusals out of 80 tasks"; d "Includes 2 tasks that Claude Fable 5 refused to answer"; e "Includes 14 tasks that Claude Fable 5 refused to answer"; f "6 refusals out of 95 tasks"; g "Reported metric is 1−hallucination rate; higher is better."

| Benchmark | Harness | Kimi K3 (max) | Claude Fable 5 (max) | GPT-5.6 Sol (max) | Claude Opus 4.8 (max) | GPT-5.5 (xhigh) | GLM-5.2 (max) |
|---|---|---|---|---|---|---|---|
| *Coding Experience* | | | | | | | |
| Kimi Code Bench 2.0 | Claude Code | 73.7 | 76.9ᵃ | - | 71.7 | - | 64.2 |
| | Kimi Code | 72.9 | - | - | - | 66.0 | - |
| | Codex | - | - | 64.8ᵇ | - | 69.0ᶜ | - |
| Coding Experience | Claude Code | 59.9 | 59.8 | - | 58.0 | - | 53.3 |
| | Kimi Code | 56.6 | - | - | - | - | - |
| | Codex | - | - | 59.3 | - | 56.8 | - |
| *General Agent Experience* | | | | | | | |
| 24/7 ClawBench 2.0 | OpenClaw | 48.3 | 47.4ᵈ | 52.0 | 47.2 | 48.5 | 43.2 |
| MIRA Bench | MIRA | 64.1 | 72.9 | 62.2 | 59.8 | 54.6 | - |
| KAET | Kimi Code | 83.5 | - | 85.4 | 78.7 | 79.7 | 74.7 |
| CLIF Bench | Kimi Code | 52.4 | - | 50.6 | 48.8 | 52.3 | 39.2 |
| Agentic Vision Bench | Kimi Code | 78.3 | 81.1 | 82.9 | 82.8 | 76.9 | - |
| Swarm Bench | Kimi Agent | 76.3 | - | 73.2 | 72.6 | 61.8 | 58.5 |
| Online Experience | Kimi Agent | 77.9 | 74.2ᵉ | 84.0 | 69.4 | 73.7 | 64.0 |
| Deep Research Bench | Kimi Agent | 90.0 | - | 85.3 | 87.2 | 81.9 | 84.0 |
| Finance Bench | N/A | 62.6 | - | 62.7 | 60.7 | 58.4 | 55.4 |
| KWV Bench | N/A | 64.7 | 63.6 | 66.9 | 61.7 | 65.8 | - |
| DECK Bench | N/A | 73.5 | 73.0 | 74.7 | 66.9 | 68.2 | 68.6 |
| Agent Behavior Bench | Kimi Work | 65.0 | 75.5ᶠ | 76.4 | 65.7 | 70.1 | - |
| *Conversational Experience* | | | | | | | |
| Faithfulness ᵍ | N/A | 85.5 | - | 84.8 | 83.6 | 86.5 | 74.8 |
| Chat All-in-One Bench | Kimi Work | 85.2 | 88.0 | 79.0 | 83.8 | 71.8 | - |

The report reads this as strongest on "orchestration- and research-type agency" (Swarm Bench 76.3, Deep Research Bench 90.0), with K3 trailing "mainly on Agent Behavior Bench, MIRA Bench, 24/7 ClawBench 2.0, Agentic Vision Bench, and KWV Bench." These are the developers' own internal benchmarks and are not independently reproducible from the report.

**Kimi Webdev Bench (Table 4).** K3 (max) against Claude Opus 4.8 (max), both under Claude Code, judged blind by experts: Games 55.6% win / 3.7% tie / 40.7% lose (+14.9%); 3D / WebGL / Shader 72.7% / 13.7% / 13.6% (+59.1%); Website / UI Clone 52.6% / 21.1% / 26.3% (+26.3%); Overall 58.6% / 13.8% / 27.6% (+31.0%).

**Cybersecurity (§6.2.2).** Anthropic and OpenAI frontier models "refuse cyber-related tasks", so they are excluded. Tier 1 (vulnerability discovery): of human-reviewed findings "approximately 70% were confirmed as genuine, including 16 previously unknown vulnerabilities across six projects". Tier 2 (exploit development, 36 in-house tasks: 16 user-space, 20 Linux kernel; "roughly 540 expert-hours, or about 15 hours per task on average"): K3 solves "14 of 36 tasks (38.9%) versus 8 of 36 (22.2%) for GLM-5.2", with "10 of the 14" from the user-space track; "On the kernel track, neither model solves three-quarters of the tasks." An independent UK AI Security Institute / NIST CAISI assessment [124] reports K3 ahead of GLM-5.2 on exploit development ("32% vs. 24% on ExploitBench; 17 vs. 11 steps on a 32-step simulated enterprise network") but "trails frontier cyber-capable models on end-to-end exploit completion, achieving arbitrary code execution on 0 of 41 tasks". The report adds: "We regard our evaluation as a lower bound on capability."

**Third-party evaluations (§6.3, Table 5, as of July 23, 2026).**

| Benchmark | Kimi K3 (max) | Claude Fable 5 (max) | GPT-5.6 Sol (max) | Claude Opus 4.8 (max) | GPT-5.5 (xhigh) | GLM-5.2 (max) |
|---|---|---|---|---|---|---|
| *Artificial Analysis* | | | | | | |
| Intelligence Index v4.1 (#4/580) | 57.1 | 59.9 | 58.9 | 55.7 | 55.0 | 51.1 |
| *Vals AI* | | | | | | |
| Vals Index (#2/39) | 74.7 | 75.1 | 73.1 | 70.4 | 68.0 | 65.0 |
| *Arena* | | | | | | |
| WebDev Arena (Elo, #1/99) | 1,678 | 1,634 | 1,630 | 1,565 | 1,507 | 1,592 |
| Text Arena (Elo, #8/200) | 1,486 | 1,507 | 1,485ᵃ | 1,484ᵇ | 1,482ᵇ | 1,469 |
| Agent Arena (#4/37) | 9.1 | 12.7 | 10.1 | 9.8 | 8.8 | 6.5 |

(ᵃ "Text Arena entry is the xhigh variant listed on the leaderboard"; ᵇ "the high variant". "Baseline scores are as reported by each source under its own evaluation setup". "Elo-style scores drift as additional matches accumulate.") The report says K3 ranks "fourth of 580 models — third if GPT-5.6 Sol effort variants are counted as a single entry" on the Intelligence Index, and on WebDev Arena is "the first open model to top this leaderboard".

**Cost (§6.4, Fig. 13).** On Kimi Code Bench 2.0, K3 "is 4.0 points behind Claude Fable 5 at 38% of its cost" (there "costs are measured internally, with Kimi K3 run via Kimi Code, and all other models via Claude Code", so this comparison mixes harnesses); on BrowseComp it attains "the best score (91.2%) at $2.03 per task — half the cost of GPT-5.6 Sol (90.4%)"; on GDPval-AA v2 it "is within 50 Elo of GPT-5.6 Sol at 13% lower cost, and 2.6× cheaper than Claude Fable 5". Costs for other models on BrowseComp are cited from published charts, and for GDPval-AA v2 and AA-Briefcase from Artificial Analysis pricing.

**Case studies (§7).** GPU kernel optimisation with a budget of up to 24 hours per task: K3 reduced "AttnRes latency from 283.6 ms to 114.4 ms", cut "DSA and KDA runtime by 55.1% and 73.6%, respectively", and reached "over half of peak TFLOPS on MLA". K3 built MiniTriton, a compact Triton-like compiler; and, "As an early proof of concept", an inference-chip prototype for a nano model in "a single 48-hour autonomous run", which "closes timing at 100 MHz and achieves an RTL-simulated decode throughput of over 8,700 tokens/s". Further cases cover coding for astrophysics research, knowledge work and video editing. These are single demonstrations reported by the developers.

## Figures
> Figure images extracted **2026-09-25** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`) with `--pdf-backend pypdfium2`, because the default backend failed on this PDF with `std::bad_alloc`; manifest: `wiki/source-figures/src-kimi-k3-2026/manifest.json`. Docling returned **57** captures, and every one was viewed. **37** are the running page header (the "K" logo with the report title; one of them, on p.1, is the large title line), not figures, and are neither embedded nor described. **One** (p.18) is the small matrix diagram printed below Eq. 17 (KDA Context Parallelism), illustrating it, not a numbered figure; it is not embedded. The remaining **19** captures cover all **16** figures of the report: Figure 15's four panels came out as four separate captures, and the file numbering does not follow the figure numbering. Known partial captures: Figure 1 omits the note printed below it ("Note: All Fable 5 results are with potential fallbacks. All GPT-5.6 Sol results include potential cyberguards."); Figure 4 contains only the scalar-response plot, not the table of gate and up branches beside it; Figure 10 omits its title line ("Camera Repair Management System Replication"); Figure 12 omits the annotation printed below the arrow; Figure 15's panels carry no (a)–(d) labels, and their assignment below is by the panel titles matched to the caption. `raw/` files are extractor ground truth (never hand-edited). Captions are quoted from the source text; the short description after each is the page's own reading of the image, limited to its titles, axes, legends and printed labels.

- **Figure 1 — Headline results.** "Kimi K3 main results." Bar charts in two groups, "Coding" and "General & Visual Agents", each headed "All maxed out on thinking effort: max or xhigh."; panels for DeepSWE, Terminal-Bench 2.1, FrontierSWE, Kimi Code Bench 2.0 (Internal), ProgramBench, SWE-Marathon, GDPval-AA v2 Elo, BrowseComp, AutomationBench, JobBench, CharXiv (RQ) w/ tool and Zerobench w/ tool (Pass@5).
  ![Figure 1 — twelve bar-chart panels comparing Kimi K3 with Fable 5, GPT-5.6 Sol, Opus 4.8, GPT-5.5 and GLM-5.2](../figures/src-kimi-k3-2026/fig-02-page-1.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2 — Architecture.** "The Kimi K3 architecture, organized around token, channel, and layer mixing, with a native vision pathway at the input. Each block contains three Kimi Delta Attention (KDA) layers followed by one Gated MLA layer, with each attention layer paired with a Stable LatentMoE feed-forward network. Attention Residuals (AttnRes) use learned pseudo-queries (w) to derive attention weights (α) over the embedding and preceding block outputs, enabling selective information flow across depth. Top left: the Stable LatentMoE module with shared and routed experts. Bottom left: the KDA module. Bottom right: the native vision pathway." The caption uses "block" in two senses: the 4-layer unit of three KDA layers and one Gated MLA layer (§2.1), and, in the AttnRes sentence, the Block AttnRes blocks of 12 layers (§2.2); see Common confusions.
  ![Figure 2 — block diagram: 3× (KDA + Stable LatentMoE) and 1× (Gated MLA + Stable LatentMoE) with AttnRes weights over earlier blocks; insets for the MoE module, the KDA module and the MoonViT-V2 + MLP vision pathway](../figures/src-kimi-k3-2026/fig-04-page-3.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3 — Lower-bounded decay.** "Lower-bounded decay and its effect on chunkwise KDA computation. (a) Kimi Linear uses an unbounded negative-Softplus mapping, whereas Kimi K3 bounds the log-decay with a scaled sigmoid; the curves show A = 0 and gmin = −5. (b) Kimi Linear evaluates each diagonal tile with an explicit position-pair computation, while the bounded range in Kimi K3 allows all causal tiles to use dense Tensor Core matrix multiplications."
  ![Figure 3 — left, the Kimi Linear and Kimi K3 log-decay curves g(z), the K3 curve levelling at gmin = −5; right, 4×4 tile grids with position-pair diagonal tiles for Kimi Linear and all-Tensor-Core tiles for Kimi K3](../figures/src-kimi-k3-2026/fig-07-page-5.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 4 — SiTU-GLU (partial capture: response plot only).** "Gate and up branches of GLU, SwiGLU, and SiTU-GLU, together with their scalar responses, where σ denotes the sigmoid function. Both branches receive the scalar input x, and all curves share the domain x ∈ [−10, 100]; the inset magnifies the near-origin region. SiTU-GLU, shown in red with β1 = 4 and β2 = 25, closely follows SwiGLU near the origin and approaches the bound |f(x)| ≤ β1β2 = 100 for large positive inputs, whereas SwiGLU remains unbounded."
  ![Figure 4 — scalar responses f(x) of SwiGLU, SiTU-GLU and GLU on x from −10 to 100, with the bound |f(x)| ≤ β1β2 = 100 and a near-origin inset](../figures/src-kimi-k3-2026/fig-10-page-7.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 4.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 5 — Quantile Balancing.** "Illustration of Quantile Balancing with m = 8 tokens, n = 4 routed experts, and k = 1 selected expert per token. (a) Token-wise Top-k routing (tokens on the left, experts on the right) produces loads (4, 3, 1, 0) ..."; after the rest of panel (a)'s sentence (its legend for overheated, underutilized and dying experts) and the panel (b) description, the caption ends: "(c) The retained choices yield the balanced load (2, 2, 2, 2); red edges denote assignments changed by QB."
  ![Figure 5 — three panels: imbalanced routing of 8 tokens to 4 experts, per-expert margins with a quantile threshold, and the balanced routing](../figures/src-kimi-k3-2026/fig-11-page-8.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 5.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 6 — Vision-encoder stability.** "Vision-tower gradient norms in our pre-training ablations. Compared with the SigLIP-initialized MoonViT-3D, the from-scratch MoonViT-V2 maintains lower gradient norms with fewer spikes, indicating more stable optimization."
  ![Figure 6 — vision-tower gradient norm vs training step (×10³) for MoonViT-3D (SigLIP init.) and MoonViT-V2 (from scratch), with a zoomed view of steps 14k–16k](../figures/src-kimi-k3-2026/fig-12-page-9.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 6.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 7 — Scaling-law curves.** "Fitted scaling-law curves for Kimi K2 and Kimi K3." The caption goes on to say K3 "achieves 2.5× gain in scaling efficiency over Kimi K2". The y-axis ("Validation Loss") carries no numeric tick labels; the x-axis ("FLOPs") is marked at 10²⁰ and 10²¹.
  ![Figure 7 — validation loss vs FLOPs for Kimi K2 and Kimi K3 fitted curves, with a horizontal arrow marked 2.5×](../figures/src-kimi-k3-2026/fig-14-page-11.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 7.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 8 — RL scaling.** "Scores and the average assistant steps across a variety of public and in-house evaluations during RL. By scaling RL FLOPs, tool-call steps scale up consistently, accompanied by a comprehensive improvement in the model’s overall capability." Eight panels (Coding Experience, General Tool Use, Web Development, Agentic Search, Professional Workflows, Office Deliverables, Agentic Chart Understanding, Agentic Visual Puzzles), with no numeric tick labels on either y-axis.
  ![Figure 8 — eight panels of score and average steps vs RL FLOPs](../figures/src-kimi-k3-2026/fig-17-page-13.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 8.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 9 — Task synthesis.** "Overview of knowledge-graph-guided task synthesis. The hierarchically organized knowledge graph represents concepts at multiple levels, ranging from broad domains to fine-grained concepts. Related nodes are sampled to form a keyword set that guides the retrieval of publicly available source materials. For each synthesis instance, the system selects a task type and uses the retrieved materials to synthesize a corresponding task."
  ![Figure 9 — a radial knowledge graph (CS/AI, Coding, Biomedicine, Humanities, Math, Physics, Chemistry, and more) feeding a keyword set, material retrieval and task synthesis](../figures/src-kimi-k3-2026/fig-20-page-15.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 9.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 10 — An Autonomous Execution Task (title line not captured).** "Completion curves on Camera Repair Management System, a black-box system replication task in which the agent reconstructs a hidden 3D-camera repair system as a web application through oracle queries. Completion denotes verifier-assessed task progress." Legend: Kimi K3 (1.000), Opus 4.8 (0.918), GPT-5.5 (0.893), Kimi K2.6 (0.560). This is a single task.
  ![Figure 10 — completion curve (%) vs normalized executor tool-call progress (%) for four models](../figures/src-kimi-k3-2026/fig-23-page-17.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 10.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 11 — Pre-training schedule.** "Computation, communication and offloading overlapped in different PP phases."
  ![Figure 11 — pipeline-parallel schedule of forward and backward passes with overlapped expert-parallel communication, NCCL communication and activation offload](../figures/src-kimi-k3-2026/fig-27-page-19.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 11.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 12 — Prefix caching (annotation below the arrow not captured).** "Fine-grained prefix caching within a physical cache block. A 6144-token physical block contains twelve 512-token hash blocks, with cached MLA blocks shown in blue and empty blocks in light gray." After describing the KDA checkpoint markers, it ends: "The request reuses the five MLA hash blocks and the KDA checkpoint at B, then resumes prefill without recomputing [0, B)."
  ![Figure 12 — a 6144-token physical cache block split into twelve 512-token hash blocks, KDA checkpoint markers, and a hit boundary at B = 2560](../figures/src-kimi-k3-2026/fig-31-page-23.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 12.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 13 — Cost efficiency.** "Score vs. per-task inference cost on Kimi Code Bench 2.0, BrowseComp, GDPval-AA v2, and AA-Briefcase. Kimi K3 is marked with a star." Panel (b) also plots Claude Mythos 5 and Claude Sonnet 5, and panels (c)–(d) Claude Sonnet 5, which are not in Table 2.
  ![Figure 13 — four scatter panels of score or Elo vs cost per task (USD)](../figures/src-kimi-k3-2026/fig-40-page-32.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 13.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 14 — Kernel-optimisation case study.** "Case study: GPU kernel optimization on AttnRes." Legend endpoints: Kimi K3 +59.7%, Claude Fable 5 +57.1%, GPT-5.5 +30.8%, GPT-5.6 Sol +17.3%.
  ![Figure 14 — speedup vs FLA Triton baseline (%) against active hours for four models](../figures/src-kimi-k3-2026/fig-42-page-33.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 14.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 15 — MiniTriton case study (four panel captures).** "Case study: GPU compiler development with MiniTriton. (a) CUDA-core and (b) tensor-core rooflines of MiniTriton kernels on an NVIDIA L20 (sm_89) against torch eager, torch.compile, Triton, and cuBLAS baselines (losing points included); (c) training-loss curves of the character-level GPT trained with MiniTriton versus torch eager; (d) two-GPU data-parallel training built on MiniTriton’s own distributed primitives (NCCL) versus single-GPU training."
  ![Figure 15a — MiniTriton CUDA-core roofline on NVIDIA L20, fp32](../figures/src-kimi-k3-2026/fig-44-page-34.png)
  ![Figure 15b — MiniTriton tensor-core rooflines, tf32 and bf16 tiers](../figures/src-kimi-k3-2026/fig-46-page-34.png)
  ![Figure 15c — training loss vs step, minitriton vs torch eager](../figures/src-kimi-k3-2026/fig-45-page-34.png)
  ![Figure 15d — cross entropy vs step, single GPU vs two-GPU DDP (final 2.4876 vs 2.4870)](../figures/src-kimi-k3-2026/fig-47-page-34.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 15.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 16 — Chat template.** "Structure of the Kimi K3 chat template. (a) Context layout: global option messages precede the input messages, while one-shot option messages follow them, so that per-request options leave the history KV cache intact; dynamically loaded tools are injected mid-session as input option messages (dashed). (b) Anatomy of an assistant message: the body is organized into think, response, and tools channels. (c) Expansion of the tools channel: parallel tool calls are indexed so that tool results can be matched to their calls, and arguments are typed."
  ![Figure 16 — context layout, assistant-message channels (think, response, tools) and the tools channel in XTML tokens](../figures/src-kimi-k3-2026/fig-56-page-46.png)
  *Source: Kimi Team (2026), Kimi K3: Open Frontier Intelligence, Fig 16.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
The report's contribution is an integration at a new scale rather than one isolated idea: a 2.8T-parameter open-weight MoE that combines (1) a 3:1 hybrid of Kimi Delta Attention and Gated MLA with NoPE, with K3's own changes to KDA (a lower-bounded decay that lets all tiles use Tensor Cores, and a full-rank output gate); (2) Block Attention Residuals across depth; (3) Stable LatentMoE at a sparsity of 56, stabilised by an RMSNorm before the up-projection, the bounded SiTU-GLU activation and Quantile Balancing; and (4) a vision encoder trained from scratch jointly with the language model. The headline claim tied to this is an "approximately 2.5× improvement in overall scaling efficiency over Kimi K2", measured with fitted scaling-law curves (Fig. 7), not as a benchmark gain. The second strand is the systems work that makes 1M-token agentic RL at this scale possible (KCP, MoonEP, AgentENV, KDA-aware prefix caching).

## Lineage

**Grew out of**

- Kimi Team, 2025, Kimi K2 (`kimiteam2025kimik2`; method; no page here). For: Infrastructure for multi-trillion-parameter, million-token intelligence. Kept: co-located RL training; in the model the latent attention (MLA) of the global layers. Changed: an external cache pool, throttled rollouts and resumable sandboxes are added for very long trajectories; MLA stays only in every fourth layer and gets an output gate. “We adopt co-located RL training \[59\] to keep each 1M-context Kimi K3 RL experiment within a few hundred GPUs, and use partial rollouts \[119\] to reduce tail latency from ultra-long trajectories.” (PDF p. 21)
- Kimi Team, 2025, Kimi Linear (Kimi Delta Attention) (`zhang2025kimilinear`; method; no page here). For: Kimi K3, a 2.8T parameter Mixture-of-Experts model. Kept: Kimi Delta Attention, the chunkwise parallel form, and the hybrid of three KDA layers with one global MLA layer without position encoding. Changed: the decay is bounded from below by a scaled sigmoid, the output gate becomes a full-rank projection, and the MLA layers get an output gate. “Kimi K3 is built on Kimi Delta Attention \[64\] and Attention Residuals \[58\], which improve information flow across sequence length and model depth.” (PDF p. 1)
- Kimi Team, 2025, Kimi k1.5 (`kimiteam2025kimik15`; method; no page here). For: Infrastructure for multi-trillion-parameter, million-token intelligence. Kept: The partial rollout scheme: a training round does not wait until every long run of the model has finished. Changed: The scheme is extended for much longer tasks: unfinished runs are paused, put in a queue and resumed first in the next round, with the help of the paper's own sandbox infrastructure (closed test environments whose state is kept). “we extend the partial rollout scheme from our synchronous RL framework \[119, 60\]” (PDF p. 13)
- Elango, 2026, LatentMoE (`elango2026latentmoe`; method; no page here). For: Stable LatentMoE (component of the model named beside KDA and AttnRes). Kept: routed experts that work in a compact latent space, beside shared experts at full width. Changed: a normalisation before the up-projection, a bounded activation function and a new load-balancing rule are added. “LatentMoE \[32\] makes this expansion affordable by separating the full model width from the routed-expert width” (PDF p. 6)
- [Attention Residuals](src-attnres-2026.md) (`chen2026attnres`; method). For: Kimi K3, a 2.8T parameter Mixture-of-Experts model. Kept: attention over the outputs of earlier layers in place of plain residual addition, in its block form. Changed: taken as it is; put into a new model with eight blocks and its own memory and kernel optimisations. “Kimi K3 is built on Kimi Delta Attention \[64\] and Attention Residuals \[58\], which improve information flow across sequence length and model depth.” (PDF p. 1)
- Kimi Team, 2026, Kimi K2.5 (`kimiteam2026kimik25`; method; no page here). For: Kimi K3, a 2.8T parameter Mixture-of-Experts model. Kept: the vision pathway (encoder and projector, factorised attention for images and videos) and the algorithm of policy optimisation. Changed: the vision encoder is trained from scratch with next-token prediction instead of starting from a contrastively pre-trained one. “This training recipe builds on a vision pathway that follows the overall design of Kimi K2.5 \[60, 62\]: visual inputs are first encoded by MoonViT-V2 and then mapped by a lightweight MLP projector into the LLM.” (PDF p. 10)

**Line of research**

- Multi-teacher on-policy distillation, by which the nine expert models are joined into one: On-policy distillation (Lu and Thinking Machines Lab, 2025), MiMo-V2-Flash (Xiao, 2026), DeepSeek-V4 (DeepSeek-AI, 2026).

**Source not named**

- Kimi K3, training objective: one next-token prediction objective over interleaved text and images, no source given.
- Reinforcement learning for multi-effort test-time scaling: training one expert for each domain and effort level, no source given (only the budget control is credited to Kimi K2.5).
- Infrastructure: MoonEP's plan with a bounded number of redundant experts and the resumable sandboxes (AgentENV), no source given beyond tools that they use.

## Connections

- [src-attnres-2026](src-attnres-2026.md) (builds-on) Attention Residuals: Kimi K3 is built on attention residuals: each layer selects from the outputs of earlier layers what it needs, instead of receiving their plain sum. The model uses the version that groups the layers into blocks.
- [src-flashattention-2022](src-flashattention-2022.md) (uses) FlashAttention: Kimi K3 trains with FlashAttention, which reduces data transfers within the graphics processor. It keeps the attention output at higher precision to correct a rounding error.
- [src-moe-2017](src-moe-2017.md) (uses) Mixture-of-experts layer: Kimi K3 is a mixture-of-experts model: it holds a large pool of specialised sub-networks, called experts, and a router selects only a few of them for each piece of input.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: Kimi K3 credits the Transformer with replacing step-by-step processing of a sequence by attention, which looks back selectively at all earlier positions. It applies the same idea to depth: each layer looks back selectively at the layers before it.
- [src-vit-2020](src-vit-2020.md) (uses) ViT: Kimi K3 reads images through a Vision Transformer of its own, which is trained from scratch and passes its output on to the language model.
- [src-mamba-2023](src-mamba-2023.md) (compares-with) Mamba: Kimi K3 names the later version, Mamba-2, as a source of the formula by which the earlier Kimi Linear sets how fast stored information fades. It replaces this formula with one under which the share that is kept never falls below a fixed limit.
- [src-resnet-2015](src-resnet-2015.md) (compares-with) ResNet: In the residual connections of ResNet the input of a few layers is added to their output. The Kimi K3 paper calls this a bottleneck, because everything earlier is pressed into one state, and lets each layer draw selectively on the results of earlier blocks of layers instead.
- [src-flamingo-2022](src-flamingo-2022.md) (contrasts-with) Flamingo: Flamingo keeps its pretrained image encoder and original language model layers fixed and inserts trainable layers inside the language model to bring in image information. Kimi K3 trains language and vision together from the start.
- [src-instructgpt-2022](src-instructgpt-2022.md) (contrasts-with) InstructGPT: InstructGPT uses a reward model that predicts what human raters prefer. Kimi K3 trains on agent tasks with checkable results and uses a judging model for general tasks whose results cannot be checked.
- [src-llava-2023](src-llava-2023.md) (contrasts-with) LLaVA: LLaVA connects a pretrained image encoder to an already trained language model, then keeps the encoder fixed while training the language model further. Kimi K3 trains language and vision together from the start.
- [vision-language-pretraining](../concepts/vision-language-pretraining.md) (applies) Vision-language pretraining: Kimi K3 is trained on images and text together from the start: both stand in one sequence, and the model learns by predicting the next piece of it. No separate step for joining images and language follows later.
- [self-attention](../concepts/self-attention.md) (related) Self-attention: Attention, by which the parts of an input take account of one another, is a component of Kimi K3 in two forms: most layers use Kimi Delta Attention, which keeps a memory of fixed size, and layers in between use Gated MLA, which connects all parts.
- [softmax](../concepts/softmax.md) (related) Softmax: The model uses softmax to turn scores into the weights with which a layer draws on the outputs of earlier layers. Along the sequence, most layers avoid the growing memory of softmax attention and keep one of fixed size.
- [vision-language-model-designs](../comparisons/vision-language-model-designs.md) (related) Vision-language model designs: Kimi K3 is an example of joining a language model to images by training on both together from the start. An image encoder reads the picture, and a small network passes the result to the language model.

## Common confusions
- **2.8T total vs 104B active.** Only about 104 billion parameters are used for any one token; the 2.8 trillion is the whole model's total, every expert included; the report says the MoE expert weights "dominate the model's parameter memory", while non-expert components (attention projections, latent MoE projections, shared experts and MoE routers) make up the rest (§4.1.4, p.14). (General MoE background, not stated in the report: compute per token follows the active count, memory follows the total.)
- **"Open" means open weights (plus some code), not open data.** The report announces that it releases "the full Kimi K3 model weights", and it points to released code for several components (FlashKDA, MoonEP and MiniTriton on GitHub, AgentENV "open-sourced", and the nano-model chip RTL). It does not mention releasing its training data (searches for "release", "open-source" and "training data" find no such statement), and it states no total pre-training token count.
- **"2.5× scaling efficiency" is not "2.5× better scores".** It is read off fitted loss-versus-FLOPs curves (Fig. 7) comparing the K2 and K3 recipes on held-out validation data; it says how much less compute K3's recipe needs to reach a given loss, not how much higher K3 scores on any benchmark.
- **KDA is not softmax attention.** KDA keeps a fixed-size recurrent state per head, so its cost does not grow with a KV cache; the periodic MLA layers are global softmax attention (with a compressed KV cache and no positional encoding). K3 is therefore neither a pure Transformer nor a pure recurrent model, and it has no explicit positional encoding (NoPE) in its attention layers.
- **Attention Residuals are across layers, not across tokens.** [AttnRes](src-attnres-2026.md) lets a layer weight the outputs of earlier layers (in K3, summed into blocks); it does not change how tokens attend to each other.
- **"Native" multimodal vs bolt-on VLMs.** "Native" means text, images and video go through one shared backbone trained together from the start of training, "with no post-hoc modality-alignment stage"; many vision-language models instead attach a separately pre-trained image encoder to an already pre-trained LLM and align them afterwards. It does not mean K3 has no connector: "a lightweight projector" (an MLP in Fig. 2) still maps MoonViT-V2's features into the backbone. Training the vision encoder from scratch rather than from SigLIP is a separate choice, which the report introduces as "A key departure from Kimi K2.5" and makes "primarily for training stability".
- **Two different "latents".** In Multi-head Latent Attention (MLA) the "latent" is a small vector per token that stores a compressed version of its keys and values for the cache; in LatentMoE the "latent" is a narrower channel width (3584 instead of 7,168) inside which the routed experts compute. They are separate mechanisms in different parts of the layer.
- **Two different kinds of "expert".** In the MoE layers an "expert" is one of 896 small feed-forward sub-networks in each MoE layer, of which the router picks 16 for each token. In post-training (§4.1) an "expert" is a whole model, trained separately with RL for one domain at one reasoning-effort level ("nine expert models"); MOPD then distils these whole-model teachers into one student. The teachers in MOPD are these whole models, not the MoE layer's routed experts.
- **Two different "blocks".** In the hybrid attention design (§2.1) a block is the 4-layer unit of 3 KDA layers followed by 1 Gated MLA layer, repeated through the backbone. In Block AttnRes (§2.2) a block is a group of 12 layers whose outputs are summed: 8 such blocks, the last one partial, and 9 sources in all when the embedding is counted. The Figure 2 caption uses "block" in both senses. The [AttnRes](src-attnres-2026.md) page counts layers differently: there each attention sublayer and each MLP is a separate layer, so its "Transformer block" (attention plus MLP) corresponds to one K3 layer (one attention layer with its MoE feed-forward network), and a K3 AttnRes block of 12 layers spans 24 layers in that page's count.
- **The headline comparisons are not like-for-like in every row.** Claude Fable 5 results "include fallback behaviors", GPT-5.6 Sol results "include potential cyberguards", GPT-5.5 runs at "xhigh" rather than max, several rows are cited from third-party leaderboards at fixed dates, and K3's BrowseComp 91.2 uses context compaction at 300K tokens (90.4 without context management).
- **Internal benchmarks.** Table 3 and Table 4 are the developers' own benchmarks and judging; they cannot be checked from the report.

## Glossary terms
- **Mixture-of-Experts (MoE)** — a layer made of many expert sub-networks, of which a router activates only a few per token.
- **Routed vs shared experts** — routed experts are selected per token (16 of 896 in K3); shared experts (2 in K3) process every token.
- **LatentMoE** — routed experts operate in a compressed latent width (3584, 0.5× the 7,168 hidden size in K3) while shared experts keep full width.
- **Sparsity (MoE)** — the ratio of routed experts to active experts; 896/16 = 56 in K3, as the report states.
- **Kimi Delta Attention (KDA)** — a linear-attention layer with a fixed-size state updated by a gated delta rule, with a per-channel forget gate.
- **Gated MLA** — Multi-head Latent Attention (compressed KV cache) with an input-dependent output gate.
- **NoPE** — "No Position Encoding": no explicit positional encoding on queries or keys.
- **Attention Residuals (AttnRes) / Block AttnRes** — learned attention over earlier layers' (or blocks') outputs in place of a plain residual sum; in K3 a Block AttnRes block is 12 layers, each an attention layer with its MoE feed-forward network.
- **SiTU-GLU** — Sigmoid Tanh Unit GLU, K3's bounded variant of SwiGLU.
- **Quantile Balancing (QB)** — setting each expert's routing bias to the score quantile that gives it its target load.
- **Muon / Per-Head Muon** — an optimizer that orthogonalises momentum matrices; K3 orthogonalises each attention head's block separately.
- **MOPD** — Multi-Teacher On-Policy Distillation, merging several expert policies into one student.
- **QAT, MXFP4 / MXFP8** — quantisation-aware training; 4-bit and 8-bit microscaling floating-point formats.
- **MTP layer / speculative decoding draft** — a multi-token-prediction layer, here fine-tuned into a small draft model that proposes tokens for the main model to verify.
- **Context parallelism (CP), KCP** — splitting a long sequence across devices; KCP is K3's version for KDA's recurrent state.
- **Reasoning effort** — a requested level (low, high, max) that controls how many thinking tokens the model spends.

## Quotes
- "We introduce Kimi K3, a 2.8T parameter Mixture-of-Experts model with 104 billion activated parameters, native vision capabilities, and a 1-million-token context window." (Abstract)
- "While its overall performance still trails the most powerful proprietary models, namely Claude Fable 5 and GPT-5.6 Sol, Kimi K3 consistently outperforms other open and proprietary models evaluated in our suite." (Abstract)
- "Kimi K3 is natively multimodal: text, images, and videos are processed by a single shared backbone within one context, with no post-hoc modality-alignment stage." (§2.4)
- "Notably, we find MoonViT-V2 matches the SigLIP-initialized baseline across vision evaluations, indicating that contrastive pre-training is unnecessary as an initialization for multimodal language models at scale." (§2.4)
- "We regard our evaluation as a lower bound on capability." (§6.2.2)

## Open Questions
- **Limitations the report states.** Overall performance "still trails" Claude Fable 5 and GPT-5.6 Sol; "research-level reasoning remains a key direction for improvement" (HLE-Full, CritPt); in cybersecurity "a clear gap to human experts remains" and "Against hardened targets, however, completing the full exploit chain remains the bottleneck", with four recurring failure modes listed (§6.2.2); the cyber results "are conditioned on the current model version and evaluation coverage".
- **What the report does not give.** No total pre-training token count (every numeric token count in the text, from "8k tokens" to "400K tokens" and "1M tokens", was listed and none is a corpus or training total). No total training compute for the final model: "FLOPs" appears only as a plot axis (Figs. 7 and 8) or in the RL-scaling sentences about Fig. 8, there is no "GPU-hours" figure, and the only hardware scale given is that each 1M-context RL experiment runs "within a few hundred GPUs". Per-component findings are reported (the extra RMSNorm "consistently improves validation loss and downstream benchmarks", cosine decay beats WSD, N ≈ 8 AttnRes blocks, MoonViT-V2's stability in Fig. 6's "pre-training ablations"), but none is quantified as a share of the "2.5×": Fig. 7 compares only the K2 and K3 recipes as wholes, and the report credits the gain to the architecture "combined with refined data and training recipes". The Fig. 7 axes carry no validation-loss values.
- **Version question.** The in-hand PDF is the GitHub copy; arXiv v2 (7 Aug 2026) is a different file size (1,042 KB vs 1,724 KB for v1), and whether its text or tables differ from this copy was not checked.
- **Health-data relevance (the page's own question, not the report's).** Open weights make local deployment on sensitive records possible in principle, and a 1M-token context could hold a long patient record or a large protocol; but the report includes no dedicated clinical or biomedical benchmark, and a model of this size needs substantial serving infrastructure. How its long-context accuracy and faithfulness (Table 3 "Faithfulness", developer-measured) behave on clinical text is untested here.
