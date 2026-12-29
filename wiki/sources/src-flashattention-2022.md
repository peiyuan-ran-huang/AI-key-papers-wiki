---
title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"
type: source
tags: [NLP, CV, self-attention, transformer, GPU-memory]
created: 2026-11-27
last_updated: 2026-12-29
status: cross-verified
sources: [dao2022flashattention]
citation_key: dao2022flashattention
doi: "10.52202/068431-1189"
year: 2022
category: nlp
architecture_family: transformer
paradigm: other
task: attention-computation
venue: "Advances in Neural Information Processing Systems 35 (NeurIPS 2022)"
key_innovation: "Tile and fuse exact softmax attention and recompute its intermediate blocks in the backward pass to reduce GPU memory traffic."
lineage: [aggarwal1988io, milakov2018softmax, rabe2021memory]
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2022)

## TL;DR

FlashAttention computes dense softmax attention in blocks that fit in fast GPU memory. It keeps the information needed to combine the blocks exactly and regenerates their scores and weights during backpropagation, reducing transfers to and from the GPU's larger memory.

## 🎓 For the newcomer

- **Intuition.** Each query position needs a weighted average of the values it attends to. The weights depend on the scores for the whole row. The scores of all positions form a table with one row and one column for each position. A graphics processor (GPU) has a small fast memory and a larger, slower one, and with the usual method much of the time goes into writing this table to the slow memory and reading it back. FlashAttention avoids that. It works through the scores in blocks and keeps a running summary that lets it adjust earlier contributions when it sees a new block. Training also needs the scores a second time, in the backward pass, which works out how the model has to change. FlashAttention does not store them for that either: it computes them again, block by block.
- **Prerequisites.** [self-attention](../concepts/self-attention.md) explains what the queries, keys and values represent. [softmax](../concepts/softmax.md) explains how the scores become weights. [src-transformer-2017](src-transformer-2017.md) shows where the operation fits in the Transformer.
- **Analogy.** Imagine calculating weighted summaries from a health-record table that is too large for working memory. You can read one chunk at a time and carry forward a weighted sum and the total weight. FlashAttention also tracks the largest score seen so far and rescales its running sums when that reference point changes. This is an analogy about computing a summary in chunks.
- **Why it mattered.** By reducing how much data the GPU moves, the authors made the existing attention operation faster in several training setups and fit longer sequences into GPU memory. One application in the paper is classifying long intensive-care discharge summaries.

## Background

Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra and Christopher Ré published the paper in the NeurIPS 2022 proceedings, pp. 16344–16359. Page numbers below refer to the combined proceedings PDF at `raw/papers/src-flashattention-2022.pdf`. Pages 1–16 contain the paper, references and author checklist. Pages 17–35 contain Appendices A–E. [NeurIPS record](https://papers.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html)

Algorithm 0 takes queries, keys and values $`Q,K,V\in\mathbb{R}^{N\times d}`$, where $`N`$ is the sequence length and $`d`$ is the head dimension (written $`d_k`$ in [src-transformer-2017](src-transformer-2017.md)), and computes $`S=QK^\top`$, $`P=\mathop{\mathrm{softmax}}\nolimits(S)`$ row by row and $`O=PV`$. This form leaves out the $`1/\sqrt{d}`$ scaling of the Transformer's attention. Appendix B.3 includes it as a factor $`\tau`$ on the scores, “typically” $`1/\sqrt{d}`$. The baseline writes the $`N\times N`$ intermediate matrices $`S`$ and $`P`$ to high-bandwidth memory (HBM). Each subsequent operation has to read its inputs back. GPU on-chip SRAM is faster and smaller. Sections 1–2 explain why reducing the number of floating-point operations alone may give little wall-clock benefit when the time is spent moving data.

## Method

**Tiled forward pass.** Algorithm 1 loads a block of keys $`K_j`$ and values $`V_j`$ into SRAM, then works through blocks of queries $`Q_i`$. Each pairing forms a score tile $`S_{ij}=Q_iK_j^\top`$. For each query row, let $`m`$ and $`\ell`$ be the previous maximum and shifted exponential sum and let $`\tilde m`$ and $`\tilde\ell`$ be the corresponding statistics for the new tile. The combined maximum is $`m^{\mathrm{new}}=\max(m,\tilde m)`$ and the new normalizer is

```math
\ell^{\mathrm{new}}=e^{m-m^{\mathrm{new}}}\ell+e^{\tilde m-m^{\mathrm{new}}}\tilde\ell.
```

The output update rescales the previous weighted sum and the new tile's contribution to the same reference maximum and divides by $`\ell^{\mathrm{new}}`$. Appendix C proves by induction that after each key/value block, the running output equals attention over the blocks processed so far. Appendix B.3 gives the full algorithm of the forward pass with score scaling, a mask and dropout. The authors implement it as one fused CUDA kernel, that is, as a single operation on the GPU (§3.1).

**Recomputation during backpropagation.** Algorithm 4 loads blocks of $`Q`$, $`K`$ and $`V`$ again and recomputes each score tile from $`Q_i`$ and $`K_j`$. It then rebuilds the probability tile from those scores and the saved row statistics $`(m,\ell)`$. It regenerates the dropout mask from the saved pseudorandom generator state. Appendix B.2, Eq. (4), rewrites the row reduction $`D_i`$ as $`do_i^\top o_i`$, the dot product of the output gradient and forward output for that query. This lets the kernel form the score gradients from tiles while using vectors of length $`d`$ for that reduction.

**Complexity.** Theorem 1 gives $`O(N^2d)`$ floating-point operations (FLOPs) and $`O(N)`$ additional memory for Algorithm 1 beyond inputs and output. For SRAM size $`M`$ with $`d\leq M\leq Nd`$, Theorem 2 counts $`\Theta(Nd+N^2)`$ HBM accesses for standard attention and $`\Theta(N^2d^2/M)`$ for Algorithm 1. The second is much smaller for typical sizes, where $`d`$ is 64–128, $`M`$ is around 100KB and $`d^2`$ is many times smaller than $`M`$ (§3.2). Theorem 5 gives the same respective access orders for the backward passes. Proposition 3 covers algorithms that compute exact attention. It rules out, for any of them, an asymptotic improvement over Algorithm 1's order for every $`M`$ in the stated range simultaneously. Its proof uses the regime $`M=\Theta(Nd)`$.

**Block-sparse extension.** Algorithm 5 (Appendix D.1) skips score tiles excluded by a predefined block mask. It computes attention for that mask, which approximates the unrestricted dense operation. Proposition 4 gives $`\Theta(Nd+N^2d^2s/M)`$ HBM accesses under the same memory-size range, where $`s`$ is the fraction of nonzero blocks. The authors used a fixed butterfly pattern for their downstream block-sparse experiments (§3.3 and Appendix A).

## Results

**Matched training comparisons.** Table 1 reports BERT-large training to the MLPerf 1.1 target of 72.0% masked-language-modeling accuracy at sequence length 512, averaged over 10 runs on 8×A100 GPUs. Nvidia's baseline took 20.0 ± 1.5 minutes and FlashAttention took 17.4 ± 1.4 minutes. The implementations started from the same benchmark initialization. Appendix E.1 reports a memory change from 58GB to 32GB at the same batch size.

**GPT-2 on OpenWebText.** The authors trained models of the GPT-2 small and medium sizes on OpenWebText. These are not the 1.5B model that [src-gpt-2-2019](src-gpt-2-2019.md) calls GPT-2, which was trained on a corpus named WebText. Table 2 reports training time on 8×A100 GPUs and validation perplexity (ppl; it measures how badly a model predicts text, so lower is better). Appendix E.2 gives the shared training settings and shows nearly overlapping perplexity curves for HuggingFace and FlashAttention.

| GPT-2 model | HuggingFace (days) | Megatron-LM (days) | FlashAttention (days) | OpenWebText (ppl across implementations) |
| --- | ---: | ---: | ---: | ---: |
| Small | 9.5 | 4.7 | 2.7 | 18.2 |
| Medium | 21.0 | 11.5 | 6.9 | 14.2 |

**Longer context.** Table 4 lists GPT-2 small with Megatron-LM at 1k context at 18.2 ppl and 4.7 days. FlashAttention at 4k lists 17.2 ppl and 3.6 days. The prose and caption report a perplexity improvement of 0.7 for that comparison, which differs from the change implied by the table entries.

Table 5 reports document-classification micro $`F_1`$ for a pretrained [RoBERTa](src-roberta-2019.md) with FlashAttention at six context lengths from 512 to 16384. On MIMIC-III discharge summaries, it reports 52.8 at 512 and 57.1 at 16384, with lower values of 50.7 at 1024 and 51.7 at 2048 in between. On ECtHR legal documents, it reports 72.2 at 512, 80.7 at 8192 and 79.2 at 16384. Longer context therefore did not help at every step. The authors suggest that the difference between the datasets may come from subtle distribution shifts in document length, to which specialized medical text may be more susceptible.

**Long Range Arena.** Table 3 reports average accuracy of 59.3 with standard attention, 59.8 with dense FlashAttention and 59.6 with block-sparse FlashAttention across the five tasks. The reported training speedups relative to standard attention are 2.4× and 2.8× respectively. Appendix E.3 defines the aggregation as the geometric mean of task-specific wall-clock speedups and documents how unreproduced baseline scores were handled. The authors caution that accuracy on this benchmark is known to depend strongly on the tuning procedure (footnote 3). In the separate long-sequence experiments, dense FlashAttention reached 61.4% accuracy on Path-X (16K) and block-sparse FlashAttention reached 63.1% on Path-256 (64K) after pretraining on Path-64 and transferring to the target task (Table 6, Appendix E.3). In these tasks the model says whether two points in a picture are joined by a path. The authors report the first Transformer results better than chance on them; earlier Transformers ran out of memory or performed at random level. The two scores are not a comparison of the two methods. The authors note that Path-256 has longer sequences but relatively shorter paths than Path-X, so a higher accuracy is easier to obtain. On Path-X itself, block-sparse FlashAttention scored 56.0%.

**Kernel measurements.** Figure 2 (left) reports 66.6 and 75.2 GFLOPs (billions of operations, here a count and not a speed; FlashAttention needs more because it recomputes scores), 35.3 and 4.4 GB of HBM reads and writes, and 35.1 and 11.7 ms for standard attention and dense FlashAttention respectively. The forward-plus-backward measurement uses sequence length 1024, head dimension 64, 16 heads, batch size 64, a key-padding mask and no dropout on an A100. Figure 3 and Appendix E.9 use a different attention-only setup. For example, Table 16 reports combined forward-plus-backward times of 8.29 versus 2.55 ms for PyTorch attention versus dense FlashAttention at length 1024 with dropout and masking. Linformer, an approximate method, takes 1.60 ms there. Table 26 reports 1184 versus 209 MB at that length in the combined pass without dropout or masking.

**Scope of the speedups.** In Appendix E.4, training ViT-base on ImageNet took 29.1 hours with the timm implementation and 19.5 with FlashAttention, with 81.8% top-1 validation accuracy in both cases (Table 9). Table 11 finds FlashAttention about 2–3× faster than the automatic-fusion methods it tests. Table 12 compares it with Apex FMHA, which supports lengths up to 512. The authors used the Apex FMHA code as the starting point of their own implementation (Appendix E.6). The combined times for FMHA and FlashAttention are 0.27 and 0.28 ms at length 128, 0.81 and 0.75 ms at 256, and 2.95 and 2.81 ms at 512. Appendix E.8 reports smaller speedups at head dimension 128 and on a T4, whose SRAM is smaller, and slightly higher ones on an RTX 3090. Its charts do not bear out the statement on the T4 at the shortest lengths: read by eye, the bars at 128 and 256 are higher for the T4 (Figure 9, top, combined pass) than for the A100 (Figure 6, for which the paper does not name the pass). The paper prints no values for these bars and no batch size for the T4. The chart for the RTX 3090 (Figure 8) shows the same bars as the forward-only chart for the T4 (Figure 9, bottom). The paper does not comment on this, so one of the two may be a misplaced copy. Appendices E.7 and E.9 give a roofline analysis and the full timing tables with and without masking and dropout.

**Comparison with approximate attention.** Up to length 512, the authors report that dense FlashAttention is faster and more memory-efficient than any existing attention method. Beyond 1K, some approximate methods such as Linformer start to become faster (§1), and the runtimes begin to cross between 512 and 1024 (§4.3). In Table 3, Linformer trains at 2.5× the speed of standard attention with an average accuracy of 54.9. The authors report that block-sparse FlashAttention is faster than all the attention implementations they know of at every length tested (§4.3). Their appendix tables show exceptions at short lengths. With dropout but no masking, for example, block-sparse FlashAttention takes 0.91 ms at length 128 and PyTorch attention takes 0.66 ms (Table 22, combined pass).

**Limits stated by the authors.** Section 5 says that each new attention variant currently needs a new CUDA kernel, written in a much lower-level language than PyTorch with significant engineering effort. Such kernels may not transfer between GPU architectures. The optimality claim is for computing attention on a single GPU, and the IO analysis does not count data transfer between GPUs.

## Figures

**[figure-extract-deferred]** Raster extraction is deferred. Descriptions follow the figure captions and accompanying discussion in the combined PDF.

Source: Dao et al. (2022), *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, Figs 1–9.

- **Figure 1 (p. 2).** GPU memory hierarchy, the direction of transfers in the tiled computation and a GPT-2 attention timing comparison.
- **Figure 2 (p. 6).** A measured trade-off between FLOPs and memory transfers, the effect of tile size, and runtime at different block-sparsity levels.
- **Figure 3 (p. 9).** Forward-plus-backward runtime and attention memory footprint as sequence length grows.
- **Figure 4 (p. 26).** The validation perplexity curves for GPT-2 small and medium with HuggingFace and FlashAttention.
- **Figure 5 (p. 28).** Roofline analysis of the forward pass on an A100.
- **Figures 6–7 (p. 29).** Speedups over standard PyTorch attention on an A100, including the head-dimension-128 setting in Figure 7.
- **Figures 8–9 (p. 30).** Speedups on an RTX 3090 and on a T4. The T4 plot gives speedups for the combined forward and backward pass and for the forward pass alone. The bars of the forward-only panel are the same as those of Figure 8 (see `## Results`, scope of the speedups).

## Key innovation

The design combines tiled softmax and selective recomputation with the GPU memory hierarchy in mind. The fused kernel keeps the large score and probability tiles on chip where they are used. It transfers inputs, output blocks and row statistics through HBM. The authors formalize that data movement and measure cases where spending extra FLOPs reduces runtime.

## Lineage

**Grew out of**

- Aggarwal, 1988, The input/output complexity of sorting and related problems (`aggarwal1988io`; idea; no page here). For: FlashAttention, an IO-aware exact attention algorithm that uses tiling. Kept: the principle of judging and designing an algorithm by how often it reads from and writes to slow memory. Changed: applied to the attention computation on graphics processors, between their large slow memory and small fast memory. “we argue that a missing principle is making attention algorithms IO-aware \[1\]—that is, carefully accounting for reads and writes to different levels of fast and slow memory” (PDF p. 1)
- Milakov, 2018, Online normalizer calculation for softmax (`milakov2018softmax`; method; no page here). For: FlashAttention, an IO-aware exact attention algorithm that uses tiling. Kept: computing the softmax piece by piece while keeping a few running statistics, so that the inputs can be split into blocks. Changed: applied to the whole attention computation, as earlier papers had done to save memory; here scores, weights and output are computed together, block by block, in fast memory, and the saved statistics are used again in the backward pass to rebuild the weights. “Our approach is to compute the softmax normalization constant separately to decouple the columns. This technique \[62\] has been used in the literature \[53, 69\] to show that attention computation does not need quadratic extra memory” (PDF p. 18)
- Rabe, 2021, Self-attention does not need O(n²) memory (`rabe2021memory`; method; no page here). For: FlashAttention, an IO-aware exact attention algorithm that uses tiling. Kept: computing exact attention block by block, without storing the attention matrix in the forward pass and with recomputing it in the backward pass. Changed: the aim is fewer accesses to slow memory instead of a smaller memory footprint; the output is updated after each block, and the backward pass is derived explicitly. “matrix using the well-established technique of tiling (or softmax scaling) \[53, 62\]. To reduce the memory footprint, both methods avoid storing the large attention matrix in the forward pass and recompute it in the backward pass.” (PDF p. 20)

## Connections

- [src-bert-2018](src-bert-2018.md) (uses) BERT: BERT is a test case: the authors train the large BERT model with FlashAttention and compare the training time with that of Nvidia's implementation, which set the training speed record for the MLPerf 1.1 benchmark.
- [src-gpt-2-2019](src-gpt-2-2019.md) (uses) GPT-2: GPT-2 is a test case: the authors train it with FlashAttention, faster than with two widely used implementations, and also with a longer input text, which improves its predictions.
- [src-roberta-2019](src-roberta-2019.md) (uses) RoBERTa: The paper uses a pretrained RoBERTa model to test whether the longer inputs enabled by FlashAttention improve long-document classification.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: FlashAttention is made for the Transformer: it speeds up the attention step of this architecture without changing its result, and it is tested by training Transformer models with it.
- [src-vit-2020](src-vit-2020.md) (uses) ViT: The Vision Transformer is a test case for images: the authors replace the standard attention code in it by FlashAttention, and it trains faster.
- [attention](../concepts/attention.md) (applies) Attention: The paper is about how attention is computed on graphics processors. It gives a faster way to compute it exactly and a second one that skips chosen blocks and so computes it approximately.
- [self-attention](../concepts/self-attention.md) (applies) Self-attention: Self-attention is what FlashAttention computes: the result stays exactly the same, but the order of the work is changed so that the graphics processor reads from and writes to its slow memory far less often.
- [softmax](../concepts/softmax.md) (applies) Softmax: FlashAttention computes softmax one block of attention scores at a time, using running statistics to combine the partial results.
- [src-aging-biology-benchmark-2026](src-aging-biology-benchmark-2026.md) (later-work) Open benchmark for AI in aging biology: A later paper that takes something from this work into its own.
- [src-dinov2-2023](src-dinov2-2023.md) (later-work) DINOv2: A later paper that takes something from this work into its own.
- [src-kimi-k3-2026](src-kimi-k3-2026.md) (later-work) Kimi K3: A later paper that takes something from this work into its own.
- [src-llama-2023](src-llama-2023.md) (later-work) LLaMA: A later paper that takes something from this work into its own.
- [src-mamba-2023](src-mamba-2023.md) (later-work) Mamba: A later paper that sets itself beside this work.
- [src-medical-literature-mining-fm-2025](src-medical-literature-mining-fm-2025.md) (later-work) LEADS: A later paper that takes something from this work into its own.
- [src-mochiagent-2026](src-mochiagent-2026.md) (later-work) MoChiAgent: A later paper that takes something from this work into its own.
- [src-scgpt-2024](src-scgpt-2024.md) (later-work) scGPT: A later paper that takes something from this work into its own.
- [src-toolgen-2024](src-toolgen-2024.md) (later-work) ToolGen: A later paper that takes something from this work into its own.
- [src-vicuna-2023](src-vicuna-2023.md) (later-work) Vicuna: A later paper that takes something from this work into its own.
- [src-virtues-2026](src-virtues-2026.md) (later-work) VirTues: A later paper that takes something from this work into its own.

## Common confusions

- **Exactness and sparsity.** The dense algorithm computes the same mathematical output as dense softmax attention, including the specified mask where one is used. The block-sparse extension adds a fixed restriction to which query–key tiles contribute. So two kinds of mask should be kept apart: a padding mask hides filler positions and belongs to the attention that is computed, while the block mask leaves out real query–key pairs and makes the result approximate. The masked words of BERT's training task (Table 1) are a third thing. As a general point, not from the paper: mathematical equivalence does not imply bitwise agreement between floating-point implementations.
- **Exact and approximate attention.** Methods such as Linformer, Performer and Reformer reduce the computation by approximating attention, so their output differs from that of [softmax](../concepts/softmax.md) attention. Dense FlashAttention changes how the exact result is computed. It does not remove the quadratic computation, so some approximate methods overtake it on long sequences.
- **Memory footprint and memory traffic.** Footprint is the largest amount of GPU memory that is needed at any one time. Traffic counts transfers over the whole operation. With $`d`$ and $`M`$ fixed, the dense algorithm's HBM access term and its arithmetic still scale quadratically in $`N`$, while extra storage grows linearly. Appendix B.5 names three major differences from the earlier memory-efficient attention of Rabe and Staats, which also works in blocks: their method aims at total memory footprint, while FlashAttention aims at memory accesses. The other two are the incremental output update and the explicit backward-pass derivation.
- **Kernel speed and model training speed.** A kernel here is an operation run on the GPU, unlike the learned filter called a kernel in [convolution](../concepts/convolution.md). Measurements of attention alone exclude other model operations. Figure 2 and Appendix E.9 report kernel measurements, while Tables 1 and 2 time training runs.
- **FlashAttention and FlashAttention-2.** This page describes the algorithm of 2022. Several of the later papers linked above use FlashAttention-2, a later version, and the timings on this page are not for that version. *(Context from outside this paper.)*

## Glossary terms

- **IO-aware** — IO stands for input and output, here the reads and writes between the levels of GPU memory. An IO-aware algorithm is designed with these transfers in mind, and not only the amount of arithmetic. FlashAttention even does somewhat more arithmetic in order to have fewer transfers.
- **HBM** — high-bandwidth memory on the GPU that holds the inputs and outputs in the paper's IO model.
- **SRAM** — the smaller, faster on-chip memory used to hold tiles during computation.
- **Tiling** — processing blocks sized to fit in the fast memory and combining their results.
- **Kernel** — an operation executed on the GPU. It loads inputs from HBM, computes, and writes outputs back.
- **Kernel fusion** — doing multiple operations in one GPU kernel, so that an input they share is loaded from HBM once. In training, intermediate values normally still have to be written to HBM for the backward pass.
- **Recomputation** — regenerating the score and weight tiles in the backward pass from blocks of $`Q`$, $`K`$ and $`V`$ and the saved row statistics, instead of storing the tiles. The authors say that it “can be seen as a form of selective gradient checkpointing”, which means keeping only some intermediate values and recomputing the others. They add that the implementations of checkpointing they know of give up speed to save memory, while their recomputation makes the backward pass faster because it needs fewer HBM accesses (§3.1).
- **Softmax normalizer** — the sum of exponentials of the scores after subtracting the row maximum, used to turn those exponentials into weights.

## Quotes

> “accounting for reads and writes between levels of GPU memory” (Abstract, p. 1)

> “far fewer memory accesses” (§1, p. 2, describing exact attention)

## Open Questions

- Can a compiler generate equally efficient kernels from a high-level description across GPU architectures? (§5)
- How should the tiling and recomputation schedule account for transfers between GPUs? (§5 and Appendix D.2)
- How tight a lower bound can be proved at each SRAM size? (§3.2, immediately after Proposition 3)
