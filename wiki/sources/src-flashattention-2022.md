---
title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"
type: source
tags: [NLP, CV, self-attention, transformer, memory, GPU]
created: 2026-11-27
last_updated: 2026-11-27
status: draft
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
lineage: []
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2022)

## TL;DR

FlashAttention computes dense softmax attention in blocks that fit in fast GPU memory. It keeps the information needed to combine the blocks exactly and regenerates their scores and weights during backpropagation, reducing transfers to and from the GPU's larger memory.

## 🎓 For the newcomer

- **Intuition.** Each query position needs a weighted average of the values it attends to. The weights depend on the scores for the whole row. FlashAttention works through the scores in batches and keeps a running summary that lets it adjust earlier contributions when it sees a new batch.
- **Prerequisites.** [self-attention](../concepts/self-attention.md) explains what the queries, keys and values represent. [softmax](../concepts/softmax.md) explains how the scores become weights. [src-transformer-2017](src-transformer-2017.md) shows where the operation fits in the Transformer.
- **Analogy.** Imagine calculating weighted summaries from a health-record table that is too large for working memory. You can read one chunk at a time and carry forward a weighted sum and the total weight. FlashAttention also tracks the largest score seen so far and rescales its running sums when that reference point changes. This is an analogy about computing a summary in batches.
- **Why it mattered.** By reducing how much data the GPU moves, the authors made the existing attention operation faster in several training setups and fit longer sequences into GPU memory. One application in the paper is classifying long intensive-care discharge summaries.

## Background

Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra and Christopher Ré published the paper in the NeurIPS 2022 proceedings, pp. 16344–16359. Page numbers below refer to the combined proceedings PDF at `raw/papers/src-flashattention-2022.pdf`. Pages 1–16 contain the paper, references and author checklist. Pages 17–35 contain Appendices A–E. [NeurIPS record](https://papers.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html)

Algorithm 0 takes queries, keys and values $`Q,K,V\in\mathbb{R}^{N\times d}`$ and computes $`S=QK^\top`$, $`P=\operatorname{softmax}(S)`$ row by row and $`O=PV`$. The baseline writes the $`N\times N`$ intermediate matrices $`S`$ and $`P`$ to high-bandwidth memory (HBM). Each subsequent operation has to read its inputs back. GPU on-chip SRAM is faster and smaller. Sections 1–2 explain why reducing the number of floating-point operations alone may give little wall-clock benefit when the time is spent moving data.

## Method

**Tiled forward pass.** Algorithm 1 loads a block of keys $`K_j`$ and values $`V_j`$ into SRAM, then works through blocks of queries $`Q_i`$. Each pairing forms a score tile $`S_{ij}=Q_iK_j^\top`$. For each query row, let $`m`$ and $`\ell`$ be the previous maximum and shifted exponential sum and let $`\tilde m`$ and $`\tilde\ell`$ be the corresponding statistics for the new tile. The combined maximum is $`m^{\mathrm{new}}=\max(m,\tilde m)`$ and the new normalizer is

```math
\ell^{\mathrm{new}}=e^{m-m^{\mathrm{new}}}\ell+e^{\tilde m-m^{\mathrm{new}}}\tilde\ell.
```

The output update rescales the previous weighted sum and the new tile's contribution to the same reference maximum and divides by $`\ell^{\mathrm{new}}`$. Appendix C proves by induction that after each key/value block, the running output equals attention over the blocks processed so far. Appendix B.3 gives the fused CUDA forward pass with score scaling, a mask and optional dropout.

**Recomputation during backpropagation.** Algorithm 4 reconstructs the probability tiles from the scores and saved row statistics $`(m,\ell)`$. It regenerates the dropout mask from the saved pseudorandom generator state. Appendix B.2, Eq. (4), rewrites the row reduction $`D_i`$ as $`do_i^\top o_i`$, the dot product of the output gradient and forward output for that query. This lets the kernel form the score gradients from tiles while using vectors of length $`d`$ for that reduction.

**Complexity.** Theorem 1 gives $`O(N^2d)`$ floating-point operations (FLOPs) and $`O(N)`$ additional memory for Algorithm 1 beyond inputs and output. For SRAM size $`M`$ with $`d\leq M\leq Nd`$, Theorem 2 counts $`\Theta(Nd+N^2)`$ HBM accesses for standard attention and $`\Theta(N^2d^2/M)`$ for Algorithm 1. Theorem 5 gives the same respective access orders for the backward passes. Proposition 3 rules out an asymptotic improvement over Algorithm 1's order for every $`M`$ in the stated range simultaneously. Its proof uses the regime $`M=\Theta(Nd)`$.

**Block-sparse extension.** Algorithm 5 skips score tiles excluded by a predefined block mask. It computes attention for that mask, which approximates the unrestricted dense operation. Proposition 4 gives $`\Theta(Nd+N^2d^2s/M)`$ HBM accesses under the same memory-size range, where $`s`$ is the fraction of nonzero blocks. The authors used a fixed butterfly pattern for their downstream block-sparse experiments (§3.3 and Appendix D.1).

## Results

**Matched training comparisons.** Table 1 reports BERT-large training to the MLPerf 1.1 target of 72.0% masked-language-modeling accuracy at sequence length 512, averaged over 10 runs on 8×A100 GPUs. Nvidia's baseline took 20.0 ± 1.5 minutes and FlashAttention took 17.4 ± 1.4 minutes. The implementations started from the same benchmark initialization. Appendix E.1 reports a memory change from 58GB to 32GB at the same batch size.

**GPT-2 on OpenWebText.** Table 2 reports training time on 8×A100 GPUs and validation perplexity (ppl). Appendix E.2 gives the shared training settings and shows nearly overlapping perplexity curves for HuggingFace and FlashAttention.

| GPT-2 model | HuggingFace (days) | Megatron-LM (days) | FlashAttention (days) | OpenWebText (ppl across implementations) |
| --- | ---: | ---: | ---: | ---: |
| Small | 9.5 | 4.7 | 2.7 | 18.2 |
| Medium | 21.0 | 11.5 | 6.9 | 14.2 |

**Longer context.** Table 4 lists GPT-2 small with Megatron-LM at 1k context at 18.2 ppl and 4.7 days. FlashAttention at 4k lists 17.2 ppl and 3.6 days. The prose and caption report a perplexity improvement of 0.7 for that comparison, which differs from the change implied by the table entries.

Table 5 reports document-classification micro $`F_1`$ for pretrained RoBERTa with FlashAttention as context length changes. On MIMIC-III discharge summaries, it reports 52.8 at 512 and 57.1 at 16384. On ECtHR legal documents, it reports 72.2 at 512 and 80.7 at 8192.

**Long Range Arena.** Table 3 reports average accuracy of 59.3 with standard attention, 59.8 with dense FlashAttention and 59.6 with block-sparse FlashAttention across the five tasks. The reported training speedups relative to standard attention are 2.4× and 2.8× respectively. Appendix E.3 defines the aggregation as the geometric mean of task-specific wall-clock speedups and documents how unreproduced baseline scores were handled. In the separate long-sequence experiments, dense FlashAttention reached 61.4% accuracy on Path-X (16K) and block-sparse FlashAttention reached 63.1% on Path-256 (64K) after pretraining on Path-64 and transferring to the target task (Table 6, Appendix E.3).

**Kernel measurements.** Figure 2 (left) reports 66.6 and 75.2 GFLOPs, 35.3 and 4.4 GB of HBM reads and writes, and 35.1 and 11.7 ms for standard attention and dense FlashAttention respectively. The forward-plus-backward measurement uses sequence length 1024, head dimension 64, 16 heads, batch size 64, a key-padding mask and no dropout on an A100. Figure 3 and Appendix E.9 use a different attention-only setup. For example, Table 16 reports 8.29 versus 2.55 ms for PyTorch attention versus dense FlashAttention at length 1024 with dropout and masking. Table 26 reports 1184 versus 209 MB at that length in the combined pass without dropout or masking.

**Scope of the speedups.** In Appendix E.4, training ViT-base on ImageNet took 29.1 hours with the timm implementation and 19.5 with FlashAttention, with 81.8% top-1 validation accuracy in both cases (Table 9). Tables 11 and 12 compare against automatic fusion and Apex FMHA. Apex FMHA had a combined time of 0.27 ms versus 0.28 ms for FlashAttention at length 128 in its configuration. Appendices E.7–E.9 examine roofline headroom and variation with GPU, head dimension, masking and dropout.

## Figures

**[figure-extract-deferred]** Raster extraction is deferred. Descriptions follow the figure captions and accompanying discussion in the combined PDF.

Source: Dao et al. (2022), *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*.

- **Figure 1 (p. 2).** GPU memory hierarchy, the direction of transfers in the tiled computation and a GPT-2 attention timing comparison.
- **Figure 2 (p. 6).** A measured trade-off between FLOPs and memory transfers, the effect of tile size, and runtime at different block-sparsity levels.
- **Figure 3 (p. 9).** Forward-plus-backward runtime and attention memory footprint as sequence length grows.
- **Figure 4 (p. 26).** The validation perplexity curves for GPT-2 small and medium with HuggingFace and FlashAttention.
- **Figure 5 (p. 28).** Roofline analysis of the forward pass on an A100.
- **Figures 6–7 (p. 29).** Speedups over standard PyTorch attention on an A100, including the head-dimension-128 setting in Figure 7.
- **Figures 8–9 (p. 30).** Speedups on an RTX 3090 and on a T4. The T4 plot covers combined forward/backward and forward-only timings.

## Key innovation

The design combines tiled softmax and selective recomputation with the GPU memory hierarchy in mind. The fused kernel keeps the large score and probability tiles on chip where they are used. It transfers inputs, output blocks and row statistics through HBM. The authors formalize that data movement and measure cases where spending extra FLOPs reduces runtime.

## Lineage

Section 3.1 describes the authors' softmax decomposition as “we decompose the large softmax with scaling” and cites Kitaev et al. (Reformer, [53]), Milakov and Gimelshein (online softmax normalization, [62]), and Rabe and Staats (memory-efficient self-attention, [69]) together. Appendix B.1 credits the normalization technique to [62] and cites [53, 69] as prior uses. The comparison in Appendix B.5 identifies the incremental output update and explicit backward-pass derivation as differences from Rabe and Staats. Appendix A connects the analysis to Aggarwal and Vitter's I/O complexity work [1]. It motivates the fixed pattern by the expressivity of “butterfly matrices” [16, 67] and their products [17, 21]. The experiments use the fixed mask from Pixelated Butterfly [18]. Appendix E.6 identifies Apex FMHA code as the implementation starting point.

## Connections

- [self-attention](../concepts/self-attention.md) (implements) and [computes in tiles](../concepts/softmax.md) are the operations being reorganized.
- [implements its attention operation](src-transformer-2017.md) supplies the architecture context (§1, [86]).
- [evaluates on](src-bert-2018.md), [evaluates on](src-gpt-2-2019.md) and [evaluates on](src-vit-2020.md) give model context for §4 and Appendix E.

## Common confusions

- **Exactness and sparsity.** The dense algorithm computes the same mathematical output as dense softmax attention, including the specified mask where one is used. The block-sparse extension adds a fixed restriction to which query–key tiles contribute. Mathematical equivalence does not imply bitwise agreement between floating-point implementations.
- **Memory footprint and memory traffic.** Footprint is the amount of storage needed at a given time. Traffic counts transfers over the whole operation. With $`d`$ and $`M`$ fixed, the dense algorithm's HBM access term and its arithmetic still scale quadratically in $`N`$, while extra storage grows linearly.
- **Kernel speed and model training speed.** Measurements of attention alone exclude other model operations. Figure 2 and Appendix E.9 report kernel measurements, while Tables 1 and 2 time training runs.

## Glossary terms

- **HBM** — high-bandwidth memory on the GPU that holds the inputs and outputs in the paper's IO model.
- **SRAM** — the smaller, faster on-chip memory used to hold tiles during computation.
- **Tiling** — processing blocks sized to fit in the fast memory and combining their results.
- **Kernel fusion** — doing multiple operations in one GPU kernel to avoid repeated reads and writes of intermediate data.
- **Softmax normalizer** — the sum of exponentials of the scores after subtracting the row maximum, used to turn those exponentials into weights.

## Quotes

> “accounting for reads and writes between levels of GPU memory” (Abstract, p. 1)

> “far fewer memory accesses” (§1, p. 2, describing exact attention)

## Open Questions

- Can a compiler generate equally efficient kernels from a high-level description across GPU architectures? (§5)
- How should the tiling and recomputation schedule account for transfers between GPUs? (§5 and Appendix D.2)
- How tight a lower bound can be proved at each SRAM size? (§3.2, immediately after Proposition 3)

