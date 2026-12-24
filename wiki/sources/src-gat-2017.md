---
title: Graph Attention Networks
type: source
tags: [GNN, attention, self-attention, node-classification]
created: 2026-11-28
last_updated: 2026-12-24
status: cross-verified
sources: [velickovic2018gat]
citation_key: velickovic2018gat
url: https://petar-v.com/GAT/
year: 2018
venue: ICLR 2018
category: nlp
architecture_family: other
paradigm: supervised
task: node-classification
key_innovation: A graph attentional layer learns feature-dependent weights for aggregating a node's neighbors using a shared attention mechanism restricted by graph connectivity.
lineage: [bahdanau2015neural, vaswani2017attention]
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 5b0652b9 + Claude FIX-1, FIX-2, FIX-3, FIX-4): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all two chunks CLEAN, report _meta/audit-reports/2026-12-17-1541-src-gat-2017.md
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Graph Attention Networks (2018)

## TL;DR

A graph attention network (GAT) learns how much of each neighbor's transformed features to mix into a node's new representation. The same rule works on neighborhoods of different sizes and can be applied to entirely new graphs. The paper tests it on document classification in citation networks and multilabel classification on held-out protein-protein interaction (PPI) graphs.

## 🎓 For the newcomer

- **Intuition** — A citation graph represents papers as nodes and citations as links. To classify one paper, start with its features and those of the papers linked to it. GAT learns how strongly each neighbor contributes to the update. Each attention head computes its own weighted mixture before the layer combines the heads.
- **Prerequisites** — [attention](../concepts/attention.md) combines inputs using weights derived from scores. In [self-attention](../concepts/self-attention.md), the items receiving and providing information come from the same input. [src-gcn-2016](src-gcn-2016.md) gives a comparator that uses graph-normalized aggregation.
- **Analogy** — Imagine summarizing each hospital using its own features and a weighted mixture of features from hospitals it has referral links with. The links determine whose features can enter the mixture. The scoring rule determines their weights. This is an analogy for predictive aggregation. Causal interpretation would require separate evidence.
- **Why it mattered** — The paper shows how to make self-attention respect an irregular graph and apply the learned rule to new graphs. The held-out PPI test illustrates that setting.

## Background

Petar Veličković, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Liò, and Yoshua Bengio published this work at ICLR 2018. A footnote of the paper links an [example implementation](https://github.com/PetarV-/GAT) (p. 7).

The problem is to share a local operation across nodes whose neighborhoods have different sizes and no fixed ordering (§§1, 2.2). The authors discuss graph spectral filters, spatial aggregation methods and sequence self-attention. They motivate avoiding a global graph eigendecomposition and allowing feature-dependent contributions within a neighborhood (§§1, 2.2).

GAT is a graph-learning method, not a language model. Its citation-network benchmarks classify documents whose node features are bag-of-words vectors, and its PPI benchmark uses protein-protein interaction graphs of human tissues (§3.1). The page's `nlp` category is a navigation filing for the document-classification benchmarks, not a description of the method.

## Method

**Graph-masked scoring (§2.1, Eqs. 1–3).** Let node $`i`$ have features $`\vec h_i\in\mathbb R^F`$ and let $`\mathbf W\in\mathbb R^{F'\times F}`$ transform each node with the same weights. For $`j\in\mathcal N_i`$, compute

```math
e_{ij}=a(\mathbf W\vec h_i,\mathbf W\vec h_j),\qquad
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k\in\mathcal N_i}\exp(e_{ik})}.
```

The experiments use the first-order neighbors and $`i`$ itself as $`\mathcal N_i`$. The implemented score is $`e_{ij}=\mathop{\mathrm{LeakyReLU}}\nolimits(\vec a^\top[\mathbf W\vec h_i\mathbin\Vert\mathbf W\vec h_j])`$, where $`\vec a\in\mathbb R^{2F'}`$, $`\Vert`$ denotes concatenation, and the negative-input slope is $`0.2`$. The framework permits other scoring functions $`a`$.

**Aggregation (§2.1, Eqs. 4–6).** With one head, $`\vec h'_i=\sigma(\sum_{j\in\mathcal N_i}\alpha_{ij}\mathbf W\vec h_j)`$. The authors found extending the mechanism to multi-head attention beneficial for stabilizing the learning process of self-attention. With $`K`$ independent heads, the hidden-layer features are concatenated to produce $`KF'`$ features. For a multi-head prediction layer, the authors average before applying the final activation:

```math
\begin{aligned}
\vec h'_i &= \mathop{\Vert}_{k=1}^K\sigma\!\left(\sum_{j\in\mathcal N_i}\alpha^k_{ij}\mathbf W^k\vec h_j\right)
&& \text{(hidden layer)}\\ 
\vec h'_i &= \sigma\!\left(\frac{1}{K}\sum_{k=1}^K\sum_{j\in\mathcal N_i}\alpha^k_{ij}\mathbf W^k\vec h_j\right)
&& \text{(prediction layer)}.
\end{aligned}
```

**Experiment settings (§3.3).** The two-layer Cora and Citeseer model uses 8 hidden heads of 8 features each (64 total) with ELU, then one prediction head with softmax. Its architectural hyperparameters were optimized on Cora and reused for Citeseer. During training, dropout at $`p=0.6`$ applies to both layer inputs and normalized coefficients. L2 regularization uses $`\lambda=0.0005`$. Pubmed's training set of 60 examples required slight changes: 8 output heads and $`\lambda=0.001`$, with the other architecture settings carried over. For PPI, the three-layer model uses 4 heads of 256 features each in both hidden layers (1024 features per layer), then 6 heads with 121 features each, averaged before logistic sigmoid. The PPI training uses a batch of 2 graphs and skip connections across the intermediate layer, without L2 regularization or dropout; the authors state that the training sets for this task are sufficiently large and that they found no need to apply either. The models minimize cross-entropy over the training nodes using Adam, with initial learning rate $`0.01`$ for Pubmed and $`0.005`$ for the other datasets. The paper reports early stopping patience of 100 epochs.

**Computational scope (§2.2).** A single head costs $`O(|V|FF'+|E|F')`$ time for $`|V|`$ nodes and $`|E|`$ edges. The sparse implementation has storage linear in the number of nodes and edges. Using the entire neighborhood comes at the expense of a variable computational footprint, which the authors describe as still on par with methods like GCN. Applying multi-head attention multiplies the storage and parameter requirements by a factor of $`K`$. The authors note further limitations. The tensor framework they used supports sparse matrix multiplication only for rank-2 tensors, which limits batching in the current implementation, especially for datasets with multiple graphs. Depending on the regularity of the graph, GPUs may not offer major benefits over CPUs in these sparse scenarios. The receptive field is upper-bounded by network depth, as for GCN and similar models; the authors add that techniques such as skip connections could extend the depth. Parallelization across all graph edges, especially in a distributed manner, may involve much redundant computation, because neighborhoods often highly overlap in graphs of interest.

## Results

**Evaluation protocols (§3.1 and Table 1).** On the citation networks, nodes are documents and edges are undirected citations. Training can access all node features and uses labels from 20 training nodes per class. Each PPI graph corresponds to a human tissue, with multilabel prediction and entire test graphs held out during training. Counts follow Table 1.

| Quantity | Cora | Citeseer | Pubmed | PPI |
| --- | --- | --- | --- | --- |
| Task | Transductive | Transductive | Transductive | Inductive |
| Nodes | 2708 (1 graph) | 3327 (1 graph) | 19717 (1 graph) | 56944 (24 graphs) |
| Edges | 5429 | 4732 | 44338 | 818716 |
| Features per node | 1433 | 3703 | 500 | 50 |
| Classes | 7 | 6 | 3 | 121 (multilabel) |
| Training nodes | 140 | 120 | 60 | 44906 (20 graphs) |
| Validation nodes | 500 | 500 | 500 | 6514 (2 graphs) |
| Test nodes | 1000 | 1000 | 1000 | 5524 (2 graphs) |

**Transductive classification accuracy (§3.4 and Table 2).** GAT's values are mean ± standard deviation over 100 runs. GCN-64* is the better of the 64-hidden-feature GCN variants tested with ReLU and ELU, with ReLU selected on all three datasets. For state-of-the-art techniques, the paper reuses the metrics already reported by Kipf & Welling (2017) and Monti et al. (2016); it also gives a per-node shared MLP classifier that does not use the graph structure. For SemiEmb on Pubmed, see the Knowledge Conflict section. The Chebyshev row is the maximum reported for filter orders $`K=2`$ and $`K=3`$. MoNet's Citeseer entry is a dash in the paper.

| Method | Cora | Citeseer | Pubmed |
| --- | --- | --- | --- |
| MLP | 55.1% | 46.5% | 71.4% |
| ManiReg (Belkin et al., 2006) | 59.5% | 60.1% | 70.7% |
| SemiEmb (Weston et al., 2012) | 59.0% | 59.6% | 71.7% |
| LP (Zhu et al., 2003) | 68.0% | 45.3% | 63.0% |
| DeepWalk (Perozzi et al., 2014) | 67.2% | 43.2% | 65.3% |
| ICA (Lu & Getoor, 2003) | 75.1% | 69.1% | 73.9% |
| Planetoid (Yang et al., 2016) | 75.7% | 64.7% | 77.2% |
| Chebyshev (Defferrard et al., 2016) | 81.2% | 69.8% | 74.4% |
| GCN (Kipf & Welling, 2017) | 81.5% | 70.3% | 79.0% |
| MoNet (Monti et al., 2016) | 81.7 ± 0.5% | — | 78.8 ± 0.3% |
| GCN-64* | 81.4 ± 0.5% | 70.9 ± 0.5% | 79.0 ± 0.3% |
| GAT (ours) | 83.0 ± 0.7% | 72.5 ± 0.7% | 79.0 ± 0.3% |

GAT has the highest listed mean accuracy for Cora and Citeseer and ties the highest listed Pubmed score.

**Inductive PPI node classification (§3.4 and Table 3).** The metric is micro-averaged F1 on nodes in the two unseen test graphs. GAT and Const-GAT are reported over 10 runs, with the ± entries as printed. Const-GAT keeps the architecture and uses $`a(x,y)=1`$, yielding equal weights among the included neighbors. GraphSAGE* is the authors' architecture-modified GraphSAGE-LSTM comparator. The other named GraphSAGE values use the prior paper's supervised results.

| Method | PPI micro-F1 |
| --- | --- |
| Random | 0.396 |
| MLP | 0.422 |
| GraphSAGE-GCN (Hamilton et al., 2017) | 0.500 |
| GraphSAGE-mean (Hamilton et al., 2017) | 0.598 |
| GraphSAGE-LSTM (Hamilton et al., 2017) | 0.612 |
| GraphSAGE-pool (Hamilton et al., 2017) | 0.600 |
| GraphSAGE* | 0.768 |
| Const-GAT (ours) | 0.934 ± 0.006 |
| GAT (ours) | 0.973 ± 0.002 |

The PPI control compares learned and uniform weights within the reported GAT architecture. The authors add GraphSAGE* to evaluate the benefits of aggregating across the entire neighborhood (§3.4). It is a three-layer GraphSAGE-LSTM, so the comparison with GAT also differs in architecture. Figure 2 provides qualitative evidence about the Cora representations. The authors leave interpretation of the learned coefficients to domain-informed follow-up (§3.4).

## Figures

[figure-extract-deferred] The descriptions paraphrase the guarded source captions. Raster export is deferred.

Source: Veličković et al. (2018), *Graph Attention Networks*, Figs. 1–2.

- **Fig. 1** (p. 4). The left panel depicts the scoring mechanism with LeakyReLU. The right panel illustrates 3 independent heads operating on node 1's neighborhood, with the head features concatenated or averaged.
- **Fig. 2** (p. 9). A t-SNE projection of the first hidden layer on Cora. Color indicates class. Edge thickness aggregates the two directional coefficients over all eight heads, $`\sum_{k=1}^K(\alpha^k_{ij}+\alpha^k_{ji})`$.

## Key innovation

The layer combines graph-local aggregation with coefficients computed from node features. Connectivity determines which nodes can contribute and the scorer determines their weights. Sharing the scorer across edges lets the same learned rule operate on graphs outside the training set.

## Lineage

**Grew out of**

- [Bahdanau attention](src-bahdanau-attention-2014.md) (`bahdanau2015neural`; method). For: Graph attention networks. Kept: The attentional setup: a small learned network scores pairs and the scores, normalised, weight a sum. Changed: The scores are computed between a node and its neighbours in a graph (masked self-attention) instead of within a translation model, and every layer consists of this step. “The particular attentional setup utilized by us closely follows the work of Bahdanau et al. (2015)—but the framework is agnostic to the particular choice of attention mechanism.” (PDF p. 3)
- [Transformer](src-transformer-2017.md) (`vaswani2017attention`; idea). For: Graph attention networks. Kept: The idea that self-attention alone can carry a whole model; also attention with several heads. Changed: Attention runs over the neighbours of a node in a graph instead of over a sequence, and serves node classification. “Vaswani et al. (2017) showed that not only self-attention can improve a method based on RNNs or convolutions, but also that it is sufficient for constructing a powerful model” (PDF p. 2)

**Source not named**

- Masked attention, that is, restricting attention to the neighbours of a node: presented without a source.

## Connections

- [src-bahdanau-attention-2014](src-bahdanau-attention-2014.md) (builds-on) Bahdanau attention: GAT's way of computing attention closely follows the work of Bahdanau and co-authors: a small neural network scores how much one item matters for another. In their work the items are positions in a sentence and its translation; in GAT they are neighbouring nodes of a graph.
- [src-transformer-2017](src-transformer-2017.md) (builds-on) Transformer: GAT is inspired by the Transformer paper's finding that self-attention alone suffices for a powerful translation model, and carries the idea over to graphs. Like the Transformer, it also runs several attention computations side by side.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: The GAT models are trained with Adam, the method that adjusts a network's weights step by step to reduce its errors.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: In the GAT model for graphs never seen in training, the authors add skip connections, which let information pass around a layer, across the middle attention layer. They cite ResNet for them.
- [src-gcn-2016](src-gcn-2016.md) (compares-with) GCN: The graph convolutional network is one of the methods GAT is tested against. Unlike it, GAT can give the neighbours of one node different importance and learns these weights from the data.
- [src-lstm-1997](src-lstm-1997.md) (compares-with) LSTM: Graph Attention Networks combine information from neighbouring points without assuming an order among them. The paper sets this beside a rival method, one version of which uses an LSTM, a network that reads items one after another, and so needs the neighbours in some order.
- [self-attention](../concepts/self-attention.md) (applies) Self-attention: Self-attention is what GAT’s layers consist of. Each node of a graph gets its new description by weighing the information held by its direct neighbours and by itself.

## Common confusions

- **GAT and Transformer self-attention.** The paper calls its layer self-attention (§2.1, §4), but its scorer is not the form that [self-attention](../concepts/self-attention.md) defines, a scaled dot product between queries and keys projected from one sequence. In the paper's experiments, GAT has no query/key/value split and no dot product between a query and a key: its attention mechanism is a single-layer feedforward neural network, a learned vector applied to the concatenated transformed features of the pair and followed by LeakyReLU (§2.1). The paper says its attentional setup closely follows Bahdanau et al. (2015) (§2.1), whose scorer [attention](../concepts/attention.md) describes as a single-layer MLP rather than a scaled dot product; that page also contrasts additive and dot-product attention. GAT's softmax runs over the allowed neighborhood. The authors say that the framework is agnostic to the particular choice of attention mechanism (§2.1). GAT's mask is the graph neighborhood: node $`i`$ attends only to $`j\in\mathcal N_i`$. It is not the decoder mask described on [self-attention](../concepts/self-attention.md), which hides later positions of a sequence.
- **Transductive and inductive tests.** The citation benchmarks predict labels on nodes whose feature vectors were available during training. The PPI test assesses entire unseen graphs.
- **Attention coefficients and explanation.** Coefficients determine contributions to a head's weighted sum. Fig. 2 depicts their relative values, and §3.4 leaves their domain interpretation open.

## Glossary terms

- **Graph neighborhood** — the set of nodes eligible to contribute to a node update, including the node itself in the paper's experiments.
- **Masked self-attention** — attention among inputs from the same set, with a rule restricting which pairs participate. In GAT the rule is the graph neighborhood (§2.1).
- **Attention head** — an independently parameterized feature transformation and attention computation.
- **Micro-F1** — F1 calculated from pooled classification counts. In Table 3, the GAT and Const-GAT scores are averages over 10 runs (§3.4).

## Quotes

> “In all our experiments, these will be exactly the first-order neighbors of i (including i).”

— Veličković et al. (2018), §2.1, p. 3.

## Knowledge Conflict

- **SemiEmb on Pubmed.** This page's Table 2 gives 71.7%, as the GAT paper's Table 2 prints it (p. 8), and the paper says it reuses the metrics already reported in Kipf & Welling (2017) and Monti et al. (2016) for state-of-the-art techniques (§3.4). [src-gcn-2016](src-gcn-2016.md) gives the same cell of Kipf & Welling's Table 2 as 71.1. This page keeps the value its source prints.

## Open Questions

- How could sparse batching handle more graphs while preserving the memory benefits discussed in §2.2?
- How could the model include edge features or predict graph-level labels, both listed as future directions in §4?
- For a hypothetical clinical network, which edges and held-out graphs would represent the prediction setting of interest? This transfer question follows from the two evaluation protocols in §3.1.
