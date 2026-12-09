---
title: Graph Attention Networks
type: source
tags: [GNN, attention, self-attention, node-classification]
created: 2026-11-28
last_updated: 2026-11-28
status: draft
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
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Graph Attention Networks (2018)

## TL;DR

A graph attention network (GAT) learns how much of each neighbor's transformed features to mix into a node's new representation. The same rule works on neighborhoods of different sizes and can be applied to entirely new graphs. The paper tests it on document classification in citation networks and multilabel classification on held-out protein-protein interaction (PPI) graphs.

## 🎓 For the newcomer

- **Intuition** — A citation graph represents papers as nodes and citations as links. To classify one paper, start with its features and those of the papers linked to it. GAT learns how strongly each neighbor contributes to the update. Each attention head computes its own weighted mixture before the layer combines the heads.
- **Prerequisites** — [attention](../concepts/attention.md) combines inputs using weights derived from scores. In [self-attention](../concepts/self-attention.md), the items receiving and providing information come from the same input. [src-gcn-2016](src-gcn-2016.md) gives a comparator that uses graph-normalized aggregation.
- **Analogy** — Imagine summarizing each hospital using its own features and a weighted mixture of features from hospitals it has referral links with. The links determine whose features can enter the mixture. The scoring rule determines their weights. This is an analogy for predictive aggregation. Causal interpretation would require separate evidence.
- **Why it mattered** — The paper shows how to make self-attention respect an irregular graph and apply the learned rule to new graphs. The held-out PPI test illustrates that setting.

## Background

Petar Veličković, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Liò, and Yoshua Bengio published this work at ICLR 2018. The admitted source is the local 12-page conference PDF with the ICLR 2018 publication header. The author project page and the authors' [reference implementation](https://github.com/PetarV-/GAT) corroborate its bibliographic identity. The venue year applies to this edition. The filename retains the initial preprint year. Publisher-byte equivalence is unverified.

The problem is to share a local operation across nodes whose neighborhoods have different sizes and no fixed ordering (§1). The authors discuss graph spectral filters, spatial aggregation methods and sequence self-attention. They motivate avoiding a global graph eigendecomposition and allowing feature-dependent contributions within a neighborhood (§§1, 2.2).

## Method

**Graph-masked scoring (§2.1, Eqs. 1–3).** Let node $`i`$ have features $`\vec h_i\in\mathbb R^F`$ and let $`\mathbf W\in\mathbb R^{F'\times F}`$ transform each node with the same weights. For $`j\in\mathcal N_i`$, compute

```math
e_{ij}=a(\mathbf W\vec h_i,\mathbf W\vec h_j),\qquad
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k\in\mathcal N_i}\exp(e_{ik})}.
```

The experiments use the first-order neighbors and $`i`$ itself as $`\mathcal N_i`$. The implemented score is $`e_{ij}=\operatorname{LeakyReLU}(\vec a^\top[\mathbf W\vec h_i\mathbin\Vert\mathbf W\vec h_j])`$, where $`\vec a\in\mathbb R^{2F'}`$, $`\Vert`$ denotes concatenation, and the negative-input slope is $`0.2`$. The framework permits other scoring functions $`a`$.

**Aggregation (§2.1, Eqs. 4–6).** With one head, $`\vec h'_i=\sigma(\sum_{j\in\mathcal N_i}\alpha_{ij}\mathbf W\vec h_j)`$. With $`K`$ independent heads, the hidden-layer features are concatenated to produce $`KF'`$ features. For a multi-head prediction layer, the authors average before applying the final activation:

```math
\begin{aligned}
\vec h'_i &= \mathop{\Vert}_{k=1}^K\sigma\!\left(\sum_{j\in\mathcal N_i}\alpha^k_{ij}\mathbf W^k\vec h_j\right)
&& \text{(hidden layer)}\\ 
\vec h'_i &= \sigma\!\left(\frac{1}{K}\sum_{k=1}^K\sum_{j\in\mathcal N_i}\alpha^k_{ij}\mathbf W^k\vec h_j\right)
&& \text{(prediction layer)}.
\end{aligned}
```

**Experiment settings (§3.3).** The two-layer Cora and Citeseer model uses 8 hidden heads of 8 features each (64 total) with ELU, then one prediction head with softmax. During training, dropout at $`p=0.6`$ applies to both layer inputs and normalized coefficients. L2 regularization uses $`\lambda=0.0005`$. Pubmed uses 8 output heads and $`\lambda=0.001`$, with the other architecture settings carried over. For PPI, the three-layer model uses 4 heads of 256 features each in both hidden layers (1024 features per layer), then 6 heads with 121 features each, averaged before logistic sigmoid. The PPI training uses a batch of 2 graphs and skip connections across the intermediate layer, without L2 regularization or dropout. The models minimize cross-entropy over the training nodes using Adam, with initial learning rate $`0.01`$ for Pubmed and $`0.005`$ for the other datasets. The paper reports early stopping patience of 100 epochs.

**Computational scope (§2.2).** A single head costs $`O(|V|FF'+|E|F')`$ time for $`|V|`$ nodes and $`|E|`$ edges. With fixed feature dimensions, the sparse implementation has storage linear in the counts of nodes and edges. Keeping all neighbors makes the computational footprint vary with the graph. The authors note limitations in sparse batching, redundant work when neighborhoods overlap, and a receptive field bounded by network depth.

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

**Transductive classification accuracy (§3.4 and Table 2).** GAT's values are mean ± standard deviation over 100 runs. GCN-64* is the better of the 64-hidden-feature GCN variants tested with ReLU and ELU, with ReLU selected on all three datasets. Several baseline scores come from prior papers. MoNet's Citeseer entry is a dash in the paper.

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

The PPI control compares learned and uniform weights within the reported GAT architecture. The comparison with GraphSAGE* also involves architecture differences. Figure 2 provides qualitative evidence about the Cora representations. The authors leave interpretation of the learned coefficients to domain-informed follow-up (§3.4).

## Figures

[figure-extract-deferred] The descriptions paraphrase the guarded source captions. Raster export is deferred.

Source: Veličković et al. (2018), *Graph Attention Networks*, Figs. 1–2.

- **Fig. 1** (p. 4). The left panel depicts the scoring mechanism with LeakyReLU. The right panel illustrates 3 independent heads operating on node 1's neighborhood, with the head features concatenated or averaged.
- **Fig. 2** (p. 9). A t-SNE projection of the first hidden layer on Cora. Color indicates class. Edge thickness aggregates the two directional coefficients over all eight heads, $`\sum_{k=1}^K(\alpha^k_{ij}+\alpha^k_{ji})`$.

## Key innovation

The layer combines graph-local aggregation with coefficients computed from node features. Connectivity determines which nodes can contribute and the scorer determines their weights. Sharing the scorer across edges lets the same learned rule operate on graphs outside the training set.

## Lineage

- [src-bahdanau-attention-2014](src-bahdanau-attention-2014.md) (builds-on) — §2.1 says the experimental attention setup closely follows Bahdanau et al. (2015). GAT adapts the scoring idea to transformed feature pairs on graph edges.
- [src-transformer-2017](src-transformer-2017.md) (builds-on) — §1 cites the Transformer demonstration of self-attention as inspiration, and §2.1 connects GAT's use of multiple heads to Vaswani et al. (2017).
- The authors describe a reformulation of the layer as a particular instance of MoNet (§2.2). GCN and GraphSAGE enter the comparison (§§2.2, 3.2–3.4). The PPI configuration uses skip connections (§3.3).

## Connections

- [self-attention](../concepts/self-attention.md) — same-input attention restricted to graph neighbors.
- [src-gcn-2016](src-gcn-2016.md) (contrasts-with) — graph-normalized aggregation provides a baseline for comparing learned attention coefficients.
- [src-resnet-2015](src-resnet-2015.md) — cited for the PPI configuration's skip connections.

## Common confusions

- **GAT and Transformer self-attention.** The reported GAT scorer uses concatenated transformed features and a learned vector, followed by LeakyReLU. Its softmax runs over the allowed neighborhood. The original Transformer's scaled dot-product formula is another choice of score. See [self-attention](../concepts/self-attention.md) and §2.1.
- **Transductive and inductive tests.** The citation benchmarks predict labels on nodes whose feature vectors were available during training. The PPI test assesses entire unseen graphs.
- **Attention coefficients and explanation.** Coefficients determine contributions to a head's weighted sum. Fig. 2 depicts their relative values, and §3.4 leaves their domain interpretation open.

## Glossary terms

- **Graph neighborhood** — the set of nodes eligible to contribute to a node update, including the node itself in the paper's experiments.
- **Masked self-attention** — attention among inputs from the same set, with a rule restricting which pairs participate.
- **Attention head** — an independently parameterized feature transformation and attention computation.
- **Micro-F1** — F1 calculated from pooled classification counts. The PPI scores in the paper are averaged across runs.

## Quotes

> “In all our experiments, these will be exactly the first-order neighbors of i (including i).”

— Veličković et al. (2018), §2.1, p. 3.

## Open Questions

- How could sparse batching handle more graphs while preserving the memory benefits discussed in §2.2?
- How could the model include edge features or predict graph-level labels, both listed as future directions in §4?
- For a hypothetical clinical network, which edges and held-out graphs would represent the prediction setting of interest? This transfer question follows from the two evaluation protocols in §3.1.

