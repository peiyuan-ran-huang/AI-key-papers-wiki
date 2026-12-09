---
title: Semi-Supervised Classification with Graph Convolutional Networks
type: source
tags: [CNN, GCN, graph-learning, semi-supervised-learning, node-classification]
created: 2026-11-27
last_updated: 2026-11-27
status: draft
sources: [kipf2017gcn]
citation_key: kipf2017gcn
url: "https://openreview.net/forum?id=SJU4ayYgl"
year: 2017
venue: ICLR 2017
category: nlp
architecture_family: cnn
paradigm: other
task: node-classification
key_innovation: "A first-order spectral approximation motivates a renormalized graph convolution that learns from node features and their neighbors under sparse label supervision."
lineage: [bruna2014spectral, defferrard2016convolutional]
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Semi-Supervised Classification with Graph Convolutional Networks (2017)

## TL;DR

Thomas N. Kipf and Max Welling train a graph convolutional network (GCN) to classify nodes when only some nodes have labels. Each layer combines a node's current features with features from linked nodes, and the training loss uses the labels available for training.

## 🎓 For the newcomer

- **Intuition.** Imagine classifying papers by topic. You can read a paper's own words and also look at which papers it cites or is cited by. The network learns how to use both kinds of information. Each layer passes features across one step of the citation graph, so a second layer can bring in information from two steps away.
- **Prerequisites.** [convolution](../concepts/convolution.md) for reusing a shared operation across neighborhoods and [embedding-space](../concepts/embedding-space.md) for representing each node by a vector. A graph is a set of nodes and edges linking pairs of nodes.
- **Analogy.** Imagine predicting an outcome in a linked cohort with observed outcomes for a small subset of participants. Each participant has their own covariates and defined links to other participants. The prediction model could use linked participants' covariates while computing training error only for participants with observed outcomes. The analogy concerns prediction.
- **Why it mattered.** The paper shows how to fit a graph convolutional classifier end to end on a known graph using both its links and node features. Its citation-network and knowledge-graph experiments give concrete examples of that design with few training labels.

## Background

The paper studies **transductive node classification**. The feature vectors and edges of the graph are available while fitting the model, including those for nodes whose labels are held out. The task is to predict those missing labels on that graph (Sections 1, 3 and 4.2).

Earlier graph-based approaches discussed in Sections 1 and 4.1 encourage nearby predictions to agree through a graph Laplacian penalty or learn graph embeddings as part of a separate pipeline. Kipf and Welling put the graph into the predictor $`f(X,A)`$ and retain a supervised loss on labeled training nodes.

The source is the supplied ICLR 2017 conference PDF, including Appendices A and B. The ICLR year is the publication year. The filename uses the year of the initial preprint. The classification tag follows the document and knowledge-graph entity tasks among the vault's available categories. The paper describes the architecture as a graph-structured variant of a CNN and the learning paradigm as semi-supervised.

## Method

**Layer rule (Eq. 2).** For an undirected graph with binary or weighted adjacency $`A`$, define $`\tilde A=A+I_N`$ and its degree matrix by $`\tilde D_{ii}=\sum_j\tilde A_{ij}`$. The network initializes $`H^{(0)}=X`$ and computes

```math
H^{(l+1)}=\sigma\left(\tilde D^{-1/2}\tilde A\tilde D^{-1/2}H^{(l)}W^{(l)}\right).
```

The added self-edge lets each node contribute its own features. The normalization uses degrees at both endpoints. $`W^{(l)}`$ is a trainable matrix shared across the nodes at layer $`l`$. The same adjacency structure is reused across layers.

**Spectral motivation (Sections 2.1–2.2).** A spectral filter scales the coefficients of a graph signal in the eigenvector basis of the normalized Laplacian $`L=I_N-D^{-1/2}AD^{-1/2}`$. A truncated Chebyshev expansion replaces the eigenvector-based computation with a polynomial in the rescaled Laplacian (Eq. 5). The paper takes $`K=1`$, approximates $`\lambda_{\max}\approx 2`$, and ties the two scalar coefficients as $`\theta=\theta'_0=-\theta'_1`$. This gives $`\theta(I_N+D^{-1/2}AD^{-1/2})x`$ (Eq. 7). It then replaces the operator in parentheses with $`\tilde D^{-1/2}\tilde A\tilde D^{-1/2}`$ to alleviate instability when layers are stacked. This last step is the paper's renormalization trick. Section 2.2 reports filtering complexity $`O(|\mathcal E|FC)`$ for $`C`$ input channels and $`F`$ output channels.

**Classifier and loss (Eqs. 9–10).** With $`\hat A=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}`$, the two-layer example uses

```math
Z=f(X,A)=\operatorname{softmax}\left(\hat A\operatorname{ReLU}(\hat A XW^{(0)})W^{(1)}\right),
\qquad
\mathcal L=-\sum_{l\in\mathcal Y_L}\sum_{f=1}^F Y_{lf}\ln Z_{lf}.
```

The softmax is row-wise and $`\mathcal Y_L`$ indexes labeled training nodes for this loss. The reported implementation uses sparse-dense matrix products and full-batch updates. Every node's input can help form representations, even though the loss uses only the training labels.

**Evaluation protocol (Sections 5.1–5.2).** The citation networks use bag-of-words document features and undirected citation edges, with 20 training labels per class. NELL is converted to an undirected bipartite graph with relation nodes and one training label per class. Table 1 lists 5,414 features for NELL as reported by Yang et al. Section 5.1 describes the authors' expanded representation, with a 61,278-dimensional sparse feature vector per node after adding relation-node indicators. Unless specified otherwise, the two-layer model uses a test set of 1,000 labeled examples and 500 validation labels for hyperparameter selection. The citation-network hyperparameters are chosen on Cora and reused for Citeseer and Pubmed. Section 5.2 reports Adam with learning rate 0.01, a maximum of 200 epochs and early stopping after 10 consecutive epochs without a decrease in validation loss.

## Results

**Dataset statistics (Table 1).** These are the statistics reported from Yang et al. The label rate divides the number of labeled training nodes by the total nodes.

| Dataset | Type | Nodes | Edges | Classes | Features | Label rate |
|---|---|---:|---:|---:|---:|---:|
| Citeseer | Citation network | 3,327 | 4,732 | 6 | 3,703 | 0.036 |
| Cora | Citation network | 2,708 | 5,429 | 7 | 1,433 | 0.052 |
| Pubmed | Citation network | 19,717 | 44,338 | 3 | 500 | 0.003 |
| NELL | Knowledge graph | 65,755 | 266,144 | 210 | 5,414 | 0.001 |

**Node classification (Table 2).** The values are accuracy in percent. Parentheses hold wall-clock training seconds until convergence. Planetoid* is its best reported variant for each dataset. Section 6.1 attributes accuracy for the baselines other than ICA to Yang et al. The authors ran ICA 100 times with random node orderings, and GCN on the fixed splits 100 times with random weight initializations. For the separate GCN random-split row, the paper reports mean test accuracy and standard error over 10 randomly drawn splits.

| Method | Citeseer | Cora | Pubmed | NELL |
|---|---:|---:|---:|---:|
| ManiReg | 60.1 | 59.5 | 70.7 | 21.8 |
| SemiEmb | 59.6 | 59.0 | 71.1 | 26.7 |
| LP | 45.3 | 68.0 | 63.0 | 26.5 |
| DeepWalk | 43.2 | 67.2 | 65.3 | 58.1 |
| ICA | 69.1 | 75.1 | 73.9 | 23.1 |
| Planetoid* | 64.7 (26s) | 75.7 (13s) | 77.2 (25s) | 61.9 (185s) |
| GCN (this paper) | 70.3 (7s) | 81.5 (4s) | 79.0 (38s) | 66.0 (48s) |
| GCN (rand. splits) | 67.9 ± 0.5 | 80.1 ± 0.5 | 78.9 ± 0.7 | 58.4 ± 1.7 |

The GCN has the highest reported accuracy among the fixed-split rows on these four datasets. GCN and Planetoid timing used the same GPU-equipped hardware. The GCN timings include validation-error evaluation.

**Propagation variants (Table 3).** Both layers use the chosen propagation model. Mean classification accuracy is over 100 runs with random weight initializations.

| Propagation model | Citeseer | Cora | Pubmed |
|---|---:|---:|---:|
| Chebyshev filter, $`K=3`$ | 69.8 | 79.5 | 74.4 |
| Chebyshev filter, $`K=2`$ | 69.6 | 81.2 | 73.8 |
| First-order model (Eq. 6) | 68.3 | 80.0 | 77.5 |
| Single parameter (Eq. 7) | 69.3 | 79.2 | 77.4 |
| Renormalization trick (Eq. 8) | 70.3 | 81.5 | 79.0 |
| First-order term only | 68.7 | 80.5 | 77.8 |
| Multi-layer perceptron | 46.5 | 55.1 | 71.4 |

**Model depth (Appendix B).** The depth study uses 5-fold cross-validation with all labels on Citeseer, Cora and Pubmed. The paper reports its best results with 2 or 3 layers in this study, and describes training difficulty beyond 7 layers without residual connections. The residual variant carries the input of each modified hidden layer past the activation in Eq. 14.

## Figures

[figure-extract-deferred] Descriptions use the captions and the annotation-safe renders. Raster copies are deferred.

Source: Kipf and Welling (2017), *Semi-Supervised Classification with Graph Convolutional Networks*, Figs. 1–5.

- **Fig. 1, p. 4.** The left panel depicts the same pattern of edges within the input and output layers, with labels attached to selected outputs. The right panel is a t-SNE view of hidden activations on Cora with 5% of the labels used for training. Colors denote document class.
- **Fig. 2, p. 8.** CPU and GPU training time per epoch on simulated random graphs. The asterisk marks an out-of-memory error for the GPU at the plotted 10M-edge point. Timing is averaged over 100 epochs under the paper's setup (Section 6.3).
- **Fig. 3, p. 12.** Zachary's karate club network and a representative embedding from a randomly initialized, untrained 3-layer GCN. The coloring shows the modularity-based communities.
- **Fig. 4, p. 13.** The karate club embeddings change over training. The gray outlines identify the labeled training nodes, one per class, and the gray links depict graph edges.
- **Fig. 5, p. 14.** Training and test accuracy by depth in the Appendix B all-labels experiment. Dashed lines show the standard GCN, solid lines show the residual variant, and shading denotes standard error.

## Key innovation

Use one shared trainable transformation per layer with degree-normalized aggregation of nearby features on an undirected graph. Adding self-edges before computing the degrees gives the classifier a way to preserve a contribution from each node's own features while stacking local operations.

## Lineage

- **Builds on.** Section 4.2 says the method is based on the spectral graph CNN frameworks of Bruna et al. (2014), *Spectral Networks and Locally Connected Networks on Graphs*, and Defferrard et al. (2016), *Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering*. The named frameworks are the two bibliographic predecessors. Sections 2.1–2.2 explain how the GCN simplifies the localized filter.
- **Related derivation tools.** Hammond et al. (2011) supply the Chebyshev approximation in Section 2.1. Appendix A interprets the resulting update by replacing the hash step in its presentation of Weisfeiler–Lehman with a trainable differentiable function.
- **Proposed extensions.** Section 7.2 discusses neighborhood-aware mini-batching and a learnable self-edge weight as directions for extending the approach.

## Connections

- [convolution](../concepts/convolution.md) (generalizes) for the shared, local transformation idea. The adjacency matrix supplies the neighborhoods here.
- [embedding-space](../concepts/embedding-space.md) (illustrates) through the Cora hidden-activation visualization and the karate club node vectors.
- [src-adam-2014](src-adam-2014.md) (uses) for optimization in Section 5.2 and Appendices A and B.
- [uses residual connections in an ablation](src-resnet-2015.md) through the deeper residual variant in Appendix B.

## Common confusions

- **Node and graph classification.** A node classifier assigns a label to each node of a graph. A graph classifier assigns a label to the graph as a whole. Section 4.2 contrasts these uses.
- **Features and labels.** The full graph enters the forward pass, and the supervised loss sums over training labels only. In particular, access to the feature vector of a test node is part of the reported transductive setting.
- **Feature aggregation and label propagation.** This GCN transforms and mixes features in its hidden layers. Section 7.1 distinguishes that from approaches such as ICA that aggregate label information.
- **Original graph and NELL transformation.** The kernel takes a symmetric adjacency matrix. The NELL preprocessing represents the directed, typed relations using additional nodes and undirected edges.

## Glossary terms

- **Adjacency matrix $`A`$** — the array of edge connections or weights, indexed by pairs of nodes.
- **Degree matrix $`D`$** — diagonal matrix of row sums of the adjacency matrix.
- **Graph Laplacian** — here $`\Delta=D-A`$ in Eq. 1 and $`L=I_N-D^{-1/2}AD^{-1/2}`$ in Section 2.1.
- **Renormalization** — the substitution in Section 2.2 that adds self-edges to $`A`$ and recomputes degrees for the symmetric scaling.
- **Transductive classification** — predicting held-out node labels on the graph whose structure and features enter fitting.

## Quotes

> “learns hidden layer representations that encode both local graph structure and features of nodes” (Abstract, p. 1)

> “Their approach requires to learn node degree-specific weight matrices” (Section 4.2, p. 5, describing Duvenaud et al.)

## Open Questions

- Section 7.2 asks how to fit graphs that exceed full-batch memory. An exact mini-batch still needs the relevant multi-hop neighborhood, with its size depending on the depth and connectivity.
- The reported kernel supports undirected binary or weighted graphs. Section 7.2 identifies direct handling of edge features and edge direction as limitations, and points to NELL's graph transformation as one workaround.
- Section 7.2 proposes replacing the self-edge term by $`\lambda I_N`$ to tune the relative contribution of a node's own features and its neighbors. Eq. 11 is a proposed alternative to the reported model.

