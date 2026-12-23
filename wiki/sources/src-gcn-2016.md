---
title: Semi-Supervised Classification with Graph Convolutional Networks
type: source
tags: [CNN, GCN, graph-learning, semi-supervised-learning, node-classification]
created: 2026-11-27
last_updated: 2026-12-16
status: cross-verified
sources: [kipf2017gcn]
citation_key: kipf2017gcn
arxiv_id: "1609.02907"
url: "https://openreview.net/forum?id=SJU4ayYgl"
year: 2017
venue: ICLR 2017
category: nlp
architecture_family: cnn
paradigm: other
task: node-classification
key_innovation: "A first-order spectral approximation motivates a renormalized graph convolution that learns from node features and their neighbors under sparse label supervision."
lineage: [bruna2014spectral, defferrard2016convolutional]
audit_scope: facts-and-teaching
audited_on: 2026-12-14
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 16dad7b3 + Claude FIX-1, FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all six chunks CLEAN, report _meta/audit-reports/2026-12-14-0708-src-gcn-2016.md
cross_model_verified_on: 2026-12-14
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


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

Earlier graph-based approaches discussed in Sections 1 and 4.1 encourage nearby predictions to agree through a graph Laplacian penalty. Section 4.1 also discusses graph-embedding approaches. For the skip-gram-inspired methods DeepWalk, LINE and node2vec it says that “a multi-step pipeline including random walk generation and semi-supervised training is required where each step has to be optimized separately”, and that Planetoid “alleviates this by injecting label information in the process of learning embeddings.” Kipf and Welling put the graph into the predictor $`f(X,A)`$ and retain a supervised loss on labeled training nodes.

The source is the supplied ICLR 2017 conference PDF, including Appendices A and B. The ICLR year is the publication year. The method is a graph-learning method, not a language model: its main benchmark experiments classify documents in citation networks and entities in a knowledge graph (Section 5.1, Table 1). The page's `nlp` category is a navigation filing for those document-classification and knowledge-graph tasks, not a description of the method. The abstract describes the model as “based on an efficient variant of convolutional neural networks which operate directly on graphs”, and Section 1 frames the problem as graph-based semi-supervised learning.

## Method

**Layer rule (Eq. 2).** For an undirected graph with binary or weighted adjacency $`A`$, define $`\tilde A=A+I_N`$ and its degree matrix by $`\tilde D_{ii}=\sum_j\tilde A_{ij}`$. The network initializes $`H^{(0)}=X`$ and computes

```math
H^{(l+1)}=\sigma\left(\tilde D^{-1/2}\tilde A\tilde D^{-1/2}H^{(l)}W^{(l)}\right).
```

The added self-connections ($`I_N`$) give each node an edge to itself, so its own features enter the sum. The normalization uses degrees at both endpoints. $`W^{(l)}`$ is a trainable matrix shared across the nodes at layer $`l`$. The same adjacency structure is reused across layers.

**Spectral motivation (Sections 2.1–2.2).** A spectral filter scales the coefficients of a graph signal in the eigenvector basis of the normalized Laplacian $`L=I_N-D^{-1/2}AD^{-1/2}`$. A truncated Chebyshev expansion replaces the eigenvector-based computation with a polynomial in the rescaled Laplacian (Eq. 5). The paper takes $`K=1`$, approximates $`\lambda_{\max}\approx 2`$, and ties the two scalar coefficients as $`\theta=\theta'_0=-\theta'_1`$. This gives $`\theta(I_N+D^{-1/2}AD^{-1/2})x`$ (Eq. 7). It then replaces the operator in parentheses with $`\tilde D^{-1/2}\tilde A\tilde D^{-1/2}`$ to alleviate instability when layers are stacked. This last step is the paper's renormalization trick. Section 2.2 reports filtering complexity $`O(|\mathcal E|FC)`$ for $`C`$ input channels and $`F`$ output channels.

**Classifier and loss (Eqs. 9–10).** With $`\hat A=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}`$, the two-layer example uses

```math
Z=f(X,A)=\mathop{\mathrm{softmax}}\nolimits\left(\hat A\mathop{\mathrm{ReLU}}\nolimits(\hat A XW^{(0)})W^{(1)}\right),
\qquad
\mathcal L=-\sum_{l\in\mathcal Y_L}\sum_{f=1}^F Y_{lf}\ln Z_{lf}.
```

The softmax is row-wise and $`\mathcal Y_L`$ indexes labeled training nodes for this loss. The reported implementation uses sparse-dense matrix products and full-batch updates. Every node's input can help form representations, even though the loss uses only the training labels.

**Evaluation protocol (Sections 5.1–5.2).** The citation networks use bag-of-words document features and undirected citation edges, with 20 training labels per class. NELL is converted to an undirected bipartite graph with relation nodes and one training label per class. Table 1 lists 5,414 features for NELL as reported by Yang et al. Section 5.1 describes the authors' expanded representation, with a 61,278-dimensional sparse feature vector per node after adding relation-node indicators. Unless specified otherwise, the two-layer model uses a test set of 1,000 labeled examples and 500 validation labels for hyperparameter selection. The citation-network hyperparameters are chosen on Cora and reused for Citeseer and Pubmed. Section 6.1 gives dropout 0.5, L2 regularization $`5\cdot10^{-4}`$ and 16 hidden units for Citeseer, Cora and Pubmed, and 0.1, $`1\cdot10^{-5}`$ and 64 for NELL. Section 5.2 reports Adam with learning rate 0.01, a maximum of 200 epochs and early stopping after 10 consecutive epochs without a decrease in validation loss.

## Results

**Dataset statistics (Table 1).** These are the statistics reported from Yang et al. The label rate divides the number of labeled training nodes by the total nodes.

| Dataset | Type | Nodes | Edges | Classes | Features | Label rate |
|---|---|---:|---:|---:|---:|---:|
| Citeseer | Citation network | 3,327 | 4,732 | 6 | 3,703 | 0.036 |
| Cora | Citation network | 2,708 | 5,429 | 7 | 1,433 | 0.052 |
| Pubmed | Citation network | 19,717 | 44,338 | 3 | 500 | 0.003 |
| NELL | Knowledge graph | 65,755 | 266,144 | 210 | 5,414 | 0.001 |

**Node classification (Table 2).** The values are accuracy in percent. Parentheses hold wall-clock training seconds until convergence. Planetoid* is its best reported variant for each dataset. Section 6.1 attributes accuracy for the baselines other than ICA to Yang et al. For ICA the paper reports the mean accuracy of 100 runs with random node orderings, and for GCN on the fixed splits the mean accuracy of 100 runs with random weight initializations. For the separate GCN random-split row, the paper reports mean test accuracy and standard error over 10 randomly drawn splits.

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

**Model depth (Appendix B).** The depth study uses 5-fold cross-validation with all labels on Citeseer, Cora and Pubmed, training for 400 epochs on each split without early stopping. The paper reports its best results with 2 or 3 layers in this study, and observes that “for models deeper than 7 layers, training without the use of residual connections can become difficult, as the effective context size for each node increases by the size of its $`K`$th-order neighborhood (for a model with $`K`$ layers) with each additional layer.” It adds that “overfitting can become an issue as the number of parameters increases with model depth.” The residual variant carries the input of each modified hidden layer past the activation in Eq. 14.

## Figures

[figure-extract-deferred] Raster copies are deferred.

Source: Kipf and Welling (2017), *Semi-Supervised Classification with Graph Convolutional Networks*, Figs. 1–5.

- **Fig. 1, p. 4.** The left panel depicts the same pattern of edges within the input and output layers, with labels attached to selected outputs. The right panel is a t-SNE view of hidden activations on Cora with 5% of the labels used for training. Colors denote document class.
- **Fig. 2, p. 8.** CPU and GPU training time per epoch on simulated random graphs. The asterisk marks an out-of-memory error for the GPU at the plotted 10M-edge point. Timing is averaged over 100 epochs under the paper's setup (Section 6.3).
- **Fig. 3, p. 12.** Zachary's karate club network and a representative embedding from a randomly initialized, untrained 3-layer GCN. The coloring shows the modularity-based communities.
- **Fig. 4, p. 13.** The karate club embeddings change over training. The gray outlines identify the labeled training nodes, one per class, and the gray links depict graph edges.
- **Fig. 5, p. 14.** Training and test accuracy by depth in the Appendix B all-labels experiment. Dashed lines show the standard GCN, solid lines show the residual variant, and shading denotes standard error.

## Key innovation

Use one shared trainable transformation per layer with degree-normalized aggregation of nearby features on an undirected graph. Adding self-connections before computing the degrees keeps a contribution from each node's own features while stacking local operations. Section 7.2 lists “equal importance of self-connections vs. edges to neighboring nodes” among the assumptions that the Section 2 approximations make implicitly (see *Open Questions*).

## Lineage

- **Builds on: Bruna et al. (2014) and Defferrard et al. (2016), by the owner's ruling.** Section 4.2 says: “Our method is based on spectral graph convolutional neural networks, introduced in Bruna et al. (2014) and later extended by Defferrard et al. (2016) with fast localized convolutions.” It adds that “a number of simplifications (see Section 2.2) can be introduced to the original frameworks of Bruna et al. (2014) and Defferrard et al. (2016) that improve scalability and classification performance in large-scale networks.” Section 2.1 says that “Defferrard et al. (2016) use this K-localized convolution to define a convolutional neural network on graphs”, and Section 2.2 builds the GCN layer from that convolution (Eq. 5) by limiting it to $`K=1`$. The owner ruled on 2026-12-16 that both works get a key; the ground put to the owner was that Section 4.2 names both as what the method is based on and says it simplifies the “original frameworks” of both. So `lineage:` carries `bruna2014spectral` and `defferrard2016convolutional`. The ruling decides these sentences only (`_meta/decisions/0024` § Applied case, 2026-12-16). The works are Bruna et al. (2014), *Spectral Networks and Locally Connected Networks on Graphs* (ICLR 2014), and Defferrard et al. (2016), *Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering* (NIPS 2016).
- **Related derivation tools.** Section 1 says the propagation rule “can be motivated from a first-order approximation of spectral graph convolutions (Hammond et al., 2011)”, and Section 2 that its form “can be motivated via a first-order approximation of localized spectral filters on graphs (Hammond et al., 2011; Defferrard et al., 2016)” (footnote marker omitted). Section 2.1 credits Hammond et al. with the Chebyshev approximation the derivation uses: “it was suggested in Hammond et al. (2011) that $`g_\theta(\Lambda)`$ can be well-approximated by a truncated expansion in terms of Chebyshev polynomials”. The page reads Hammond et al. as supplying an ingredient of the derivation and gives it no `lineage:` key.
- **Interpretation, not a derivation.** Footnote 1 offers “an alternative interpretation of this propagation rule based on the Weisfeiler-Lehman algorithm (Weisfeiler & Lehmann, 1968) in Appendix A.” Appendix A replaces the hash function of that algorithm with a trainable differentiable function and concludes: “This—loosely speaking—allows us to interpret our GCN model as a differentiable and parameterized generalization of the 1-dim Weisfeiler-Lehman algorithm on graphs.” The owner ruled on 2026-12-16 that this pair of sentences emits no `lineage:` key; the ground put to the owner was that the paper offers it only as an interpretation after the fact (`_meta/decisions/0024` § Applied case, 2026-12-16).
- **Proposed extensions.** Section 7.2 discusses neighborhood-aware mini-batching and a learnable self-connection weight as directions for extending the approach.

## Connections

- [convolution](../concepts/convolution.md) for the grid operation whose vocabulary of filters and feature maps the paper borrows (Section 2.2); *Common confusions* sets out how a GCN layer differs from it. The adjacency matrix supplies the neighborhoods here.
- [embedding-space](../concepts/embedding-space.md) (illustrates) through the Cora hidden-activation visualization (Fig. 1) and the karate club node vectors learned during training (Fig. 4); the Fig. 3 vectors come from an untrained GCN with random weights.
- [src-adam-2014](src-adam-2014.md) (uses) for optimization in Section 5.2 and Appendices A and B.
- [src-resnet-2015](src-resnet-2015.md) (uses) for the residual connections (He et al., 2016) of the model variant in the Appendix B depth study (Eq. 14).

## Common confusions

- **Node and graph classification.** A node classifier assigns a label to each node of a graph. A graph classifier assigns a label to the graph as a whole. This paper addresses node classification; Section 4.2 mentions graph-level classification only for the related work of Duvenaud et al. (2015).
- **Features and labels.** The full graph enters the forward pass, and the supervised loss sums over training labels only. In particular, access to the feature vector of a test node is part of the reported transductive setting.
- **Feature aggregation and label aggregation.** This GCN transforms and mixes features in its hidden layers. Section 7.1 says that “Propagation of feature information from neighboring nodes in every layer improves classification performance in comparison to methods like ICA (Lu & Getoor, 2003), where only label information is aggregated.” Label propagation (LP, Zhu et al., 2003), a separate Table 2 baseline, is one of the graph Laplacian regularization methods of Section 4.1.
- **Original graph and NELL transformation.** The paper's framework “is limited to undirected graphs (weighted or unweighted)” (Section 7.2). The NELL preprocessing represents the directed, typed relations using additional nodes and undirected edges.
- **Graph convolution and grid convolution.** The [convolution](../concepts/convolution.md) page describes grid convolution as learning a small kernel, say 3×3, indexed by position within an ordered pixel window; the MobileNet equation it cites has a kernel of size $`D_K\times D_K\times M\times N`$. A GCN layer has no ordered window. Appendix A's Eq. 12 sums over $`\mathcal N_i`$, the set of neighboring node indices of node $`i`$, scaling each neighbor by a fixed normalization constant $`1/c_{ij}`$ and multiplying every neighbor by the same layer-specific weight matrix $`W^{(l)}`$. Section 4.2 says the model “uses a single weight matrix per layer and deals with varying node degrees through an appropriate normalization of the adjacency matrix”.
- **Semi-supervised and self-supervised learning.** In this paper's semi-supervised setting, labels are available for a small subset of nodes, and the loss uses only those labels (Eq. 10). [Self-supervised learning](../concepts/self-supervised-learning.md) instead manufactures a supervisory signal from unlabelled data through a pretext task. The paper does not relate its setting to self-supervision; the contrast is drawn here for the reader.

## Glossary terms

- **Adjacency matrix $`A`$** — the array of edge connections or weights, indexed by pairs of nodes.
- **Chebyshev expansion** — the truncated polynomial approximation of the filter up to order $`K`$, suggested by Hammond et al. (2011) (Eq. 4).
- **Degree matrix $`D`$** — diagonal matrix of row sums of the adjacency matrix.
- **Graph Laplacian** — here the unnormalized graph Laplacian $`\Delta=D-A`$ in Eq. 1 and the normalized graph Laplacian $`L=I_N-D^{-1/2}AD^{-1/2}`$ in Section 2.1.
- **K-localized** — depending only on nodes at most $`K`$ steps from the central node, its $`K`$th-order neighborhood (Section 2.1).
- **Renormalization** — the substitution in Section 2.2 that adds self-connections to $`A`$ ($`\tilde A=A+I_N`$) and recomputes degrees for the symmetric scaling.
- **Self-connections** — the identity term $`I_N`$ added to $`A`$: an edge from each node to itself.
- **Semi-supervised learning** — here, learning on a graph where labels are only available for a small subset of nodes (Section 1).
- **Spectral graph convolution** — multiplying a graph signal by a filter in the Fourier domain, the eigenvector basis $`U`$ of the normalized Laplacian, where $`U^\top x`$ is the graph Fourier transform of $`x`$ (Eq. 3).
- **Transductive classification** — predicting held-out node labels on the graph whose structure and features enter fitting.

## Quotes

> “learns hidden layer representations that encode both local graph structure and features of nodes” (Abstract, p. 1)

> “Their approach requires to learn node degree-specific weight matrices” (Section 4.2, p. 5, describing Duvenaud et al.)

## Open Questions

- Section 7.2 names memory as a limitation of full-batch training, whose memory requirement “grows linearly in the size of the dataset”, and says mini-batch stochastic gradient descent “can alleviate this issue”. An exact mini-batch still needs the relevant multi-hop neighborhood, with its size depending on the depth and connectivity.
- The reported framework supports undirected binary or weighted graphs. Section 7.2 identifies direct handling of edge features and edge direction as limitations, and points to NELL's graph transformation as one workaround.
- Section 7.2 names two assumptions that the Section 2 approximations make implicitly: “locality (dependence on the $`K`$th-order neighborhood for a GCN with $`K`$ layers) and equal importance of self-connections vs. edges to neighboring nodes.” For the second it says: “For some datasets, however, it might be beneficial to introduce a trade-off parameter λ in the definition of Ã”, giving $`\tilde A=A+\lambda I_N`$, a parameter that “can be learned via gradient descent”. Eq. 11 is a proposed alternative to the reported model.
