---
title: "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs"
type: source
tags: [ANN, HNSW, NSW, vector-search, nearest-neighbor, graph, indexing, retrieval]
created: 2026-09-25
last_updated: 2026-12-28
status: cross-verified
sources: [malkov2020hnsw]
audit_scope: facts-and-teaching
audited_on: 2026-11-01
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-01
citation_key: malkov2020hnsw
arxiv_id: "1603.09320"
doi: "10.1109/tpami.2018.2889473"
year: 2020
category: nlp
architecture_family: other
paradigm: other
key_innovation: "Hierarchical NSW (HNSW), a fully graph-based index for approximate K-nearest-neighbour search that gives each stored element a random maximum layer drawn from an exponentially decaying distribution, keeps a proximity graph on every layer of nested element subsets, and searches greedily from the sparse top layer down to the full bottom layer, so that links are separated by length scale and search complexity scales logarithmically (under the paper's stated assumptions), with a neighbour-selection heuristic that keeps clustered data connected."
lineage: [pugh1990skiplist, malkov2014nsw]
task: approximate-nearest-neighbor-search
venue: "IEEE Transactions on Pattern Analysis and Machine Intelligence 42(4):824-836 (2020), doi:10.1109/tpami.2018.2889473. In-hand PDF is arXiv:1603.09320v4 (14 Aug 2018, cs.DS; v1 30 Mar 2016); this page is built from the v4 text, and the journal text was not checked against it. The page slug uses 2016, the arXiv v1 year; year and citation_key use the journal year. category: nlp is an owner-approved filing for the vault's text-retrieval track; the paper itself is cs.DS and trains no network."
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs (2020)

## TL;DR
HNSW is a data structure, not a neural network: an index that finds the stored vectors closest to a query vector without comparing the query against everything. It stores the data as several layers of proximity graphs. Every element sits in the bottom layer, and each element is also placed in a random number of higher layers, with fewer and fewer elements the higher the layer. A search starts at the sparse top layer, hops greedily towards the query, and drops down a layer each time it can get no closer, finishing with a more thorough search on the full bottom layer. The authors report that this gives logarithmic search-complexity scaling (proved under an idealised assumption and seen in simulations on low-dimensional data), and that in their benchmarks it is "able to strongly outperform previous opensource state-of-the-art vector-only approaches".

## 🎓 For the newcomer

- **Intuition.** Suppose every document has been turned into an embedding vector and a question arrives as a vector too. Answering it means finding the stored vectors nearest to the question vector. Comparing against all of them is exact but slow when there are millions. HNSW builds a road network over the vectors instead. The top layers are like motorways with few junctions and long links; the bottom layer is like local streets connecting every point to its near neighbours. A search enters on the motorway near some fixed entry point, drives greedily towards the query, exits at the junction closest to it, and repeats on the next, denser road network, until it is searching the local streets around the query. Because each element's top layer is chosen at random, with each higher layer much sparser than the one below, the number of layers grows only with the logarithm of the dataset size.
- **Prerequisites.** [Embedding spaces](../concepts/embedding-space.md) and distance or similarity between vectors (HNSW answers the question of which stored vectors are closest to a given one, under L2 distance, cosine similarity or other distances); the difference between **exact** and **approximate** nearest-neighbour search (HNSW is approximate: it trades a small chance of missing a true neighbour for speed, and the paper measures that chance as recall); [MTEB](src-mteb-2022.md) (its retrieval task scores models by how well cosine-similarity search over their embeddings finds relevant documents; the MTEB page does not say that it uses an approximate index, and the link to HNSW is the page's own, not the paper's: an index such as HNSW is one way such a search can be run over a large collection).
- **Analogy (this is an analogy, not an identity).** Searching a national register for people similar to a case, one could first narrow by region, then by district, then by practice, then compare individuals within that practice: each level cuts the search down, and only the last level involves detailed comparisons. HNSW does the same with layers of a graph. The analogy breaks in one important way: HNSW's layers are not chosen by any meaningful grouping, but by chance, and the search at each layer is a greedy walk over a graph rather than a lookup in a fixed hierarchy.
- **Why it mattered.** Graph-based search had been fast on high-dimensional data, but earlier methods, including the Navigable Small World (NSW) algorithm of Malkov and colleagues, degraded badly on low-dimensional or clustered data. The paper gives two causes: routing effort that grows as a power law or polylogarithmically with the dataset size, and, on clustered data, "a possible loss of global connectivity". HNSW's layers and its neighbour-selection heuristic address both problems, and the paper reports it as "a clear leader on a large variety of the datasets". Faiss, the product-quantization library the paper compares against on a 200M subset of the 1B SIFT dataset, has its own implementation of Hierarchical NSW from 2018, according to the paper's footnote. For health-data work, the page's own reading is that HNSW is one common engine behind semantic search over embedded clinical or research text, so its recall-versus-speed settings are one of the things that affect what a retrieval system can miss.

## Background
The paper sets out the K-nearest neighbour search problem (K-NNS): given a distance function, find "the K elements from the dataset which minimize the distance to a given query". A naive search compares the query with every element and "scales linearly with the number of stored elements". Exact methods "may offer a substantial search speedup only in case of relatively low dimensional data due to "curse of dimensionality"", so approximate search (K-ANNS) relaxes exactness "by allowing a small number of errors", with quality measured by recall, "the ratio between the number of found true nearest neighbors and K". The most popular approximate methods are based on tree algorithms, locality-sensitive hashing (LSH) and product quantization (PQ); proximity-graph methods "have recently gained popularity offering a better performance on high dimensional datasets", but "the power-law scaling of the proximity graph routing causes extreme performance degradation in case of low dimensional or clustered data."

**Proximity graphs and NSW (§2).** Most graph methods run greedy routing in k-nearest-neighbour graphs: from an entry point, repeatedly move to the neighbour closest to the query. Their main drawbacks are "the power law scaling of the number of steps with the dataset size during the routing process" and "a possible loss of global connectivity which leads to poor search results on clusetered data" (sic). The earlier Navigable Small World (NSW) algorithm, proposed in refs. [25, 26, 30] (Malkov, Ponomarenko, Logvinov and Krylov; Yashunin is not an author of these), builds a graph by inserting elements in random order and "bidirectionally connecting them to the M closest neighbors from the previously inserted elements"; links made early in construction become long-range "bridges between the network hubs". NSW reached state-of-the-art performance on some datasets, but "due to the overall polylogarithmic complexity scaling" it was still prone to severe degradation on low-dimensional data.

## Method
**Motivation (§3).** In NSW, the number of distance computations in a greedy search is roughly the number of hops times the average degree of the nodes visited, and both grow logarithmically with the network size, giving polylogarithmic complexity overall. "The idea of Hierarchical NSW algorithm is to separate the links according to their length scale into different layers and then search in a multilayer graph." With the maximum number of connections per element held constant in every layer, the search evaluates only a fixed number of connections per element, "thus allowing a logarithmic scalability."

**The layered structure.** Each element gets an integer maximum layer $`l`$, drawn at insertion as

```math
l \leftarrow \lfloor -\ln(\text{unif}(0..1)) \cdot m_L \rfloor ,
```

an exponentially decaying (geometric) distribution normalised by the parameter $`m_L`$ (Algorithm 1, line 4). Each layer holds a proximity graph over the elements present in it, built incrementally. The paper notes that the idea "is also very similar to a well-known 1D probabilistic skip list structure" and that "The major difference to skip list is that we generalize the structure by replacing the linked list with proximity graphs."

**Insertion (Algorithm 1).** A new element $`q`$ is inserted by (1) greedy search with a single candidate (ef = 1) from the top layer down to layer $`l+1`$, and (2) from layer $`\min(L, l)`$ down to 0, a wider search keeping `efConstruction` candidates; at each of these layers, $`M`$ neighbours are chosen from the candidates and connected to $`q`$ in both directions. If a neighbour then has more than $`M_{max}`$ connections on that layer ($`M_{max0}`$ on layer 0), its connections are pruned with the same selection rule. If $`l`$ exceeds the current top layer, $`q`$ becomes the new entry point. In contrast to NSW, the construction needs no shuffling of the elements beforehand: the randomness comes from the randomly drawn layers, which allows truly incremental indexing.

**Search within a layer (Algorithm 2).** A greedy best-first search keeps a dynamic list $`W`$ of the `ef` closest elements found so far and stops when the nearest unexpanded candidate is farther from the query than the farthest element in $`W`$. The paper describes this as "an updated version of the algorithm from [26]" (its NSW paper), and lists two distinctions from NSW: "the enter point is a fixed parameter" and the search quality is controlled by `ef` rather than by repeated searches.

**Neighbour selection (Algorithms 3–4).** The simple rule connects to the $`M`$ closest candidates. The heuristic instead examines candidates from nearest to farthest and "creates a connection to a candidate only if it is closer to the base (inserted) element compared to any of the already connected candidates", so links point in diverse directions. This keeps clusters connected: Figure 2 illustrates a new element on the edge of one cluster linking to an element of another. With enough candidates the heuristic yields the exact relative neighbourhood graph as a subgraph.

**Query (Algorithm 5).** K-NN search is insertion without adding the element: greedy descent with ef = 1 to layer 1, then Algorithm 2 on layer 0 with the user's `ef`, returning the K nearest elements found.

**Parameters (§4.1).**
- $`m_L`$: setting it to 0 gives a single layer; with $`M_{max0} = M`$ and the simple neighbour selection (Algorithm 3) the result is a directed k-NN graph, and with $`M_{max0}`$ unbounded it is an NSW graph. "A simple choice for the optimal mL is 1/ln(M)", which "corresponds to the skip list parameter p=1/M".
- $`M_{max0}`$: "Simulations also suggest that 2·M is a good choice for Mmax0"; setting it to $`M`$ gives "a very strong performance penalty at high recall".
- $`M`$: "The only meaningful construction parameter left for the user is M. A reasonable range of M is from 5 to 48." Smaller $`M`$ suits lower recall or lower-dimensional data, larger $`M`$ high recall or high-dimensional data, and memory grows with $`M`$.
- `efConstruction`: large enough to give construction recall "close to unity", and "0.95 is enough" for most use cases; on a 10M SIFT dataset a reasonable index was built with efConstruction = 100 "in just 3 minutes" on a 4X 10-core Xeon E5-4650 v2 server.
- The heuristic helps most "for low dimensional data, at high recall for mid-dimensional data and for the case of highly clustered data"; without it, "the Hierarchical NSW algorithm fails to achieve a high recall for clustered data".

**Complexity (§4.2).** Assuming exact Delaunay graphs on each layer, the expected number of steps per layer is bounded by $`S = 1/(1-\exp(-m_L))`$, independent of dataset size; if the average node degree is also bounded by a constant $`C`$ (which the paper says "is the case for random Euclid data", but "can be in principle violated in exotic spaces"), the distance evaluations per layer are bounded by $`C \cdot S`$, and with $`O(\log N)`$ layers "the overall complexity scaling is O(log(N))". The actual algorithm uses approximate graphs, so the paper adds backtracking on layer 0 and shows, for d = 4 data, that the `ef` needed for fixed recall saturates as the dataset grows; for high-dimensional data, where the average degree of the Delaunay graph "scales exponentially with the dimensionality" and such an empirical check becomes unfeasible, it states that "Further analitical evidence is required" (sic). The expected number of layers per element is

```math
E[l+1] = E[-\ln(\text{unif}(0,1)) \cdot m_L] + 1 = m_L + 1 ,
```

so insertion scales like search and, "at least for relatively low dimensional datasets", construction time scales as $`O(N \log N)`$. The average memory consumption per element is $`(M_{max0} + m_L \cdot M_{max}) \cdot`$ bytes_per_link; if the total number of elements is limited to about four billion, four-byte integers suffice for the links, and with typical close-to-optimal $`M`$ values that "usually lie in a range between 6 and 48", "the typical memory requirements for the index (excluding the size of the data) are about 60-450 bytes per object".

## Results
**Versus NSW (§5.1, Figure 12).** On d = 4 random data, HNSW "uses much less distance computations during a search", especially at high recall; on d = 8 random data at recall 0.95 it shows "a complexity scaling for this setting not worse than logarithmic and outperforms NSW at any dataset size".

**Vector datasets (§5.2, Table 1, Figure 13).** Comparisons used the ann-benchmark testbed, single-threaded, against NSW, FLANN, Annoy, VP-tree and FALCONN, on a 4X Xeon E5-4650 v2 system with 128 Gb of RAM. Table 1 (transcribed from the PDF render of p.9):

| Dataset | Description | Size | d | BF time | Space |
|---|---|---|---|---|---|
| SIFT | Image feature vectors | 1M | 128 | 94 ms | L2 |
| GloVe | Word embeddings trained on tweets | 1.2M | 100 | 95 ms | cosine |
| CoPhIR | MPEG-7 features extracted from the images | 2M | 272 | 370 ms | L2 |
| Random vectors | Random vectors in hypercube | 30M | 4 | 590 ms | L2 |
| DEEP | One million subset of the billion deep image features dataset | 1M | 96 | 60 ms | L2 |
| MNIST | Handwritten digit images | 60k | 784 | 22 ms | L2 |

(BF time is the brute-force search time.) The paper reports: "For SIFT, GloVE, DEEP and CoPhIR datasets Hierarchical NSW clearly outperforms the rivals by a large margin", and on d = 4 data it "is slightly faster at high recall compared to the Annoy while strongly outperforms the other algorithms."

**General metric spaces (§5.3, Table 2, Figure 14).** The authors re-ran a subset of an earlier comparison "on which NSW performed poorly or suboptimal", using spaces that are "non-symmetric or with violation of triangle inequality". Table 2 (from the p.9 render): Wiki-sparse (4M TF-IDF vectors, d = 10⁵, sparse cosine), Wiki-8 (2M topic histograms, d = 8, Jensen–Shannon divergence), Wiki-128 (2M, d = 128, Jensen–Shannon divergence), ImageNet (1M signatures, SQFD distance) and DNA (1M, Levenshtein distance). "Hierarchical NSW significantly improves the performance of NSW and is a leader for any of the tested datasets"; the largest gain over NSW, "almost by 3 orders of magnitude", is on Wiki-8, the lowest-dimensional dataset, "for the original NSW this dataset was a stumbling block". For Wiki-8, results are given as numbers of distance computations rather than CPU time.

**Versus product quantization at 200M scale (§5.4, Table 3, Figure 15).** On a 200M subset of the 1B SIFT dataset, compared with the Faiss library (a "2017 May build"; for HNSW the authors "used a special build outside of the nmslib with a small memory footprint, simple non-vectorized integer distance functions and support for incremental index construction"):

| Algorithm | Build time | Peak memory (runtime) | Parameters |
|---|---|---|---|
| Hierarchical NSW | 5.6 hours | 64 Gb | M=16, efConstruction=500 (1) |
| Hierarchical NSW | 42 minutes | 64 Gb | M=16, efConstruction=40 (2) |
| Faiss | 12 hours | 30 Gb | OPQ64, IMI2x14, PQ64 (1) |
| Faiss | 11 hours | 23.5 Gb | OPQ32, IMI2x14, PQ32 (2) |

"Even though Hierarchical NSW requires significantly more RAM, it can achieve much higher accuracy, while offering a massive advance in search speed and much faster index construction." The paper adds that its query-time scaling on this dataset "deviates from the pure logarithm, possibly due to relatively high dimensionality of the dataset."

## Figures
> Figure images extracted **2026-09-25** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`); manifest: `wiki/source-figures/src-hnsw-2016/manifest.json`. Docling returned 17 images: Figures 1–15 of the paper, plus two unlabelled images on p.13 that are **author photographs** from the biography section, which are not figures and are **not** embedded or described here. Every embedded image below was **visually verified** against its caption at ingest; the manifest's file numbering on p.6 does not follow the figure numbering (file `fig-05` is Figure 6 and file `fig-06` is Figure 5), and the pairing below is by the caption label and the image content. `raw/` files are extractor ground-truth (never hand-edited). Captions are quoted from the source text; the short description after each is the page's own reading of the image, limited to its panel titles, axes and legends. Table 1 (dataset parameters) is not an image and is described in `## Results`.

- **Figure 1 — The layered search.** "Illustration of the Hierarchical NSW idea. The search starts from an element from the top layer (shown red). Red arrows show direction of the greedy algorithm from the entry point to the query (shown green)." The image shows three layers (Layer=2, 1, 0) with an arrow labelled "Decreasing characteristic radius".
  ![Figure 1 — three stacked graph layers; a greedy path descends from a red entry point on Layer 2 to a green query on Layer 0](../figures/src-hnsw-2016/fig-01-page-3.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2 — The neighbour-selection heuristic.** "Illustration of the heuristic used to select the graph neighbors for two isolated clusters. A new element is inserted on the boundary of Cluster 1. All of the closest neighbors of the element belong to the Cluster 1, thus missing the edges of Delaunay graph between the clusters. The heuristic, however, selects element e2 from Cluster 2, thus, maintaining the global connectivity in case the inserted element is the closest to e2 compared to any other element from Cluster 1."
  ![Figure 2 — an inserted element on the edge of Cluster 1 with an extra link, selected by the heuristic, to element e2 in Cluster 2](../figures/src-hnsw-2016/fig-02-page-3.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3 — Level multiplier, low-dimensional data.** "Plots for query time vs mL parameter for 10M random vectors with d=4. The autoselected value 1/ln(M) for mL is shown by an arrow." Two curves, "Simple neighbors" and "Heuristic".
  ![Figure 3 — query time vs mL for 10M d=4 random vectors, simple-neighbour and heuristic curves, with the autoselected mL marked](../figures/src-hnsw-2016/fig-03-page-6.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 4 — Level multiplier, high-dimensional data.** "Plots for query time vs mL parameter for 100k random vectors with d=1024. The autoselected value 1/ln(M) for mL is shown by an arrow." Two curves, "Simple neighbors" and "Heuristic".
  ![Figure 4 — query time vs mL for 100k d=1024 random vectors, simple-neighbour and heuristic curves](../figures/src-hnsw-2016/fig-04-page-6.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 4.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 5 — Level multiplier, SIFT.** "Plots for query time vs mL parameter for 5M SIFT learn dataset. The autoselected value 1/ln(M) for mL is shown by an arrow." Two curves, "Simple Neighbors" and "Heuristic".
  ![Figure 5 — query time vs mL for 5M SIFT, simple-neighbour and heuristic curves, with the autoselected mL marked](../figures/src-hnsw-2016/fig-06-page-6.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 5.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 6 — Maximum connections on the ground layer.** "Plots for query time vs Mmax0 parameter for 5M SIFT learn dataset. The autoselected value 2·M for Mmax0 is shown by an arrow." Three curves, for recall 0.4, 0.8 and 0.94.
  ![Figure 6 — query time vs Mmax0 for 5M SIFT at three recall levels, with the autoselected Mmax0 marked](../figures/src-hnsw-2016/fig-05-page-6.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 6.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 7 — Neighbour selection on clustered data.** "Effect of the method of neighbor selections (baseline corresponds to alg. 3, heuristic to alg. 4) on clustered (100 random isolated clusters) and non-clustered d=10 random vector data." Recall vs query time for four settings (baseline or heuristic, with no clusters or 100 clusters).
  ![Figure 7 — recall vs query time for baseline and heuristic neighbour selection, on clustered and non-clustered d=10 data](../figures/src-hnsw-2016/fig-07-page-6.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 7.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 8 — Effect of M.** "Plots for recall error vs query time for different parameters of M for Hierarchical NSW on 5M SIFT learn dataset." Curves for M = 2, 3, 6, 12, 20 and 40.
  ![Figure 8 — recall error vs query time on 5M SIFT for six values of M](../figures/src-hnsw-2016/fig-08-page-6.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 8.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 9 — Parallel construction.** "Construction time for Hierarchical NSW on 10M SIFT dataset for different numbers of threads on two CPUs." Build time in minutes vs thread count, one curve per CPU system.
  ![Figure 9 — build time vs thread count on 10M SIFT for two CPU systems](../figures/src-hnsw-2016/fig-09-page-7.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 9.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 10 — Query time vs build time.** "Plots of the query time vs construction time tradeoff for Hierarchical NSW on 10M SIFT dataset."
  ![Figure 10 — query time vs build time on 10M SIFT](../figures/src-hnsw-2016/fig-10-page-7.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 10.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 11 — Search effort vs dataset size.** "Plots of the ef parameter required to get fixed accuracies vs the dataset size for d=4 random vector data." Curves for recall 0.9, 0.99 and 0.999, with dataset size on a logarithmic axis.
  ![Figure 11 — average ef needed to reach target recall vs dataset size, d=4 random vectors, three recall targets](../figures/src-hnsw-2016/fig-11-page-7.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 11.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 12 — NSW vs Hierarchical NSW.** "Comparison between NSW and Hierarchical NSW: (a) distance calculation number vs accuracy tradeoff for a 10 million 4-dimensional random vectors dataset; (b-c) performance scaling in terms of number of distance calculations (b) and raw query(c) time on a 8-dimensional random vectors dataset."
  ![Figure 12 — three panels comparing NSW and Hierarchical NSW: distance computations vs recall error, and distance computations and query time vs dataset size](../figures/src-hnsw-2016/fig-12-page-8.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 12.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 13 — Comparison with open-source vector-search libraries.** "Results of the comparison of Hierarchical NSW with open source implementations of K-ANNS algorithms on five datasets for 10-NN searches. The time of a brute-force search is denoted as the BF." Recall vs query time; legends name Hierarchical NSW, NSW, Annoy, VP-tree and FLANN (and FALCONN on the GloVe panel). *(Reading note, the page's own observation: the caption says "five datasets", but the image has six panels, titled 1M SIFT, 1.2M GloVe, 2M CoPhIR, 30M random d=4, 60k MNIST and 1M Deep.)*
  ![Figure 13 — six recall-vs-query-time panels comparing Hierarchical NSW with NSW, Annoy, VP-tree and FLANN](../figures/src-hnsw-2016/fig-13-page-9.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 13.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 14 — Comparison with general-space methods.** "Results of the comparison of Hierarchical NSW with general space K-ANNS algorithms from the Non Metric Space Library on five datasets for 10-NN searches. The time of a brute-force search is denoted as the BF." Five panels (4M Wiki-sparse, 2M Wiki-8 (JS-div), 1M DNA (edit dist), 2M Wiki-128 (JS-div), 1M ImageNet); the Wiki-8 panel plots the number of distance computations rather than query time.
  ![Figure 14 — five recall panels comparing Hierarchical NSW with NSW, VP-tree, NAPP and other general-space methods](../figures/src-hnsw-2016/fig-14-page-10.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 14.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 15 — Comparison with Faiss on 200M SIFT.** "Results of comparison with Faiss library on the 200M SIFT dataset from [13]. The inset shows the scaling of the query time vs the dataset size for Hierarchical NSW." Recall vs query time for two Faiss and two HNSW configurations.
  ![Figure 15 — recall vs query time for two Faiss and two HNSW configurations on 200M SIFT, with an inset of HNSW query time vs dataset size](../figures/src-hnsw-2016/fig-15-page-10.png)
  *Source: Malkov and Yashunin (2020), "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", Fig 15.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
**Separating graph links by length scale into randomly assigned layers.** NSW kept long and short links in one graph, and its greedy search "tends to go through the same hubs as the network grows", hubs whose number of connections grows logarithmically with the network size. HNSW puts each element into a random number of nested layers, searches the sparse upper layers first to get close to the query cheaply, and keeps a constant cap on connections per layer, which the paper's analysis ties to logarithmic scaling. The second ingredient is the neighbour-selection heuristic, which keeps links spread in different directions so that greedy search does not get stuck at cluster boundaries. Together they make the method robust across low-dimensional, high-dimensional and clustered data, which the paper stresses as "a strong feature which makes it very attractive for practical applications."

## Lineage

**Grew out of**

- Pugh, 1990, Skip lists: a probabilistic alternative to balanced trees (`pugh1990skiplist`; idea; no page here). For: Hierarchical NSW. Kept: Layers with ever fewer elements, the top layer of each element drawn at random. Changed: The linked list in each layer is replaced by a proximity graph, so that it works beyond one dimension. “Alternatively, Hierarchical NSW algorithm can be seen as an extension of the probabilistic skip list structure \[27\] with proximity graphs instead of the linked lists.” (PDF p. 1)
- Malkov, 2014, Approximate nearest neighbor algorithm based on navigable small world graphs (NSW) (`malkov2014nsw`; method; no page here). For: Hierarchical NSW. Kept: A graph built by inserting elements one after another and linking them to close neighbours found by the same greedy search. Changed: The links are separated by length into layers with a random top layer per element, the search starts from a fixed entry point at the top, and a heuristic chooses the neighbours. “Closest neighbors at each layer are found by a variant of the greedy search algorithm described in alg. 2, which is an updated version of the algorithm from \[26\].” (PDF p. 4)

**Source not named**

- Heuristic for choosing the neighbours: the paper names works with a similar step (Navarro 2002, Arya and Mount 1993, Harwood and Drummond 2016) but none as its source.

## Connections

- [src-faiss-2024](src-faiss-2024.md) (compares-with) Faiss: The HNSW paper takes the Faiss library as the baseline when it compares its graph-based search with methods that use product quantization. The later Faiss paper says that the library also implements HNSW.
- [src-mteb-2022](src-mteb-2022.md) (related) MTEB: Both concern finding the stored items closest to a query. HNSW is about searching a large collection efficiently; the MTEB benchmark tests how well the number vectors that a model makes from texts serve this and other tasks.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: The paper tests HNSW on word vectors learned from tweets, using distances between the vectors to look for nearby items approximately.
- [text-embedding-and-retrieval](../concepts/text-embedding-and-retrieval.md) (related) Text embedding and retrieval: The paper offers a method for finding, approximately, the stored items that lie closest to a query. A search of this kind can be used to look up texts that have been turned into lists of numbers.
- [src-memgpt-2023](src-memgpt-2023.md) (later-work) MemGPT: A later paper that takes something from this work into its own.
- [src-rag-2020](src-rag-2020.md) (later-work) RAG: A later paper that takes something from this work into its own.

## Common confusions
- **Approximate, not exact.** HNSW can miss true nearest neighbours; its accuracy is reported as recall (the fraction of the true K nearest neighbours found), and `ef` trades recall against speed at query time.
- **Logarithmic scaling is proved under an idealisation.** The O(log N) search bound assumes exact Delaunay graphs on each layer; HNSW builds approximate graphs, and the paper supports the scaling empirically for low-dimensional data only, stating that "Further analitical evidence is required" for higher dimensions (sic). On the 200M SIFT dataset the measured scaling "deviates from the pure logarithm".
- **Not a neural network.** HNSW trains nothing; its "construction" is inserting elements one at a time into the graphs, and its "layers" are levels of the graph, not layers of a neural network. The paper presents it as a "general metric space" method: it needs only a distance between elements, so it works on vectors from any source, including text embeddings, and was also tested on non-vector data such as DNA strings under edit distance.
- **HNSW vs NSW.** NSW is a single-layer graph whose long links form accidentally as elements are inserted; HNSW makes the long links explicit by putting them in upper layers, and adds the diversity heuristic. The paper names one shortcoming relative to NSW, "the loss of the possibility of distributed search": because every search starts from the top layer, HNSW "cannot be made distributed by using the same techniques as described in [26] due to cognestion of the higher layer elements" (sic). It does not rule out distribution: the abstract says the similarity to the skip list "allows straightforward balanced distributed implementation", and §6 that HNSW "can use the same techniques to make the structure distributed" as the skip list.
- **Graph index vs product quantization.** PQ methods (as in the Faiss comparison) compress vectors and so use far less memory; HNSW stores full graph links and needed "significantly more RAM" in the 200M SIFT test, in exchange for higher accuracy and speed there.
- **Nearest-neighbour recall is not retrieval relevance.** The paper's recall counts how many of the true K nearest neighbours, under the chosen distance, the index finds. Retrieval benchmarks such as MTEB instead score whether the top-ranked documents are relevant (nDCG@10 on the MTEB page). An index can find the true nearest neighbours and still return irrelevant documents if the embeddings put them nearest; this contrast is the page's own, not the paper's.
- **Which distances were tested.** The paper evaluates L2 and cosine distance on dense vectors (Table 1) and sparse cosine, Jensen–Shannon divergence, SQFD and Levenshtein distance in general spaces (Table 2). Maximum inner-product search, used by some retrieval systems such as the retriever of [RAG](src-rag-2020.md) (retrieval-augmented generation), is not tested in the paper.

## Glossary terms
- **K-NNS / K-ANNS** — K-nearest-neighbour search, exact or approximate: finding the K stored elements closest to a query.
- **Recall** — "the ratio between the number of found true nearest neighbors and K".
- **Proximity graph** — a graph whose links join each element to nearby elements, searched by greedy routing.
- **Navigable small world (NSW) graph** — a graph in which greedy routing needs only logarithmically or polylogarithmically many hops; also the name of the earlier single-layer algorithm of refs. [25, 26, 30] (Malkov and colleagues).
- **Skip list** — a one-dimensional probabilistic data structure of stacked linked lists with random element heights; HNSW generalizes it by replacing the linked lists with proximity graphs.
- **M / Mmax / Mmax0** — the number of links made for a new element, and the maximum links per element on upper layers and on layer 0.
- **mL** — the normalisation factor for drawing an element's maximum layer; the suggested value is 1/ln(M).
- **ef / efConstruction** — the size of the candidate list kept during search at query time and during construction.
- **Relative neighbourhood graph** — "a minimal subgraph of the Delaunay graph deducible by using only the distances between the nodes"; with enough candidates the selection heuristic yields it as a subgraph, while creating "extra edges compared to the exact relative neighborhood graphs".

## Quotes
- "We present a new approach for the approximate K-nearest neighbor search based on navigable small world graphs with controllable hierarchy (Hierarchical NSW, HNSW)." (Abstract)
- "The idea of Hierarchical NSW algorithm is to separate the links according to their length scale into different layers and then search in a multilayer graph." (§3)
- "The only meaningful construction parameter left for the user is M." (§4.1)
- "Hierarchical NSW offers an excellent performance and is a clear leader on a large variety of the datasets, surpassing the opensource rivals by a large margin in case of high dimensional data." (§6)

## Open Questions
- **Limitations the paper states (§4.2, §5.4, §6).** (1) The logarithmic-complexity argument assumes exact Delaunay graphs, and whether the approximation's resilience "generalizes to higher dimensional spaces" needs "Further analitical evidence" (sic). (2) On 200M SIFT the query-time scaling "deviates from the pure logarithm". (3) HNSW "requires significantly more RAM" than the PQ methods it was compared with. (4) Distribution: "One of the apparent shortcomings of the proposed approach compared to the basic NSW is the loss of the possibility of distributed search"; simple partitioning across nodes "does not scale well", but HNSW "can use the same techniques to make the structure distributed" as the skip list, which "Potentially" gives better distributed performance than NSW. (5) Future work named by the paper: inferring M automatically, full 1B-scale comparisons, and "support for element updates and removal".
- **Health-data relevance (the page's own question, not the paper's).** The paper's benchmarks are image features, word embeddings, random vectors and text-derived histograms; how HNSW's recall at typical settings behaves on embeddings of clinical text, and what a missed neighbour means for a clinical retrieval task, are not tested in the paper.
