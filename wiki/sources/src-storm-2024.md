---
title: "STORM: assisting in writing Wikipedia-like articles from scratch with large language models"
type: source
tags: [NLP, agent, LLM, retrieval-augmented-generation, question-asking, long-form-generation, outline, evaluation, dataset, prompting]
created: 2026-09-25
last_updated: 2026-12-24
status: cross-verified
sources: [shao2024storm]
citation_key: shao2024storm
arxiv_id: "2402.14207"
doi: "10.18653/v1/2024.naacl-long.347"
year: 2024
category: agent   # taxonomy bucket: STORM is a system of prompted LLM roles (a question-asking "Wikipedia writer" and a search-grounded "expert") that research a topic before writing; the queue registered it as agent. See Open Questions Q1.
architecture_family: other   # taxonomy bucket: the paper builds no model; it prompts existing LLMs (gpt-3.5-turbo, gpt-3.5-turbo-instruct, gpt-4) "with zero-shot prompting using the DSPy framework" (§4.4).
paradigm: other   # taxonomy bucket: no training of any kind; zero-shot prompting of existing models (§4.4, App. B).
task: [long-form-article-generation, outline-generation]
venue: "Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), NAACL 2024 (Mexico City, Mexico), pp. 6252–6278, DOI 10.18653/v1/2024.naacl-long.347. arXiv 2402.14207 v1 22 Feb 2024; the ingested PDF is arXiv v2 (8 Apr 2024)."
key_innovation: STORM, a writing system that automates the "pre-writing" stage of a Wikipedia-like article — it finds different perspectives on a topic from related Wikipedia articles, has an LLM "writer" with each perspective question a search-grounded LLM "expert" over several conversation turns, and turns the gathered conversations into an outline and a reference set — evaluated on FreshWiki, a new dataset of recent high-quality Wikipedia articles.
lineage: [rohman1965prewriting, ram1991questions]
audit_scope: facts-and-teaching
audited_on: 2026-09-25
audited_by: paper-audit-v0.14.0
cross_model_verified_by: codex(gpt-6-sol)
cross_model_verified_on: 2026-09-25
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-09-25, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)

# STORM: assisting in writing Wikipedia-like articles from scratch with large language models

## TL;DR
STORM (the paper's expansion: "Synthesis of Topic Outlines through Retrieval and Multi-perspective Question Asking"), from Stanford University, is an LLM-based system for writing a long, cited, Wikipedia-like article on a topic from scratch. Its focus is the **pre-writing** stage, the research and outlining that happen before any text is written. STORM (1) collects perspectives on the topic by reading the tables of contents of related Wikipedia articles, (2) simulates conversations in which an LLM "Wikipedia writer" with a given perspective asks questions and an LLM "expert" answers them from trusted Internet sources, and (3) turns the conversations into an outline, which is then expanded section by section into an article with citations. The paper also builds **FreshWiki**, a dataset of recent high-quality Wikipedia articles chosen to reduce data leakage, and measures outline quality by how well an outline's headings cover the human-written article's headings. Compared with an outline-driven retrieval-augmented baseline (oRAG), STORM's outlines and articles score higher on most automatic measures, and in a study with 10 experienced Wikipedia editors "more of STORM's articles are deemed to be organized (by a 25% absolute increase) and broad in coverage (by 10%)"; in the editors' ratings (Table 6) only the Organization difference has $`p`$ < 0.05, and Coverage has $`p`$ = 0.084. The editors also found problems: bias and tone carried over from Internet sources, and connections drawn between unrelated facts.

## 🎓 For the newcomer

**Intuition.** Asking an LLM to "write a Wikipedia article about X" usually produces something short and generic, because the model has to invent the article's structure and facts from memory at once. Human writers first do **research**: they look up sources, ask questions, and draft an outline. STORM copies that step. It first asks, "who would care about this topic, and what would each of them want to know?", then has an LLM play each of those people and interview a second LLM that answers only from web search results. The questions and answers become the raw material for an outline, and the search results become the references the final article cites. The paper's claim is that questions asked from different perspectives, and asked in a back-and-forth conversation, dig up more of the topic than asking for a list of questions all at once.

**Prerequisites.**
- [language-model](../concepts/language-model.md) — STORM prompts existing large language models; it trains none.
- [prompting](../concepts/prompting.md) — every step in which STORM generates text (related topics, perspectives, questions, search queries, answers, outlines and sections) is a prompted LLM call (Listings 1–2 in App. B). Fetching Wikipedia articles, searching, filtering sources and retrieving references for each section are not prompts (Algorithm 1, §3.4).
- [zero-shot](../concepts/zero-shot.md) — the prompts contain instructions but no worked examples (§4.4: "zero-shot prompting").
- [retrieval-augmented generation (RAG)](src-rag-2020.md) — in this paper, the general idea of retrieving documents at inference time and giving them to a model to ground its output (§7). The linked Lewis et al. (2020) page describes a narrower thing, a fine-tuned retriever-plus-generator recipe; STORM's RAG baselines are prompt-only and train nothing (see Common confusion 9).
- **Heading soft recall**, **heading entity recall**, **citation recall / precision** — see `## Glossary terms`.

**Analogy** *(an analogy, not a claim from the paper)*. Think of how a team starts a systematic review. Before anyone writes, the team asks what a clinician, a patient representative and a health economist would each want from the review, runs literature searches around those questions, and turns what it finds into a protocol with section headings. STORM automates something like that scoping stage for an encyclopedia article: the "perspectives" play the stakeholders, the simulated interviews play the scoping searches, and the outline plays the protocol.

Where the analogy breaks:
1. **The "expert" is not a person.** It is another LLM prompt that answers from web search results filtered by a rule based on Wikipedia's reliable-sources guideline (§3.2). Nothing in the pipeline checks its answers against an independent reference.
2. **Nobody appraises the evidence.** A review team grades study quality. STORM's only filter is the rule-based source filter; the editors in the human study found that bias and promotional tone in the sources passed into the articles (§6, App. E).
3. **The perspectives come from other encyclopedia articles.** STORM derives them from the tables of contents of related Wikipedia articles (§3.1), not from real stakeholders.

**Why it mattered.** *In-source*: the paper argues that earlier work on generating Wikipedia articles "has generally bypassed the pre-writing stage", for instance, "Liu et al. (2018) presume reference documents are provided in advance, while Fan and Gardent (2022) assume an article outline is available" (§1), and presents STORM plus FreshWiki as a setup where the system must find its own references and write its own outline (Table 1).

## Background

§1 frames the task as **expository writing**, which "seeks to inform the reader on a topic in an organized manner" and "requires thorough research and planning in the pre-writing stage (Rohman, 1965)". Two simpler approaches are named and set aside:
- **Direct generation** from the model's parametric knowledge, which "is limited by a lack of details and hallucinations (Xu et al., 2023), particularly in addressing long-tail topics (Kandpal et al., 2023)".
- **Retrieval-augmented generation**, which "circles back to the problem of researching the topic in the pre-writing stage, as much information cannot be surfaced through simple topic searches".

The paper also notes that instruction-tuned models "can be prompted directly to generate questions", but "we find that they typically produce basic "What", "When", and "Where" questions (Figure 1 (A)) which often only address surface-level facts about the topic".

**Table 1** compares Wikipedia-generation setups in earlier work (transcribed from the rendered p.3):

| Work | Domain | Scope | Given outline? | Given refs? |
|---|---|---|---|---|
| Balepur et al. (2023) | One | One para. | / | Yes |
| Qian et al. (2023) | All | One para. | / | No |
| Fan and Gardent (2022) | One | Full article | Yes | No |
| Liu et al. (2018) | All | One para. | / | Yes |
| Sauper and Barzilay (2009) | Two | Full article | No | No |
| Ours | All | Full article | No | No |

The caption explains the "/": "Generating one paragraph does not need an article outline." §2 names Liu et al. (2018) as "WikiSum", "which treats generating Wikipedia articles as a multi-document summarization problem, with respect to the reference documents".

**Task.** "given a topic $`t`$, the task is to find a set of references $`\mathcal{R}`$ and generate a full-length article $`\mathcal{S} = s_1 s_2 ... s_n`$, where each sentence $`s_i`$ cites a list of documents in $`\mathcal{R}`$" (§2). Generation is split into two stages: a pre-writing stage that creates an outline $`\mathcal{O}`$, "defined as a list of multi-level section headings", and a writing stage that "uses the topic $`t`$, the references $`\mathcal{R}`$, and an outline $`\mathcal{O}`$ to produce the full-length article $`\mathcal{S}`$" (§2.2). The paper says it was "Inspired by" the practice that educators "sometimes supervise students at the outline stage (Eriksson and Mäkitalo, 2015) because an extensive outline indicates a comprehensive understanding of the topic and provides a solid foundation for writing the full-length article (Dietz and Foley, 2019)".

## Method

### The FreshWiki dataset (§2.1, App. A)

Because "modern LLMs are generally trained on Wikipedia text", the paper looks for "recent Wikipedia articles that were created (or very heavily edited) after the training cutoff of the LLMs we test":
- the "top 100 most-edited pages, based on edit counts, for each month from February 2022 to September 2023";
- filtered to "B-class quality or above assessed by ORES" (App. A: "only around 3% of existing Wikipedia pages meet this quality standard");
- excluding "list articles and articles that have no subsections";
- plain text only: "we only consider the plain text component in constructing the dataset".
App. A explains the choice of most-edited pages over creation dates: "most of Wikipedia articles are "stubs" or are of low quality when they were created". "Our process can be repeated at future dates when new LLMs emerge."

For the experiments, "we randomly select 100 samples from the FreshWiki dataset (see §2.1) that have human-written articles not exceeding 3000 words" (§4.1). **Table 7** (rendered p.14) gives their statistics: average number of sections 8.4 (the table prints "Numer"), average number of all-level headings 15.8, average length of a section 327.8, average length of total article 2159.1, average number of references 90.1. Table 7 gives no unit for the lengths.

### Outline metrics (§2.2, App. C.1)

- **Heading soft recall** compares the outline's multi-level headings with the human article's headings "using cosine similarity derived from Sentence-BERT (Reimers and Gurevych, 2019) embeddings" (App. C.1: the model is "paraphrase-MiniLM-L6-v2 provided in the Sentence-Transformers library"), following the soft-recall definition of Fränti and Mariescu-Istodor (2023):

```math
\text{count}(A_i) = \frac{1}{\sum_{j=1}^{K}\text{Sim}(A_i, A_j)}, \quad \text{Sim}(A_i,A_j)=\cos(\text{embed}(A_i),\text{embed}(A_j)) \quad (1)
```

```math
\text{card}(A)=\sum_{i=1}^{K}\text{count}(A_i) \quad (2), \qquad \textit{soft heading recall}=\frac{\text{card}(G\cap P)}{\text{card}(G)} \quad (3)
```

```math
\text{card}(G\cap P) = \text{card}(G)+\text{card}(P)-\text{card}(G\cup P) \quad (4)
```

where $`P`$ is the generated outline's headings and $`G`$ the human article's.

- **Heading entity recall** "is quantified as the percentage of named entities in human-written article headings covered by $`\mathcal{O}`$", with entities extracted by "FLAIR named entity recognition (NER) (Akbik et al., 2019)".

### STORM (§3, Figure 2, Algorithm 1)

1. **Perspective discovery (§3.1).** STORM "prompts an LLM to generate a list of related topics and subsequently extracts the tables of contents from their corresponding Wikipedia articles, if such articles can be obtained through Wikipedia API". The concatenated tables of contents prompt the LLM "to identify $`N`$ perspectives $`\mathcal{P} = \{p_1, ..., p_N\}`$". A fixed perspective $`p_0`$, "basic fact writer focusing on broadly covering the basic facts about the topic", is added. The paper motivates this by analogy: "In parallel with stakeholder theory in business (Freeman et al., 2010), where diverse stakeholders prioritize varying facets of a company, individuals with distinct perspectives may concentrate on different aspects when researching the same topic".
2. **Simulated conversations (§3.2).** For each perspective, "the LLM-powered Wikipedia writer generates a single question $`q_i`$ based on the topic $`t`$, its assigned perspective $`p \in \mathcal{P}`$, and the conversation history $`\{q_1, a_1, ..., q_{i-1}, a_{i-1}\}`$", for "at most $`M`$ rounds". To answer, the LLM breaks $`q_i`$ "into a set of search queries", the results "will be evaluated using a rule-based filter according to the Wikipedia guideline to exclude untrustworthy sources", and "the LLM synthesizes the trustworthy sources to generate the answer $`a_i`$". Those sources "will also be added to $`\mathcal{R}`$". The motivation cited is "The theory of questions and question asking (Ram, 1991)", which "highlights that while answers to existing questions contribute to a more comprehensive understanding of a topic, they often simultaneously give rise to new questions".
3. **Outline (§3.3).** After "$`N + 1`$ simulated conversations, denoted as $`\{\mathcal{C}_0, \mathcal{C}_1, ..., \mathcal{C}_N\}`$", the LLM first generates "a draft outline $`\mathcal{O}_D`$ given only the topic $`t`$" (to "leverage the internal knowledge of LLMs"), then is "prompted with the topic $`t`$, the draft outline $`\mathcal{O}_D`$, and the simulated conversations" to refine it into $`\mathcal{O}`$.
4. **Article (§3.4).** The article is written section by section. For each section, "we use the section title and headings of its all-level subsections to retrieve relevant documents from $`\mathcal{R}`$ based on semantic similarity calculated from Sentence-BERT embeddings", and the LLM generates the section "with citations". Because sections are generated in parallel, the LLM is prompted "with the concatenated article to delete repeated information to improve coherence", and it also writes "a summary of the entire article, forming the lead section".

The design rests on "two hypotheses: (1) diverse perspectives lead to varied questions; (2) formulating in-depth questions requires iterative research" (§1).

### Implementation (§4.4, App. B)

- "We build STORM with zero-shot prompting using the DSPy framework (Khattab et al., 2023)." Listings 1 and 2 give the prompts.
- "The hyperparameters $`N`$ and $`M`$ in STORM are both set as 5."
- Models: "the chat model gpt-3.5-turbo for question asking" and "gpt-3.5-turbo-instruct for other parts of STORM"; "We also experiment with using gpt-4 for drafting and refining the outline". For final article generation, "we only report the results using gpt-4 as gpt-3.5 is not faithful to sources when generating text with citations (Gao et al., 2023)".
- Search: "the simulated topic expert in STORM is grounded on the You.com search API, although the proposed pipeline is compatible with other search engines. The ground truth Wikipedia article is excluded from the search results."
- "We set temperature as 1.0 and top_p as 0.9 for all experiments." The final output is limited "to at most 4000 tokens (roughly 3000 words)" (§4.1).

### Baselines and article metrics (§4.2–4.3)

- **Direct Gen** — "directly prompts the LLM to generate an outline, which is then used to generate the full-length article".
- **RAG** — "searches with the topic and uses the searched results together with the topic $`t`$ to generate an outline or the entire article".
- **oRAG** (outline-driven RAG) — "identical to RAG in outline creation, but further searches additional information with section titles to generate the article section by section".
- **RAG-expand** (Table 3 only) — starts from RAG's outline, uses "its section titles as search queries to collect more sources", and asks the LLM for "a polished outline" (§5.1).

Article metrics: ROUGE (Lin, 2004); article-level entity recall from FLAIR NER; and **rubric grading** on Interest Level, Coherence and Organization, Relevance and Focus, and Coverage by Prometheus (Kim et al., 2023), "a 13B evaluator LLM" (footnote 14: the prometheus-13b-v1.0 checkpoint), on "a 5-point rubric collaboratively developed with two experienced Wikipedia editors" (§4.2; the rubric itself is Table 8). For verifiability, citation recall and precision are calculated "based on the definition in Gao et al. (2023)", with Mistral 7B-Instruct (footnote 15: the Mistral-7B-Instruct-v0.1 checkpoint) judging "whether the cited passages entail the generated sentence". App. C.2 notes that the Prometheus reference answer was omitted (it "will exceed the context length limit of the model") and that input articles were trimmed "to be within 2000 words".

## Results

### Table 3 — outline quality (%), transcribed from the rendered p.6

| Row group | Method | Heading soft recall | Heading entity recall |
|---|---|---|---|
| GPT-3.5 | Direct Gen | 80.23 | 32.39 |
| GPT-3.5 | RAG/oRAG | 73.59 | 33.85 |
| GPT-3.5 | RAG-expand | 74.40 | 33.85 |
| GPT-3.5 | **STORM** | **86.26†** | **40.52†** |
| GPT-3.5 | w/o Perspective | 84.49 | 40.12 |
| GPT-3.5 | w/o Conversation | 77.97 | 31.98 |
| GPT-4 | Direct Gen | 87.66 | 34.78 |
| GPT-4 | RAG/oRAG | 89.55 | 42.38 |
| GPT-4 | RAG-expand | 91.36 | 43.53 |
| GPT-4 | **STORM** | **92.73†** | **45.91** |
| GPT-4 | w/o Perspective | 92.39 | 42.70 |
| GPT-4 | w/o Conversation | 88.75 | 39.30 |

(Bold as printed.) The GPT-3.5 / GPT-4 row groups carry no column heading in the paper; §4.4 says gpt-4 is used "for drafting and refining the outline", while question asking uses gpt-3.5-turbo. "† denotes significant differences ($`p < 0.05`$) from a paired $`t`$-test between STORM and baselines." The GPT-4 STORM heading entity recall (45.91) carries no †. The paper's readings (§5.1): Direct Gen outlines "already demonstrate high heading soft recall, indicating LLMs' ability to grasp high-level aspects of a topic through their rich parametric knowledge"; for RAG with GPT-3.5, "presenting unorganized information in the context window makes outline generation more challenging for the weaker model"; "even though having an additional round of search and refinement can improve the outline produced by RAG, our proposed STORM still surpasses its performance" (in Table 3 RAG-expand is higher than RAG/oRAG in three of the four cells and tied on GPT-3.5 heading entity recall, 33.85).

### Table 2 — full-article quality, transcribed from the rendered p.6

| Method | ROUGE-1 | ROUGE-L | Entity Recall | Interest Level | Organization | Relevance | Coverage |
|---|---|---|---|---|---|---|---|
| Direct Gen | 25.62 | 12.63 | 5.08 | 2.87 | 4.60 | 3.10 | 4.16 |
| RAG | 28.52 | 13.18 | 7.57 | 3.14 | 4.22 | 3.05 | 4.08 |
| oRAG | 44.26 | 16.51 | 12.57 | 3.90 | 4.79 | 4.09 | 4.70 |
| **STORM** | **45.82** | **16.70** | **14.10†** | **3.99†** | 4.82 | **4.45†** | **4.88†** |
| w/o Outline Stage | 26.77 | 12.77 | 7.39 | 3.33 | **4.87** | 3.35 | 4.37 |

(Bold as printed.) The first three metric columns compare with the human-written articles; the last four are Prometheus rubric grades on "a 1-5 scale". "† denotes significant differences ($`p < 0.05`$) from a paired $`t`$-test between STORM and the best baseline, i.e., oRAG." The paper's readings (§5.1): "oRAG significantly outperforms RAG, highlighting the effectiveness of using outlines"; STORM "still outperforms it"; the evaluator LLM rates STORM "with significantly higher scores in the aspects of "Interest Level", "Relevance and Focus", and "Coverage"". The paper adds: "we acknowledge the possibility of the evaluator LLM overrating machine-generated text."

### Table 4 and Table 5 (rendered p.7)

- **Table 4 — citation quality of STORM's articles**, "judged by Mistral 7B-Instruct": citation recall 84.83, citation precision 85.18. §5.1: "Mistral 7B-Instruct judges 84.83% of the sentences are supported by their citations"; App. C.3: "around 15% sentences in generated articles are unsupported by citations".
- **Table 5 — average number of unique references $`|\mathcal{R}|`$**: STORM 99.83, w/o Perspective 54.36, w/o Conversation 39.56.

### Ablations (§5.2)

- "STORM w/o Perspective" "omits perspective in the question generation prompt"; "STORM w/o Conversation" "prompts LLMs to generate a set number of questions altogether". The paper controls "an equal total number of generated questions across all variants". In Table 3 the full pipeline has the highest recall, and "STORM w/o Conversation" "gives much worse results, indicating reading relevant information is crucial to generating effective questions". The Table 5 trend "is in accord with the automatic metrics for outline quality".
- "STORM w/o Outline Stage" generates "the entire article given the topic and the simulated conversations". The paper states that removing the outline stage "significantly deteriorates the performance across all metrics" (see Open Questions Q3 for the Organization column).

### Human evaluation (§6, App. D) — Table 6, transcribed from the rendered p.7

10 experienced Wikipedia editors took part, "who have made at least 500 edits on Wikipedia and have more than 1 year of experience" (App. D: 3 with 1–5 years, 4 with 6–10 years and 3 with over 15 years). 20 topics were sampled; each pair of STORM and oRAG articles "is assigned to 2 editors", who rated the same five aspects "using a 1 to 7 scale" (Table 10). For Verifiability, "we stick to the Wikipedia standard of "verifiable with no original research"".

| Aspect | oRAG Avg. | oRAG ≥ 4 rate | STORM Avg. | STORM ≥ 4 rate | $`p`$-value |
|---|---|---|---|---|---|
| Interest Level | 3.63 | 57.5% | **4.03** | **70.0%** | 0.077 |
| Organization | 3.25 | 45.0% | **4.00** | **70.0%** | 0.005 |
| Relevance | 3.93 | 62.5% | **4.15** | **65.0%** | 0.347 |
| Coverage | 3.58 | 57.5% | **4.00** | **67.5%** | 0.084 |
| Verifiability | **3.85** | 67.5% | 3.80 | 67.5% | 0.843 |
| #Preferred | 14 | | **26** | | |

(Bold as printed; "Av.g." in the STORM column header as printed.) "Values ≥ 4 indicating good quality"; "We conduct paired $`t`$-test and report the $`p`$-value." The headline figures are differences between the ≥ 4 rates, which are shares of the 40 editor ratings per system (20 pairs, 2 editors each; #Preferred 14 + 26 = 40), although the paper words them as shares of articles: "25% more articles produced by STORM are considered organized (Organization rating ≥ 4), and 10% more are deemed to have good coverage (Coverage rating ≥ 4)" (70.0% − 45.0% and 67.5% − 57.5%). Footnote 11 reports Krippendorff's Alpha for the 1–7 ratings: Interest Level 0.349, Organization 0.221, Relevance 0.256, Coverage 0.346, Verifiability 0.388.

The editors' feedback, as the paper reports it:
- "Articles produced by STORM exhibit greater breadth and depth than oRAG outputs."
- "More information in $`|\mathcal{R}|`$ poses challenges beyond factual hallucination." Of the 14 responses preferring oRAG, "Excluding 3 cases where pairwise preferences do not align with their ratings, editors assign lower Verifiability scores to articles from our approach in over 50% of the cases", and "low Verifiability scores stem from red herring fallacy or overspeculation issues".
- "Generated articles trail behind well-revised human works." Editors found them "less informative than actual Wikipedia pages", and "7 out of 10 editors" mentioned that STORM's articles "sound "emotional" or "unneutral"" — "the transfer of bias and tone from Internet sources to the generated article".
- "Generated articles are a good starting point." Figure 3 shows that "editors are unanimous in agreeing that STORM can aid them in their pre-writing stage"; "80% of the editors think that STORM can help them edit a Wikipedia article for a new topic"; and for the Wikipedia community at large, "70% of the editors think it is useful, with only 10% disagreeing".

**Table 11** (App. E) summarises the issues editors raised, with the number of mentions: use of emotional words, unneutral (12); red herring fallacy, associating unrelated sources (11); missing important information (6); improper handling of time-sensitive information (5); section organization problem (5).

**Citation errors (App. C.3, Figure 6).** An author examined the unsupported sentences in 10 randomly sampled articles. Apart from sentences "that are incorrectly split, lack citations, or are deemed supported by the author's judgment", the analysis "identifies three main error categories": improper inferential linking, inaccurate paraphrasing and citing irrelevant sources (examples in Table 9). "the most common errors stem from the tendency of LLMs to form improper inferential links between different pieces of information presented in the context window."

### Limitations stated by the paper

- "the quality of machine-written articles still lags behind well-revised human-authored articles, specifically in aspects of neutrality and verifiability."
- "the collected information may still be biased towards dominant sources on the Internet and may contain promotional content."
- "the verifiability issues identified in this work go beyond factual hallucination, which highlights new challenges to grounded writing systems."
- "our task setup is still simplified to only consider the generation of free-form text", whereas "Human-authored high-quality Wikipedia articles usually contain structured data and multi-modal information. We leave the exploration of generating multi-modal grounded articles for future work."
- Ethics statement: "The primary risk of our work is that the Wikipedia articles written by our system are grounded on information on the Internet which contains some biased or discriminative content on its own. Currently, our system relies on the search engine to retrieve information but does not include any post-processing module." The paper proposes "improving the retrieval module to have good coverage of different viewpoints and adding a content sifting module" as "a critical next step". It also notes: "we only consider writing English Wikipedia articles in this work".

## Figures

> Figure images extracted **2026-09-25** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.2`); manifest: `wiki/source-figures/src-storm-2024/manifest.json`. The first run failed on p.27 with a memory error (`std::bad_alloc`), so the figures come from a second run with the script's documented `--pdf-backend pypdfium2` option (recorded in the manifest). The paper has **seven** figures and Docling captured all seven, each with its caption matched directly; each capture was viewed and matches the rendered PDF page. Docling also detected 10 tables; the tables on this page follow the rendered PDF pages, not Docling.

- **Figure 1 — why pre-writing needs better questions.** "Figure 1: We explore writing Wikipedia-like articles from scratch, which demands a pre-writing stage before producing the article. In this stage, simpler approaches like Direct Prompting have limited planning capacity. In contrast, STORM researches the topic via perspective-guided question asking in simulated conversations."
  ![Figure 1 — top: "Prewriting" (a "Topic", here "2022 Winter Olympics Opening Ceremony", leads to "References" and "Outline", labelled "Research via Question Asking") then "Writing" (a "Full-length Article"); below, three panels: "(A) Direct Prompting" ("Prompt: Ask 30 questions about the given topic." with When/Where/How many questions), "(B) Perspective-Guided Question Asking" ("Prompt: You are an event planner who focuses on the preparation of the opening ceremony. …" with questions about transportation arrangements and the budget), and "(C) Conversational Question Asking" (LLM-Role1 asks for the participating countries, LLM-Role2 answers, and LLM-Role1 follows up on how the order of countries is determined)](../figures/src-storm-2024/fig-01-page-1.png)
  *Source: Shao et al. (2024), "Assisting in Writing Wikipedia-like Articles From Scratch with Large Language Models", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 2 — the STORM pipeline.** "Figure 2: The overview of STORM that automates the pre-writing stage. Starting with a given topic, STORM identifies various perspectives on covering the topic by surveying related Wikipedia articles (1 - 2). It then simulates conversations between a Wikipedia writer who asks questions guided by the given perspective and an expert grounded on trustworthy online sources (3 - 6). The final outline is curated based on the LLM's intrinsic knowledge and the gathered conversations from different perspectives (7 - 8)."
  ![Figure 2 — "Topic t" feeds "① Survey" of "Related Articles" and "② Identify Perspectives" (a set of robots labelled P); "Add Specific Perspective" goes to the "Wikipedia Writer", which asks "Question q" of the "Expert" ("③ Read & Ask"); the Expert runs "④ Split Queries", "⑤ Search & Sift" and "⑥ Synthesize", returns "Answer a", and passes "Add Trusted Sources" to "References R"; the conversations are gathered as "Conversations {C0, …, CN}"; separately "⑦ Direct Generate" produces "Draft Outline OD", and "⑧ Refine" combines it with the conversations into "Outline O"](../figures/src-storm-2024/fig-02-page-4.png)
  *Source: Shao et al. (2024), "Assisting in Writing Wikipedia-like Articles From Scratch with Large Language Models", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
  The caption's step numbers are printed as circled digits (①–⑧) in the PDF.

- **Figure 3 — editors' perceived usefulness.** "Figure 3: Survey results of the perceived usefulness of STORM (n = 10)."
  ![Figure 3 — stacked bars on a five-point agreement scale for three statements: "I think it can be specifically helpful for my pre-writing stage." Somewhat Agree 70%, Strongly Agree 30%; "I think it will help me edit a Wikipedia article for a new topic." Neutral 20%, Somewhat Agree 50%, Strongly Agree 30%; "I think it can be a potentially useful tool for the Wikipedia community." Somewhat Disagree 10%, Neutral 20%, Somewhat Agree 60%, Strongly Agree 10%](../figures/src-storm-2024/fig-03-page-8.png)
  *Source: Shao et al. (2024), "Assisting in Writing Wikipedia-like Articles From Scratch with Large Language Models", Fig 3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
  These are the basis of §6's "unanimous" (100% agree on the first statement), "80%" (50% + 30%) and "70% ... with only 10% disagreeing".

- **Figure 4 — references accumulate over editing.** "Figure 4: Evolution of reference count in the Wikipedia article editing process."
  ![Figure 4 — line plot of "Number of references" (y axis, 0 to about 140) against "Edit progress (% of total edits)" (x axis, 0 to 100), with a line labelled "Average" rising from near 0 to about 88 and a widening shaded band around it](../figures/src-storm-2024/fig-04-page-14.png)
  *Source: Shao et al. (2024), "Assisting in Writing Wikipedia-like Articles From Scratch with Large Language Models", Fig 4.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
  The figure does not say what the shaded band represents. App. A uses it to show that "human-authored articles have a large number of references but they require numerous edits to achieve this".

- **Figure 5 — how often the sampled articles were edited.** "Figure 5: Distribution of edit counts for Wikipedia articles in our experiments (n = 100)."
  ![Figure 5 — histogram of "Percentage of articles (n=100)" against "Number of edits" (0 to about 5300), with a fitted curve; the tallest bar, near 30%, is in the bin just above 500 edits, and a long right tail runs past 4000 edits](../figures/src-storm-2024/fig-05-page-14.png)
  *Source: Shao et al. (2024), "Assisting in Writing Wikipedia-like Articles From Scratch with Large Language Models", Fig 5.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 6 — why sentences were unsupported by citations.** "Figure 6: Error analysis of unsupported sentences in 10 sampled articles."
  ![Figure 6 — pie chart: Lack Citation 47%, False Negative 15%, Improper Inferential Linking 14%, Incorrectly Split 12%, Inaccurate Paraphrasing 7%, Irrelevant Source 4%, Others 1%](../figures/src-storm-2024/fig-06-page-17.png)
  *Source: Shao et al. (2024), "Assisting in Writing Wikipedia-like Articles From Scratch with Large Language Models", Fig 6.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
  The seven slices sum to 100%. See Common confusion 7 for how the paper's "three main error categories" relate to these slices.

- **Figure 7 — the evaluation interface.** "Figure 7: Screenshot of the web application for evaluating the grounded article."
  ![Figure 7 — a web page with a left panel showing a selected citation ("Selected Key: 8", "Title: Taylor Hawkins - marshall.com", a snippet of text and its URL) and a main panel showing the generated article "Taylor Hawkins" with numbered citations, beginning with the lead section and "Early Life and Background"](../figures/src-storm-2024/fig-07-page-22.png)
  *Source: Shao et al. (2024), "Assisting in Writing Wikipedia-like Articles From Scratch with Large Language Models", Fig 7.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
  The article shown is the one reproduced in full in Table 12.

## Key innovation
1. **Automating pre-writing.** STORM treats research and outlining as their own stage and has an LLM system do both, instead of assuming the references or the outline are given (Table 1).
2. **Perspective-guided, conversational question asking.** Perspectives come from the tables of contents of related Wikipedia articles, and each perspective drives a multi-turn conversation with a search-grounded simulated expert. In the ablations, removing either the perspectives or the conversation lowers outline recall (Table 3) and the number of unique references collected (Table 5).
3. **FreshWiki and outline-level evaluation.** A dataset of recent, high-quality Wikipedia articles chosen to reduce training-data leakage, and two outline metrics (heading soft recall and heading entity recall) that compare an outline's headings with the human article's.
4. **Expert evaluation.** Ratings, preferences and free-text feedback from 10 experienced Wikipedia editors, which the paper uses to identify problems beyond factual hallucination: source bias and "red herring" connections between unrelated facts.

## Lineage

**Grew out of**

- Rohman, 1965, Pre-writing: the stage of discovery in the writing process (`rohman1965prewriting`; idea; no page here). For: STORM, a writing system that automates the pre-writing stage by perspectives and simulated conversations. Kept: The idea of pre-writing: a stage of discovery that comes before the writing itself. Changed: Language models carry out this stage automatically: they research the topic by asking questions and create an outline. “Rohman (1965) defines pre-writing as the stage of discovery in the writing process.” (PDF p. 4)
- Ram, 1991, A theory of questions and question asking (`ram1991questions`; idea; no page here). For: STORM, a writing system that automates the pre-writing stage by perspectives and simulated conversations. Kept: The idea that answers give rise to new questions, so that asking goes on in rounds. Changed: The idea is turned into a simulated conversation between a writer and an expert, both played by language models. “The theory of questions and question asking (Ram, 1991) highlights that while answers to existing questions contribute to a more comprehensive understanding of a topic, they often simultaneously give rise to new questions.” (PDF p. 4)

**Source not named**

- Perspective-guided question asking: no source, only the analogy with stakeholder theory.
- FreshWiki: the way of choosing recent, much edited articles has no named source.

**Led to**

- [Co-STORM](src-co-storm-2024.md) (method)

## Connections

- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: STORM uses GPT-3.5 models, later versions of GPT-3, to prepare an article: one asks the questions in the simulated conversations, another does most of the other steps. The final articles that the paper reports were written with GPT-4.
- [src-sentence-bert-2019](src-sentence-bert-2019.md) (uses) Sentence-BERT: STORM uses Sentence-BERT in two places: to find the collected sources that fit a section before it is written, and to measure how close the headings of an outline are to those of the human article.
- [src-rag-2020](src-rag-2020.md) (compares-with) RAG: STORM is tested against baselines that use retrieval-augmented generation, the approach studied in the RAG paper. They search with the topic and, in one case, with section titles, whereas STORM finds its material by asking questions in simulated conversations.
- [language-model](../concepts/language-model.md) (applies) Language model: STORM uses existing language models to ask and answer questions and prepare an outline. The paper reports results for writing the final article with GPT-4.
- [prompting](../concepts/prompting.md) (applies) Prompting: STORM works through prompts, that is, written instructions to a language model. They make the model find different viewpoints on a topic, play a writer who asks and an expert who answers, and draft the outline.
- [src-instructgpt-2022](src-instructgpt-2022.md) (cites) InstructGPT: The paper points to InstructGPT for models trained to follow instructions. Asked directly for questions, such models mostly give basic ones about surface facts; STORM is proposed to give language models a better way of research.
- [zero-shot](../concepts/zero-shot.md) (related) Zero-shot learning: STORM uses zero-shot prompts that give the language model instructions without worked examples of the task.
- [llm-agent-lineage](../lineages/llm-agent-lineage.md) (treated-in) Lineage of language-model agents: Shows the descent of this work among related ones.
- [src-co-storm-2024](src-co-storm-2024.md) (led-to) Co-STORM: A later paper whose core contribution grew out of this one.
- [src-autoresearch-2026](src-autoresearch-2026.md) (later-work) AutoResearch AI: A later review that describes this work.

## Common confusions

1. **STORM's focus is pre-writing, not the final prose.** The paper says it "primarily focuses on the pre-writing stage and does not optimize generating text with citations" (§5.1). The article-writing stage exists (§3.4), but the method's new parts are perspective discovery, simulated conversations and outline creation.
2. **The "expert" is an LLM, not a person.** In the simulated conversations both sides are LLM prompts; the expert's answers come from web search results that pass a rule-based filter. The real human experts in the paper are the Wikipedia editors of the evaluation (§6).
3. **"25% absolute increase" is a difference in shares of ratings, not in average scores.** It is the difference between the share of editor ratings at 4 or above for Organization (70.0% for STORM vs 45.0% for oRAG, Table 6). Each of the 20 article pairs was rated by 2 editors, so each share is out of 40 ratings (for example 57.5% = 23 of 40). The paper words these as shares of articles ("25% more articles"). Similarly, "10%" for coverage is 67.5% vs 57.5%.
4. **STORM did not beat oRAG on human-rated Verifiability.** In Table 6, oRAG averages 3.85 and STORM 3.80 ($`p`$ = 0.843), with equal ≥ 4 rates (67.5%). Only the Organization difference has $`p`$ < 0.05 among the five human-rated aspects.
5. **Two different rating scales.** Table 2's rubric grades are Prometheus scores on a 1–5 scale (Table 8); Table 6's ratings are human editors' scores on a 1–7 scale (Table 10). They are not comparable number for number.
6. **Heading soft recall measures coverage of the human outline, not writing quality.** It is the share of the human article's headings (in a soft, embedding-similarity sense) matched by the generated outline (App. C.1). A higher score means the outline covers more of what the human article covers.
7. **"Most common errors" in App. C.3 refers to the three named error categories.** In Figure 6, "Lack Citation" (47%) is the largest slice, but the paper sets aside sentences that "are incorrectly split, lack citations, or are deemed supported by the author's judgment" before naming its three error categories, of which improper inferential linking (14%) is the largest. Reading the "False Negative" slice as the author-judged-supported sentences is this page's inference: the paper's text names the other categories but never uses the labels "False Negative" or "Others".
8. **FreshWiki's "recent" is about leakage, not topic novelty.** Articles are chosen from the most-edited pages of February 2022 to September 2023 so that they were created or heavily edited after the tested models' training cutoff (§2.1).
9. **STORM's "RAG" baselines are not the RAG model of Lewis et al. (2020).** The paper uses "RAG" in a general sense: "Augmenting language models (LMs) with retrieval at inference time" (§7). Its RAG and oRAG baselines put search results into a prompt for gpt-3.5 or gpt-4 and train nothing (§4.3, §4.4). The vault's [RAG](src-rag-2020.md) page describes Lewis et al.'s specific recipe, in which a retriever and a generator are fine-tuned together.
10. **Three different "recall" measures.** *Heading entity recall* (Table 3) is "the percentage of named entities in human-written article headings covered by $`\mathcal{O}`$" (§2.2); *entity recall* in Table 2 is computed "in the article level" over the whole article; *citation recall* (Table 4) is the share of generated sentences whose citations support them. They are not comparable with one another.

## Glossary terms
- **Pre-writing** — the research and planning stage before drafting; the paper cites Rohman (1965), who "defines pre-writing as the stage of discovery in the writing process" (§3.1).
- **Perspective** — a description of a writer's focus (for example, an event planner), generated from related articles' tables of contents and used to steer question asking (§3.1).
- **Simulated conversation** — up to $`M`$ rounds of questions from the LLM "Wikipedia writer" and search-grounded answers from the LLM "expert" (§3.2).
- **Outline** — "a list of multi-level section headings" (§2.2), linearised with "#" for sections and "##" for subsections (footnote 6).
- **FreshWiki** — the paper's dataset of recent, B-class-or-above English Wikipedia articles (§2.1).
- **Heading soft recall** — soft recall of the human article's headings by the generated outline's headings, using embedding cosine similarity (§2.2, App. C.1).
- **Heading entity recall** — "the percentage of named entities in human-written article headings covered by $`\mathcal{O}`$" (§2.2).
- **Citation recall / precision** — sentence-level measures of whether citations support the generated sentences, "based on the definition in Gao et al. (2023)", judged by Mistral 7B-Instruct (§4.2).
- **oRAG** — "Outline-driven RAG" (§4.3), which §6 calls "the best baseline according to the automatic evaluation" (the Table 2 caption also calls it "the best baseline"). On outline quality (Table 3), RAG-expand scores higher than RAG/oRAG in three of the four cells and ties on GPT-3.5 heading entity recall (33.85).
- **B-class** — *(reading aid, not from the paper:)* a grade in Wikipedia's article-quality scale; the paper uses articles "predicted to be of B-class quality or above" by ORES (App. A).
- **Krippendorff's Alpha** — *(reading aid, not from the paper:)* a measure of agreement between raters, where 1 is perfect agreement and 0 is agreement at chance level; the paper reports it for the 1–7 human ratings (footnote 11).
- **Red herring fallacy** — one of two issues (with "overspeculation issues") that the paper says "arise when the generated articles introduce unverifiable connections between different pieces of information in $`|\mathcal{R}|`$ or between the information and the topic" (§6).

## Quotes
- The problem: "prior work on generating Wikipedia articles (Banerjee and Mitra, 2015; Minguillón et al., 2017; Liu et al., 2018; Fan and Gardent, 2022) has generally bypassed the pre-writing stage" (§1)
- The design: "The design of STORM is based on two hypotheses: (1) diverse perspectives lead to varied questions; (2) formulating in-depth questions requires iterative research." (§1)
- On the evaluator: "we acknowledge the possibility of the evaluator LLM overrating machine-generated text." (§5.1)
- On what goes wrong: "Compared to the widely discussed factual hallucination (Shuster et al., 2021; Huang et al., 2023), addressing such verifiability issues is more nuanced, surpassing basic fact-checking (Min et al., 2023)." (§6)
- On the framework: "We highlight that STORM offers a general framework designed to assist the creation of grounded, long-form articles, without depending extensively on prompt engineering for a single domain." (App. B)

## Open Questions

**Q1 — `category: agent` is a taxonomy call.** STORM is a pipeline of prompted LLM roles, two of which converse, and one of which calls a search engine. The paper calls it "a writing system" and "an LLM-based writing system"; it does not use the word "agent" for STORM. `agent` is the vault's bucket for LLM systems of this kind (the queue registered it there), but `nlp` would also be defensible.

**Q2 — how much of the gain is perspective and how much is conversation?** Table 3 shows larger drops for "w/o Conversation" than for "w/o Perspective" (with GPT-3.5, 77.97 vs 84.49 heading soft recall). Table 3's † marks compare STORM with the baselines, not with the ablation variants, and the perspective and conversation ablations are reported for outline quality and reference counts only, not for the final articles.

**Q3 — small inconsistencies in the source, reproduced as printed.** §5.2 says removing the outline stage "significantly deteriorates the performance across all metrics", but in Table 2 "w/o Outline Stage" has the highest Organization grade (4.87, bold, vs STORM's 4.82). Table 2's header reads "Comparsion", Table 7 reads "Average Numer of Sections", Table 6's STORM column is headed "Av.g.", and App. D reports payment as "50$". None of these is corrected here.

**Q4 — which version.** The ingested PDF is arXiv v2 (8 Apr 2024). Numbers here are v2's; the NAACL 2024 version (pp. 6252–6278) was not compared with it.

**Q5 — dependence on commercial services.** The reported results use OpenAI models and the You.com search API (§4.4). The paper says the pipeline "is compatible with other search engines" but reports no results with another search engine or with open models as the STORM backbone.

