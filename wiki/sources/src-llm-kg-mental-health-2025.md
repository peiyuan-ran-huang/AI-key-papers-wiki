---
title: "Large language model powered knowledge graph construction for mental health exploration"
type: source
tags: [LLM, NLP, knowledge-graph, information-extraction, mental-health, EHR, prediction, health-bio]
created: 2026-11-08
last_updated: 2026-12-28
status: cross-verified
sources: [gao2025mentalhealthkg]
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.29.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
citation_key: gao2025mentalhealthkg
doi: "10.1038/s41467-025-62781-z"
year: 2025
category: health-bio
architecture_family: hybrid
paradigm: supervised
key_innovation: "MDKG combines LLM-assisted literature extraction and curated databases in a mental-health knowledge graph that retains relationship conditions, study-population characteristics and provenance, then uses graph embeddings to represent patient medical histories."
lineage: []
task: biomedical-information-extraction-and-mental-disorder-prediction
venue: "Nature Communications 16:7526 (2025)"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Large language model powered knowledge graph construction for mental health exploration (2025)

## TL;DR

Gao and colleagues construct the Mental Disorders Knowledge Graph (MDKG) by combining literature-derived relationships with biomedical databases. Its distinctive feature is keeping the conditions, study-population details and provenance around an extracted relationship, rather than retaining only an entity–relation–entity triplet; conditions and population details exist for a part of the triplets, provenance for all. The paper reports improved internal UK Biobank prediction when medical-history graph embeddings accompany conventional factors; the authors present causal pathways assembled from literature risk relationships and also describe them as generating hypotheses for validation; in this wiki's reading, the extracted relationships and causal paths remain evidence to inspect, not estimated effects. (Main, pp.1–2, 6–10.)

## 🎓 For the newcomer

- **Intuition.** A finding about an exposure and depression can lose its meaning if its population or conditions disappear. MDKG attaches those qualifications and the supporting source to the relationship. A second use turns medical-history concepts into vectors that conventional prediction models can use. These are two connected stages: constructing a contextual evidence resource and evaluating a representation derived from it.
- **Prerequisites.** An entity is a named biomedical item; a triplet links a head entity to a tail entity by a specified relation. [Embeddings](../concepts/embedding-space.md) represent items as numeric vectors. [Fine-tuning](../concepts/fine-tuning.md) adapts an existing model using task data. The extraction model uses the span-based SpERT.PL framework, which has the transformer encoder [BERT](src-bert-2018.md) at its core; the authors also built in CODER++, an encoder trained on biomedical terms (Main, p.13). See [prompting](../concepts/prompting.md) for the separate use of instructions and examples to obtain LLM outputs.
- **Analogy — an analogy, not an identity.** Think of a structured evidence-extraction table in an epidemiological review. An exposure–outcome association needs columns for the study population, qualifications and source, not just the two variable names. MDKG makes such information graph-queryable. This analogy does not turn a graph edge into an adjusted effect estimate, a risk-of-bias judgment or a causal identification argument.
- **Why it mattered.** The paper brings literature extraction, evidence context and EHR representation into one mental-health resource. For health-data research, the transferable idea is to retain the provenance and population conditions of imported knowledge while testing whether that knowledge helps a specified prediction task. (Main, pp.2–5, 8–10.)

## Background

Mental-health findings are spread across publications and heterogeneous databases. The authors identify gaps in the coverage of lifestyle factors and relation types, the loss of contextual qualifications in flat triplets, and differences in evidence reliability across sources. Their literature collection contains **234,087 PubMed articles as of January 1, 2024**. They manually review annotations for **500 abstracts**, producing the Mental Disorders-Related Information Extraction Corpus (MDIEC). These are the retrieved article pool and annotated subset, respectively. (Main, pp.2, 10–12.)

The schema identifies nine entity types: Health Factors, Anatomy, Phenotype, Sign, Method/Procedure, Physiology, Gene/Protein, Disease/Symptom and Drug/Chemical. SI §2 lists seven primary relation types: Risk, Diagnostic, Characteristic, Association, Therapeutic, Hierarchical and Abbreviation. SI Table 1 separately lists **Occurs in** and **Located in** as conditional-statement types; Main Table 2 also includes those labels, printed as "Occurs_in" and "Located_in". The paper's references to seven and nine relation categories therefore need their local schema context preserved. (Main, pp.2, 12; SI, pp.3–4, 7.)

## Method

### Build and refine literature triplets

1. **Annotate entities.** BERN2 provides initial biomedical recognition. A dictionary of reviewed entities, GPT-4 noun-phrase extraction and QuickUMLS matching extend coverage. Reviewed annotations update the dictionary for subsequent batches.
2. **Annotate relations.** GPT-4 first answers whether a specified relation occurs in a sentence, then identifies the entity pairs if it does. Human annotators review the outputs using relation guidelines. Active learning prioritizes informative sentences using uncertainty and diversity; the described procedure uses weighted clustering and samples uncertain sentences from selected clusters.
3. **Train the extractor.** The authors use the span-based SpERT.PL framework with a BERT-based encoder and joint entity/relation classifiers. Their stated changes include active learning, the biomedical CODER++ encoder and NoisyTune parameter perturbations. SpERT.PL was fine-tuned on 400 abstracts and tested on 100 others (SI, note to Table 6, p. 10). The best model on the validation set is selected, and a final model is then trained with its parameters on all annotated data, for extraction from unannotated text.
4. **Refine outputs.** GPT-4o checks entity spans, types and relationships, and assigns an accuracy score. Triplets scoring below **5** on the stated **1–10** scale are reprocessed. Conflicting triplets are retained when GPT-4o attributes them to differing conclusions in their source articles; otherwise it selects a triplet. This remains model-mediated refinement. (Main, pp.10–13; SI §4.1–4.2.)

### Preserve context and integrate databases

Each literature relationship can carry entity attributes and relation conditions; the paper illustrates a population qualifier with a depression–fibromyalgia association conditioned on women. Study-population characteristics include age, gender, race, education, employment, sample size and cohort name. A separate pipeline locates baseline tables in PDFs/XML, extracts table text and asks an LLM for structured answers. The sentence-level triplet extractor and the full-text baseline-table pipeline have different scopes. (Main, pp.2–5, 11, 13.)

Side information records provenance and evidence-related attributes. The SI confidence score combines model prediction, journal impact, occurrence frequency, publication years, recency and contradictions. It is a weighted heuristic; its printed formulas have unresolved issues noted below. The paper reports a mean correlation of 0.78 between this score and the evaluators' ratings of insightfulness, which is not a check against correctness. It should not be read as a calibrated probability that a relationship is true. (Main, pp.5, 8; SI §3.)

For integration, the authors align source schemas, expand abbreviations and use SapBERT similarity and FAISS matching. They describe an entity-alignment threshold above **0.90**, link entities to biomedical ontologies/databases, and assign identifiers to clustered unmatched entities. (Main, pp.13–14.) The page's own advice: keep the source of each relationship after merging.

### Represent medical history and evaluate prediction

MDKG entities are mapped to ICD-10 and then Phecodes. RDF2Vec produces graph embeddings; embeddings mapping to the same Phecode are averaged, and a patient's recorded Phecode embeddings are averaged into a **200-dimensional** medical-history vector. The paper evaluates logistic regression (LR), random forest (RF), support vector machine (SVM) and XGBoost with graph embeddings alone, non-medical EHR factors alone, and their combination. (Main, pp.8–10, 14; Fig.5.)

The UK Biobank analysis is case–control and uses medical histories **1 to 7 years** before the first recorded diagnosis. The text excludes individuals with a single recorded diagnosis and excludes controls with specified psychiatric Phecodes. Table 1 reports anxiety **1000 cases / 2000 controls**, MDD **983 / 2000**, and bipolar disorder **1211 / 2000**. Preserve these counts separately from the text's stated **1:2** case-to-control ratio. Performance is reported under **10-fold cross-validation**, with variation across folds; this is the reported internal evaluation, not an external-validation result. (Main, pp.8–10; SI Table 7.)

**Classification basis.** `health-bio` follows the mental-health resource and UK Biobank task. `hybrid` describes the combined transformer/LLM extraction, graph representation and conventional prediction pipeline. `supervised` records the annotated extraction and labeled downstream prediction tasks, rather than the upstream pretraining of the component LLMs, the prompting of GPT-4 and GPT-4o, or RDF2Vec, which needs no labels.

## Results

### Resource size and information extraction

The paper reports **236,542 entities** and **1,913,461 triplets** in the literature-derived graph, including **880,692 normalized unique triplets**. It adds that among these 210,096 carry conditional statements and 115,391 baseline characteristics of the study population, while all carry side information. Its integrated graph contains **1,642,543 entities** and **10,702,976 relationships**. These are different construction stages and counting units. The abstract's novelty claim concerns associations absent from existing resources; absence from a resource does not establish a newly validated biological mechanism. (Main, pp.1–2.)

SI Table 2 reports the following F1 values; the refined row is labeled **Valid Joint NER & RE**:

| Task | Micro-F1 | Macro-F1 |
|---|---:|---:|
| NER | 0.89 | 0.88 |
| RE | 0.68 | 0.67 |
| Joint NER & RE | 0.63 | 0.63 |
| Valid Joint NER & RE | 0.79 | 0.76 |

The baseline-table review covers **302 documents**, including **238 PDFs**, of which **72** contain target tables. The SI identifies **12** table-not-found errors and **10** cases where a table is found but the final answer is wrong. It names missing headers, incomplete tables, horizontal layouts and LLM answer errors among the problems. These findings qualify the contextual metadata pipeline. (SI §4.3, Table 3.)

### Human evaluation

Four evaluators—two psychiatrists and two medical PhDs—evaluate triplets concerning anxiety and schizophrenia. The paper describes **100 nonredundant triplets per disease** and reports correctness **79.0%** for MDKG versus **78.3%** for GENA, which it describes as MDKG slightly outperforming GENA. On insightfulness the order reverses: the mean ± SD scores are highest for GENA (2.29 ± 0.03), followed by MDKG (2.18 ± 0.02) and PrimeKG (2.09 ± 0.01). Agreement on correctness varies by rater pair: the two clinical experts (d1–d2) reach moderate agreement (kappa 0.43), while a cross-disciplinary pair such as d2–phd1 reaches kappa 0.04. In this wiki's reading, with agreement this uneven, the small correctness difference between MDKG and GENA is weak evidence that either graph is more accurate. PrimeKG is excluded from correctness scoring because the evaluation lacks its original source sentences; it remains in the insightfulness/time comparison. This correctness task checks correspondence with supplied evidence, rather than clinical truth for every graph edge. (Main, pp.7–8.)

For traceable time values, the Source Data records the following evaluator rows. Values are copied with their seconds unit; no new aggregate is calculated:

| Evaluator | PrimeKG | GENA | MDKG |
|---|---:|---:|---:|
| d1 | 112s | 82s | 34s |
| d2 | 135s | 80s | 32s |
| phd1 | 126s | 87s | 28s |
| phd2 | 143s | 92s | 30s |

Source: `fig4b_data!A11:D15`; compare Main p.8's time summary, which reports 62–77% less time than with PrimeKG and GENA (the abstract says "up to 70%"). The graphs provide different amounts of contextual evidence to raters, so this comparison does not isolate a single model or metadata component.

### Prediction

Selected **paper-reported mean ± SD AUC** results are below. The numbers are transcribed from the Results, not independently recomputed estimates; SD is not a confidence interval. The complete `fig5c_data!A1:M56`, including fold values and supplied mean/SD rows, was also read.

Three inputs were compared: graph embeddings of the medical history, non-medical EHR factors, and both. No model is reported that takes the same medical history without the graph, for example as plain disease indicators. So the gain shows what medical history in this form adds to non-medical factors, not what the graph adds to medical history (the page's own remark).

| Condition and classifier | KG only | EHR factors only | EHR + KG |
|---|---:|---:|---:|
| MDD, XGBoost, comprehensive non-medical factors | 0.71 ± 0.02 | 0.82 ± 0.03 | 0.89 ± 0.02 |
| Bipolar disorder, XGBoost | 0.66 ± 0.03 | 0.85 ± 0.02 | 0.88 ± 0.02 |
| Anxiety, LR | Not separately quoted | 0.79 ± 0.01 | 0.83 ± 0.02 |

Sources: Main pp.9–10; `fig5c_data` headers/blocks at rows 1–14, 15–28 and 29–42. The prose gives a range across KG-only anxiety models rather than a separate LR mean ± SD, so that cell is not filled by rounding the workbook's stored values.

In the MDD environmental-factor setting, the paper reports SVM AUC **0.57 ± 0.06** with EHR factors and **0.78 ± 0.03** with added graph embeddings. Do not combine that restricted-factor setting with the comprehensive-factor MDD comparison. (Main, p.9; `fig5c_data!A43:M56`.)

## Figures

**[figure-extract-deferred]** Raster figure capture/embedding is deferred. The descriptions below follow the source captions and extracted in-figure labels where specified; no image is reproduced. Safe page renders were used separately to check Main Table 1/Fig.5 and SI score/Table 2 text, and do not constitute a complete figure-capture inventory.

Collective attribution: Gao et al. (2025), *Large language model powered knowledge graph construction for mental health exploration*, Nature Communications 16:7526, Figs.1–6 and Supplementary Fig.1.

- **Fig.1:** contextualized triplet example and the literature/database construction pipeline (caption, p.3).
- **Fig.2:** literature relation/entity-pair composition, source distribution and an MDD knowledge-retrieval example (caption, p.4).
- **Fig.3:** condition-related word cloud, elderly/adolescent entity frequencies and panel c, titled "Example Causal Knowledge Graph Centered on Depression" and listing "Possible causal paths" (caption and panel labels, p.6). The caption says its "directed edges indicate potential causal influence as inferred from the literature"; this wiki reads the graph as literature-linked hypotheses, not estimated effects.
- **Fig.4:** graph composition/coverage, human correctness/insightfulness/time comparisons, rater agreement and entity ontology distribution (caption, p.7).
- **Fig.5:** EHR/graph workflow, SHAP attribution and AUC comparisons (caption plus panel labels, p.9). The in-figure labels distinguish MDD from MDD (Environment).
- **Fig.6:** annotation and baseline-table extraction workflows (caption, p.11).
- **Supplementary Fig.1:** confidence-score distributions by relation type (caption, SI p.6); its full underlying distribution has not been semantically reviewed for this page.

## Key innovation

The contribution is a mental-health knowledge resource that makes context and provenance part of the extracted relation, together with a demonstration of using graph embeddings as medical-history features. The evidence pipeline combines specialized supervised extraction, LLM assistance and manual annotation. The patient prediction experiment evaluates a downstream use of that resource; its metrics are separate from extraction F1 and human triplet correctness.

## Lineage

**No parent**: The paper names only parts that it uses or joins.

**Source not named**

- Enriching each relation with context (conditional statements, characteristics of the study population, side information): presented as the authors' own, no source named.
- Large language models, named in title and abstract: GPT-4, GPT-4o and ChatGPT are used without a reference.

## Connections

- [src-bert-2018](src-bert-2018.md) (uses) BERT: The authors fine-tune an extraction model built around BERT on an annotated dataset so it can identify entities and classify their relationships.
- [src-faiss-2024](src-faiss-2024.md) (uses) Faiss: The authors use Faiss to find the closest vector match for a term. They treat terms as referring to the same entity when their vectors are sufficiently similar.
- [src-deepevidence-2026](src-deepevidence-2026.md) (contrasts-with) DeepEvidence: MDKG is a public graph that consolidates evidence on mental disorders. DeepEvidence queries separate sources during a research task and keeps an internal graph of the entities and relationships it finds.
- [llm-assisted-evidence-synthesis](../concepts/llm-assisted-evidence-synthesis.md) (applies) LLM-assisted evidence synthesis: The paper uses large language models to bring together evidence from the medical literature and from curated databases. The result is a large network of linked statements about mental disorders.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: The authors turn their knowledge graph into vectors and average the vectors of the medical codes recorded for a patient. This summary of the patient's medical history then helps to predict mental disorders.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: The authors further train an existing extraction model on annotated data, then use it to identify entities and relationships in unannotated abstracts.
- [prompting](../concepts/prompting.md) (related) Prompting: The authors prompt language models to identify types of relationships in sentences, refine extracted relationships, and answer questions about content extracted from tables.

## Common confusions

- **An extracted relation versus a causal effect.** From the literature risk relationships the authors "construct a causal KG for mental disorders that illustrates unidirectional causal relationships" and state that "the graph displays multiple causal pathways for depression"; they also call one such path "a potential mechanistic pathway", label the figure's paths "Possible causal paths" and add that "This exploration also generates hypotheses for subsequent validation" (Main, pp.6–7; Fig.3c). In this wiki's reading, an edge or path assembled from literature statements alone supplies no identification argument for an intervention effect.
- **Extraction F1 versus prediction AUC versus human correctness.** They evaluate different objects: identifying text entities/relations, discriminating case–control outcomes, and judging triplets against evidence.
- **A contextual qualifier versus an effect modifier.** Retaining a population label makes a source's scope visible. It does not, by itself, estimate interaction or transportability.
- **Averaged history embeddings versus a temporal sequence model.** The patient representation described in Methods averages mapped Phecode vectors. The pre-diagnosis history window and an explicitly modeled temporal trajectory are different things.
- **A confidence score versus validated certainty.** Provenance and a heuristic score help prioritize inspection. They do not resolve the source quality, entity-alignment and LLM-error limitations the authors acknowledge.

## Glossary terms

- **MDKG:** Mental Disorders Knowledge Graph, the integrated resource and its literature-derived precursor discussed here.
- **MDIEC:** manually reviewed mental-disorder information-extraction corpus used for training/evaluation.
- **NER / RE:** named entity recognition / relation extraction.
- **Conditional statement:** the context in which a triplet applies: for whom, when, under which experimental conditions, or where in the body.
- **Side information:** source and confidence-related metadata accompanying a triplet.
- **Phecode:** the phenotype code grouping used to connect medical histories with graph entities.
- **RDF2Vec:** the graph embedding method used here before Phecode-level and patient-level averaging.
- **AUC:** the area under the receiver operating characteristic curve used for the prediction comparisons.

## Quotes

> "This exploration also generates hypotheses for subsequent validation."
>
> — Main, p.7, causal-pathway discussion.

> "Triplets with a score below 5 are reprocessed."
>
> — Main, p.13, GPT-4o refinement.

## Open Questions

- **Author-stated limitations:** sentence-level abstract extraction can miss information outside the predefined scope, and entity synonym/abbreviation alignment can compromise quality and connectivity. How would fuller-text extraction and independent checks change the graph? (Discussion, p.10.)
- **Prediction transport and evaluation design:** how well do these UK Biobank case–control results transfer to new populations or prospective clinical use? The paper reports internal cross-validation; this page does not reproduce model fitting, leakage checks, calibration or clinical utility. By the Methods (Main, p.10), the sample size was not predetermined by a statistical method, the experiments were not randomized, and the investigators were not blinded during annotation, model training or outcome assessment.
- **Source inconsistencies remain unresolved.** Table 1's counts differ from a universal 1:2 ratio. Main p.2 gives the literature-based share of four relationship types: **53.75%** (diagnostic), **72.79%** (location), **77.16%** (therapeutic) and **32.01%** (risk). In `fig2b_data`, the model-prediction rows store **0.3941** (E16), **0.2973** (E18), **0.7014** (E20) and **0.3201** (E19), so only the last agrees. The sheet uses different totals for one and the same type; the same counts divided by the total of another row (D28, D25 and D11) give the printed percentages (the page's own calculation). Which total is right is not said. SI p.5 prints a frequency-score exponent without a minus sign although its prose describes normalization; the confidence formula is not repaired or implemented here. SI prose gives GPT3 RE F1 **0.51**, while SI Table 5 gives **0.42**; neither is used as a resolved comparative result on this page.
- **Source Data coverage:** the main PDF and SI PDF were read completely through annotation-safe extracts. The exact owner-authorized workbook at SHA-256 `22a28cbeccaf70e22f5539f6ddced5117e3cbcdef41ef65921d58e14d7fa17bc` was completely machine-extracted and validated: **1,985,470 values**, **11 sheets**, **263 bounded parts**, no uncached-formula locators. Machine extraction is distinct from semantic reading. The ten small sheets below were read in full; only `Sfig1_data!A1:B5` was read in the large distribution sheet. **`Sfig1_data!A6:B992049` remains semantically unreviewed**; no distribution statistic, ranking or absence claim is inferred from those unread records. Reporting Summary, peer-review file, external code/corpus archives and individual-level UK Biobank data are outside this page's source reading.

| Sheet | Inspected range | Purpose and units | Page use |
|---|---|---|---|
| fig2a_data | A1:C28, full | relation/entity-pair categories and counts | Fig.2 scope; no aggregate recomputation |
| fig2b_data | A1:E30, full | resource counts, local totals and stored proportions | source-discrepancy disclosure |
| fig3b_data | A1:G11, full | condition-related entity frequencies (%) | Fig.3 scope; no prevalence inference |
| fig4a_data | A1:C27, full | graph-specific source/target type counts | Fig.4 scope |
| fig4b_data | A1:D15, full | rater correctness, insightfulness and time (s) | human-evaluation time rows A11:D15 |
| fig4c_data | A1:F6, full | mental-disorder triplet counts by graph | Fig.4 scope; no new coverage ratio |
| fig4d_data | A1:E7, full | kappa and agreement values | Fig.4 scope; no new rater aggregate |
| fig4e_data | A1:I10, full | ontology/entity-type counts | Fig.4 scope |
| fig5b_data | A1:G16, full | supplied feature ranks and SHAP values | Fig.5 scope; no causal feature-effect claim |
| fig5c_data | A1:M56, full | AUC folds and supplied mean/SD rows | prediction conditions, headers and evidence blocks |
| Sfig1_data | A1:B5 | Relation and Score headers; distribution purpose from SI §3/Fig.1 | no page statistic grounded in the full distribution |

The complete machine stream SHA-256 is `5efc59e25a932e687b6bc1ccf15c0bf48f05e939adf41535d23162f7f7e18ab2`. Complete small-sheet reading covers **1,372** values; the large-sheet inspection includes the header and four data rows.
