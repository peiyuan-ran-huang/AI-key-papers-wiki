---
title: "PubMind: literature-based genetic variant extraction and functional annotation using large language models"
type: source
tags: [NLP, LLM, genomics, variant-interpretation, literature-mining, prompting, few-shot]
created: 2026-11-09
last_updated: 2026-12-28
status: cross-verified
sources: [wang2026pubmind]
audit_scope: facts-and-teaching
audited_on: 2026-12-09
audited_by: paper-audit-v0.22.1
cross_model_verified_by: claude(claude-opus-5-5)
cross_model_verified_on: 2026-12-09
citation_key: wang2026pubmind
doi: "10.1038/s41467-026-76834-4"
year: 2026
category: health-bio
architecture_family: transformer
paradigm: other
key_innovation: "A staged pipeline combines BERT text triage, prompted LLM extraction and normalization to assemble literature-grounded variant-disease-pathogenicity records with source context."
lineage: []
task: biomedical-information-extraction
venue: "Nature Communications 17, 9962 (2026)"
source_sha256: "076230359ecb745ca9d08ba8fe375d2e1c8ac807be0aa15835a27422a8f42619"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an Anthropic Claude model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# PubMind: literature-based genetic variant extraction and functional annotation using large language models (2026)

## TL;DR

PubMind turns biomedical text into structured gene-variant-disease-pathogenicity associations by filtering text with BERT, prompting an instruction-tuned LLaMA model, and normalizing its outputs. Its PubMind-DB application combines literature-derived records across several variant classes, but extraction accuracy, completeness of an association, and clinical validity are different questions. The paper contains unresolved discrepancies in database totals, metric names and some supplementary examples; the detailed counts and qualifications below take precedence over its broad headline summaries.

## 🎓 For the newcomer

- **Intuition.** Finding a mutation name in an article is only the beginning. A useful record also needs the gene, the disease, what the article says about pathogenicity, and the supporting context. PubMind first screens out unlikely paragraphs, then asks a larger language model to fill these fields, before reconciling names and coordinates across records.
- **Prerequisites.** [Language models](../concepts/language-model.md), [prompting](../concepts/prompting.md), [few-shot in-context learning](../concepts/few-shot.md), [fine-tuning](../concepts/fine-tuning.md), and [embedding spaces](../concepts/embedding-space.md). The distinction between a text mention and a normalized genetic variant is especially important here.
- **Analogy — explicitly an analogy.** Think of a literature-review workflow with a rapid screening assistant, an extraction form, and a subsequent coding stage that reconciles different descriptions of the same exposure or outcome. PubMind automates analogous steps for genetic variants. Repeated paragraphs about one variant resemble multiple extracted passages from one study: they are useful context, but they are not independent replications or a causal effect estimate.
- **Why it mattered in this paper's setting.** The contribution is a practical bridge from scattered literature to structured variant knowledge with source links and explanations. The experiments illustrate how prompted extraction can add relationships and context beyond isolated entity tagging, while exposing the trade-off between efficient paragraph processing and integration across an entire article.

## Background

The authors, Peng Wang and Kai Wang, motivate PubMind through limitations in the coverage and contextual detail available from existing variant resources. ClinVar and HGMD are comparison resources; tmVar, PubTator and LitVar are discussed as tools that recognize entities or connect variant mentions to existing records. The paper's intended extension in functionality is to extract variant-disease-pathogenicity relationships and contextual evidence directly from text, including cases where the relationship requires interpretation rather than a literal adjacent phrase. These are the authors' descriptions of the resources at publication, not a current comparative audit of them. (Main pp. 1-2.)

The worked examples concern variant interpretation, functional evidence and literature retrieval. They do not establish a causal effect of a variant or validate an automated treatment decision. The paper's discussion of possible clinical-note applications is separate from its large PubMed/PMC corpus analysis.

## Method

### Sources and reading scope

This page draws on the main article, Supplementary Information, the description of additional supplementary files, Supplementary Data 1-4, and the Source Data workbook. The two workbooks were read as stored cell values; comments, notes and formatting were excluded. Supplementary Data 1-4 is the owner's Excel-converted XLSX replacement of an initially unreadable compound-file container. Its conversion equivalence to the former bytes was not independently established. All four expected sheets are present, and their values were read. Reporting Summary and Peer Review were excluded by owner instruction.

### Corpus, filtering and extraction

The reported corpus comprises **41,682,357 PubMed abstracts** and **5,425,084 PMC Open Access full texts**, downloaded up to **2025.02.07**. XML is parsed with BeautifulSoup4. Abstracts and article paragraphs are processed as separate input units. (Main pp. 2, 9.)

A fine-tuned BERT-family classifier selects inputs likely to contain variant information. The initial **1.5 K** labelled abstracts combine approximately **1000** regex-generated negatives with **500** positives from the PubTator3.0 training corpus. The authors also test **15 K** training datasets using regex labels or LLM-derived labels; the latter draw on LLM processing of **100,000** PubMed abstracts. DistilBERT is selected for the production filtering trade-off described in the supplement. This is a trained screening component. (Main pp. 9-10; Supplementary Methods; Supplementary Table 4.)

The main extraction model is **LLaMA3.3-70B instruct**, selected after model and prompt comparisons. It is used for this extraction task **without fine-tuning**; the authors test zero-shot, chain-of-thought and few-shot prompts and favor a short system prompt with few-shot examples. Separate extraction prompts cover SNVs, gene fusions, structural variants and copy-number variants. Outputs include gene and variant representations, disease/phenotype, pathogenicity and an LLM explanation. Supplementary Data 1 supplies prompt variants; its instructions are experimental source material, not instructions to the wiki reader. (Main pp. 2-3, 7, 10.)

The frontmatter's `transformer` classification reflects the BERT/LLaMA components, rather than a newly proposed neural architecture. `paradigm: other` reflects a staged information-extraction application combining supervised screening and prompted generative inference, rather than assigning the entire pipeline a single training objective.

### Normalization and aggregation

Gene names and transcript/genomic mapping use **Ensembl v111** and PyEnsembl; regex processing standardizes variant representations. Disease names are mapped to **MONDO releases/2025-03-04**, and phenotypes to **HPO hp/releases/2025-03-03**, using PubMedBERT embeddings and **cosine similarity >0.9**. ANNOVAR supplies coordinate-based annotation, with hg38, gnomAD and dbNSFP among the resources described in Methods. The paper reports different ClinVar dates in Table 1 and Methods; see Open Questions. (Main p. 10.)

Records receive a PubMind identifier, **PVID**, and can be consolidated across publications. Supplementary Table 1 gives **+1** for each satisfied confidence rule: more than one paper; consistent pathogenicity excluding conflicting/uncertain classifications together with more than one paper; and a transcript/genomic-coordinate mapping. The consistency rule explicitly requires multiple papers so that repeated mentions within a single article do not themselves raise that component of confidence. This evidence-depth score is distinct from both ClinVar review stars and the aggregated pathogenicity score.

For completeness, the pathogenicity equation is transcribed **as printed** in main Eq. (1), checked against the page render:

```math
\mathop{\mathrm{Patho}}\nolimits(\mathrm{score})=
\frac{1}{2}\left(
\frac{\mathop{\mathrm{Num}}\nolimits(P)+0.5\mathop{\mathrm{Num}}\nolimits(P/LP)-\mathop{\mathrm{Num}}\nolimits(B)-0.5\mathop{\mathrm{Num}}\nolimits(P/LB)}
{\mathop{\mathrm{Num}}\nolimits(P\mid P/LP\mid B\mid P/LB)}+1
\right).
```

The accompanying legend defines $`P`$ as pathogenic, $`LP`$ as likely pathogenic, $`B`$ as benign and $`LB`$ as likely benign, whereas the equation itself uses the combined-looking labels $`P/LP`$ and $`P/LB`$. This page preserves those printed tokens and does not silently replace $`P/LB`$ with $`LB`$, infer an implementation, or interpret the score as a calibrated clinical probability. The paper-level alternative applies the same equation within each paper and then averages across papers. (Main p. 10.)

### Evaluation design

Variant extraction is assessed using **500 PubMed abstracts** with labelled variants; disease extraction uses the NCBI disease corpus. Supplementary Table 3 compares macro precision, recall and F1 with mutation-recognition tools, including a separate manually adjusted PubMind setting for semantically correct reformulations. A separate case study uses **three 2026 PMC articles** under four input settings: whole text or individual paragraphs, each with or without BERT filtering. The accompanying workbook distinguishes text-only retrieval from PDF-informed human review; table-only evidence cannot be assumed available to a text-only input. (Main pp. 3-5, 10; Supplementary Methods; Supplementary Data 3-4.)

## Results

### Database size: keep the units separate

The following are the paper's **Table 1** counts, not a reconciliation of its headline estimate:

| Variant class | Literature-derived records | Consolidated unique variants / PVIDs | Transcript/genomic-mapped VCF-format variants | ClinVar overlap |
|---|---:|---:|---:|---:|
| SNV | 1,017,540 | 579,844 | 916,538 | 97,214 (10.6%) |
| Gene fusion | 174,784 | 85,966 | — | — |
| Structural variant | 191,643 | 69,993 | — | — |
| Copy-number variant | 89,953 | 29,457 | — | — |
| Total | 1,473,920 | 765,260 | 916,538 | 97,214 (10.6%) |

The SNV text separately reports **419,012** unique variants mapped to transcripts before accounting for multiple codon-level representations. Thus the VCF-format count is not interchangeable with unique PVIDs. The **10.6%** overlap uses the mapped SNV representation population; it is not an overlap percentage for every record or all variant classes. The abstract's **~1.3 million unique variants** remains unreconciled with the table. (Main pp. 1, 4-5.)

### Recognition, disease extraction and complete associations

- The main text summarizes few-shot SNV extraction as **>90% accuracy**, while the SI describes it as near 90%. The Source Data's **short sys / few-shot** row stores DNA accuracy **0.865296803652968** and protein accuracy **0.872340425531914** (`Supplementary Figure 2!C13:F13`). The headline is therefore retained as an author statement, not a threshold established for both endpoints in every reported setting. Corpus comparisons report macro F1 **0.750** on OSIRIS and **0.830** on SETH. After manual normalization of semantically correct variant outputs, the reported scores are **0.804 / 0.836** on tmVar3 DNA/protein and **0.847 / 0.890** on Wei2013 DNA/protein; the corresponding unadjusted PubMind scores are **0.689 / 0.636** and **0.776 / 0.807**. Preserve the manual-adjustment condition; these are not uniformly untouched end-to-end outputs. (Main pp. 3-4; Supplementary Table 3.)
- The disease experiment reports **593 abstracts**, **729** extracted diseases and **728/729**, while printing **>0.999** accuracy; the main Results instead say **99.9% accuracy**, the Discussion **99.9% precision**, and the abstract **99% precision**. The supplement reports **0 hallucination**, alongside one potentially inaccurate disease extraction. These labels and numerical statements are retained as source discrepancies, rather than merged into a new accuracy claim. (Main pp. 1, 3, 7; Supplementary Methods; Supplementary Fig. 3; Supplementary Data 2.)
- In the three-article case study, main p. 5 reports **10 versus 3** variant associations for paragraph-level versus full-text input. The same passage says filtering preserved retrieval in the paragraph comparison. That is a bounded text-retrieval result: it does not show that every PDF-grounded variant, normalized association or pathogenicity assignment is recovered correctly. The supplementary workbooks show split records, table-only misses, normalization failures and label discrepancies. For example, Supplementary Data 3 records ATP2B1 ground truth as **likely pathogenic** at **G29**, while filtered paragraph output at **K29:L29** says **likely benign**. The paired AP4M1 records in Supplementary Data 4 **rows 3-4** and **16-17** illustrate the same underlying variant appearing with incomplete DNA/protein descriptions. Cell values alone do not verify the colored highlights mentioned by the paper.
- The paper-level and paragraph-level pathogenicity scores are reported as **Pearson r = 0.997** and **Spearman ρ = 0.997**. This aggregate comparison addresses one consequence of repeated mentions; it does not make paragraphs independent or eliminate the incomplete-record problem. (Main p. 5; Supplementary Fig. 4.)

### Concordance and worked examples

The ClinVar comparison uses **97,214** mapped variants. Figure 2b reports **100.0%** concordance in the four-star stratum, whose in-figure sample size is **n=29**. This is concordance in a selected overlap stratum, not clinical accuracy across all of PubMind-DB. Figure 2c compares scores for **116,532** variants and displays **Corr = 0.3493**; the paper's qualitative statement about agreement in the highly pathogenic region should not be widened into uniformly strong overall correlation. Figure 2d's categorical comparison concerns **23** tools; the score comparison concerns **51** tools. (Main pp. 4-5; viewed Fig. 2 labels; Source Data `Figure 2d`.)

For **nine IRF6 variants**, the aggregated PubMind annotations have **3 exact matches + 6 agreements without conflict**, reported as **9/9** concordance with the functional-assay comparison. The single-paper setting has **5 exact matches** and **4 unknown** assignments. The scoring definition counts an assignment such as benign versus conflicting among agreements without conflict; **9/9** therefore does not mean nine identical benign/pathogenic labels. This is a selected case study, not a representative diagnostic-validation cohort. (Main pp. 7-8; Fig. 4.)

In the PDGFRB example, querying the explanation field for **imatinib** retrieves treatment-related literature context: the paper reports **45 of 339** associated fusions and **5 of 31** structural variants with that keyword in their reasoning fields, as well as recovery of the previously identified **four SNVs**. These are retrieval examples and author-reported literature associations, not prospective evidence that model-generated treatment recommendations improve outcomes. (Main p. 7.)

### Efficiency: workloads and hardware matter

Supplementary Table 5 compares filtering on a base of **826,393 paragraphs**. The fine-tuned DistilBERT row retains **10,326** inputs, yields **23,559** raw outputs and lists **98.80%** input reduction. Its separate whole-corpus runtime column gives **5 days (real run time)** for **5.4M PMC full texts**, using **8 H100 GPUs**, arranged as **4 jobs × 2 H100**. The no-filter and regex entries, **412 days** and **7 days**, are estimates based on relative filtering rates and that measured reference. The five-day entry must not be read as runtime measured solely on the small paragraph experiment. Main p. 7's **500 articles / ~3.5 hours / 4 A100 GPUs**, the prompt-timing experiments and the Discussion's **1-2 weeks with 4 A100 GPUs** refer to other runtime statements. They are not a single controlled speedup comparison. (Main pp. 7, 9; Supplementary Methods; Supplementary Tables 4-5.)

## Figures

**[figure-extract-deferred]** Tracked image crops and a figure manifest are deferred. The inventory below summarizes the source captions and table text; where an in-figure value is used above, it is explicitly attributed to the viewed label rather than to a caption. Safe main-page renders **3, 4, 8 and 10** were viewed for the architecture, concordance/case-study details and equation. This is not a claim that publication-ready figure crops have been extracted.

**Collective attribution:** Source: Peng Wang and Kai Wang (2026), *PubMind: literature-based genetic variant extraction and functional annotation using large language models*, main Figs. 1-4 and Table 1; Supplementary Figs. 1-5 and Supplementary Tables 1-5.

| Item | Source-described purpose |
|---|---|
| Fig. 1 | Filtering, LLM inference, normalization and the resulting variant-disease-pathogenicity record. |
| Fig. 2 | ClinVar concordance, review-status strata and comparisons with computational predictors. |
| Fig. 3 | Variant-class pathogenicity, confidence and frequently mentioned disease distributions. |
| Fig. 4 | IRF6 functional-assay comparison, including exact matches, non-conflicting agreements and unknowns. |
| Table 1 | Database counts at distinct record, unique-variant and mapped-representation stages. |
| Supplementary Fig. 1 | Model comparisons for variant extraction. |
| Supplementary Fig. 2 | Prompting comparisons for accuracy and runtime. |
| Supplementary Fig. 3 | Disease-extraction similarity and manually examined outputs. |
| Supplementary Fig. 4 | Paragraph-level versus paper-level pathogenicity-score comparison. |
| Supplementary Fig. 5 | Source-section, publication-year and journal distributions. |
| Supplementary Table 1 | PubMind confidence criteria. |
| Supplementary Table 2 | Examples explaining discrepancies between benchmark labels and generated variant representations. |
| Supplementary Table 3 | Mutation-recognition benchmarks, including manually adjusted PubMind rows. |
| Supplementary Table 4 | Filtering-model comparisons and output-quality quantities. |
| Supplementary Table 5 | Input reduction and runtime comparison with estimated versus measured entries. |

## Key innovation

The distinctive contribution is the integration of inexpensive semantic screening, configurable LLM extraction and downstream normalization into a literature-scale variant-knowledge pipeline. It retains context and explanations alongside normalized records, rather than reducing the output to isolated mutation-name tags. The experiments also make the paragraph-versus-document trade-off concrete: more local mentions can be retrieved while links between separated DNA/protein descriptions are lost.

## Lineage

**No parent**: The paper names only parts that it uses or joins.

**Source not named**

- PubMind: for its overall design (a filter stage, then prompted extraction by a language model, then normalisation) the paper names no earlier work as source.
- PubMind-DB: no earlier database is named as the model for the whole; ClinVar and HGMD appear as resources with gaps, but the confidence tiers are said to be inspired by ClinVar, and the summary of pathogenicity follows a similar approach to ClinVar's.

## Connections

- [src-bert-2018](src-bert-2018.md) (uses) BERT: PubMind filters its input with a fine-tuned model of the BERT family. The original BERT was fine-tuned and tested for this step beside other variants; the smaller DistilBERT was chosen.
- src-clinvar-2018 (uses) ClinVar: PubMind takes inspiration from ClinVar for its graded confidence scores and uses a similar way to summarize how likely a variant is to cause disease. It also checks its labels against ClinVar’s.
- [src-cot-2022](src-cot-2022.md) (uses) Chain-of-thought prompting: PubMind tested chain-of-thought prompts as one of several ways to instruct its language model. They were more accurate than prompts without examples, but a short prompt with a few examples was preferred.
- [src-deepseek-r1-2025](src-deepseek-r1-2025.md) (uses) DeepSeek-R1: PubMind tested models of the DeepSeek-R1 series beside those of the LLaMA family for recognising genetic variants in text; a LLaMA model was the most precise and was chosen.
- [src-llama-2023](src-llama-2023.md) (uses) LLaMA: PubMind uses a later model of the LLaMA family, LLaMA 3.3 in its 70B instruction-tuned form, as it is: prompts make it read the filtered texts and extract which variant is linked to which disease.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: PubMind trains a small existing language model further on labelled abstracts, so that it can tell which paragraphs contain information on genetic variants. This model filters the text for the framework.
- [llm-assisted-evidence-synthesis](../concepts/llm-assisted-evidence-synthesis.md) (applies) LLM-assisted evidence synthesis: The paper uses large language models to extract from biomedical texts how genetic variants relate to functions and diseases, with the supporting evidence. The result is a database of variants.
- [prompting](../concepts/prompting.md) (applies) Prompting: PubMind extracts its data on genetic variants with written instructions, called prompts. Each prompt is tailored to one class of variants and tells a ready-made language model, which was not trained further, which details to pick out of a text.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: PubMind matches the disease and phenotype names written by the language model to standard vocabularies by comparing their embeddings, number vectors produced by PubMedBERT, and accepts a match only when the two are very similar.
- [few-shot](../concepts/few-shot.md) (related) Few-shot learning: In PubMind a short instruction with a few worked examples gave the best balance between accuracy of variant extraction and computing time. The language model itself was not trained further.

## Common confusions

- **Entity recognition versus a complete association.** Recognizing a variant string does not guarantee the correct gene, disease, DNA/protein pairing and pathogenicity for that record.
- **Extracted evidence versus clinical truth.** A literature-derived label and its generated explanation are evidence for review, not a validated clinical classification or treatment recommendation.
- **PubMind score versus ClinVar stars.** Pathogenicity aggregation, PubMind evidence-depth confidence and ClinVar review status are different quantities.
- **Literature records versus unique variants.** Multiple passages and alternative coordinate/codon representations can lead to different counts. Use Table 1's units and denominator explicitly.
- **Prompting versus fine-tuning.** The no-fine-tuning statement concerns the extraction LLM in this task; it does not apply to the trained screening classifier or imply that the instruction model had no prior training.
- **High correlation versus correct records.** Agreement between two aggregated scoring procedures does not establish that every extracted association is complete or correctly normalized.

## Glossary terms

- **PVID:** PubMind's identifier for a consolidated variant entry.
- **Pathogenicity assignment:** The label inferred from the source's disease and functional context.
- **Confidence score:** The evidence-depth tally specified in Supplementary Table 1, separate from pathogenicity.
- **Normalization:** Reconciliation of variant representations, genomic/transcript coordinates, and disease/phenotype names.
- **Hallucination:** An output judged unsupported in the described extraction check; this differs from an inaccurate or incomplete association.
- **SNV / SV / CNV:** Single-nucleotide variant, structural variant and copy-number variant, the paper's named extraction classes alongside gene fusions.
- **Macro F1:** The benchmark metric explicitly reported in Supplementary Table 3; its settings and manual-adjustment condition must travel with each score.

## Quotes

> “PubMind processes abstracts and paragraphs independently rather than entire full texts.”
>
> Main p. 9, Discussion, limitations paragraph. This bounds the production input scope.

## Open Questions

1. **Which database total should be treated as definitive?** The abstract and introduction describe **~1.3 million unique variants**, whereas Table 1 gives **765,260** unique PVIDs and **1,473,920** records. Supplementary Fig. 5's caption gives **3,032,198 SNV records**, unlike Table 1's **1,017,540** literature-derived SNV records. The Discussion also says **over 5.6 million full texts**, rather than the Methods' **5,425,084**. No version or processing-stage reconciliation is supplied here.
2. **What are the exact extraction endpoints, denominators and metrics?** Retain the disease source's **728/729**, **>0.999**, **99.9% accuracy**, **99.9% precision**, **99% precision** and **0 hallucination** statements with their locators. The SNV headline **>90%** also differs from the short-system/few-shot workbook values above. The wiki does not recompute or silently repair them.
3. **How should the pathogenicity equation's category tokens be implemented?** The printed $`P/LB`$ and the legend's $`LB`$ are not reconciled. Code execution or a new software audit was outside this ingest.
4. **Which ClinVar snapshot was used?** Table 1 gives **20240914**, while Methods gives **20240917**. The four-star **n=29** stratum and overlap denominator also limit generalization of the concordance result.
5. **How much complete-association error remains after normalization?** Supplementary Data 3-4 contains missing mappings, split records and an opposite pathogenicity label in the ATP2B1 example. The description references a **Supplementary Table 6**, although the supplied SI contains Tables **1-5**. The qualitative retrieval result must not erase these limitations.
6. **Which filtering and runtime criteria transfer to a new corpus?** Supplementary Table 4's quantities do not reduce to one universal efficiency ranking, and Table 5 distinguishes estimated workloads from actual runtime. Hardware and input scope should be preserved when planning a replication.
7. **How faithfully does the converted supplement preserve the original values?** The currently supplied XLSX has the expected sheets, but the replaced earlier container was unavailable for a conversion comparison. Workbook-only formatting highlights and the apparent `CoT4`/prompt-name mismatch in Source Data remain unverified details.
