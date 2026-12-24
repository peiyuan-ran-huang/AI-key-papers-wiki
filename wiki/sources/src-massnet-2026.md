---
title: "MassNet: billion-scale AI-ready mass spectral corpus empowering scalable deep learning in proteomics"
type: source
tags: [MS, proteomics, corpus, transformer, curriculum-learning, de-novo-sequencing]
created: 2026-11-09
last_updated: 2026-12-24
status: cross-verified
sources: [a2026massnet]
citation_key: a2026massnet
doi: 10.1038/s41592-026-03247-y
year: 2026
category: health-bio
architecture_family: transformer
paradigm: supervised
key_innovation: "A standardized multispecies mass-spectrometry corpus and Parquet-based representation support large-scale proteomics learning, demonstrated with curriculum-trained nonautoregressive peptide sequencing."
lineage: [bengio2009curriculum, zhang2025piprimenovo]
task: de-novo-peptide-sequencing
venue: Nature Methods
audit_scope: facts-and-teaching
audited_on: 2026-12-21
audited_by: paper-audit-v0.26.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 243a9379 + Claude FIX-0 (line locators), FIX-1 and FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all three chunks CLEAN, report _meta/audit-reports/2026-12-21-0300-src-massnet-2026.md
cross_model_verified_on: 2026-12-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# MassNet: billion-scale AI-ready mass spectral corpus empowering scalable deep learning in proteomics (2026)

**Source coverage.** This page draws on the main article (physical PDF pages 1–18, without the Data availability section on page 17), the six-page supplementary PDF, the seven-sheet supplementary workbook and two source-data workbooks (19 sheets). Two regions of the article are excluded under the owner's ruling and supply no evidence here: the entire Data availability section and the entire Reporting Summary (physical pages 19–21). From the source-data workbooks, only the tables behind main Fig. 4b and Supplementary Fig. 3 and the column headers named under Open Questions are used; their other rows supply no claim on this page. The five archives of figure source data (146 files) supply no claim either.

## TL;DR

MassNet is a large multispecies mass-spectrometry corpus, stored in MSDT, a standardized format that links spectra, peptide identifications and acquisition metadata. The paper's sequencing model, XuanjiNovo, uses a nonautoregressive transformer, CTC-based curriculum learning and iterative refinement for de novo peptide sequencing; the paper also demonstrates retention-time prediction and PSM rescoring. Generalization remains dependent on instruments, annotation pipelines and the types of peptides retained in the corpus. (Main pp. 1–2, 5, 9–11; L16–32, L61–109, L357–421, L881–895, L918–975, L984–1045.)

## 🎓 For the newcomer

**Intuition.** A tandem mass spectrum records fragments of a peptide. A sequencing model tries to recover the peptide's amino-acid sequence from that pattern. MassNet addresses the preparation burden as well as the prediction task: it puts spectra, search-derived labels and metadata into a consistent representation, then trains a model on those examples. XuanjiNovo first receives some correct answer tokens as context; progressively masking more of that context makes the training task harder. At inference, it starts with masked inputs and refines its own predictions. (Main pp. 2, 5, 10, 15–16; L79–94, L357–367, L395–421, L918–942, L1212–1237, L1290–1328.)

**Prerequisites.** Read [transformer attention](src-transformer-2017.md) for the encoder/decoder vocabulary, [self-attention](../concepts/self-attention.md) and [cross-attention](../concepts/cross-attention.md) for the two kinds of attention in the decoder, and [fine-tuning](../concepts/fine-tuning.md) for training a pretrained model further. Here the fine-tuned model keeps the same task, peptide sequencing, and only the data source is new. The local glossary below defines MS/MS, PSM, target–decoy FDR, CTC and retention time. Here the architecture label describes the paper's XuanjiNovo demonstration; the corpus and MSDT format are data resources. (Main pp. 5, 14–16; L357–361, L417–421, L1163–1205, L1212–1283, L1329–1349.)

**Analogy — an analogy, not an identity.** For an epidemiologist, the data-engineering contribution resembles harmonizing heterogeneous study files into a shared schema while retaining measurement and processing provenance. Harmonization makes pooling and modeling easier; it does not erase differences between instruments, label-generation procedures or which observations were retained. This analogy follows the paper's metadata design and its stated generalization limitations. (Main pp. 10–11, 14; L918–942, L932–957, L984–1004, L1152–1168.)

**Why it mattered.** The paper presents data scale, consistent representation and model training as connected problems in AI proteomics. The authors claim that XuanjiNovo “consistently outperforms state-of-the-art de novo sequencing methods across multiple evaluation tasks, establishing a new state of the art in this field”. This page reads the contribution as a reusable corpus and representation with task demonstrations, rather than evidence that a single sequencing model is uniformly best on every proteomics dataset. The nine-species benchmark and the rescoring example supply concrete limits to the broader promise. (Main pp. 2, 7, 9–11; L61–109, L658–663, L881–905, L971–975, L984–1045.)

## Background

The authors identify heterogeneous formats, incomplete metadata, variable quality and uneven biological coverage as obstacles to reuse. In most cases, they say, spectral libraries store peak lists separately from the associated structural and identification information, such as peptide sequences, charge states and modification sites. MassNet instead retains spectrum-level observations linked to target or decoy PSMs, identification confidence and metadata describing the sample, instrument, project and processing workflow. The paper says that each spectrum keeps its complete peak list, and also that instrument-specific annotations and peaks outside predefined valid m/z ranges are removed during data construction. (Main pp. 2, 10; L61–106, L918–942.)

MassNet, MSDT and XuanjiNovo have different roles: MassNet is the corpus; MSDT is the standardized DDA representation; XuanjiNovo is the de novo sequencing model used to demonstrate large-scale learning. The article's main DOI, title, first-listed author Jun A and online publication date of 14 October 2026 appear on physical page 1. The article is published in *Nature Methods*, Volume 23, November 2026, pp. 2206–2218. (Main p. 1, L3–14, L58; [PubMed record](https://pubmed.ncbi.nlm.nih.gov/42875595/).)

## Method

**Corpus construction and identification labels.** The workflow gathers DDA data from liquid chromatography–tandem mass spectrometry (LC–MS/MS) and searches them with FragPipe (version 21.1) and Sage (version 0.14.6). Search settings include peptide length 7–50, mass tolerance 20 ppm, trypsin digestion with up to two missed cleavages, variable methionine oxidation and protein N-terminal acetylation, and fixed cysteine carbamidomethylation. FragPipe results are processed with MSBooster, Percolator and Philosopher; Sage retains up to ten candidate peptide matches per spectrum. These are database-search-derived identifications. (Main p. 14, L1150–1161.)

Decoys are retained through per-run filtering, construction, merging and deduplication. Global peptide- and protein-level FDR are estimated separately within each search-engine workflow, using pooled target and decoy entries and target–decoy competition. Both global thresholds are 1%, and the run-level target PSMs are also reported at 1% FDR. The Methods explicitly state that FragPipe and Sage results are stored separately and that no cross-engine reconciliation or joint FDR estimation was performed. Consequently, a deduplicated union count should not be read as proof of jointly controlled cross-engine FDR. (Main pp. 2, 14; L108–109, L1163–1201; the final sentence is a reading caution derived from that explicit separation.)

Supplementary Figure 1 limits deduplicated unions across search engines to dataset-level identification statistics and coverage. Downstream training and evaluation use engine-specific or consensus-defined, non-conflicting labels. That clarification must not turn the descriptive union into unrestricted training ground truth; XuanjiNovo's own training subset is specified separately below. (SI Supplementary Fig. 1, physical p. 3, printed p. 2, caption.)

**MSDT and training access.** MSDT is a structured, columnar representation based on Apache Parquet. MSDT-Converter version 1.3 links spectral arrays, identification fields and search-engine-specific attributes; run metadata are consolidated into a companion CSV. The authors separate interoperable storage from training access: Parquet supports storage, management and analysis, whereas the XuanjiNovo training pipeline converts data to LMDB for shuffled random access. The reported size reduction does not measure serialization compression alone: the authors attribute it primarily to retaining only the spectra linked to search results and the information required for downstream analyses. (Main pp. 5, 10, 14; L368–370, L395–413, L911–942, L968–975, L1152–1168.)

**Training and evaluation sets.** XuanjiNovo is trained on 100 million PSMs randomly sampled from FragPipe-derived identifications; Sage-derived identifications are not included. Training PSMs must pass run-level FDR filtering and have absolute calibrated-to-theoretical precursor-mass difference <0.1 Da. Training and validation are separated at the peptide-sequence level, with no shared peptide sequences between those sets. (Main p. 14, L1195–1206.)

The authors' 15-species benchmark is assembled from 307 DDA LC–MS/MS files. The Methods name three acquisition platforms for them: Q Exactive HF, Orbitrap Exploris 480 and Orbitrap Astral. Supplementary Table 4, which lists the species one by one, names two more, Orbitrap Fusion Lumos for the 18 A. aegypti files and Orbitrap Eclipse for the 10 S. lycopersicum files. The paper does not reconcile the two. Identification uses FragPipe with 1% FDR and an absolute precursor-mass difference less than 0.1 Da. The test set samples 60,000 PSMs per species except P. furiosus (43,137), A. aegypti (21,953) and Z. mays (12,205), which, according to the Methods, were included in full. These are PSM counts, not independent biological sample sizes. (Main p. 14, L1170–1193; Supplementary_Table_4!B3:D17; the unit distinction follows the source's stated PSM sampling unit.)

**XuanjiNovo.** Inputs are spectral peak pairs of mass-to-charge ratio and intensity, together with precursor mass and charge state. A transformer spectrum encoder supplies representations to a nonautoregressive peptide decoder; the decoder predicts token probabilities across positions, uses self-attention and cross-attention, and is trained with CTC loss. With the paper's notation, the CTC objective is

```math
\mathcal{L}_{\mathrm{CTC}}=-\log\sum_{\mathbf{y}\in\Gamma^{-1}(\mathcal{A})}P(\mathbf{y}\mid\mathcal{I}),
```

where $`\Gamma`$ collapses repeated consecutive tokens and blanks, so different alignment paths can yield the same peptide sequence $`\mathcal{A}`$. (Main p. 15, L1212–1237, L1257–1283.)

The curriculum answers a training problem: in the authors' experiments, up to 80% of NAT training runs failed to converge on large-scale, heterogeneous proteomics datasets. Curriculum learning operates on a selected CTC alignment path that collapses to the ground-truth peptide. Some path tokens are masked and the remainder are supplied as decoder context. More tokens are masked as training progresses, while the model remains trained against the ground-truth sequence with the CTC objective. At inference, ground truth is unavailable: the first input consists entirely of mask tokens, successive predicted paths condition subsequent passes, and the final result enters precise mass control. The mass-constrained step maximizes sequence log probability subject to a precursor-mass tolerance using dynamic programming. CTC confidence is a sum over paths, computed with forward–backward dynamic programming. (Main pp. 15–17, L1251–1266, L1273–1275, L1290–1359, L1365–1370.)

**Other task demonstrations.** MassNet_4M uses the DDA-BERT architecture for PSM rescoring, with approximately 4.12 million PSMs from 100 human raw files producing 200 MSDT files. Validation uses S. cerevisiae, and training lasts 20 epochs. The rescoring comparison then uses two independent datasets, yeast (PXD021559) and human (PXD041625). Retention-time prediction follows DeepLC's architecture on a human dataset (PXD010154) that is included in MassNet. Its Sage-derived files give 114,455 entries, randomly split 8:2 into training n = 91,564 and test n = 22,891, and the number of training epochs is increased to 200. A second set of 127,398 entries comes from files produced by FragPipe and is split 8:2 into n = 101,918 and n = 25,480; no epoch count is given for it in that paragraph. Because the Sage-derived test entries are a random part of the same dataset as the training entries, they do not test the model on a new dataset (this page's reading). (Main p. 17, L1372–1406.)

## Results

**Corpus scale: keep raw spectra, identified PSMs and filtering levels separate.**

| Quantity and source population | Reported value |
|---|---|
| Projects and species | 648 projects; 35 species |
| Input LC–MS/MS runs and spectra | 27,643 runs; 1.54 billion MS/MS spectra; ~30 TB |
| Deduplicated run-level target identifications (1% FDR) | 548 million target PSMs; 4.61 million peptide precursors; 2.54 million unique peptides; 133,422 proteins |
| After global 1% FDR filtering and deduplication | 501 million PSMs; 3.89 million peptide precursors; 2.04 million unique peptides; 122,056 proteins |
| Run-level MSDT output files | 25,380 FragPipe-derived plus 27,643 Sage-derived, totaling 53,023 |

Source: Main pp. 2, 3, 5 and 14, L102–109, L133–154, L357–369, L395–400, L1186–1199. These are the authors' reported quantities. H. sapiens and M. musculus contribute the largest numbers of identifications. The 1.54 billion input spectra are not the number of identified PSMs or the number used to train XuanjiNovo.

**Storage benchmark.** Seven serialization formats were compared using the same 15 randomly selected raw files from each of Orbitrap, timsTOF and TripleTOF. The authors chose Parquet for its balance of compression and input/output performance, not because it won every individual metric. On average, the run-level MSDT files were approximately 82% smaller than the combined source spectral and search-result files, primarily because only spectra linked to search results and information required for downstream analyses were retained. Each raw file is an independent analytical unit rather than a biological replicate; Fig. 2 presents mean ± s.d. (Main pp. 4–5, L341–349, L373–394, L407–411.)

**De novo sequencing on the 15-species benchmark.** The benchmark contains 30.78 million MS/MS spectra in its raw files and yields 9.66 million PSMs before the stated test sampling. The authors report that XuanjiNovo (version 1.1) outperformed π-HelixNovo (version 1.1), Casanovo V2 (version 5.0.0), InstaNovo+ (version 1.1.0), ContraNovo and π-PrimeNovo “across all species and at varying spectrum coverage depths”. Peptide recall is 0.45 for H. sapiens and 0.68 for M. musculus with XuanjiNovo, versus 0.32 and 0.60 for π-PrimeNovo and 0.26 and 0.52 for InstaNovo+. The human data were acquired on Orbitrap Astral, and the abstract's “38.35–143.57% improvement over state-of-the-art methods” refers to human Astral data. For S. cerevisiae, XuanjiNovo's 0.69 is described as comparable to π-PrimeNovo; the source data behind Fig. 4b give 0.691 and 0.692. For S. lycopersicum, XuanjiNovo's reported recall is 0.25, while the text gives the other models a range from 0.01 (π-HelixNovo) to 0.06 (ContraNovo); the source data give 0.001 for π-HelixNovo, 0.004 for InstaNovo+ (labelled InstaNovo in the sheet) and 0.011 for CasaNovo V2. The comparison uses the paper's named models and benchmark, rather than a universal performance claim. (Main pp. 1 and 5, L27–29, L370–399; MOESM6 Figure4B!A1:C91.)

**Scaling.** The paper trains XuanjiNovo on 30 million, 65 million and 100 million PSMs. On the MassNet-derived validation set, reported amino-acid recall rises from 0.75 to 0.78 to approximately 0.82. Reported peptide recall is ∼0.54 for the 30-million model and ∼0.68 for the 100-million model, compared with π-PrimeNovo's ∼0.30. Fig. 5's shaded areas are a ±5% range around plotted values, not confidence intervals; its caption says direct loss comparison with π-PrimeNovo is inapplicable because the loss functions differ. (Main pp. 5–6, 8; L415–421, L495–510, L768–772.)

**Generalization and adaptation.** On the nine-species benchmark, the authors report that XuanjiNovo-100M, before fine-tuning, has lower peptide recall than existing methods in most species, “with only marginal gains in human and mouse”. In the source data behind Supplementary Fig. 3a, those gains are over some of the compared models only. In human the base model has 0.589, against 0.622 for ContraNovo and 0.574 for π-PrimeNovo; in mouse it has 0.502, against 0.566 and 0.567. After fine-tuning with 30 million MassIVE-KB PSMs, XuanjiNovo-130M improves across all evaluated species. In the same source data it is then the highest of all models only in mouse (0.682; the text says approximately 0.67). In human its 0.60 remains below ContraNovo's 0.62, and in the other seven species π-PrimeNovo remains higher. On the separate hepatocellular carcinoma (HCC) dataset, human tissue samples acquired on an Orbitrap Fusion, XuanjiNovo-100M reaches 0.68 without fine-tuning, compared with π-PrimeNovo's 0.38. On the ProteomeTools dataset, which includes synthetically generated peptides and was acquired on an Orbitrap Fusion Lumos, the text gives it 0.62 without fine-tuning, with margins of 3.24% to 31.86% over existing models. The source data give 0.605, and 0.586 for the next best model, π-PrimeNovo; the stated smallest margin fits these values, not 0.62. The sheet has no row for π-HelixNovo, which Supplementary Fig. 3c also plots, so it does not show whether the stated range covers that model. These favorable examples coexist with the weaker nine-species result. (Main pp. 7–9, L658–663, L776–789, L881–887; MOESM5 SFigure3A!A1:C64, SFigure3B!A1:C6 and SFigure3C!A1:C6.)

**Rescoring and retention time.** For MassNet_4M, validation accuracy (ACC) and area under the receiver operating characteristic curve (AUC) surpass 0.88 and 0.95, respectively, after 20 epochs. Nevertheless, the main Results report fewer identified peptides than FragPipe and Sage, and the Discussion reports fewer PSMs as well as peptides. The yeast PSM comparison uses the same three raw files per method (n = 3 analytical units, not biological replicates), with mean ± s.d. (Main pp. 9–10, L869–877, L893–905, L971–975.)

For Sage-derived retention-time prediction, the authors report Pearson r = 0.98, mean absolute error (MAE) = 2.97 and Δt95% = 16.50. The Results paragraph prints no unit; the Fig. 6f axes are in minutes. Δt95% is the 95th percentile of absolute prediction errors, not a confidence interval: approximately 95% of predictions have absolute error no greater than that threshold. (Main p. 9, L820, L826, L857, L871–877, L888–895.)

## Figures

[figure-extract-deferred] Figure crops and a tracked figure manifest are deferred. The descriptions below are paraphrases of the source's figure captions; any in-figure labels or annotations used elsewhere on this page are identified as such. No plot coordinates or bar heights were estimated to create additional numeric results.

Collective attribution for the deferred main figures: Source: A et al. (2026), *MassNet: billion-scale AI-ready mass spectral corpus empowering scalable deep learning in proteomics*, Figs. 1–6, DOI 10.1038/s41592-026-03247-y.

- **Fig. 1 — corpus and applications.** Workflow from multispecies DDA runs through FragPipe/Sage searches to the corpus, plus species-level identification statistics and task examples. Caption: main p. 2, L112–126; figure: physical p. 3.
- **Fig. 2 — MSDT construction and format comparison.** Compression ratios and file-reading times across instrument platforms, plus the converter workflow and standardized fields. Caption and figure: main p. 4, L341–349. The caption defines raw files as analytical units and reports mean ± s.d.
- **Fig. 3 — XuanjiNovo training and inference.** CTC path sampling and progressively masked decoder inputs during training, followed by iterative refinement during inference. Caption and figure: main p. 6, L484–491.
- **Fig. 4 — benchmark comparisons.** Recall versus coverage by species, aggregate peptide recall, near-isobaric amino-acid identification and recall by peptide length. Caption and figure: main p. 7, L646–655. Its caption states that π-HelixNovo was trained on eight species excluding human.
- **Fig. 5 — data scale.** Validation loss, amino-acid recall and peptide recall for different training-set sizes, plus species-level recall. Caption and figure: main p. 8, L768–772. The caption defines the shaded range and says that a direct comparison of loss values with π-PrimeNovo is not applicable.
- **Fig. 6 — rescoring and retention time.** Training metrics, yeast peptide overlaps, PSM counts at the stated FDR, and predicted versus observed retention time. Caption and figure: main p. 9, L869–877. The retention-time values quoted in Results are also given in the Results paragraph; the unit, minutes, is printed only on the figure's axes.

Collective attribution for the deferred supplementary figures: Source: A et al. (2026), the supplementary information to *MassNet*, Supplementary Figs. 1–4, DOI 10.1038/s41592-026-03247-y. These descriptions derive from the printed captions.

- **Supplementary Fig. 1 — identification statistics.** Species-level statistics after each engine's own 1% global FDR filtering, with deduplicated unions restricted to descriptive coverage and separate restrictions for downstream labels. Physical p. 3, printed p. 2, caption.
- **Supplementary Fig. 2 — serialization write time.** Seven formats across Orbitrap, timsTOF and TripleTOF, using 15 raw files per instrument group and mean ± s.d.; the caption identifies analytical rather than biological replicates. Physical p. 4, printed p. 3, caption.
- **Supplementary Fig. 3 — external sequencing benchmarks.** The nine-species panel compares seven models and separates the base XuanjiNovo-100M from the MassIVE-fine-tuned XuanjiNovo-130M. The HCC and ProteomeTools panels show one XuanjiNovo model, which the Results identify as XuanjiNovo-100M without fine-tuning. Physical p. 5, printed p. 4, caption. The caption says peptide recall where the corresponding workbook's column header says precision (see Open Questions).
- **Supplementary Fig. 4 — human downstream examples.** Human peptide overlaps, PSM counts using the same four raw files per method, and a FragPipe-derived DeepLC retention-time example. The four-file human comparison is distinct from the main figure's three-file yeast example. Physical p. 6, printed p. 5, caption.

## Key innovation

The central data contribution is a spectrum-level representation that joins spectral arrays, search-derived identifications and provenance, rather than leaving peak lists and labels in separate formats. The model demonstration combines CTC-aligned partial-answer conditioning, a progressively harder masking curriculum, iterative sequence refinement and mass-constrained decoding. The corpus/format contribution and the model design should be assessed separately from claims about generalization to instruments or PTM classes that remain limited. (Main pp. 5, 10–11, 14–17; L357–367, L395–421, L918–975, L984–1045, L1152–1168, L1212–1370.)

## Lineage

**Grew out of**

- Bengio, 2009, Curriculum learning (`bengio2009curriculum`; method; no page here). For: XuanjiNovo. Kept: training that starts with an easy form of the task and raises the difficulty step by step. Changed: difficulty is set by how much of the correct peptide is revealed along a chosen CTC path, and follows the model's progress. “Here we introduce a curriculum learning paradigm \[32\] to address training challenges on complex or imbalanced datasets.” (PDF p. 10)
- Zhang, 2025, pi-PrimeNovo: a non-autoregressive deep learning model for de novo peptide sequencing (`zhang2025piprimenovo`; method; no page here). For: XuanjiNovo. Kept: a transformer encoder for the spectrum and a decoder that predicts the whole peptide at once, trained with the CTC loss. Changed: training in stages of growing difficulty with partly revealed answers, and repeated refinement of the predicted peptide. “XuanjiNovo was developed by extending the π-PrimeNovo \[10\] framework with a NAT architecture and progressive curriculum learning.” (PDF p. 5)

**Undecided**

- Apache Parquet file format, no author or year given (named in this paper of 2026). For: The paper says that its new data format MSDT is a structured, columnar representation based on Apache Parquet, with fields laid out for mass spectra. Against: The paper chose Parquet as the storage format after comparing seven existing formats, and names no change to Parquet itself.

**Line of research**

- Large data corpora of text and images as the model for MassNet: WordNet (Miller 1995), OpenWebText (Gokaslan 2019) and ImageNet (Deng 2009), named together.

**Source not named**

- Lightning Memory-Mapped Database (LMDB), named in the abstract as the optional form for fast loading: no reference.
- Sequence-level self-refinement and precise mass control, two modules of XuanjiNovo: the introduction names them without a source.

## Connections

- [src-bert-2018](src-bert-2018.md) (uses) BERT: To test the corpus, the authors train a model that scores matches between spectra and peptides anew. It has the design of DDA-BERT, which the paper describes as based on the BERT architecture.
- [src-ai-proteomics-2026](src-ai-proteomics-2026.md) (cites) AI proteomics: MassNet cites this perspective for what holds back AI in proteomics: mixed formats, incomplete descriptions of the data and uneven quality. MassNet is meant to fill the lack of a large collection that is ready for AI.
- [src-transformer-2017](src-transformer-2017.md) (related) Transformer: XuanjiNovo, the model developed on the MassNet corpus, is a transformer, the kind of attention-based network that the Transformer paper proposed. It predicts all positions of its output at once, while the original writes one symbol after another.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: The authors further trained XuanjiNovo on matches between peptides and spectra from MassIVE-KB. The resulting model performed better than the base model across the species tested.

## Common confusions

- **MassNet, MSDT and XuanjiNovo are distinct.** A corpus, a representation and a prediction model answer different questions. LMDB is the training-access representation used here, whereas Parquet is the corpus's columnar storage choice. MassNet_4M, despite its name, is also a model: the rescoring network trained on a subset of MassNet. (Main pp. 1, 5, 9, 10; L16–30, L368–370, L373–413, L893–895, L911–921, L968–975.)
- **“AI-ready” here versus AI-readiness elsewhere in the vault.** The paper uses “AI-ready” for its corpus and its data format: “standardized, model-ready representations of individual spectra”, linked to identifications and metadata, that modern deep-learning frameworks can use. The Comment on [four questions for AI-ready biological data](src-ai-ready-biological-data-2026.md) uses the term in a different sense: there, AI-readiness lies in the alignment of data, models and a scientific record that keeps changing, not in a dataset alone. These are two author groups' usages, not a factual conflict. (Main pp. 1, 10; L16–24, L918–932, L942–947.)
- **Raw spectra, PSMs, precursors, peptides and proteins are different counting units.** The reported corpus totals and the training subset must not be interchanged. (Main pp. 2, 3, 5, 14; L102–109, L133–154, L357–369, L1195–1206.)
- **De novo inference does not imply label-free training.** The paper describes inference without a reference database, but XuanjiNovo's training labels come from FragPipe identifications. Masked conditioning does not turn this labeled training setup into generic [self-supervised pretraining](../concepts/self-supervised-learning.md). (Main pp. 10, 14–16; L948–950, L1195–1206, L1212–1237, L1290–1349.)
- **A nonautoregressive decoder is not a masked, left-to-right decoder.** An autoregressive decoder, such as the one in the [Transformer](src-transformer-2017.md), produces one token at a time, and its [self-attention](../concepts/self-attention.md) is masked so that a position cannot see later ones. XuanjiNovo's decoder predicts all positions simultaneously, and its self-attention is bidirectional. Its `[mask]` tokens are something else again: they hide answer tokens in the decoder's input during training, not later positions from attention. (Main pp. 15–16, L1264–1283, L1290–1301.)
- **FDR is tied to a workflow and identification level.** The main Methods control the engines separately; pooled descriptive counts do not establish joint cross-engine FDR control. (Main p. 14, L1163–1201.)
- **High correlation is not a small error bound or a confidence interval.** The retention-time example separately reports r, MAE and a percentile of absolute error. Likewise, Fig. 5's shaded ±5% range is not described as a confidence interval. (Main pp. 8–9, L768–772, L871–877, L888–895.)
- **Performance on newer instruments is not uniform cross-platform superiority.** On the nine-species benchmark the base model is weaker than existing methods in most species. The fine-tuned model is the highest of all models only in mouse: ContraNovo remains higher in human, and π-PrimeNovo in the other seven species. (Main pp. 7–9, L658–663, L776–789, L881–887; MOESM5 SFigure3A!A1:C64.)

## Glossary terms

- **AI-ready:** the paper's term for data in a standardized form that models can use directly; see Common confusions for a different use of the term. (Main pp. 1, 10; L16–24, L918–932.)
- **MS/MS:** tandem mass spectrometry; the spectral input used here to infer peptide sequences. (Main pp. 1, 15; L34–43, L1212–1228.)
- **DDA:** data-dependent acquisition, a major MS acquisition strategy that generates tandem mass spectra for peptide identification; the acquisition scope of the corpus. (Main pp. 1–2, L18–23, L36–38, L102–109.)
- **Precursor:** the peptide ion before fragmentation; its mass and charge state are inputs to the model. (Main p. 15, L1219–1222.)
- **PSM:** peptide-spectrum match, an identification linking a spectrum to a peptide candidate. (Main pp. 1, 14; L43, L1159–1201.)
- **MSDT:** Mass Spectrometry DDA Tensor, the paper's standardized, Parquet-based spectrum/identification representation. (Main pp. 1, 5; L21–24, L395–413.)
- **LMDB:** Lightning Memory-Mapped Database, the key-value store that gives XuanjiNovo's training fast random access to individual samples. (Main pp. 1, 5, 10; L22–25, L368–370, L911–921.)
- **Amino-acid recall and peptide recall:** recall counted over single amino acids and over whole peptides (this page's gloss). They are not interchangeable: on the same validation set the 100-million model has approximately 0.82 and ∼0.68. (Main p. 6, L495–510.)
- **Target–decoy FDR:** the false discovery rate (FDR) is the expected share of false matches among those accepted (this page's gloss). To estimate it, the search also includes decoys, made here by reversing protein sequences (FragPipe) or peptides (Sage), and targets compete with decoys. The estimation is run separately within the FragPipe and Sage workflows. (Main pp. 2, 14; L109, L1163–1201.)
- **NAT:** nonautoregressive transformer; the peptide decoder predicts position-wise token probabilities in parallel. (Main p. 15, L1231–1236, L1264–1283.)
- **CTC:** connectionist temporal classification, which sums probabilities of alignment paths collapsing to a target sequence. (Main pp. 15–17, L1212–1237, L1330–1370.)
- **Curriculum learning:** progressively increasing prediction difficulty by revealing less of a ground-truth-compatible path. (Main p. 16, L1290–1349.)
- **PMC:** precise mass control, the mass-constrained decoding module. (Main pp. 2, 15–16; L90–92, L1251–1266, L1322–1325.)
- **RT:** retention time, the time a peptide takes to come off the chromatography column (this page's gloss); the separate prediction demonstration evaluates predicted versus observed chromatographic time. (Main pp. 9, 17; L871–877, L1391–1406.)
- **PTM:** post-translational modification; the paper discusses limited representation of modifications beyond its chosen common settings. (Main p. 11, L1005–1030.)

## Quotes

> “we adopt a decoupled design that separates data standardization from training efficiency” — Discussion, main p. 10, L917–918.

> “MassNet includes only MS/MS spectra confidently identified by the FragPipe and Sage database search engines” — Discussion, main p. 11, L987–989.

> “its performance on such datasets is not consistently optimal” — Results on earlier-generation mass spectrometers, main p. 9, L883–885.

## Open Questions

- How would retaining curated unidentified spectra change coverage and downstream learning? The authors identify their omission as a limitation and propose future reanalysis. (Main p. 11, L984–1004, L1038–1041.)
- How much do the search engines themselves shape the corpus? The authors name this as a second limitation of the design. Discrepancies between search engines, from differences in scoring algorithms, threshold settings and database versions, may lead to inconsistent spectrum retention and potentially introduce systematic bias. Such bias can result in overfitting to specific peptide features or fragmentation patterns and affect performance under more diverse or real-world experimental conditions. The authors suggest that results from additional search engines could reduce algorithm-specific biases. (Main p. 11, L993–1004, L1038–1041.)
- How should models be evaluated on PTM-rich workflows? The source uses variable methionine oxidation and N-terminal acetylation plus fixed cysteine carbamidomethylation; it states that phosphorylation, ubiquitination, glycosylation and methylation were neither modeled nor systematically integrated. This constrains borrowing the corpus for PTM-heavy disease questions. (Main pp. 11, 14; L1005–1030, L1155–1158.)
- Resolve source metric labels before reusing workbook numbers. MOESM5 sheets SFigure3A, SFigure3B and SFigure3C have a column-C header `Pep_Precision`, while SI Supplementary Fig. 3 uses peptide recall. MOESM6 Figure4B likewise has the column-C header `Pep_Precision` for a main-caption peptide-recall comparison. Main Fig. 4c uses the in-figure label “Average precision” while its caption describes identification accuracy. These source labels are retained without conversion or reconciliation. Where Results above gives a source-data value, this page reads the column as the plotted peptide recall, because values in it match recalls printed in the text (for HCC, 0.676 and 0.382 against 0.68 and 0.38). The `tr` columns in MOESM5 SFigure4C and MOESM6 Figure6F do not declare units in their headers, and a PDF figure's minute axes do not establish another file's column units. (Ranges: SFigure3A!A1:C64, SFigure3B!A1:C6, SFigure3C!A1:C6, Figure4B!A1:C91, SFigure4C!A1:F5 and Figure6F!A1:F5; main Fig. 4c, physical p. 7, L573 and L651–655.)
- How much of a platform shift comes from instruments, chromatography or the annotation pipeline? The Discussion proposes these explanations for the older benchmark and reports improvement after targeted fine-tuning, rather than isolating their separate causal contributions. (Main p. 10, L932–957; the causal-disentanglement question is the wiki's question, not a result reported by the paper.)
- What would other acquisition modes add? MassNet integrates DDA data. The authors say that data from complementary modes, such as data-independent acquisition and targeted proteomics, should be included in the future. (Main pp. 2, 11; L102–104, L1043–1045.)
- Can broader training and tuned optimization improve the preliminary rescoring example? The authors present this as future potential after acknowledging lower PSM and peptide yields. (Main pp. 10–11, L971–975, L981–983.)
