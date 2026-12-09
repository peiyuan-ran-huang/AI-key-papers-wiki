---
title: "MassNet: billion-scale AI-ready mass spectral corpus empowering scalable deep learning in proteomics"
type: source
tags: [MS, proteomics, corpus, transformer, curriculum-learning, de-novo-sequencing]
created: 2026-11-09
last_updated: 2026-11-09
status: draft
sources: [a2026massnet]
citation_key: a2026massnet
doi: 10.1038/s41592-026-03247-y
year: 2026
category: health-bio
architecture_family: transformer
paradigm: supervised
key_innovation: "A standardized multispecies mass-spectrometry corpus and Parquet-based representation support large-scale proteomics learning, demonstrated with curriculum-trained nonautoregressive peptide sequencing."
lineage: []
task: de-novo-peptide-sequencing
venue: Nature Methods
---
> **Status: `draft` (has not passed the checks).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# MassNet: billion-scale AI-ready mass spectral corpus empowering scalable deep learning in proteomics (2026)

**Source coverage.** The main article was read on physical PDF pages 1–18, except the entire Data availability section on page 17. The entire Reporting Summary on physical pages 19–21 is also excluded under the owner's ruling; neither exclusion supplies scientific evidence here. The six-page supplementary PDF and all 4,357 emitted values across the seven-sheet supplementary workbook were read. The two large source-data workbooks were completely machine-extracted and validated, with all 19 sheets inspected for headers and purpose; most data rows remain semantically unread. All 146 archived figure-source members were structurally validated and their first two records inspected; later records and unresolved field meanings supply no page claim. Machine validation is distinct from complete scientific reading. No large-table or archive result was recalculated or inferred from the selected records.

## TL;DR

MassNet combines a large multispecies mass-spectrometry corpus with MSDT, a standardized representation linking spectra, peptide identifications and acquisition metadata. Its XuanjiNovo demonstration uses a nonautoregressive transformer, CTC-based curriculum learning and iterative refinement for de novo peptide sequencing; the paper also demonstrates retention-time prediction and PSM rescoring. Generalization remains dependent on instruments, annotation pipelines and the types of peptides retained in the corpus. (Main pp. 1–2, 5–11; L16–32, L61–109, L788–852, L1928–2022, L2031–2092.)

## 🎓 For the newcomer

**Intuition.** A tandem mass spectrum records fragments of a peptide. A sequencing model tries to recover the peptide's amino-acid sequence from that pattern. MassNet addresses the preparation burden as well as the prediction task: it puts spectra, search-derived labels and metadata into a consistent representation, then trains a model on those examples. XuanjiNovo first receives some correct answer tokens as context; progressively masking more of that context makes the training task harder. At inference, it starts with masked inputs and refines its own predictions. (Main pp. 2, 5, 10, 15–16; L79–98, L826–852, L1965–1994, L2259–2284, L2337–2407.)

**Prerequisites.** Read [transformer attention](src-transformer-2017.md) for the encoder/decoder vocabulary and [transfer learning](../concepts/transfer-learning.md) for the distinction between training and later fine-tuning. The local glossary below defines MS/MS, PSM, target–decoy FDR, CTC and retention time. Here the architecture label describes the paper's XuanjiNovo demonstration; the corpus and MSDT format are data resources. (Main pp. 5, 14–16; L848–852, L2210–2253, L2259–2331, L2357–2407.)

**Analogy — an analogy, not an identity.** For an epidemiologist, the data-engineering contribution resembles harmonizing heterogeneous study files into a shared schema while retaining measurement and processing provenance. Harmonization makes pooling and modeling easier; it does not erase differences between instruments, label-generation procedures or which observations were retained. This analogy follows the paper's metadata design and its stated generalization limitations. (Main pp. 10–11, 14; L1965–1994, L1975–2004, L2031–2051, L2199–2215.)

**Why it mattered.** The paper presents data scale, consistent representation and model training as connected problems in AI proteomics. Its contribution is a reusable corpus and representation with task demonstrations, rather than evidence that a single sequencing model is uniformly best on every proteomics dataset. The nine-species benchmark and the rescoring example supply concrete limits to the broader promise. (Main pp. 2, 7–11; L61–109, L1390–1395, L1928–1952, L2018–2022, L2031–2092.)

## Background

The authors identify heterogeneous formats, incomplete metadata, variable quality and uneven biological coverage as obstacles to reuse. Conventional workflows often store peak lists separately from sequence identifications and processing information. MassNet instead retains spectrum-level observations linked to target or decoy PSMs, identification confidence and metadata describing the sample, instrument, project and processing workflow. (Main pp. 2, 10; L61–106, L1965–1994.)

MassNet, MSDT and XuanjiNovo have different roles: MassNet is the corpus; MSDT is the standardized DDA representation; XuanjiNovo is the de novo sequencing model used to demonstrate large-scale learning. The article's main DOI, title, first-listed author Jun A and online publication date of 14 October 2026 appear on physical page 1. The article is published in *Nature Methods*, Volume 23, November 2026, pp. 2206–2218. (Main p. 1, L3–30, L58; [PubMed record](https://pubmed.ncbi.nlm.nih.gov/42875595/).)

## Method

**Corpus construction and identification labels.** The workflow gathers DDA LC–MS/MS data and searches them with FragPipe (version 21.1) and Sage (version 0.14.6). Search settings include peptide length 7–50, mass tolerance 20 ppm, trypsin digestion with up to two missed cleavages, variable methionine oxidation and protein N-terminal acetylation, and fixed cysteine carbamidomethylation. FragPipe results are processed with MSBooster, Percolator and Philosopher; Sage retains up to ten candidate peptide matches per spectrum. These are database-search-derived identifications. (Main p. 14, L2191–2208.)

Decoys are retained through per-run filtering, construction, merging and deduplication. Global peptide- and protein-level FDR are estimated separately within each search-engine workflow, using pooled target and decoy entries and target–decoy competition. The Methods explicitly state that FragPipe and Sage results are stored separately and that no cross-engine reconciliation or joint FDR estimation was performed. Consequently, a deduplicated union count should not be read as proof of jointly controlled cross-engine FDR. (Main p. 14, L2210–2248; the final sentence is a reading caution derived from that explicit separation.)

Supplementary Figure 1 limits deduplicated unions across search engines to dataset-level identification statistics and coverage. Downstream training and evaluation use engine-specific or consensus-defined, non-conflicting labels. That clarification must not turn the descriptive union into unrestricted training ground truth; XuanjiNovo's own training subset is specified separately below. (SI Supplementary Fig. 1, physical p. 3, printed p. 2, caption.)

**MSDT and training access.** MSDT is a structured, columnar representation based on Apache Parquet. MSDT-Converter version 1.3 links spectral arrays, identification fields and search-engine-specific attributes; run metadata are consolidated into a companion CSV. The authors separate interoperable storage from training access: Parquet supports storage, management and analysis, whereas the XuanjiNovo training pipeline converts data to LMDB for shuffled random access. The reported size reduction also reflects retention of search-linked spectra and analysis-relevant information, rather than serialization compression alone. (Main pp. 5, 10, 14; L826–844, L1964–1994, L2015–2022, L2199–2215.)

**Training and evaluation sets.** XuanjiNovo is trained on 100 million PSMs randomly sampled from FragPipe-derived identifications; Sage-derived identifications are not included. Training PSMs must pass run-level FDR filtering and have absolute calibrated-to-theoretical precursor-mass difference <0.1 Da. Training and validation are separated at the peptide-sequence level, with no shared peptide sequences between those sets. (Main p. 14, L2242–2253.)

The authors' 15-species benchmark is assembled from 307 DDA LC–MS/MS files acquired on Q Exactive HF, Orbitrap Exploris 480 and Orbitrap Astral platforms. Identification uses FragPipe with 1% FDR and an absolute precursor-mass difference less than 0.1 Da. The test set samples 60,000 PSMs per species except P. furiosus (43,137), A. aegypti (21,953) and Z. mays (12,205), which are included in full. These are PSM counts, not independent biological sample sizes. (Main p. 14, L2217–2240; the unit distinction follows the source's stated PSM sampling unit.)

**XuanjiNovo.** Inputs are spectral peak pairs of mass-to-charge ratio and intensity, together with precursor mass and charge state. A transformer spectrum encoder supplies representations to a nonautoregressive peptide decoder; the decoder predicts token probabilities across positions, uses self-attention and cross-attention, and is trained with CTC loss. With the paper's notation, the CTC objective is

```math
\mathcal{L}_{\mathrm{CTC}}=-\log\sum_{\mathbf{y}\in\Gamma^{-1}(\mathcal{A})}P(\mathbf{y}\mid\mathcal{I}),
```

where $`\Gamma`$ collapses repeated consecutive tokens and blanks, so different alignment paths can yield the same peptide sequence $`\mathcal{A}`$. (Main p. 15, L2259–2331; equation visually checked on the fresh safe page render.)

Curriculum learning operates on a selected CTC alignment path that collapses to the ground-truth peptide. Some path tokens are masked and the remainder are supplied as decoder context. More tokens are masked as training progresses, while the model remains trained against the ground-truth sequence with the CTC objective. At inference, ground truth is unavailable: the first input contains mask tokens, successive predicted paths condition subsequent passes, and the final result enters precise mass control. The mass-constrained step maximizes sequence log probability subject to a precursor-mass tolerance using dynamic programming. CTC confidence is a sum over paths, computed with forward–backward dynamic programming. (Main pp. 15–17, L2298–2313, L2337–2418.)

**Other task demonstrations.** MassNet_4M uses the DDA-BERT architecture for PSM rescoring, with approximately 4.12 million PSMs from 100 human raw files producing 200 MSDT files. Validation uses S. cerevisiae, and training lasts 20 epochs. Retention-time prediction follows DeepLC's architecture: the Sage-derived dataset has 114,455 entries, split into training n = 91,564 and test n = 22,891; the FragPipe-derived dataset has 127,398 entries, split into n = 101,918 and n = 25,480. Both use an 8:2 split and 200 training epochs. (Main p. 17, L2420–2454.)

## Results

**Corpus scale: keep raw spectra, identified PSMs and filtering levels separate.**

| Quantity and source population | Reported value |
|---|---|
| Projects and species | 648 projects; 35 species |
| Input LC–MS/MS runs and spectra | 27,643 runs; 1.54 billion MS/MS spectra; ~30 TB |
| Deduplicated run-level target identifications | 548 million target PSMs; 4.61 million peptide precursors; 2.54 million unique peptides; 133,422 proteins |
| After global FDR filtering and deduplication | 501 million PSMs; 3.89 million peptide precursors; 2.04 million unique peptides; 122,056 proteins |
| Run-level MSDT output files | 25,380 FragPipe-derived plus 27,643 Sage-derived, totaling 53,023 |

Source: Main pp. 2–5, L102–109, L133–154, L788–802, L826–844. These are the authors' reported quantities; no corpus totals were recomputed for this draft. The 1.54 billion input spectra are not the number of identified PSMs or the number used to train XuanjiNovo.

**Storage benchmark.** Seven serialization formats were compared using the same 15 randomly selected raw files from each of Orbitrap, timsTOF and TripleTOF. The authors chose Parquet for its balance of compression and input/output performance, not because it won every individual metric. The resulting run-level MSDT files were approximately 82% smaller than the combined source spectral and search-result files, with the filtering/content-retention qualification described above. Each raw file is an independent analytical unit rather than a biological replicate; Fig. 2 presents mean ± s.d. (Main pp. 4–5, L772–780, L805–844.)

**De novo sequencing on the 15-species benchmark.** The benchmark contains 30.78 million MS/MS spectra in its raw files and yields 9.66 million PSMs before the stated test sampling. The main Results report peptide recall of 0.45 for H. sapiens and 0.68 for M. musculus with XuanjiNovo, versus 0.32 and 0.60 for π-PrimeNovo and 0.26 and 0.52 for InstaNovo+. The human data were acquired on Orbitrap Astral. For S. lycopersicum, XuanjiNovo's reported recall is 0.25, while the other models range from 0.01 to 0.06; for S. cerevisiae its 0.69 is described as comparable to π-PrimeNovo. The comparison uses the paper's named models and benchmark, rather than a universal performance claim. (Main p. 5, L802–830.)

**Scaling.** The paper trains XuanjiNovo on 30 million, 65 million and 100 million PSMs. On the MassNet-derived validation set, reported amino-acid recall rises from 0.75 to 0.78 to approximately 0.82. Reported peptide recall is ∼0.54 for the 30-million model and ∼0.68 for the 100-million model, compared with π-PrimeNovo's ∼0.30. Fig. 5's shaded areas are a ±5% range around plotted values, not confidence intervals; its caption says direct loss comparison with π-PrimeNovo is inapplicable because the loss functions differ. (Main pp. 5–6, 8; L848–852, L928–943, L1760–1764.)

**Generalization and adaptation.** Before fine-tuning, XuanjiNovo-100M has lower peptide recall than existing methods in most species on the nine-species benchmark, with only marginal gains for human and mouse. After fine-tuning with 30 million MassIVE-KB PSMs, XuanjiNovo-130M improves across evaluated species, but the human recall of 0.60 remains below ContraNovo's 0.62. On the separate HCC Orbitrap Fusion data, XuanjiNovo-100M reaches 0.68 without fine-tuning, compared with π-PrimeNovo's 0.38; on ProteomeTools Orbitrap Fusion Lumos data it reaches 0.62 without fine-tuning. These favorable examples coexist with the weaker nine-species result. (Main pp. 7–9, L1390–1395, L1768–1781, L1928–1936.)

**Rescoring and retention time.** For MassNet_4M, validation ACC and AUC surpass 0.88 and 0.95, respectively, after 20 epochs. Nevertheless, the main Results report fewer identified peptides than FragPipe and Sage, and the Discussion reports fewer PSMs as well as peptides. The yeast PSM comparison uses the same three raw files per method (n = 3 analytical units, not biological replicates), with mean ± s.d. (Main pp. 9–10, L1916–1924, L1938–1952, L2018–2022.)

For Sage-derived retention-time prediction, the authors report Pearson r = 0.98, MAE = 2.97 and Δt95% = 16.50. The Fig. 6f axes specify minutes. Δt95% is the 95th percentile of absolute prediction errors, not a confidence interval: approximately 95% of predictions have absolute error no greater than that threshold. (Main p. 9, L1818–1824, L1866, L1918–1924, L1935–1942; axis units and annotation visually checked.)

## Figures

[figure-extract-deferred] Figure crops and a tracked figure manifest are deliberately deferred. The descriptions below are paraphrases of the source's figure captions; any in-figure labels or annotations used elsewhere on this page are identified as such. Annotation-safe full-page renders were inspected as reading evidence, not published as tracked figure captures. No plot coordinates or bar heights were estimated to create additional numeric results.

Collective attribution for the deferred main figures: Source: A et al. (2026), *MassNet: billion-scale AI-ready mass spectral corpus empowering scalable deep learning in proteomics*, Figs. 1–6, DOI 10.1038/s41592-026-03247-y.

- **Fig. 1 — corpus and applications.** Workflow from multispecies DDA runs through FragPipe/Sage searches to the corpus, plus species-level identification statistics and task examples. Caption: main p. 2, L112–126; figure: physical p. 3.
- **Fig. 2 — MSDT construction and format comparison.** Compression ratios and file-reading times across instrument platforms, plus the converter workflow and standardized fields. Caption and figure: main p. 4, L772–780. The caption defines raw files as analytical units and reports mean ± s.d.
- **Fig. 3 — XuanjiNovo training and inference.** CTC path sampling and progressively masked decoder inputs during training, followed by iterative refinement during inference. Caption and figure: main p. 6, L917–924. This description does not infer which parameters are frozen from icons.
- **Fig. 4 — benchmark comparisons.** Recall versus coverage by species, aggregate peptide recall, near-isobaric amino-acid identification and recall by peptide length. Caption and figure: main p. 7, L1378–1386. Its caption states that π-HelixNovo was trained on eight species excluding human.
- **Fig. 5 — data scale.** Validation loss, amino-acid recall and peptide recall for different training-set sizes, plus species-level recall. Caption and figure: main p. 8, L1760–1764. The caption defines the shaded range and excludes direct cross-model loss comparison.
- **Fig. 6 — rescoring and retention time.** Training metrics, yeast peptide overlaps, PSM counts at the stated FDR, and predicted versus observed retention time. Caption and figure: main p. 9, L1916–1924. The retention-time numeric annotation and minute axes quoted in Results are in-figure text, separately supported by the Results paragraph.

Collective attribution for the deferred supplementary figures: Source: A et al. (2026), the supplementary information to *MassNet*, Supplementary Figs. 1–4, DOI 10.1038/s41592-026-03247-y. These descriptions derive from the printed captions; all six supplementary PDF pages were also viewed.

- **Supplementary Fig. 1 — identification statistics.** Species-level statistics after each engine's own filtering, with deduplicated unions restricted to descriptive coverage and separate restrictions for downstream labels. Physical p. 3, printed p. 2, caption.
- **Supplementary Fig. 2 — serialization write time.** Seven formats across Orbitrap, timsTOF and TripleTOF, using 15 raw files per instrument group and mean ± s.d.; the caption identifies analytical rather than biological replicates. Physical p. 4, printed p. 3, caption.
- **Supplementary Fig. 3 — external sequencing benchmarks.** The nine-species, HCC and ProteomeTools comparisons distinguish the base XuanjiNovo-100M from the MassIVE-fine-tuned XuanjiNovo-130M variant. Physical p. 5, printed p. 4, caption. Its peptide-recall wording and the corresponding workbook's precision header remain unresolved below.
- **Supplementary Fig. 4 — human downstream examples.** Human peptide overlaps, PSM counts using the same four raw files per method, and a FragPipe-derived DeepLC retention-time example. The four-file human comparison is distinct from the main figure's three-file yeast example. Physical p. 6, printed p. 5, caption.

## Key innovation

The central data contribution is a spectrum-level representation that joins spectral arrays, search-derived identifications and provenance, rather than leaving peak lists and labels in separate formats. The model demonstration combines CTC-aligned partial-answer conditioning, a progressively harder masking curriculum, iterative sequence refinement and mass-constrained decoding. The corpus/format contribution and the model design should be assessed separately from claims about generalization to instruments or PTM classes that remain limited. (Main pp. 5, 10–11, 14–17; L826–852, L1965–2022, L2031–2092, L2199–2215, L2259–2418.)

## Lineage

**Provisional role-based withholding; `lineage: []` does not mean that the paper makes no derivation claim.** The paper explicitly writes: “XuanjiNovo was developed by extending the π-PrimeNovo framework with a NAT architecture and progressive curriculum learning” (main p. 5, L848–851; superscript reference marker omitted). The Methods also write: “XuanjiNovo used a NAT architecture based on π-PrimeNovo” (main p. 14, L2250–2253; superscript reference marker omitted) and “we use the CTC loss, following its successful application in π-PrimeNovo” (main p. 15, L2259–2264).

This draft's reading treats π-PrimeNovo's adopted architecture/CTC mechanism as a constituent under ADR 0021 and ADR 0024's ordered Q1 test, which precedes an idea-origin reading. Its key is therefore withheld provisionally while the positive extension wording is retained for the later scientific audit. This is a role reading of the paper's own statements, not a judgment based on architecture alone and not a claim that the reference is absent from the vault.

Bibliographic reference: Xiang Zhang et al., *π-PrimeNovo: an accurate and efficient non-autoregressive deep learning model for de novo peptide sequencing*, *Nature Communications* 16, 267 (2025), DOI [10.1038/s41467-024-55021-3](https://doi.org/10.1038/s41467-024-55021-3); candidate key `zhang2025primenovo`. The main paper lists it as ref. 10 (main p. 11, L2060–2062); see the [PubMed record](https://pubmed.ncbi.nlm.nih.gov/39747823/) for the author, publication year and identifier.

## Connections

- [uses transformer mechanisms](src-transformer-2017.md) — XuanjiNovo's spectrum encoder and peptide decoder use self-attention and cross-attention; this is a mechanism connection, not a per-work derivation claim. (Main p. 15, L2277–2331.)
- [relates-to bidirectional encoding](src-bert-2018.md) — the paper's separate PSM-rescoring demonstration uses DDA-BERT, described in Fig. 1's caption as based on the BERT architecture. This does not classify XuanjiNovo as BERT. (Main p. 2, L119–123; p. 17, L2420–2429.)
- [cites as background](src-ai-proteomics-2026.md) — the introduction cites the proteomics Perspective for limits involving heterogeneity, metadata, quality and biological coverage; the reference list identifies it as ref. 23. (Main p. 2, L61–63; p. 12, L2103–2104.)
- [illustrates fine-tuning](../concepts/transfer-learning.md) — the comparison between the base and MassIVE-KB-fine-tuned model is a concrete adaptation example. (Main pp. 7–9, L1390–1395, L1768–1781, L1928–1936.)

## Common confusions

- **MassNet, MSDT and XuanjiNovo are distinct.** A corpus, a representation and a prediction model answer different questions. LMDB is the training-access representation used here, whereas Parquet is the corpus's columnar storage choice. (Main pp. 1, 5, 10; L16–30, L799–844, L1964–1968, L2015–2022.)
- **Raw spectra, PSMs, precursors, peptides and proteins are different counting units.** The reported corpus totals and the training subset must not be interchanged. (Main pp. 2–5, 14; L102–109, L133–154, L788–802, L2242–2253.)
- **De novo inference does not imply label-free training.** The paper describes inference without a reference database, but XuanjiNovo's training labels come from FragPipe identifications. Masked conditioning does not turn this labeled training setup into generic self-supervised pretraining. (Main pp. 10, 14–16; L1995–1998, L2242–2253, L2337–2397.)
- **FDR is tied to a workflow and identification level.** The main Methods control the engines separately; pooled descriptive counts do not establish joint cross-engine FDR control. (Main p. 14, L2210–2248.)
- **High correlation is not a small error bound or a confidence interval.** The retention-time example separately reports r, MAE and a percentile of absolute error. Likewise, Fig. 5's shaded ±5% range is not described as a confidence interval. (Main pp. 8–9, L1760–1764, L1918–1924, L1935–1942.)
- **Performance on newer instruments is not uniform cross-platform superiority.** Preserve the weaker nine-species result and the residual ContraNovo advantage on the fine-tuned human example. (Main pp. 7–9, L1390–1395, L1768–1781, L1928–1936.)

## Glossary terms

- **MS/MS:** tandem mass spectrometry; the spectral input used here to infer peptide sequences. (Main pp. 1, 15; L34–43, L2259–2275.)
- **DDA:** data-dependent acquisition, the acquisition scope of the corpus. (Main pp. 1–2, L18–23, L102–109.)
- **PSM:** peptide-spectrum match, an identification linking a spectrum to a peptide candidate. (Main pp. 1, 14; L43, L2197–2248.)
- **MSDT:** Mass Spectrometry DDA Tensor, the paper's standardized, Parquet-based spectrum/identification representation. (Main pp. 1, 5; L21–24, L826–844.)
- **Target–decoy FDR:** the identification-error-control framework applied separately within the FragPipe and Sage workflows. (Main p. 14, L2210–2248.)
- **NAT:** nonautoregressive transformer; the peptide decoder predicts position-wise token probabilities in parallel. (Main p. 15, L2277–2284, L2311–2331.)
- **CTC:** connectionist temporal classification, which sums probabilities of alignment paths collapsing to a target sequence. (Main pp. 15–17, L2259–2284, L2378–2418.)
- **Curriculum learning:** progressively increasing prediction difficulty by revealing less of a ground-truth-compatible path. (Main p. 16, L2337–2397.)
- **PMC:** precise mass control, the mass-constrained decoding module. (Main pp. 2, 15–16; L90–92, L2298–2313, L2370–2376.)
- **RT:** retention time; the separate prediction demonstration evaluates predicted versus observed chromatographic time. (Main pp. 9, 17; L1918–1924, L2439–2454.)
- **PTM:** post-translational modification; the paper discusses limited representation of modifications beyond its chosen common settings. (Main p. 11, L2052–2077.)

## Quotes

> “we adopt a decoupled design that separates data standardization from training efficiency” — Discussion, main p. 10, L1964–1968.

> “MassNet includes only MS/MS spectra confidently identified by the FragPipe and Sage database search engines” — Discussion, main p. 11, L2034–2036.

> “its performance on such datasets is not consistently optimal” — Results on earlier-generation mass spectrometers, main p. 9, L1928–1933.

## Open Questions

- How would retaining curated unidentified spectra change coverage and downstream learning? The authors identify their omission as a limitation and propose future reanalysis. (Main p. 11, L2031–2051, L2082–2088.)
- How should models be evaluated on PTM-rich workflows? The source uses variable methionine oxidation and N-terminal acetylation plus fixed cysteine carbamidomethylation; it states that phosphorylation, ubiquitination, glycosylation and methylation were neither modeled nor systematically integrated. This constrains borrowing the corpus for PTM-heavy disease questions. (Main pp. 11, 14; L2052–2077, L2202–2205.)
- Resolve source metric labels before reusing workbook numbers. MOESM5 sheets SFigure3A, SFigure3B and SFigure3C have a column-C header `Pep_Precision`, while SI Supplementary Fig. 3 uses peptide recall. MOESM6 Figure4B likewise has the column-C header `Pep_Precision` for a main-caption peptide-recall comparison. Main Fig. 4c uses the in-figure label “Average precision” while its caption describes identification accuracy. These source labels are retained without conversion or reconciliation; the benchmark numbers above are the main Results' explicitly reported recall. The `tr` columns in MOESM5 SFigure4C and MOESM6 Figure6F do not declare units in their headers, and a PDF figure's minute axes do not establish another file's column units. (Inspected ranges: SFigure3A!A1:C9, SFigure3B!A1:C6, SFigure3C!A1:C6, Figure4B!A1:C5, SFigure4C!A1:F5 and Figure6F!A1:F5; main Fig. 4c, physical p. 7, L1053 and L1383–1386.)
- How much of a platform shift comes from instruments, chromatography or the annotation pipeline? The Discussion proposes these explanations for the older benchmark and reports improvement after targeted fine-tuning, rather than isolating their separate causal contributions. (Main p. 10, L1975–2004; the causal-disentanglement question is the wiki's question, not a result reported by the paper.)
- Can broader training and tuned optimization improve the preliminary rescoring example? The authors present this as future potential after acknowledging lower PSM and peptide yields. (Main pp. 10–11, L2018–2030.)
- Revisit the provisional π-PrimeNovo role classification during the later scientific audit, preserving the positive extension and adopted-mechanism quotations above.



