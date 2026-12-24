---
title: "Language model-guided anticipation and discovery of mammalian metabolites"
type: source
tags: [RNN, LSTM, SMILES, metabolomics, chemical-language-models, metabolite-discovery, health-bio, generative]
created: 2026-11-09
last_updated: 2026-12-24
status: cross-verified
sources: [qiang2026metabolites]
citation_key: qiang2026metabolites
doi: "10.1038/s41586-025-09969-x"
year: 2026
category: health-bio
architecture_family: rnn-lstm
paradigm: generative
task: metabolite-structure-generation-and-annotation
venue: "Nature 651, 211–220 (2026)"
key_innovation: "DeepMet learns a distribution over metabolite-like structures and uses aggregate structure sampling frequencies, optionally combined with mass spectrometry and other analytical evidence, to prioritize previously unrecognized mammalian metabolites for experimental follow-up."
lineage: [hoffmann2022cosmic]
audit_scope: facts-and-teaching
audited_on: 2026-12-20
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 3a7de92f + Claude FIX-1, FIX-2, FIX-3, FIX-4, FIX-5 and FIX-6): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all six chunks CLEAN, report _meta/audit-reports/2026-12-20-1906-src-metabolite-anticipation-2026.md
cross_model_verified_on: 2026-12-20
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Language model-guided anticipation and discovery of mammalian metabolites (2026)

## TL;DR

DeepMet is a chemical language model that generates plausible metabolite structures from patterns learned in known human metabolites. Its central trick is to count how often each chemical structure is generated across alternative SMILES representations, then use that frequency to prioritize structures for synthesis or to rank candidates matching an experimental mass. Combining these candidates with tandem mass spectrometry (MS/MS), and subsequently other analytical evidence, supports a discovery workflow; a generated structure or a computational annotation still requires experimental corroboration.

## 🎓 For the newcomer

**Intuition.** An untargeted metabolomics experiment can detect a chemical signal without revealing which molecule produced it. DeepMet proposes chemically explicit answers, including structures absent from the existing metabolite database. It first learns to produce molecular strings, then learns the kinds of structures found in human metabolism. A frequently generated structure is a promising hypothesis; MS/MS and retention time help distinguish candidates, and a reference chemical standard tests the hypothesis.

**Prerequisites.** In DeepMet, autoregressive [language modeling](../concepts/language-model.md) predicts the next symbol in a sequence. SMILES represents a molecular structure as text. [Fine-tuning](../concepts/fine-tuning.md) adapts pretrained weights: here the model is pretrained on drug-like molecules before adaptation to metabolites. Tandem mass spectrometry measures fragments that help distinguish molecules with the same mass. These are conceptual connections, not claims that the linked pages establish this paper's results.

**Analogy — an analogy, not an identity.** In epidemiological research, an observed association may motivate a biological hypothesis that must be checked with a different source of evidence. Here, generation frequency helps prioritize molecular hypotheses; the observed mass and fragmentation pattern supply additional evidence; and comparison with a synthesized standard provides a further check. The analogy concerns the separation of hypothesis generation from corroboration. DeepMet's frequency score is not a causal effect. Across score bins it tracked the share of correct assignments, but the authors warn that it should not be read as the probability that any single annotation is correct.

**Why it mattered.** The paper extends chemical language modeling from producing plausible molecules to experimentally investigating gaps in mammalian metabolite maps. Its contribution is the connection between a learned structural distribution, computational prioritization, and chemical validation, rather than a new transformer architecture or an autonomous replacement for analytical chemistry.

## Background

Mass spectrometry routinely detects many small-molecule signals whose chemical identities are unknown. Existing metabolite databases are incomplete, and a database's absence of a structure does not establish that the molecule has never been reported. The paper distinguishes the structures of experimentally detected human metabolites from HMDB entries marked expected or predicted, and excludes the latter from language-model training.

Qiang, Wang and colleagues introduce DeepMet to generate metabolite-like structures and explore two complementary workflows: generate plausible structures first and look for them experimentally, or start with an unidentified mass-spectrometry peak and rank candidate structures. Hantao Qiang and Fei Wang are equal contributors; David S. Wishart, Joshua D. Rabinowitz and Michael A. Skinnider jointly supervised the work (main PDF, p. 1). Publication online was 14 January 2026; the printed issue is dated 5 March 2026.

**Evidence base of this page.** The claims here rest on physical pages 1–36 of the main PDF (article, Methods, references and Extended Data), the Supplementary Information PDF, the supplied standalone note PDF and the supplied workbooks. Nothing here relies on main-PDF pages after p. 36, on the Reporting Summary or Peer Review files, on the contents of the two reference MS/MS spectral-library files, or on a reanalysis of the underlying spectra. The note PDF begins with General information, Chemical synthesis and NMR spectra and does not itself display a Supplementary Note 1 title; statements about it describe the supplied PDF, whose equivalence to a publisher original is not established.

## Method

**Training set and representation.** HMDB version 4.0 contained 114,222 entries in the downloaded XML: 95,202 expected and 9,929 predicted entries were excluded. Of 8,970 detected or quantified entries, 6,791 were lipids. Removing the ClassyFire superclass “Lipids and lipid-like molecules” yielded the reported collection of 2,046 experimentally detected small-molecule metabolites. The paper then describes removing stereochemistry, salts and solvents; retaining the heaviest qualifying fragment; neutralizing charges; deduplicating structures; restricting atoms to Br, C, Cl, F, H, I, N, O, P or S; and removing strings with tokens occurring in 10 or fewer structures. The collection size should not be silently relabelled as a post-every-preprocessing count. Metabolites were divided into ten folds with 10% withheld at a time, and each training structure was augmented with 30 non-canonical SMILES representations (Methods, pp. 11–12).

**Chemical language model.** The core generator is a three-layer LSTM with a 1,024-dimensional hidden layer, 128-dimensional embedding and linear decoder. It predicts the next SMILES token autoregressively, minimizing cross-entropy with Adam, batch size 64 and learning rate 0.001. Ten percent of training molecules were reserved for validation, with early-stopping patience of 50,000 minibatches. It was first pretrained to convergence on ChEMBL version 28, using one non-canonical enumeration round, then fine-tuned on HMDB without freezing layers. This supports `architecture_family: rnn-lstm` and `paradigm: generative`; the downstream random forests, spectral models and retention-time GNN do not make the headline generator a transformer (Methods, p. 11).

**From strings to structures.** Different SMILES can represent the same molecule and receive different likelihoods. DeepMet therefore aggregates generated strings by canonical chemical structure. The authors sampled 100 million SMILES from each of ten fold-specific models, for 1 billion total. Invalid outputs were discarded; training-set structures were excluded from each model's output before frequencies were averaged across models. An initial 500,000-string sample from one split was used for the initial chemical-space analysis; that is a different sampling experiment (Methods, pp. 11–12).

For a candidate molecule $`m`$, matching the query mass or mass/adduct combination, the reported score is

```math
C_{\mathrm{DeepMet}}(m)=\frac{\mathrm{Frequency}(m)}{\sum_{i\in\mathrm{Candidates}}\mathrm{Frequency}(i)}.
```

For the accurate-mass benchmark, candidates were filtered within ±10 ppm, then ranked by frequency. The denominator contains generated candidates for that query. It does not contain structures the model never generated, and does not by itself incorporate the analytical evidence needed to distinguish isomers. Binned into ten equal-width score bins, these confidence scores tracked the proportion of correct assignments: the authors report that they "correlated well with the likelihood that any given structure assignment was correct" (p. 5; Fig. 3h and Extended Data Fig. 3k) and call the prioritizations "well-calibrated" (Discussion, p. 9). The Methods nonetheless explicitly warn that this score should not be interpreted as a probability that any given annotation is correct, because it ignores analytical data that could distinguish isomers and cannot cover structures the model never generated (Methods, pp. 13–14; equation on p. 14).

**Adding MS/MS.** CFM-ID predicts fragmentation spectra for generated structures. To limit computation, prediction was restricted to 2.4 million structures generated at least five times. CFM-ID was trained with known structures and their spectra withheld in correspondence with the DeepMet folds; an additional model trained on the full Agilent library covered structures lacking reference spectra in that library. Predicted spectra at multiple collision energies were merged. The combined score is

```math
S_{\mathrm{comb}}(m)=C_{\mathrm{DeepMet}}(m)\times\mathrm{CosineSimilarity}(m),
```

where cosine similarity compares experimental and predicted MS/MS spectra. Baselines included frequency alone, spectral similarity alone, AddCarbon, and searching within the training set. The latter is a similarity baseline with top-k exact recovery 0% by construction for withheld structures; it is not a candidate generator capable of exact novel recovery. Secondary analyses used HMDB reference spectra, FraGNNet and NEIMS. The alternative models were evaluated with five folds; FraGNNet and NEIMS were modified to condition on adduct and collision energy, and NEIMS was modified for 0.01 m/z resolution (Methods, pp. 13–15).

**Benchmarks and scope.** Top-k exact-structure accuracy was evaluated for k between 1 and 30, alongside structural similarity. RDKit-fingerprint Tanimoto thresholds of 0.675 and 0.40 were used for “close match” and “meaningfully similar” matches, respectively; these are less stringent outcomes than exact structure recovery. A separate database-version evaluation used 313 experimentally detected metabolites newly added to HMDB 5.0 after training-set finalization. Its filtering retained lipids but removed several thousand largely synthetic/exogenous text-mined structures (Methods, pp. 11, 13–14).

**Meta-learning in the mouse dataset.** A random forest combined eight inputs: DeepMet confidence, sampling frequency, frequency rank among candidates, MS/MS cosine similarity, number of matching fragment ions, mass error, isotope-pattern similarity and discrepancy between observed and predicted retention time. The peak annotation stage used a 5 ppm window and [M−H]− ions. The classifier was trained in tenfold cross-validation using identified metabolites; the Methods name 246 with MS/MS, while Fig. 5b reports n = 237 for its calibration display. Retention time was predicted with a GNN containing four GraphSAGE layers with an LSTM aggregator and four dense layers, hidden dimension 256, trained in tenfold cross-validation for 1,000 epochs with mean absolute error, Adam, batch size 512 and learning rate 0.001 (Methods, p. 17). The classifier's inputs depend on the authors' analytical setup, particularly chromatography.

**Experimental corroboration.** Synthetic or purchased standards were compared with experimental retention times and MS/MS under the same analytical conditions where samples were available. Spike-in and positive-mode measurements further resolved selected cases. For external public datasets, matching spectra supports tentative annotation when identical-condition retention-time comparison is unavailable. The authors' search of public human tissues and cell lines comprised 356.3 million spectra from 35,460 runs; matches required a normalized dot-product greater than 0.8 and at least three matching peaks greater than 1% relative intensity in both spectra, followed by manual inspection (Methods, pp. 18–19).

**Supplementary workbook coverage.** Supplementary Tables 2 and 3 and the separate Extended Data Figure 10 Source Data workbook are within this page's evidence in full: 1,941 nonempty cells across six sheets. Table 2 contains chemical/supplier metadata and experimental masses/scores; Table 3 contains candidate matching and additional supplier metadata. Neither workbook supplies a chemical-name or tissue column, so those identities are grounded in the paper/SI rather than inferred from SMILES. Blank validation-status cells are not reclassified as incorrect. The Source Data identity follows its actual Antibiotics, Diet and Tracing sheets and their variables, not its filename alone.

For the three large workbooks, Supplementary Tables 1, 4 and 5, this page's evidence is limited to the header and tail ranges below, 300 cells in total across four sheets. It is not whole-table evidence, and no table-derived whole-list statistic, ranking, maximum, absence claim or recomputed manuscript aggregate is asserted here.

| Workbook / sheet | Role and ranges used | Nonempty region outside this page's evidence |
|---|---|---|
| Table 1 / Sheet 1 | Rank, frequency, SMILES, exact mass, formula and category; A1:F10 and A10000:F10001 | A11:F9999 |
| Table 4 / 4a. Human blood accessions | Repository, accession, filepath and number of spectra; A1:D10 and A4510:D4511 | A11:D4509 |
| Table 4 / 4b. Cross-tissue accessions | The same file-provenance fields; A1:D10 and A35460:D35461 | A11:D35459 |
| Table 5 / Sheet 1 | Named targets, candidate structures and frequency/spectral/joint scores and ranks; A1:K10 and A5611:K5612 | A11:K5610 |

Counts of files or spectra are not participant counts. Exact-mass and frequency units/scaling are not defined by the Table 1 headers; frequency values must not automatically be assumed to be integer draw counts. Manuscript-reported aggregates below are attributed to the manuscript rather than recalculated from these selected ranges.

**Synthetic and spectral support.** The standalone note supplies preparative chemistry, analytical descriptions and NMR panels for reference materials. Its panels are not an independent purity, peak-assignment or stereochemical certification. Several prose/scheme or prose/spectrum labels disagree; no protocol value is silently harmonized, and detailed synthesis yields are not needed for this model-teaching account.

## Results

The following values are the paper's reported results, with their different evaluation populations retained.

| Task and source locator | Reported result | Interpretation boundary |
|---|---|---|
| Metabolite-like generation, main Fig. 1 and pp. 2–3 | Random-forest AUC = 0.57 for separating generated structures from known metabolites; 77.5% of BioTransformer one-step transformations recapitulated | Distributional resemblance and overlap with predicted transformations do not establish that generated molecules exist in mammals. Extended Data Fig. 1b's AUC = 0.98 is a different, positive-control task separating known metabolites from ChEMBL structures. |
| Fold-specific string validity and novelty, Methods p. 11 | Valid SMILES 98.9 ± 0.19%; novel 34.3 ± 7.7% with respect to the HMDB training set, 49.7 ± 3.0% with respect to the ChEMBL pretraining set, and 28.0 ± 6.4% with respect to both sets | These are the source's stated values across ten splits; the ± quantities are not relabelled here as a particular uncertainty statistic. |
| Held-out-metabolite frequency prioritization, p. 3 and Extended Data Fig. 2f | AUC = 0.98 | Separates held-out known structures from the background of generated structures; not clinical diagnostic performance. |
| HMDB 5.0 database-version test, pp. 3–4 and Fig. 2 | 252 of 313 generated (81%); 61 not generated; frequency AUC = 0.97 | Most missed structures were outside endogenous human metabolism. The figure divides the 61 into 9 endogenous, 26 prescription drug/metabolite, 18 food-derived compound/metabolite and 8 other. |
| Top-10,000 generated structures, Fig. 2k–l | 105 newly detected HMDB 5.0 metabolites, about 1,500-fold enrichment over random expectation; 1,888 HMDB predicted/expected metabolites; 6,301 absent from HMDB | These counts are source-reported; they are not independently derived from selected rows of the large supplementary workbook. Fig. 2l further labels 1,706 training-set, 105 HMDB 5.0 test-set, 1,355 HMDB 4.0 predicted/expected and 533 HMDB 5.0 predicted/expected structures. |
| Structure-first experimental search, pp. 3–4 and Methods p. 13 | 80 reference spectra queried; 17 metabolites identified in human biofluids | Methods separately state 106 Mcule standards, two additional predictions selected for custom synthesis, 26 discarded standards and a resulting library of 80 spectra. How the two custom syntheses enter that library is not reconciled here. A subset of the 17 was subsequently recognized as already known but missing from HMDB; 17 is not an all-new-molecules count. |
| Accurate-mass identification, Fig. 3 and pp. 3–4 | Top-1 exact recovery 29% in the text (29.0% in Fig. 3b); 89.8% of held-out metabolites ever generated in Fig. 3f | Exact recovery, ever-generated coverage and structural-similarity matches are different outcomes. The text also describes the never-generated fraction as 10%. |
| Illustrative serotonin query, Fig. 3c | 176.0950 Da ± 10 ppm; 27,509 sampled strings; 2,818 unique structures; serotonin generated 13,228 / 27,509 (48.1%) | This is one selected example, not the average success rate. |
| HMDB 5.0 accurate-mass test, Extended Data Fig. 3m | Top-1 accuracy 22.9% | The newer database entries are structurally distinct from the HMDB 4.0 training collection; “comparable performance” in the narrative should not erase this separate displayed number. |
| MS/MS annotation, p. 5 and Fig. 4 | Exact top-1 recovery 52% positive mode and 49% negative mode; Fig. 4d gives n = 558 held-out metabolites with positive-mode spectra | These refer to held-out reference-library benchmarks. Similarity-threshold recovery is a different, broader endpoint. |
| Public human blood resource, p. 5 and Methods p. 15 | 4,510 analyses/runs and 29.1 million MS/MS spectra | Larger-library and decoy controls concern tentative annotations, not chemical validation of all matched peaks. |
| Sepsis example, Fig. 4j–k | N1-methyl-imidazolelactic acid, AUC = 0.73, P = 0.02, MTBLS7878 | An exploratory reanalysis; the cited panel does not supply a clinical sample denominator or an AUC confidence interval. It does not validate a diagnostic biomarker for clinical use. The metabolite had prior literature reports. |
| Newly acquired mouse dataset, p. 6 and Extended Data Fig. 5 | 23 tissues/biofluids; 4,814 selected peaks; 250 identified (5.2%); 94.8% unidentified | “Peak” is not synonymous with a unique metabolite; preprocessing sought to remove artefacts. |
| Simulated unknowns and known-metabolite follow-up, p. 6 | Correct structure assigned to 50% of the known peaks by DeepMet + CFM-ID; for a separate subset of peaks annotated as known metabolites by DeepMet but whose standards were absent from the in-house library, standards obtained for 97 of these known metabolites, and 58 of these annotations experimentally validated (60%) | The 97 compounds were known metabolites absent from the in-house standard library and withheld from the relevant model training sets. |
| Meta-learning, pp. 7–8 and Fig. 5 | The meta-learning approach “further increased the accuracy of metabolite annotation to 70% (Fig. 5a)”; calibration plot n = 237 | This is cross-validated annotation performance, not the experimental success fraction for putatively novel discoveries. Fig. 5a shows the proportion of correct assignments separately for annotations the classifier predicted to be correct and to be incorrect, and the text does not state the denominator of the 70%, so it should not be read as the share correct among all annotations. |
| Mouse discovery, pp. 7–8 | 16 previously unrecognized mammalian metabolites confirmed | Some structures retain isomeric or stereochemical ambiguity. |
| Discovery campaign success estimate, Methods p. 18 | 25/67 (37%); 21/67 (31%) after excluding four standards matching a different peak | The authors call this "a conservative and context-dependent estimate of the success rate". Includes later-known metabolites at the reported structural resolution; excludes 3-sulfoglycerate from the total number of correct predictions. Partial matches and metabolites found only later in human data count as failures for this mouse comparison. The structures tested were top-ranked predictions selected for a subset of peaks (Methods, p. 17), and the authors state that the campaign used human oversight in prioritizing structures for synthesis (Discussion, p. 9). |
| Additional discoveries, pp. 8–9 and Extended Data Fig. 9 | Four previously unrecognized structures found in human urine after mouse mismatch; two further tentative public-data identifications; total reported discoveries 36; glutamyl-acadesine detected in 643 samples | These overlapping study stages must not be summed as disjoint groups. Repository-only assignments remain tentative. |

**What the successful experiments establish.** The examples span amino-acid conjugates, nucleotide/nucleoside derivatives, sulfonates, carbohydrate derivatives and nonproteinogenic dipeptides. Examples include 3-(methylthio)acryloyl-glycine, 4,5,6-triaminopyrimidine, N-carbamyl-taurine, 3-hydroxypropane-1-sulfonic acid and S-sulfocysteinylglycine. Previously unrecognized mouse metabolites were more tissue-specific than known ones in the authors' comparison (P = 1.1 × 10−5, t-test; p. 8 and Extended Data Fig. 6h).

**Reported origins.** Dietary perturbation, antibiotic treatment and isotope tracing suggested distinct host, diet and microbiome contributions. The paper reports reduced 3-(methylthio)acryloyl-glycine after antibiotics and incorporation of labelled methionine; reduced N-carbamyl-taurine with antibiotics and purified diet plus incorporation from labelled glucose; dietary origin for 4,5,6-triaminopyrimidine; and host origin for S-sulfocysteinylglycine with incorporation from labelled cysteine and serine. These are the authors' interpretations, with positional labels manually inferred from structure and isotope patterns (Extended Data Fig. 10). These comparisons are manuscript interpretations, not independently reproduced results. In the supplied Source Data Diet sheet, the eight intensities, filenames and conditions for 4,5,6-triaminopyrimidine (rows 2–9) are duplicated for N-carbamyl-taurine (rows 10–17). That ambiguity prevents treating the two vectors as independently reliable diet measurements. The Tracing sheet labels its value column % labelling but stores fractions, with control rows holding 1 at the 12C isotopologue and 0 at every labelled isotopologue; the values-only route does not establish Excel display formatting, so no percentage conversion is inferred. Antibiotics/Diet intensity units are absent from their sheet headers. No new effect estimate, confidence interval or statistical test was calculated from these data.

**Pretraining and overlap checks.** Because known HMDB metabolites also occurred in ChEMBL, the authors repeated generation with non-pretrained LSTMs on the same splits, sampling 1 billion strings. They report essentially identical accurate-mass performance and persistence of the major metabolite-likeness findings. MS/MS evaluations were also repeated after removing HMDB metabolites present in ChEMBL (Methods, p. 19; Supplementary Fig. 9). These are reported sensitivity analyses; this page does not treat them as resolving every possible leakage channel.

**Historical novelty and evidence strength.** Supplementary Note 2 defines previously unrecognized relative to the authors’ mammalian-metabolism literature review and its timing, not first-ever synthesis or first chemical description. N-carbamyl-taurine has disputed historical urine reports, later failures to detect it, and potential formation during sample neutralization; the authors discuss these rather than establish chemically unprecedented novelty. N-lactoyl-glutamine, tryptophan-C4:0 and methionine-C4:0 gained independent identifications while the manuscript was under review. Supplementary Fig. 8 explicitly separates standard-supported human/mouse identifications, later-known compounds, and public-dataset MS/MS-only assignments without retention-time confirmation. These categories are not interchangeable.

**Limits of applicability stated by the authors.** The Discussion (p. 9) says that DeepMet by design prioritizes structures similar to the known metabolites in its training set, and names the drawback: it “can only explore a restricted chemical space and is likely to generate incorrect predictions for synthetic compounds”. Learning from known metabolites also “implies inherent limitations for its ability to anticipate metabolites that originate from divergent, as of yet undiscovered biosynthetic routes”. The model was trained and evaluated on the structures of human metabolites, so evolutionarily distant applications, for instance to plant or bacterial metabolism, “will likely require bespoke models”. The authors add that this limitation is compounded because the mammalian metabolome includes xenobiotic exposures and microbiome-derived metabolites alongside the products of endogenous metabolic pathways, “only some of which are represented in the HMDB”. They also state that the discovery campaign “incorporated human oversight in prioritizing structures for synthesis” and that they expect DeepMet to continue to be used in collaboration with chemists, particularly when synthesis is required.

**Source discrepancies retained.** Extended Data Fig. 3a's displayed example uses a denominator of 23,644 sampled strings, whereas its caption states 23,664. Both values are given here as printed. Peak-processing Methods state 17,386 initial features, 960 poor-quality peaks, 3,012 duplicates and a resulting 14,374 peaks; the overlap/order needed to reconcile those counts is not established here. The original text's 250 identified peaks, the Methods' 246 with MS/MS and Fig. 5b's n = 237 are retained as different stated denominators. The code-availability paragraph links Zenodo record 14917571, while reference 102 cites 14917576; their relation is not established from the supplied sources. Supplementary Note 2’s paragraph headed Histamine-C4:0 instead names methionine-C4:0 in its first sentence. In the supplied note, HKSP-0001 proton, HKMS-0006 carbon and HKMS-0008A proton prose descriptions name DMSO-d6 where the corresponding spectrum labels name D2O; HKMS-0008 versus HKMS-0008A headings also differ. These are unresolved supplied-source labels, not corrections attributed to a publisher original.

## Figures

[figure-extract-deferred] No cropped figures are embedded in this page. The descriptions below paraphrase the figure captions and, where specified, labels printed in the figures. The full figure inventory is Fig. 1–5, Extended Data Fig. 1–10 and Supplementary Fig. 1–9. The supplied note's pages 32–70 contain the 39 NMR panels.

Source for all figures described here: Qiang et al. (2026), *Language model-guided anticipation and discovery of mammalian metabolites*, main paper, Extended Data and Supplementary information, DOI 10.1038/s41586-025-09969-x.

- **Fig. 1 — Learning the language of metabolism** (p. 2). a shows chemical-language-model training and the structure-first versus spectrum-guided experimental workflows; b compares known and generated chemical space with UMAP; c shows the known-versus-generated classifier ROC; d shows recapitulation of BioTransformer predictions by reaction depth.
- **Fig. 2 — Anticipation and language model-guided discovery of human metabolites** (figure p. 4; caption p. 5). a gives the frequency workflow; b the frequency distribution; c–f increasing metabolite-likeness across frequency bins; g held-out-metabolite frequencies; h–i generation and missed-metabolite classes for HMDB 5.0; j–k frequency prioritization and enrichment; l database-annotation classes in the top-10,000; m examples of known metabolites misclassified as predicted/expected; n–p standard-versus-urine comparisons for N-carbamyl-proline, N-succinyl-tryptophan and N-lactoyl-glutamine.
- **Fig. 3 — Mass spectrometry-guided structure prioritization** (p. 6). a outlines accurate-mass filtering; b compares exact top-1 accuracy with baselines; c illustrates serotonin candidates; d shows top-k accuracy; e structural similarity; f ever-generated coverage; g training-neighbour similarity for ever/never-generated metabolites; h confidence-score bins versus correctness.
- **Fig. 4 — Integration of DeepMet and MS/MS** (p. 7). a shows the combined-score workflow; b–f compare exact/similarity-based annotation metrics; g–i assess putative annotations in the public blood resource; j compares the N1-methyl-imidazolelactic-acid standard to a sepsis-study spectrum; k gives its exploratory case-control ROC.
- **Fig. 5 — Metabolite discovery in mouse tissues** (p. 8). a–b concern the meta-learning classifier and its calibration. c–g combine tissue abundance, standards, retention time and MS/MS for 3-(methylthio)acryloyl-glycine, 4,5,6-triaminopyrimidine, N-carbamyl-taurine, 3-hydroxypropane-1-sulfonic acid and S-sulfocysteinylglycine. The triaminopyrimidine spike-in distinguishes the 7.6 min peak from an isomer at 8.0 min.
- **Extended Data Fig. 1 — A language model of the human metabolome** (p. 22). a is the generated-versus-known classifier workflow; b the ChEMBL positive control; c the generated-versus-known confusion matrix; d–f biochemical-rule overlap and examples, including the inverse overlap; g–i compare generated structures with same-formula PubChem/ChEMBL controls overall and by chemical class.
- **Extended Data Fig. 2 — DeepMet anticipates metabolites absent from the training set** (p. 23). a–c show multiple SMILES and differing likelihoods for the same structure; d–e connect frequency with chemical similarity and rule-derived products; f shows held-out prioritization; g–h give missed HMDB 5.0 examples outside and within endogenous mammalian metabolism.
- **Extended Data Fig. 3 — Prioritization of metabolite structures from accurate mass measurements** (figure p. 24; caption p. 25). a illustrates a correct second-ranked candidate; b–g evaluate similarity and illustrative errors; h–j include multiple adducts; k shows confidence scores; l distinguishes HMDB versions; m–p evaluate the HMDB 5.0 set; q–s show selected correctly prioritized structures. Its a-panel denominator disagreement is retained above.
- **Extended Data Fig. 4 — Metabolite annotation via MS/MS** (figure p. 26; caption p. 27). a–c assess generation-frequency cutoffs; d–h negative-mode Agilent performance; i–l HMDB reference-library performance; m–n alternative spectral predictors; o–s characterize the human blood resource; t compares predicted and shuffled-decoy matches.
- **Extended Data Fig. 5 — Overview of the mouse tissue dataset and DeepMet-guided identification of simulated unknown metabolites** (figure p. 28; caption p. 29). a–c characterize the selected peaks and initial standard matches; d–u show known metabolites absent from the authors' standard library, withheld during model training and subsequently corroborated with standards. They are not all novel metabolites.
- **Extended Data Fig. 6 — Additional mouse metabolites** (figure p. 30; caption p. 31). a–g show additional previously unrecognized structures with tissue intensities and standard-versus-tissue spectra; h compares tissue specificity; i–r show previously reported metabolites missing from HMDB. These are distinct novelty classes.
- **Extended Data Fig. 7 — Isomers of annotated metabolites** (p. 32). a–b compare branched and linear C4:0 conjugates of methionine and histamine; c compares 2- and 3-sulfoglycerate. The figure supports qualified structural assignments rather than universal isomer resolution.
- **Extended Data Fig. 8 — Examples of incorrect predictions** (figure p. 33; caption p. 34). a–g juxtapose predicted structures, candidate frequencies, in-silico spectra, spectral scores, retention times and standard spectra. Failures include a missing key fragment, incompatible relative intensities, discrepant retention times despite MS/MS matches, and unconvincing spectral matches.
- **Extended Data Fig. 9 — Additional metabolite discoveries** (p. 35). a–d show four structures not confirmed at their predicted mouse peaks but identified in human urine; e separates corroborated metabolites from public-spectrum-only tentative assignments; f–j show selected public-spectrum matches, including glutamyl-acadesine and desmethoxy-secoisolariciresinol.
- **Extended Data Fig. 10 — Origins of selected metabolites** (p. 36). Summarizes inferred host/diet/microbiome origins, manually inferred isotope positions, dietary comparisons and antibiotic comparisons. “None” denotes the source's combined statistical/fold-change criterion, not proof of biological absence or no possible contribution.

- **Supplementary Fig. 1 — Additional predicted human metabolites** (SI pp. 2–3). Structures, extracted-ion chromatograms and standard-versus-sample MS/MS comparisons, including already-known compounds absent from HMDB and a retained tryptophan-C4:0 isomer ambiguity.
- **Supplementary Fig. 2 — The sampling frequency is not a meta-score** (SI p. 4). Citation-count comparisons, dependence of frequencies on sampling depth, and weighted versus unweighted spectral matching as sampling decreases. Citation count and generation frequency are separate quantities.
- **Supplementary Fig. 3 — Decoy spectra** (SI p. 5). Fragment-ion shuffling among isobaric predictions and comparisons with incorrect spectral matches; no decoy distribution is recalculated here.
- **Supplementary Fig. 4 — Published-dataset assignments and isomer checks** (SI pp. 6–7). Brominated-feature support, regioisomer comparisons and an N1/N3-methyl-imidazolelactic-acid distinction, with exploratory sepsis-group intensities.
- **Supplementary Fig. 5 — Mouse benchmark and successful/incorrect examples** (SI pp. 8–9). Frequency, spectra and their combination can succeed or fail differently for individual compounds; combined scoring is not invariably superior per molecule.
- **Supplementary Fig. 6 — Meta-learning support** (SI p. 10). Classifier score distributions, logistic regression versus random forest and fitted logistic coefficients; classifier accuracy is distinct from discovery yield.
- **Supplementary Fig. 7 — Spike-in and isotope-label support** (SI p. 11). Matrix spike-in for N-carbamyl-taurine and tracer/tissue-specific label patterns; visual inspection alone is not a quantitative biosynthesis calculation.
- **Supplementary Fig. 8 — Identification categories** (SI p. 12). Separates standard-supported, public-spectrum-only, later-known and mouse-mismatch/human-match outcomes, with explicit evidence limits.
- **Supplementary Fig. 9 — Pretraining and overlap controls** (SI pp. 13–14). Panels a–l evaluate models without ChEMBL pretraining; m–q instead exclude HMDB structures overlapping ChEMBL from the MS/MS evaluation.

## Key innovation

The first idea is to prioritize chemical structures by aggregate generation frequency rather than treating one arbitrarily chosen SMILES likelihood as the molecule's plausibility. The second is to separate structure generation from analytical matching: a reusable database of hypothetical metabolite-like structures can be queried by accurate mass and combined with different MS/MS prediction systems. A further meta-learning stage combines the language-model and analytical outputs in a particular experimental setup.

## Lineage

**Grew out of**

- Hoffmann, 2022, High-confidence structural annotation of metabolites absent from spectral libraries (`hoffmann2022cosmic`; idea; no page here). For: approaches to integrate DeepMet with mass spectrometry-based metabolomics data. Kept: The proposal to search measured mass spectra against a database of hypothetical structures, not only of known ones. Changed: The hypothetical structures are generated by the language model DeepMet, and the search, which the earlier study had proposed but not implemented, is carried out. “We reasoned that this approach could be adapted to search a database of hypothetical metabolites generated by DeepMet, in analogy to approaches that search databases of combinatorially enumerated structures” (PDF p. 5)

**Line of research**

- Chemical language models trained on SMILES strings (DeepMet): Segler 2018, Olivecrona 2017, Gómez-Bombarelli 2018 (refs 5-7); in the methods Segler 2018, Olivecrona 2017, Arús-Pous 2019, Moret 2020 (refs 5, 6, 71, 72).
- Protein language models that forecast sequences likely to evolve (principle of anticipating metabolites): Hie 2021, Thadani 2023, Hie 2022, Rives 2021 (refs 14-17).

**Source not named**

- The LSTM architecture of DeepMet: named, without a reference to a work that introduced it.
- Ranking of candidate structures by how often the model samples them: presented as the authors' own reasoning, no source given.

## Connections

- [src-adam-2014](src-adam-2014.md) (uses) Adam: DeepMet is trained with Adam, an algorithm for gradient-based optimization that relies on adaptive estimates computed from the gradients. The authors keep its default settings.
- [src-lstm-1997](src-lstm-1997.md) (uses) LSTM: DeepMet uses the type of recurrent network introduced in Long Short-Term Memory. This network can learn to retain information over long intervals.
- [language-model](../concepts/language-model.md) (applies) Language model: DeepMet is a language model for chemistry: trained on known metabolites written as strings of text, it learns to predict the next symbol, and its new strings stand for molecules that may be metabolites not yet recognized.
- smiles (applies) SMILES: SMILES is the notation in which DeepMet reads and writes molecules as short strings of text. One molecule can be written in several ways, so the authors count how often each structure is generated, whichever string stands for it.
- tandem-mass-spectrometry (applies) Tandem mass spectrometry: Tandem mass spectrometry (MS/MS) supplies the measurements that DeepMet is joined with: a separate program predicts the MS/MS spectra of the generated molecules, and these are compared with measured spectra to propose the structure of an unknown metabolite.
- calibration (related) Calibration: The authors test whether DeepMet's confidence scores are calibrated and find that proposals with higher scores are more often correct. They nevertheless warn against reading a score as the probability that a proposed structure is right.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: Fine-tuning is one step in training DeepMet: the network first learns from drug-like molecules and is then trained further on known human metabolites. Versions trained without the first stage were essentially as accurate at naming a metabolite from its mass.

## Common confusions

- **Chemical language model versus conversational LLM.** The generator predicts SMILES tokens with an LSTM. It is not a clinical dialogue system or a transformer foundation model.
- **Sampling frequency versus existence or correctness probability.** Frequency ranks generated candidates. It cannot account for an ungenerated true structure and, on its own, cannot distinguish isomers using experimental evidence.
- **Generation versus annotation versus identification.** A syntactically valid generated molecule may not occur biologically. An annotation may be wrong. The strongest reported identifications compare standards and samples under matching analytical conditions, while public-spectrum-only matches are tentative.
- **Absent from HMDB versus unknown to science.** The authors found known metabolites missing from HMDB and acknowledge that their literature review may itself be incomplete.
- **Exact match versus chemically similar match.** Tanimoto-threshold performance permits related structures and is not exact-structure accuracy. Stereochemistry was removed, and analytical ambiguity can remain even with a standard.
- **70% versus 37% versus 31%.** The first is a cross-validated meta-learning annotation result whose denominator the text does not state (Fig. 5a separates annotations the classifier predicted to be correct from those it predicted to be incorrect); the others are discovery-campaign success estimates, which the authors call "conservative and context-dependent" (Methods, p. 18), with specified denominators and definitions.
- **Biomarker association versus validation or causation.** The sepsis ROC is exploratory separation in an existing dataset; it supplies neither a causal effect nor established clinical utility.

## Glossary terms

- **SMILES:** text notation for a molecular structure; multiple strings can describe one molecule.
- **Canonical SMILES:** a standardized textual representation used here to aggregate identical generated structures.
- **Chemical language model:** a sequence model trained to generate textual representations of molecules.
- **Sampling frequency:** the frequency with which a chemical structure appears in the model output after aggregating representations.
- **Accurate mass:** a measured mass used to restrict candidate structures within a specified tolerance.
- **Isomer:** a distinct chemical structure sharing a molecular formula with another structure; some isomers are difficult to distinguish by the available measurements.
- **MS/MS:** fragmentation-based mass spectrometry used to compare candidate structures with an observed signal.
- **Retention time:** the chromatographic elution time; comparison depends on analytical conditions.
- **Tanimoto coefficient:** a structural-similarity measure calculated from molecular fingerprints; the fingerprint definition matters.
- **Meta-learning here:** a random forest combining model outputs and analytical features for annotation correctness, rather than a general-purpose few-shot learning claim.
- **Reference standard:** a known chemical analyzed to test a proposed identity.
- **Previously unrecognized metabolite:** the authors' qualified term for a structure they found absent from HMDB and, to their knowledge after literature review, previously unrecognized in mammalian metabolism.

## Quotes

> “they should not be interpreted as a probabilistic measure that any given annotation is correct.”

— Methods, “Prioritization of metabolite structures from accurate masses,” physical p. 14, referring to the DeepMet confidence scores.

## Open Questions

- How large is the loss of performance beyond the filtered human-metabolite training distribution? The authors state that synthetic compounds, divergent biosynthetic routes, and plant or bacterial metabolism are limits for the model (Discussion, p. 9; see Results); what remains open here is the size of the effect, for xenobiotics and microbiome-derived metabolites as well.
- How much do annotation and calibration performance change across laboratories and chromatographic methods? The meta-learning model is explicitly specific to the authors' analytical setup.
- Which ambiguous isomers and stereoisomers require additional dedicated chemistry or analytical measurements? The paper does not claim universal structural resolution.
- How can artefact removal, chimeric-spectrum deconvolution and co-eluting peaks be integrated more directly into candidate generation? NetID filtering does not guarantee every retained signal is a genuine metabolite.
- Can future evaluation separate novelty, structure-recovery accuracy and practical synthesis/validation yield while retaining the full candidate-selection denominator and the contribution of the human oversight that the authors report?
- The source retains numerical/provenance discrepancies noted above. The large-table regions outside this page's evidence, the supplied Source Data duplication/unit ambiguity and the unestablished equivalence of the note PDF to a publisher original remain explicit limits; selected source rows cannot establish whole-table statistics or absence claims.
