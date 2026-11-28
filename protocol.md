# Frozen exploratory analysis specification

**Date:** 2026-10-26. **Design:** secondary observational analysis of public postmortem brain gene-expression series. This document records the completed implementation; it is not formal external preregistration.

Main exposure: Alzheimer's disease label as supplied by original series authors, compared against controls within region, aged at least 65 years. Outcomes: published 125-gene SenMayo mean z-expression score plus independently sourced Reactome pathways. Covariates: age in years and recorded sex. Secondary analyses: additional innate-immune-score adjustment, control-only age associations, AD-only Braak associations, full gene-level regression and cross-context descriptive comparison.

Study groups and biological replicates are **not** inferred from the number of nuclei. GSE48350 within-study donor IDs are derived from explicit source-characteristic or sample-title fields. GSE5281 authentic GSM IDs support only sample-level, region-specific analysis, with no unverified patient linking between regions. GSE138852 has six original pool IDs that each explicitly name two donors and is used only descriptively.

Two limitations affecting novelty and interpretability: (a) the 2026 report [Zhang et al., DOI 10.1007/s12035-026-05956-z](https://doi.org/10.1007/s12035-026-05956-z) already investigates a blood-brain-barrier senescence unit and SPP1–CD44 in AD; (b) SenMayo is not specific to senescent cells in every tissue, particularly when SASP and reactive inflammation are present. This release should not be represented as a new validated BBB mechanism.

## Expanded observational extension, 27 October 2026

This section documents the subsequent extension, **not a retroactively claimed preregistration**. The original results and code are retained separately. We added three public datasets (GSE118553, GSE33000, GSE44770) after inspecting their original GEO metadata and platform annotation. We kept the age-at-death threshold ≥65 years and the SenMayo / Reactome gene sets fixed.

- **GSE118553:** Four tissues and three source diagnoses (control, AsymAD, AD). Original `individual` fields define 112 identifiable donors. Expression medians are computed across the 49 extra GEO arrays that duplicate donor–region combinations, preserving 352 unique donor–region units. Region-level pairwise AD/control, AsymAD/control, AD/AsymAD regressions adjust for recorded age and sex.
- **GSE33000:** GPL4372 2-colour microarray, source clinical data from **channel 2 only**. Exclude all 157 Huntington disease subjects, retain AD/control samples ≥65 with age and sex. Source file contains 624 GSMs, not 624 AD cases.
- **GSE44770:** The same platform but a separate deposit. Use channel-2 labels `A`/`N` with age and sex. A secondary technical-confounding model additionally adjusts for PMI, RIN, pH and batch indicators. Biological individual linkage *between* GSE33000 and GSE44770 is not verified.
- Collapse unambiguous official gene probe mappings by per-sample median. Exclude every probe with missing values in any array of its originating series without imputation. Retain Illumina log-normalized values and Agilent log-ratios in their native units.
- Calculate signature gene-wise standardized scores within each cohort comparison, estimate linear models and 95% intervals, produce region/contrast-wise differential-expression BH values, cross-cohort genewise Spearman concordances, and expanded-family and joint-paper-family BH values.
- Compute a **non-confirmatory** exploratory fixed-effect meta summary and leave-one-cohort-out sensitivity for three frontal contexts. It is not a valid independent-patient meta-analytic confirmation when HBTRC study donor overlap is unresolved and I² is large.

Cross-sectional associations are not mechanistic experiments, cell-aging clocks, senolytic efficacy estimates or demonstrated progression from asymptomatic to symptomatic AD.

## Third-wave executed expansion, 27 October 2026 — post hoc exploratory extension

The following analyses were developed as a **subsequent public-data expansion, not an externally preregistered hypothesis**. Existing source/metadata/figures are preserved. Four new GEO series and original platform annotations were downloaded with SHA256 manifests.

1. GSE84422: two processed independent *platform partitions* (GPL96: 951 GSMs; GPL570: 102 GSMs), 1,053 observed region samples from 118 authentic donorship IDs. Do not treat 1,053 brain regions as 1,053 independent persons; do not treat parallel GPL97 chips as another cohort. With age≥65, compare source-defined Normal versus Probable/definite AD within each region; exclude Possible AD from this categorical contrast. Separately associate continuous donor CDR and Braak stages with senescence-related expression. Age and sex are primary covariates; postmortem interval and pH are technical sensitivity covariates.
2. GSE29378: 63 GPL6947 CA1/CA3 samples identified as 33 authentic donor IDs. Within-CA1 and within-CA3 regression is adjusted for age/sex; no single regression has two tissue samples from a donor.
3. GSE1297: 31 GPL96 hippocampal CA1 subjects with source Control/Incipient/Moderate/Severe disease classes, recorded MMSE, NFT and Braak endpoints. Continuous covariate tests and AD-versus-control tests are independent *models*, not longitudinal transitions.
4. GSE36980: 80 GPL6244 brain-region samples source-labelled AD or **non-AD**. No patient-level identifiers or source-certified non-demented control labels were deposited in the selected matrix. One GSM per observation and region; label this study AD-vs-NonAD **secondary sensitivity only**.
5. Original source-normalized log2 arrays are retained on their log scale; positive, unlogged GSE29378/GSE1297 source intensities receive log2(x+1). Official unambiguous probe→gene assignments are collapsed per sample by median. No imputations or fabricated biological records.
6. Classical OLS estimates/95% intervals plus an HC3 heteroskedasticity-robust sensitivity P value are computed for each relevant signature model. Broad BH adjustments are reported within third-wave tests and over **all 341** historical and new exploratory signature tests.
7. Seven source-specific cross-study genewise Spearman concordances and selected hippocampal/frontal forest comparisons show heterogeneity. No formal between-study meta-analysis is claimed for the unverified overlapping HBTRC bank.

Notably, the larger GSE84422 donor-resolved DLPFC contrast is near null despite two positive HBTRC results, and GSE29378 CA1/CA3 effects remain inconclusive after broad FDR control. These nonconfirmatory findings must be retained and reported, not suppressed in favor of nominal P values.

## Fourth-wave executed glial and composition extension, 27 October 2026

This extension was selected **after reviewing exploratory cohorts outputs**. It was not registered in advance. Do not describe any retrospectively defined analysis family as prospectively prespecified.

**Authentic observational sources.** The three original GSE264648 sparse transcript count matrices and four source metadata records (three matched cell classes plus all-cell atlas labels) were downloaded from original GEO deposit directories and independently SHA256-checked. The all-cell record covers 203,970 nuclei in 49 library blocks from 17 donors (9 AD, 8 Control). Cells are technical observations nested within individuals. The new analysis uses three glial cell types: 12,220 microglial, 28,299 astrocytic and 49,252 oligodendrocytic nuclei. This is ONE underlying donor cohort; the different cell classes are biologically distinct compartments from the same donors, not independent validation cohorts. The published original study Fancy et al. (2024) already analyzes this cohort.

**RNA processing and biological unit.** Validate original cell barcode alignment with the original S4 `dgCMatrix` object and matching metadata. Sparse sum counts to *one library per individual and glial class*, aggregating available original regions and using the exact same ordered 17 donors for every statistical contrast. Filter each gene when summed count≥10 in at least 4 donors. Normalize donor pseudobulk counts by log2(1+10^6 counts / total donor library counts). Models use AD/control case status, original age and source-defined binary sex. The primary model's AD coefficient is an adjusted cross-sectional association, not a longitudinal or disease-causal effect. Report OLS intervals plus HC3 robust P as sensitivity; BH correction is applied separately to 18 glial gene-set tests, 7 all-atlas cell-class fraction tests, and gene-level per-class contrasts.

**Gene sets.** Independently downloaded Saul et al. (2022) original SenMayo 125 human genes and official Reactome (cellular senescence, DNA damage–induced senescence, SASP, innate immunity and interferon). For every gene set compute original function `signature_score` on source-normalized donor profiles; report coverage. Size-matched randomly selected expressed non-member gene-set coefficient magnitudes use 499 fixed-seed draws (`264648`) and are benchmark nulls, NOT permuted donor-label clinical P-values.

**Confounding and anatomical sensitivities.** Secondary models add one original-source innate-immunity expression score or glial class's fraction of all sequenced atlas nuclei. Since sequenced cell capture is composition-biased and signatures may be on the causal pathway, these covariates are explicitly optional and nonconfirmatory. For each of three brain regions separately, perform donor-independent-across-region models within a region, but do not combine the same individual across regions as independent biological replications. Fit atlas class fraction logit with 0.5 pseudo-count to distinguish seven types of *sequenced nuclei*. These fractions must not be renamed as measured in situ tissue composition.

**Retrospectively narrowed SenMayo family.** Report all earlier 341 tests as historical truth. One additional 37-model age/sex-adjusted AD/control-only SenMayo family was defined after seeing results. BH q from this family is for transparent hypothesis refinement only, and must not be described as proof or multiple-testing-corrected external replication. Document tissue-bank overlap warnings GSE33000 and GSE44770; no pooled inference across potentially overlapping donors.

**SEA-AD status.** Only genuine 84-person public donor metadata were obtained. No matching SEA-AD expression, spatial or ATAC matrices were downloaded or analyzed. They cannot provide effect coefficients, corroborate a biological hypothesis, or be included as an independent molecular replication. Such assays, plus confirmatory protein-based p16/p21/SA-beta-gal and mechanistic perturbation, remain explicitly NOT performed.

## donor influence original-person stability extension, 27 October 2026

Added after viewing all prior donor-level analysis effect estimates (post hoc; non-confirmatory):

- For every six independently sourced signatures and each of three glial classes, refit the original age/sex-adjusted case–control model 17 times after omitting one **authentic donor**. The total 306 leave-one-person-out estimates quantify coefficient range, sign reversals, maximum influence and the source donor exerting that maximum change. Nuclei and donor-regions are never permuted or dropped separately.
- For each original 17-donor regression, carry out 1000 fixed-seed stratified nonparametric resamples of the observed **nine AD and eight Control donor profiles** with replacement, keeping exactly nine/eight profile slots per draw. Fit the same adjusted model on the resampled genuine observations, skip formally rank-deficient draws, report valid draw counts and empirical percentile intervals. These are internal precision checks, **not fabricated participants or additional cohorts**; bootstrap confidence limits are not claimed as verified prospective coverage for this small observational source.
- A new Fig11 documents full SenMayo glial estimates and the ranges across 17 donor removals. Original analytical effect estimates, reports, original 341 tests and 17-donor population sizes are unchanged.
- donor influence adds an explicit `make setup` target to install missing RDS parser dependencies into the active Python environment before running `make check` or `make donor-pseudobulk`. Existing Conda installations from older versions may not automatically include packages newly listed in the environment file.
# multiregion analysis executed, source-constrained amendment (2026-10-27)

This amendment is **not** an original preregistration of the older earlier exploratory analyses
tests or of the post-hoc MTG Micro-PVM_3 association.

- Newly designated multiregion analysis transcriptomic hypothesis: original-donor MTG
  Micro-PVM SenMayo scores versus source-defined 0–3 ADNC ordinal
  neuropathology, with age/sex covariates; sample size = 84 **donors**.
  HC3, Freedman–Lane donor permutation and stratified bootstrap are
  robustness checks.
- Independent additional exploratory families: 7 authentic published
  signatures × 10 overlapping brain regions, separately for source ADNC
  and source Braak, BH across 70 tests *per endpoint family*.
- Original-source microglia-state proportion analysis: six source
  Micro-PVM supertypes × 10 brain regions = 60 exploratory tests,
  BH over all 60. The distinctive `Micro-PVM_3-SEAAD` result was selected
  **post-hoc** after examining the full family and is therefore not a
  retrospectively 'pre-planned' single-marker proof.
- Donor-nucleus captured subtype fractions must not be interpreted as
  tissue absolute cell populations, senescence protein burden, or causal
  effects. The ten regions share donors and cannot be counted as ten
  independent validation cohorts.
- GSE214979 15-donor paired RNA/ATAC locus correlations are secondary,
  with a >25-source-nucleus-per-donor minimum for each glia class. The
  originally published disease-vs-control contrasts are **not** used as
  independent replication because disease labels are nearly aliased
  with anatomical sample labels.
- An RNA-seq-count-aware edgeR quasi-likelihood implementation is included
  as `scripts/edger_multiregion.R`, but is not marked executed in this checkpoint.

This multiregion analysis amendment follows the earlier exploratory analyses specification preserved above; it
does not overwrite or backdate that earlier design.

## Submission Methods: harmonized SenMayo gene-filter sensitivity

The historical SEA-AD MTG M3-versus-other-Micro-PVM contrast is reconstructed
from real original integer-UMI pseudobulk libraries for the same 66 matched
donors. All new sensitivity scores retain the same per-sample library-depth
denominator, `log2(1+CPM)` transformation, gene-wise z standardization over
the pooled 132 MTG libraries, donor pairing and signed M3-minus-other
contrast. Three gene subsets are explicitly recorded: all variable expressed
SenMayo genes in original MTG libraries; SenMayo genes passing the original
source-discovery analysis multi-region expression filter (at least five UMIs in at least
`floor(2*n_paired_donor_regions/7)` genuine libraries, then exclusion of
zero-variance genes); and SenMayo genes surviving `edgeR::filterByExpr` for
the original donor-blocked MTG quasi-likelihood model. Gene membership is
reconstructed from the original source-discovery analysis integer-UMI cache and authentic edgeR
gene test table. Each projection must reproduce both the robustness analysis filtered-MTG
score and the disjoint-program analysis full-MTG score within numeric tolerance; otherwise the
pipeline fails. Effects are donor-level means with 95% paired t intervals,
two-sided paired Wilcoxon tests and BH adjustment across the three correlated
exploratory comparisons. The original source-discovery analysis score, standardized over ten regions,
is excluded from direct numerical effect-size comparison with MTG-only scores.

## Submission Methods: distinct gene-set null hypotheses

The donor-paired mean standardized score tests whether the average absolute
SenMayo RNA-program score differs between M3 and other Micro-PVM samples.
CAMERA (limma; paired donor-blocked `voom` model; a fixed inter-gene
correlation of 0.01) tests competitive enrichment of gene-level statistics
relative to the other expressed genes in the reference experiment. The
self-contained `fry` test assesses gene-set differential expression under
the same model but does not compare its gene set against the other genes.
The `Direction` field of either gene-set test is not the donor-mean z-score
effect sign, and the p/q values are not interchangeable. Multiple-testing
adjustment and each test's null are reported separately. The original result
tables are never modified to force directional concordance.

## Submission Discussion: directional discordance and biological limits

SenMayo's historical donor-average RNA score was negative while CAMERA's
nominal direction was "Up"; its original BH-adjusted competitive q value
was approximately 0.081 and therefore does **not** support a significant
competitive up-regulation at 5% FDR. Self-contained fry has a distinct
null and model-based direction. These findings are not a validated
contradiction between equivalent tests: low-variance high-statistic genes
can influence enrichment rankings differently from an equal-gene-weighted
mean of standardized transcript abundance. Matched-donor filter sensitivity
must be interpreted before any comparison of effect magnitudes across
processing stages. A significant RNA-program contrast alone cannot identify
permanently senescent cells, same-cell p16/p21 protein expression, local
amyloid plaque colocalization or causal pathology.

The dynamically generated `reports/senmayo_methods_discussion.md` inserts
actual donor counts, covered-gene counts, effects, confidence intervals and
corrected q values from the executed original data; final manuscript authors
must confirm source references and integrate those statements without
upgrading non-significant exploratory effects.

## Lee et al. source-labelled atlas: two added sensitivity analyses

The version-pinned original external H5AD and its original author annotation
are processed in chunks using integer UMI counts (`raw/X` when authenticated).
Gene symbols must be unique and mapped to unique original feature IDs; ambiguous
symbols are excluded. Per-cell expression is normalized as
`log2(1 + 10000 * gene_UMI / total_cell_UMI)` and averaged equally across
measured signature genes. Cell scores are averaged within each original
donor × original author-defined subtype; individual nuclei are never
considered independent inferential replicates. A source subtype requires
at least five original cells per donor to enter a contrast. Other original
author-defined subtypes are equally weighted within each individual.

**Marker-deletion sensitivity.** Two original, fully declared signatures,
DAM19_full and the non-overlapping DAM19_unique, are recomputed from raw
expression after exclusion of the single gene GPNMB. The exact original
gene membership and processing scale are otherwise fixed. Per-donor
ADAM_GPNMB-minus-other-subtype contrasts are analyzed with signed-rank tests,
95% t intervals on the donor-average effect, and BH FDR across the two
exclusion tests. A marker absent from the assayed input does not count as
successfully deleted. This is only a direct test of score leakage: exclusion
does **not** eliminate the original source subtype's defining markers or
potential cluster-definition circularity.

**Original-source diagnosis sensitivity.** The original author-provided
`obs/disease` provides the primary diagnostic categories. Cases require
exactly `Alzheimer disease`, a positive original `obs/AD` flag and a negative
original `obs/Control` flag. Controls require exactly `normal`, positive
original `obs/Control`, and no positive `obs/AD` flag. The source contains
missing AD flags in some donors; missing remains unknown and is **never**
coerced to a negative disease indicator. The explicit original normal
diagnosis corroborated by Control=1 is sufficient to recognize a control even
if AD is missing. Other diseases, dual/mixed diagnoses, uncorroborated flags,
and donors with multiple inconsistent original disease or Source records are
excluded, with donor-level reasons tabulated. All source-defined categorical
labels must be consistent within original donor. Cohorts with fewer than 15
evaluable matched donors abstain. Independently within each diagnosis cohort, the
within-donor GPNMB-versus-other-subtype score is tested by signed-rank test.
Independent donor-level AD versus Control differences in this *paired subtype
effect* are tested with Welch's unequal-variance test and reported with
95% Welch t confidence intervals; Mann–Whitney is an additional nonparametric
description. Each group needs at least 15 eligible paired original donors.
BH adjustment is computed across all evaluable source-stratified signatures
and, separately, all evaluable AD-minus-Control effect interactions. No
residual non-AD donor is silently relabelled a healthy control.

**Limits and reproducibility.** These are exploratory observational
cross-sectional comparisons, not disease-causal or phenotype-level evidence.
The source atlas author-defined ADAM_GPNMB identity is not automatically
equivalent to original SEA-AD Micro-PVM_3, and donor overlap across deidentified
cohorts remains unresolved. The four original external program contrasts and
their BH family are preserved; all additional tables are written separately
and checked for donor uniqueness, audit status, source gene coverage and
reconstructable contrasts by the disjoint-program analysis strict validator. External H5AD
execution remains opt-in because the original dataset is multi-gigabyte.

# Independent-source donor selection and composition controls

External source-author subtype analyses are run from the published, version-
pinned H5AD and its original `obs` annotations. The independent donor, not the
single cell, is the inferential unit. The original `disease` field requires
exact `Alzheimer disease` or exact `normal`, corroborated against independent
original `AD` and `Control` flags. Mixed diagnoses and inconsistent donor
records are excluded; missing source flags are never treated as negative.

For each strictly diagnosed original source donor, the author-labelled
`ADAM_GPNMB` cell proportion equals the original number of that author's
microglial subtype cells divided by all original microglial cells observed for
that donor. Donors without captured `ADAM_GPNMB` cells contribute zero, not a
missing observation. Unadjusted association is a between-donor two-sided
Mann–Whitney test; descriptive median and interquartile range are reported.
Any adjusted effect uses one continuity-corrected logit proportion per donor,
an equally donor-weighted linear model with heteroskedasticity-consistent HC3
standard errors, source fixed effects and only independently verified source
covariates. Original sources must contain at least five diagnosed donors per
group to form a comparable stratum, with at least 15 per group after filters.
Sex must be originally labelled male/female, age must be an explicit literal
`N-year-old` annotation. Conflicting, missing and unparseable annotations are
not imputed; unsupported adjustment terms are omitted with explicit status,
or the model abstains when source overlap or rank is inadequate. Coefficients
are on the logit-fraction scale and do not denote disease risk ratios.

Selection sensitivity re-estimates source-author subtype donor-paired score
differences using fixed minimum original cells per subtype (1, 3, 5, 10, 20,
50). The eligible fraction is always computed against *all* original donors
of the strict AD or healthy-control source category, not against filtered
paired donors. For each threshold, an independently sampled donor-level Welch
test compares AD with control paired effects, requiring at least 15 donors in
each group. The estimated effect size, confidence interval and both the
threshold-specific and joint tested-family Benjamini–Hochberg q values are
retained. Thresholds are correlated sensitivity analyses, not replications.
These estimates cannot establish source-wide state prevalence after technical
capture, an experimentally defined senescent state, or independence from
SEA-AD donor pseudonyms.

Source-stratified composition sensitivity compares AD versus control *within*
each observed acquisition source, requires at least 15 unique donors per
diagnosis, and abstains for one-sided source strata. The primary source-specific
estimand is the difference in **mean donor fraction**, evaluated using a
two-sided independent-donor Welch test and 2,000 fixed-seed group-stratified
donor bootstrap draws for a 95% percentile interval. Testable sources have a
BH-adjusted Welch family. The Mann–Whitney test targets a different rank
distribution null and therefore is provided with its **own** BH family, as a
secondary sensitivity measure; a significant rank test does not establish
significance of the mean-fraction difference when its bootstrap interval
includes zero. The source-specific analysis remains unadjusted for age when
original age is unavailable, and is not promoted to an independent
experimental disease biomarker.

The atlas plotting and manuscript-summary scripts only read completed,
source-audited tables. They produce an editable PDF/SVG/PNG four-panel figure
and a Methods–Results–Discussion text draft. They do not generate or alter
original patient or cell records, refit senescence gene sets, or upgrade any
mechanistic claim gates. All output text and numbers must be reviewed by
manuscript authors before submission.

