"""Generate evidence-linked Methods/Discussion from actual source analysis tables.

The three null hypotheses are kept separate: a paired mean transcript score,
competitive CAMERA against genomic background, and self-contained fry.
"""
from __future__ import annotations

import json

import pandas as pd

from geroscience.analysis import ROOT


RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
CAMERA_AUDIT = RESULTS / "MTG_score_CAMERA_fry_direction_reconciliation.csv"
FILTER_SUMMARY = RESULTS / "senmayo_filter_sensitivity_summary.csv"
FILTER_PROVENANCE = RESULTS / "senmayo_filter_sensitivity_provenance.json"


def evidence_summary(reconciliation: pd.DataFrame, sensitivity: pd.DataFrame,
                     source_receipt: dict) -> tuple[dict, str]:
    reference = reconciliation.loc[reconciliation.signature == "SenMayo"]
    if len(reference) != 1:
        raise ValueError("Exactly one original SenMayo CAMERA/fry row is required")
    row = reference.iloc[0]
    for col in ("paired_score_BH_FDR", "camera_competitive_FDR", "fry_selfcontained_FDR"):
        if col not in reference or not 0 <= float(row[col]) <= 1:
            raise ValueError(f"Invalid original {col} q value")
    for col in ("camera_competitive_direction", "fry_selfcontained_direction"):
        if row[col] not in {"Up", "Down"}:
            raise ValueError(f"Unsupported original {col} direction")
    if sensitivity.duplicated("filter").any() or set(sensitivity["filter"]) != {
        "MTG_all_variable_assayed", "MTG_historical_multiregion_filter",
        "MTG_edgeR_filterByExpr"
    }:
        raise ValueError("Matched-filter sensitivity family incomplete")
    if sensitivity.n_paired_original_donors.nunique() != 1:
        raise ValueError("Sensitivity comparisons contain different donor populations")
    score = sensitivity.set_index("filter")
    if int(row.n_original_paired_donors) != int(sensitivity.n_paired_original_donors.iloc[0]):
        raise ValueError("Score and enrichment comparisons use different original donors")
    if int(row.n_camera_tested_genes) != int(
        score.loc["MTG_edgeR_filterByExpr", "n_measured_and_variable_filter_genes"]
    ):
        raise ValueError("CAMERA and MTG edgeR tested-gene universe differ")
    labels = {"MTG_all_variable_assayed": "All variable measured genes",
              "MTG_historical_multiregion_filter": "Reconstructed historical multi-region filter",
              "MTG_edgeR_filterByExpr": "Original edgeR filterByExpr genes"}
    n_donors = int(row.n_original_paired_donors)
    table = [f"| Common MTG scoring; fixed {n_donors}-donor universe | Genes | Mean M3 − Other | 95% CI | Wilcoxon BH q |",
             "|---|---:|---:|---|---:|"]
    for name, label in labels.items():
        entry = score.loc[name]
        table.append(f"| {label} | {int(entry.n_measured_and_variable_filter_genes)} | "
                     f"{entry.mean_M3_minus_Other_pooled_gene_z:+.4f} | "
                     f"[{entry.ci95_low:+.4f}, {entry.ci95_high:+.4f}] | "
                     f"{entry.q_BH_paired_wilcoxon_three_correlated_sensitivity_tests:.3g} |")
    contrast = float(row.mean_M3_minus_other_zscore)
    competitive = str(row.camera_competitive_direction)
    selfcontained = str(row.fry_selfcontained_direction)
    audit = {"signature": "SenMayo", "source": "SEA-AD original donor-paired MTG count experiment",
             "n_original_independent_donors": int(row.n_original_paired_donors),
             "legacy_multiregion_scaled_score_mean": contrast,
             "legacy_multiregion_scaled_score_q": float(row.paired_score_BH_FDR),
             "CAMERA_competitive_direction": competitive,
             "CAMERA_competitive_q": float(row.camera_competitive_FDR),
             "CAMERA_significant_at_FDR_05": bool(float(row.camera_competitive_FDR) < .05),
             "fry_selfcontained_direction": selfcontained,
             "fry_selfcontained_q": float(row.fry_selfcontained_FDR),
             "fry_significant_at_FDR_05": bool(float(row.fry_selfcontained_FDR) < .05),
             "source_original_regional_gene_count": int(row.n_source_score_genes_covered),
             "source_original_camera_gene_count": int(row.n_camera_tested_genes),
             "direction_discordant": bool((contrast > 0) != (competitive == "Up")),
             "filters_same_MTG_donors_and_normalization": True,
             "cellular_senescence_or_functional_marker_proven": False}
    if not source_receipt.get("raw_source_crosswalk_checked") or not source_receipt.get(
            "historical_control", {}).get("mtg_filtered_score_reproduced_exact_tolerance"):
        raise ValueError("Historical source/MTG gene universe crosswalk not verified")
    report = f"""# SenMayo gene-filter sensitivity and enrichment estimands

## Methods — matched-donor gene-filter sensitivity

The original SEA-AD middle temporal gyrus (MTG) pseudobulk UMI counts were
aggregated into paired Micro-PVM_3 (M3) and all-other Micro-PVM samples for
{int(row.n_original_paired_donors)} unique donors. No new donors or measured genes were
introduced. We compared three *fixed*, source-derived SenMayo gene universes:
(i) all measured MTG genes with nonzero pooled variance, (ii) the original
multi-region expression filter reconstructed from the unmodified donor-region
UMI cache and the documented per-state nucleus thresholds, and (iii) the
filterByExpr-tested genes in the original paired-donor edgeR quasi-likelihood
result. Original donor identity, raw UMI values and gene membership were
cross-checked between the multi-region and MTG processing paths. Within the
identical MTG sample universe, each library was converted to log2(1 + CPM),
each gene was z-standardized across the *same {2*n_donors} MTG libraries*, and its
signature score was the arithmetic mean over eligible SenMayo genes. The
primary effect is the mean of within-donor M3-minus-other scores. Two-sided
paired Wilcoxon p values, paired t confidence intervals and Benjamini–Hochberg
q values across the three correlated sensitivity contrasts were reported.
We did not compare historical source-discovery analysis effects directly with this common-scale
sensitivity because source-discovery analysis standardized genes using a ten-region source population.

## Methods — three different statistical null hypotheses

The paired signature test asks whether the *donor-average* M3-minus-other
standardized expression score differs from zero. In contrast, CAMERA, applied
to the original paired donor design (voom with fixed inter-gene correlation
0.01), tests whether the gene-set statistics are more extreme in a direction
than the transcriptome-background statistics (a **competitive** null). Its
`Direction` field is not the sign of the mean donor signature score. The
self-contained limma `fry` test asks whether the gene set as a whole shows
evidence of differential expression under the paired linear-model contrast,
without requiring that it be more regulated than the rest of the genome. Its
direction is also a model-statistic summary, not a mean score on the z scale.
The two-sided gene-set tests and within-donor average therefore assess
non-equivalent hypotheses, and neither tests permanent cell-cycle arrest or
senescence-specific protein phenotypes.

## Results — comparable MTG scores by gene filter

{chr(10).join(table)}

The original source-discovery analysis *multi-region-scaled* SenMayo mean was {contrast:+.4f} (paired
signature BH q={float(row.paired_score_BH_FDR):.3g}), based on
{int(row.n_source_score_genes_covered)} genes. It is supplied for provenance,
**not** presented as an effect on the MTG-only scale. Its original gene count
must not be conflated with the {int(row.n_camera_tested_genes)} genes used by
edgeR/CAMERA. The common-scale table above isolates the gene-filter effect.

## Discussion — interpretation of the directional disagreement

CAMERA reported `{competitive}` (competitive BH q=
{float(row.camera_competitive_FDR):.3g}; statistically
{'significant' if float(row.camera_competitive_FDR) < .05 else 'not significant'} at FDR 0.05),
whereas the original donor-averaged SenMayo effect was {contrast:+.4f}.
The self-contained fry result was `{selfcontained}` (BH q=
{float(row.fry_selfcontained_FDR):.3g}). This is **not evidence that M3 is
globally senescent**, nor does it prove an error in the paired score: CAMERA
compares the distribution of gene-level test statistics with an explicit
background, fry tests gene-set differential expression, and donor averaging
weights each retained gene equally after per-gene standardization. Their
directions can disagree when gene effects, statistical precision and
background expression differ. The CAMERA result should never be described as
significant SenMayo up-regulation when its corrected q value exceeds 0.05.

The common-scale sensitivity changes only the **eligibility of genes**, not
donor identities, raw counts or normalization. Any changes in effect size
between the three rows therefore quantify filtering sensitivity, while
remaining exploratory and correlated. Gene-set overlap with DAM19 and
distinct pathology-associated activation programs must be considered before
attributing an RNA score to replicative senescence. No functional, protein or
spatial same-cell confirmation of senescence is claimed.

## Method references

- Wu D, Smyth GK. CAMERA: a competitive gene set test accounting for
  inter-gene correlation. *Nucleic Acids Research* 2012;40:e133.
  https://doi.org/10.1093/nar/gks461
- limma Bioconductor manual: `camera` (competitive) and `fry`
  (self-contained): https://bioconductor.org/packages/release/bioc/manuals/limma/man/limma.pdf

Generated exclusively from successful original-data analysis outputs; review
text placement and citations within the final manuscript before submission.
"""
    return audit, report


def main() -> None:
    needed = [CAMERA_AUDIT, FILTER_SUMMARY, FILTER_PROVENANCE]
    missing = [str(x.relative_to(ROOT)) for x in needed if not x.is_file()]
    if missing:
        raise FileNotFoundError("Real source analysis not finished: " + ", ".join(missing))
    audit, report = evidence_summary(
        pd.read_csv(CAMERA_AUDIT), pd.read_csv(FILTER_SUMMARY),
        json.loads(FILTER_PROVENANCE.read_text()))
    REPORTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "senmayo_enrichment_estimand_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n")
    (REPORTS / "senmayo_methods_discussion.md").write_text(report)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
