"""Cross-study overlay of ORIGINAL published GSE214979 peak–gene–TF links.

Read-only Excel streaming is deliberate: the publisher's Supplementary Tables
S5 and S6 have ~320k and ~60k rows. Microglial links originate in Anderson
et al. (2023), not in the SEA-AD discovery data. Overlaying M3 marker *genes*
does not prove that the source Micro-PVM_3 cell type exists in GSE214979.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from openpyxl import load_workbook

from geroscience.geo_validation import source_derived_m3_markers

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data/external"
RES = ROOT / "results"
FIG = ROOT / "figures"
REP = ROOT / "reports"

FILES = {
    "links": ("GSE214979_Anderson_TableS5_feature_links_mmc6.xlsx", "TableS5_Feature_Linkages"),
    "trios": ("GSE214979_Anderson_TableS6_TF_trios_mmc7.xlsx", "TableS6_trios"),
}


def source_gene_class(name: str, markers: dict[str, set[str]]) -> str | None:
    """Assign only genes in the *same* original 60-up / 60-down transfer sets."""
    matches = [key for key, genes in markers.items() if name in genes]
    if len(matches) > 1:
        raise ValueError(f"Overlapping positive/negative M3 marker programs: {name}")
    return matches[0] if matches else None


def stream_published_rows(file: Path, sheet: str):
    if not file.is_file():
        raise FileNotFoundError(f"Missing publisher supplementary data: {file}")
    workbook = load_workbook(file, read_only=True, data_only=True)
    try:
        worksheet = workbook[sheet]
        rows = worksheet.iter_rows(values_only=True)
        headers = [str(item) for item in next(rows)]
        if "gene" not in headers or "Microglia" not in headers or "group" not in headers:
            raise ValueError(f"Unexpected published table schema: {sheet}")
        for row in rows:
            yield dict(zip(headers, row))
    finally:
        workbook.close()


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    REP.mkdir(exist_ok=True)
    markers, transfer_status = source_derived_m3_markers()
    if set(markers) != {"SEAAD_M3_up_transferred", "SEAAD_M3_down_transferred"}:
        raise ValueError("Need original SEA-AD source-derived M3 up and down marker lists")
    audit = {"reference": "Anderson et al., Cell Genomics (2023), DOI:10.1016/j.xgen.2023.100263",
             "original_GEO": "GSE214979", "tables": "publisher Tables S5 feature links and S6 TF trios",
             "marker_source": "SEA-AD MTG paired M3 versus other, donor-level original UMI, 60 each",
             "marker_provenance": transfer_status,
             "limitations": "Cross-study original gene-set overlay; not direct M3 cell-state identity, motifs inferred in original publication, disease-region confounding in GSE214979"}
    links, trios = [], []
    total = Counter()
    linked_genes = set()

    for source_name, rows_out in (("links", links), ("trios", trios)):
        filename, sheet = FILES[source_name]
        for row in stream_published_rows(EXT / filename, sheet):
            total[source_name + "_all"] += 1
            if row["Microglia"] is not True:
                continue
            total[source_name + "_microglia"] += 1
            gene = str(row["gene"]).strip().upper()
            if source_name == "links":
                linked_genes.add(gene)
            gene_set = source_gene_class(gene, markers)
            if gene_set is None:
                continue
            total[source_name + "_M3_genes"] += 1
            if source_name == "links":
                rows_out.append({
                    "target_gene": gene, "M3_source_program": gene_set,
                    "published_peak_gene_link": row.get("link"), "chr": row.get("seqnames"),
                    "peak_start": row.get("start"), "peak_end": row.get("end"),
                    "published_link_group": row.get("group"),
                    "published_correlation_score": row.get("score"),
                    "original_celltype_Microglia": True,
                    "interpretation": "source-reported peak-gene link; not newly inferred in SEA-AD"})
            else:
                rows_out.append({
                    "target_gene": gene, "M3_source_program": gene_set,
                    "published_peak_gene_link": row.get("link"),
                    "transcription_factor": row.get("TF"),
                    "published_motif": row.get("motif"),
                    "published_peak": row.get("peak"),
                    "published_link_group": row.get("group"),
                    "reported_AD_sig": row.get("AD_sig"),
                    "reported_Ctrl_sig": row.get("Ctrl_sig"),
                    "original_celltype_Microglia": True,
                    "interpretation": "original published TF motif trio; no new binding validation"})

    if total["links_all"] != 319_905 or total["trios_all"] != 60_120:
        raise ValueError(f"Publisher source row count differs from documented release: {dict(total)}")
    if not links or not trios:
        raise ValueError("Published feature links/trios had no overlaps with source M3 markers")
    df_links, df_trios = pd.DataFrame(links), pd.DataFrame(trios)
    df_links.to_csv(RES / "GSE214979_published_M3_peak_gene_links.csv", index=False)
    df_trios.to_csv(RES / "GSE214979_published_M3_TF_motif_trios.csv", index=False)
    summary = (df_trios.groupby(["transcription_factor", "M3_source_program", "published_link_group"],
                                dropna=False, observed=True)
               .agg(n_original_trios=("target_gene", "size"),
                    unique_marker_targets=("target_gene", "nunique"),
                    unique_original_peaks=("published_peak", "nunique"))
               .reset_index()
               .sort_values(["n_original_trios", "transcription_factor"], ascending=[False, True]))
    summary.to_csv(RES / "GSE214979_published_M3_TF_summary.csv", index=False)

    tf_count = df_trios.transcription_factor.value_counts().head(15).sort_values()
    fig, ax = plt.subplots(figsize=(7.8, 5.5))
    ax.barh(tf_count.index.astype(str), tf_count.to_numpy(), color="#447e99")
    ax.set_xlabel("Published microglial peak–gene–TF trios overlapping SEA-AD M3 markers")
    ax.set_title("Published GSE214979 regulatory evidence: cross-study gene overlap")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(FIG / "Fig19_GSE214979_published_M3_TF_trios.pdf")
    fig.savefig(FIG / "Fig19_GSE214979_published_M3_TF_trios.png", dpi=220)
    plt.close(fig)
    audit.update({"source_all_link_rows": total["links_all"],
                  "source_all_trio_rows": total["trios_all"],
                  "source_microglia_link_rows": total["links_microglia"],
                  "source_microglia_trio_rows": total["trios_microglia"],
                  "source_microglia_link_genes": len(linked_genes),
                  "overlapping_M3_marker_link_rows": len(links),
                  "overlapping_M3_marker_trio_rows": len(trios),
                  "overlapping_M3_marker_link_genes": df_links.target_gene.nunique(),
                  "overlapping_M3_marker_trio_genes": df_trios.target_gene.nunique(),
                  "top_TFs_by_original_trio_count": tf_count.sort_values(ascending=False).head(10).to_dict()})
    (RES / "GSE214979_regulatory_source_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (REP / "GSE214979_published_regulatory.md").write_text(
        "# Original, published GSE214979 peak–gene links and motif trios\n\n"
        f"Full original publisher Table S5: {total['links_all']:,} links; "
        f"Table S6: {total['trios_all']:,} TF/peak/gene trios. "
        f"There are {total['links_microglia']:,} original microglial feature links and "
        f"{total['trios_microglia']:,} original microglial trios. "
        f"Overlaying **exactly** the original SEA-AD discovery 60 up / 60 down transported markers yielded "
        f"{len(links):,} peak–gene links and {len(trios):,} source TF trios, "
        f"covering {df_trios.target_gene.nunique()} unique source M3 marker genes in trios.\n\n"
        "These links and TF motif annotations were generated in **Anderson et al.** in GSE214979, "
        "not newly fitted with the SEA-AD donor data. Such source-derived regulatory links are "
        "hypothesis-generating support for candidate TFs **at the gene level**, and do not establish "
        "that the original GSE214979 cells are SEA-AD Micro-PVM_3 or that TF binding occurs "
        "in that state. Furthermore GSE214979 disease status is confounded with BA9/BA46 tissue "
        "source, as described in multiregion analysis. No causal, cell-state-specific or disease-specific "
        "regulatory conclusion can be made from this overlap.\n\n"
        "Original publication: doi:10.1016/j.xgen.2023.100263; Tables S5 and S6, "
        "publisher direct source files pinned by SHA256 in `data/independent_source_manifest.json`.\n")
    print(f"source-discovery analysis GSE214979 published regulatory: {total['links_all']:,} links, "
          f"{total['trios_all']:,} trios; M3 marker overlap {len(links)} links/{len(trios)} trios")


if __name__ == "__main__":
    main()
