"""Write verified curated gene-set references for exact R edgeR CAMERA test."""
from __future__ import annotations

import pandas as pd
from geroscience.analysis import ROOT
from geroscience.source_signatures import programs


def main():
    out = ROOT / "data/processed/edger_reference_genes.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"signature": name, "gene": gene}
            for name, values in programs().items()
            for gene in sorted(values)]
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Original evidence-backed reference genes: {len(rows)} entries -> {out}")


if __name__ == "__main__":
    main()
