# Disease-associated and senescence-associated transcriptional programs in Alzheimer’s disease

Analysis code for donor-aware comparisons of myeloid transcription, neuropathology, independent human microglial atlases and complementary spatial and protein measurements.

## Reproduce the analyses

Requirements: Linux or macOS with Bash, GNU Make, Conda, internet access and sufficient disk space and memory for large public sequencing datasets. Run from a fresh checkout.

```bash
conda env create -f environment.yml
conda activate geroscience-ad
bash run_full_rerun.sh
```

The runner downloads and verifies public source assets, executes Python and R analyses sequentially, regenerates atlas age sensitivities and endpoint tables, runs unit tests and strict scientific validation, and records input/output hashes and resolved software environments. A failed command terminates the run. `bash run_full_rerun.sh resume` deliberately reuses existing assets/results and is not equivalent to a clean run.

```bash
make unit-tests
make -n full-pipeline ATLAS_TIER=frozen ATLAS_SUBTYPE_COLUMN=subtype
```

Data-dependent tests skip when source assets are absent; strict validation after execution is required. Inspect `logs/`, `results/`, `review_outputs/`, `reports/` and `figures/`. Models are fitted from the original source inputs and stored in `models/`. The source package does not distribute biological datasets, prior analysis outputs, fitted models or execution receipts.

## Methods and data

See `protocol.md` for analytical definitions, source cohorts, retrospective analysis choices and limitations. Source accessions, URLs, publisher dataset identifiers and checksums are specified in the download scripts. Preserve the original source licences and access conditions. The independent donor is the biological replicate wherever donor identities are available. Transcriptomic signatures do not establish cellular senescence or cross-platform state equivalence. The stimulation donor-label crosswalk remains unresolved.

The explicit atlas age models compare source/sex adjustment, the same exact-age subset without age adjustment, continuous age adjustment, and categorical age adjustment. Top-coded ages are not treated as exact ages. Outputs are generated from `results/atlas_frozen_donor_composition.csv` by `review/recompute.py`.

## Reproducibility

Dependency pins, publisher source versions, model schema identifiers and historical intermediate/output keys are retained to preserve compatibility and provenance. The dependency specification is not a fully resolved cross-platform lock. The original public assets must remain accessible. Runtime manifests record the actual environment. The workflow does not automatically reproduce the manually curated manuscript and supplementary figure layout.

Verify the unchanged source archive with `sha256sum -c SHA256SUMS` (macOS: `shasum -a 256 -c SHA256SUMS`). Build a source-only archive with `python scripts/package_clean.py`.

Code licence: see `LICENSE`. Third-party data remain subject to their original terms.
