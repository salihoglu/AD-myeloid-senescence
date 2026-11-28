#!/usr/bin/env Rscript
# Respect the user's fully functioning conda-managed edgeR/limma, even if
# BiocManager reports a *version-metadata* conflict with the conda R build.
# Only invoke Bioconductor's resolver if a required package is truly absent.
required <- c("edgeR", "limma", "locfit", "statmod")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly=TRUE)]
if (length(missing) > 0) {
  options(repos=c(CRAN="https://cloud.r-project.org"))
  if (!requireNamespace("BiocManager", quietly=TRUE))
    install.packages("BiocManager", quiet=TRUE)
  if (getRversion() >= "4.5" && getRversion() < "4.6") {
    BiocManager::install(version="3.22", ask=FALSE, update=FALSE)
  }
  bioc_missing <- intersect(missing, c("edgeR", "limma"))
  cran_missing <- setdiff(missing, bioc_missing)
  if (length(cran_missing)) install.packages(cran_missing, quiet=TRUE)
  if (length(bioc_missing))
    BiocManager::install(bioc_missing, ask=FALSE, update=FALSE)
}
stopifnot(all(vapply(required, requireNamespace, logical(1), quietly=TRUE)))
message("R/Bioconductor edgeR + limma + locfit + statmod ready")
