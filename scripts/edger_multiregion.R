#!/usr/bin/env Rscript
# Optional Bioconductor edgeR quasi-likelihood reanalysis of genuine donor UMIs.
# This R stage is NOT needed for the validated Python results; run it on a
# workstation with Bioconductor edgeR + statmod installed. Never invent an
# edgeR result if its software or raw count inputs are unavailable.
suppressPackageStartupMessages(library(edgeR))
source_file <- "data/processed/seaad_MTG_raw_UMIs.tsv.gz"
metadata_file <- "results/seaad_micro_donor_region_metadata.csv"
if (!file.exists(source_file) || !file.exists(metadata_file)) {
  stop("Run make seaad first to reconstruct original donor pseudobulk counts")
}
clinical <- read.csv(metadata_file, check.names=FALSE)
clinical <- clinical[clinical$region == "MTG", , drop=FALSE]
counts <- read.delim(gzfile(source_file), check.names=FALSE,
                     row.names=1, stringsAsFactors=FALSE)
counts <- as.matrix(counts)
if (ncol(counts) != 84L || nrow(counts) != 36601L) stop("Original MTG matrix dimensions changed")
if (any(!is.finite(counts)) || any(counts < 0) || any(counts != round(counts))) {
  stop("Source counts are not intact raw nonnegative UMI integers")
}
clinical <- clinical[match(colnames(counts), clinical$donor), , drop=FALSE]
if (anyNA(clinical$donor) || anyDuplicated(clinical$donor) ||
    !identical(as.character(clinical$donor), colnames(counts))) {
  stop("Refusing donor–count mismatch")
}
clinical$sex <- factor(clinical$sex)
clinical$age_centered <- clinical$age - mean(clinical$age)
design <- model.matrix(~ adnc_numeric + age_centered + sex, data=clinical)
if (qr(design)$rank != ncol(design)) stop("Original biological design is nonidentifiable")
y <- DGEList(counts=counts)
keep <- filterByExpr(y, design=design)
if (sum(keep) < 15000L) stop("Unexpected scarcity of expressed original genes")
y <- y[keep, , keep.lib.sizes=FALSE]
y <- calcNormFactors(y, method="TMM")
y <- estimateDisp(y, design, robust=TRUE)
fit <- glmQLFit(y, design, robust=TRUE)
q <- glmQLFTest(fit, coef="adnc_numeric")
table <- topTags(q, n=Inf, sort.by="PValue")$table
table$gene <- rownames(table)
outfile <- "results/seaad_MTG_edger_QLF.csv.gz"
connection <- gzfile(outfile, open="wt")
write.csv(table, connection, row.names=FALSE)
close(connection)
report <- c(
  "# Optional Bioconductor edgeR quasi-likelihood verification",
  "", paste("Donors:", ncol(y)), paste("Tested genes:", nrow(y)),
  paste("FDR < 0.05 genes:", sum(table$FDR < 0.05, na.rm=TRUE)),
  paste("edgeR:", as.character(packageVersion("edgeR"))),
  "Source: donor×MTG original SEA-AD gene UMIs; TMM + QL F-test",
  "No repeated nuclei or regions were treated as independent biological samples.")
writeLines(report, "reports/seaad_edger_optional_execution.md")
message("OPTIONAL edgeR completed: ", nrow(y), " genes; ",
        sum(table$FDR < 0.05, na.rm=TRUE), " q<0.05")
