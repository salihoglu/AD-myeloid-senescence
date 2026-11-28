#!/usr/bin/env Rscript
# Robust, paired-by-ORIGINAL-DONOR edgeR QL differential gene expression.
# This stage must be executed on an R/Bioconductor-equipped host; Python
# gene-level t-test markers are exploratory until this QL result is obtained.
suppressPackageStartupMessages(library(edgeR))
src <- "data/processed/seaad_MTG_M3_other_raw_UMIs.tsv.gz"
meta_file <- "results/seaad_MTG_M3_other_design.csv"
if (!file.exists(src) || !file.exists(meta_file)) {
  stop("Run make state to regenerate genuine MTG donor-paired source UMIs")
}
metadata <- read.csv(meta_file, stringsAsFactors=FALSE)
counts <- as.matrix(read.delim(gzfile(src), check.names=FALSE, row.names=1))
if (nrow(counts) != 36601L || any(!is.finite(counts)) ||
    any(counts < 0) || any(counts != round(counts))) {
  stop("Original unmodified source counts are not all nonnegative integer UMIs")
}
if (anyDuplicated(metadata$sample_id) || anyDuplicated(colnames(counts)) ||
    !identical(colnames(counts), metadata$sample_id) ||
    !identical(metadata$region, rep("MTG", nrow(metadata))) ||
    any(table(metadata$donor) != 2L)) {
  stop("Paired original source donor/sample/brain region alignment is invalid")
}
metadata$donor <- factor(metadata$donor)
metadata$state_class <- factor(metadata$state_class, levels=c("Other", "M3"))
design <- model.matrix(~ donor + state_class, data=metadata)
if (qr(design)$rank != ncol(design)) stop("Rank deficient donor paired design")
y <- DGEList(counts=counts)
keep <- filterByExpr(y, design=design)
if (sum(keep) < 5000L) stop("Unexpectedly few authentic expressed genes")
y <- y[keep, , keep.lib.sizes=FALSE]
y <- calcNormFactors(y, method="TMM")
y <- estimateDisp(y, design, robust=TRUE)
fit <- glmQLFit(y, design, robust=TRUE)
test <- glmQLFTest(fit, coef="state_classM3")
out <- topTags(test, n=Inf, sort.by="PValue")$table
out$gene <- rownames(out)
con <- gzfile("results/MTG_M3_vs_other_edger_QLF.csv.gz", "wt")
write.csv(out, con, row.names=FALSE)
close(con)
writeLines(c(
  "# edgeR quasi-likelihood paired original-donor Micro-PVM_3 contrast",
  paste("Independent original donors:", nlevels(metadata$donor)),
  paste("Input samples (paired donor M3/Other):", ncol(y)),
  paste("Tested genes:", nrow(y)),
  paste("Genes with BH FDR < 0.05:", sum(out$FDR < 0.05)),
  paste("Bioconductor edgeR version:", as.character(packageVersion("edgeR"))),
  "Design: ~ donor + state_class; TMM factors, robust QL F-test.",
  "These data cannot establish senescence or cell identity without functional validation."
), "reports/edger_QLF_execution.md")
message("source-discovery analysis genuine donor-paired edgeR QLF complete: ", nrow(y), " features")
