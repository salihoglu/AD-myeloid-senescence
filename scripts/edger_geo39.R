#!/usr/bin/env Rscript
# Optional external GEO GSE260461 donor-level TMM/edgeR QL gene tests.
# Uses a declared, imperfect putative-microglia marker gate. Raw original
# source counts and donor metadata are maintained without nucleus replication.
suppressPackageStartupMessages(library(edgeR))
source_file <- "data/processed/GSE260461_microglia_gate_0p0_raw_UMIs.tsv.gz"
clinical_file <- "results/GSE260461_FANS_gate_donor_QC.csv"
if (!file.exists(source_file) || !file.exists(clinical_file)) {
  stop("Run make geo39 to prepare authentic donor-level GSE260461 UMI counts")
}
metadata <- read.csv(clinical_file, check.names=FALSE, stringsAsFactors=FALSE)
counts <- as.matrix(read.delim(gzfile(source_file), row.names=1, check.names=FALSE))
if (ncol(counts) != 39L || any(!is.finite(counts)) ||
    any(counts < 0) || any(counts != round(counts)) ||
    !identical(colnames(counts), as.character(metadata$gsm))) {
  stop("GEO donor matched original count dimensions or labels invalid")
}
if (sum(metadata$diagnosis == "AD") != 18L ||
    sum(metadata$diagnosis == "CTRL") != 21L) stop("Original group sizes changed")
if (any(metadata$putative_microglia_nuclei_gate_0.0 < 50L)) {
  stop("At least one donor has <50 putative microglial nuclei; redefine exclusions explicitly")
}
metadata$diagnosis <- factor(metadata$diagnosis, levels=c("CTRL", "AD"))
metadata$sex <- factor(metadata$sex)
metadata$age_centered <- metadata$age - mean(metadata$age)
design <- model.matrix(~ diagnosis + age_centered + sex + apoe_e4, data=metadata)
if (qr(design)$rank != ncol(design)) stop("Source age/sex/APOE donor design nonidentifiable")
y <- DGEList(counts=counts)
keep <- filterByExpr(y, design=design)
if (sum(keep) < 5000L) stop("Too few eligible genes from 39 source donors")
y <- y[keep, , keep.lib.sizes=FALSE]
y <- calcNormFactors(y)
y <- estimateDisp(y, design, robust=TRUE)
fit <- glmQLFit(y, design, robust=TRUE)
test <- glmQLFTest(fit, coef="diagnosisAD")
result <- topTags(test, n=Inf, sort.by="PValue")$table
result$gene <- rownames(result)
con <- gzfile("results/GSE260461_39donor_edger_QLF.csv.gz", "wt")
write.csv(result, con, row.names=FALSE)
close(con)
writeLines(c("# Executed GSE260461 edgeR original 39-donor QLF",
             paste("Donors:", ncol(y)), paste("Genes tested:", nrow(y)),
             paste("FDR < 0.05:", sum(result$FDR < .05)),
             paste("edgeR version:", as.character(packageVersion("edgeR"))),
             "Source gate is putative microglia based on RNA marker competition, not an official source taxonomy."),
           "reports/GSE260461_edger_execution.md")
message("Completed GSE260461 donor-level original GEO edgeR QLF")
