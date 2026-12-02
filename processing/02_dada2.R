# Step 2: DADA2 -> ASV table + SILVA 138.2 taxonomy for one dataset.
# Usage: Rscript 02_dada2.R <processed/ACC dir> <ref dir>
# Reads params.json + manifest.tsv written by 01_prep_reads.py. Each stage saves an .rds checkpoint,
# so an interrupted run resumes at the last finished stage.

suppressPackageStartupMessages({ library(dada2); library(jsonlite) })
args   <- commandArgs(trailingOnly = TRUE)
outdir <- args[1]; refdir <- args[2]
p      <- fromJSON(file.path(outdir, "params.json"))
man    <- read.delim(file.path(outdir, "manifest.tsv"), stringsAsFactors = FALSE, colClasses = "character")
paired <- p$mode == "paired"
ck     <- function(name) file.path(outdir, paste0(name, ".rds"))
say    <- function(...) cat(format(Sys.time(), "%H:%M:%S"), basename(outdir), ..., "\n")
set.seed(100)
# filterAndTrim and removeBimeraDenovo fork one process per worker, each holding its own copy of the
# data; with 16 workers the 1,564-sample infant set ran out of memory. Cap forked workers (default 4).
# learnErrors/dada use threads inside one process, so they still use every core.
nfork <- as.integer(Sys.getenv("CF16S_FORK_WORKERS", "4"))

dada_extra <- if (isTRUE(p$is454)) list(HOMOPOLYMER_GAP_PENALTY = -1, BAND_SIZE = 32) else list()

# Error model for binned qualities (NovaSeq: Q 2/11/25/37). Standard loess fit, then forced to be
# non-increasing in quality; without this DADA2's default fit is unreliable on 4 quality levels.
binnedErrfun <- function(trans) {
  qq  <- as.numeric(colnames(trans))
  est <- matrix(0, nrow = 0, ncol = length(qq))
  for (nti in c("A", "C", "G", "T")) for (ntj in c("A", "C", "G", "T")) if (nti != ntj) {
    errs <- trans[paste0(nti, "2", ntj), ]
    tot  <- colSums(trans[paste0(nti, "2", c("A", "C", "G", "T")), ])
    df   <- data.frame(q = qq, rlogp = log10((errs + 1) / tot), w = log10(tot))[tot > 0, ]
    fit  <- loess(rlogp ~ q, df, weights = w, span = 2, degree = if (nrow(df) < 6) 1 else 2)
    pred <- predict(fit, qq)
    ok   <- which(!is.na(pred))
    pred[seq_along(pred) > max(ok)] <- pred[[max(ok)]]
    pred[seq_along(pred) < min(ok)] <- pred[[min(ok)]]
    est  <- rbind(est, 10^pred)
  }
  est[est > 0.25] <- 0.25; est[est < 1e-7] <- 1e-7
  est <- t(apply(est, 1, function(x) { for (i in seq_along(x)[-1]) x[i] <- min(x[i], x[i - 1]); x }))
  err <- rbind(1 - colSums(est[1:3, ]), est[1:3, ],
               est[4, ], 1 - colSums(est[4:6, ]), est[5:6, ],
               est[7:8, ], 1 - colSums(est[7:9, ]), est[9, ],
               est[10:12, ], 1 - colSums(est[10:12, ]))
  rownames(err) <- paste0(rep(c("A", "C", "G", "T"), each = 4), "2", c("A", "C", "G", "T"))
  colnames(err) <- colnames(trans)
  err
}
errfun <- if (isTRUE(p$binned)) binnedErrfun else loessErrfun

# ---- 1. filter + trim ---------------------------------------------------------------------------
fdir  <- file.path(outdir, "filtered"); dir.create(fdir, showWarnings = FALSE)
filtF <- file.path(fdir, paste0(man$sample, "_F.fq.gz"))
filtR <- file.path(fdir, paste0(man$sample, "_R.fq.gz"))
if (!file.exists(ck("filter"))) {
  say("filtering", nrow(man), "samples")
  out <- if (paired) {
    filterAndTrim(man$fwd, filtF, man$rev, filtR, truncLen = p$truncLen, maxEE = p$maxEE,
                  maxN = 0, truncQ = 2, rm.phix = TRUE, compress = TRUE, multithread = nfork)
  } else {
    filterAndTrim(man$fwd, filtF, truncLen = p$truncLen[1], maxEE = p$maxEE[1],
                  maxN = 0, truncQ = 2, rm.phix = TRUE, compress = TRUE, multithread = nfork)
  }
  rownames(out) <- man$sample
  saveRDS(out, ck("filter"))
}
out  <- readRDS(ck("filter"))
keep <- file.exists(filtF) & (!paired | file.exists(filtR)) & out[, 2] > 0
say("kept", sum(keep), "of", length(keep), "samples after filtering; median reads in/out:",
    median(out[, 1]), "/", median(out[, 2]))
smp <- man$sample[keep]; filtF <- filtF[keep]; filtR <- filtR[keep]
names(filtF) <- smp; names(filtR) <- smp

# ---- 2. error models ----------------------------------------------------------------------------
if (!file.exists(ck("err"))) {
  say("learning error rates")
  learn <- function(f) do.call(learnErrors, c(list(f, multithread = TRUE, randomize = TRUE,
                               errorEstimationFunction = errfun), dada_extra))
  errs <- list(F = learn(filtF), R = if (paired) learn(filtR) else NULL)
  saveRDS(errs, ck("err"))
  pdf(file.path(outdir, "error_profiles.pdf")); print(plotErrors(errs$F, nominalQ = TRUE))
  if (paired) print(plotErrors(errs$R, nominalQ = TRUE)); invisible(dev.off())
}
errs <- readRDS(ck("err"))

# ---- 3. denoise (pseudo-pooling helps detect low-abundance taxa such as minority SA) -------------
if (!file.exists(ck("dada"))) {
  say("denoising")
  dd <- function(f, e) do.call(dada, c(list(f, err = e, pool = "pseudo", multithread = TRUE), dada_extra))
  ddF <- dd(filtF, errs$F); if (length(smp) == 1) ddF <- setNames(list(ddF), smp)
  ddR <- NULL
  if (paired) { ddR <- dd(filtR, errs$R); if (length(smp) == 1) ddR <- setNames(list(ddR), smp) }
  saveRDS(list(F = ddF, R = ddR), ck("dada"))
  rm(ddF, ddR); invisible(gc())
}

# ---- 4. merge, sequence table, chimeras -----------------------------------------------------------
# Memory-lean: the denoising results are loaded only if this stage still has to run, samples are merged
# one at a time, and each sample's denoising objects are freed right after it is merged. (Merging all
# 1,564 infant samples in one call ran out of memory.)
if (!file.exists(ck("seqtab"))) {
  say("merging / removing chimeras")
  dds  <- readRDS(ck("dada"))
  getN <- function(x) sum(getUniques(x))
  nF <- sapply(dds$F, getN)
  nR <- if (paired) sapply(dds$R, getN) else NULL
  if (paired) {
    mg <- vector("list", length(smp)); names(mg) <- smp
    for (k in seq_along(smp)) {
      m <- mergePairs(dds$F[[k]], filtF[[k]], dds$R[[k]], filtR[[k]], minOverlap = p$minOverlap)
      mg[[k]] <- m[, c("sequence", "abundance")]
      dds$F[k] <- list(NULL); dds$R[k] <- list(NULL)          # free as we go (keeps list length)
      if (k %% 100 == 0) { invisible(gc()); say("  merged", k, "of", length(smp)) }
    }
    rm(dds); invisible(gc())
    nM <- sapply(mg, function(x) sum(x$abundance))
    st <- makeSequenceTable(mg); rm(mg); invisible(gc())
  } else {
    st <- makeSequenceTable(dds$F); rm(dds); invisible(gc())
    nM <- NULL
  }
  rownames(st) <- smp
  say("sequence table:", nrow(st), "samples x", ncol(st), "sequences; removing chimeras")
  nochim <- removeBimeraDenovo(st, method = "consensus", multithread = nfork)
  track <- data.frame(sample = man$sample, input = out[, 1], filtered = out[, 2],
                      denoisedF = NA, denoisedR = NA, merged = NA, nonchim = NA)
  i <- match(smp, track$sample)
  track$denoisedF[i] <- nF
  if (paired) { track$denoisedR[i] <- nR; track$merged[i] <- nM }
  track$nonchim[i] <- rowSums(nochim)
  write.csv(track, file.path(outdir, "read_tracking.csv"), row.names = FALSE)
  say("chimeras removed:", round(100 * (1 - sum(nochim) / sum(st)), 1), "% of reads;",
      ncol(nochim), "ASVs")
  saveRDS(nochim, ck("seqtab"))
}
nochim <- readRDS(ck("seqtab"))

# ---- 5. taxonomy -------------------------------------------------------------------------------
# Chunked: DADA2 builds a k-mer table for every query sequence at once, so 130k infant ASVs in one
# call ran out of memory. Chunks of 10,000 keep memory at the level the smaller datasets used, and
# each chunk is saved, so an interruption loses at most one chunk.
if (!file.exists(ck("taxa"))) {
  tryRC  <- isTRUE(p$tryRC)
  seqs   <- colnames(nochim)
  csize  <- as.integer(Sys.getenv("CF16S_TAX_CHUNK", "10000"))
  chunks <- split(seqs, ceiling(seq_along(seqs) / csize))
  tdir   <- file.path(outdir, "taxa_chunks"); dir.create(tdir, showWarnings = FALSE)
  cf     <- function(j) file.path(tdir, sprintf("chunk_%03d_of_%03d.rds", j, length(chunks)))
  say("assigning taxonomy (SILVA 138.2):", length(seqs), "ASVs in", length(chunks), "chunk(s)")
  for (j in seq_along(chunks)) {
    if (file.exists(cf(j))) next
    tx <- assignTaxonomy(chunks[[j]], file.path(refdir, "silva_nr99_v138.2_toGenus_trainset.fa.gz"),
                         multithread = TRUE, tryRC = tryRC)
    tx <- addSpecies(tx, file.path(refdir, "silva_v138.2_assignSpecies.fa.gz"),
                     allowMultiple = TRUE, tryRC = tryRC)
    saveRDS(tx, cf(j)); rm(tx); invisible(gc())
    say("  taxonomy chunk", j, "of", length(chunks), "done")
  }
  tax <- do.call(rbind, lapply(seq_along(chunks), function(j) readRDS(cf(j))))
  stopifnot(nrow(tax) == length(seqs), all(rownames(tax) == seqs))
  saveRDS(tax, ck("taxa"))
}
tax <- readRDS(ck("taxa"))

# ---- 6. plain-text outputs ----------------------------------------------------------------------
# Counts are written in long format (sample, asv, count; non-zero entries only). A wide table would
# be 1,564 x 130,627 columns for the infant set.
ids <- paste0("ASV", seq_len(ncol(nochim)))
nz  <- which(nochim > 0, arr.ind = TRUE)
long <- data.frame(sample = rownames(nochim)[nz[, 1]], asv = ids[nz[, 2]], count = nochim[nz])
write.csv(long, gzfile(file.path(outdir, "asv_counts_long.csv.gz")), row.names = FALSE)
rm(long, nz); invisible(gc())
taxdf <- data.frame(asv = ids, sequence = colnames(nochim), tax[colnames(nochim), , drop = FALSE],
                    row.names = NULL, check.names = FALSE)
write.csv(taxdf, file.path(outdir, "asv_taxonomy.csv"), row.names = FALSE)
file.create(file.path(outdir, ".dada2.done"))
say("done:", nrow(nochim), "samples x", ncol(nochim), "ASVs")
