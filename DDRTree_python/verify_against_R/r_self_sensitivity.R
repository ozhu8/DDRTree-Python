# Does R's own DDRTree change when the input moves by ~1e-15 (rounding level)?
suppressMessages(library(DDRTree))
rd <- function(f) { m <- as.matrix(read.table(f, sep="\t")); dimnames(m) <- NULL; m }
set.seed(1)
cmp <- function(a, b) {
  s <- sign(colSums(a$W * b$W))
  c(Y = max(abs(a$Y * s - b$Y)) / max(abs(b$Y)),
    obj = max(abs(a$objective_vals - b$objective_vals)) / max(abs(b$objective_vals)))
}
nudge <- function(X) X * (1 + 1e-15 * matrix(rnorm(length(X)), nrow(X)))
X <- rd("data_big.tsv")
cat("big_50x300:      R vs R(nudged input):", signif(cmp(suppressWarnings(DDRTree(X)), suppressWarnings(DDRTree(nudge(X)))), 2), "\n")
X <- rd("data_ybranch.tsv"); f <- function(X) t(X)[, rev(seq_len(nrow(X)))]
cat("initial_method:  R vs R(nudged input):", signif(cmp(suppressWarnings(DDRTree(X, initial_method = f)), suppressWarnings(DDRTree(nudge(X), initial_method = f))), 2), "\n")
# singular values behind get_major_eigenvalue at the first iteration of the initial_method case
W <- pca_projection_R(X %*% t(X), 2); Z <- t(f(X)[, 1:2])
cat("initial_method:  top singular values of X - WZ at iteration 1:", signif(svd(X - W %*% Z)$d[1:3], 8), "\n")
