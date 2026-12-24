suppressMessages({library(DDRTree); library(jsonlite)})
rd <- function(f) { m <- as.matrix(read.table(f, sep="\t")); dimnames(m) <- NULL; m }
init <- list(
  reverse_features = function(X) t(X)[, rev(seq_len(nrow(X)))],
  cols_from = function(X, start) t(X)[, start:nrow(X)],
  too_wide = function(X) cbind(t(X), t(X)))
cfg <- fromJSON("cases.json", simplifyVector = FALSE)
run <- function(ds, a) {
  X <- rd(paste0("data_", ds, ".tsv"))
  args <- list(X = X)
  for (n in names(a)) {
    v <- a[[n]]
    rn <- switch(n, lambda_ = "lambda", param_gamma = "param.gamma", n)
    if (n == "initial_method") v <- init[[v]]
    args[rn] <- list(v)          # keeps NULL values
  }
  do.call(DDRTree, args)
}
out <- list()
for (nm in names(cfg$cases)) {
  cs <- cfg$cases[[nm]]
  r <- tryCatch(suppressWarnings(if (nm == "verbose") { capture.output(x <- run(cs[[1]], cs[[2]])); x } else run(cs[[1]], cs[[2]])), error = function(e) conditionMessage(e))
  if (is.character(r)) { cat(nm, "R ERROR:", r, "\n"); out$r_failed[[nm]] <- r; next }
  out$cases[[nm]] <- list(W = r$W, Z = r$Z, Y = r$Y, stree = as.matrix(r$stree), X = r$X,
                          R = r$R, Q = r$Q, obj = r$objective_vals)
}
for (nm in names(cfg$errors)) {
  cs <- cfg$errors[[nm]]
  out$errors[[nm]] <- tryCatch({ run(cs[[1]], cs[[2]]); "no error" }, error = function(e) conditionMessage(e))
}
for (t in cfg$kmeans) {
  x <- t(rd(paste0("data_", t[[1]], ".tsv"))); k <- t[[2]]
  km <- suppressWarnings(kmeans(x, x[seq(1, nrow(x), length.out = k), , drop = FALSE]))
  out$kmeans[[paste0(t[[1]], "_k", k)]] <- list(centers = unname(km$centers), iter = km$iter, ifault = km$ifault)
}
a <- rd("fn_a.tsv"); b <- rd("fn_b.tsv"); M <- rd("fn_M.tsv"); C <- rd("fn_C.tsv")
out$functions <- suppressWarnings(list(
  sqdist = sqdist_R(a, b),
  pca_full = pca_projection_R(C, 6), pca_full_L2_of_6 = pca_projection_R(C, 2),
  pca_irlba = pca_projection_R(M %*% t(M) + 0, 3),
  eig_norm = get_major_eigenvalue(M, 6), eig_irlba = get_major_eigenvalue(M, 2)))
write_json(out, "r_full.json", digits = NA, matrix = "rowmajor", auto_unbox = TRUE)
cat("R done\n")
