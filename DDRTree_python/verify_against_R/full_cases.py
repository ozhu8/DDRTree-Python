"""Shared test cases for the full Python-vs-R check (datasets + DDRTree arguments)."""
import json
import numpy as np
from sklearn.datasets import load_iris

rng = np.random.default_rng(7)
data = {}
data["iris_doc"] = load_iris().data[[0, 1, 51, 102]].T          # R doc example rows 1, 2, 52, 103
data["iris_full"] = load_iris().data.T                           # 4 x 150
t = rng.uniform(0, 1, 120); br = rng.integers(0, 3, 120)
dirs = np.array([[1, 0], [-.5, .87], [-.5, -.87]])
data["ybranch"] = ((t[:, None] * dirs[br]) @ rng.normal(size=(2, 20)) + 0.05 * rng.normal(size=(120, 20))).T
data["gauss"] = rng.normal(size=(8, 60))
data["lowdim"] = rng.normal(size=(2, 50))
data["big"] = rng.normal(size=(50, 300)) + np.repeat(rng.normal(size=(50, 3)) * 3, 100, axis=1)
dup = rng.normal(size=(5, 30))
data["duplicates"] = np.hstack([dup, dup[:, :10]])               # 10 exact duplicate samples

# name -> (dataset, arguments). null = R's NULL / Python None.
cases = {
    "defaults":            ("ybranch", {}),
    "doc_example_1":       ("iris_doc", dict(dimensions=2, maxIter=5, sigma=1e-2, lambda_=1, ncenter=3, param_gamma=10, tol=1e-2)),
    "doc_example_2":       ("iris_doc", dict(dimensions=2, maxIter=5, sigma=1e-3, lambda_=1, ncenter=None, param_gamma=10, tol=1e-2)),
    "iris_full":           ("iris_full", {}),
    "iris_full_ncenter20": ("iris_full", dict(ncenter=20)),
    "dimensions_1":        ("ybranch", dict(dimensions=1)),
    "dimensions_3":        ("ybranch", dict(dimensions=3)),
    "dimensions_eq_D":     ("lowdim", dict(dimensions=2)),
    "maxIter_1":           ("ybranch", dict(maxIter=1)),
    "maxIter_2":           ("ybranch", dict(maxIter=2)),
    "maxIter_50_tol_0":    ("ybranch", dict(maxIter=50, tol=0)),
    "sigma_0.1":           ("ybranch", dict(sigma=0.1)),
    "sigma_1":             ("ybranch", dict(sigma=1)),
    "lambda_1":            ("ybranch", dict(lambda_=1)),
    "lambda_1000":         ("ybranch", dict(lambda_=1000)),
    "gamma_1":             ("ybranch", dict(param_gamma=1)),
    "gamma_100":           ("ybranch", dict(param_gamma=100)),
    "tol_0.1":             ("ybranch", dict(tol=0.1)),
    "ncenter_10":          ("ybranch", dict(ncenter=10)),
    "ncenter_30":          ("ybranch", dict(ncenter=30)),
    "ncenter_eq_N":        ("ybranch", dict(ncenter=120)),
    "verbose":             ("ybranch", dict(verbose=True)),
    "initial_method":      ("ybranch", dict(initial_method="reverse_features")),
    "initial_method_args": ("ybranch", dict(initial_method="cols_from", start=3)),
    "gauss_dims3":         ("gauss", dict(dimensions=3, sigma=1e-2)),
    "big_50x300":          ("big", {}),
    "big_ncenter50":       ("big", dict(ncenter=50)),
    "duplicate_samples":   ("duplicates", {}),
}
# R kmeans(x, x[seq(1, N, length.out = k), ]) on samples (columns) of a dataset
kmeans_tests = [("iris_full", 3), ("iris_full", 20), ("iris_full", 2), ("ybranch", 7), ("ybranch", 30),
                ("big", 50), ("big", 4), ("gauss", 12), ("lowdim", 5)]

errors = {
    "ncenter_gt_N":        ("gauss", dict(ncenter=61)),
    "initial_too_wide":    ("gauss", dict(initial_method="too_wide")),
}

if __name__ == "__main__":
    for k, v in data.items():
        np.savetxt(f"data_{k}.tsv", v, delimiter="\t", fmt="%.17g")
    json.dump({"cases": cases, "errors": errors, "kmeans": kmeans_tests}, open("cases.json", "w"), indent=1)
    rng2 = np.random.default_rng(3)
    a, b = rng2.normal(size=(5, 7)), rng2.normal(size=(5, 9))
    M = rng2.normal(size=(6, 9)); C = M @ M.T
    for k, v in dict(fn_a=a, fn_b=b, fn_M=M, fn_C=C).items():
        np.savetxt(f"{k}.tsv", v, delimiter="\t", fmt="%.17g")
