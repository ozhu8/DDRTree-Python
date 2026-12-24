# Python DDRTree vs the R package

The reference is R 4.6.2 with DDRTree built from GitHub (cole-trapnell-lab/DDRTree, commit a6e1c4a) and irlba 2.4.1.

## How to re-run

```
/opt/miniconda3/bin/python full_cases.py                    # writes test data + cases.json
PATH=/opt/miniconda3/envs/ddrtree_r/bin:$PATH Rscript full_run_r.R
/opt/miniconda3/bin/python full_compare.py                  # table below (full_compare_output.txt)
PATH=/opt/miniconda3/envs/ddrtree_r/bin:$PATH Rscript r_self_sensitivity.R
```

## What is checked

**DDRTree arguments:** each case runs R and Python on identical input.
- `dimensions` 2, 3, and equal to D
- `maxIter` 1, 2, 50
- `sigma` 1e-3, 0.1, 1
- `lambda` default, 1, 1000
- `param.gamma` 1, 10, 100
- `tol` 0, 1e-3, 0.1
- `ncenter` NULL, 3, 10, 20, 30, 50, N
- `verbose`
- `initial_method`, with and without extra arguments

**Datasets:**
- the R documentation examples
- full iris, which has duplicate rows
- a 3-branch dataset (20 × 120)
- Gaussian data
- 2-D data
- 50 × 300 clustered data
- data with 10 exactly duplicated samples

**Outputs compared:**
- `W`, `Z`, `Y`, `stree` (all weights), `X`, `R`, `Q`
- `objective_vals`, including the number of iterations

**Error cases:** `ncenter > N`, and an `initial_method` that returns too many columns.

**Helper functions:**
- `sqdist_R`
- both branches of `pca_projection_R`
- both branches of `get_major_eigenvalue`
- R's `kmeans` on its own, 9 datasets and k values

**Signs:** eigenvector signs are arbitrary, so each column of W, and the matching rows of Z and Y, is flipped to match R before comparing.

## Result
**Matches R to 1e-6 or better (most cases 1e-11 to 1e-16):** 36 checks.
- 24 DDRTree configurations: all outputs and iteration counts
- all 9 k-means tests
- `sqdist_R`
- full eigen `pca_projection_R`
- the norm branch of `get_major_eigenvalue`

**Same error message as R:** `ncenter > N`, `initial_method` returning too many columns, and `ncenter = N`. R's k-means rejects `ncenter = N`, and the port raises the same error.

**Differences, all explained:**

| Case | Difference | Reason |
|---|---|---|
| `dimensions = 1` | R stops with "Not a matrix"; Python runs | R bug: the one-column W is dropped to a plain vector |
| `pca_projection_R` / `get_major_eigenvalue`, irlba branch, 6 × 6 and 6 × 9 matrices | up to 50% | irlba hits its 1,000-iteration limit without converging (2nd singular value 20.347 vs the true 20.389). Python's exact SVD gives the true answer |
| `initial_method` | first objective value differs by 2e-5; all matrices match | with `initial_method`, Z doesn't come from W, so X − WZ depends on W's sign. irlba's sign is effectively random (matches LAPACK in 335 of 622 test vectors). Only affects the stopping rule |
| `big_50x300` | Y differs by 0.75% after iteration 3 | tree nodes collapse onto each other, so their distances are rounding noise (R 5.7e-14, Python 0.0) and the tree among them is arbitrary. R itself changes by the same 0.75% when its input moves by 1e-15 (`r_self_sensitivity.R`) |

## Bugs this check found in the earlier port (now fixed)
1. **Tie-breaking in the tree step.** Prim's minimum spanning tree broke ties differently from Boost's. It is now a line-by-line port of Boost's search, including its 4-ary heap.
2. **k-means method.** k-means was Lloyd's method; R uses Hartigan–Wong. It is now a line-by-line port of R's `kmns.f`, with R's errors and warnings.
3. **Centre selection.** The starting centres for `ncenter` used an approximate formula for R's `seq(1, N, length.out = K)`. R sets the last value exactly to N.
4. **`stree` diagonal.** `stree` now keeps R's (0, 0) root entry.
