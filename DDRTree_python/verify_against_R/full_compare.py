"""Compare every DDRTree output, argument and helper function with the R package.

Run after full_cases.py and full_run_r.R. Signs of eigenvectors are arbitrary,
so each W column (and the matching Z/Y row) is flipped to match R first.
"""
import contextlib, io, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import ddrtree as dd
from full_cases import cases, errors, kmeans_tests

R = json.load(open("r_full.json"))
A = lambda x: np.atleast_2d(np.array(x, dtype=float))
rd = lambda f: np.atleast_2d(np.loadtxt(f, delimiter="\t"))
init = {
    "reverse_features": lambda X: X.T[:, ::-1],
    "cols_from": lambda X, start: X.T[:, start - 1:],
    "too_wide": lambda X: np.hstack([X.T, X.T]),
}
TOL = 1e-6

def rel(p, r):
    p, r = np.asarray(p, float), np.asarray(r, float)
    if p.shape != r.shape:
        return np.inf
    return np.max(np.abs(p - r)) / max(np.max(np.abs(r)), 1e-12)

def run(ds, args):
    args = dict(args)
    if "initial_method" in args:
        args["initial_method"] = init[args["initial_method"]]
    X = rd(f"data_{ds}.tsv")
    with contextlib.redirect_stdout(io.StringIO()):
        return dd.DDRTree(X, **args)

rows, worst_fail = [], []
for name, (ds, args) in cases.items():
    if name in R.get("r_failed", {}):
        try:
            p = run(ds, args)
            rows.append((name, f"R itself fails ({R['r_failed'][name]}); Python runs (W {p['W'].shape}, Z {p['Z'].shape})"))
        except Exception as e:
            rows.append((name, f"R fails; Python fails too: {e}"))
        continue
    r = R["cases"][name]; p = run(ds, args)
    Wr = A(r["W"]).reshape(p["W"].shape)
    s = np.sign((p["W"] * Wr).sum(axis=0)); s[s == 0] = 1
    errs = {
        "W": rel(p["W"] * s, Wr),
        "Z": rel(p["Z"] * s[:, None], A(r["Z"])),
        "Y": rel(p["Y"] * s[:, None], A(r["Y"])),
        "stree": rel(p["stree"].toarray(), A(r["stree"])),
        "X": rel(p["X"], A(r["X"])),
        "R": rel(p["R"], A(r["R"])),
        "Q": rel(p["Q"], A(r["Q"])),
        "objective": rel(p["objective_vals"], np.atleast_1d(np.array(r["obj"], float))),
    }
    iters = f"{len(p['objective_vals'])}/{len(np.atleast_1d(r['obj']))}"
    worst = max(errs.values())
    status = "PASS" if worst < TOL else "DIFF"
    if status == "DIFF":
        worst_fail.append(name)
    rows.append((name, f"{status}  iterations py/R {iters:6s} max rel. error {worst:.1e}  "
                       + " ".join(f"{k}={v:.0e}" for k, v in errs.items() if v >= TOL)))

for name, (ds, args) in errors.items():
    try:
        run(ds, args); msg = "no error"
    except Exception as e:
        msg = str(e)
    rows.append((name, f"error case  R: '{R['errors'][name]}'  |  Python: '{msg}'"))

import warnings
for ds, k in kmeans_tests:
    x = rd(f"data_{ds}.tsv").T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = dd._r_kmeans_centers(x, x[dd._r_seq_length_out(len(x), k).astype(int) - 1])
    r = R["kmeans"][f"{ds}_k{k}"]
    v = rel(c, A(r["centers"]))
    rows.append((f"kmeans {ds} k={k}", f"{'PASS' if v < TOL else 'DIFF'}  max rel. error {v:.1e}  (R iter {r['iter']}, ifault {r['ifault']})"))

f = R["functions"]
a, b, M, C = rd("fn_a.tsv"), rd("fn_b.tsv"), rd("fn_M.tsv"), rd("fn_C.tsv")
def colsign(p, r):
    r = A(r).reshape(p.shape); s = np.sign((p * r).sum(axis=0)); s[s == 0] = 1
    return rel(p * s, r)
fn = {
    "sqdist_R": rel(dd.sqdist_R(a, b), A(f["sqdist"])),
    "pca_projection_R (full eigen, L=6)": colsign(dd.pca_projection_R(C, 6), f["pca_full"]),
    "pca_projection_R (irlba, L=2)": colsign(dd.pca_projection_R(C, 2), f["pca_full_L2_of_6"]),
    "pca_projection_R (irlba, L=3)": colsign(dd.pca_projection_R(M @ M.T, 3), f["pca_irlba"]),
    "get_major_eigenvalue (norm, L=6)": rel(dd.get_major_eigenvalue(M, 6), f["eig_norm"]),
    "get_major_eigenvalue (irlba, L=2)": rel(dd.get_major_eigenvalue(M, 2), f["eig_irlba"]),
}
for k, v in fn.items():
    rows.append((k, f"{'PASS' if v < TOL else 'DIFF'}  max rel. error {v:.1e}"))

w = max(len(n) for n, _ in rows)
for n, m in rows:
    print(f"{n:<{w}}  {m}")
