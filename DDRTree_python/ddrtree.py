"""Python port of the R package DDRTree (GitHub master, commit a6e1c4a).

Original: Xiaojie Qiu, Cole Trapnell, Qi Mao, Li Wang, Brent Ewing.
Artistic License 2.0. https://github.com/cole-trapnell-lab/DDRTree
The GitHub version has the same algorithm as CRAN 0.1.6 and also returns
R (soft assignment of samples to tree nodes) and Q.

Qi Mao, Li Wang, Steve Goodison, Yijun Sun. Dimensionality Reduction via
Graph Structure Learning. KDD'15, 2015.

The R package splits the work between R (DDRTree, pca_projection_R,
get_major_eigenvalue, sqdist_R) and C++ (DDRTree_reduce_dim). Both are
ported here with the same names, argument order and matrix orientation:
X is D x N (features x samples), Z and Y are dimensions x N / x K.
The minimum spanning tree (boost::prim_minimum_spanning_tree) and k-means
(R's kmeans, Hartigan-Wong) are ported exactly, so ties and k-means steps
come out the same as in R. Checked against R case by case in
verify_against_R/ (see VERIFICATION.md there).

Known differences from R:
  - irlba::irlba (truncated SVD) is replaced by an exact SVD. Eigenvector
    signs may differ from R's (the embedding is mirrored, nothing else),
    and on small matrices where irlba stops before converging, Python gives
    the exact answer. With initial_method, the first objective value (used
    only by the stopping rule) depends on that sign and can differ.
  - dimensions = 1 works here; R stops with "Not a matrix".
  - When tree nodes coincide, their distances are rounding noise and the
    tree among them can differ; R itself changes the same way when its
    input moves by 1e-15.

Requires numpy and scipy.
"""
import warnings

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import svds
from scipy.stats import norm

__all__ = ["DDRTree", "DDRTree_reduce_dim", "pca_projection_R",
           "get_major_eigenvalue", "sqdist_R"]


def _irlba_start(n):
    # R: qnorm(1:(n + 1) / (n + 1))[1:n]
    return norm.ppf(np.arange(1, n + 2) / (n + 1))[:n]


def _top_svd(C, L):
    """Top-L singular triplets, largest first (stands in for irlba::irlba)."""
    U, s, Vt = svds(C, k=L, v0=_irlba_start(min(C.shape)))
    order = np.argsort(s)[::-1]
    return U[:, order], s[order], Vt[order].T


def pca_projection_R(C, L):
    """Top-L eigenvectors of C (columns), largest eigenvalue first."""
    C = np.asarray(C, dtype=float)
    if L >= min(C.shape):
        if np.allclose(C, C.T):
            values, vectors = np.linalg.eigh(C)
        else:
            values, vectors = np.linalg.eig(C)
            values, vectors = values.real, vectors.real
        order = np.argsort(values)[::-1]
        return vectors[:, order[:L]]
    _, _, V = _top_svd(C, L)
    return V


def get_major_eigenvalue(C, L):
    C = np.asarray(C, dtype=float)
    if L >= min(C.shape):
        return np.linalg.norm(C, 2) ** 2
    # Same as the R package: this returns the largest absolute entry of the
    # right singular vectors, not a singular value. It only feeds the
    # objective used for the stopping rule, so it is kept for identical
    # behaviour.
    _, _, V = _top_svd(C, L)
    return np.max(np.abs(V))


def sqdist_R(a, b):
    """Squared Euclidean distances between the columns of a and b."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    aa = np.sum(a ** 2, axis=0)
    bb = np.sum(b ** 2, axis=0)
    ab = a.T @ b
    return np.abs(aa[:, None] + bb[None, :] - 2 * ab)


class _BoostHeap:
    """boost::d_ary_heap_indirect with arity 4 (keys in an external array)."""

    def __init__(self, key, n):
        self.key, self.data, self.pos = key, [], np.full(n, -1)

    def push(self, v):
        self.data.append(v)
        self.pos[v] = len(self.data) - 1
        self._up(len(self.data) - 1)

    def pop(self):
        data, pos = self.data, self.pos
        pos[data[0]] = -1
        if len(data) != 1:
            data[0] = data[-1]
            pos[data[0]] = 0
            data.pop()
            self._down()
        else:
            data.pop()

    def update(self, v):
        self._up(self.pos[v])

    def _up(self, index):
        data, pos, key = self.data, self.pos, self.key
        if index == 0:
            return
        orig, moved = index, 0
        moving = data[index]
        moving_key = key[moving]
        while index != 0:
            parent = (index - 1) // 4
            if moving_key < key[data[parent]]:
                moved += 1
                index = parent
            else:
                break
        index = orig
        for _ in range(moved):
            parent = (index - 1) // 4
            pos[data[parent]] = index
            data[index] = data[parent]
            index = parent
        data[index] = moving
        pos[moving] = index

    def _down(self):
        data, pos, key = self.data, self.pos, self.key
        if not data:
            return
        index, size = 0, len(data)
        moving_key = key[data[0]]
        while True:
            first = 4 * index + 1
            if first >= size:
                break
            best, best_key = 0, key[data[first]]
            for i in range(1, min(4, size - first)):
                if key[data[first + i]] < best_key:
                    best, best_key = i, key[data[first + i]]
            if best_key < moving_key:
                a, b = first + best, index
                va, vb = data[a], data[b]
                data[a], data[b] = vb, va
                pos[va], pos[vb] = b, a
                index = first + best
            else:
                break


def _prim_mst(dist):
    """boost::prim_minimum_spanning_tree on the complete graph used by DDRTree.

    Follows Boost's Dijkstra-style search exactly (root 0, neighbours visited
    in increasing index order, strict '<' relaxation, 4-ary heap) so ties
    between equal edge weights are broken the same way as in R. Edge (i, j),
    i < j, has weight dist[i, j]. Returns the predecessor array (pred[0] == 0).
    """
    n = dist.shape[0]
    upper = np.triu(dist, 1)
    weight = upper + upper.T
    d = np.full(n, np.finfo(float).max)
    pred = np.arange(n)
    color = np.zeros(n, dtype=np.int8)          # 0 white, 1 gray, 2 black
    heap = _BoostHeap(d, n)
    d[0] = 0.0
    color[0] = 1
    heap.push(0)
    while heap.data:
        u = heap.data[0]
        heap.pop()
        w = weight[u]
        relax = (color != 2) & (w < d)
        relax[u] = False
        for v in np.flatnonzero(relax | (color == 0)):
            if color[v] == 0:
                if w[v] < d[v]:
                    d[v], pred[v] = w[v], u
                color[v] = 1
                heap.push(v)
            else:
                d[v], pred[v] = w[v], u
                heap.update(v)
        color[u] = 2
    return pred


def _spd_solve(A, B):
    """Solve A X = B with Cholesky, falling back to LU if A is not positive definite."""
    try:
        return linalg.cho_solve(linalg.cho_factor(A, lower=True), B)
    except linalg.LinAlgError:
        print("Error! Cholesky failed, using LU")
        return linalg.solve(A, B)


def DDRTree_reduce_dim(X, Z, Y, W, dimensions, maxIter, num_clusters,
                       sigma, lambda_, gamma, eps, verbose=False):
    """Port of the C++ DDRTree_reduce_dim (the main optimisation loop)."""
    X = np.asarray(X, dtype=float)
    Z = np.array(Z, dtype=float)
    Y = np.array(Y, dtype=float)
    W = np.array(W, dtype=float)
    N_cells = X.shape[1]
    objective_vals = []
    if maxIter < 1:
        raise ValueError("maxIter must be at least 1")

    for it in range(maxIter):
        if verbose:
            print("**************************************")
            print(f"Iteration: {it}")

        # Minimum spanning tree over the centres Y
        distsqMU = sqdist_R(Y, Y)
        spanning_tree = _prim_mst(distsqMU)
        B = np.zeros((Y.shape[1], Y.shape[1]))
        idx = np.arange(len(spanning_tree))
        keep = idx != spanning_tree
        B[idx[keep], spanning_tree[keep]] = 1
        B[spanning_tree[keep], idx[keep]] = 1
        L = np.diag(B.sum(axis=0)) - B

        # Soft assignment R of points Z to centres Y
        distZY = sqdist_R(Z, Y)
        min_dist = distZY.min(axis=1, keepdims=True)
        tmp_distZY = distZY - min_dist
        tmp_R = np.exp(-tmp_distZY / sigma)
        R = tmp_R / tmp_R.sum(axis=1, keepdims=True)
        Gamma = np.diag(R.sum(axis=0))

        # Objective and stopping rule
        obj1 = -sigma * np.sum(np.log(np.exp(-tmp_distZY / sigma).sum(axis=1))
                               - min_dist[:, 0] / sigma)
        obj2 = get_major_eigenvalue(X - W @ Z, dimensions) ** 2
        obj2 += lambda_ * np.trace(Y @ L @ Y.T) + gamma * obj1
        objective_vals.append(obj2)

        if it >= 1:
            delta_obj = abs(objective_vals[it] - objective_vals[it - 1])
            delta_obj /= abs(objective_vals[it - 1])
            if verbose:
                print(f"delta_obj: {delta_obj}")
            if delta_obj < eps:
                break

        # tmp <- t(solve(((gamma + 1) / gamma) * ((lambda / gamma) * L + Gamma) - t(R) %*% R, t(R)))
        tmp = ((gamma + 1.0) / gamma) * (Gamma + L * (lambda_ / gamma)) - R.T @ R
        tmp_dense = _spd_solve(tmp, R.T).T

        # X Q, with Q <- 1 / (gamma + 1) * (diag(1, N) + tmp %*% t(R))
        C = (X + (X @ tmp_dense) @ R.T) / (gamma + 1.0)
        tmp1 = C @ X.T

        W = pca_projection_R((tmp1 + tmp1.T) / 2, dimensions)
        Z = W.T @ C
        Y = _spd_solve(L * (lambda_ / gamma) + Gamma, (Z @ R).T).T

    # Weighted MST from the last iteration, as an N x N sparse matrix. Like
    # Eigen's setFromTriplets, the root's (0, 0) entry is added twice.
    rows = np.concatenate([idx[keep], spanning_tree[keep], [0, 0]])
    cols = np.concatenate([spanning_tree[keep], idx[keep], [0, 0]])
    stree = sparse.csr_matrix((distsqMU[rows, cols], (rows, cols)),
                              shape=(N_cells, N_cells))

    # As in the C++ code: R is from the last iteration run; Q (which holds
    # X %*% Q, D x N) is from the last completed update, so after an early
    # stop it lags R by one iteration.
    return {"W": W, "Z": Z, "stree": stree, "Y": Y, "X": X, "Q": C, "R": R,
            "objective_vals": objective_vals}


# ---------------------------------------------------------------------------
# R's kmeans(x, centers, iter.max = 10, algorithm = "Hartigan-Wong"):
# a line-by-line port of R's src/library/stats/src/kmns.f (AS 136).
# Indices are 0-based; I, LIVE, NCP and ISTEP keep their 1-based values.

_BIG = float(np.float32(1e30))   # Fortran: DATA BIG /1.E30/ (single precision)


def _sqd(a, c):
    s = 0.0
    for j in range(len(a)):
        t = a[j] - c[j]
        s = s + t * t
    return s


def _sqd_until(a, c, limit):
    """Partial distance; None as soon as it reaches limit (Fortran GO TO)."""
    s = 0.0
    for j in range(len(a)):
        t = a[j] - c[j]
        s = s + t * t
        if s >= limit:
            return None
    return s


def _transfer(A, C, nc, an1, an2, i, l1, l2):
    al1 = float(nc[l1]); alw = al1 - 1.0
    al2 = float(nc[l2]); alt = al2 + 1.0
    for j in range(A.shape[1]):
        C[l1, j] = (C[l1, j] * al1 - A[i, j]) / alw
        C[l2, j] = (C[l2, j] * al2 + A[i, j]) / alt
    nc[l1] -= 1
    nc[l2] += 1
    an2[l1] = alw / al1
    an1[l1] = alw / (alw - 1.0) if alw > 1.0 else _BIG
    an1[l2] = alt / al2
    an2[l2] = alt / (alt + 1.0)


def _optra(A, C, k, ic1, ic2, nc, an1, an2, ncp, d, itran, live, indx):
    m = A.shape[0]
    for l in range(k):
        if itran[l] == 1:
            live[l] = m + 1
    for i in range(m):
        I = i + 1
        indx += 1
        l1, l2 = ic1[i], ic2[i]
        ll = l2
        if nc[l1] != 1:
            if ncp[l1] != 0:
                d[i] = _sqd(A[i], C[l1]) * an1[l1]
            r2 = _sqd(A[i], C[l2]) * an2[l2]
            for l in range(k):
                if (I >= live[l1] and I >= live[l]) or l == l1 or l == ll:
                    continue
                dc = _sqd_until(A[i], C[l], r2 / an2[l])
                if dc is None:
                    continue
                r2 = dc * an2[l]
                l2 = l
            if r2 >= d[i]:
                ic2[i] = l2
            else:
                indx = 0
                live[l1] = live[l2] = m + I
                ncp[l1] = ncp[l2] = I
                _transfer(A, C, nc, an1, an2, i, l1, l2)
                ic1[i], ic2[i] = l2, l1
        if indx == m:
            return indx
    for l in range(k):
        itran[l] = 0
        live[l] -= m
    return indx


def _qtran(A, C, ic1, ic2, nc, an1, an2, ncp, d, itran, indx, max_qtr):
    m = A.shape[0]
    icoun = istep = 0
    while True:
        for i in range(m):
            icoun += 1
            istep += 1
            if istep >= max_qtr:
                return indx, False
            l1, l2 = ic1[i], ic2[i]
            if nc[l1] != 1:
                if istep <= ncp[l1]:
                    d[i] = _sqd(A[i], C[l1]) * an1[l1]
                if istep < ncp[l1] or istep < ncp[l2]:
                    if _sqd_until(A[i], C[l2], d[i] / an2[l2]) is not None:
                        icoun = indx = 0
                        itran[l1] = itran[l2] = 1
                        ncp[l1] = ncp[l2] = istep + m
                        _transfer(A, C, nc, an1, an2, i, l1, l2)
                        ic1[i], ic2[i] = l2, l1
            if icoun == m:
                return indx, True


def _kmns(A, C, iter_max):
    """AS 136 k-means. Returns (centres, ifault)."""
    A = np.ascontiguousarray(A, dtype=float)
    C = np.array(C, dtype=float)
    m, n = A.shape
    k = C.shape[0]
    if k <= 1 or k >= m:
        return C, 3
    ic1 = np.zeros(m, dtype=int)
    ic2 = np.zeros(m, dtype=int)
    for i in range(m):
        dt = [_sqd(A[i], C[0]), _sqd(A[i], C[1])]
        c1, c2 = 0, 1
        if dt[0] > dt[1]:
            c1, c2 = 1, 0
            dt = [dt[1], dt[0]]
        for l in range(2, k):
            db = _sqd_until(A[i], C[l], dt[1])
            if db is None:
                continue
            if db >= dt[0]:
                dt[1], c2 = db, l
            else:
                dt[1], c2 = dt[0], c1
                dt[0], c1 = db, l
        ic1[i], ic2[i] = c1, c2
    nc = np.zeros(k, dtype=int)
    C[:] = 0.0
    for i in range(m):
        nc[ic1[i]] += 1
        C[ic1[i]] += A[i]
    an1, an2 = np.zeros(k), np.zeros(k)
    itran = np.zeros(k, dtype=int)
    ncp = np.zeros(k, dtype=int)
    for l in range(k):
        if nc[l] == 0:
            return C, 1
        aa = float(nc[l])
        C[l] = C[l] / aa
        an2[l] = aa / (aa + 1.0)
        an1[l] = aa / (aa - 1.0) if aa > 1.0 else _BIG
        itran[l] = 1
        ncp[l] = -1
    d = np.zeros(m)
    live = np.zeros(k, dtype=int)
    max_qtr = min(np.iinfo(np.int32).max, 50 * m)
    indx, ifault = 0, 2
    for _ in range(iter_max):
        indx = _optra(A, C, k, ic1, ic2, nc, an1, an2, ncp, d, itran, live, indx)
        if indx == m:
            ifault = 0
            break
        indx, ok = _qtran(A, C, ic1, ic2, nc, an1, an2, ncp, d, itran, indx, max_qtr)
        if not ok:
            ifault = 4
            break
        if k == 2:
            ifault = 0
            break
        ncp[:] = 0
    # Final centres: sum then divide, as in kmns.f
    C[:] = 0.0
    for i in range(m):
        C[ic1[i]] += A[i]
    C = C / nc[:, None].astype(float)
    return C, ifault


def _r_kmeans_centers(x, centers, iter_max=10):
    """Cluster centres from R's kmeans(x, centers) with default arguments."""
    if len(np.unique(centers, axis=0)) < len(centers):
        raise ValueError("initial centers are not distinct")
    if len(centers) == 1:
        # R switches to MacQueen for k = 1: the centre is the mean.
        return np.cumsum(x, axis=0)[-1:] / len(x)
    C, ifault = _kmns(x, centers, iter_max)
    if ifault == 1:
        raise ValueError("empty cluster: try a better set of initial centers")
    if ifault == 3:
        raise ValueError("number of cluster centres must lie between 1 and nrow(x)")
    if ifault == 2:
        warnings.warn(f"did not converge in {iter_max} iterations")
    if ifault == 4:
        warnings.warn(f"Quick-TRANSfer stage steps exceeded maximum (= {50 * len(x)})")
    return C


def _r_seq_length_out(to, length_out):
    """R's seq(1, to, length.out = length_out) for integer 'to'."""
    if length_out == 1:
        return np.array([1.0])
    if length_out == 2:
        return np.array([1.0, float(to)])
    n1 = length_out - 1
    middle = 1 + np.arange(1, length_out - 1) * ((to - 1) / n1)
    return np.concatenate([[1.0], middle, [float(to)]])


def DDRTree(X, dimensions=2, initial_method=None, maxIter=20, sigma=1e-3,
            lambda_=None, ncenter=None, param_gamma=10, tol=1e-3,
            verbose=False, **kwargs):
    """Perform DDRTree construction.

    X               D x N data matrix (features x samples)
    dimensions      reduced dimension
    initial_method  optional function(X, **kwargs) returning an N x d reduced
                    dimension matrix, used instead of PCA to initialise Z
    maxIter         maximum iterations
    sigma           bandwidth parameter
    lambda_         regularization for inverse graph embedding (default 5 * N)
    ncenter         number of nodes in the tree (default N, one per sample)
    param_gamma     regularization for k-means
    tol             relative objective difference to stop at

    Returns a dict with W (D x dimensions basis), Z (reduced data,
    dimensions x N), stree (sparse MST between centres), Y (centres,
    dimensions x K), X, R (N x K soft assignment), Q (X %*% Q, D x N),
    objective_vals and history (None).
    """
    X = np.asarray(X, dtype=float)
    D, N = X.shape

    # initialization
    W = pca_projection_R(X @ X.T, dimensions)
    if initial_method is None:
        Z = W.T @ X
    else:
        tmp = np.asarray(initial_method(X, **kwargs), dtype=float)
        if tmp.shape[1] > D or tmp.shape[0] > N:
            raise ValueError("The dimension reduction method passed need to return correct dimensions")
        Z = tmp[:, :dimensions].T

    if ncenter is None:
        K = N
        Y = Z[:, :K].copy()
    else:
        K = ncenter
        if K > Z.shape[1]:
            raise ValueError("Error: ncenters must be greater than or equal to ncol(X)")
        # R: t(Z)[seq(1, ncol(Z), length.out = K), ]  (fractional indices truncate)
        positions = _r_seq_length_out(Z.shape[1], K)
        centers = Z.T[positions.astype(int) - 1]
        Y = _r_kmeans_centers(Z.T, centers).T

    if lambda_ is None:
        lambda_ = 5 * N

    res = DDRTree_reduce_dim(X, Z, Y, W, dimensions, maxIter, K, sigma,
                             lambda_, param_gamma, tol, verbose)
    res["history"] = None
    return res


if __name__ == "__main__":
    # Example from the R documentation: iris rows 1, 2, 52, 103.
    subset_iris_mat = np.array([[5.1, 3.5, 1.4, 0.2],
                                [4.9, 3.0, 1.4, 0.2],
                                [6.4, 3.2, 4.5, 1.5],
                                [7.1, 3.0, 5.9, 2.1]]).T
    res = DDRTree(subset_iris_mat, dimensions=2, maxIter=5, sigma=1e-2,
                  lambda_=1, ncenter=3, param_gamma=10, tol=1e-2)
    print("Z =\n", res["Z"])
    print("Y =\n", res["Y"])
    print("stree =\n", res["stree"].toarray())
    print("objective_vals =", res["objective_vals"])

    res = DDRTree(subset_iris_mat, dimensions=2, maxIter=5, sigma=1e-3,
                  lambda_=1, ncenter=None, param_gamma=10, tol=1e-2)
    print("\nncenter=None\nY =\n", res["Y"])
    print("stree =\n", res["stree"].toarray())
