"""Checks the Track A code: (1) lam = 1 reproduces the base ranking, (2) MMR equals a slow per-user reference,
(3) lists have no duplicates and stay inside the candidate pool, (4) diversity rises as lam falls, (5) metric definitions
on hand-computed examples (ILD, Gini, calibration), (6) genre matrix parsing.

    python tests/check_part3.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import diversity as dv  # noqa: E402

rng = np.random.default_rng(3)
n_items, U, N, K = 60, 30, 20, 5
G = (rng.random((n_items, 6)) < 0.35).astype(np.float32)
G[G.sum(1) == 0, 0] = 1.0
S = dv.cosine_similarity_matrix(G)
pool = np.stack([rng.permutation(n_items)[:N] for _ in range(U)])
pool_sc = -np.sort(-rng.random((U, N)), axis=1)              # sorted best first, distinct

# (1) lam = 1: the first K candidates, exactly
assert (dv.mmr_rerank(pool, pool_sc, S, 1.0, K) == pool[:, :K]).all()
print("1. lam = 1 reproduces the base top-K: OK")

# (2) slow reference implementation, one user at a time
def ref(p, sc, lam):
    rel = (sc - sc.min()) / max(sc.max() - sc.min(), 1e-12)
    sel = []
    while len(sel) < K:
        best, bv = None, -np.inf
        for a in range(len(p)):
            if a in sel:
                continue
            pen = max([S[p[a], p[b]] for b in sel], default=0.0)
            v = lam * rel[a] - (1 - lam) * pen
            if v > bv + 1e-15:
                best, bv = a, v
        sel.append(best)
    return p[sel]
for lam in (0.0, 0.3, 0.7, 0.9):
    got = dv.mmr_rerank(pool, pool_sc, S, lam, K, chunk=7)
    want = np.stack([ref(pool[u], pool_sc[u], lam) for u in range(U)])
    assert (got == want).all(), lam
print("2. MMR equals the slow reference for lam in {0, .3, .7, .9}: OK")

# (3) no duplicates, inside the pool
for lam in (0.0, 0.5):
    got = dv.mmr_rerank(pool, pool_sc, S, lam, K)
    assert all(len(set(r)) == K for r in got)
    assert all(set(got[u]) <= set(pool[u]) for u in range(U))
print("3. no duplicate items, every item comes from the candidate pool: OK")

# (4) diversity rises as lam falls (on average)
ilds = [dv.ild(dv.mmr_rerank(pool, pool_sc, S, l, K), S).mean() for l in (1.0, 0.7, 0.3, 0.0)]
assert all(x <= y + 1e-9 for x, y in zip(ilds, ilds[1:])), ilds
print("4. mean ILD at lam 1, .7, .3, 0 =", np.round(ilds, 3), "(non-decreasing): OK")

# (5) hand-computed metrics
G2 = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
S2 = dv.cosine_similarity_matrix(G2)
top = np.array([[0, 1, 2]])                     # sims: (0,1)=1, (0,2)=0, (1,2)=0  -> mean distance = 2/3
assert abs(dv.ild(top, S2)[0] - 2 / 3) < 1e-6
assert abs(dv.gini([1, 1, 1, 1])) < 1e-12 and abs(dv.gini([0, 0, 0, 4]) - 0.75) < 1e-12
Gp = dv.genre_profile(G2)
p = np.array([[0.5, 0.5, 0.0]])
kl_same, tv_same = dv.calibration_error(p, np.array([[0, 2]]), Gp)   # list profile = (.5, .5, 0) = p
assert kl_same[0] < 1e-12 and tv_same[0] < 1e-12
kl_off, tv_off = dv.calibration_error(p, np.array([[0, 1]]), Gp)     # list profile = (1, 0, 0)
assert abs(tv_off[0] - 0.5) < 1e-12 and kl_off[0] > 0.3
print("5. ILD, Gini, calibration KL / TV match hand computations: OK")

# (6) genre parsing
movies = pd.DataFrame({"item": [10, 20], "title": ["a", "b"], "genres": ["Action|Comedy", "Drama"]})
Gm = dv.genre_matrix(movies, np.array([10, 20]))
assert Gm[0].sum() == 2 and Gm[0, dv.GENRES.index("Comedy")] == 1 and Gm[1, dv.GENRES.index("Drama")] == 1
print("6. genre matrix parsing: OK")
print("ALL PART 3 CHECKS PASSED")
