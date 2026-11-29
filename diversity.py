"""Part 3, Track A: genre-based MMR re-ranking and the beyond-accuracy metrics.

Item representation : 18-dimensional multi-hot genre vector from movies.dat.
Item distance       : cosine distance  d(i, j) = 1 - g_i . g_j / (|g_i| |g_j|)  (similarity s = 1 - d).
Re-ranker           : MMR (Carbonell & Goldstein) over the top-N EASE candidates, trade-off parameter lam in [0, 1]:
                          pick  argmax_i  lam * rel(i) - (1 - lam) * max_{j in selected} s(i, j)
                      rel(i) is the EASE score min-max scaled to [0, 1] inside the user's candidate pool, so lam means
                      the same for every user. lam = 1 is the unchanged EASE ranking, lam = 0 is pure diversification.
Metrics             : intra-list diversity (ILD), catalogue coverage, Gini of item exposure, calibration error (KL).
"""
import numpy as np

GENRES = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
          "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]


# ------------------------------------------------------------------------------ item representation
def genre_matrix(movies, item_ids):
    """Multi-hot genre matrix (n_items x 18), rows aligned with `item_ids` (original MovieLens ids)."""
    g = movies.set_index("item")["genres"]
    idx = {name: k for k, name in enumerate(GENRES)}
    G = np.zeros((len(item_ids), len(GENRES)), dtype=np.float32)
    for row, iid in enumerate(item_ids):
        for name in str(g.loc[iid]).split("|"):
            G[row, idx[name]] = 1.0
    return G


def cosine_similarity_matrix(G):
    """Item x item cosine similarity of the genre vectors (every item has at least one genre)."""
    n = np.linalg.norm(G, axis=1, keepdims=True)
    Gn = G / np.maximum(n, 1e-12)
    return (Gn @ Gn.T).astype(np.float32)


def jaccard_similarity_matrix(G):
    """Item x item Jaccard similarity of the genre sets (used only as a second, independent diversity measure)."""
    inter = G @ G.T
    size = G.sum(1)
    return (inter / np.maximum(size[:, None] + size[None, :] - inter, 1e-12)).astype(np.float32)


# ------------------------------------------------------------------------------ candidates and MMR
def candidate_pool(model, users, seen, n_pool, chunk=1000):
    """Top `n_pool` unseen items by model score for each user, best first. Returns (items, scores)."""
    items, scs = [], []
    for s in range(0, len(users), chunk):
        u = users[s:s + chunk]
        sc = np.asarray(model.scores(u), dtype=np.float64)
        r, c = seen[u].nonzero()
        sc[r, c] = -np.inf
        part = np.argpartition(-sc, n_pool - 1, axis=1)[:, :n_pool]
        vals = np.take_along_axis(sc, part, axis=1)
        order = np.argsort(-vals, axis=1, kind="stable")
        items.append(np.take_along_axis(part, order, axis=1))
        scs.append(np.take_along_axis(vals, order, axis=1))
    return np.vstack(items), np.vstack(scs)


def mmr_rerank(pool, pool_scores, sim, lam, k=10, chunk=400):
    """Greedy MMR for all users at once. pool: (U, N) item ids sorted by score, pool_scores: (U, N).
    Returns (U, k) item ids in the order MMR selects them."""
    U, N = pool.shape
    lo = pool_scores.min(1, keepdims=True)
    hi = pool_scores.max(1, keepdims=True)
    rel_all = (pool_scores - lo) / np.maximum(hi - lo, 1e-12)
    out = np.empty((U, k), dtype=pool.dtype)
    for s in range(0, U, chunk):
        p = pool[s:s + chunk]
        rel = rel_all[s:s + chunk]
        n = len(p)
        S = sim[p[:, :, None], p[:, None, :]]            # (n, N, N) similarity between candidates
        maxsim = np.zeros((n, N))
        taken = np.zeros((n, N), dtype=bool)
        rows = np.arange(n)
        for t in range(k):
            val = lam * rel - (1.0 - lam) * maxsim
            val[taken] = -np.inf
            pick = val.argmax(1)                          # ties go to the better base rank
            out[s:s + n, t] = p[rows, pick]
            taken[rows, pick] = True
            maxsim = np.maximum(maxsim, S[rows, pick, :])
    return out


# ------------------------------------------------------------------------------ metrics
def ild(topk, sim):
    """Per-user intra-list diversity: mean pairwise distance (1 - similarity) over the k(k-1)/2 pairs."""
    k = topk.shape[1]
    S = sim[topk[:, :, None], topk[:, None, :]]
    off = S.sum((1, 2)) - np.trace(S, axis1=1, axis2=2)
    return 1.0 - off / (k * (k - 1))


def gini(counts):
    """Gini coefficient of item exposure (counts of how often each catalogue item is recommended).
    0 = every item is recommended equally often, 1 = one item receives everything."""
    x = np.sort(np.asarray(counts, dtype=np.float64))
    n = len(x)
    if x.sum() == 0:
        return float("nan")
    return float((2.0 * (np.arange(1, n + 1) * x).sum()) / (n * x.sum()) - (n + 1.0) / n)


def genre_profile(G):
    """Row-normalised genre vector of each item: an item contributes one unit of mass split over its genres."""
    return G / np.maximum(G.sum(1, keepdims=True), 1e-12)


def user_history_profile(X, Gp):
    """Target genre distribution p(g|u) of each user: mean item profile over the user's positive items.
    X: users x items binary CSR (positives in the fitting data). Users without positives get NaN rows."""
    mass = np.asarray(X @ Gp)
    tot = mass.sum(1, keepdims=True)
    return np.where(tot > 0, mass / np.maximum(tot, 1e-12), np.nan)


def calibration_error(p, topk, Gp, alpha=0.01):
    """Per-user calibration error: KL(p || q~) with q the genre distribution of the recommended list and
    q~ = (1 - alpha) q + alpha p (Steck 2018, alpha = 0.01) so that it stays finite. Lower = better calibrated.
    Also returns the total-variation distance 0.5 * |p - q|_1 (no smoothing). NaN for users without history."""
    q = Gp[topk].sum(1)
    q = q / np.maximum(q.sum(1, keepdims=True), 1e-12)
    qs = (1 - alpha) * q + alpha * p
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.nansum(np.where(p > 0, p * np.log(p / qs), 0.0), axis=1)
    tv = 0.5 * np.abs(p - q).sum(1)
    bad = np.isnan(p).any(1)
    kl[bad] = np.nan
    tv[bad] = np.nan
    return kl, tv
