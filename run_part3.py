"""Part 3, Track A: accuracy-diversity trade-off of genre-based MMR re-ranking on top of EASE.

    python run_part3.py --data-dir /path/to/ml-1m --part2-dir outputs_part2_v2

Reads the EASE hyperparameter selected on validation in Part 2 (best_configs.json), refits EASE on train+validation,
re-ranks every test user's top-N candidates with MMR for a sweep of the trade-off parameter lam, and writes the frontier,
a pool-size sensitivity check and a breakdown of who bears the cost. Everything is deterministic (no seeds).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import analysis
import data
import diversity as dv
import ease
import metrics
from run_all import prepare_eval

K = 10
SEED = 42
LAMS = [1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
T0 = time.time()


def log(msg):
    print("[%5.0fs] %s" % (time.time() - T0, msg), flush=True)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--part2-dir", default="outputs_part2_v2")
    ap.add_argument("--out-dir", default="outputs_part3")
    ap.add_argument("--split-mode", default="per_user")
    ap.add_argument("--pos-threshold", type=int, default=4)
    ap.add_argument("--pool", type=int, default=100, help="candidate pool size N re-ranked by MMR")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-agg", type=int, default=200, help="bootstrap resamples for coverage and Gini")
    ap.add_argument("--lam-ease", type=float, default=None, help="override the EASE lambda (smoke tests)")
    return ap.parse_args()


def agg_ci(topk, n_items, n_boot, seed):
    """Bootstrap over users for the list-set metrics (coverage, Gini)."""
    rng = np.random.default_rng(seed)
    cov, gi = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(topk), len(topk))
        c = np.bincount(topk[idx].ravel(), minlength=n_items)
        cov.append((c > 0).mean())
        gi.append(dv.gini(c))
    q = lambda a: tuple(float(x) for x in np.quantile(a, [0.025, 0.975]))
    return q(cov), q(gi)


def main():
    a = parse()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log("loading data")
    raw, movies, _ = data.load_movielens(a.data_dir)
    split = data.temporal_split(raw, 0.8, 0.1, a.split_mode)
    trainval = pd.concat([split.train, split.val])
    ev = prepare_eval(trainval, split.test, split, a.pos_threshold)
    users, n_items = ev["users"], split.n_items

    cfg = json.load(open(Path(a.part2_dir) / "best_configs.json"))["ease"]
    if a.lam_ease is not None:
        cfg = dict(cfg, lam=a.lam_ease)
    log("EASE config %s, %d test users, %d items" % (cfg, len(users), n_items))
    model = ease.EASE(n_items, a.pos_threshold, **cfg).fit(trainval, split.n_users)

    # item representation and distances
    G = dv.genre_matrix(movies, split.item_ids)
    S_cos = dv.cosine_similarity_matrix(G)
    S_jac = dv.jaccard_similarity_matrix(G)
    Gp = dv.genre_profile(G)
    p_hist = dv.user_history_profile(model.X[users], Gp)
    n_hist = int((~np.isnan(p_hist).any(1)).sum())
    log("genres per item: mean %.2f, max %d; users with a positive history: %d of %d" %
        (G.sum(1).mean(), G.sum(1).max(), n_hist, len(users)))

    rel_dense = ev["rel"][users].toarray() > 0
    head, _ = analysis.item_groups(trainval, n_items, 0.2)
    pop_cnt = np.bincount(trainval["i"].to_numpy(), minlength=n_items)
    low, high, med = analysis.activity_groups(trainval, users, split.n_users)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(p_hist > 0, p_hist * np.log(p_hist), 0.0), axis=1)
    ent[np.isnan(p_hist).any(1)] = np.nan
    ent_med = np.nanmedian(ent)
    broad, narrow = ent > ent_med, ent <= ent_med

    pool, pool_sc = dv.candidate_pool(model, users, ev["seen"], a.pool)

    def evaluate(topk):
        prec, rec, ndcg, ok = analysis.topk_metrics(topk, rel_dense, K)
        kl, tv = dv.calibration_error(p_hist, topk, Gp)
        return dict(prec=prec, rec=rec, ndcg=ndcg, ok=ok, ild=dv.ild(topk, S_cos), ild_jac=dv.ild(topk, S_jac),
                    kl=kl, tv=tv)

    # ---- 1. frontier --------------------------------------------------------------------------------------
    rows, vecs, tops = [], {}, {}
    for lam in LAMS:
        topk = pool[:, :K].copy() if lam == 1.0 else dv.mmr_rerank(pool, pool_sc, S_cos, lam, K)
        tops[lam] = topk
        v = evaluate(topk)
        vecs[lam] = v
        ok = v["ok"]
        cnt = np.bincount(topk.ravel(), minlength=n_items)
        (cl, ch), (gl, gh) = agg_ci(topk, n_items, a.n_boot_agg, SEED)
        row = dict(lam=lam, n_users=int(ok.sum()),
                   precision=v["prec"][ok].mean(), recall=v["rec"][ok].mean(), ndcg=v["ndcg"][ok].mean(),
                   ild=v["ild"].mean(), ild_jaccard=v["ild_jac"].mean(),
                   coverage=(cnt > 0).mean(), gini=dv.gini(cnt),
                   calib_kl=np.nanmean(v["kl"]), calib_tv=np.nanmean(v["tv"]),
                   tail_slot_share=float((~head[topk]).mean()), mean_item_popularity=float(pop_cnt[topk].mean()),
                   coverage_ci_low=cl, coverage_ci_high=ch, gini_ci_low=gl, gini_ci_high=gh)
        for name, vec in (("ndcg", v["ndcg"][ok]), ("ild", v["ild"]), ("calib_kl", v["kl"][~np.isnan(v["kl"])])):
            lo, hi = metrics.bootstrap_ci(vec, a.n_boot, SEED)
            row[name + "_ci_low"], row[name + "_ci_high"] = lo, hi
        rows.append(row)
        log("lam %.2f  NDCG %.4f  ILD %.3f  coverage %.3f  Gini %.3f  calib KL %.3f" %
            (lam, row["ndcg"], row["ild"], row["coverage"], row["gini"], row["calib_kl"]))
    fr = pd.DataFrame(rows)
    base = vecs[1.0]
    d, lo, hi = [], [], []
    for lam in LAMS:
        dd, l, h = analysis.paired_diff_ci(vecs[lam]["ndcg"][base["ok"]], base["ndcg"][base["ok"]], a.n_boot, SEED)
        d.append(dd); lo.append(l); hi.append(h)
    fr["ndcg_delta_vs_ease"], fr["ndcg_delta_ci_low"], fr["ndcg_delta_ci_high"] = d, lo, hi
    fr["ndcg_rel_loss_pct"] = 100 * (1 - fr["ndcg"] / fr["ndcg"].iloc[0])
    fr["ild_gain_pct"] = 100 * (fr["ild"] / fr["ild"].iloc[0] - 1)
    fr.to_csv(out / "results_part3a_frontier.csv", index=False)

    # ---- 2. operating points chosen by an explicit rule ------------------------------------------------------
    ops = {}
    for tol in (2, 5, 10):
        ok_rows = fr[fr["ndcg_rel_loss_pct"] <= tol]
        best = ok_rows.loc[ok_rows["ild"].idxmax()]
        ops["max ILD within %d%% relative NDCG loss" % tol] = dict(lam=float(best["lam"]), ndcg=float(best["ndcg"]),
                                                                  ild=float(best["ild"]), coverage=float(best["coverage"]),
                                                                  gini=float(best["gini"]), calib_kl=float(best["calib_kl"]))

    # ---- 3. who bears the cost ------------------------------------------------------------------------------
    cost = []
    groups = (("user activity", "low activity (<= median)", low), ("user activity", "high activity (> median)", high),
              ("taste breadth", "narrow history (entropy <= median)", narrow), ("taste breadth", "broad history (entropy > median)", broad))
    for lam in LAMS:
        v = vecs[lam]
        for dim, g, m in groups:
            mm = m & v["ok"]
            b = base["ndcg"][mm].mean()
            cost.append(dict(lam=lam, dimension=dim, group=g, n=int(mm.sum()), ndcg=v["ndcg"][mm].mean(),
                             ndcg_rel_change_pct=100 * (v["ndcg"][mm].mean() / b - 1), ild=v["ild"][mm].mean(),
                             calib_kl=np.nanmean(v["kl"][mm]), recall=v["rec"][mm].mean()))
        for g, mask in (("popular items (head)", head), ("long-tail items", ~head)):
            rec, okg, share = analysis.item_group_metrics(tops[lam], rel_dense, mask)
            _, okb, _ = analysis.item_group_metrics(tops[1.0], rel_dense, mask)
            b = analysis.item_group_metrics(tops[1.0], rel_dense, mask)[0][okb].mean()
            cost.append(dict(lam=lam, dimension="item popularity", group=g, n=int(okg.sum()), ndcg=np.nan,
                             ndcg_rel_change_pct=100 * (rec[okg].mean() / b - 1) if b > 0 else np.nan,
                             ild=np.nan, calib_kl=np.nan, recall=rec[okg].mean(), slot_share=share))
    pd.DataFrame(cost).to_csv(out / "results_part3a_cost.csv", index=False)

    # ---- 4. sensitivity to the pool size N and to the distance used for ILD ------------------------------
    sens = []
    for n_pool in (30, 100, 300):
        pl, ps = dv.candidate_pool(model, users, ev["seen"], n_pool)
        for lam in (1.0, 0.9, 0.8, 0.7, 0.5):
            tk = pl[:, :K] if lam == 1.0 else dv.mmr_rerank(pl, ps, S_cos, lam, K)
            v = evaluate(tk)
            cnt = np.bincount(tk.ravel(), minlength=n_items)
            sens.append(dict(pool=n_pool, lam=lam, ndcg=v["ndcg"][v["ok"]].mean(), ild=v["ild"].mean(),
                             ild_jaccard=v["ild_jac"].mean(), coverage=(cnt > 0).mean(), gini=dv.gini(cnt),
                             calib_kl=np.nanmean(v["kl"])))
    pd.DataFrame(sens).to_csv(out / "results_part3a_sensitivity.csv", index=False)

    info = dict(ease_config=cfg, n_test_users=int(len(users)), n_users_with_history=n_hist, pool=a.pool,
                distance="cosine distance on 18-dim multi-hot genre vectors", genres_per_item_mean=float(G.sum(1).mean()),
                head_items=int(head.sum()), activity_median=med, entropy_median=float(ent_med), operating_points=ops)
    json.dump(info, open(out / "summary_part3a.json", "w"), indent=2)
    log("done. wrote %s" % out)


if __name__ == "__main__":
    main()
