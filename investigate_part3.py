"""Part 3A follow-up for the 'one number we cannot explain' section.

Question: at lam = 0.8 NDCG@10 is unchanged but recall on long-tail items falls by about a fifth. Is that real, and what do the
items that MMR removes and adds look like?

    python investigate_part3.py --data-dir C:\\path\\to\\ml-1m\\ml-1m --part2-dir outputs_part2_v2
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analysis
import data
import diversity as dv
import ease
import metrics
from run_all import prepare_eval

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--part2-dir", default="outputs_part2_v2")
ap.add_argument("--out-dir", default="outputs_part3")
ap.add_argument("--lam-ease", type=float, default=None)
a = ap.parse_args()
K, SEED = 10, 42
raw, movies, _ = data.load_movielens(a.data_dir)
split = data.temporal_split(raw, 0.8, 0.1, "per_user")
trainval = pd.concat([split.train, split.val])
ev = prepare_eval(trainval, split.test, split, 4)
users, n_items = ev["users"], split.n_items
cfg = json.load(open(Path(a.part2_dir) / "best_configs.json"))["ease"]
if a.lam_ease is not None:
    cfg = dict(cfg, lam=a.lam_ease)
model = ease.EASE(n_items, 4, **cfg).fit(trainval, split.n_users)
G = dv.genre_matrix(movies, split.item_ids)
S = dv.cosine_similarity_matrix(G)
n_gen = G.sum(1)
head, _ = analysis.item_groups(trainval, n_items, 0.2)
rel = ev["rel"][users].toarray() > 0
pool, psc = dv.candidate_pool(model, users, ev["seen"], 100)
base = pool[:, :K]
rows, summary = [], {}
for lam in (0.9, 0.8, 0.7, 0.5):
    top = dv.mmr_rerank(pool, psc, S, lam, K)
    # 1. paired bootstrap of the change in long-tail recall, over users with a relevant tail item
    rb, okb, _ = analysis.item_group_metrics(base, rel, ~head)
    rn, _, _ = analysis.item_group_metrics(top, rel, ~head)
    d, lo, hi = analysis.paired_diff_ci(rn[okb], rb[okb], 1000, SEED)
    hits_b = int((np.take_along_axis(rel, base, 1) & ~head[base]).sum())
    hits_n = int((np.take_along_axis(rel, top, 1) & ~head[top]).sum())
    # 2. which items does MMR drop and which does it add (per user, as sets)?
    removed, added, ru, au = [], [], [], []
    for u in range(len(users)):
        sb, sn = set(base[u]), set(top[u])
        removed += list(sb - sn); ru += [u] * len(sb - sn)
        added += list(sn - sb); au += [u] * len(sn - sb)
    removed, added, ru, au = map(np.array, (removed, added, ru, au))
    kept = np.mean([len(set(base[u]) & set(top[u])) for u in range(len(users))]) / K
    rows.append(dict(lam=lam, share_of_base_list_kept=kept,
                     tail_recall_change=d, tail_recall_ci_low=lo, tail_recall_ci_high=hi,
                     tail_hits_base=hits_b, tail_hits_mmr=hits_n,
                     removed_n=len(removed), added_n=len(added),
                     removed_tail_share=float((~head[removed]).mean()), added_tail_share=float((~head[added]).mean()),
                     removed_mean_genres=float(n_gen[removed].mean()), added_mean_genres=float(n_gen[added].mean()),
                     catalogue_mean_genres=float(n_gen.mean()), tail_items_mean_genres=float(n_gen[~head].mean()),
                     head_items_mean_genres=float(n_gen[head].mean()),
                     removed_hit_rate=float(rel[ru, removed].mean()), added_hit_rate=float(rel[au, added].mean()),
                     removed_mean_base_rank=float(np.mean([np.where(base[u] == i)[0][0] + 1 for u, i in zip(ru[:20000], removed[:20000])])),
                     ))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(Path(a.out_dir) / "results_part3a_investigation.csv", index=False)
