"""Why does long-tail recall (mean over users) move differently from the raw number of long-tail hits?

    python investigate_part3b.py --data-dir C:\\path\\to\\ml-1m\\ml-1m --part2-dir outputs_part2_v2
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
from run_all import prepare_eval

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--part2-dir", default="outputs_part2_v2")
ap.add_argument("--out-dir", default="outputs_part3")
ap.add_argument("--lam-ease", type=float, default=None)
a = ap.parse_args()
K = 10
raw, movies, _ = data.load_movielens(a.data_dir)
split = data.temporal_split(raw, 0.8, 0.1, "per_user")
trainval = pd.concat([split.train, split.val])
ev = prepare_eval(trainval, split.test, split, 4)
users, n_items = ev["users"], split.n_items
cfg = json.load(open(Path(a.part2_dir) / "best_configs.json"))["ease"]
if a.lam_ease is not None:
    cfg = dict(cfg, lam=a.lam_ease)
model = ease.EASE(n_items, 4, **cfg).fit(trainval, split.n_users)
S = dv.cosine_similarity_matrix(dv.genre_matrix(movies, split.item_ids))
head, _ = analysis.item_groups(trainval, n_items, 0.2)
rel = ev["rel"][users].toarray() > 0
n_rel_tail = (rel & ~head[None, :]).sum(1)
ok = n_rel_tail > 0
pool, psc = dv.candidate_pool(model, users, ev["seen"], 100)
base = pool[:, :K]
hb = (np.take_along_axis(rel, base, 1) & ~head[base]).sum(1)
rows = []
for lam in (0.8, 0.5):
    top = dv.mmr_rerank(pool, psc, S, lam, K)
    hn = (np.take_along_axis(rel, top, 1) & ~head[top]).sum(1)
    d = hn - hb
    contrib = np.where(ok, d / np.maximum(n_rel_tail, 1), 0.0)
    for name, m in (("users who lose tail hits", d < 0), ("users who gain tail hits", d > 0)):
        m = m & ok
        rows.append(dict(lam=lam, group=name, n_users=int(m.sum()), hits_change=int(d[m].sum()),
                         mean_tail_relevant_items=float(n_rel_tail[m].mean()) if m.any() else np.nan,
                         recall_contribution=float(contrib[m].sum() / ok.sum())))
    rows.append(dict(lam=lam, group="all users with a relevant tail item", n_users=int(ok.sum()), hits_change=int(d[ok].sum()),
                     mean_tail_relevant_items=float(n_rel_tail[ok].mean()), recall_contribution=float(contrib.sum() / ok.sum())))
df = pd.DataFrame(rows)
print(df.to_string())
df.to_csv(Path(a.out_dir) / "results_part3a_investigation_b.csv", index=False)
