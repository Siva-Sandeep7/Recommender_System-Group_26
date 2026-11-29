"""Writes workbook_part3a_diversity.csv for the results template tab "Part 3A - Diversity"
(columns exactly as in the template, one row per value of the MMR trade-off parameter, lambda = 1 is the unmodified base).

    python export_part3.py outputs_part3
"""
import csv
import sys
from pathlib import Path

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs_part3")
fr = list(csv.DictReader(open(folder / "results_part3a_frontier.csv")))
cols = ["Base model", "Re-ranking method", "Trade-off parameter", "Item distance", "Precision@10", "Recall@10", "NDCG@10",
        "Intra-list diversity", "Catalogue coverage", "Gini", "Calibration error", "Notes"]
f = lambda x, n=4: ("%." + str(n) + "f") % float(x)
with open(folder / "workbook_part3a_diversity.csv", "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(cols)
    for r in fr:
        lam = float(r["lam"])
        base = "unmodified base recommender (no re-ranking); " if lam == 1.0 else ""
        w.writerow(["EASE (lambda=750)", "MMR, top-100 candidates", "lambda = %g" % lam,
                    "cosine distance on 18-dim multi-hot genre vectors",
                    f(r["precision"]), f(r["recall"]), f(r["ndcg"]), f(r["ild"]), f(r["coverage"], 3), f(r["gini"]), f(r["calib_kl"]),
                    base + "NDCG@10 95%% CI [%s, %s]; paired NDCG change vs lambda=1 %+.4f [%+.4f, %+.4f]; Calibration error = KL(p||q~) of genre mix "
                    "(history vs list, smoothing 0.01), total variation %s; tail-item slot share %s; coverage and Gini are single values for all "
                    "5,821 test users (no CI); deterministic, no seeds; lambda=1 is plain MMR-free EASE, lambda=0 pure diversification" % (
                        f(r["ndcg_ci_low"]), f(r["ndcg_ci_high"]), float(r["ndcg_delta_vs_ease"]), float(r["ndcg_delta_ci_low"]),
                        float(r["ndcg_delta_ci_high"]), f(r["calib_tv"]), f(r["tail_slot_share"]))])
print("wrote", folder / "workbook_part3a_diversity.csv")
