# Recommender Systems on MovieLens 1M - Parts 1-3

Course project, Recommender Systems (Tampere University). A fully reproducible pipeline for MovieLens 1M:

- **Part 1** - data characterisation, a chronological split, full-catalogue ranking evaluation, two tuned baselines (Most Popular, item-kNN).
- **Part 2** - four more models (user-kNN, ALS, and two self-implemented ones: BPR-MF and EASE), equal tuning budget, five seeds, paired confidence intervals, disaggregated results and a sparsity ablation.
- **Part 3, Track A (diversity and popularity bias)** - genre-based MMR re-ranking on top of EASE, with the accuracy-diversity frontier, coverage, Gini and calibration error.

|  |  |
|---|---|
| **Team** | `<Group 26>` |
| **Members** | `<Siva Sandeep Atmakuru>` (individual project, approved by the course staff) |
| **Part 3 track** | A - diversity and popularity bias |
| **Seeds** | 42 (tuning, bootstrap); 42-46 for ALS, BPR and the sparsity subsamples. EASE, kNN and MMR are deterministic. |

## Headline results

Test set: 5,821 users, ranked against the full 3,706-film catalogue. Brackets are 95% bootstrap intervals over users.

| Model | P@10 | R@10 | NDCG@10 | Coverage@10 |
|---|---|---|---|---|
| Most Popular | 0.0455 | 0.0493 | 0.0584 [0.0553, 0.0616] | 0.039 |
| Item-kNN | 0.0631 | 0.0850 | 0.0883 [0.0842, 0.0921] | 0.259 |
| User-kNN | 0.0642 | 0.0887 | 0.0910 [0.0867, 0.0948] | 0.187 |
| ALS | 0.0594 | 0.0922 | 0.0882 [0.0845, 0.0919] | 0.316 |
| BPR (own) | 0.0585 | 0.0817 | 0.0822 [0.0790, 0.0852] | 0.353 |
| **EASE (own)** | **0.0709** | **0.1032** | **0.1014 [0.0971, 0.1054]** | 0.226 |

EASE is the most accurate model at every training fraction (100%, 50%, 20%). At 20% of the training data four personalised models fall below Most Popular.

**Part 3.** MMR with cosine distance on genre vectors is free down to lambda = 0.8 (NDCG@10 0.1015 against 0.1014; diversity 0.662 to 0.719; calibration error 0.646 to 0.535), then accuracy falls (lambda = 0.7: -2.7%). Coverage and Gini do not improve: genre diversity is not exposure diversity.

## Quick start

```
# 1. Get MovieLens 1M (GroupLens terms apply): https://grouplens.org/datasets/movielens/1m/
#    Unzip it. You need the folder that directly contains ratings.dat, movies.dat, users.dat.

# 2. Environment (tested with Python 3.14 on Windows; versions pinned in requirements.txt)
python -m venv .venv
.venv\Scripts\Activate.ps1            # Windows PowerShell; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
set OPENBLAS_NUM_THREADS=1             # avoids a BLAS thread warning (PowerShell: $env:OPENBLAS_NUM_THREADS = "1")

# 3. Reproduce
python run_all.py   --data-dir /path/to/ml-1m                                   # Part 1
python run_part2.py --data-dir /path/to/ml-1m --out-dir outputs_part2_v2        # Part 2 (about 40 min)
python run_part3.py --data-dir /path/to/ml-1m --part2-dir outputs_part2_v2      # Part 3 (about 1 min)
```

Useful options: `--quick` (tiny smoke test), `--reuse-tuning` (Part 2: reuse `best_configs.json`, tuning only families that are missing), `--skip-als` (if `implicit` is not installed).

## Evaluation protocol (all parts)

- Ratings >= 4 are positive/relevant; all items the user already rated are excluded from the ranking.
- Per-user chronological split: each user's earliest 80% of ratings are train, the next 10% validation, the last 10% test. Hyperparameters are chosen on validation only; the final model is refit on train+validation.
- Ranking against the full catalogue (3,706 items); Precision@10, Recall@10, NDCG@10 and catalogue coverage@10.
- Intervals: 95% percentile bootstrap over users (1,000 resamples); model comparisons are paired.

## Part 2 - models

| Model | Paradigm | Implementation |
|---|---|---|
| Most Popular, Item-kNN | baselines (Part 1), re-tuned with the same budget | `models.py` |
| User-kNN | neighbourhood CF | `models_p2.py` (NumPy/SciPy) |
| ALS | latent-factor CF | library `implicit` (wrapper in `models_p2.py`) |
| **BPR-MF** | latent-factor CF, ranking loss | **self-implemented**, `bpr.py` (NumPy only) |
| **EASE** | linear item-item autoencoder, closed form | **self-implemented**, `ease.py` (NumPy only) |

- **Tuning:** validation only; 18 configurations per family, or the whole grid when it is smaller (EASE 13, item-kNN 18, Most Popular 12).
- **Disaggregation:** low/high activity users (median 89 ratings) and head/long-tail items (741 most-rated films = head).
- **Sparsity ablation:** 100% / 50% / 20% of train+validation interactions kept; hyperparameters fixed from 100%; candidate set unchanged.

## Part 3 - Track A: diversity and popularity bias

- **Base model:** EASE (lambda = 750, from Part 2).
- **Intervention:** MMR over EASE's top-100 candidates: pick `argmax lam * rel(i) - (1 - lam) * max_{j chosen} sim(i, j)`. `rel` is the EASE score scaled to [0, 1] per user; lam = 1 is plain EASE, lam = 0 pure diversification.
- **Item representation and distance:** 18-dimensional multi-hot genre vectors; distance = cosine distance, `1 - cos(g_i, g_j)`. Jaccard-based diversity is reported as a second, independent check.
- **Measures:** intra-list diversity (mean pairwise cosine distance in the top 10), catalogue coverage@10, Gini of item exposure, calibration error (KL between the genre mix of the user's positive history and that of the list, smoothing 0.01; total variation also reported).
- **Sweep:** lam in {1, 0.95, 0.9, 0.85, 0.8, 0.7, ..., 0}; frontier, cost by user group and item type, and a pool-size sensitivity check (N = 30, 100, 300).
- Everything is deterministic. Coverage and Gini are single values for the whole list set and are reported without intervals (a bootstrap over users biases the count of distinct items).

```
python run_part3.py --data-dir /path/to/ml-1m --part2-dir outputs_part2_v2
python export_part3.py outputs_part3                       # writes workbook_part3a_diversity.csv
python investigate_part3.py  --data-dir /path/to/ml-1m     # which items MMR removes and adds; paired CI for tail recall
python investigate_part3b.py --data-dir /path/to/ml-1m     # who loses and who gains long-tail hits
```

## Checks

```
python tests/check_metrics.py      # metrics vs scikit-learn and direct definitions (needs scikit-learn)
python tests/check_bpr.py          # gradients vs finite differences, hand-computed update, negative sampling
python tests/check_ease.py         # closed form vs explicit constrained ridge regressions
python tests/check_models_p2.py    # user-kNN vs a loop implementation; ALS wrapper
python tests/check_analysis.py     # disaggregation and paired-CI helpers vs brute force
python tests/check_part3.py        # MMR vs a slow reference, hand-computed ILD / Gini / calibration
```

`python tests/make_fake_ml1m.py fake_ml1m` writes a small synthetic dataset in ML-1M format for smoke tests.

## Repository layout

```
run_all.py            Part 1 entry point
run_part2.py          Part 2 entry point (models, tuning, seeds, disaggregation, sparsity)
run_part3.py          Part 3A entry point (MMR sweep, cost by group, sensitivity)
investigate_part3.py, investigate_part3b.py   follow-up analyses for the report
export_workbook.py    Part 2 workbook CSVs;  export_part3.py   Part 3A workbook CSV
bpr.py, ease.py       SELF-IMPLEMENTED BPR and EASE
diversity.py          genre matrix, MMR re-ranker, diversity / Gini / calibration metrics
models.py, models_p2.py   Most Popular, item-kNN; user-kNN, ALS wrapper
analysis.py           paired CIs, disaggregation groups, subsampling
data.py, metrics.py, eda.py, results.py, report.py
tests/                checks listed above
```

## Reproducibility and limitations

- One command per part regenerates every reported number; no intermediate files are needed besides Part 2's `best_configs.json` for Part 3.
- Single data split: intervals cover user sampling (and seeds for ALS/BPR), not variation of the split or of tuning.
- The per-user split respects each user's own time order but not a global one, which may make results optimistic; most users rate within one session.
- EASE was added after the first full Part 2 run showed that BPR trailed the kNN models; its hyperparameter was chosen on validation only.
- Cosine distance on multi-hot genre vectors favours films with more genres (they look less similar to single-genre films already chosen); see the Part 3 section of the report.

## Data and acknowledgements

MovieLens 1M is provided by GroupLens Research and is not redistributed here. Harper, F. M. and Konstan, J. A. (2015), *The MovieLens Datasets: History and Context*, ACM TiiS 5(4). EASE: Steck, H. (2019), *Embarrassingly shallow autoencoders for sparse data*, WWW. BPR: Rendle et al. (2009), UAI.

## AI assistance

Claude (Anthropic) assisted with writing and debugging the code, writing the tests, analysing the result files and drafting the report. The author ran all code, checked the results, and is responsible for everything submitted. <!-- Edit to match your report. -->
