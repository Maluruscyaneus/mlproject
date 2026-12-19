# results/

Written by the scripts:

| File | Producer | Content |
|---|---|---|
| `metrics.csv` | `step2_models.py` | test/val metrics by `split` (time / rand) x `subset` (all, len1, len2, len3-5, len6+, len>=2) x `model` x `order` x `seed` |
| `feature_importance_lgbm.csv` | `step2_models.py` | LightGBM split gain for the 21 features |
| `preds/<tag>.npz` | `step2_models.py` | test-set probabilities (`y`, `p` shape (n,3), `pre_len`) for calibration / error analysis |
| `../analysis/...` | `step3_analysis.py` | tables t1-t6 and figures fig1-fig6 |
| `../results_capacity/capacity_metrics.csv` (copied here as `capacity_metrics.csv`) | `step2b_capacity.py` | capacity-check metrics (GRU h128 / 2x64) by seed x subset |

Only `capacity_metrics.csv` is currently committed as a result record. `metrics.csv`, `feature_importance_lgbm.csv`, `preds/*.npz`, `analysis/` and the raw data are excluded by `.gitignore` (generated artefacts / large); running `step1_prepare.py` -> `step2_models.py` -> `step3_analysis.py` regenerates all of them in about 7 minutes. The numbers in the top-level README are the outputs from the original Kaggle run and are regenerated identically by these scripts under the same seeds.

Expected main numbers (time split, test, mean of 3 seeds): GRU-time PR-AUC(tx)=.5217, GRU-shuffle .4029, LightGBM .5486, Blend .5730.
Capacity check (step2b): GRU h128 PR-AUC(tx)=.5310, GRU 2x64 .5209 -- both below LightGBM .5486.
