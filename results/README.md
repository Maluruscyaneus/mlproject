# results/

Written by the scripts:

| File | Producer | Content |
|---|---|---|
| `metrics.csv` | `step2_models.py` | test/val metrics by `split` (time / rand) x `subset` (all, len1, len2, len3-5, len6+, len>=2) x `model` x `order` x `seed` |
| `feature_importance_lgbm.csv` | `step2_models.py` | LightGBM split gain for the 21 features |
| `training_log.csv` | `step2_models.py` | per-epoch weighted CE loss and validation score (0.5*(PR-AUC_cart+PR-AUC_tx)) for every sequence run |
| `preds/<tag>.npz` | `step2_models.py` | test-set probabilities (`y`, `p` shape (n,3), `pre_len`) for calibration / error analysis |
| `../analysis/...` | `step3_analysis.py` | tables t1-t6 and figures fig1-fig6 |
| `../results_capacity/capacity_metrics.csv` (copied here as `capacity_metrics.csv`) | `step2b_capacity.py` | capacity-check metrics (GRU h128 / 2x64) by seed x subset |

Committed in this repository: `metrics.csv`, `feature_importance_lgbm.csv`, `training_log.csv`, `capacity_metrics.csv`, `preds/*.npz` (19 files) and the `../analysis/` tables/figures produced by `step3_analysis.py` from these predictions. Raw `events.csv` and `session_data/` are not committed; running `step1_prepare.py` -> `step2_models.py` -> `step3_analysis.py` regenerates everything in about 7 minutes. The numbers in the top-level README come from the files in this folder.

Expected main numbers (time split, test, mean of 3 seeds): GRU-time PR-AUC(tx)=.5217, GRU-shuffle .4029, LightGBM .5486, Blend .5730.
Capacity check (step2b): GRU h128 PR-AUC(tx)=.5310, GRU 2x64 .5209 -- both below LightGBM .5486.
