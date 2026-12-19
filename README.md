# Session-level Next-Action Prediction on Retailrocket

Code for the Machine Learning course project:

> **会话内多行为序列能否预测下一步行为？——Retailrocket 上的顺序消融、代价敏感决策与混合模型分析**

Given a user's session prefix (events separated by a 30-minute inactivity gap), predict the type of the next event: `view` / `addtocart` / `transaction`.
The project asks a narrow empirical question: **how much of the predictive signal comes from the order of multi-behavior events, rather than from a behavior set or from model capacity?**
We answer it with an order-controlled ablation (real time / shuffle / reverse / mean-pool), add a calibration and cost-sensitive analysis, and evaluate a simple probability blend.

> Dataset: [Retailrocket Recommender System Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) (Kaggle, CC BY-NC-SA 4.0). Only `events.csv` is used.

---

## Environment Setup

The code was run on a Kaggle Notebook (single NVIDIA T4/P100 GPU) with Python 3.13 and Kaggle's preinstalled stack. Exact versions of that run were not recorded; `requirements.txt` lists the required packages with conservative lower bounds.

- `torch` (CUDA build; the code also falls back to CPU)
- `numpy`
- `pandas`
- `pyarrow` (for parquet)
- `scikit-learn`
- `lightgbm`
- `matplotlib`

```bash
pip install -r requirements.txt
```

---

## Getting Started

### 1. Data

Download `events.csv` from the Kaggle dataset page above and place it at `data/events.csv`:

```text
data/events.csv     # timestamp, visitorid, event, itemid, transactionid
```

`item_properties_*.csv` and `category_tree.csv` are not used in this project.

### 2. Preprocess (`step1_prepare.py`)

```bash
python step1_prepare.py
```

- Reads `data/events.csv`, splits sessions by a 30-minute gap, keeps sessions with length >= 2, builds the 21 prefix features, the prefix event sequences and the train/val/test splits.
- Outputs to `session_data/`: `sess_table.parquet`, `prefix_events.parquet`, `item_vocab.csv`.
- About 20 s on CPU.

### 3. Train and evaluate (`step2_models.py`)

```bash
python step2_models.py
```

- Trains M0 (majority), M1 (LogisticRegression / LightGBM), M2 (GRU / mean-pool bag) and M3 (GRU-shuffle / GRU-reverse), each with 3 seeds, plus one random-split control.
- Outputs to `results/`: `metrics.csv`, `feature_importance_lgbm.csv`, `training_log.csv` (per-epoch loss / validation score), `preds/<tag>.npz`.
- About 5 min on one T4/P100 (13 sequence runs of ~20 s each: 12 main runs + 1 random-split control, plus LightGBM/LogReg).

### 4. Analysis and figures (`step3_analysis.py`)

```bash
python step3_analysis.py
```

- Builds calibration (ECE / Brier), cost-sensitive thresholds, strata, blend-weight sweep, error profile, and six figures.
- Outputs to `analysis/`: `tables/t1_main.csv` ... `t6_error_profile.csv`, `figures/fig*.png`.
- Under 1 min.

### 5. Capacity check (`step2b_capacity.py`)

```bash
python step2b_capacity.py
```

- Re-trains GRU-time with hidden 128 (1 layer) and hidden 64 (2 layers), 3 seeds, same features / loss / early stopping / test sessions as step2; answers "is the GBDT advantage only because the GRU is small?" (no: .5310 / .5209 vs LightGBM .5486).
- Outputs `results_capacity/capacity_metrics.csv`; about 2--3 min.

All paths can be overridden with environment variables (`EVENTS_CSV`, `SESSION_DIR`, `RESULTS_DIR`, `ANALYSIS_DIR`, `SESSION_PARQUET`, `METRICS_CSV`, `PREDS_DIR`, `CAPACITY_DIR`); the defaults are the paths shown above.

---

## Repository Structure

```text
mlproject/
├── README.md
├── requirements.txt
├── step1_prepare.py          # sessions, labels, 21 features, sequences, splits
├── step2_models.py           # M0/M1/M2/M3 + Blend inputs, metrics, preds
├── step3_analysis.py         # tables t1-t6, figures fig1-fig6
├── step2b_capacity.py        # capacity check (h128 / 2x64), 2-3 min
├── data/README.md            # where to put events.csv
├── results/
│   ├── README.md
│   ├── metrics.csv           # all metrics (split x subset x seed x model)
│   ├── feature_importance_lgbm.csv
│   ├── training_log.csv      # per-epoch train loss / val score (step2)
│   ├── capacity_metrics.csv  # step2b capacity check
│   └── preds/*.npz           # 19 test-probability files used by step3
├── analysis/
│   ├── tables/               # t1_main.csv ... t6_error_profile.csv
│   └── figures/              # fig1_order_ablation.png ... fig6_time_vs_rand.png
└── assets/                   # figures embedded in this README
```

---

## Main Results

Time-based test split (57,407 sessions), mean over seeds {42, 2024, 7}. PR-AUC uses one-vs-rest average precision; the random baselines equal the class priors (transaction 2.51%, addtocart 4.22%).

| Model | Order | PR-AUC (transaction) | PR-AUC (addtocart) | macro-F1 |
|---|---|---|---|---|
| M0 Majority | — | .0251 | .0422 | .3217 |
| M1 LogisticRegression | — | .4278 | .0871 | .5174 |
| M1 LightGBM | — | .5486 | .1309 | .5406 |
| M2 Bag (mean-pool) | none | .4280 ± .0086 | .1205 ± .0040 | .5504 ± .0025 |
| M3 GRU | shuffle | .4029 ± .0235 | .1119 ± .0033 | .5395 ± .0009 |
| M3 GRU | reverse | .4904 ± .0168 | .1183 ± .0095 | .5583 ± .0018 |
| M2 GRU | **time** | .5217 ± .0082 | .1254 ± .0055 | .5647 ± .0007 |
| Blend (0.5 LightGBM + 0.5 GRU-time) | — | **.5730** | **.1455** | **.5844** |

<sub>M0/M1 are single runs; Blend averages the GRU probabilities over the 3 seeds and uses a fixed 0.5/0.5 weight (a prior, not tuned on the test set).</sub>

<img src="assets/fig1_order.png" width="760" alt="Order ablation: PR-AUC of GRU-time / reverse / shuffle / mean-pool bag">

Key observations (the `analysis/` folder in this repository holds the tables and figures written by `step3_analysis.py`; the images embedded below are re-plotted versions of the same values):

- **Order matters, and it is not capacity.** With the same GRU, embeddings, 21 tabular features, optimizer and seed, `time` beats `shuffle` by 29.5% relative (.5217 vs .4029); `shuffle` is even slightly below the unordered mean-pool bag (.4280). On the `pre_len >= 2` subset the gap is +31.2% (.5588 vs .4260).
- **`reverse` sits in between** (.4904): reversing still keeps adjacent co-occurrences but loses direction/recency.
- **A strong GBDT is still the best single model** on this task (LightGBM .5486 vs GRU-time .5217). This negative result is reported as is; a capacity check with hidden 128 or a 2-layer GRU still stays below it (transaction PR-AUC .5310 / .5209).
- **The equal-weight blend** improves both classes over either single model (.5730 / .1455 / .5844); its weight curve is flat over w in [0.25, 0.70] for PR-AUC.

<img src="assets/fig6_blend.png" width="620" alt="Blend weight sensitivity: PR-AUC and macro-F1 as a function of the GRU weight">

- **Calibration and cost.** LightGBM is over-confident on addtocart (ECE .226); GRU-time gives .084. When a false alert is cheap relative to a missed purchase (cost ratio <= 0.2), GRU-time and Blend reach a lower normalized cost than LightGBM at the same cost ratio (e.g. 0.2606 / 0.2593 vs 0.3206 at r = 0.1).

<img src="assets/fig4_cost.png" width="620" alt="Normalized cost at the optimal threshold for cost ratios 1, 0.2, 0.1 and 0.05">

- **Strata.** 86.3% of test transaction positives have an addtocart earlier in the same session; missed transactions are short sessions without cart (13.7% of positives).

<img src="assets/fig2_subset.png" width="620" alt="Transaction PR-AUC by prefix length (pre_len = 1, 2, >= 3) for LightGBM, GRU-time, GRU-shuffle and Blend">

---

## Protocol at a Glance

- **Sessions.** Same `visitorid`, new session when the gap to the previous event is > 30 minutes. 1,761,675 sessions in total; 382,712 have length >= 2 and form the sample. Prefix length: median 1, p90 5, p99 18 (truncated to 30 for the sequence models).
- **Label / input.** Label = type of the last event in the session (`view=0`, `addtocart=1`, `transaction=2`); input = all earlier events of the session (prefix). No future event enters any feature.
- **Splits.** Primary: 70/15/15 by session end time (cut-offs 2015-08-02 04:36 UTC and 2015-08-25 20:33 UTC). A stratified random split is kept only as a leakage control.
- **Order ablation.** GRU-time / GRU-shuffle / GRU-reverse / Bag share the same event encoder, readout features, class weights and seeds. `last_ev` is the only order-dependent tabular feature, and it is rewritten to the last event type after permutation in shuffle/reverse so that the condition cannot leak the true order.
- **Training.** Class-weighted cross entropy with `w_c ∝ sqrt(N / (3 N_c))`, Adam lr 1e-3, batch 1024, up to 20 epochs, early stopping (patience 4) on validation mean PR-AUC of addtocart and transaction. Seeds: 42, 2024, 7.
- **Tabular features (21).** `pre_len`, `n_view`, `n_cart`, `n_tx`, `n_uniq`, `has_cart`, `has_tx`, `repeat_ratio`, `pre_dur`, `cart_ratio`, `hour`, `dow`, `sin_h`, `cos_h`, `gap_mean`, `last_ev`, `last_item_pop`, `last_item_cart`, `last_item_tx`, `last_item_cart_rate`, `mean_item_pop`. Item-level statistics use training-split prefixes only.
- **Cost definition.** For the transaction class at threshold `tau`: `C(tau) = (r * FP(tau) + FN(tau)) / P`, with `r` the cost of a false alert divided by the cost of a missed purchase; `C = 1` corresponds to never flagging.
