"""Retailrocket session-level next-action prediction - Step 3: analysis layer.

Reads the artifacts of step1/step2 (session table, metrics.csv, preds/*.npz) and
produces analysis tables and figures:
    tables/t1_main.csv           main results (mean +/- std)
    tables/t2_calibration.csv    ECE / Brier per class
    tables/t3_cost.csv           cost-sensitive thresholds
    tables/t4_funnel.csv         strata: has_cart, last event, prefix length
    tables/t5_blend.csv          blend weight sweep
    tables/t6_error_profile.csv  missed vs hit transactions
    figures/fig*.png             order ablation, prefix strata, calibration,
                                 cost, feature importance, time-vs-random

Usage:
    python step3_analysis.py
    SESSION_PARQUET=... METRICS_CSV=... PREDS_DIR=... ANALYSIS_DIR=... python step3_analysis.py
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("ANALYSIS_DIR", os.path.join(BASE_DIR, "analysis"))
os.makedirs(f"{OUT}/tables", exist_ok=True)
os.makedirs(f"{OUT}/figures", exist_ok=True)


def find(names, roots=("/kaggle/working", "/kaggle/input")):
    for root in roots:
        hits = []
        for n in names:
            hits += glob.glob(f"{root}/**/{n}", recursive=True)
        if hits:
            return hits
    raise FileNotFoundError(f"{names} not found under kaggle dirs")


sess_path = os.environ.get("SESSION_PARQUET", os.path.join(BASE_DIR, "session_data", "sess_table.parquet"))
metrics_path = os.environ.get("METRICS_CSV", os.path.join(BASE_DIR, "results", "metrics.csv"))
pred_dir = os.environ.get("PREDS_DIR", os.path.join(BASE_DIR, "results", "preds"))
if not os.path.exists(sess_path):
    sess_path = find(["sess_table.parquet"])[0]
if not os.path.exists(metrics_path):
    metrics_path = find(["metrics.csv"])[0]
if not os.path.isdir(pred_dir):
    pred_dir = os.path.dirname(find(["M1_lgbm_time.npz"])[0])
print("sess:", sess_path, "\nmetrics:", metrics_path, "\npred_dir:", pred_dir)

d = pd.read_parquet(sess_path)
mt = pd.read_csv(metrics_path)
te_mask = (d["split"] == "test").values
te = d.loc[te_mask].reset_index(drop=True)
y = te["y"].values
plen = te["pre_len"].values


def loadp(tag):
    z = np.load(f"{pred_dir}/{tag}.npz")
    assert np.array_equal(z["y"], y), f"y mismatch: {tag}"
    return z["p"].astype("float64")


def mdict(yy, p):
    return dict(
        pr_auc_cart=average_precision_score((yy == 1).astype(int), p[:, 1]),
        pr_auc_tx=average_precision_score((yy == 2).astype(int), p[:, 2]),
        macro_f1=f1_score(yy, p.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0),
        f1_cart=f1_score((yy == 1).astype(int), (p.argmax(1) == 1).astype(int)),
        f1_tx=f1_score((yy == 2).astype(int), (p.argmax(1) == 2).astype(int)),
    )


SEEDS = [42, 2024, 7]
P = {
    "LGBM": loadp("M1_lgbm_time"),
    "LogReg": loadp("M1_logreg_time"),
    "GRU_time": np.mean([loadp(f"seq_time_split_s{s}") for s in SEEDS], axis=0),
    "GRU_shuffle": np.mean([loadp(f"seq_shuffle_split_s{s}") for s in SEEDS], axis=0),
    "GRU_reverse": np.mean([loadp(f"seq_reverse_split_s{s}") for s in SEEDS], axis=0),
    "Bag": np.mean([loadp(f"bag_time_split_s{s}") for s in SEEDS], axis=0),
}
P["Blend(0.5 LGBM + 0.5 GRU_t)"] = 0.5 * P["LGBM"] + 0.5 * P["GRU_time"]

# ---------------- T1 main table (mean +/- std from metrics.csv) ----------------
sel = mt[(mt.split == "time") & (mt.subset.isin(["all", "len>=2", "len1", "len2", "len3-5", "len6+"]))]
t1 = (sel.groupby(["model", "order", "subset"])[["pr_auc_cart", "pr_auc_tx", "macro_f1", "f1_cart", "f1_tx"]]
      .agg(["mean", "std"]).round(4))
t1.to_csv(f"{OUT}/tables/t1_main.csv")
print("\n== T1 main (subset=all) ==\n", t1.xs("all", level="subset").sort_values(("pr_auc_tx", "mean"), ascending=False).to_string())

# ---------------- T2 calibration (ECE / Brier / reliability bins) ----------------
def ece_bins(yb, p, nb=15):
    bins = np.linspace(0, 1, nb + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, nb - 1)
    ece, n = 0.0, len(p)
    rows = []
    for b in range(nb):
        m = idx == b
        if m.sum() == 0:
            continue
        conf, acc = float(p[m].mean()), float(yb[m].mean())
        ece += m.sum() / n * abs(acc - conf)
        rows.append(dict(bin=b, lo=bins[b], hi=bins[b + 1], n=int(m.sum()), conf=conf, acc=acc))
    brier = float(np.mean((p - yb) ** 2))
    return float(ece), brier, rows


rows, rel = [], {}
for name in ["LGBM", "GRU_time", "Blend(0.5 LGBM + 0.5 GRU_t)"]:
    p = P[name]
    for cls, cname in [(1, "addtocart"), (2, "transaction")]:
        e, br, r = ece_bins((y == cls).astype(int), p[:, cls])
        rows.append(dict(model=name, cls=cname, ece15=round(e, 4), brier=round(br, 4),
                         base_rate=round(float((y == cls).mean()), 4)))
        rel[(name, cname)] = pd.DataFrame(r)
pd.DataFrame(rows).to_csv(f"{OUT}/tables/t2_calibration.csv", index=False)
print("\n== T2 calibration ==\n", pd.DataFrame(rows).to_string(index=False))

# ---------------- T3 cost-sensitive thresholds ----------------
NEG = int((y != 2).sum())
POS = int((y == 2).sum())
taus = np.round(np.arange(0.02, 0.95, 0.01), 3)
cost_rows = []
for name in ["LGBM", "GRU_time", "Blend(0.5 LGBM + 0.5 GRU_t)"]:
    ptx = P[name][:, 2]
    for r in [1.0, 0.2, 0.1, 0.05]:
        rec = []
        for t in taus:
            pred = ptx >= t
            fp = int((pred & (y != 2)).sum())
            fn = int((~pred & (y == 2)).sum())
            rec.append((t, (r * fp + fn) / POS, fp, fn))
        rec = np.array(rec)
        j = int(rec[:, 1].argmin())
        t_opt, c_opt = float(rec[j, 0]), float(rec[j, 1])
        j5 = int(np.abs(rec[:, 0] - 0.5).argmin())
        pred = ptx >= t_opt
        tp = int((pred & (y == 2)).sum())
        cost_rows.append(dict(
            model=name, cost_ratio=r, tau_opt=t_opt, cost_opt=round(c_opt, 4),
            cost_at_05=round(float(rec[j5, 1]), 4), cost_none=1.0,
            cost_all=round(r * NEG / POS, 4),
            precision_tx=round(tp / max(pred.sum(), 1), 4), recall_tx=round(tp / POS, 4),
        ))
t3 = pd.DataFrame(cost_rows)
t3.to_csv(f"{OUT}/tables/t3_cost.csv", index=False)
print("\n== T3 cost ==\n", t3.to_string(index=False))

# ---------------- T4 strata (has_cart / last event / prefix length) ----------------
te["has_cart"] = te["has_cart"].astype(int)
te["last_ev"] = te["last_ev"].astype(int)
strata = {
    "has_cart=0": te["has_cart"].values == 0,
    "has_cart=1": te["has_cart"].values == 1,
    "last_ev=addtocart": te["last_ev"].values == 1,
    "last_ev!=addtocart": te["last_ev"].values != 1,
    "pre_len=1": plen == 1,
    "pre_len=2": plen == 2,
    "pre_len>=3": plen >= 3,
}
t4 = []
for sname, m in strata.items():
    yy = y[m]
    for name in ["LGBM", "GRU_time", "GRU_shuffle", "Blend(0.5 LGBM + 0.5 GRU_t)"]:
        pp = P[name][m]
        if (yy == 2).any():
            pr = round(float(average_precision_score((yy == 2).astype(int), pp[:, 2])), 4)
            rr = round(float(((pp[:, 2] >= 0.5) & (yy == 2)).sum() / max((yy == 2).sum(), 1)), 4)
        else:
            pr = rr = np.nan
        t4.append(dict(stratum=sname, model=name, n=int(m.sum()), n_pos_tx=int((yy == 2).sum()),
                       pos_rate=round(float((yy == 2).mean()), 4), pr_auc_tx=pr, recall_tx_05=rr))
t4 = pd.DataFrame(t4)
t4.to_csv(f"{OUT}/tables/t4_funnel.csv", index=False)
print("\n== T4 strata ==\n", t4.to_string(index=False))

# ---------------- T5 blend weights (equal weight as prior; not tuned on test) ----------------
t5 = []
for w in [0.0, 0.25, 0.5, 0.7, 1.0]:
    pb = (1 - w) * P["LGBM"] + w * P["GRU_time"]
    t5.append(dict(w_gru=w, **{k: round(v, 4) for k, v in mdict(y, pb).items()}))
t5 = pd.DataFrame(t5)
t5.to_csv(f"{OUT}/tables/t5_blend.csv", index=False)
print("\n== T5 blend ==\n", t5.to_string(index=False))

# ---------------- T6 error profile (missed vs hit transactions) ----------------
blend = P["Blend(0.5 LGBM + 0.5 GRU_t)"]
hit = (blend[:, 2] >= 0.5)
tx_mask = y == 2
prof = []
for tag, m in [("missed_tx", tx_mask & ~hit), ("hit_tx", tx_mask & hit)]:
    sub = te[m]
    prof.append(dict(group=tag, n=int(m.sum()),
                     pre_len_mean=round(float(sub["pre_len"].mean()), 2),
                     pre_len_median=round(float(sub["pre_len"].median()), 1),
                     has_cart_rate=round(float(sub["has_cart"].mean()), 3),
                     last_ev_cart_rate=round(float((sub["last_ev"] == 1).mean()), 3),
                     mean_hist_gap=round(float(sub["gap_mean"].mean()), 2),
                     pre_dur_median=round(float(sub["pre_dur"].median()), 2)))
prof = pd.DataFrame(prof)
prof.to_csv(f"{OUT}/tables/t6_error_profile.csv", index=False)
print("\n== T6 error profile ==\n", prof.to_string(index=False))

# ---------------- Fig 1: order ablation (all sessions / pre_len >= 2) ----------------
def gv(mod, order, subset, metric, agg):
    s = mt[(mt.split == "time") & (mt.model == mod) & (mt.order == order) & (mt.subset == subset)][metric]
    return float(s.mean()) if agg == "mean" else float(s.std())


lbl = {(True, "time"): "GRU-time", (True, "shuffle"): "GRU-shuffle", (True, "reverse"): "GRU-reverse",
       (False, "time"): "Bag"}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, metric in zip(axes, ["pr_auc_tx", "pr_auc_cart"]):
    x, vals, errs = np.arange(2), [], []
    for k, (is_seq, order) in enumerate([(True, "time"), (True, "reverse"), (True, "shuffle"), (False, "time")]):
        mod = "M2_gru" if is_seq else "M2_bag"
        v = [gv(mod, order, "all", metric, "mean"), gv(mod, order, "len>=2", metric, "mean")]
        s = [gv(mod, order, "all", metric, "std"), gv(mod, order, "len>=2", metric, "std")]
        ax.bar(x + (k - 1.5) * 0.2, v, 0.2, yerr=s, capsize=2, label=lbl[(is_seq, order)])
    ax.set_xticks(x)
    ax.set_xticklabels(["all sessions", "pre_len>=2"])
    ax.set_title(metric)
    ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/figures/fig1_order_ablation.png", dpi=150)
plt.close(fig)

# Fig 2: PR-AUC by prefix length
fig, ax = plt.subplots(figsize=(7.5, 3.8))
subs = ["len1", "len2", "len3-5", "len6+"]
mods = [("M1_lgbm", "-", "LGBM"), ("M2_gru", "time", "GRU-time"), ("M2_gru", "shuffle", "GRU-shuffle"), ("M2_bag", "time", "Bag")]
w = 0.2
for k, (mod, order, tag) in enumerate(mods):
    v = [mt[(mt.split == "time") & (mt.model == mod) & (mt.order == order) & (mt.subset == s)]["pr_auc_tx"].mean() for s in subs]
    ax.bar(np.arange(len(subs)) + (k - 1.5) * w, v, w, label=tag)
ax.set_xticks(np.arange(len(subs)))
ax.set_xticklabels(subs)
ax.set_ylabel("PR-AUC (transaction)")
ax.set_title("Transaction PR-AUC by prefix length")
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/figures/fig2_subset.png", dpi=150)
plt.close(fig)

# Fig 3: reliability curves (tx / cart)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, cname in zip(axes, ["transaction", "addtocart"]):
    for name in ["LGBM", "GRU_time", "Blend(0.5 LGBM + 0.5 GRU_t)"]:
        r = rel[(name, cname)]
        r = r[r["n"] >= 30]
        ax.plot(r["conf"], r["acc"], marker="o", ms=3, lw=1.2, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("predicted prob")
    ax.set_ylabel("empirical frequency")
    ax.set_title(f"Reliability: {cname}")
    ax.grid(alpha=0.3)
axes[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/figures/fig3_reliability.png", dpi=150)
plt.close(fig)

# Fig 4: cost curves (cost ratio 0.1: FP cost = 0.1 x FN cost)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for name, c in [("LGBM", "tab:blue"), ("GRU_time", "tab:orange"), ("Blend(0.5 LGBM + 0.5 GRU_t)", "tab:green")]:
    ptx = P[name][:, 2]
    costs = []
    for t in taus:
        pred = ptx >= t
        costs.append((0.1 * (pred & (y != 2)).sum() + (~pred & (y == 2)).sum()) / POS)
    ax.plot(taus, costs, lw=1.3, label=name, color=c)
ax.set_xlabel("threshold on p(transaction)")
ax.set_ylabel("normalized cost (FP=0.1, FN=1)")
ax.set_title("Cost vs threshold")
ax.grid(alpha=0.3)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/figures/fig4_cost.png", dpi=150)
plt.close(fig)

# Fig 5: LightGBM feature importance (top 10)
imp_path = os.path.join(os.path.dirname(metrics_path), "feature_importance_lgbm.csv")
if os.path.exists(imp_path):
    imp = pd.read_csv(imp_path, index_col=0).iloc[:10].iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.barh(range(len(imp)), imp.iloc[:, 0].values)
    ax.set_yticks(range(len(imp)))
    ax.set_yticklabels(imp.index, fontsize=8)
    ax.set_xlabel("split gain")
    ax.set_title("LightGBM feature importance (top 10)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/figures/fig5_importance.png", dpi=150)
    plt.close(fig)

# Fig 6: time split vs random split (transaction PR-AUC)
fig, ax = plt.subplots(figsize=(5.6, 3.6))
labels = ["LGBM", "GRU-time"]
for i, (mod, order, tag) in enumerate([("M1_lgbm", "-", "LGBM"), ("M2_gru", "time", "GRU")]):
    tv = mt[(mt.split == "time") & (mt.model == mod) & (mt.order == order) & (mt.subset == "all")]["pr_auc_tx"].mean()
    rv = mt[(mt.split == "rand") & (mt.model == mod) & (mt.order == order) & (mt.subset == "all")]["pr_auc_tx"].mean()
    ax.bar([i - 0.18, i + 0.18], [tv, rv], 0.35, label=None)
    ax.text(i - 0.18, tv + 0.005, f"{tv:.3f}", ha="center", fontsize=8)
    ax.text(i + 0.18, rv + 0.005, f"{rv:.3f}", ha="center", fontsize=8)
ax.set_xticks([0, 1])
ax.set_xticklabels(labels)
ax.set_ylabel("PR-AUC (transaction)")
ax.set_title("time split (left bar) vs random split (right bar)")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/figures/fig6_time_vs_rand.png", dpi=150)
plt.close(fig)

print("\ndone:", OUT)
