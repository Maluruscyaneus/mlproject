"""Retailrocket session-level next-action prediction - Step 2: models and evaluation.

Trains and evaluates the baselines and order-controlled sequence models:
    M0  majority class
    M1  LogisticRegression / LightGBM on 21 tabular prefix features
    M2  GRU (real time order) and mean-pool "bag" on prefix events + the 21 features
    M3  identical GRU with permuted (shuffle) or reversed prefix events
    M4  Blend = 0.5 * P(LightGBM) + 0.5 * mean_seed P(GRU-time)

Usage:
    python step2_models.py
    SESSION_DIR=/path/session_data RESULTS_DIR=/path/results python step2_models.py

Outputs (in RESULTS_DIR):
    metrics.csv                   metrics by split x seed x subset x model
    feature_importance_lgbm.csv   LightGBM split gain
    preds/<tag>.npz               test probabilities (y, p, pre_len)
"""

import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN = os.environ.get("SESSION_DIR", os.path.join(BASE_DIR, "session_data"))
OUT = os.environ.get("RESULTS_DIR", os.path.join(BASE_DIR, "results"))
os.makedirs(f"{OUT}/preds", exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
L = 30
SEEDS = [42, 2024, 7]
EPOCHS = 20
PATIENCE = 4

# ---------------- 1. Load data ----------------
d = pd.read_parquet(f"{IN}/sess_table.parquet")
pre = pd.read_parquet(f"{IN}/prefix_events.parquet")
pre = pre.sort_values(["sid", "pos"], kind="mergesort").reset_index(drop=True)
print("table:", d.shape, "| prefix events:", pre.shape, "| device:", DEVICE)

FEATS = ["pre_len", "n_view", "n_cart", "n_tx", "n_uniq", "has_cart", "has_tx",
         "repeat_ratio", "pre_dur", "cart_ratio", "hour", "dow", "sin_h", "cos_h",
         "gap_mean", "last_ev", "last_item_pop", "last_item_cart", "last_item_tx",
         "last_item_cart_rate", "mean_item_pop"]

# ---------------- 2. Evaluation helpers ----------------
def metric_dict(y, p):
    out = {
        "pr_auc_cart": average_precision_score((y == 1).astype(int), p[:, 1]),
        "pr_auc_tx": average_precision_score((y == 2).astype(int), p[:, 2]),
        "macro_f1": f1_score(y, p.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0),
        "f1_cart": f1_score((y == 1).astype(int), (p.argmax(1) == 1).astype(int)),
        "f1_tx": f1_score((y == 2).astype(int), (p.argmax(1) == 2).astype(int)),
        "acc": float((p.argmax(1) == y).mean()),
    }
    try:
        out["roc_auc_macro"] = roc_auc_score(y, p, multi_class="ovr", average="macro", labels=[0, 1, 2])
    except ValueError:
        out["roc_auc_macro"] = np.nan
    return out


def bucket_of(plen):
    return np.select([plen == 1, plen == 2, plen <= 5], ["len1", "len2", "len3-5"], "len6+")


ROWS = []


def record(model, order, seed, split_col, y_all, p_all, plen_all):
    for name, mask in [("all", np.ones(len(y_all), bool)),
                       ("len>=2", plen_all >= 2),
                       ("len1", plen_all == 1), ("len2", plen_all == 2),
                       ("len3-5", (plen_all >= 3) & (plen_all <= 5)),
                       ("len6+", plen_all >= 6)]:
        if mask.sum() == 0:
            continue
        m = metric_dict(y_all[mask], p_all[mask])
        m.update({"model": model, "order": order, "seed": seed, "split": split_col,
                  "subset": name, "n": int(mask.sum())})
        ROWS.append(m)


def save_preds(tag, y, p, plen):
    np.savez_compressed(f"{OUT}/preds/{tag}.npz", y=y, p=p.astype("float32"), pre_len=plen)


def onehot_probs(y, classes=(0, 1, 2)):
    p = np.zeros((len(y), 3), dtype="float32")
    p[np.arange(len(y)), y] = 1.0
    return p


# ---------------- 3. M0 Majority ----------------
for split_col, name in [("split", "time"), ("split_rand", "rand")]:
    te = d[d[split_col] == "test"]
    tr = d[d[split_col] == "train"]
    major = int(tr["y"].mode().iloc[0])
    p = np.zeros((len(te), 3), dtype="float32")
    p[:, major] = 1.0
    record("M0_majority", "-", 0, name, te["y"].values, p, te["pre_len"].values)
    save_preds(f"M0_majority_{name}", te["y"].values, p, te["pre_len"].values)
    print("M0", name, "major =", major, "acc =", round(float((p.argmax(1) == te["y"].values).mean()), 3))

# ---------------- 4. M1 LogisticRegression / LightGBM ----------------
for split_col, name in [("split", "time"), ("split_rand", "rand")]:
    tr = d[d[split_col] == "train"]
    va = d[d[split_col] == "val"]
    te = d[d[split_col] == "test"]
    Xtr, ytr = tr[FEATS].values.astype("float32"), tr["y"].values
    Xva, yva = va[FEATS].values.astype("float32"), va["y"].values
    Xte, yte = te[FEATS].values.astype("float32"), te["y"].values

    sc = StandardScaler().fit(Xtr)
    t0 = time.time()
    lr = LogisticRegression(max_iter=200, class_weight="balanced", n_jobs=-1)
    lr.fit(sc.transform(Xtr), ytr)
    p = lr.predict_proba(sc.transform(Xte))
    print(f"M1 LogReg {name}: {time.time()-t0:.1f}s")
    record("M1_logreg", "-", 0, name, yte, p, te["pre_len"].values)
    save_preds(f"M1_logreg_{name}", yte, p, te["pre_len"].values)

    t0 = time.time()
    clf = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.05, num_leaves=63,
                             objective="multiclass", num_class=3, class_weight="balanced",
                             n_jobs=-1, random_state=42, verbose=-1)
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)],
            callbacks=[lgb.early_stopping(50, verbose=False)])
    p = clf.predict_proba(Xte)
    print(f"M1 LGBM {name}: {time.time()-t0:.1f}s best_iter={clf.best_iteration_} "
          f"val_pr_tx={average_precision_score((yva==2), clf.predict_proba(Xva)[:,2]):.4f}")
    record("M1_lgbm", "-", 0, name, yte, p, te["pre_len"].values)
    save_preds(f"M1_lgbm_{name}", yte, p, te["pre_len"].values)
    if name == "time":
        imp = pd.Series(clf.feature_importances_, index=FEATS).sort_values(ascending=False)
        imp.to_csv(f"{OUT}/feature_importance_lgbm.csv")
        print(imp.head(10).to_string())

# ---------------- 5. Sequence tensors (last L events) ----------------
n = len(d)
idx_map = pd.Series(np.arange(n), index=d["sid"].values)
tail = pre.groupby("sid", sort=False).tail(L).copy()
tail["k"] = tail.groupby("sid", sort=False).cumcount()
tail["row"] = tail["sid"].map(idx_map).values.astype("int64")
rows, ks = tail["row"].values, tail["k"].values

item = np.zeros((n, L), dtype="int32")
beh = np.zeros((n, L), dtype="int8")
gap = np.zeros((n, L), dtype="float32")
item[rows, ks] = tail["item_idx"].values + 1          # 0=PAD, 1=UNK, 2..=known
beh[rows, ks] = tail["ev"].values + 1                 # 0=PAD, 1..3
gap[rows, ks] = np.log1p(tail["gap_min"].values) / 5.0
lengths = np.minimum(d["pre_len"].values, L).astype("int64")
N_ITEMS = int(item.max()) + 1
N_BEH = 4
print("tensor:", item.shape, "N_ITEMS:", N_ITEMS, "len mean:", round(float(lengths.mean()), 2))

# Same 21 tabular features as M1 (standardized on time-split train rows), concatenated at the readout layer
_m = d["split"].values == "train"
_mu, _sd = d.loc[_m, FEATS].mean(), d.loc[_m, FEATS].std().replace(0, 1)
Xall = torch.from_numpy((((d[FEATS] - _mu) / _sd).values).astype("float32")).to(DEVICE)
N_FEAT = Xall.shape[1]


class SeqModel(nn.Module):
    def __init__(self, n_items, n_beh, d_emb=32, h=64, mode="seq", n_feat=0):
        super().__init__()
        self.mode = mode
        self.ie = nn.Embedding(n_items, d_emb, padding_idx=0)
        self.be = nn.Embedding(n_beh, 8, padding_idx=0)
        self.d_in = d_emb + 8 + 2
        if mode == "bag":
            self.mlp = nn.Sequential(nn.Linear(self.d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        else:
            self.rnn = nn.GRU(self.d_in, h, batch_first=True)
        self.head = nn.Linear(h + n_feat, 3)

    def forward(self, it, bh, gp, mask, lens, xf):
        x = torch.cat([self.ie(it), self.be(bh), gp.unsqueeze(-1),
                       mask_pos(mask, lens).unsqueeze(-1)], dim=-1)
        if self.mode == "bag":
            m = mask.unsqueeze(-1).float()
            h = self.mlp((x * m).sum(1) / m.sum(1).clamp(min=1))
        else:
            packed = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
            _, h = self.rnn(packed)
            h = h[-1]
        return self.head(torch.cat([h, xf], dim=-1))


def mask_pos(mask, lens):
    B, T = mask.shape
    cols = torch.arange(T, device=mask.device).unsqueeze(0)
    pos = (lens.unsqueeze(1) - 1 - cols).float().clamp(min=0) / 10.0
    return pos * mask.float()


IDX_LASTEV = FEATS.index("last_ev")
_mu_last, _sd_last = float(_mu["last_ev"]), float(_sd["last_ev"])


def make_batch(row_idx, order, rng):
    it = item[row_idx].copy()
    bh = beh[row_idx].copy()
    gp = gap[row_idx].copy()
    ln = lengths[row_idx]
    cols = np.arange(L)[None, :]
    if order == "reverse":
        perm = np.where(cols < ln[:, None], ln[:, None] - 1 - cols, cols)
        it = np.take_along_axis(it, perm, 1)
        bh = np.take_along_axis(bh, perm, 1)
        gp = np.take_along_axis(gp, perm, 1)
    elif order == "shuffle":
        keys = rng.random(it.shape).astype("float32")
        keys = np.where(cols < ln[:, None], keys, 2.0)
        perm = np.argsort(keys, axis=1)
        it = np.take_along_axis(it, perm, 1)
        bh = np.take_along_axis(bh, perm, 1)
        gp = np.take_along_axis(gp, perm, 1)
    xf = Xall[row_idx].clone()
    if order in ("shuffle", "reverse"):
        # last_ev is the only order-dependent tabular feature: use the last event type after permutation
        new_last = bh[np.arange(len(row_idx)), ln - 1].astype("float32") - 1.0
        xf[:, IDX_LASTEV] = torch.from_numpy((new_last - _mu_last) / _sd_last).to(xf.device)
    mask = torch.from_numpy(cols < ln[:, None])
    return (torch.from_numpy(it).long().to(DEVICE), torch.from_numpy(bh).long().to(DEVICE),
            torch.from_numpy(gp).to(DEVICE), mask.to(DEVICE),
            torch.from_numpy(ln).to(DEVICE), xf)


@torch.no_grad()
def predict(model, rows_, order, seed=0):
    model.eval()
    rng = np.random.default_rng(seed + 999)
    out = []
    for s in range(0, len(rows_), 2048):
        idx = rows_[s:s + 2048]
        it, bh, gp, mk, ln, xf = make_batch(idx, order, rng)
        out.append(torch.softmax(model(it, bh, gp, mk, ln, xf), dim=1).cpu().numpy())
    return np.vstack(out)


def train_seq(order, mode, split_col, seed, tag_suffix=""):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tr_rows = np.where(d[split_col].values == "train")[0]
    va_rows = np.where(d[split_col].values == "val")[0]
    te_rows = np.where(d[split_col].values == "test")[0]
    ytr = d["y"].values[tr_rows]
    yva = d["y"].values[va_rows]
    cnt = np.bincount(ytr, minlength=3).astype("float32")
    w = torch.tensor((len(ytr) / (3 * cnt)) ** 0.5, dtype=torch.float32, device=DEVICE)
    lossf = nn.CrossEntropyLoss(weight=w)
    model = SeqModel(N_ITEMS, N_BEH, mode=mode, n_feat=N_FEAT).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, best_state, bad = -1.0, None, 0
    t0 = time.time()
    hist = []
    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(tr_rows)
        tot = 0.0
        for s in range(0, len(perm), 1024):
            idx = perm[s:s + 1024]
            it, bh, gp, mk, ln, xf = make_batch(idx, order, rng)
            opt.zero_grad()
            loss = lossf(model(it, bh, gp, mk, ln, xf), torch.from_numpy(d["y"].values[idx]).long().to(DEVICE))
            loss.backward()
            opt.step()
            with torch.no_grad():
                tot += float(loss.detach()) * len(idx)
        pv = predict(model, va_rows, order, seed)
        score = 0.5 * (average_precision_score(yva == 1, pv[:, 1]) + average_precision_score(yva == 2, pv[:, 2]))
        if score > best:
            best, best_state, bad = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
        print(f"  {order}/{mode} {split_col} seed{seed} ep{ep} loss={tot/len(perm):.4f} val_score={score:.4f}")
        hist.append((ep, tot / len(perm), score))
        if bad >= PATIENCE:
            break
    model.load_state_dict(best_state)
    p = predict(model, te_rows, order, seed)
    dt = time.time() - t0
    tag = f"{mode}_{order}_{split_col}_s{seed}"
    record("M2_gru" if mode == "seq" else "M2_bag", order, seed,
           "time" if split_col == "split" else "rand", d["y"].values[te_rows], p, d["pre_len"].values[te_rows])
    save_preds(tag, d["y"].values[te_rows], p, d["pre_len"].values[te_rows])
    n_par = sum(p_.numel() for p_ in model.parameters())
    print(f"{tag}: best_val={best:.4f} time={dt:.1f}s params={n_par}")
    # archive the per-epoch curve (used for the training-process analysis)
    hpath = f"{OUT}/training_log.csv"
    write_header = not os.path.exists(hpath)
    with open(hpath, "a") as fh:
        if write_header:
            fh.write("order,mode,split,seed,epoch,train_loss,val_score\n")
        for ep, ls, sc in hist:
            fh.write(f"{order},{mode},{split_col},{seed},{ep},{ls:.4f},{sc:.4f}\n")
    return dt, n_par


# ---------------- 6. Main runs: 3 seeds x (GRU time / shuffle / reverse / bag) ----------------
TIMES = {}
for seed in SEEDS:
    for order, mode in [("time", "seq"), ("shuffle", "seq"), ("reverse", "seq"), ("time", "bag")]:
        dt, npar = train_seq(order, mode, "split", seed)
        TIMES.setdefault(f"{mode}_{order}", []).append(dt)

# Random split control: one seed for the sequence model only
train_seq("time", "seq", "split_rand", 42)

# ---------------- 7. Summarize ----------------
res = pd.DataFrame(ROWS)
first = ["model", "order", "seed", "split", "subset", "n", "pr_auc_cart", "pr_auc_tx",
         "roc_auc_macro", "macro_f1", "f1_cart", "f1_tx", "acc"]
res = res[[c for c in first if c in res.columns]].sort_values(["split", "subset", "model", "order", "seed"])
res.to_csv(f"{OUT}/metrics.csv", index=False)
print("\n===== TEST (time split, subset=all) =====")
print(res[(res.split == "time") & (res.subset == "all")]
      .groupby(["model", "order"])[["pr_auc_cart", "pr_auc_tx", "macro_f1", "f1_cart", "f1_tx"]]
      .agg(["mean", "std"]).round(4).to_string())
print("\n===== TEST (time split, subset=len>=2) =====")
print(res[(res.split == "time") & (res.subset == "len>=2")]
      .groupby(["model", "order"])[["pr_auc_cart", "pr_auc_tx"]].agg(["mean", "std"]).round(4).to_string())
print("\n===== time vs rand (subset=all, pr_auc_tx) =====")
print(res[res.subset == "all"].pivot_table(index=["model", "order"], columns="split",
                                           values=["pr_auc_tx", "pr_auc_cart"], aggfunc="mean").round(4).to_string())
print("\nsaved:", f"{OUT}/metrics.csv")
