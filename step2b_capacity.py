"""Capacity robustness check for GRU-time (step 2b).

Re-trains the time-order GRU with larger capacity under the *same* protocol
as step2_models.py (same seeds, same 21 features, same loss, same early
stopping, same test sessions):
    A) hidden=128, 1 layer
    B) hidden=64,  2 layers
and reports PR-AUC / macro-F1 on the time-split test set (mean +/- sd over
seeds {42, 2024, 7}).

Question answered: is the negative result "LightGBM > GRU-time" explained
by an under-sized GRU?  If larger capacity still does not beat 0.5486
(transaction PR-AUC), the conclusion is robust to this obvious objection.

Usage (Kaggle Notebook, same session where step1 produced session_data):
    paste this file into a cell and run it
    or: python step2b_capacity.py
Optional env vars: WORK_DIR (default /kaggle/working or current dir),
                   SESSION_DIR, CAPACITY_DIR.

Outputs (in CAPACITY_DIR, default <WORK_DIR>/results_capacity):
    capacity_metrics.csv   metrics by model x seed x subset
"""
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if os.path.isdir("/kaggle/working/session_data"):
    WORK = "/kaggle/working"
elif os.path.isdir(os.path.join(HERE, "session_data")):
    WORK = HERE
else:
    WORK = os.environ.get("WORK_DIR", os.getcwd())
IN = os.environ.get("SESSION_DIR", os.path.join(WORK, "session_data"))
OUT = os.environ.get("CAPACITY_DIR", os.path.join(WORK, "results_capacity"))
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

L = 30
EPOCHS = 20
PATIENCE = 4
SEEDS = [42, 2024, 7]
CONFIGS = [("M2_gru_h128", 128, 1), ("M2_gru_2x64", 64, 2)]  # (name, hidden, num_layers)
FEATS = ["pre_len", "n_view", "n_cart", "n_tx", "n_uniq", "has_cart", "has_tx",
         "repeat_ratio", "pre_dur", "cart_ratio", "hour", "dow", "sin_h", "cos_h",
         "gap_mean", "last_ev", "last_item_pop", "last_item_cart", "last_item_tx",
         "last_item_cart_rate", "mean_item_pop"]

print("device:", DEVICE, "| session dir:", IN, "| out dir:", OUT)

# ---------------- 1. Load data and build tensors (identical to step2) ----------------
d = pd.read_parquet(f"{IN}/sess_table.parquet")
pre = pd.read_parquet(f"{IN}/prefix_events.parquet")
pre = pre.sort_values(["sid", "pos"], kind="mergesort").reset_index(drop=True)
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

_m = d["split"].values == "train"
_mu, _sd = d.loc[_m, FEATS].mean(), d.loc[_m, FEATS].std().replace(0, 1)
Xall = torch.from_numpy((((d[FEATS] - _mu) / _sd).values).astype("float32")).to(DEVICE)
N_FEAT = Xall.shape[1]
TR = np.where(d["split"].values == "train")[0]
VA = np.where(d["split"].values == "val")[0]
TE = np.where(d["split"].values == "test")[0]
y_all = d["y"].values
print("table:", d.shape, "| tensor:", item.shape, "| N_ITEMS:", N_ITEMS,
      "| train/val/test:", len(TR), len(VA), len(TE))


class SeqModelCap(nn.Module):
    def __init__(self, n_items, n_beh, d_emb=32, h=64, n_layers=1, n_feat=0):
        super().__init__()
        self.ie = nn.Embedding(n_items, d_emb, padding_idx=0)
        self.be = nn.Embedding(n_beh, 8, padding_idx=0)
        self.d_in = d_emb + 8 + 2
        self.rnn = nn.GRU(self.d_in, h, num_layers=n_layers, batch_first=True)
        self.head = nn.Linear(h + n_feat, 3)

    def forward(self, it, bh, gp, mask, lens, xf):
        x = torch.cat([self.ie(it), self.be(bh), gp.unsqueeze(-1),
                       mask_pos(mask, lens).unsqueeze(-1)], dim=-1)
        packed = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        _, hn = self.rnn(packed)
        h = hn[-1]
        return self.head(torch.cat([h, xf], dim=-1))


def mask_pos(mask, lens):
    B, T = mask.shape
    cols = torch.arange(T, device=mask.device).unsqueeze(0)
    pos = (lens.unsqueeze(1) - 1 - cols).float().clamp(min=0) / 10.0
    return pos * mask.float()


def make_batch(row_idx, rng):
    """Time order only (no permutation); rng kept for signature parity."""
    it = item[row_idx].copy()
    bh = beh[row_idx].copy()
    gp = gap[row_idx].copy()
    ln = lengths[row_idx]
    cols = np.arange(L)[None, :]
    xf = Xall[row_idx].clone()
    mask = torch.from_numpy(cols < ln[:, None])
    return (torch.from_numpy(it).long().to(DEVICE), torch.from_numpy(bh).long().to(DEVICE),
            torch.from_numpy(gp).to(DEVICE), mask.to(DEVICE),
            torch.from_numpy(ln).to(DEVICE), xf)


@torch.no_grad()
def predict_cap(model, rows_):
    model.eval()
    out = []
    for s in range(0, len(rows_), 2048):
        idx = rows_[s:s + 2048]
        it, bh, gp, mk, ln, xf = make_batch(idx, None)
        out.append(torch.softmax(model(it, bh, gp, mk, ln, xf), dim=1).cpu().numpy())
    return np.vstack(out)


# ---------------- 2. Metrics ----------------
ROWS = []


def metric_dict(y, p):
    out = {
        "pr_auc_cart": average_precision_score((y == 1).astype(int), p[:, 1]),
        "pr_auc_tx": average_precision_score((y == 2).astype(int), p[:, 2]),
        "macro_f1": f1_score(y, p.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0),
        "f1_cart": f1_score((y == 1).astype(int), (p.argmax(1) == 1).astype(int)),
        "f1_tx": f1_score((y == 2).astype(int), (p.argmax(1) == 2).astype(int)),
        "acc": float((p.argmax(1) == y).mean()),
    }
    return out


def record(model, seed, y_all_, p_all_, plen_all_):
    for name, mask in [("all", np.ones(len(y_all_), bool)),
                       ("len>=2", plen_all_ >= 2),
                       ("len1", plen_all_ == 1), ("len2", plen_all_ == 2),
                       ("len3-5", (plen_all_ >= 3) & (plen_all_ <= 5)),
                       ("len6+", plen_all_ >= 6)]:
        if mask.sum() == 0:
            continue
        m = metric_dict(y_all_[mask], p_all_[mask])
        m.update({"model": model, "order": "time", "seed": seed, "split": "time",
                  "subset": name, "n": int(mask.sum())})
        ROWS.append(m)


# ---------------- 3. Train one config x one seed ----------------
def train_cap(tag, h, n_layers, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    ytr = y_all[TR]
    cnt = np.bincount(ytr, minlength=3).astype("float32")
    w = torch.tensor((len(ytr) / (3 * cnt)) ** 0.5, dtype=torch.float32, device=DEVICE)
    lossf = nn.CrossEntropyLoss(weight=w)
    model = SeqModelCap(N_ITEMS, N_BEH, h=h, n_layers=n_layers, n_feat=N_FEAT).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, best_state, bad = -1.0, None, 0
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(TR)
        tot = 0.0
        for s in range(0, len(perm), 1024):
            idx = perm[s:s + 1024]
            it, bh, gp, mk, ln, xf = make_batch(idx, rng)
            opt.zero_grad()
            loss = lossf(model(it, bh, gp, mk, ln, xf),
                         torch.from_numpy(y_all[idx]).long().to(DEVICE))
            loss.backward()
            opt.step()
            with torch.no_grad():
                tot += float(loss.detach()) * len(idx)
        pv = predict_cap(model, VA)
        score = 0.5 * (average_precision_score(y_all[VA] == 1, pv[:, 1]) +
                       average_precision_score(y_all[VA] == 2, pv[:, 2]))
        if score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        print(f"  {tag} seed{seed} ep{ep} loss={tot/len(perm):.4f} val={score:.4f}")
        if bad >= PATIENCE:
            break
    model.load_state_dict(best_state)
    p = predict_cap(model, TE)
    dt = time.time() - t0
    n_par = sum(p_.numel() for p_ in model.parameters())
    record(tag, seed, y_all[TE], p, d["pre_len"].values[TE])
    print(f"{tag} s{seed}: best_val={best:.4f} time={dt:.1f}s params={n_par}")
    return dt, n_par


# ---------------- 4. Run ----------------
PARAMS = {}
for tag, h, n_layers in CONFIGS:
    for seed in SEEDS:
        _, n_par = train_cap(tag, h, n_layers, seed)
        PARAMS[tag] = n_par

res = pd.DataFrame(ROWS)
res = res[["model", "order", "seed", "split", "subset", "n", "pr_auc_cart", "pr_auc_tx",
           "macro_f1", "f1_cart", "f1_tx", "acc"]].sort_values(["model", "subset", "seed"])
res.to_csv(f"{OUT}/capacity_metrics.csv", index=False)

cols = ["pr_auc_cart", "pr_auc_tx", "macro_f1", "f1_cart", "f1_tx"]
print("\n===== CAPACITY test (time split, 3 seeds, subset=all) =====")
print(res[res.subset == "all"].groupby("model")[cols].agg(["mean", "std"]).round(4).to_string())
print("\n===== CAPACITY test (time split, 3 seeds, subset=len>=2) =====")
print(res[res.subset == "len>=2"].groupby("model")[cols].agg(["mean", "std"]).round(4).to_string())
print("\nparams:", PARAMS)

# side-by-side reference from the main run, if metrics.csv is present
ref_path = os.path.join(os.path.dirname(IN.rstrip("/")), "results", "metrics.csv")
if os.path.exists(ref_path):
    mt = pd.read_csv(ref_path)
    ref = mt[(mt["split"] == "time") & (mt["subset"] == "all") &
             (((mt["model"] == "M2_gru") & (mt["order"] == "time")) | (mt["model"] == "M1_lgbm"))]
    print("\n===== reference from results/metrics.csv (subset=all) =====")
    print(ref.groupby(["model", "order"])[cols].agg(["mean", "std"]).round(4).to_string())

print("\nsaved:", f"{OUT}/capacity_metrics.csv")
