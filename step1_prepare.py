"""Retailrocket session-level next-action prediction - Step 1: data preparation.

Splits the event log into sessions (30-minute inactivity gap), keeps sessions of
length >= 2, builds the 21 prefix features, the prefix event sequences, the
time-based split (70/15/15 by session end time) and a stratified random split
used only as a control.

Usage:
    python step1_prepare.py
    EVENTS_CSV=/path/events.csv SESSION_DIR=/path/out python step1_prepare.py

Outputs (in SESSION_DIR):
    sess_table.parquet     one row per session: sid, y (0/1/2), n, t_start, t_end,
                           split, split_rand and 21 prefix features
    prefix_events.parquet  prefix events: sid, pos, item_idx, ev, gap_min
    item_vocab.csv         itemid -> item_idx (items with prefix frequency >= 5 in train)
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("EVENTS_CSV", os.path.join(BASE_DIR, "data", "events.csv"))
OUT = os.environ.get("SESSION_DIR", os.path.join(BASE_DIR, "session_data"))
os.makedirs(OUT, exist_ok=True)

# ---------------- 1. Load and clean ----------------
ev = pd.read_csv(DATA).drop_duplicates()
ev = ev.sort_values(["visitorid", "timestamp"], kind="mergesort").reset_index(drop=True)
ev["ev"] = ev["event"].map({"view": 0, "addtocart": 1, "transaction": 2}).astype("int8")

gap = ev.groupby("visitorid", sort=False)["timestamp"].diff() / 60000.0
ev["gap_min"] = gap.fillna(0.0).astype("float32")
new_sess = gap.isna() | (gap > 30)
ev["sess"] = new_sess.groupby(ev["visitorid"], sort=False).cumsum().astype("int32")
ev["sid"] = ev.groupby(["visitorid", "sess"], sort=False).ngroup().astype("int32")
ev["pos"] = ev.groupby("sid", sort=False).cumcount().astype("int32")

# ---------------- 2. Session table and labels ----------------
sess = (
    ev.groupby("sid", sort=False)
    .agg(n=("ev", "size"), y=("ev", "last"), t_start=("timestamp", "first"), t_end=("timestamp", "last"))
    .reset_index()
)
print("all sessions:", len(sess))
sess = sess[sess["n"] >= 2].sort_values("t_end").reset_index(drop=True)
print("sessions with n>=2:", len(sess))
print("label distribution:\n", sess["y"].value_counts().sort_index())

# Time-based split: 70/15/15 by session end time
c1, c2 = sess["t_end"].quantile([0.70, 0.85]).astype("int64")
sess["split"] = np.where(sess["t_end"] <= c1, "train", np.where(sess["t_end"] <= c2, "val", "test"))
print("time split window:", pd.to_datetime(c1, unit="ms"), "|", pd.to_datetime(c2, unit="ms"))

# Random split control (stratified)
sess["split_rand"] = "test"
idx = np.arange(len(sess))
i_tr, i_tmp = train_test_split(idx, test_size=0.30, random_state=42, stratify=sess["y"].values)
i_va, i_te = train_test_split(i_tmp, test_size=0.50, random_state=42, stratify=sess["y"].values[i_tmp])
sess.loc[i_tr, "split_rand"] = "train"
sess.loc[i_va, "split_rand"] = "val"
sess.loc[i_te, "split_rand"] = "test"

# ---------------- 3. Prefix events (last event excluded) ----------------
keep_sid = set(sess["sid"])
ev = ev[ev["sid"].isin(keep_sid)].copy()
last_pos = sess.set_index("sid")["n"] - 1
ev["last_pos"] = ev["sid"].map(last_pos).astype("int32")
pre = ev[ev["pos"] < ev["last_pos"]].copy()
del ev

pre["is_cart"] = (pre["ev"] == 1).astype("int8")
pre["is_tx"] = (pre["ev"] == 2).astype("int8")

p = (
    pre.groupby("sid", sort=False)
    .agg(
        pre_len=("ev", "size"),
        n_cart=("is_cart", "sum"),
        n_tx=("is_tx", "sum"),
        n_uniq=("itemid", "nunique"),
        t_p1=("timestamp", "last"),
        t_first=("timestamp", "first"),
        gap_mean=("gap_min", "mean"),
        last_item=("itemid", "last"),
        last_ev=("ev", "last"),
    )
    .reset_index()
)
p["n_view"] = p["pre_len"] - p["n_cart"] - p["n_tx"]
p["has_cart"] = (p["n_cart"] > 0).astype("int8")
p["has_tx"] = (p["n_tx"] > 0).astype("int8")
p["repeat_ratio"] = 1.0 - p["n_uniq"] / p["pre_len"]
p["pre_dur"] = ((p["t_p1"] - p["t_first"]) / 60000.0).astype("float32")
p["cart_ratio"] = (p["n_cart"] / p["pre_len"]).astype("float32")

ts = pd.to_datetime(p["t_p1"], unit="ms", utc=True)
p["hour"] = ts.dt.hour.astype("int8")
p["dow"] = ts.dt.dayofweek.astype("int8")
p["sin_h"] = np.sin(2 * np.pi * p["hour"] / 24).astype("float32")
p["cos_h"] = np.cos(2 * np.pi * p["hour"] / 24).astype("float32")

# Global statistics from training-session prefixes only (no future information)
tr_pre = pre[pre["sid"].isin(sess.loc[sess["split"] == "train", "sid"])]
pop_v = tr_pre.loc[tr_pre["ev"] == 0].groupby("itemid").size()
pop_c = tr_pre.loc[tr_pre["ev"] == 1].groupby("itemid").size()
pop_t = tr_pre.loc[tr_pre["ev"] == 2].groupby("itemid").size()

p["last_item_pop"] = p["last_item"].map(pop_v).fillna(0).astype("int32")
p["last_item_cart"] = p["last_item"].map(pop_c).fillna(0).astype("int32")
p["last_item_tx"] = p["last_item"].map(pop_t).fillna(0).astype("int32")
p["last_item_cart_rate"] = ((p["last_item_cart"] + 1) / (p["last_item_pop"] + 10)).astype("float32")

pre["_pop"] = pre["itemid"].map(pop_v).fillna(0).astype("float32")
p["mean_item_pop"] = pre.groupby("sid", sort=False)["_pop"].mean().reindex(p["sid"]).values

# ---------------- 4. Merge and print split statistics ----------------
d = sess.merge(p.drop(columns=["t_p1", "t_first", "last_item"]), on="sid", how="left")
for col in ["pre_len", "n_view", "n_cart", "n_tx", "n_uniq", "has_cart", "has_tx",
            "repeat_ratio", "pre_dur", "cart_ratio", "hour", "dow", "sin_h", "cos_h",
            "gap_mean", "last_ev", "last_item_pop", "last_item_cart", "last_item_tx",
            "last_item_cart_rate", "mean_item_pop"]:
    if d[col].isna().any():
        print("WARN NaN in", col, int(d[col].isna().sum()))

print("\n[time split] counts:\n", d.groupby(["split", "y"]).size().unstack(fill_value=0))
print("\n[time split] ratios:\n", d.groupby("split")["y"].value_counts(normalize=True).unstack().round(4))
print("\n[random split] ratios:\n", d.groupby("split_rand")["y"].value_counts(normalize=True).unstack().round(4))
print("\npre_len describe:\n", d["pre_len"].describe(percentiles=[0.5, 0.9, 0.99]))

# ---------------- 5. Sequence vocabulary and outputs ----------------
cnt = tr_pre["itemid"].value_counts()
vocab = cnt[cnt >= 5]
item2idx = {it: i + 1 for i, it in enumerate(vocab.index)}
pre["item_idx"] = pre["itemid"].map(item2idx).fillna(0).astype("int32")
print("vocab size (train freq>=5):", len(item2idx), "| UNK share:",
      round(float((pre["item_idx"] == 0).mean()), 4))

d.to_parquet(f"{OUT}/sess_table.parquet", index=False)
pre[["sid", "pos", "item_idx", "ev", "gap_min"]].to_parquet(f"{OUT}/prefix_events.parquet", index=False)
pd.DataFrame({"itemid": list(vocab.index), "item_idx": range(1, len(vocab) + 1)}).to_csv(
    f"{OUT}/item_vocab.csv", index=False)
print("\nsaved to", OUT)
