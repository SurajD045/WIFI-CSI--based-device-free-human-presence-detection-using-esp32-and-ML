"""Train empty / present / moving classifiers from your collected CSI CSVs.

Install:  pip install pandas numpy scikit-learn joblib
Run:      python train_model.py data\\room1\\session3_room1.csv data\\room2\\session3_room2.csv
          (or pass the combined CSV; wildcards like data\\*.csv also work)

It trains ONE model per receiver (= per room) and saves it to models\\.
"""
import sys, re, glob, os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

WINDOW = 50          # packets per sample (~0.5 s at 100 pkt/s). Motion needs a window, not one packet.
MIN_WINDOWS_PER_CLASS = 10
KEEP_LABELS = ["empty", "present", "moving"]
BINARY = "--binary" in sys.argv          # empty vs occupied (present+moving merged)
MOTION_ONLY = "--motion-only" in sys.argv  # drop static per-subcarrier fingerprint features
BY_SESSION = "--by-session" in sys.argv   # hold out whole recording sessions (strictest, most honest test)
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]

# ---------------------------------------------------------------- load
paths = []
for a in ARGS:
    paths += glob.glob(a)
if not paths:
    sys.exit("Usage: python train_model.py file1.csv file2.csv ...")

df = pd.concat([pd.read_csv(p).assign(source_file=os.path.basename(p)) for p in paths], ignore_index=True)
print("Columns found:", list(df.columns))

# find the label column (the one that contains 'empty')
label_col = None
for c in ["label", "condition", "room_label", "state"]:
    if c in df.columns and df[c].astype(str).str.lower().isin(KEEP_LABELS).any():
        label_col = c
        break
if label_col is None:
    sys.exit("Could not find a label column containing empty/present/moving. Edit label_col in the script.")
print("Using label column:", label_col)

for c, default in [("receiver_id", "rx"), ("session_id", "s0"), ("interval_id", "0")]:
    if c not in df.columns:
        df[c] = default

df[label_col] = df[label_col].astype(str).str.lower()
df = df[df[label_col].isin(KEEP_LABELS) & df["csi_data"].notna()].copy()
print("Labeled rows:", len(df))
print(df.groupby(["receiver_id", label_col]).size())


# ---------------------------------------------------------------- features
def parse_csi(s):
    v = np.array(re.findall(r"-?\d+", str(s)), dtype=np.float32)
    if len(v) < 4 or len(v) % 2:
        return None
    amp = np.sqrt(v[0::2] ** 2 + v[1::2] ** 2)       # amplitude per subcarrier
    nz = amp[amp > 0]
    return amp / nz.mean() if len(nz) else None       # remove gain/scale changes per packet


def window_features(amps, rssi):
    A = np.array(amps)                               # (W, S)
    per_sub_std = A.std(axis=0)
    total = A.mean(axis=1)                           # one value per packet
    diffs = np.abs(np.diff(A, axis=0))
    csi_feats = np.concatenate([
        *([] if MOTION_ONLY else [A.mean(axis=0)]),  # static fingerprint (off with --motion-only)
        per_sub_std,                                 # motion per subcarrier
        [per_sub_std.mean(), per_sub_std.max(), total.mean(), total.std(), diffs.mean(), diffs.max()],
    ])
    rssi_feats = np.array([rssi.mean(), rssi.std(), rssi.max() - rssi.min()])
    return csi_feats, rssi_feats


def build_dataset(d):
    X_csi, X_rssi, y, groups = [], [], [], []
    for (rx, sess, itv, lab), g in d.groupby(["receiver_id", "session_id", "interval_id", label_col], sort=False):
        amps = [parse_csi(s) for s in g["csi_data"]]
        rssi = g["rssi"].to_numpy(dtype=float)
        ok = [i for i, a in enumerate(amps) if a is not None]
        if not ok:
            continue
        # keep only the most common CSI length
        lens = pd.Series([len(amps[i]) for i in ok]).mode()[0]
        ok = [i for i in ok if len(amps[i]) == lens]
        for start in range(0, len(ok) - WINDOW + 1, WINDOW):      # non-overlapping windows
            idx = ok[start:start + WINDOW]
            c, r = window_features([amps[i] for i in idx], rssi[idx])
            X_csi.append(c); X_rssi.append(r); y.append(lab); groups.append(str(sess) if BY_SESSION else f"{sess}|{itv}|{lab}")
    return np.array(X_csi), np.array(X_rssi), np.array(y), np.array(groups)


# ---------------------------------------------------------------- train / evaluate
def models():
    return {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0),
    }


def evaluate(X, y, groups, name_prefix=""):
    n_groups = len(set(groups))
    n_splits = min(5, n_groups)
    if n_splits < 2:
        print("  Not enough separate intervals/sessions for cross-validation. Collect more.")
        return {}
    cv = GroupKFold(n_splits=n_splits)
    results = {}
    for name, m in models().items():
        pred = cross_val_predict(m, X, y, cv=cv, groups=groups)
        acc, f1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
        results[name] = (f1, acc, pred)
        print(f"  {name_prefix}{name:20s} accuracy={acc:.3f}  macro-F1={f1:.3f}")
    return results


os.makedirs("models", exist_ok=True)

for rx, d in df.groupby("receiver_id"):
    print(f"\n================ Receiver {rx} ================")
    X_csi, X_rssi, y, groups = build_dataset(d)
    if BINARY and len(y):
        y = np.where(y == "empty", "empty", "occupied")
    if len(y) == 0:
        print("No usable windows."); continue
    counts = pd.Series(y).value_counts()
    print("Windows per class:", counts.to_dict(), "| separate groups:", len(set(groups)))
    if counts.min() < MIN_WINDOWS_PER_CLASS or len(counts) < 2:
        print(f"Need at least {MIN_WINDOWS_PER_CLASS} windows in each of >=2 classes. Record longer / more intervals.")
        continue

    print("\nBaseline: RSSI-only")
    evaluate(X_rssi, y, groups, "RSSI  ")
    print("\nCSI features")
    res = evaluate(X_csi, y, groups, "CSI   ")
    if not res:
        continue

    best = max(res, key=lambda k: res[k][0])
    f1, acc, pred = res[best]
    print(f"\nBest CSI model: {best}  (macro-F1 {f1:.3f})")
    labels = [str(x) for x in sorted(set(y))]
    print(classification_report(y, pred, labels=labels, zero_division=0))
    print("Confusion matrix (rows = true, cols = predicted):", labels)
    print(confusion_matrix(y, pred, labels=labels))

    final = models()[best].fit(X_csi, y)
    suffix = ("_bysession" if BY_SESSION else "") + ("_binary" if BINARY else "") + ("_motion" if MOTION_ONLY else "")
    out = os.path.join("models", f"model_{rx}{suffix}.joblib")
    joblib.dump({"model": final, "window": WINDOW, "labels": labels, "motion_only": MOTION_ONLY, "binary": BINARY, "n_features": X_csi.shape[1]}, out)
    print("Saved", out)
