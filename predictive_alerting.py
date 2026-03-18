"""
Predictive alerting pipeline on the cloud-anomaly-dataset.


Two models are trained and evaluated:
  1. XGBoost  - tabular, uses all non-leaking features.
  2. Temporal CNN - treats rows sorted by timestamp as a time-series;
     slides a context window of W steps to predict H steps ahead.

Usage
-----
python predictive_alerting.py [--dataset PATH] [--test_ratio FLOAT]
                               [-W INT] [-H INT]
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

ARTIFACTS_DIR = Path("artifacts")

THRESHOLD = 0.5
CNN_LR = 1e-3
CNN_EPOCHS = 5
BATCH_SIZE = 128
VERBOSE = True
# MODELS_TO_TRAIN = ["xgboost_windowed", "temporal_cnn"]
# MODELS_TO_TRAIN = ["xgboost_windowed"]
MODELS_TO_TRAIN = ["temporal_cnn"]
# MODELS_TO_TRAIN = []

def parse_args():
    parser = argparse.ArgumentParser(description="Predictive Alerting Pipeline")
    parser.add_argument(
        "--dataset",
        type=str,
        default="cloud-anomaly-dataset.csv",
        help="Path to the CSV dataset.",
    )
    parser.add_argument(
        "-W", type=int, default=50, help="Context history window size (steps)."
    )
    parser.add_argument(
        "-H", type=int, default=3, help="Steps ahead to predict."
    )
    parser.add_argument(
        "--test_ratio", type=float, default=0.2, help="Fraction of data for test set."
    )
    parser.add_argument(
        "--no-train",
        dest="train",
        action="store_false",
        default=True,
        help="Skip training and load saved models from artifacts/.",
    )
    return parser.parse_args()


def load_and_preprocess(dataset_path: str) -> pd.DataFrame:
    df = pd.read_csv(dataset_path)

    df.rename(columns={"Anomaly status": "label"}, inplace=True)
    df["label"] = df["label"].astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%d-%m-%Y %H:%M", errors="coerce")
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["hour"]      = df["timestamp"].dt.hour
    df["dayofweek"]  = df["timestamp"].dt.dayofweek
    df.drop(columns=["vm_id", "timestamp"], inplace=True)

    categorical_cols = ["task_type", "task_priority", "task_status"]
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = df[col].fillna("unknown")
            df[col] = le.fit_transform(df[col].astype(str))
    return df


def print_dataset_stats(df: pd.DataFrame) -> None:
    """Print summary statistics and label distribution."""
    print("\n" + "=" * 70)
    print("DATASET STATISTICS")
    print("=" * 70)
    print(f"  Shape              : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"  Label column       : 'label'")
    print(f"  Features used      : {[c for c in df.columns if c != 'label']}")

    vc = df["label"].value_counts().sort_index()
    print("\n  Label proportions:")
    for lbl, count in vc.items():
        pct = 100.0 * count / len(df)
        print(f"    label={lbl} : {count:,} samples ({pct:.2f}%)")

    numeric_df = df.select_dtypes(include=[np.number]).drop(columns=["label"], errors="ignore")
    print("\n  Numeric feature summary (mean ± std):")
    for col in numeric_df.columns:
        print(f"    {col:35s} mean={numeric_df[col].mean():.3f}  std={numeric_df[col].std():.3f}  "
              f"nan%={100*numeric_df[col].isna().mean():.1f}%")
    print("=" * 70 + "\n")


def split_train_test(df: pd.DataFrame, test_ratio: float):
    n = len(df)
    n_test = int(n * test_ratio)
    n_train = n - n_test
    df_train = df.iloc[:n_train].copy()
    df_test  = df.iloc[n_train:].copy()
    if VERBOSE:
        print(f"Train size : {len(df_train):,}, Test size : {len(df_test):,}")
    return df_train, df_test


def impute_tabular(df_train: pd.DataFrame, df_test: pd.DataFrame):
    feature_cols = [c for c in df_train.columns if c != "label"]
    X_train = df_train[feature_cols].copy()
    y_train = df_train["label"].values
    X_test  = df_test[feature_cols].copy()
    y_test  = df_test["label"].values

    medians = X_train.median()
    X_train.fillna(medians, inplace=True)
    X_test.fillna(medians, inplace=True)

    return X_train.values, y_train, X_test.values, y_test, feature_cols


def make_sliding_windows(X: np.ndarray, y: np.ndarray, W: int, H: int):
    """Build (window, label) pairs; label = max anomaly over the H-step horizon."""
    N, F = X.shape
    n_windows = N - W - H + 1
    if n_windows <= 0:
        return np.empty((0, W, F), dtype=np.float32), np.empty(0, dtype=np.float32)

    X = np.ascontiguousarray(X, dtype=np.float32)
    windows = np.lib.stride_tricks.as_strided(
        X,
        shape=(n_windows, W, F),
        strides=(X.strides[0], X.strides[0], X.strides[1]),
    ).copy()

    y = np.asarray(y)
    y_horizon = np.lib.stride_tricks.as_strided(
        y[W:],
        shape=(n_windows, H),
        strides=(y.strides[0], y.strides[0]),
    )
    labels = y_horizon.max(axis=1).astype(np.float32)
    return windows, labels


def train_xgboost(X_train, y_train, X_test, y_test):
    import xgboost as xgb
    if VERBOSE:
        print("\n" + "─" * 70)
        print("XGBOOST  (tabular, all non-leaking features)")
        print("─" * 70)

    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42,
        n_jobs=1,
        tree_method="hist",
        verbosity=1,
    )
    t0 = time.time()
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )
    print(f"  Fit done in {time.time() - t0:.1f}s", flush=True)

    y_train_pred = model.predict(X_train)
    y_test_pred  = model.predict(X_test)
    return model, y_train_pred, y_test_pred

def summarize_window(X_win):
    """Summarize each window into a feature vector using statistics and trends."""
    deltas = np.diff(X_win, axis=1)
    features = np.concatenate([
        X_win[:, -1, :],                    # current state
        X_win.mean(axis=1),                 # level
        X_win.std(axis=1),                  # variability
        np.percentile(X_win, 10, axis=1),   # lower end
        np.percentile(X_win, 90, axis=1),   # upper end
        deltas.mean(axis=1),                # trend
        deltas.std(axis=1),                 # change volatility
        (X_win[:, -1, :] - X_win[:, 0, :]) / X_win.shape[1],  # slope
    ], axis=1)
    return features


def train_xgboost_windowed(X_train, y_train, X_test, y_test, args):
    import xgboost as xgb 
    if VERBOSE:
        print("\n" + "─" * 70)
        print(f"XGBOOST (WINDOWED)  (W={args.W} context steps, H={args.H} steps ahead)")
        print("─" * 70)

    X_win_train, y_win_train = make_sliding_windows(X_train, y_train, args.W, args.H)
    X_win_test,  y_win_test  = make_sliding_windows(X_test,  y_test,  args.W, args.H)

    if len(X_win_train) == 0 or len(X_win_test) == 0:
        print("  Not enough data to form windows — skipping.")
        return None, None, None, None, None

    X_flat_train = summarize_window(X_win_train)
    X_flat_test  = summarize_window(X_win_test)


    if VERBOSE:
        print(f"  Windowed train samples : {len(X_flat_train):,}  features : {X_flat_train.shape[1]}", flush=True)
        print(f"  Windowed test  samples : {len(X_flat_test):,}", flush=True)

    scale_pos_weight = (y_win_train == 0).sum() / max((y_win_train == 1).sum(), 1)

    model = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42,
        n_jobs=1,
        tree_method="hist",
        verbosity=1,
    )
    t0 = time.time()
    model.fit(
        X_flat_train, y_win_train,
        eval_set=[(X_flat_test, y_win_test)],
        verbose=False,
    )
    print(f"  Fit done in {time.time() - t0:.1f}s", flush=True)

    y_train_pred = model.predict(X_flat_train)
    y_test_pred  = model.predict(X_flat_test)
    return model, y_train_pred, y_test_pred, y_win_train.astype(int), y_win_test.astype(int)


class InceptionResidualBlock(nn.Module):
    def __init__(self, in_channels, bottleneck=16, out_per_branch=32, dropout=0.2):
        super().__init__()

        self.bottleneck = nn.Conv1d(in_channels, bottleneck, kernel_size=1)
        self.conv1 = nn.Conv1d(bottleneck, out_per_branch, kernel_size=1, padding=0)
        self.conv3 = nn.Conv1d(bottleneck, out_per_branch, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(bottleneck, out_per_branch, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(bottleneck, out_per_branch, kernel_size=7, padding=3)

        self.pool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.pool_conv = nn.Conv1d(in_channels, bottleneck, kernel_size=1)

        self.out_channels = 4 * out_per_branch + bottleneck

        self.bn = nn.BatchNorm1d(self.out_channels)
        self.dropout = nn.Dropout1d(dropout)

        if in_channels != self.out_channels:
            self.residual = nn.Conv1d(in_channels, self.out_channels, kernel_size=1)
        else:
            self.residual = nn.Identity()

    def forward(self, x):
        identity = x
        x_b = self.bottleneck(x)

        b1 = F.relu(self.conv1(x_b))
        b2 = F.relu(self.conv3(x_b))
        b3 = F.relu(self.conv5(x_b))
        b4 = F.relu(self.conv7(x_b))
        b5 = F.relu(self.pool_conv(self.pool(x)))

        x = torch.cat([b1, b2, b3, b4, b5], dim=1)
        x = self.bn(x)
        x = self.dropout(x)
        x = x + self.residual(identity)
        return F.relu(x)

class TemporalCNN(nn.Module):
    """Inception-style residual CNN for time-series binary classification."""

    def __init__(self, in_channels):
        super().__init__()

        self.blocks = nn.ModuleList([
            InceptionResidualBlock(in_channels),
            InceptionResidualBlock(144),
        ])

        self.proj = nn.Conv1d(144, 32, kernel_size=1)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        for block in self.blocks:
            x = block(x)

        x = F.relu(self.proj(x))
        return self.head(x).squeeze(-1)


def train_temporal_cnn(X_train, y_train, X_test, y_test, args):
    if VERBOSE:
        print("\n" + "─" * 70)
        print(f"TEMPORAL CNN  (W={args.W} context steps, H={args.H} steps ahead)")
        print("─" * 70)

    # MPS on Intel integrated GPU is unstable in PyTorch 2.x — force CPU.
    device = torch.device("cpu")
    print(f"  Device : {device}", flush=True)

    t0 = time.time()
    print("  Building sliding windows ...", flush=True)
    X_win_train, y_win_train = make_sliding_windows(X_train, y_train, args.W, args.H)
    X_win_test,  y_win_test  = make_sliding_windows(X_test,  y_test,  args.W, args.H)
    print(f"  Windows built in {time.time() - t0:.1f}s", flush=True)

    if VERBOSE:
        print(f"  Train windows : {len(X_win_train):,}   test windows : {len(X_win_test):,}", flush=True)

    if len(X_win_train) == 0 or len(X_win_test) == 0:
        print("  Not enough data to form windows — skipping CNN.")
        return None, None, None

    X_win_train = np.ascontiguousarray(X_win_train, dtype=np.float32)
    y_win_train = np.ascontiguousarray(y_win_train, dtype=np.float32)
    X_win_test  = np.ascontiguousarray(X_win_test,  dtype=np.float32)
    y_win_test  = np.ascontiguousarray(y_win_test,  dtype=np.float32)

    train_ds = TensorDataset(
        torch.from_numpy(X_win_train),
        torch.from_numpy(y_win_train),
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_win_test),
        torch.from_numpy(y_win_test),
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=False, persistent_workers=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False, persistent_workers=False)

    in_channels = X_win_train.shape[2]
    print(f"  Input shape : (batch, {X_win_train.shape[1]}, {in_channels})  —  building model ...", flush=True)
    model = TemporalCNN(in_channels=in_channels).to(device)
    print(f"  Model built, param count : {sum(p.numel() for p in model.parameters()):,}", flush=True)

    pos = y_win_train.sum()
    neg = len(y_win_train) - pos
    pos_weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=CNN_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CNN_EPOCHS)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = ARTIFACTS_DIR / "temporal_cnn_checkpoint.pt"
    start_epoch = 1
    if ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        if ckpt.get("in_channels") == in_channels:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            for _ in range(ckpt["epoch"]):
                scheduler.step()
            start_epoch = ckpt["epoch"] + 1
            print(f"  Resumed from checkpoint at epoch {ckpt['epoch']} (target: {CNN_EPOCHS})", flush=True)
        else:
            print("  Checkpoint in_channels mismatch — starting fresh.", flush=True)

    if start_epoch > CNN_EPOCHS:
        print(f"  Training already complete ({CNN_EPOCHS} epochs done).", flush=True)
    else:
        n_batches = len(train_loader)
        log_every = max(1, n_batches // 10)
        t_train = time.time()
        for epoch in range(start_epoch, CNN_EPOCHS + 1):
            model.train()
            total_loss = 0.0
            t_epoch = time.time()
            for batch_idx, (xb, yb) in enumerate(train_loader):
                xb = xb.to(device)
                yb = yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss   = criterion(logits, yb)
                if torch.isnan(loss):
                    print("  NaN loss detected — check input data for missing/infinite values.", flush=True)
                    return None, None, None, None, None
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item() * len(xb)
                if VERBOSE and (batch_idx + 1) % log_every == 0:
                    elapsed = time.time() - t_epoch
                    pct = (batch_idx + 1) / n_batches * 100
                    print(f"    batch {batch_idx+1:4d}/{n_batches}  ({pct:4.0f}%)  loss={loss.item():.4f}  elapsed={elapsed:.1f}s", flush=True)
            scheduler.step()
            avg_loss = total_loss / len(train_ds)
            print(f"    Epoch {epoch:03d}/{CNN_EPOCHS}  loss={avg_loss:.4f}  epoch_time={time.time()-t_epoch:.1f}s  total={time.time()-t_train:.1f}s", flush=True)
            torch.save({
                "epoch": epoch,
                "in_channels": in_channels,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }, str(ckpt_path))

    def predict(loader):
        model.eval()
        preds = []
        with torch.no_grad():
            for xb, _ in loader:
                logits = model(xb.to(device))
                preds.append((torch.sigmoid(logits) > THRESHOLD).long().cpu().numpy())
        return np.concatenate(preds)

    y_train_pred = predict(train_loader)
    y_test_pred  = predict(test_loader)

    return model, y_train_pred, y_test_pred, y_win_train.astype(int), y_win_test.astype(int)


def report_metrics(name: str, y_true_train, y_pred_train, y_true_test, y_pred_test):
    """Print precision, recall, F1, and accuracy for train and test splits."""
    print(f"\n{'─'*70}")
    print(f"RESULTS  —  {name}")
    print(f"{'─'*70}")

    for split, y_true, y_pred in [
        ("TRAIN", y_true_train, y_pred_train),
        ("TEST ", y_true_test,  y_pred_test),
    ]:
        acc  = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec  = recall_score(y_true, y_pred, zero_division=0)
        f1   = f1_score(y_true, y_pred, zero_division=0)
        print(f"\n  [{split}]")
        print(f"    Accuracy  : {acc:.4f}")
        print(f"    Precision : {prec:.4f}")
        print(f"    Recall    : {rec:.4f}")
        print(f"    F1        : {f1:.4f}")
        print(f"\n    Classification report:")
        rep = classification_report(y_true, y_pred, zero_division=0, digits=4)
        for line in rep.splitlines():
            print(f"      {line}")


def save_artifacts(models: dict, metadata: dict) -> None:
    """Persist trained models and run metadata to artifacts/."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    meta_path = ARTIFACTS_DIR / "metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            prev_metadata = json.load(f)
        prev_models = set(prev_metadata.get("models_trained", []))
    else:
        prev_metadata = {}
        prev_models = set()

    for name, model in models.items():
        import xgboost as xgb
        if model is None:
            continue
        if isinstance(model, xgb.XGBClassifier):
            path = ARTIFACTS_DIR / f"{name}.json"
            model.save_model(str(path))
            if VERBOSE:
                print(f"  Saved {name} to {path}")
        elif isinstance(model, nn.Module):
            path = ARTIFACTS_DIR / f"{name}.pt"
            torch.save(model.state_dict(), str(path))
            if VERBOSE:
                print(f"  Saved {name} to {path}")

    new_models = set(models.keys())
    all_models = sorted((prev_models | new_models) - {k for k, v in models.items() if v is None})
    merged_metadata = dict(prev_metadata)
    merged_metadata.update(metadata)
    merged_metadata["models_trained"] = all_models

    with open(meta_path, "w") as f:
        json.dump(merged_metadata, f, indent=2)
    if VERBOSE:
        print(f"  Saved metadata to {meta_path}")


def load_artifacts() -> tuple[dict, dict]:
    """Load all saved models and metadata from artifacts/."""
    meta_path = ARTIFACTS_DIR / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"No artifacts found at '{ARTIFACTS_DIR}'. Run without --no-train first."
        )
    with open(meta_path) as f:
        metadata = json.load(f)

    models = {}
    for name in metadata.get("models_trained", []):
        if name == "xgboost_windowed":
            import xgboost as xgb
            path = ARTIFACTS_DIR / f"{name}.json"
            if path.exists():
                clf = xgb.XGBClassifier()
                clf.load_model(str(path))
                models[name] = clf
                if VERBOSE:
                    print(f"  Loaded {name} from {path}")
        
        if name == "temporal_cnn":
            path = ARTIFACTS_DIR / f"{name}.pt"
            if path.exists():
                n_features = len(metadata["feature_cols"])
                m = TemporalCNN(in_channels=n_features)
                m.load_state_dict(
                    torch.load(str(path), map_location="cpu", weights_only=True)
                )
                m.eval()
                models[name] = m
                if VERBOSE:
                    print(f"  Loaded {name} from {path}")
    return models, metadata


def predict_xgboost(model, X_train, X_test):
    """Return (train_preds, test_preds) for a tabular XGBoost model."""
    return model.predict(X_train), model.predict(X_test)


def predict_xgboost_windowed(model, X_train, y_train, X_test, y_test, W, H):
    """Return (train_preds, test_preds, y_win_train, y_win_test) for a windowed XGBoost model."""
    X_win_train, y_win_train = make_sliding_windows(X_train, y_train, W, H)
    X_win_test,  y_win_test  = make_sliding_windows(X_test,  y_test,  W, H)
    if len(X_win_train) == 0 or len(X_win_test) == 0:
        return None, None, None, None

    X_flat_train = summarize_window(X_win_train)
    X_flat_test  = summarize_window(X_win_test) 

    return (
        model.predict(X_flat_train),
        model.predict(X_flat_test),
        y_win_train.astype(int),
        y_win_test.astype(int),
    )


def predict_temporal_cnn(model: nn.Module, X_train, y_train, X_test, y_test, W, H):
    """Return (train_preds, test_preds, y_win_train, y_win_test) for a loaded CNN."""
    X_win_train, y_win_train = make_sliding_windows(X_train, y_train, W, H)
    X_win_test,  y_win_test  = make_sliding_windows(X_test,  y_test,  W, H)
    if len(X_win_train) == 0 or len(X_win_test) == 0:
        return None, None, None, None

    X_win_train = np.ascontiguousarray(X_win_train, dtype=np.float32)
    X_win_test  = np.ascontiguousarray(X_win_test,  dtype=np.float32)

    device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    def _run(X):
        dummy = torch.zeros(len(X))
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X), dummy),
            batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
        )
        preds = []
        with torch.no_grad():
            for xb, _ in loader:
                logits = model(xb.to(device))
                preds.append((torch.sigmoid(logits) > THRESHOLD).long().cpu().numpy())
        return np.concatenate(preds)

    return (
        _run(X_win_train),
        _run(X_win_test),
        y_win_train.astype(int),
        y_win_test.astype(int),
    )


def final_report(df, args, results):
    """Print a consolidated final report."""
    print("\n" + "=" * 70)
    print("FINAL SUMMARY REPORT")
    print("=" * 70)

    # Dataset stats
    n_total = len(df)
    n_pos   = (df["label"] == 1).sum()
    n_neg   = (df["label"] == 0).sum()
    print(f"\n  Dataset          : {args.dataset}")
    print(f"  Total samples    : {n_total:,}")
    print(f"  Anomalies (1)    : {n_pos:,}  ({100*n_pos/n_total:.2f}%)")
    print(f"  Normal    (0)    : {n_neg:,}  ({100*n_neg/n_total:.2f}%)")
    print(f"\n  Hyperparameters")
    print(f"    W (window)     : {args.W}")
    print(f"    H (horizon)    : {args.H}")
    print(f"    test_ratio     : {args.test_ratio}")

    print(f"\n{'─'*70}")
    print(f"  {'Model':<20}  {'Split':<6}  {'Acc':>7}  {'Prec':>7}  {'Rec':>7}  {'F1':>7}")
    print(f"{'─'*70}")
    for entry in results:
        model_name, split, y_true, y_pred = entry
        acc  = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec  = recall_score(y_true, y_pred, zero_division=0)
        f1   = f1_score(y_true, y_pred, zero_division=0)
        print(f"  {model_name:<20}  {split:<6}  {acc:>7.4f}  {prec:>7.4f}  {rec:>7.4f}  {f1:>7.4f}")
    print("=" * 70 + "\n")



def main():
    args = parse_args()

    print(f"\nLoading dataset: {args.dataset}", flush=True)
    df = load_and_preprocess(args.dataset)
    print("Preprocessing done.", flush=True)
    if VERBOSE:
        print_dataset_stats(df)

    df_train, df_test = split_train_test(df, test_ratio=args.test_ratio)
    X_train, y_train, X_test, y_test, feature_cols = impute_tabular(df_train, df_test)

    if args.train:
        models_to_save = {}


        if "xgboost_windowed" in MODELS_TO_TRAIN:
            xgb_win_result = train_xgboost_windowed(X_train, y_train, X_test, y_test, args)
            models_to_save["xgboost_windowed"] = xgb_win_result[0]

        if "temporal_cnn" in MODELS_TO_TRAIN:
            cnn_result = train_temporal_cnn(X_train, y_train, X_test, y_test, args)
            models_to_save["temporal_cnn"] = (
                cnn_result[0] if cnn_result and len(cnn_result) == 5 else None
            )

        metadata = {
            "feature_cols": feature_cols,
            "W": args.W,
            "H": args.H,
            "test_ratio": args.test_ratio,
            "dataset": args.dataset,
            "models_trained": MODELS_TO_TRAIN,
        }
        if VERBOSE:
            print("\n" + "─" * 70)
            print("SAVING ARTIFACTS")
            print("─" * 70)
        save_artifacts(models_to_save, metadata)
    else:
        print("  Skipping training (--no-train).")

    if VERBOSE:
        print("\n" + "─" * 70)
        print("LOADING ARTIFACTS")
        print("─" * 70)
    models, metadata = load_artifacts()
    W = metadata["W"]
    H = metadata["H"]
    args.W = W
    args.H = H

    results = []


    if "xgboost_windowed" in models:
        xw = predict_xgboost_windowed(
            models["xgboost_windowed"], X_train, y_train, X_test, y_test, W, H
        )
        xw_train_pred, xw_test_pred, y_xw_train, y_xw_test = xw
        if xw_train_pred is not None:
            if VERBOSE:
                report_metrics("XGBoost (windowed)", y_xw_train, xw_train_pred, y_xw_test, xw_test_pred)
            results += [
                ("XGBoost (windowed)", "train", y_xw_train, xw_train_pred),
                ("XGBoost (windowed)", "test",  y_xw_test,  xw_test_pred),
            ]

    if "temporal_cnn" in models:
        cnn_train_pred, cnn_test_pred, y_win_train, y_win_test = predict_temporal_cnn(
            models["temporal_cnn"], X_train, y_train, X_test, y_test, W, H
        )
        if cnn_train_pred is not None:
            if VERBOSE:
                report_metrics("Temporal CNN", y_win_train, cnn_train_pred, y_win_test, cnn_test_pred)
            results += [
                ("Temporal CNN", "train", y_win_train, cnn_train_pred),
                ("Temporal CNN", "test",  y_win_test,  cnn_test_pred),
            ]

    final_report(df, args, results)


if __name__ == "__main__":
    main()
