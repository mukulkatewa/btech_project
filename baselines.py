"""
Baseline comparison for the research paper.

Trains three models on the same train/test split:
  1. Random Forest (on hand-crafted statistical features)
  2. 1D-CNN only (no LSTM) — to show the LSTM actually adds value
  3. CNN-LSTM (our proposed model) — reuses model.py

Data: single-channel OTDR traces (N, T, 1).

Outputs:
  results/baselines_comparison.png   — bar chart of test accuracies
  results/baselines_report.txt       — per-model classification reports
  results/baselines_metrics.json
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from model import CNNLSTM

SEED = 42
BATCH = 64
EPOCHS = 25
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------- Random Forest on statistical features -----------------
def extract_features(X):
    """X: (N, T, 1) → (N, 8) hand-crafted features from OTDR trace."""
    feats = []
    for ch in range(X.shape[-1]):
        c = X[:, :, ch]
        feats.extend([
            c.mean(axis=1), c.std(axis=1),
            c.min(axis=1), c.max(axis=1),
            np.percentile(c, 25, axis=1), np.percentile(c, 75, axis=1),
            np.abs(np.diff(c, axis=1)).mean(axis=1),    # mean abs diff
            np.abs(c).max(axis=1),                       # peak magnitude
        ])
    return np.stack(feats, axis=1)


# ---------------- CNN-only model (no LSTM) ------------------------------
class CNNOnly(nn.Module):
    def __init__(self, n_channels=1, n_classes=5, f=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, f, 7, padding=3), nn.BatchNorm1d(f), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(f, f * 2, 5, padding=2), nn.BatchNorm1d(f * 2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(f * 2, f * 2, 3, padding=1), nn.BatchNorm1d(f * 2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(f * 2, n_classes))

    def forward(self, x):
        x = x.transpose(1, 2)
        return self.head(self.net(x))


def run_epoch(model, loader, criterion, optim=None):
    train = optim is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        loss = criterion(logits, yb)
        if train:
            optim.zero_grad(); loss.backward(); optim.step()
        loss_sum += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        total += xb.size(0)
    return loss_sum / total, correct / total


def train_torch(ModelCls, X_tr, y_tr, X_te, y_te, name):
    def dl(Xa, ya, sh):
        return DataLoader(TensorDataset(torch.from_numpy(Xa), torch.from_numpy(ya)),
                          batch_size=BATCH, shuffle=sh)
    tr_dl, te_dl = dl(X_tr, y_tr, True), dl(X_te, y_te, False)
    model = ModelCls().to(DEVICE)
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    for ep in range(EPOCHS):
        run_epoch(model, tr_dl, crit, optim)
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in te_dl:
            preds.append(model(xb.to(DEVICE)).argmax(1).cpu().numpy())
    return np.concatenate(preds)


def main():
    os.makedirs("results", exist_ok=True)

    X = np.load("data/X.npy")
    y = np.load("data/y.npy")
    classes = list(np.load("data/meta.npz", allow_pickle=True)["classes"])

    mu = X.reshape(-1, 1).mean(0); sd = X.reshape(-1, 1).std(0) + 1e-8
    Xn = ((X - mu) / sd).astype(np.float32)

    X_tr, X_te, y_tr, y_te = train_test_split(
        Xn, y, test_size=0.2, stratify=y, random_state=SEED)

    # ---- 1) Random Forest on hand-crafted stats ----
    F_tr = extract_features(X_tr); F_te = extract_features(X_te)
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf.fit(F_tr, y_tr)
    rf_pred = rf.predict(F_te)
    rf_acc = accuracy_score(y_te, rf_pred)
    print(f"Random Forest      test acc: {rf_acc:.4f}")

    # ---- 2) CNN-only ----
    cnn_pred = train_torch(CNNOnly, X_tr, y_tr, X_te, y_te, "CNN-only")
    cnn_acc = accuracy_score(y_te, cnn_pred)
    print(f"CNN-only (no LSTM) test acc: {cnn_acc:.4f}")

    # ---- 3) CNN-LSTM ----
    lstm_pred = train_torch(lambda: CNNLSTM(1, len(classes)),
                            X_tr, y_tr, X_te, y_te, "CNN-LSTM")
    lstm_acc = accuracy_score(y_te, lstm_pred)
    print(f"CNN-LSTM (ours)    test acc: {lstm_acc:.4f}")

    # ---- report + plot ----
    with open("results/baselines_report.txt", "w") as f:
        for name, pred, acc in [("Random Forest", rf_pred, rf_acc),
                                ("CNN-only",      cnn_pred, cnn_acc),
                                ("CNN-LSTM",      lstm_pred, lstm_acc)]:
            f.write(f"=== {name}  (acc={acc:.4f}) ===\n")
            f.write(classification_report(y_te, pred, target_names=classes, digits=3))
            f.write("\n")

    with open("results/baselines_metrics.json", "w") as f:
        json.dump({"random_forest": rf_acc,
                   "cnn_only": cnn_acc,
                   "cnn_lstm": lstm_acc}, f, indent=2)

    names = ["Random Forest\n(hand-crafted features)", "CNN-only", "CNN-LSTM\n(ours)"]
    accs = [rf_acc, cnn_acc, lstm_acc]
    colors = ["#bdbdbd", "#6baed6", "#2171b5"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(names, accs, color=colors, edgecolor="black")
    ax.set_ylim(0.7, 1.02)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Baseline comparison — same train/test split")
    ax.grid(axis="y", alpha=0.3)
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                f"{a*100:.2f}%", ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig("results/baselines_comparison.png", dpi=140)
    plt.close(fig)
    print("Saved: results/baselines_comparison.png, baselines_report.txt, baselines_metrics.json")


if __name__ == "__main__":
    main()
