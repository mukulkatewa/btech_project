"""
Train + evaluate the CNN-LSTM fault classifier on the synthetic
DAS / SOP / POWER dataset, and export figures for the research paper.

Outputs (results/):
  training_curves.png     — loss + accuracy per epoch
  confusion_matrix.png    — test-set confusion matrix
  sample_signals.png      — one example per class across 3 channels
  classification_report.txt
  metrics.json
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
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


def load():
    X = np.load("data/X.npy")           # (N, T, 3)
    y = np.load("data/y.npy")
    classes = list(np.load("data/meta.npz", allow_pickle=True)["classes"])

    # per-channel standardization (fit on full set is fine for a synthetic demo)
    mu = X.reshape(-1, X.shape[-1]).mean(axis=0)
    sd = X.reshape(-1, X.shape[-1]).std(axis=0) + 1e-8
    X = (X - mu) / sd
    return X.astype(np.float32), y.astype(np.int64), classes


def plot_samples(X, y, classes, out):
    fig, axes = plt.subplots(len(classes), 3, figsize=(12, 10), sharex=True)
    chan_names = ["DAS (vibration)", "SOP (polarization)", "POWER (optical)"]
    for ci, cname in enumerate(classes):
        idx = np.where(y == ci)[0][0]
        sig = X[idx]
        for k in range(3):
            ax = axes[ci, k]
            ax.plot(sig[:, k], lw=0.8)
            if ci == 0:
                ax.set_title(chan_names[k])
            if k == 0:
                ax.set_ylabel(cname, fontsize=10)
            ax.grid(alpha=0.3)
    fig.suptitle("Synthetic sensor signals per fault class", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def run_epoch(model, loader, criterion, optim=None):
    train = optim is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        loss = criterion(logits, yb)
        if train:
            optim.zero_grad()
            loss.backward()
            optim.step()
        loss_sum += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        total += xb.size(0)
    return loss_sum / total, correct / total


def main():
    os.makedirs("results", exist_ok=True)

    X, y, classes = load()
    plot_samples(X, y, classes, "results/sample_signals.png")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=SEED)

    def dl(Xa, ya, shuffle):
        ds = TensorDataset(torch.from_numpy(Xa), torch.from_numpy(ya))
        return DataLoader(ds, batch_size=BATCH, shuffle=shuffle)

    tr_dl = dl(X_tr, y_tr, True)
    val_dl = dl(X_val, y_val, False)
    te_dl = dl(X_te, y_te, False)

    model = CNNLSTM(n_channels=3, n_classes=len(classes)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optim = torch.optim.Adam(model.parameters(), lr=LR)

    hist = {"tr_loss": [], "val_loss": [], "tr_acc": [], "val_acc": []}
    best_val, best_state = 0.0, None
    for ep in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, tr_dl, criterion, optim)
        val_loss, val_acc = run_epoch(model, val_dl, criterion)
        hist["tr_loss"].append(tr_loss)
        hist["val_loss"].append(val_loss)
        hist["tr_acc"].append(tr_acc)
        hist["val_acc"].append(val_acc)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        print(f"ep {ep:02d}  tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- test eval ----
    model.eval()
    y_pred, y_true = [], []
    with torch.no_grad():
        for xb, yb in te_dl:
            xb = xb.to(DEVICE)
            y_pred.append(model(xb).argmax(1).cpu().numpy())
            y_true.append(yb.numpy())
    y_pred = np.concatenate(y_pred)
    y_true = np.concatenate(y_true)

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=classes, digits=3)
    cm = confusion_matrix(y_true, y_pred)

    print("\n=== Test accuracy: {:.4f} ===".format(acc))
    print(report)

    with open("results/classification_report.txt", "w") as f:
        f.write(f"Test accuracy: {acc:.4f}\n\n{report}")

    with open("results/metrics.json", "w") as f:
        json.dump({"test_accuracy": acc,
                   "best_val_accuracy": best_val,
                   "epochs": EPOCHS,
                   "classes": classes}, f, indent=2)

    # ---- plots ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["tr_loss"], label="train")
    ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(hist["tr_acc"], label="train")
    ax[1].plot(hist["val_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/training_curves.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=ax, cbar=False)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — test acc {acc:.3f}")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig("results/confusion_matrix.png", dpi=140)
    plt.close(fig)

    torch.save(model.state_dict(), "results/cnn_lstm.pt")
    print("\nSaved: results/ (curves, confusion matrix, report, weights)")


if __name__ == "__main__":
    main()
