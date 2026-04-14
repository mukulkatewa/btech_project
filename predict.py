"""
Classify a single DAS/SOP/Power window using the trained CNN-LSTM.

Usage:
  python predict.py                 # generates one fresh synthetic sample per class and classifies each
  python predict.py --file x.npy    # classify every window in a saved (N,256,3) npy file

Reports predicted class, confidence, and top-3 probabilities.
"""

import argparse
import numpy as np
import torch
import torch.nn.functional as F

from generate_data import (make_normal, make_intrusion, make_bending,
                           make_attenuation, make_splice_loss)
from model import CNNLSTM

CLASSES = list(np.load("data/meta.npz", allow_pickle=True)["classes"])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    m = CNNLSTM(n_channels=3, n_classes=len(CLASSES)).to(DEVICE)
    m.load_state_dict(torch.load("results/cnn_lstm.pt", map_location=DEVICE))
    m.eval()
    return m


def load_stats():
    X = np.load("data/X.npy")
    mu = X.reshape(-1, 3).mean(axis=0)
    sd = X.reshape(-1, 3).std(axis=0) + 1e-8
    return mu, sd


def classify(model, window, mu, sd):
    """window: (T, 3) raw sample."""
    x = (window - mu) / sd
    x = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    order = np.argsort(probs)[::-1]
    return order[0], probs[order[0]], [(CLASSES[i], float(probs[i])) for i in order[:3]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="Optional .npy file with shape (N,256,3) to classify")
    args = ap.parse_args()

    model = load_model()
    mu, sd = load_stats()

    if args.file:
        X = np.load(args.file)
        assert X.ndim == 3 and X.shape[1:] == (256, 3), "expected (N,256,3)"
        print(f"Classifying {len(X)} windows from {args.file}")
        for i, w in enumerate(X):
            pred, conf, top3 = classify(model, w, mu, sd)
            print(f"  [{i:04d}] → {CLASSES[pred]:<12} ({conf*100:5.1f}%)  "
                  f"top3: {', '.join(f'{c}:{p*100:.1f}%' for c, p in top3)}")
        return

    generators = [
        ("normal",      make_normal),
        ("intrusion",   make_intrusion),
        ("bending",     make_bending),
        ("attenuation", make_attenuation),
        ("splice_loss", make_splice_loss),
    ]
    print("Classifying one freshly-generated sample per class:\n")
    print(f"{'TRUE':<13} {'PREDICTED':<13} {'CONF':>7}   TOP-3 PROBABILITIES")
    print("-" * 80)
    correct = 0
    for name, gen in generators:
        window = gen()                               # (256, 3) raw
        pred, conf, top3 = classify(model, window, mu, sd)
        ok = "✓" if CLASSES[pred] == name else "✗"
        correct += (CLASSES[pred] == name)
        top3_str = "  ".join(f"{c}={p*100:4.1f}%" for c, p in top3)
        print(f"{name:<13} {CLASSES[pred]:<13} {conf*100:6.2f}%  {top3_str}  {ok}")
    print(f"\n{correct}/{len(generators)} correct on these fresh samples.")


if __name__ == "__main__":
    main()
