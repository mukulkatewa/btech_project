"""
Classify a single OTDR trace using the trained CNN-LSTM.

Usage:
  python predict.py                 # generates one fresh synthetic trace per class and classifies each
  python predict.py --file x.npy    # classify every trace in a saved (N,256,1) npy file
"""

import argparse
import numpy as np
import torch
import torch.nn.functional as F

from generate_data import (
    distance_axis,
    make_attenuation,
    make_bending_loss,
    make_normal,
    make_reflective_event,
    make_splice_loss,
)
from model import CNNLSTM
from otdr_analysis import estimate_fault_details

CLASSES = list(np.load("data/meta.npz", allow_pickle=True)["classes"])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DISTANCE_KM = distance_axis()


def load_model():
    m = CNNLSTM(n_channels=1, n_classes=len(CLASSES)).to(DEVICE)
    m.load_state_dict(torch.load("results/cnn_lstm.pt", map_location=DEVICE))
    m.eval()
    return m


def load_stats():
    X = np.load("data/X.npy")
    mu = X.reshape(-1, 1).mean(axis=0)
    sd = X.reshape(-1, 1).std(axis=0) + 1e-8
    return mu, sd


def classify(model, window, mu, sd):
    """window: (T, 1) raw OTDR trace."""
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
        assert X.ndim == 3 and X.shape[1:] == (256, 1), "expected (N,256,1)"
        print(f"Classifying {len(X)} traces from {args.file}")
        for i, w in enumerate(X):
            pred, conf, top3 = classify(model, w, mu, sd)
            details = estimate_fault_details(CLASSES[pred], w[:, 0], DISTANCE_KM)
            metric = f"{details['metric_name']}: {float(details['primary_metric']):.2f}"
            print(
                f"  [{i:04d}] → {CLASSES[pred]:<17} ({conf*100:5.1f}%)  "
                f"{metric}  top3: {', '.join(f'{c}:{p*100:.1f}%' for c, p in top3)}"
            )
        return

    generators = [
        ("normal",      make_normal),
        ("bending_loss", make_bending_loss),
        ("attenuation", make_attenuation),
        ("splice_loss", make_splice_loss),
        ("reflective_event", make_reflective_event),
    ]
    print("Classifying one freshly-generated OTDR trace per class:\n")
    print(f"{'TRUE':<18} {'PREDICTED':<18} {'CONF':>7}   MAIN OTDR MEASUREMENT")
    print("-" * 96)
    correct = 0
    for name, gen in generators:
        window = gen()                               # (256, 1) raw
        pred, conf, top3 = classify(model, window, mu, sd)
        ok = "✓" if CLASSES[pred] == name else "✗"
        correct += (CLASSES[pred] == name)
        details = estimate_fault_details(CLASSES[pred], window[:, 0], DISTANCE_KM)
        metric = f"{details['metric_name']}: {float(details['primary_metric']):.2f}"
        top3_str = "  ".join(f"{c}={p*100:4.1f}%" for c, p in top3)
        print(f"{name:<18} {CLASSES[pred]:<18} {conf*100:6.2f}%  {metric:<32} {ok}")
        print(f"  location={details['location_km'] if details['location_km'] is not None else 'none'}  top3: {top3_str}")
    print(f"\n{correct}/{len(generators)} correct on these fresh samples.")


if __name__ == "__main__":
    main()
