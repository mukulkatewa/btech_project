"""
Streaming live demo — simulates a fiber under continuous monitoring.

Every ~1 second we generate a fresh 256-sample window of DAS+SOP+Power,
feed it to the trained CNN-LSTM, and print the detected event in real time.
Rare classes occur occasionally, most windows are 'normal'.

This is the demo to show the professor:
  fiber → sensors → ML → real-time decision

Usage:
  python live_demo.py                    # 30 windows, ~1 s each
  python live_demo.py --n 60 --sleep 0.5
"""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from generate_data import (make_normal, make_intrusion, make_bending,
                           make_attenuation, make_splice_loss)
from model import CNNLSTM

CLASSES = list(np.load("data/meta.npz", allow_pickle=True)["classes"])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Realistic class occurrence: mostly normal, occasional events
SCENARIO_PROBS = {
    "normal":      0.55,
    "bending":     0.15,
    "attenuation": 0.12,
    "intrusion":   0.10,
    "splice_loss": 0.08,
}
GEN = {
    "normal":      make_normal,
    "intrusion":   make_intrusion,
    "bending":     make_bending,
    "attenuation": make_attenuation,
    "splice_loss": make_splice_loss,
}
ACTIONS = {
    "normal":      "monitor",
    "intrusion":   "ALERT security — possible tapping/digging",
    "bending":     "inspect fiber — mechanical stress detected",
    "attenuation": "log degradation — schedule maintenance",
    "splice_loss": "REROUTE traffic — splice/connector fault",
}
COLORS = {
    "normal":      "\033[92m",   # green
    "intrusion":   "\033[91m",   # red
    "bending":     "\033[93m",   # yellow
    "attenuation": "\033[95m",   # magenta
    "splice_loss": "\033[96m",   # cyan
}
RESET = "\033[0m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="number of windows to stream")
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between windows")
    args = ap.parse_args()

    model = CNNLSTM(3, len(CLASSES)).to(DEVICE)
    model.load_state_dict(torch.load("results/cnn_lstm.pt", map_location=DEVICE))
    model.eval()

    X = np.load("data/X.npy")
    mu = X.reshape(-1, 3).mean(0); sd = X.reshape(-1, 3).std(0) + 1e-8

    rng = np.random.default_rng()
    names = list(SCENARIO_PROBS.keys())
    probs = list(SCENARIO_PROBS.values())

    print(f"\n╔═══════════════════════════════════════════════════════════════════════╗")
    print(f"║  LIVE FIBER MONITORING — streaming {args.n} windows @ {args.sleep:.1f}s each")
    print(f"║  Pipeline: DAS + SOP + Power  →  CNN-LSTM  →  Event + Action")
    print(f"╚═══════════════════════════════════════════════════════════════════════╝\n")
    print(f"{'t':>4}  {'TRUE':<12} {'PREDICTED':<12} {'CONF':>7}   ACTION")
    print("-" * 95)

    correct = 0
    event_log = []
    for i in range(args.n):
        true_cls = rng.choice(names, p=probs)
        window = GEN[true_cls]()
        x = ((window - mu) / sd).astype(np.float32)
        x = torch.from_numpy(x).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            probs_out = F.softmax(model(x), dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs_out))
        pred_cls = CLASSES[pred_idx]
        conf = float(probs_out[pred_idx])
        ok = pred_cls == true_cls
        correct += ok

        color = COLORS[pred_cls]
        action = ACTIONS[pred_cls]
        tag = " " if ok else "✗"
        print(f"{i+1:>4}  {true_cls:<12} {color}{pred_cls:<12}{RESET} "
              f"{conf*100:6.1f}%   {color}{action}{RESET} {tag}")
        if pred_cls != "normal":
            event_log.append((i + 1, pred_cls, conf))
        time.sleep(args.sleep)

    print("-" * 95)
    print(f"\nSummary: {correct}/{args.n} predictions correct "
          f"({correct/args.n*100:.1f}%)")
    print(f"Non-normal events flagged: {len(event_log)}")
    for t, c, p in event_log:
        print(f"  t={t:>3}  {c:<12}  conf={p*100:.1f}%")


if __name__ == "__main__":
    main()
