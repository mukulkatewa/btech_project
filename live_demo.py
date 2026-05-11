"""
Real-time OTDR fault detection demo.

Simulates OptiSystem-style OTDR traces arriving window by window,
runs each through the trained CNN-LSTM, and displays results live:
  - OTDR trace plotted in real time with fault annotation
  - Class probability bar chart updated per window
  - Scrolling event-history scatter plot
  - Console: fault type, location (km), loss (dB), confidence

Usage:
  python live_demo.py                    # 30 windows, 1.2 s each
  python live_demo.py --n 50 --sleep 0.8
  python live_demo.py --n 20 --sleep 2.0
"""

import argparse
import time

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from generate_data import (
    CLASSES,
    distance_axis,
    make_attenuation,
    make_bending_loss,
    make_normal,
    make_reflective_event,
    make_splice_loss,
)
from model import CNNLSTM
from otdr_analysis import estimate_fault_details, moving_average

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DISTANCE_KM = distance_axis()
FIBER_LENGTH_KM = float(DISTANCE_KM[-1])

# Realistic scenario mix: mostly normal, faults occur occasionally
SCENARIO_PROBS = [0.40, 0.15, 0.15, 0.15, 0.15]  # matches CLASSES order

GEN = {
    "normal":           make_normal,
    "bending_loss":     make_bending_loss,
    "attenuation":      make_attenuation,
    "splice_loss":      make_splice_loss,
    "reflective_event": make_reflective_event,
}

ACTION = {
    "normal":           "monitor — fiber healthy",
    "bending_loss":     "inspect fiber — mechanical stress / bending detected",
    "attenuation":      "log degradation — schedule maintenance",
    "splice_loss":      "REROUTE traffic — splice / connector fault",
    "reflective_event": "check connector — reflective event detected",
}

# Dark-theme palette — one colour per class
PALETTE = {
    "normal":           "#2ecc71",
    "bending_loss":     "#f39c12",
    "attenuation":      "#9b59b6",
    "splice_loss":      "#e74c3c",
    "reflective_event": "#3498db",
}

ANSI = {
    "normal":           "\033[92m",
    "bending_loss":     "\033[93m",
    "attenuation":      "\033[95m",
    "splice_loss":      "\033[91m",
    "reflective_event": "\033[96m",
}
RESET = "\033[0m"

BG_DARK  = "#12122a"
BG_PANEL = "#1a1a3e"
GRID_CLR = "#2a2a4e"
TEXT_CLR = "#c8c8e8"


# ─────────────────────────── model helpers ──────────────────────────────────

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
    """window: (T, 1) raw OTDR trace → (pred_idx, confidence, all_probs)."""
    x = (window - mu) / sd
    x = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    pred = int(np.argmax(probs))
    return pred, float(probs[pred]), probs


# ─────────────────────────── figure setup ───────────────────────────────────

def _style_ax(ax):
    ax.set_facecolor(BG_PANEL)
    ax.tick_params(colors=TEXT_CLR, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR)
    ax.grid(alpha=0.18, color=GRID_CLR)


def setup_figure():
    plt.ion()
    fig = plt.figure(figsize=(14, 7.5), facecolor=BG_DARK)
    fig.canvas.manager.set_window_title("Real-time OTDR Fault Detection")

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.38,
                           left=0.06, right=0.97, top=0.91, bottom=0.10)

    ax_trace = fig.add_subplot(gs[0, :])      # OTDR trace — full width
    ax_bar   = fig.add_subplot(gs[1, 0])      # class probability bars
    ax_hist  = fig.add_subplot(gs[1, 1])      # event-history scatter
    ax_info  = fig.add_subplot(gs[1, 2])      # OTDR measurement text panel

    for ax in (ax_trace, ax_bar, ax_hist, ax_info):
        _style_ax(ax)

    ax_info.set_xticks([]); ax_info.set_yticks([])
    ax_info.grid(False)

    fig.suptitle(
        "Real-time OTDR Fault Detection  |  CNN-LSTM  |  OptiSystem simulation",
        color="white", fontsize=12, y=0.97,
    )
    return fig, ax_trace, ax_bar, ax_hist, ax_info


# ─────────────────────────── per-window updates ─────────────────────────────

def draw_trace(ax, trace, pred_cls, details, win_idx):
    ax.cla(); _style_ax(ax)
    color = PALETTE[pred_cls]

    # raw + smoothed
    ax.plot(DISTANCE_KM, trace, color="#7070a0", lw=0.8, alpha=0.55, label="raw")
    smoothed = moving_average(trace, 11)
    ax.plot(DISTANCE_KM, smoothed, color=color, lw=1.9, label="smoothed")

    # fault marker
    loc = details.get("location_km")
    if loc is not None:
        ylo, yhi = ax.get_ylim()
        ax.axvline(loc, color=color, lw=1.4, linestyle="--", alpha=0.9)
        ax.text(
            loc + FIBER_LENGTH_KM * 0.01,
            yhi - (yhi - ylo) * 0.08,
            f"fault @ {loc:.2f} km",
            color=color, fontsize=8, va="top",
        )

    metric = f"{details['metric_name']}: {float(details['primary_metric']):.2f} dB"
    ax.set_title(
        f"[win {win_idx}]  Predicted: {pred_cls}  |  {metric}  |  severity: {details['severity']}",
        color=color, fontsize=9.5, pad=4,
    )
    ax.set_xlabel("Distance along fiber (km)", color=TEXT_CLR, fontsize=9)
    ax.set_ylabel("Relative backscatter (dB)", color=TEXT_CLR, fontsize=9)
    ax.legend(fontsize=7.5, facecolor=BG_DARK, labelcolor=TEXT_CLR, framealpha=0.7,
              loc="upper right")


def draw_bar(ax, probs):
    ax.cla(); _style_ax(ax)
    bar_colors = [PALETTE[c] for c in CLASSES]
    bars = ax.bar(range(len(CLASSES)), probs, color=bar_colors, alpha=0.88, width=0.65)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels([c.replace("_", "\n") for c in CLASSES], fontsize=6.5, color=TEXT_CLR)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Probability", color=TEXT_CLR, fontsize=9)
    ax.set_title("Class probabilities", color=TEXT_CLR, fontsize=9)
    for bar, p in zip(bars, probs):
        if p > 0.07:
            ax.text(bar.get_x() + bar.get_width() / 2, p + 0.02,
                    f"{p:.2f}", ha="center", va="bottom", fontsize=6.5, color="white")


def draw_history(ax, history):
    ax.cla(); _style_ax(ax)
    if not history:
        return
    xs, ys, cs = zip(*history)
    ax.scatter(xs, ys, c=cs, s=22, zorder=3)
    ax.set_yticks(range(len(CLASSES)))
    ax.set_yticklabels([c.replace("_", "\n") for c in CLASSES],
                       fontsize=6.2, color=TEXT_CLR)
    ax.set_ylim(-0.6, len(CLASSES) - 0.4)
    ax.set_xlabel("Window #", color=TEXT_CLR, fontsize=9)
    ax.set_title("Event history", color=TEXT_CLR, fontsize=9)


def draw_info(ax, pred_cls, conf, details):
    ax.cla()
    ax.set_facecolor(BG_PANEL)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR)

    color = PALETTE[pred_cls]
    lines = [
        ("FAULT TYPE",      pred_cls),
        ("CONFIDENCE",      f"{conf*100:.1f}%"),
        ("SEVERITY",        details["severity"].upper()),
        (details["metric_name"], f"{float(details['primary_metric']):.3f} dB"),
    ]
    if details.get("location_km") is not None:
        lines.append(("LOCATION", f"{details['location_km']:.3f} km"))
    if details.get("secondary_metric") is not None:
        lines.append((details["secondary_name"], f"{float(details['secondary_metric']):.3f} dB"))
    lines.append(("ACTION", ACTION[pred_cls]))

    y = 0.93
    ax.text(0.5, y, "OTDR DIAGNOSTICS", transform=ax.transAxes,
            ha="center", va="top", color=color, fontsize=9.5, fontweight="bold")
    y -= 0.12
    ax.plot([0.05, 0.95], [y + 0.02, y + 0.02], color=color, lw=0.8,
            transform=ax.transAxes)
    y -= 0.06
    for label, val in lines:
        ax.text(0.05, y, label + ":", transform=ax.transAxes,
                ha="left", va="top", color="#8888bb", fontsize=7.8)
        ax.text(0.95, y, val, transform=ax.transAxes,
                ha="right", va="top", color="white", fontsize=8.2)
        y -= 0.115
        if y < 0.05:
            break

    ax.set_title("Measurements", color=TEXT_CLR, fontsize=9)


# ────────────────────────────── main ────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Real-time OTDR fault detection with live plots")
    ap.add_argument("--n",     type=int,   default=30,  help="number of windows")
    ap.add_argument("--sleep", type=float, default=1.2, help="seconds per window")
    args = ap.parse_args()

    model = load_model()
    mu, sd = load_stats()

    fig, ax_trace, ax_bar, ax_hist, ax_info = setup_figure()
    plt.pause(0.1)

    rng = np.random.default_rng()
    history = []
    correct = 0
    event_log = []

    print(f"\n{'═'*90}")
    print(f"  REAL-TIME OTDR FAULT DETECTION — {args.n} windows  @  {args.sleep:.1f} s/window")
    print(f"  Pipeline: Synthetic OTDR (OptiSystem-style)  →  CNN-LSTM  →  Fault Diagnostics")
    print(f"{'═'*90}\n")
    print(f"{'WIN':>4}  {'TRUE CLASS':<19} {'PREDICTED':<19} {'CONF':>6}   OTDR MEASUREMENT")
    print("─" * 90)

    for i in range(args.n):
        true_cls = rng.choice(CLASSES, p=SCENARIO_PROBS)
        window   = GEN[true_cls]()                   # (256, 1)
        pred_idx, conf, probs = classify(model, window, mu, sd)
        pred_cls = CLASSES[pred_idx]
        correct += (pred_cls == true_cls)

        raw_trace = window[:, 0]
        details   = estimate_fault_details(pred_cls, raw_trace, DISTANCE_KM)
        metric_str = (
            f"{details['metric_name']}: {float(details['primary_metric']):.2f} dB"
        )

        color  = ANSI.get(pred_cls, "")
        ok_tag = "✓" if pred_cls == true_cls else "✗"

        print(
            f"{i+1:>4}  {true_cls:<19} {color}{pred_cls:<19}{RESET}"
            f"{conf*100:6.1f}%   {metric_str}  {ok_tag}"
        )
        if details.get("location_km") is not None:
            print(
                f"       location: {details['location_km']:.3f} km  "
                f"severity: {details['severity']}  →  {ACTION[pred_cls]}"
            )

        if pred_cls != "normal":
            event_log.append((i + 1, pred_cls, conf))

        # ── live plot updates ──
        draw_trace(ax_trace, raw_trace, pred_cls, details, i + 1)
        draw_bar(ax_bar, probs)
        history.append((i + 1, CLASSES.index(pred_cls), PALETTE[pred_cls]))
        draw_history(ax_hist, history)
        draw_info(ax_info, pred_cls, conf, details)

        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        plt.pause(args.sleep)

    # ── summary ──
    print("─" * 90)
    print(f"\nSummary: {correct}/{args.n} correct ({correct/args.n*100:.1f}%)")
    print(f"Fault events detected: {len(event_log)}")
    for t, c, p in event_log:
        print(f"  win={t:>3}  {c:<19}  conf={p*100:.1f}%")

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
