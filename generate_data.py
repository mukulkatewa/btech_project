"""
Synthetic OTDR dataset generator.

This version removes DAS / SOP / Power fusion and simulates a single OTDR trace
per sample. The traces are "OptiSystem-style" dummy data: optical power versus
distance with event signatures that resemble what OTDR would show.

Each sample is a short trace window with shape (T, 1):
  - T points along the fiber
  - 1 channel containing relative backscatter power in dB

Labels:
  0 = normal
  1 = bending_loss
  2 = attenuation
  3 = splice_loss
  4 = reflective_event
"""

import os

import numpy as np

RNG = np.random.default_rng(42)

T = 256
FIBER_LENGTH_KM = 12.8
N_PER_CLASS = 600
CLASSES = [
    "normal",
    "bending_loss",
    "attenuation",
    "splice_loss",
    "reflective_event",
]


def distance_axis() -> np.ndarray:
    return np.linspace(0.0, FIBER_LENGTH_KM, T, dtype=np.float32)


def _baseline_trace(distance_km: np.ndarray) -> np.ndarray:
    """Mildly decaying OTDR baseline with small ripple and measurement noise."""
    launch_offset = RNG.uniform(-0.08, 0.08)
    slope_db_per_km = RNG.uniform(0.18, 0.28)
    ripple = 0.05 * np.sin(
        2 * np.pi * RNG.uniform(0.08, 0.22) * distance_km + RNG.uniform(0, 2 * np.pi)
    )
    noise = RNG.normal(0.0, 0.025, size=distance_km.shape)
    return launch_offset - slope_db_per_km * distance_km + ripple + noise


def make_normal() -> np.ndarray:
    trace = _baseline_trace(distance_axis())
    return trace[:, None]


def make_bending_loss() -> np.ndarray:
    distance_km = distance_axis()
    trace = _baseline_trace(distance_km)
    center = RNG.integers(T // 5, 4 * T // 5)
    width = RNG.integers(5, 14)
    notch_depth = RNG.uniform(0.35, 0.85)
    residual_loss = RNG.uniform(0.08, 0.28)
    idx = np.arange(T)
    trace -= notch_depth * np.exp(-((idx - center) ** 2) / (2 * width ** 2))
    trace[center:] -= residual_loss
    return trace[:, None]


def make_attenuation() -> np.ndarray:
    distance_km = distance_axis()
    trace = _baseline_trace(distance_km)
    start = RNG.integers(T // 6, T // 2)
    extra_drop = RNG.uniform(0.7, 1.8)
    ramp = np.zeros(T, dtype=np.float32)
    ramp[start:] = np.linspace(0.0, extra_drop, T - start)
    trace -= ramp
    return trace[:, None]


def make_splice_loss() -> np.ndarray:
    distance_km = distance_axis()
    trace = _baseline_trace(distance_km)
    step_at = RNG.integers(T // 5, 4 * T // 5)
    drop = RNG.uniform(0.4, 1.2)
    trace[step_at:] -= drop
    return trace[:, None]


def make_reflective_event() -> np.ndarray:
    distance_km = distance_axis()
    trace = _baseline_trace(distance_km)
    event_idx = RNG.integers(T // 5, 4 * T // 5)
    reflection_peak = RNG.uniform(0.55, 1.35)
    post_event_loss = RNG.uniform(0.15, 0.65)
    idx = np.arange(T)
    trace += reflection_peak * np.exp(-((idx - event_idx) ** 2) / (2 * 1.5 ** 2))
    trace[event_idx + 1:] -= post_event_loss
    return trace[:, None]


GENERATORS = {
    0: make_normal,
    1: make_bending_loss,
    2: make_attenuation,
    3: make_splice_loss,
    4: make_reflective_event,
}


def main() -> None:
    os.makedirs("data", exist_ok=True)
    X, y = [], []
    for label, fn in GENERATORS.items():
        for _ in range(N_PER_CLASS):
            X.append(fn())
            y.append(label)

    X = np.stack(X).astype(np.float32)
    y = np.asarray(y, dtype=np.int64)

    idx = RNG.permutation(len(X))
    X, y = X[idx], y[idx]

    np.save("data/X.npy", X)
    np.save("data/y.npy", y)
    np.savez(
        "data/meta.npz",
        trace_points=T,
        fiber_length_km=FIBER_LENGTH_KM,
        classes=np.array(CLASSES),
        distance_km=distance_axis(),
    )

    print(f"Generated X: {X.shape}, y: {y.shape}")
    for c, name in enumerate(CLASSES):
        print(f"  class {c} ({name}): {(y == c).sum()}")


if __name__ == "__main__":
    main()
