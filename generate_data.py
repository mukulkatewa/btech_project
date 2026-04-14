"""
Synthetic dataset generator for Fiber-as-a-Sensor system.

Simulates three sensing modalities co-located along an optical fiber:
  - DAS   : Distributed Acoustic Sensing (vibrations, intrusions, digging, tapping)
  - SOP   : State of Polarization (bending / stress)
  - POWER : Received optical power (attenuation / splice / connector loss)

Each sample is a short time-series window (T time-steps, 3 channels).

Labels:
  0 = normal       (baseline fiber, ambient noise only)
  1 = intrusion    (large DAS vibration spikes)
  2 = bending      (SOP oscillation / drift, mild power dip)
  3 = attenuation  (slow gradual power drop)
  4 = splice_loss  (sharp step-down in power, mild SOP jump)

Outputs:
  data/X.npy  shape (N, T, 3)
  data/y.npy  shape (N,)
  data/meta.npz : fs, class_names
"""

import os
import numpy as np

RNG = np.random.default_rng(42)

FS = 1000                  # samples / sec (per channel, synthetic)
T = 256                    # window length
N_PER_CLASS = 600          # samples per class
CLASSES = ["normal", "intrusion", "bending", "attenuation", "splice_loss"]


def _ambient_das(t):
    """Acoustic background + 50 Hz hum + broadband noise + occasional ambient vibration."""
    hum = 0.08 * np.sin(2 * np.pi * 50 * t + RNG.uniform(0, 2 * np.pi))
    noise = RNG.normal(0, 0.12, size=t.shape)
    slow = 0.08 * np.sin(2 * np.pi * RNG.uniform(1, 4) * t + RNG.uniform(0, 2 * np.pi))
    # small ambient vibration bursts (traffic, wind) — overlaps with intrusion tails
    amb = np.zeros_like(t)
    for _ in range(RNG.integers(0, 2)):
        c = RNG.integers(10, T - 10)
        w = RNG.integers(8, 20)
        idx = np.arange(T)
        amb += RNG.uniform(0.15, 0.35) * np.exp(-((idx - c) ** 2) / (2 * w ** 2)) \
               * np.sin(2 * np.pi * RNG.uniform(40, 90) * t)
    return hum + noise + slow + amb


def _ambient_sop(t):
    """SOP drifts slowly; bounded random walk + noise + small sinusoidal jitter."""
    rw = np.cumsum(RNG.normal(0, 0.025, size=t.shape))
    rw -= rw.mean()
    rw = np.tanh(rw)
    jitter = 0.08 * np.sin(2 * np.pi * RNG.uniform(0.5, 3) * t + RNG.uniform(0, 2 * np.pi))
    return 0.35 * rw + jitter + RNG.normal(0, 0.03, size=t.shape)


def _ambient_power(t):
    """Power ~1.0 with laser/RIN noise + slow drift."""
    drift = 0.01 * np.sin(2 * np.pi * RNG.uniform(0.5, 2) * t + RNG.uniform(0, 2 * np.pi))
    return 1.0 + drift + RNG.normal(0, 0.015, size=t.shape)


def make_normal():
    t = np.arange(T) / FS
    return np.stack([_ambient_das(t), _ambient_sop(t), _ambient_power(t)], axis=-1)


def make_intrusion():
    """Burst of high-amplitude vibration in DAS."""
    t = np.arange(T) / FS
    das = _ambient_das(t)
    sop = _ambient_sop(t)
    pwr = _ambient_power(t)

    # 1-3 vibration bursts — amplitudes overlap with ambient tail
    n_bursts = RNG.integers(1, 4)
    for _ in range(n_bursts):
        center = RNG.integers(20, T - 20)
        width = RNG.integers(10, 30)
        amp = RNG.uniform(0.45, 1.4)
        freq = RNG.uniform(60, 200)
        idx = np.arange(T)
        env = np.exp(-((idx - center) ** 2) / (2 * width ** 2))
        das += amp * env * np.sin(2 * np.pi * freq * t)

    # intrusion can cause tiny transient pressure on fiber → slight SOP wobble
    sop += 0.03 * RNG.normal(0, 1, size=T)
    return np.stack([das, sop, pwr], axis=-1)


def make_bending():
    """Persistent SOP oscillation + small power dip."""
    t = np.arange(T) / FS
    das = _ambient_das(t)
    sop = _ambient_sop(t)
    pwr = _ambient_power(t)

    freq = RNG.uniform(2, 10)
    amp = RNG.uniform(0.18, 0.55)
    phase = RNG.uniform(0, 2 * np.pi)
    sop += amp * np.sin(2 * np.pi * freq * t + phase)

    dip = RNG.uniform(0.01, 0.04)
    pwr -= dip * (0.5 + 0.5 * np.sin(2 * np.pi * freq * t + phase))
    return np.stack([das, sop, pwr], axis=-1)


def make_attenuation():
    """Gradual monotonic power decay over the window."""
    t = np.arange(T) / FS
    das = _ambient_das(t)
    sop = _ambient_sop(t)
    pwr = _ambient_power(t)

    total_drop = RNG.uniform(0.04, 0.15)
    start = RNG.integers(0, T // 2)
    ramp2 = np.zeros(T)
    ramp2[start:] = np.linspace(0, total_drop, T - start)
    pwr -= ramp2
    return np.stack([das, sop, pwr], axis=-1)


def make_splice_loss():
    """Sharp step-down in power, small SOP jump, no DAS change."""
    t = np.arange(T) / FS
    das = _ambient_das(t)
    sop = _ambient_sop(t)
    pwr = _ambient_power(t)

    step_at = RNG.integers(T // 4, 3 * T // 4)
    drop = RNG.uniform(0.03, 0.10)
    pwr[step_at:] -= drop

    sop_jump = RNG.uniform(-0.10, 0.10)
    sop[step_at:] += sop_jump
    return np.stack([das, sop, pwr], axis=-1)


GENERATORS = {
    0: make_normal,
    1: make_intrusion,
    2: make_bending,
    3: make_attenuation,
    4: make_splice_loss,
}


def main():
    os.makedirs("data", exist_ok=True)
    X, y = [], []
    for label, fn in GENERATORS.items():
        for _ in range(N_PER_CLASS):
            X.append(fn())
            y.append(label)
    X = np.stack(X).astype(np.float32)   # (N, T, 3)
    y = np.asarray(y, dtype=np.int64)

    # shuffle
    idx = RNG.permutation(len(X))
    X, y = X[idx], y[idx]

    np.save("data/X.npy", X)
    np.save("data/y.npy", y)
    np.savez("data/meta.npz", fs=FS, T=T, classes=np.array(CLASSES))

    print(f"Generated X: {X.shape}, y: {y.shape}")
    for c, name in enumerate(CLASSES):
        print(f"  class {c} ({name}): {(y == c).sum()}")


if __name__ == "__main__":
    main()
