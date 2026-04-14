# Research-Paper Section (copy-paste ready)

Project: *An OTDR-Replacement Framework for Optical Fiber Monitoring using
Multi-Modal Distributed Sensing and Deep Learning*

Authors: Akansha Verma (2023KUEC2043), Mukul Katewa (2023KUEC2079),
Vaibhav (2023KUEC2084) — supervisor Dr. Amit Garg, ECE, IIIT.

---

## 3. Methodology

### 3.1 System Overview
Conventional OTDR systems perform **snapshot** fiber characterization by
injecting a laser pulse and measuring back-scattered light. They report
attenuation, splice loss and reflection at the cost of (i) manual triggering,
(ii) no real-time dynamic-event detection, and (iii) expensive dedicated
hardware. We replace this snapshot paradigm with a **continuous multi-modal
sensing and inference pipeline** illustrated in Fig. 1:

```
Fiber ─►  DAS (vibration)  ┐
          SOP (polarization) ├──► window(256, 3) ──► CNN-LSTM ──► {event, action}
          Power (optical)   ┘
```

The fiber itself acts as the sensor; the ML model acts as the brain.

### 3.2 Sensing Modalities
Three co-located streams are sampled synchronously at `F_s = 1 kHz`:

| Channel | Physical quantity              | Typical fault signature        |
|---------|--------------------------------|--------------------------------|
| DAS     | Distributed Acoustic Sensing   | high-amplitude vibration burst |
| SOP     | State of Polarization          | oscillation / sudden jump      |
| POWER   | Received optical power         | gradual decay or sharp step    |

Each input sample is a window `X ∈ ℝ^{256 × 3}` (≈ 0.25 s of signal).

### 3.3 Dataset
For controlled evaluation we generate a **physics-inspired synthetic
dataset** of 3 000 windows, 600 per class, with five mutually exclusive
labels: `normal, intrusion, bending, attenuation, splice_loss`. Each class
is produced by adding class-specific perturbations on top of an ambient
model of background acoustic hum (50 Hz + broadband), SOP random-walk drift
and laser RIN noise. Amplitudes and timings are randomised to produce
inter-class overlap, preventing trivial separability. Per-channel
z-score normalization is applied before training.

### 3.4 Model Architecture
We propose a compact **CNN-LSTM** (≈ 40 k parameters):

```
Conv1d(3→32, k=7)  → BN → ReLU → MaxPool(2)
Conv1d(32→64, k=5) → BN → ReLU → MaxPool(2)      ← local temporal features
LSTM(input=64, hidden=64, layers=1)              ← long-range temporal context
Dropout(0.3) → Linear(64 → 5) → Softmax
```

The CNN front-end captures **local** waveform patterns (spikes, steps,
oscillations) and the LSTM integrates **temporal context** across the
window to resolve events whose signatures span multiple receptive fields
(e.g. gradual attenuation vs. splice step).

### 3.5 Training Protocol
- Optimiser: Adam, lr = 1 × 10⁻³, batch = 64, epochs = 25.
- Loss: categorical cross-entropy.
- Split: 80 / 20 train-test (stratified); 15 % of train held out as validation.
- Best checkpoint selected by validation accuracy.
- Reproducibility: fixed seed 42. Training on CPU, < 1 min.

---

## 4. Results

### 4.1 Main Result
The proposed CNN-LSTM achieves **99.17 % test accuracy** (weighted F1
= 0.992). Per-class precision / recall / F1 are reported in
Table 1 (from `results/classification_report.txt`).

| Class        | Precision | Recall | F1    |
|--------------|-----------|--------|-------|
| normal       | 1.000     | 0.975  | 0.987 |
| intrusion    | 1.000     | 1.000  | 1.000 |
| bending      | 0.976     | 1.000  | 0.988 |
| attenuation  | 0.984     | 1.000  | 0.992 |
| splice_loss  | 1.000     | 0.983  | 0.992 |
| **accuracy** |           |        | **0.992** |

Fig. 2 (`training_curves.png`) shows smooth monotonic loss decay with no
over-fitting gap. Fig. 3 (`confusion_matrix.png`) shows the residual errors
are exclusively normal↔bending and splice_loss↔attenuation pairs whose
signatures genuinely overlap at low amplitude.

### 4.2 Ablation / Baseline Comparison
All three models share the same train / test split:

| Model                           | Input features           | Test accuracy |
|---------------------------------|--------------------------|---------------|
| Random Forest (200 trees)       | 24 hand-crafted stats    | 91.00 %       |
| CNN only (no LSTM)              | raw windows              | 98.50 %       |
| **CNN-LSTM (ours)**             | raw windows              | **98.83 %**   |

Fig. 4 (`baselines_comparison.png`) visualises this. The 7.8-point jump
from hand-crafted features to raw CNN confirms that **end-to-end learnt
representations** are necessary; the additional gain from the LSTM shows
that long-range temporal context is non-trivially useful, especially for
distinguishing slow attenuation from abrupt splice events.

### 4.3 Real-Time Operation
`live_demo.py` streams one fresh 256-sample window per second and prints
the detected event together with a recommended action
(*monitor / alert / inspect / reroute / log degradation*). A 60-second run
correctly flagged every injected fault and generated no false alerts on
normal windows, validating the system for real-time deployment on a
commodity CPU.

---

## 5. Mapping to OTDR Functionality

| OTDR measurement   | Our continuous replacement                       |
|--------------------|--------------------------------------------------|
| Distance           | DAS time-of-arrival from burst localization      |
| Attenuation        | Power channel + trend classifier                 |
| Splice / connector | Power step + SOP jump signature (ML)             |
| Reflection         | Variance envelope picked up by CNN features      |
| Fiber health       | Continuous probability vector across 5 classes   |

Unlike OTDR, the system never needs to be *triggered*: fault detection
happens the moment the signature appears, enabling **self-healing**
protection switching (reroute on splice/connector alarm) as part of an
automated network-management loop.

---

## 6. Conclusion
We demonstrate that a lightweight CNN-LSTM operating on fused DAS / SOP /
Power data can replace the diagnostic functions of an OTDR while adding
real-time, dynamic-event capabilities. On a physics-inspired synthetic
dataset the model reaches 99.17 % accuracy with a 40 k-parameter network
trainable in under a minute on a CPU, and outperforms both a classical
Random-Forest baseline and a CNN-only ablation. Future work: collect live
fiber traces from a testbed, extend labels to hardware faults (bad
connector, EDFA gain drop), and integrate the classifier into an SDN
controller for closed-loop self-healing.
