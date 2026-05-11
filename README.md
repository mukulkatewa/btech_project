# OTDR Fault Detection via CNN-LSTM

BTP project — simulates OptiSystem-style OTDR traces and uses a **CNN-LSTM**
classifier to detect and classify fiber faults in real time, predicting the
measurements an OTDR instrument would normally produce.

## Fault classes

| label | event            | dominant OTDR signature                              |
|-------|------------------|------------------------------------------------------|
| 0     | normal           | smooth exponential decay, no anomaly                 |
| 1     | bending_loss     | broad non-reflective notch + residual step           |
| 2     | attenuation      | steeper-than-normal decay slope from an onset point  |
| 3     | splice_loss      | sharp step-down at a single distance point           |
| 4     | reflective_event | narrow spike then step-down (connector / reflection) |

## Pipeline

```
Synthetic OTDR trace (OptiSystem-style)
  → single-channel backscatter power vs. distance
  → standardize
  → CNN (Conv1d × 2, feature extraction)
  → LSTM (long-range distance dependencies)
  → softmax(5 classes)
  → OTDR diagnostics: fault type, location km, loss dB, severity
```

## Setup

**Prerequisites:** Python 3.9+, Git (optional).

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate.bat       # Windows CMD
# venv\Scripts\Activate.ps1       # Windows PowerShell

# 2. Install dependencies
pip install --upgrade pip
pip install torch numpy matplotlib seaborn scikit-learn
```

## Quick start

```bash
python generate_data.py    # creates data/X.npy  (3000 × 256 × 1), y.npy, meta.npz
python train.py            # trains CNN-LSTM → results/cnn_lstm.pt + figures
python live_demo.py        # real-time demo with live plots (default 30 windows)
```

## Scripts

| script              | description                                                 |
|---------------------|-------------------------------------------------------------|
| `generate_data.py`  | generates synthetic OTDR traces for 5 fault classes         |
| `model.py`          | CNN-LSTM architecture (single-channel input)                |
| `train.py`          | training loop, evaluation, saves figures + weights          |
| `predict.py`        | classify one trace per class; optionally load a .npy file   |
| `live_demo.py`      | **real-time streaming demo with live matplotlib plots**      |
| `baselines.py`      | RF / CNN-only / CNN-LSTM comparison for the paper           |
| `otdr_analysis.py`  | interprets model output into OTDR-style measurements        |

## live_demo.py — real-time output

Each window the demo:
- generates a fresh OTDR trace from the simulator
- feeds it to the CNN-LSTM
- plots four panels **live** in a dark-themed matplotlib window:
  1. **OTDR trace** — raw + smoothed, fault location marked with dashed line
  2. **Class probability bars** — confidence across all 5 fault types
  3. **Event history** — scatter plot of all predictions so far
  4. **OTDR diagnostics** — fault type, location (km), loss (dB), severity, action

Console output per window:
```
 WIN  TRUE CLASS          PREDICTED           CONF   OTDR MEASUREMENT
  1   normal              normal              96.2%  end-to-end loss: 1.34 dB  ✓
  2   splice_loss         splice_loss         91.8%  estimated insertion loss: 0.73 dB  ✓
       location: 7.241 km  severity: medium  →  REROUTE traffic — splice / connector fault
```

Options:
```bash
python live_demo.py --n 50 --sleep 0.8   # 50 windows, 0.8 s each
python live_demo.py --n 20 --sleep 2.0   # slower, easier to inspect plots
```

## Outputs (`results/`)

| file                       | description                              |
|----------------------------|------------------------------------------|
| `sample_signals.png`       | one example trace per class              |
| `training_curves.png`      | loss + accuracy per epoch                |
| `confusion_matrix.png`     | test-set confusion matrix                |
| `classification_report.txt`| per-class precision / recall / F1        |
| `metrics.json`             | summary numbers                          |
| `cnn_lstm.pt`              | trained model weights                    |

## OTDR measurements predicted by the model

| OTDR metric            | How the model computes it                           |
|------------------------|-----------------------------------------------------|
| Fault location (km)    | peak of step / notch / spike along distance axis    |
| Insertion loss (dB)    | step magnitude at splice point                      |
| Bend depth (dB)        | deviation from smoothed baseline at notch           |
| Reflection peak (dB)   | spike height above smoothed trace                   |
| End-to-end loss (dB)   | first-sample minus last-sample power                |
| Attenuation onset (km) | location of maximum slope increase                  |
| Severity               | thresholded on primary metric (low / medium / high) |
