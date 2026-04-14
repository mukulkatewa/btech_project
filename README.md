# Fiber-as-a-Sensor: OTDR Replacement via DAS + SOP + Power + CNN-LSTM

BTP project — replaces periodic OTDR testing with **continuous** multi-modal
sensing (DAS + SOP + optical power) fed into a **CNN-LSTM** classifier that
detects and classifies fiber events in real time.

## Classes
| label | event         | dominant signature                                   |
|-------|---------------|------------------------------------------------------|
| 0     | normal        | ambient noise only                                   |
| 1     | intrusion     | DAS high-amplitude vibration bursts                  |
| 2     | bending       | SOP oscillation / drift + mild power dip             |
| 3     | attenuation   | slow gradual power decay                             |
| 4     | splice_loss   | sharp step-down in power + SOP jump                  |

## Pipeline
```
synthetic DAS/SOP/POWER  →  standardize  →  CNN (Conv1d×2)  →  LSTM  →  softmax(5)
```

## Run
```bash
source venv/bin/activate        # created during setup
python generate_data.py         # writes data/X.npy, data/y.npy  (3000 × 256 × 3)
python train.py                 # trains, writes results/*
```

## Outputs (`results/`)
- `sample_signals.png`         — one example per class, 3 channels
- `training_curves.png`        — loss + accuracy per epoch
- `confusion_matrix.png`       — test-set confusion matrix
- `classification_report.txt`  — per-class precision/recall/F1
- `metrics.json`               — summary numbers
- `cnn_lstm.pt`                — trained weights

## Files
- `generate_data.py` — synthetic multi-modal fiber dataset (physics-inspired)
- `model.py`         — CNN-LSTM architecture (PyTorch)
- `train.py`         — training loop, evaluation, figures

## Mapping to OTDR functionality
| OTDR feature        | Replacement in this system                      |
|---------------------|-------------------------------------------------|
| distance            | DAS time-of-arrival mapping                     |
| attenuation         | continuous power monitoring channel             |
| splice / connector  | ML pattern on power-step + SOP jump             |
| reflection          | signal variation picked up by CNN features      |
| fiber health        | continuous classifier output (not snapshot)     |
