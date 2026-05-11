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

## Setup on another computer

Use these steps on any machine where the project is not set up yet (new laptop, lab PC, teammate’s system, etc.). All Python packages go into a virtual environment so nothing conflicts with your global Python.

**Prerequisites**

- **Python** 3.9 or newer (3.10+ recommended). Check: `python3 --version` (on some systems the command is `python --version`).
- **Git** only if you clone the repo; if you copy a ZIP folder, skip clone and open a terminal inside the `models` directory.

**1. Get the code**

- Clone: `git clone <repository-url>` then `cd btp_project/models` (adjust the path if your parent folder name differs).
- Or copy/unzip the project and `cd` into the `models` folder that contains `train.py` and `generate_data.py`.

**2. Create and activate a virtual environment**

```bash
python3 -m venv venv
```

Activate it:

- **Linux / macOS:** `source venv/bin/activate`
- **Windows (Command Prompt):** `venv\Scripts\activate.bat`
- **Windows (PowerShell):** `venv\Scripts\Activate.ps1`  
  If PowerShell blocks scripts, run once as Administrator: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

Your shell prompt should show `(venv)` when it is active. Deactivate later with `deactivate`.
odec
**3. Install Python dependencies**

```bash
pip install --upgrade pip
pip install torch numpy matplotlib seaborn scikit-learn
```

If installing `torch` fails or you want the official CPU/GPU wheel for your OS, use the selector at [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/), then install the rest: `pip install numpy matplotlib seaborn scikit-learn`. Training uses **CUDA automatically** when PyTorch is built with GPU support and drivers are installed; otherwise it runs on **CPU** (slower but sufficient for this small synthetic project).

**4. Generate data and train (full program)**

From the `models` directory, with the virtual environment **activated**:

```bash
python generate_data.py    # creates data/ (X.npy, y.npy, meta.npz)
python train.py            # trains CNN-LSTM, writes figures + results/cnn_lstm.pt
```

**5. Optional scripts** (require `data/` and `results/cnn_lstm.pt` from step 4)

```bash
python predict.py          # classify samples; optional: python predict.py --file your.npy
python live_demo.py        # streaming-style demo (default ~30 windows)
python baselines.py        # RF / 1D-CNN / CNN-LSTM comparison for the paper
```

The `data/` folder and `results/*.pt` weights are reproducible from the commands above; they are typically not committed to git, so a fresh clone must run steps 4 (and 5 if needed).

## Run (quick reference, after setup)

```bash
source venv/bin/activate        # Linux/macOS — see “Setup on another computer” for Windows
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
- `build_frontend_data.py` — exports representative traces and fault diagnostics for the frontend
- `frontend/`        — simple static OTDR-style dashboard

## Frontend dashboard

The project also includes a simple frontend that shows:

- an OTDR-style optical power trace
- the likely fault location on the fiber
- a plain-language explanation of the fault
- quick DAS / SOP / Power summaries

Generate the dashboard data:

```bash
venv/bin/python build_frontend_data.py
```

Open the frontend:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000/frontend/` in a browser.

## Mapping to OTDR functionality
| OTDR feature        | Replacement in this system                      |
|---------------------|-------------------------------------------------|
| distance            | DAS time-of-arrival mapping                     |
| attenuation         | continuous power monitoring channel             |
| splice / connector  | ML pattern on power-step + SOP jump             |
| reflection          | signal variation picked up by CNN features      |
| fiber health        | continuous classifier output (not snapshot)     |
