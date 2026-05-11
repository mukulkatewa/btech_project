import json
import os
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from generate_data import (
    CLASSES,
    FS,
    T,
    make_attenuation,
    make_bending,
    make_intrusion,
    make_normal,
    make_splice_loss,
)
from model import CNNLSTM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FIBER_LENGTH_KM = 12.8
REPRESENTATIVE_TRIALS = 64
OUTPUT_PATH = os.path.join("frontend", "data.js")
ACTIONS = {
    "normal": "Continue monitoring. No repair action is needed right now.",
    "intrusion": "Inspect the route immediately. A vibration burst may indicate tapping, digging, or physical interference.",
    "bending": "Check the cable path for a bend or pressure point and reduce mechanical stress.",
    "attenuation": "Plan maintenance. The optical signal is weakening gradually and can worsen over time.",
    "splice_loss": "Inspect the splice or connector near the marked point and prepare for rerouting if traffic is affected.",
}
PLAIN_LANGUAGE = {
    "normal": "All three sensor channels stay close to baseline. The fiber looks healthy in this window.",
    "intrusion": "A short, strong vibration appears in the DAS channel while optical power stays mostly stable.",
    "bending": "The SOP channel swings repeatedly and optical power dips slightly, which matches mechanical bending or stress.",
    "attenuation": "Optical power drops gradually across the trace, which points to distributed loss rather than one sharp break.",
    "splice_loss": "The power trace shows a sudden step down at one point, which is typical of splice or connector loss.",
}
GENERATORS: Dict[str, Callable[[], np.ndarray]] = {
    "normal": make_normal,
    "intrusion": make_intrusion,
    "bending": make_bending,
    "attenuation": make_attenuation,
    "splice_loss": make_splice_loss,
}


def load_model() -> CNNLSTM:
    model = CNNLSTM(n_channels=3, n_classes=len(CLASSES)).to(DEVICE)
    state = torch.load("results/cnn_lstm.pt", map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


def load_stats() -> Tuple[np.ndarray, np.ndarray]:
    X = np.load("data/X.npy")
    mu = X.reshape(-1, X.shape[-1]).mean(axis=0)
    sd = X.reshape(-1, X.shape[-1]).std(axis=0) + 1e-8
    return mu, sd


def classify(model: CNNLSTM, window: np.ndarray, mu: np.ndarray, sd: np.ndarray):
    x = (window - mu) / sd
    xb = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(xb)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    order = np.argsort(probs)[::-1]
    top3 = [{"label": CLASSES[idx], "probability": round(float(probs[idx]), 4)} for idx in order[:3]]
    return int(order[0]), float(probs[order[0]]), probs, top3


def idx_to_km(idx: int) -> float:
    return round(idx * FIBER_LENGTH_KM / (T - 1), 2)


def relative_power_db(power: np.ndarray) -> np.ndarray:
    reference = max(float(np.max(power)), 1e-6)
    return 10.0 * np.log10(np.clip(power / reference, 1e-6, None))


def severity_from_ratio(value: float, low: float, medium: float) -> str:
    if value >= medium:
        return "high"
    if value >= low:
        return "medium"
    return "low"


def derive_fault_details(label: str, window: np.ndarray) -> Dict[str, object]:
    das = window[:, 0]
    sop = window[:, 1]
    power = window[:, 2]
    power_db = relative_power_db(power)
    median_das = float(np.median(das))
    mean_sop = float(np.mean(sop))
    power_drop = float(power[0] - power[-1])
    power_step = np.diff(power)

    if label == "intrusion":
        idx = int(np.argmax(np.abs(das - median_das)))
        vibration_peak = float(np.max(np.abs(das - median_das)))
        severity = severity_from_ratio(vibration_peak, 0.75, 1.1)
        summary = f"Strong vibration burst is centered near {idx_to_km(idx)} km."
        evidence = [
            f"Peak DAS swing: {vibration_peak:.2f} a.u.",
            f"Power stays nearly flat: end-to-end change {power_drop:.3f}.",
            "Short, local burst pattern matches physical interference instead of continuous loss.",
        ]
        return {
            "fault_location_km": idx_to_km(idx),
            "fault_index": idx,
            "severity": severity,
            "summary": summary,
            "evidence": evidence,
            "span": "localized event",
        }

    if label == "bending":
        idx = int(np.argmax(np.abs(sop - mean_sop)))
        sop_span = float(np.ptp(sop))
        power_dip = float(np.max(power) - np.min(power))
        severity = severity_from_ratio(sop_span, 0.45, 0.75)
        summary = f"Polarization stress is strongest around {idx_to_km(idx)} km and extends across much of the trace."
        evidence = [
            f"SOP swing range: {sop_span:.2f} a.u.",
            f"Associated power dip: {power_dip:.3f}.",
            "Oscillating SOP with only a mild power dip fits bending better than splice loss.",
        ]
        return {
            "fault_location_km": idx_to_km(idx),
            "fault_index": idx,
            "severity": severity,
            "summary": summary,
            "evidence": evidence,
            "span": "broad stress region",
        }

    if label == "attenuation":
        total_drop = max(0.0, power_drop)
        threshold = total_drop * 0.2
        drop_curve = power[0] - power
        idx = int(np.argmax(drop_curve >= threshold)) if total_drop > 0 else 0
        if total_drop <= 0 or drop_curve[idx] < threshold:
            idx = int(np.argmin(np.gradient(power)))
        severity = severity_from_ratio(total_drop, 0.05, 0.1)
        summary = f"Signal loss starts around {idx_to_km(idx)} km and keeps increasing toward the fiber end."
        evidence = [
            f"End-to-end power drop: {total_drop:.3f}.",
            f"Trace slope in OTDR view: {power_db[-1] - power_db[idx]:.2f} dB from onset to end.",
            "The decrease is gradual, so the issue looks distributed instead of a single abrupt break.",
        ]
        return {
            "fault_location_km": idx_to_km(idx),
            "fault_index": idx,
            "severity": severity,
            "summary": summary,
            "evidence": evidence,
            "span": "distributed loss",
        }

    if label == "splice_loss":
        idx = int(np.argmin(power_step)) + 1
        step_drop = float(np.max([0.0, -np.min(power_step)]))
        sop_jump = float(abs(sop[idx] - sop[max(idx - 1, 0)]))
        severity = severity_from_ratio(step_drop, 0.035, 0.07)
        summary = f"A sharp step appears near {idx_to_km(idx)} km, which is consistent with splice or connector loss."
        evidence = [
            f"Instant power step: {step_drop:.3f}.",
            f"SOP jump at the same point: {sop_jump:.3f}.",
            "A sudden local drop is the clearest OTDR-style marker of a splice issue in this dataset.",
        ]
        return {
            "fault_location_km": idx_to_km(idx),
            "fault_index": idx,
            "severity": severity,
            "summary": summary,
            "evidence": evidence,
            "span": "single-point discontinuity",
        }

    return {
        "fault_location_km": None,
        "fault_index": None,
        "severity": "none",
        "summary": "No strong fault signature is present in this trace.",
        "evidence": [
            f"End-to-end power change: {power_drop:.3f}.",
            f"DAS peak swing: {np.max(np.abs(das - median_das)):.2f} a.u.",
            "All channels remain within their normal operating envelope.",
        ],
        "span": "healthy fiber",
    }


def pick_representative_case(model: CNNLSTM, mu: np.ndarray, sd: np.ndarray, target_label: str) -> Dict[str, object]:
    generator = GENERATORS[target_label]
    best: Optional[Dict[str, object]] = None
    target_idx = CLASSES.index(target_label)

    for _ in range(REPRESENTATIVE_TRIALS):
        window = generator()
        pred_idx, conf, probs, top3 = classify(model, window, mu, sd)
        correct = pred_idx == target_idx
        score = conf + (1.0 if correct else 0.0) + float(probs[target_idx])
        candidate = {
            "window": window,
            "pred_idx": pred_idx,
            "confidence": conf,
            "top3": top3,
            "score": score,
            "target_probability": float(probs[target_idx]),
        }
        if best is None or score > float(best["score"]):
            best = candidate

    assert best is not None
    window = best["window"]
    predicted_label = CLASSES[int(best["pred_idx"])]
    details = derive_fault_details(predicted_label, window)
    distance_km = np.linspace(0.0, FIBER_LENGTH_KM, T)
    power_db = relative_power_db(window[:, 2])

    channel_stats = {
        "das": {
            "label": "DAS vibration",
            "min": round(float(np.min(window[:, 0])), 3),
            "max": round(float(np.max(window[:, 0])), 3),
            "range": round(float(np.ptp(window[:, 0])), 3),
        },
        "sop": {
            "label": "SOP drift",
            "min": round(float(np.min(window[:, 1])), 3),
            "max": round(float(np.max(window[:, 1])), 3),
            "range": round(float(np.ptp(window[:, 1])), 3),
        },
        "power": {
            "label": "Optical power",
            "min": round(float(np.min(window[:, 2])), 3),
            "max": round(float(np.max(window[:, 2])), 3),
            "range": round(float(np.ptp(window[:, 2])), 3),
        },
    }

    return {
        "id": target_label,
        "expectedLabel": target_label,
        "predictedLabel": predicted_label,
        "confidence": round(float(best["confidence"]), 4),
        "action": ACTIONS[predicted_label],
        "plainLanguage": PLAIN_LANGUAGE[predicted_label],
        "match": predicted_label == target_label,
        "fault": details,
        "top3": best["top3"],
        "channelStats": channel_stats,
        "trace": {
            "distanceKm": [round(float(x), 3) for x in distance_km],
            "powerDb": [round(float(x), 4) for x in power_db],
            "das": [round(float(x), 4) for x in window[:, 0]],
            "sop": [round(float(x), 4) for x in window[:, 1]],
            "power": [round(float(x), 4) for x in window[:, 2]],
        },
    }


def load_metrics() -> Dict[str, object]:
    with open("results/metrics.json", "r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    return {
        "testAccuracy": round(float(metrics["test_accuracy"]), 4),
        "bestValAccuracy": round(float(metrics["best_val_accuracy"]), 4),
        "epochs": int(metrics["epochs"]),
    }


def build_payload() -> Dict[str, object]:
    model = load_model()
    mu, sd = load_stats()
    cases = [pick_representative_case(model, mu, sd, label) for label in CLASSES]
    return {
        "meta": {
            "fiberLengthKm": FIBER_LENGTH_KM,
            "windowSamples": T,
            "sampleRateHz": FS,
            "windowDurationMs": round(T / FS * 1000.0, 1),
            "metrics": load_metrics(),
            "notes": [
                "This dashboard uses synthetic demo data from the project dataset.",
                "Distance is shown with a simple 0 to 12.8 km mapping for easy OTDR-style viewing.",
                "The main graph is relative optical power in dB. Fault location comes from the strongest class-specific signature.",
            ],
        },
        "cases": cases,
    }


def main() -> None:
    payload = build_payload()
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as handle:
        handle.write("window.OTDR_DASHBOARD_DATA = ")
        json.dump(payload, handle, indent=2)
        handle.write(";\n")
    print(f"Wrote frontend data to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
