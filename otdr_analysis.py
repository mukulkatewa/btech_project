"""Helpers for interpreting synthetic OTDR traces."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    window = max(3, int(window) | 1)
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(values, kernel, mode="same")


def severity_from_value(value: float, medium: float, high: float) -> str:
    if value >= high:
        return "high"
    if value >= medium:
        return "medium"
    return "low"


def estimate_fault_details(label: str, trace: np.ndarray, distance_km: np.ndarray) -> Dict[str, object]:
    trace = np.asarray(trace, dtype=np.float32).reshape(-1)
    distance_km = np.asarray(distance_km, dtype=np.float32).reshape(-1)
    diffs = np.diff(trace)
    smooth = moving_average(trace, 17)

    if label == "splice_loss":
        idx = int(np.argmin(diffs)) + 1
        insertion_loss = float(max(0.0, -np.min(diffs)))
        return {
            "event_index": idx,
            "location_km": float(distance_km[idx]),
            "primary_metric": insertion_loss,
            "metric_name": "estimated insertion loss (dB)",
            "severity": severity_from_value(insertion_loss, 0.55, 0.9),
            "summary": "A sharp step down appears in the trace, consistent with splice loss.",
            "evidence": [
                f"Step location: {distance_km[idx]:.2f} km",
                f"Insertion loss estimate: {insertion_loss:.2f} dB",
            ],
        }

    if label == "reflective_event":
        spike = trace - smooth
        idx = int(np.argmax(spike))
        reflection_peak = float(max(0.0, spike[idx]))
        post_drop = float(max(0.0, trace[max(idx - 2, 0)] - trace[-1]))
        return {
            "event_index": idx,
            "location_km": float(distance_km[idx]),
            "primary_metric": reflection_peak,
            "metric_name": "reflection peak (dB)",
            "secondary_metric": post_drop,
            "secondary_name": "post-event loss (dB)",
            "severity": severity_from_value(reflection_peak, 0.65, 1.0),
            "summary": "A narrow reflective spike appears before a loss region, which matches a connector or reflective event.",
            "evidence": [
                f"Reflective peak: {reflection_peak:.2f} dB",
                f"Approx. event location: {distance_km[idx]:.2f} km",
            ],
        }

    if label == "attenuation":
        total_loss = float(max(0.0, trace[0] - trace[-1]))
        gradient = moving_average(-np.gradient(trace), 21)
        idx = int(np.argmax(gradient))
        return {
            "event_index": idx,
            "location_km": float(distance_km[idx]),
            "primary_metric": total_loss,
            "metric_name": "end-to-end loss (dB)",
            "severity": severity_from_value(total_loss, 2.3, 3.0),
            "summary": "The trace decays faster than normal, which indicates distributed attenuation.",
            "evidence": [
                f"Approx. attenuation onset: {distance_km[idx]:.2f} km",
                f"End-to-end loss estimate: {total_loss:.2f} dB",
            ],
        }

    if label == "bending_loss":
        deviation = moving_average(trace, 31) - trace
        idx = int(np.argmax(deviation))
        bend_depth = float(max(0.0, deviation[idx]))
        residual_loss = float(max(0.0, trace[max(idx - 3, 0)] - trace[-1]))
        return {
            "event_index": idx,
            "location_km": float(distance_km[idx]),
            "primary_metric": bend_depth,
            "metric_name": "bend depth (dB)",
            "secondary_metric": residual_loss,
            "secondary_name": "residual loss after bend (dB)",
            "severity": severity_from_value(bend_depth, 0.35, 0.6),
            "summary": "A broad non-reflective dip appears in the trace, which matches bending loss.",
            "evidence": [
                f"Bend location: {distance_km[idx]:.2f} km",
                f"Bend depth estimate: {bend_depth:.2f} dB",
            ],
        }

    end_to_end_loss = float(max(0.0, trace[0] - trace[-1]))
    return {
        "event_index": None,
        "location_km": None,
        "primary_metric": end_to_end_loss,
        "metric_name": "end-to-end loss (dB)",
        "severity": "none",
        "summary": "No distinct fault signature is visible in the OTDR trace.",
        "evidence": [
            f"Baseline end-to-end loss: {end_to_end_loss:.2f} dB",
            "No sharp step, broad notch, or reflective peak dominates the trace.",
        ],
    }


def format_detail_lines(details: Dict[str, object]) -> List[str]:
    lines = [details["summary"]]
    lines.extend(details.get("evidence", []))
    if details.get("secondary_metric") is not None:
        lines.append(
            f"{details['secondary_name'].capitalize()}: {float(details['secondary_metric']):.2f}"
        )
    return lines
