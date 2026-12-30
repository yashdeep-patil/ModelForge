"""Bounded, aggregated development-reference and inference drift statistics.

The KS statistic is computed on shared histogram boundaries; it is a binned
approximation, not an exact two-sample test. No individual inputs are stored.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DriftConfig:
    min_samples: int = 30
    psi_warning: float = .1
    psi_critical: float = .25
    ks_warning: float = .1
    ks_critical: float = .2
    missing_warning: float = .1
    missing_critical: float = .2
    unseen_warning: float = .05
    unseen_critical: float = .2

    def __post_init__(self):
        if self.min_samples < 2:
            raise ValueError("min_samples must be at least 2")
        for name in ("psi", "ks", "missing", "unseen"):
            low, high = getattr(self, name + "_warning"), getattr(self, name + "_critical")
            if not 0 <= low < high or (name != "psi" and high > 1):
                raise ValueError(f"Invalid {name} thresholds")


def build_reference(frame: pd.DataFrame, kinds) -> dict:
    """Fit fixed bins on development features only; never use targets."""
    features = {}
    for name, kind in kinds:
        series = frame[name]
        observed = series.dropna()
        if kind == "numeric":
            values = observed.to_numpy(dtype=float)
            if len(values):
                cuts = np.unique(np.quantile(values, np.linspace(0, 1, 11)[1:-1], method="nearest")).tolist()
                if len(set(values.tolist())) == 1:
                    constant = float(values[0])
                    cuts = [constant, float(np.nextafter(constant, np.inf))] if np.isfinite(np.nextafter(constant, np.inf)) else [constant]
            else:
                cuts = []
            features[name] = {"kind": kind, "cuts": cuts}
        else:
            categories = sorted({str(value) for value in observed})
            features[name] = {"kind": kind, "categories": categories}
    reference = {"rows": len(frame), "features": features}
    counts = aggregate(frame, reference)
    for name in features:
        features[name]["reference"] = counts[name]
    return reference


def aggregate(frame: pd.DataFrame, reference: dict) -> dict:
    """Return only per-feature bin counts, missing counts and row totals."""
    result = {}
    for name, spec in reference["features"].items():
        series = frame[name]
        observed = series.dropna()
        if spec["kind"] == "numeric":
            indices = np.searchsorted(spec["cuts"], observed.to_numpy(dtype=float), side="right")
            bins = np.bincount(indices, minlength=len(spec["cuts"]) + 1).tolist()
        else:
            positions = {value: i for i, value in enumerate(spec["categories"])}
            indices = [positions.get(str(value), len(positions)) for value in observed]
            bins = np.bincount(indices, minlength=len(positions) + 1).tolist()
        result[name] = {"rows": len(series), "missing": int(series.isna().sum()), "bins": bins}
    return result


def compare(reference: dict, observations: list[dict], config: DriftConfig = DriftConfig()) -> dict:
    """Compare aggregate bins; PSI uses epsilon smoothing for empty bins."""
    severity = {"normal": 0, "warning": 1, "critical": 2}
    output = []
    for name, spec in reference["features"].items():
        base = spec["reference"]
        recent = [item[name] for item in observations if name in item]
        n = sum(item["rows"] for item in recent)
        missing = sum(item["missing"] for item in recent)
        current = np.sum([item["bins"] for item in recent], axis=0) if recent else np.zeros(len(base["bins"]), dtype=int)
        ref_counts = np.asarray(base["bins"], dtype=float)
        ref_nonmissing, nonmissing = float(ref_counts.sum()), int(current.sum())
        record = {"name": name, "kind": spec["kind"], "rows": n, "reference_rows": base["rows"], "reference_missing_rate": base["missing"] / base["rows"] if base["rows"] else 0., "missing_rate": missing / n if n else None, "reference_counts": base["bins"], "current_counts": current.tolist(), "bin_labels": ([f"bin {i + 1}" for i in range(len(base["bins"]))] if spec["kind"] == "numeric" else spec["categories"] + ["<unseen>"]), "cuts": spec.get("cuts"), "status": "insufficient_data", "psi": None, "ks_binned": None, "unseen_rate": None}
        record["missing_rate_change"] = record["missing_rate"] - record["reference_missing_rate"] if n else None
        if n >= config.min_samples and base["rows"] >= config.min_samples:
            delta = abs(record["missing_rate_change"])
            signals = [(delta, config.missing_warning, config.missing_critical)]
            if nonmissing >= config.min_samples and ref_nonmissing >= config.min_samples:
                p = (ref_counts + 1e-6) / (ref_nonmissing + len(ref_counts) * 1e-6)
                q = (current + 1e-6) / (nonmissing + len(current) * 1e-6)
                psi = float(np.sum((q - p) * np.log(q / p)))
                record["psi"] = psi
                signals.append((psi, config.psi_warning, config.psi_critical))
                if spec["kind"] == "numeric":
                    ks = float(np.max(np.abs(np.cumsum(ref_counts / ref_nonmissing) - np.cumsum(current / nonmissing))))
                    record["ks_binned"] = ks
                    signals.append((ks, config.ks_warning, config.ks_critical))
                else:
                    unseen = float(current[-1] / nonmissing)
                    record["unseen_rate"] = unseen
                    signals.append((unseen, config.unseen_warning, config.unseen_critical))
            record["status"] = max(("critical" if value >= high else "warning" if value >= low else "normal" for value, low, high in signals), key=severity.get)
            if (nonmissing < config.min_samples or ref_nonmissing < config.min_samples) and record["status"] == "normal":
                record["status"] = "insufficient_data"
        output.append(record)
    return {"features": output, "min_samples": config.min_samples, "ks_method": "binned approximation", "limitations": "Feature drift does not establish model accuracy loss or causation; no automatic retraining."}
