"""Evaluation: segmentation scores, bootstrap confidence intervals, baselines and LaTeX table writers."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np

from .features import composite_indices, to_float
from .graphcut import GraphCutParams, find_rois, nhi_hot_mask, remove_small, segment_lava

Method = Callable[[np.ndarray, dict | None], np.ndarray | None]


def scores(pred: np.ndarray, ref: np.ndarray, valid: np.ndarray | None = None) -> dict:
    if pred.shape != ref.shape or (valid is not None and valid.shape != ref.shape):
        raise ValueError("Prediction, reference and validity masks must have the same dimensions")
    valid = np.ones(ref.shape, bool) if valid is None else valid.astype(bool)
    if not valid.any():
        raise ValueError("No observable pixels remain after applying the ignore mask")
    tp, fp, fn = int((pred & ref & valid).sum()), int((pred & ~ref & valid).sum()), int((~pred & ref & valid).sum())
    ref_px, pred_px = int((ref & valid).sum()), int((pred & valid).sum())
    prec = tp / (tp + fp) if tp + fp else float(ref_px == 0)
    rec = tp / (tp + fn) if tp + fn else 1.0
    return {"iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "fp_px": fp,
            "area_err": (pred_px - ref_px) / max(1, ref_px), "valid_px": int(valid.sum())}


def bootstrap_ci(values, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    v = np.asarray(values, float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float("nan"), float("nan")
    boots = np.random.default_rng(seed).choice(v, (n, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


# ------------------------------------------------------------------------------------------ methods
def threshold_method(rgb, bands=None, r_min: float = 0.85, tai_min: float = 0.6):
    r = to_float(rgb)
    return (r[..., 0] >= r_min) & (composite_indices(r)["tai"] >= tai_min)


def nhi_method(params: GraphCutParams) -> Method:
    return lambda rgb, bands=None: None if bands is None else remove_small(nhi_hot_mask(bands, params), 1)


def graphcut_method(params: GraphCutParams) -> Method:
    return lambda rgb, bands=None: segment_lava(rgb, params, bands=bands)[0]


def model_method(model, params: GraphCutParams, refine: bool, threshold: float = 0.5) -> Method:
    """Learned data term. refine=False -> P>threshold inside the ROIs; refine=True -> graph cut on -log P."""
    def run(rgb, bands=None):
        if refine:
            return segment_lava(rgb, params, prob_fn=model.predict_proba_image, bands=bands)[0]
        out = np.zeros(rgb.shape[:2], bool)
        for sl in find_rois(rgb, params, bands=bands):
            b = None if bands is None else {k: v[sl] for k, v in bands.items()}
            out[sl] |= model.predict_proba_image(rgb[sl], b) > threshold
        return remove_small(out, params.min_component_px)
    return run


def evaluate(methods: dict[str, Method], chips: list) -> list[dict]:
    """Per chip and method: scores against `chip.label` (reference if present, else pseudo-label) and time."""
    records = []
    for chip in chips:
        ref = chip.label if chip.label is not None else np.zeros(chip.composite.shape[:2], bool)
        valid = None if chip.ignore_mask is None else ~chip.ignore_mask
        for name, fn in methods.items():
            t0 = time.perf_counter()
            pred = fn(chip.composite, chip.bands)
            dt = time.perf_counter() - t0
            if pred is None:
                continue
            records.append({"chip": chip.id, "event": chip.event, "role": chip.meta.get("role", "eruption"),
                            "method": name, "reference": "manual" if chip.ref_mask is not None else "pseudo",
                            "time_s": dt, "mpx": chip.composite.shape[0] * chip.composite.shape[1] / 1e6,
                            **scores(pred, ref, valid)})
    return records


def aggregate(records: list[dict], key: str = "method") -> dict[str, dict]:
    """Eruption chips -> IoU/F1/P/R with 95% bootstrap CI; non-eruption chips -> false-alarm rate."""
    out = {}
    for name in dict.fromkeys(r[key] for r in records):
        rs = [r for r in records if r[key] == name]
        pos = [r for r in rs if r["role"] == "eruption"]
        neg = [r for r in rs if r["role"] != "eruption"]
        event_id = lambda r: r.get("event") or r.get("chip") or id(r)
        events = list(dict.fromkeys(event_id(r) for r in pos))
        a = {m: bootstrap_ci([np.mean([r[m] for r in pos if event_id(r) == event])
                              for event in events]) for m in ("iou", "f1", "precision", "recall")}
        a["n_pos"], a["n_neg"] = len(pos), len(neg)
        a["n_events"] = len(events)
        a["false_alarm_rate"] = float(np.mean([r["fp_px"] > 0 for r in neg])) if neg else float("nan")
        a["ms_per_mpx"] = 1000 * sum(r["time_s"] for r in rs) / max(1e-9, sum(r["mpx"] for r in rs))
        out[name] = a
    return out


# --------------------------------------------------------------------------------------------- LaTeX
def tex_escape(s) -> str:
    return str(s).replace("\\", "/").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def fmt_ci(t: tuple[float, float, float], digits: int = 3) -> str:
    m, lo, hi = t
    if np.isnan(m):
        return "--"
    if np.isnan(lo):
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} \\scriptsize[{lo:.{digits}f}, {hi:.{digits}f}]"


def tabular(header: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or "l" + "c" * (len(header) - 1)
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(str(c) for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_tex(path: str | Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path
