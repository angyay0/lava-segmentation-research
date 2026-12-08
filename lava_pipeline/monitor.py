"""Orchestration: scene -> lava mask -> metrics -> temporal change -> risk -> report."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .graphcut import GraphCutParams, core_mask, segment_lava, segment_scene
from .metrics import (CLOUD, change_metrics, estimate_gsd, island_mask, lava_metrics, risk_assessment, sea_mask,
                      upsample_labels)
from .registration import register_similarity


@dataclass
class SceneMeta:
    name: str
    acquired: datetime | None = None
    sensor: str = "unknown"
    gsd_m: float | None = None          # if None, estimate from the island's extent


@dataclass
class SceneResult:
    meta: SceneMeta
    mask: np.ndarray
    core: np.ndarray
    labels_small: np.ndarray
    metrics: dict
    change: dict | None
    risk: dict
    timings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"scene": self.meta.name, "sensor": self.meta.sensor,
                "acquired": self.meta.acquired.isoformat() if self.meta.acquired else None,
                "metrics": self.metrics, "change": self.change, "risk": self.risk, "timings_s": self.timings}


def load_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return np.ascontiguousarray(img[:, :, ::-1])


def overlay(rgb: np.ndarray, mask: np.ndarray, core: np.ndarray | None = None, thickness: int = 2) -> np.ndarray:
    out = rgb.copy()
    cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnt, -1, (0, 255, 255), thickness)
    if core is not None:
        cnt, _ = cv2.findContours((core & mask).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnt, -1, (255, 0, 255), max(1, thickness // 2))
    return out


class LavaMonitor:
    """Process scenes in temporal order and retain history to detect changes."""

    def __init__(self, params: GraphCutParams | None = None, model=None, out_dir: str | Path | None = None):
        self.params = params or GraphCutParams()
        self.model = model
        self.out_dir = Path(out_dir) if out_dir else None
        self.history: list[SceneResult] = []
        self.reference: tuple[np.ndarray, float] | None = None

    def set_reference(self, rgb: np.ndarray, gsd_m: float | None = None) -> float:
        """Set scale from a clear scene; subsequent scenes are registered against it."""
        if gsd_m is None:
            gsd_m = estimate_gsd(segment_scene(rgb), rgb.shape[0])
        self.reference = (rgb, float(gsd_m))
        return float(gsd_m)

    def process(self, rgb: np.ndarray, meta: SceneMeta, bands: dict | None = None) -> SceneResult:
        t = {}
        t0 = time.perf_counter()
        prob_fn = self.model.predict_proba_image if self.model is not None else None
        mask, _ = segment_lava(rgb, self.params, prob_fn=prob_fn, bands=bands)
        t["graph_cut"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        labels_small = segment_scene(rgb, lava_mask=mask)
        isl = island_mask(labels_small)
        cloud_frac = float((labels_small[isl | (labels_small == CLOUD)] == CLOUD).mean())
        reg = None
        if meta.gsd_m:
            gsd, gsd_src = meta.gsd_m, "metadata"
        elif self.reference is not None and (reg := register_similarity(self.reference[0], rgb)):
            gsd, gsd_src = self.reference[1] * reg["scale"], "registration to reference scene"
        else:
            gsd, gsd_src = estimate_gsd(labels_small, rgb.shape[0]), "island north-south extent"
        sea = upsample_labels(sea_mask(labels_small).astype(np.uint8), rgb.shape[:2]) > 0
        core = core_mask(rgb, self.params) & mask
        t["context"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        m = lava_metrics(mask, gsd, sea=sea, core=core, land=upsample_labels(isl.astype(np.uint8), rgb.shape[:2]) > 0)
        m["cloud_fraction_island"] = cloud_frac
        m["gsd_source"] = gsd_src
        if reg:
            m["registration"] = {k: reg[k] for k in ("scale", "rotation_deg", "inliers")}
        change = None
        if self.history:
            prev = self.history[-1]
            hours = None
            if prev.meta.acquired and meta.acquired:
                hours = (meta.acquired - prev.meta.acquired).total_seconds() / 3600
            change = change_metrics(prev.metrics, m, hours)
        risk = risk_assessment(m, change, cloud_frac)
        t["metrics"] = time.perf_counter() - t0
        res = SceneResult(meta, mask, core, labels_small, m, change, risk, t)
        self.history.append(res)
        if self.out_dir:
            self.save(res, rgb)
        return res

    def process_path(self, path: str | Path, meta: SceneMeta | None = None) -> SceneResult:
        return self.process(load_rgb(path), meta or SceneMeta(Path(path).stem))

    def save(self, res: SceneResult, rgb: np.ndarray) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stem = res.meta.name
        cv2.imwrite(str(self.out_dir / f"{stem}_mask.png"), res.mask.astype(np.uint8) * 255)
        ov = overlay(rgb, res.mask, res.core)
        cv2.imwrite(str(self.out_dir / f"{stem}_overlay.jpg"), ov[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        (self.out_dir / f"{stem}_report.json").write_text(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
