"""Estimate lava-flow dimensions from the lava mask."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.graph import MCP_Geometric

from .graphcut import SCENE_CLASSES

SEA, VEG, SOIL, CLOUD, PLUME, LAVA = range(len(SCENE_CLASSES))
# North-south extent of La Palma: Punta Cumplida (~28.86 N) to Punta de Fuencaliente (~28.45 N)
LA_PALMA_NS_KM = 45.0


def upsample_labels(labels: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return cv2.resize(labels, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def island_mask(labels: np.ndarray, close_px: int = 15) -> np.ndarray:
    """Largest land component (vegetation, soil, lava; clouds are excluded)."""
    land = np.isin(labels, [VEG, SOIL, LAVA]).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
    land = cv2.morphologyEx(land, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(land, connectivity=8)
    if n < 2:
        return land.astype(bool)
    return lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


def sea_mask(labels: np.ndarray) -> np.ndarray:
    """Sea class outside the filled island footprint; land shadows and plumes do not count."""
    from scipy.ndimage import binary_fill_holes

    return (labels == SEA) & ~binary_fill_holes(island_mask(labels))


def estimate_gsd(labels_small: np.ndarray, full_height: int, ns_extent_km: float = LA_PALMA_NS_KM) -> float:
    """Calibrate GSD (m/pixel) from the island's known north-south extent.

    Needed only for JPG quicklooks without georeferencing; GeoTIFF uses its transform.
    """
    rows = np.where(island_mask(labels_small).any(axis=1))[0]
    extent_px = (rows.max() - rows.min() + 1) * full_height / labels_small.shape[0]
    return ns_extent_km * 1000.0 / extent_px


def lava_metrics(mask: np.ndarray, gsd_m: float, sea: np.ndarray | None = None,
                 core: np.ndarray | None = None, buffers_m=(250, 500, 1000),
                 land: np.ndarray | None = None) -> dict:
    """Area, geodesic length, approximate vent, front, distance to sea, and exposure."""
    px_km2 = (gsd_m / 1000.0) ** 2
    out = {"gsd_m": float(gsd_m), "area_px": int(mask.sum()), "area_km2": float(mask.sum() * px_km2),
           "area_ha": float(mask.sum() * px_km2 * 100)}
    if core is not None:
        out["core_area_km2"] = float((core & mask).sum() * px_km2)
        out["core_fraction"] = float((core & mask).sum() / max(1, mask.sum()))
    if mask.sum() == 0:
        return out
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out["n_components"] = int(n - 1)
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = mask[y0:y1, x0:x1]
    if sea is not None and sea.any():
        d_sea = cv2.distanceTransform((~sea).astype(np.uint8), cv2.DIST_L2, 5)
        d_crop = d_sea[y0:y1, x0:x1]
        vent = np.unravel_index(np.argmax(np.where(m, d_crop, -1)), m.shape)
    else:
        d_sea, d_crop = None, None
        vent = np.unravel_index(np.argmax(np.where(m, xs.max() - np.arange(m.shape[1])[None, :], -1)), m.shape)
    # Geodesic distance within the flow from the approximate vent
    cost = np.where(m, 1.0, np.inf)
    dist, _ = MCP_Geometric(cost).find_costs([vent])
    dist = np.where(np.isfinite(dist), dist, -1)
    front = np.unravel_index(np.argmax(dist), m.shape)
    out["length_km"] = float(dist[front] * gsd_m / 1000.0)
    out["vent_xy"] = [int(vent[1] + x0), int(vent[0] + y0)]
    out["front_xy"] = [int(front[1] + x0), int(front[0] + y0)]
    if d_crop is not None:
        out["front_to_sea_m"] = float(d_crop[front] * gsd_m)
        out["min_dist_to_sea_m"] = float(d_crop[m].min() * gsd_m)
        out["ocean_entry"] = bool(out["min_dist_to_sea_m"] <= 3 * gsd_m)
        if out["ocean_entry"]:
            out["delta_area_ha_proxy"] = float((m & (d_crop * gsd_m <= 150)).sum() * px_km2 * 100)
    # Exposure: land not covered by lava within buffers around the flow
    if land is None:
        land = ~sea if sea is not None else np.ones_like(mask)
    d_lava = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) * gsd_m
    out["exposure_km2"] = {f"{b}m": float(((d_lava > 0) & (d_lava <= b) & land).sum() * px_km2) for b in buffers_m}
    return out


def change_metrics(prev: dict, cur: dict, hours: float | None) -> dict:
    """Growth between two scenes (absolute and per day when dates are known)."""
    out = {"d_area_km2": cur["area_km2"] - prev["area_km2"],
           "d_length_km": cur.get("length_km", 0) - prev.get("length_km", 0)}
    if hours and hours > 0:
        days = hours / 24.0
        out["area_rate_km2_day"] = out["d_area_km2"] / days
        out["front_advance_m_day"] = out["d_length_km"] * 1000 / days
        if "front_to_sea_m" in cur and out["front_advance_m_day"] > 0:
            out["eta_sea_days"] = cur["front_to_sea_m"] / out["front_advance_m_day"]
    return out


def risk_assessment(cur: dict, change: dict | None, cloud_fraction: float | None) -> dict:
    """Heuristic risk index (0-100) for prioritization. It does not replace official
    civil protection alert levels (e.g., the PEVOLCA traffic-light system)."""
    score, reasons = 0.0, []
    a = cur.get("area_km2", 0)
    score += min(30, 30 * a / 2.0)
    if a > 0:
        reasons.append(f"active lava {a:.2f} km²")
    if cur.get("ocean_entry"):
        score += 20
        reasons.append("ocean entry: acidic steam plumes (HCl), coastal explosions, unstable delta")
    elif "front_to_sea_m" in cur and cur["front_to_sea_m"] < 2000:
        score += 15 * (1 - cur["front_to_sea_m"] / 2000)
        reasons.append(f"front {cur['front_to_sea_m']:.0f} m from the sea")
    if change:
        rate = change.get("front_advance_m_day")
        if rate is not None and rate > 0:
            score += min(25, 25 * rate / 500)
            reasons.append(f"front advance {rate:.0f} m/day")
        g = change.get("area_rate_km2_day")
        if g is not None and g > 0:
            score += min(15, 15 * g / 0.5)
            reasons.append(f"area growth {g:.3f} km²/day")
    exp = cur.get("exposure_km2", {}).get("1000m", 0)
    score += min(10, 10 * exp / 10)
    score = float(min(100, score))
    level = ["LOW", "MODERATE", "HIGH", "VERY HIGH"][min(3, int(score // 25))]
    conf = None if cloud_fraction is None else float(max(0.0, 1 - cloud_fraction))
    if cloud_fraction is not None and cloud_fraction > 0.3:
        reasons.append(f"cloud cover {cloud_fraction:.0%} over the island: detection may underestimate active lava")
    return {"score": round(score, 1), "level": level, "observation_confidence": conf, "reasons": reasons}
