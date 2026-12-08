"""Spectral indices and feature vectors for active lava detection.

Convention for SWIR false-color composites (as used in the dataset):
    R = SWIR2 (~2.2 µm: Sentinel-2 B12 / Landsat-8 B7)
    G = SWIR1 (~1.6 µm: Sentinel-2 B11 / Landsat-8 B6)
    B = Red   (~0.66 µm: Sentinel-2 B4 / Landsat-8 B4)

Active lava saturates SWIR2 first (red pixels) and, at higher temperatures,
also SWIR1 (yellow pixels), while the visible channel changes little.
"""
from __future__ import annotations

import cv2
import numpy as np

EPS = 1e-6


def to_float(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return np.clip(img.astype(np.float32), 0, 1)


def composite_indices(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Physics-motivated indices from the SWIR2/SWIR1/red composite."""
    rgb = to_float(rgb)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return {
        # Analogous to NHI_SWIR = (B12 - B11) / (B12 + B11) (Marchese et al., 2019)
        "nhi_swir": (R - G) / (R + G + EPS),
        # SWIR/visible thermal contrast: high in lava (red and yellow), near zero in clouds
        "tai": (R - B) / (R + B + EPS),
        # Simultaneous saturation in both SWIR bands indicates hotter flowing lava
        "hot_core": np.clip(np.minimum(R, G) - B, 0, 1),
        "brightness": rgb.max(axis=-1),
    }


def multiband_indices(b12: np.ndarray, b11: np.ndarray, b8a: np.ndarray) -> dict[str, np.ndarray]:
    """Original NHI indices (Marchese et al., 2019) computed from reflectance arrays."""
    return {
        "nhi_swir": (b12 - b11) / (b12 + b11 + EPS),
        "nhi_swnir": (b11 - b8a) / (b11 + b8a + EPS),
    }


def nhi_nir_desis(rho_995: np.ndarray, rho_850: np.ndarray) -> np.ndarray:
    """Flowing lava mask from De Los Reyes et al. (2024), Eq. (7): NHI_NIR > 0.1 and rho(995) > 0.1."""
    nhi = (rho_995 - rho_850) / (rho_995 + rho_850 + EPS)
    return (nhi > 0.1) & (rho_995 > 0.1)


def pixel_features(rgb: np.ndarray) -> np.ndarray:
    """Compact per-pixel features for the GMM data term."""
    rgb = to_float(rgb)
    idx = composite_indices(rgb)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab = lab / np.array([100.0, 128.0, 128.0], dtype=np.float32)
    return np.dstack([rgb, idx["tai"], idx["nhi_swir"], lab]).astype(np.float32)


FEATURE_NAMES = (
    ["R", "G", "B", "tai", "nhi_swir", "hot_core", "L", "a", "b"]
    + [f"{n}_s{s}" for s in (2, 6) for n in ("R", "tai", "nhi_swir")]
    + ["R_std4", "R_grad"]
)


def feature_stack(rgb: np.ndarray) -> np.ndarray:
    """Spectral and multiscale spatial features for the learned model."""
    rgb = to_float(rgb)
    idx = composite_indices(rgb)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB) / np.array([100.0, 128.0, 128.0], dtype=np.float32)
    R = rgb[..., 0]
    base = [rgb[..., 0], rgb[..., 1], rgb[..., 2], idx["tai"], idx["nhi_swir"], idx["hot_core"],
            lab[..., 0], lab[..., 1], lab[..., 2]]
    ctx = []
    for s in (2, 6):
        for ch in (R, idx["tai"], idx["nhi_swir"]):
            ctx.append(cv2.GaussianBlur(ch, (0, 0), s))
    mu = cv2.GaussianBlur(R, (0, 0), 4)
    std = np.sqrt(np.maximum(cv2.GaussianBlur(R * R, (0, 0), 4) - mu * mu, 0))
    grad = np.hypot(cv2.Sobel(R, cv2.CV_32F, 1, 0), cv2.Sobel(R, cv2.CV_32F, 0, 1))
    return np.dstack(base + ctx + [std, grad]).astype(np.float32)


MULTIBAND_NAMES = (
    ["blue", "green", "red", "nir08", "swir16", "swir22", "nhi_swir", "nhi_swnir", "tai", "ndvi", "tex_swir16"]
    + [f"{n}_s{s}" for s in (2, 6) for n in ("swir22", "nhi_swir")]
    + ["swir22_grad"]
)


def multiband_feature_stack(bands: dict[str, np.ndarray]) -> np.ndarray:
    """Radiometric features (reflectance, NHI indices, texture, context) for multiband scenes."""
    b = {k: np.clip(bands[k].astype(np.float32), 0, 2) for k in ("blue", "green", "red", "nir08", "swir16", "swir22")}
    nhi = multiband_indices(b["swir22"], b["swir16"], b["nir08"])
    tai = (b["swir22"] - b["red"]) / (b["swir22"] + b["red"] + EPS)
    ndvi = (b["nir08"] - b["red"]) / (b["nir08"] + b["red"] + EPS)
    hp = b["swir16"] - cv2.GaussianBlur(b["swir16"], (0, 0), 1.0)
    tex = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 3.0))
    ctx = [cv2.GaussianBlur(ch, (0, 0), s) for s in (2, 6) for ch in (b["swir22"], nhi["nhi_swir"])]
    grad = np.hypot(cv2.Sobel(b["swir22"], cv2.CV_32F, 1, 0), cv2.Sobel(b["swir22"], cv2.CV_32F, 0, 1))
    stack = [b["blue"], b["green"], b["red"], b["nir08"], b["swir16"], b["swir22"],
             nhi["nhi_swir"], nhi["nhi_swnir"], tai, ndvi, tex] + ctx + [grad]
    return np.dstack(stack).astype(np.float32)


# Feature set -> (names, function(rgb, bands))
FEATURE_SETS = {
    "composite": (FEATURE_NAMES, lambda rgb, bands=None: feature_stack(rgb)),
    "multiband": (MULTIBAND_NAMES, lambda rgb, bands=None: multiband_feature_stack(bands)),
}


def extract_features(feature_set: str, rgb: np.ndarray, bands: dict[str, np.ndarray] | None = None) -> np.ndarray:
    if feature_set == "multiband" and bands is None:
        raise ValueError("The 'multiband' feature set requires reflectance bands; this scene has none")
    return FEATURE_SETS[feature_set][1](rgb, bands)
