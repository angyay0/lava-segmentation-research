"""Scene co-registration (SIFT + RANSAC) to propagate GSD and compare dates."""
from __future__ import annotations

import cv2
import numpy as np


def _gray_small(rgb: np.ndarray, scale: float) -> np.ndarray:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def register_similarity(ref_rgb: np.ndarray, rgb: np.ndarray, work_scale: float = 0.25,
                        n_features: int = 4000) -> dict | None:
    """Similarity transform from image to reference. Returns scale, rotation, matrix, and inliers."""
    a, b = _gray_small(ref_rgb, work_scale), _gray_small(rgb, work_scale)
    sift = cv2.SIFT_create(n_features)
    k1, d1 = sift.detectAndCompute(a, None)
    k2, d2 = sift.detectAndCompute(b, None)
    if d1 is None or d2 is None:
        return None
    matches = cv2.BFMatcher().knnMatch(d2, d1, k=2)
    good = [m for m, n in (x for x in matches if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None
    src = np.float32([k2[m.queryIdx].pt for m in good]) / work_scale
    dst = np.float32([k1[m.trainIdx].pt for m in good]) / work_scale
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3 / work_scale)
    if M is None or inl.sum() < 8:
        return None
    return {"matrix": M, "scale": float(np.hypot(M[0, 0], M[1, 0])),
            "rotation_deg": float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), "inliers": int(inl.sum())}


def warp_mask_to_ref(mask: np.ndarray, M: np.ndarray, ref_shape: tuple[int, int]) -> np.ndarray:
    return cv2.warpAffine(mask.astype(np.uint8), M, (ref_shape[1], ref_shape[0]), flags=cv2.INTER_NEAREST) > 0
