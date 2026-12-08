"""Active lava segmentation with graph cuts (min-cut / max-flow).

Binary energy (Boykov & Jolly, 2001; Rother et al., 2004):

    E(L) = sum_p D_p(L_p) + sum_{(p,q) in N} w_pq [L_p != L_q]

    D_p(l)  = -log P(x_p | l)  (class GMM or probability from a learned model)
    w_pq    = lambda * exp(-beta ||x_p - x_q||^2) / dist(p, q)   (contrast, 8-neighborhood)

The energy is submodular, so the minimum cut gives the global optimum
(Kolmogorov & Zabih, 2004). The Boykov-Kolmogorov algorithm (PyMaxflow) solves it.
For full scenes, graphs are built only in regions of interest (ROIs) around
candidate thermal anomalies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import maxflow
import numpy as np
from sklearn.mixture import GaussianMixture

from .features import composite_indices, multiband_indices, pixel_features, to_float

HARD = 1e6
# 8-neighborhood offsets (each symmetric pair is added once)
OFFSETS = [(0, 1), (1, 0), (1, 1), (1, -1)]


@dataclass
class GraphCutParams:
    lam: float = 12.0                # smoothness term weight
    n_fg: int = 3                    # lava GMM components (red, orange, yellow)
    n_bg: int = 6                    # background GMM components (vegetation, cloud, sea, plume...)
    iterations: int = 2             # GrabCut-style re-estimation rounds
    # Seeds on the SWIR2/SWIR1/red composite normalized to 0-1
    core_min_R: float = 0.90         # hot core: saturated SWIR2...
    core_min_G: float = 0.70         # ...and SWIR1 (hotter flowing lava)
    fg_min_tai: float = 0.60         # strong SWIR/visible contrast
    rim_min_R: float = 0.85          # red lava rims: high SWIR2 and mottled texture
    tex_hi: float = 0.014            # lava local texture (SWIR1 standard deviation)
    tex_lo: float = 0.009            # smooth scattering/blooming halo texture
    halo_min_R: float = 0.45
    halo_max_G: float = 0.45
    halo_min_dist: float = 6.0       # pixels from nearest hot core
    bg_max_R: float = 0.35
    bg_max_tai: float = 0.20
    bg_min_B: float = 0.40           # clouds and cloud edges (high visible reflectance)
    # Additional features for the data term
    prox_scale: float = 12.0         # pixel scale of the core-proximity prior
    w_tex: float = 10.0
    w_prox: float = 1.0
    # Ablation switches
    use_rim_seeds: bool = True       # mottled rim seeds
    use_halo_seeds: bool = True      # background seeds in the smooth plume/blooming halo
    # Multiband reflectance mode: NHI hot-pixel test (Marchese et al., 2019)
    use_nhi_seeds: bool = True
    nhi_min_swir22: float = 0.15     # minimum 2.2 µm reflectance for a hot pixel
    # ROIs and postprocessing
    roi_margin: int = 40
    roi_min_seed_px: int = 15
    min_component_px: int = 20
    max_gmm_samples: int = 20000
    random_state: int = 0
    extra: dict = field(default_factory=dict)


def local_texture(ch: np.ndarray, sigma: float = 1.0, sigma_region: float = 3.0) -> np.ndarray:
    """Local high-frequency energy (RMS of the high-pass signal).

    Removes smooth gradients from the scattering halo and detector blooming while
    retaining the mottled texture of fractured lava crust.
    """
    hp = ch - cv2.GaussianBlur(ch, (0, 0), sigma)
    return np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), sigma_region))


def core_mask(rgb: np.ndarray, p: GraphCutParams) -> np.ndarray:
    """Hot core: simultaneous SWIR2 and SWIR1 saturation with low visible reflectance."""
    rgb = to_float(rgb)
    R, G = rgb[..., 0], rgb[..., 1]
    return (R >= p.core_min_R) & (G >= p.core_min_G) & (composite_indices(rgb)["tai"] >= p.fg_min_tai)


def nhi_hot_mask(bands: dict[str, np.ndarray], p: GraphCutParams) -> np.ndarray:
    """NHI_SWIR > 0 or NHI_SWNIR > 0 hot-pixel test on reflectance (Marchese et al., 2019)."""
    idx = multiband_indices(bands["swir22"], bands["swir16"], bands["nir08"])
    return ((idx["nhi_swir"] > 0) | (idx["nhi_swnir"] > 0)) & (bands["swir22"] >= p.nhi_min_swir22)


def _crop_bands(bands, sl):
    return None if bands is None else {k: v[sl] for k, v in bands.items()}


def seeds(rgb: np.ndarray, p: GraphCutParams, bands: dict[str, np.ndarray] | None = None
          ) -> tuple[np.ndarray, np.ndarray, dict]:
    """High-confidence seeds (hard constraints) based on SWIR saturation physics.

    With reflectance `bands`, the NHI test adds lava seeds.
    Returns (fg, bg, aux), where aux contains texture and core proximity.
    """
    rgb = to_float(rgb)
    idx = composite_indices(rgb)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    tex = local_texture(G)
    core = remove_small(core_mask(rgb, p), 10)
    hot = nhi_hot_mask(bands, p) if (bands is not None and p.use_nhi_seeds) else np.zeros_like(core)
    dist = cv2.distanceTransform((~(core | hot)).astype(np.uint8), cv2.DIST_L2, 5)
    fg = core | hot
    if p.use_rim_seeds:
        fg |= (R >= p.rim_min_R) & (idx["tai"] >= p.fg_min_tai) & (tex >= p.tex_hi)
    halo = (R >= p.halo_min_R) & (G < p.halo_max_G) & (tex < p.tex_lo) & (dist > p.halo_min_dist)
    if not p.use_halo_seeds:
        halo = np.zeros_like(halo)
    bg = (R <= p.bg_max_R) | (idx["tai"] <= p.bg_max_tai) | (B >= p.bg_min_B) | halo
    aux = {"tex": tex, "prox": np.exp(-dist / p.prox_scale), "core": core, "hot": hot, "halo": halo & ~fg}
    return fg, bg & ~fg, aux


def unary_features(rgb: np.ndarray, aux: dict, p: GraphCutParams) -> np.ndarray:
    return np.dstack([pixel_features(rgb), p.w_tex * aux["tex"], p.w_prox * aux["prox"]]).astype(np.float32)


def find_rois(rgb_u8: np.ndarray, p: GraphCutParams, scale: int = 4,
              bands: dict[str, np.ndarray] | None = None) -> list[tuple[slice, slice]]:
    """Padded bounding boxes around hot-core pixel groups (and NHI pixels if bands exist)."""
    H, W = rgb_u8.shape[:2]
    scale = max(1, min(scale, H // 32, W // 32))
    size = (max(1, W // scale), max(1, H // scale))
    small = cv2.resize(rgb_u8, size, interpolation=cv2.INTER_AREA)
    fg = core_mask(small, p)
    if bands is not None and p.use_nhi_seeds:
        hot = nhi_hot_mask(bands, p).astype(np.uint8)
        fg |= cv2.resize(hot, size, interpolation=cv2.INTER_NEAREST) > 0
    k = max(3, (2 * p.roi_margin) // scale) | 1
    grown = cv2.dilate(fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    rois = []
    for i in range(1, n):
        if fg[lab == i].sum() * scale * scale < p.roi_min_seed_px:
            continue
        x, y, w, h = stats[i, :4]
        y0, x0 = max(0, y * scale - p.roi_margin), max(0, x * scale - p.roi_margin)
        y1, x1 = min(H, (y + h) * scale + p.roi_margin), min(W, (x + w) * scale + p.roi_margin)
        rois.append((slice(y0, y1), slice(x0, x1)))
    return rois


def contrast_weights(feat: np.ndarray, lam: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Contrast-sensitive edge weights for the 8-neighborhood. Returns (structure, weights)."""
    H, W, _ = feat.shape
    diffs = []
    for dy, dx in OFFSETS:
        d = np.full((H, W), np.nan, dtype=np.float32)
        ys, yd = slice(0, H - dy), slice(dy, H)
        xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
        d[ys, xs] = np.sum((feat[ys, xs] - feat[yd, xd]) ** 2, axis=-1)
        diffs.append(d)
    beta = 1.0 / (2.0 * np.nanmean(np.concatenate([x.ravel() for x in diffs])) + 1e-12)
    out = []
    for (dy, dx), d in zip(OFFSETS, diffs):
        struct = np.zeros((3, 3))
        struct[1 + dy, 1 + dx] = 1
        w = lam * np.exp(-beta * np.nan_to_num(d, nan=0.0)) / np.hypot(dy, dx)
        out.append((struct, w.astype(np.float32)))
    return out


def solve_binary(d_fg: np.ndarray, d_bg: np.ndarray, pairwise, fg_hard=None, bg_hard=None) -> np.ndarray:
    """Source-to-sink minimum cut with the source as lava. Returns a Boolean lava mask."""
    d_fg, d_bg = d_fg.astype(np.float64).copy(), d_bg.astype(np.float64).copy()
    if fg_hard is not None:
        d_fg[fg_hard], d_bg[fg_hard] = 0.0, HARD
    if bg_hard is not None:
        d_fg[bg_hard], d_bg[bg_hard] = HARD, 0.0
    g = maxflow.Graph[float]()
    ids = g.add_grid_nodes(d_fg.shape)
    for struct, w in pairwise:
        g.add_grid_edges(ids, weights=w, structure=struct, symmetric=True)
    # A source-side (lava) node cuts its sink edge and pays d_fg
    g.add_grid_tedges(ids, d_bg, d_fg)
    g.maxflow()
    return ~g.get_grid_segments(ids)


def _fit_gmm(x: np.ndarray, k: int, p: GraphCutParams) -> GaussianMixture:
    rng = np.random.default_rng(p.random_state)
    if len(x) > p.max_gmm_samples:
        x = x[rng.choice(len(x), p.max_gmm_samples, replace=False)]
    k = max(1, min(k, len(x) // 20))
    return GaussianMixture(k, covariance_type="full", reg_covar=1e-4, random_state=p.random_state).fit(x)


def gmm_unaries(feat: np.ndarray, fg: np.ndarray, bg: np.ndarray, p: GraphCutParams):
    flat = feat.reshape(-1, feat.shape[-1])
    gf = _fit_gmm(flat[fg.ravel()], p.n_fg, p)
    gb = _fit_gmm(flat[bg.ravel()], p.n_bg, p)
    d_fg = -gf.score_samples(flat).reshape(fg.shape)
    d_bg = -gb.score_samples(flat).reshape(fg.shape)
    # Clip scores so no GMM outlier can dominate and block the cut
    return np.clip(d_fg, -50, 50), np.clip(d_bg, -50, 50)


def prob_unaries(prob: np.ndarray, eps: float = 1e-4):
    prob = np.clip(prob, eps, 1 - eps)
    return -np.log(prob), -np.log(1 - prob)


def segment_roi(rgb: np.ndarray, p: GraphCutParams, prob: np.ndarray | None = None,
                return_energy: bool = False, bands: dict[str, np.ndarray] | None = None):
    """Graph cut on a crop; use learned-model `prob` as the data term when provided."""
    rgb = to_float(rgb)
    fg_seed, bg_seed, aux = seeds(rgb, p, bands)
    pairwise = contrast_weights(pixel_features(rgb), p.lam)
    if prob is not None:
        d_fg, d_bg = prob_unaries(prob)
        mask = solve_binary(d_fg, d_bg, pairwise)
    else:
        if fg_seed.sum() < 10 or bg_seed.sum() < 10:
            return np.zeros(rgb.shape[:2], bool)
        feat = unary_features(rgb, aux, p)
        fg_train, bg_train = fg_seed, bg_seed
        for _ in range(max(1, p.iterations)):
            d_fg, d_bg = gmm_unaries(feat, fg_train, bg_train, p)
            mask = solve_binary(d_fg, d_bg, pairwise, fg_seed, bg_seed)
            fg_train, bg_train = mask, ~mask
    if return_energy:
        return mask, (d_fg, d_bg, pairwise)
    return mask


def remove_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[lab]


def segment_lava(rgb_u8: np.ndarray, p: GraphCutParams | None = None,
                 prob_fn: Callable[..., np.ndarray] | None = None,
                 bands: dict[str, np.ndarray] | None = None) -> tuple[np.ndarray, list]:
    """Segment active lava in a full scene by processing only the ROIs.

    `prob_fn(rgb_crop, bands_crop)` returns per-pixel P(lava) and replaces the GMM.
    """
    p = p or GraphCutParams()
    mask = np.zeros(rgb_u8.shape[:2], bool)
    rois = find_rois(rgb_u8, p, bands=bands)
    for sl in rois:
        crop, bcrop = rgb_u8[sl], _crop_bands(bands, sl)
        prob = prob_fn(crop, bcrop) if prob_fn is not None else None
        mask[sl] |= segment_roi(crop, p, prob, bands=bcrop)
    return remove_small(mask, p.min_component_px), rois


# --------------------------------------------------------------------------------------
# Multiclass scene segmentation (alpha-expansion, Boykov-Veksler-Zabih 2001)
# --------------------------------------------------------------------------------------
SCENE_CLASSES = ["sea", "vegetation", "soil/crust", "cloud", "plume/ash", "lava"]
_PROTOTYPES = {  # RGB (0-255) values of the SWIR2/SWIR1/red composite
    0: [(6, 8, 22), (12, 16, 40), (25, 35, 80)],
    1: [(55, 80, 30), (35, 55, 20), (110, 140, 45), (75, 95, 55)],
    2: [(75, 50, 40), (110, 90, 75), (50, 40, 35)],
    3: [(225, 228, 235), (180, 185, 205), (136, 149, 183), (250, 250, 250)],
    4: [(70, 50, 50), (110, 85, 80), (150, 120, 110), (40, 30, 30)],
    5: [(250, 90, 40), (254, 200, 45), (254, 250, 35), (220, 60, 40)],
}


def scene_unaries(rgb_small: np.ndarray, temperature: float = 0.08) -> np.ndarray:
    lab = cv2.cvtColor(to_float(rgb_small), cv2.COLOR_RGB2LAB) / np.array([100.0, 128.0, 128.0], np.float32)
    D = np.empty(rgb_small.shape[:2] + (len(SCENE_CLASSES),), np.float64)
    for c, protos in _PROTOTYPES.items():
        P = cv2.cvtColor(np.array([protos], np.float32) / 255.0, cv2.COLOR_RGB2LAB)[0]
        P = P / np.array([100.0, 128.0, 128.0], np.float32)
        d = np.min([np.sum((lab - q) ** 2, axis=-1) for q in P], axis=0)
        D[..., c] = d / temperature
    return D


def segment_scene(rgb_u8: np.ndarray, scale: float = 0.125, lam: float = 1.0,
                  lava_mask: np.ndarray | None = None) -> np.ndarray:
    """Low-resolution scene-class map via alpha-expansion (Potts model)."""
    from maxflow.fastmin import aexpansion_grid

    H, W = rgb_u8.shape[:2]
    small = cv2.resize(rgb_u8, (max(1, int(W * scale)), max(1, int(H * scale))), interpolation=cv2.INTER_AREA)
    D = scene_unaries(small)
    if lava_mask is not None:
        lm = cv2.resize(lava_mask.astype(np.float32), small.shape[1::-1], interpolation=cv2.INTER_AREA) > 0.25
        D[lm, :] = 50.0
        D[lm, 5] = 0.0
        D[~lm, 5] += 50.0
    V = lam * (1 - np.eye(len(SCENE_CLASSES)))
    return aexpansion_grid(D, V, max_cycles=5).astype(np.uint8)
