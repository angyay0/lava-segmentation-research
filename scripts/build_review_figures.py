"""Build diagnostic figures and a contact sheet without touching reserved predictions.

Run from the project root after the radiometric benchmark has been trained.
The figures are observations and annotation aids, not reference masks.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lava_pipeline.dataset import load_chip
from lava_pipeline.evaluate import graphcut_method, model_method, nhi_method, threshold_method
from lava_pipeline.graphcut import GraphCutParams, contrast_weights, find_rois, gmm_unaries, seeds, solve_binary, unary_features
from lava_pipeline.features import pixel_features, to_float
from lava_pipeline.model import LavaPixelModel


DATA = Path("data/cpu_benchmark/chips")
REVIEW = Path("annotations/cpu_final_todo")
FIGURES = Path("outputs/review_figures")
FIGURES.mkdir(parents=True, exist_ok=True)


def chip(prefix: str):
    matches = sorted(DATA.glob(prefix + "*"))
    if len(matches) != 1:
        raise ValueError(f"Expected one chip for {prefix}: {matches}")
    return load_chip(matches[0], with_bands=True)


def overlay(rgb: np.ndarray, mask: np.ndarray, color=(0, 255, 255), alpha=.65) -> np.ndarray:
    out = rgb.copy()
    out[mask] = (out[mask] * (1 - alpha) + np.asarray(color) * alpha).astype(np.uint8)
    return out


def axis_image(ax, rgb, title):
    ax.imshow(rgb)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def overview():
    items = [
        ("etna_2021__sentinel-2-l2a__2021-03-15", "Etna, train"),
        ("fagradalsfjall_2021__sentinel-2-l2a__2021-09-11", "Fagradalsfjall, validation"),
        ("la_palma_2021__sentinel-2-l2a__2021-09-30", "La Palma, inspected test"),
        ("mauna_loa_2022__sentinel-2-l2a__2022-12-08", "Mauna Loa, inspected test"),
        ("tenerife_fire_2023__sentinel-2-l2a__2023-08-18", "Tenerife wildfire, inspected test"),
        ("kilauea_summit_2021__sentinel-2-l2a__2021-03-03", "Kilauea, reserved test"),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (key, title) in zip(axs.flat, items):
        source = Path("data/cpu_final/chips") / key
        c = load_chip(source, with_bands=False)
        axis_image(ax, c.composite, title + "\n" + str(c.meta.get("date", ""))[:10])
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_dataset_overview.png", dpi=200)
    plt.close(fig)


def fire_confuser():
    c = chip("tenerife_fire_2023__sentinel-2-l2a__2023-08-18")
    model = LavaPixelModel.load("models/cpu_benchmark/by_system_hgb.joblib")
    p = GraphCutParams()
    methods = [
        ("SWIR threshold", threshold_method),
        ("NHI", nhi_method(p)),
        ("Graph cut", graphcut_method(p)),
        ("HGB", model_method(model, p, refine=False)),
        ("HGB + graph cut", model_method(model, p, refine=True)),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(13, 8))
    axis_image(axs.flat[0], c.composite, "Tenerife wildfire\nSWIR composite")
    for ax, (name, fn) in zip(list(axs.flat)[1:], methods):
        pred = fn(c.composite, c.bands)
        axis_image(ax, overlay(c.composite, pred), f"{name}\n{int(pred.sum()):,} detected pixels")
        print(name, int(pred.sum()))
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_fire_confuser.png", dpi=200)
    plt.close(fig)


def cloud_failure():
    c = chip("mauna_loa_2022__sentinel-2-l2a__2022-11-28")
    suggest_path = REVIEW / f"{c.id}_ignore_suggestion.png"
    suggest = cv2.imread(str(suggest_path), cv2.IMREAD_GRAYSCALE) > 127
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.5))
    axis_image(axs[0], c.composite, "Mauna Loa, 28 Nov 2022\nSWIR composite")
    axis_image(axs[1], overlay(c.composite, c.pseudo_mask),
               f"Graph-cut pseudo-label\n{int(c.pseudo_mask.sum()):,} pixels")
    axis_image(axs[2], overlay(c.composite, suggest, color=(88, 170, 255), alpha=.50),
               f"SCL ignore suggestion\n{int(suggest.sum()):,} pixels")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_cloud_failure.png", dpi=200)
    plt.close(fig)


def stages():
    c = chip("la_palma_2021__sentinel-2-l2a__2021-09-30")
    p = GraphCutParams()
    rois = find_rois(c.composite, p, bands=c.bands)
    if not rois:
        raise ValueError("La Palma has no ROI")
    sl = max(rois, key=lambda s: (s[0].stop - s[0].start) * (s[1].stop - s[1].start))
    crop = c.composite[sl]
    bands = {k: v[sl] for k, v in c.bands.items()}
    rgb = to_float(crop)
    fg, bg, aux = seeds(rgb, p, bands)
    feat = unary_features(rgb, aux, p)
    d_fg, d_bg = gmm_unaries(feat, fg, bg, p)
    pw = contrast_weights(pixel_features(rgb), p.lam)
    mask = solve_binary(d_fg, d_bg, pw, fg, bg)
    seed_rgb = np.zeros_like(crop)
    seed_rgb[bg] = (0, 150, 0)
    seed_rgb[aux["halo"]] = (60, 90, 255)
    seed_rgb[fg] = (255, 0, 0)
    panels = [
        (crop, "SWIR composite", None),
        (seed_rgb, "Seeds", None),
        (np.clip(d_bg - d_fg, -30, 30), "Data-term contrast", "RdBu_r"),
        (np.minimum(pw[0][1], pw[1][1]), "Spatial weights", "gray"),
        (overlay(crop, mask), "Minimum cut", None),
    ]
    fig, axs = plt.subplots(1, 5, figsize=(16, 3.5))
    for ax, (im, title, cmap) in zip(axs, panels):
        ax.imshow(im, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_graph_stages.png", dpi=200)
    plt.close(fig)


def contact_sheet():
    keys = [p.name.removesuffix("_image.png") for p in sorted(REVIEW.glob("*_image.png"))
            if "2022-11-28" not in p.name]
    fig, axs = plt.subplots(4, 2, figsize=(12, 19))
    for ax, key in zip(axs.flat, keys):
        rgb = cv2.cvtColor(cv2.imread(str(REVIEW / f"{key}_image.png")), cv2.COLOR_BGR2RGB)
        suggestion = cv2.imread(str(REVIEW / f"{key}_ignore_suggestion.png"), cv2.IMREAD_GRAYSCALE) > 127
        axis_image(ax, overlay(rgb, suggestion, color=(88, 170, 255), alpha=.35),
                   key.replace("__sentinel-2-l2a__", "  ") + "\nBlue: unreviewed SCL suggestion")
    for ax in list(axs.flat)[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("annotations/review_contact_sheet.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    overview()
    fire_confuser()
    cloud_failure()
    stages()
    contact_sheet()
    print("Diagnostic figures and annotation contact sheet written")
