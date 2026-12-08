import dataclasses

import numpy as np

from lava_pipeline.evaluate import scores, threshold_method
from lava_pipeline.graphcut import GraphCutParams, nhi_hot_mask, seeds, segment_lava
from tests.conftest import synthetic_bands


def test_graph_cut_recovers_channel_and_rejects_halo(scene):
    rgb, truth, halo = scene
    mask, rois = segment_lava(rgb, GraphCutParams())
    assert rois, "the hot core must produce at least one ROI"
    s = scores(mask, truth)
    assert s["iou"] > 0.7, s
    gc_halo = (mask & halo).sum() / halo.sum()
    thr_halo = (threshold_method(rgb) & halo).sum() / halo.sum()
    # the per-pixel threshold includes most of the smooth halo; the graph cut rejects most of it
    assert thr_halo > 0.5
    assert gc_halo < 0.15 and gc_halo < 0.25 * thr_halo


def test_halo_seed_ablation_changes_background_seeds(scene):
    rgb, _, halo = scene
    _, bg_full, aux = seeds(rgb, GraphCutParams())
    _, bg_abl, _ = seeds(rgb, GraphCutParams(use_halo_seeds=False))
    assert aux["halo"].sum() > 0
    assert (bg_full & halo).sum() > (bg_abl & halo).sum()


def test_nhi_seeds_in_multiband_mode(scene):
    rgb, truth, _ = scene
    bands = synthetic_bands(rgb, truth)
    p = GraphCutParams()
    hot = nhi_hot_mask(bands, p)
    assert hot[truth].mean() > 0.95 and hot[~truth].mean() < 0.01
    fg, _, _ = seeds(rgb, p, bands)
    assert fg[truth].mean() > 0.95
    fg_off, _, _ = seeds(rgb, dataclasses.replace(p, use_nhi_seeds=False), bands)
    assert fg_off.sum() < fg.sum()
    mask, _ = segment_lava(rgb, p, bands=bands)
    assert scores(mask, truth)["iou"] > 0.7


def test_no_lava_no_detection():
    rgb = np.full((200, 200, 3), (55, 80, 30), np.uint8)
    mask, rois = segment_lava(rgb, GraphCutParams())
    assert not mask.any() and rois == []
