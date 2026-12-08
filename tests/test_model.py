import importlib.util

import numpy as np
import pytest

from lava_pipeline.evaluate import model_method, scores
from lava_pipeline.graphcut import GraphCutParams, segment_lava
from lava_pipeline.model import LavaPixelModel, load_model
from tests.conftest import synthetic_bands, synthetic_scene


def _train(feature_set="composite"):
    p = GraphCutParams()
    samples = []
    for s in (0, 1):
        rgb, truth, _ = synthetic_scene(s)
        bands = synthetic_bands(rgb, truth) if feature_set == "multiband" else None
        pseudo, _ = segment_lava(rgb, p, bands=bands)
        samples.append((rgb, bands, pseudo, f"synthetic_{s}"))
    return LavaPixelModel(p, feature_set, hyper=dict(max_iter=60, learning_rate=0.1, max_leaf_nodes=15,
                                                     l2_regularization=1.0)).fit(samples)


@pytest.fixture(scope="module")
def model():
    return _train()


def test_joblib_roundtrip_and_metadata(model, tmp_path):
    rgb, truth, _ = synthetic_scene(2)
    path = model.save(tmp_path / "m.joblib")
    loaded = load_model(path)
    assert loaded.feature_set == "composite" and loaded.info["chips"] == ["synthetic_0", "synthetic_1"]
    np.testing.assert_allclose(model.predict_proba_image(rgb), loaded.predict_proba_image(rgb))


def test_learned_data_term_with_graph_cut_generalises(model):
    rgb, truth, halo = synthetic_scene(3)
    pred = model_method(model, GraphCutParams(), refine=True)(rgb, None)
    assert scores(pred, truth)["iou"] > 0.6
    assert (pred & halo).sum() / halo.sum() < 0.1


def test_multiband_model_requires_bands():
    m = _train("multiband")
    rgb, truth, _ = synthetic_scene(4)
    p = m.predict_proba_image(rgb, synthetic_bands(rgb, truth))
    assert p[truth].mean() > p[~truth].mean() + 0.5
    with pytest.raises(ValueError):
        m.predict_proba_image(rgb, None)


@pytest.mark.skipif(not (importlib.util.find_spec("skl2onnx") and importlib.util.find_spec("onnxruntime")),
                    reason="ONNX extras not installed")
def test_onnx_export_matches_joblib(model, tmp_path):
    rgb, _, _ = synthetic_scene(5)
    onnx_model = load_model(model.export_onnx(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    np.testing.assert_allclose(model.predict_proba_image(rgb), onnx_model.predict_proba_image(rgb), atol=1e-4)


@pytest.mark.skipif(importlib.util.find_spec("tensorflow") is None, reason="TensorFlow not installed")
def test_unet_forward_and_tiling():
    from lava_pipeline.deep import KerasLavaModel, build_unet

    net = build_unet(3, base=8, depth=2)
    m = KerasLavaModel(lambda x: net(x, training=False).numpy(), "composite", patch=64, overlap=16)
    rgb, _, _ = synthetic_scene(6, H=100, W=130)
    p = m.predict_proba_image(rgb)
    assert p.shape == rgb.shape[:2] and np.isfinite(p).all()
