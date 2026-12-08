"""Pixel classifier trained on graph-cut pseudo-labels (Histogram Gradient Boosting).

Artifacts:
  * joblib  -> `LavaPixelModel.save/load` (reference backend, CPU, used by the tests)
  * ONNX    -> `LavaPixelModel.export_onnx` + `OnnxPixelModel` (ONNX Runtime: CPU, CUDA or TensorRT EPs)

The model replaces the GMM data term; the graph cut still provides spatial coherence:
D_p(lava) = -log P, D_p(background) = -log(1 - P).
"""
from __future__ import annotations

import hashlib
import platform
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from .features import FEATURE_SETS, extract_features
from .graphcut import GraphCutParams, find_rois


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def sample_pixels(rgb, mask, params: GraphCutParams, feature_set: str = "composite", bands=None,
                  n_fg: int = 40000, n_bg_roi: int = 60000, n_bg_global: int = 20000, seed: int = 0):
    """Balanced samples: lava, hard background inside ROIs and global background (sea, cloud, vegetation)."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    rois = find_rois(rgb, params, bands=bands)
    for sl in rois:
        F = extract_features(feature_set, rgb[sl], None if bands is None else {k: v[sl] for k, v in bands.items()})
        F = F.reshape(-1, F.shape[-1])
        m = mask[sl].ravel()
        fg_idx, bg_idx = np.flatnonzero(m), np.flatnonzero(~m)
        k = max(1, len(rois))
        X += [F[rng.choice(fg_idx, min(len(fg_idx), n_fg // k), replace=False)],
              F[rng.choice(bg_idx, min(len(bg_idx), n_bg_roi // k), replace=False)]]
        y += [np.ones(min(len(fg_idx), n_fg // k)), np.zeros(min(len(bg_idx), n_bg_roi // k))]
    step = max(1, int(np.sqrt(rgb.shape[0] * rgb.shape[1] / 2e6)))      # ~2 Mpx for the global pass
    sl = (slice(None, None, step), slice(None, None, step))
    F = extract_features(feature_set, rgb[sl], None if bands is None else {k: v[sl] for k, v in bands.items()})
    F = F.reshape(-1, F.shape[-1])
    bg_idx = np.flatnonzero(~mask[sl].ravel())
    X.append(F[rng.choice(bg_idx, min(len(bg_idx), n_bg_global), replace=False)])
    y.append(np.zeros(min(len(bg_idx), n_bg_global)))
    return np.concatenate(X).astype(np.float32), np.concatenate(y).astype(np.uint8)


@dataclass
class LavaPixelModel:
    params: GraphCutParams = field(default_factory=GraphCutParams)
    feature_set: str = "composite"
    clf: HistGradientBoostingClassifier | None = None
    info: dict = field(default_factory=dict)
    hyper: dict = field(default_factory=lambda: dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                                     l2_regularization=1.0))

    def fit(self, samples: list, seed: int = 0) -> "LavaPixelModel":
        """`samples`: list of (rgb_uint8, bands_or_None, mask_bool, chip_id)."""
        Xs, ys = [], []
        for i, (rgb, bands, mask, _) in enumerate(samples):
            X, y = sample_pixels(rgb, mask, self.params, self.feature_set, bands, seed=seed + i)
            Xs.append(X)
            ys.append(y)
        X, y = np.concatenate(Xs), np.concatenate(ys)
        if y.min() == y.max():
            raise ValueError("Training data contain only one class")
        w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
        self.clf = HistGradientBoostingClassifier(**self.hyper, early_stopping=True, validation_fraction=0.1,
                                                  random_state=seed)
        self.clf.fit(X, y, sample_weight=w)
        self.info = {"trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "chips": [s[3] for s in samples], "n_pixels": int(len(y)), "pos_fraction": float(y.mean()),
                     "n_iter": int(self.clf.n_iter_), "sklearn": sklearn.__version__, "python": platform.python_version(),
                     "seed": seed, "hyper": self.hyper}
        return self

    @property
    def feature_names(self) -> list[str]:
        return list(FEATURE_SETS[self.feature_set][0])

    def predict_proba_image(self, rgb: np.ndarray, bands: dict | None = None) -> np.ndarray:
        F = extract_features(self.feature_set, rgb, bands)
        p = self.clf.predict_proba(F.reshape(-1, F.shape[-1]))[:, 1]
        return p.reshape(rgb.shape[:2]).astype(np.float32)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"format": "lava_pipeline.hgb/1", "params": self.params, "feature_set": self.feature_set,
                     "feature_names": self.feature_names, "clf": self.clf, "info": self.info, "hyper": self.hyper},
                    path, compress=3)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "LavaPixelModel":
        d = joblib.load(path)
        return cls(params=d["params"], feature_set=d.get("feature_set", "composite"), clf=d["clf"],
                   info=d.get("info", {}), hyper=d.get("hyper", {}))

    def export_onnx(self, path: str | Path, opset: int = 17) -> Path:
        """Export to ONNX (input `features`: float32 [N, F]; outputs label and probabilities)."""
        from skl2onnx import to_onnx

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        x = np.zeros((1, len(self.feature_names)), np.float32)
        with _onnx_bool_attribute_fix():
            onx = to_onnx(self.clf, x, target_opset=opset, options={id(self.clf): {"zipmap": False}})
        meta = onx.metadata_props.add()
        meta.key, meta.value = "feature_set", self.feature_set
        path.write_bytes(onx.SerializeToString())
        return path


@contextmanager
def _onnx_bool_attribute_fix():
    """skl2onnx <=1.20 + scikit-learn >=1.9 pass numpy booleans in integer list attributes of
    TreeEnsembleClassifier; ONNX rejects them. Cast them to int only while exporting."""
    import skl2onnx.common._container as container

    original = container.make_node

    def make_node(*args, **kwargs):
        kwargs = {k: [int(x) if isinstance(x, (bool, np.bool_)) else x for x in v] if isinstance(v, list) else v
                  for k, v in kwargs.items()}
        return original(*args, **kwargs)

    container.make_node = make_node
    try:
        yield
    finally:
        container.make_node = original


class OnnxPixelModel:
    """Same interface as LavaPixelModel, backed by ONNX Runtime (providers: CPU, CUDA, TensorRT)."""

    def __init__(self, path: str | Path, feature_set: str | None = None, providers: list[str] | None = None):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=providers or ort.get_available_providers())
        meta = self.session.get_modelmeta().custom_metadata_map
        self.feature_set = feature_set or meta.get("feature_set", "composite")
        self.input = self.session.get_inputs()[0].name
        outs = [o.name for o in self.session.get_outputs()]
        self.prob_output = next((o for o in outs if "prob" in o), outs[-1])

    def predict_proba_image(self, rgb: np.ndarray, bands: dict | None = None) -> np.ndarray:
        F = extract_features(self.feature_set, rgb, bands)
        p = self.session.run([self.prob_output], {self.input: F.reshape(-1, F.shape[-1])})[0]
        return np.asarray(p)[:, 1].reshape(rgb.shape[:2]).astype(np.float32)


def load_model(path: str | Path, **kw):
    """Load any supported artifact by extension: .joblib, .onnx, .keras / SavedModel directory."""
    path = Path(path)
    if path.suffix == ".joblib":
        return LavaPixelModel.load(path)
    if path.suffix == ".onnx":
        return OnnxPixelModel(path, **kw)
    from .deep import KerasLavaModel

    return KerasLavaModel.load(path, **kw)


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
