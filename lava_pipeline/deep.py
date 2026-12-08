"""U-Net (TensorFlow/Keras) trained on graph-cut pseudo-labels, with GPU deployment exports.

Export chain:
    .keras  --export_savedmodel-->  SavedModel  --convert_tftrt-->  TF-TRT SavedModel (NVIDIA TensorRT FP32/FP16/INT8)
                                                 --export_onnx---->  ONNX (tf2onnx) -> ONNX Runtime / trtexec

TensorFlow is imported lazily: the rest of the package works without it.
Requires Python 3.10-3.12 and `pip install -e ".[tf]"` (TF-TRT additionally needs Linux + NVIDIA TensorRT).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .sensors import COMMON_BANDS


def input_tensor(rgb: np.ndarray, bands: dict | None, mode: str) -> np.ndarray:
    """Network input: 'composite' (3 ch, 0-1) or 'multiband' (6 reflectance bands, clipped to [0, 1.5])."""
    if mode == "composite":
        return rgb.astype(np.float32) / 255.0
    if bands is None:
        raise ValueError("U-Net 'multiband' requiere reflectancias")
    return np.dstack([np.clip(bands[b], 0, 1.5) for b in COMMON_BANDS]).astype(np.float32)


def _channels(mode: str) -> int:
    return 3 if mode == "composite" else len(COMMON_BANDS)


def _tf():
    import tensorflow as tf
    import keras

    return tf, keras


def dice_bce(y_true, y_pred):
    """Binary cross-entropy + soft Dice (robust to the strong lava/background imbalance)."""
    tf, keras = _tf()
    y_true = tf.cast(y_true, y_pred.dtype)
    bce = keras.losses.binary_crossentropy(y_true, y_pred)
    inter = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    union = tf.reduce_sum(y_true + y_pred, axis=[1, 2, 3])
    dice = 1.0 - (2.0 * inter + 1.0) / (union + 1.0)
    return tf.reduce_mean(bce, axis=[1, 2]) + dice


def build_unet(in_ch: int, base: int = 32, depth: int = 4, dropout: float = 0.1):
    _, keras = _tf()
    L = keras.layers

    def block(x, f):
        for _ in range(2):
            x = L.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = L.BatchNormalization()(x)
            x = L.Activation("relu")(x)
        return x

    inp = keras.Input((None, None, in_ch), name="image")
    skips, x = [], inp
    for d in range(depth):
        x = block(x, base * 2 ** d)
        skips.append(x)
        x = L.MaxPooling2D()(x)
    x = L.Dropout(dropout)(block(x, base * 2 ** depth))
    for d in reversed(range(depth)):
        x = L.Conv2DTranspose(base * 2 ** d, 2, strides=2, padding="same")(x)
        x = block(L.Concatenate()([x, skips[d]]), base * 2 ** d)
    out = L.Conv2D(1, 1, activation="sigmoid", name="lava_prob")(x)
    return keras.Model(inp, out, name="lava_unet")


def _pad_to(a: np.ndarray, size: int) -> np.ndarray:
    ph, pw = max(0, size - a.shape[0]), max(0, size - a.shape[1])
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw)) + ((0, 0),) * (a.ndim - 2), mode="edge")
    return a


def _starts(n: int, P: int, step: int) -> list[int]:
    s = list(range(0, n - P + 1, step))
    return s if s[-1] == n - P else s + [n - P]


def patch_generator(samples: list, mode: str, size: int = 256, pos_fraction: float = 0.5, seed: int = 0):
    """Infinite random patches; `pos_fraction` of them centred on lava pixels (class balancing)."""
    rng = np.random.default_rng(seed)
    data = [(_pad_to(input_tensor(rgb, b, mode), size), _pad_to(m.astype(np.float32)[..., None], size))
            for rgb, b, m, _ in samples]
    pos = [np.argwhere(m[..., 0] > 0) for _, m in data]
    while True:
        i = rng.integers(len(data))
        x, m = data[i]
        H, W = m.shape[:2]
        if len(pos[i]) and rng.random() < pos_fraction:
            cy, cx = pos[i][rng.integers(len(pos[i]))]
            y0, x0 = np.clip(cy - size // 2, 0, H - size), np.clip(cx - size // 2, 0, W - size)
        else:
            y0, x0 = rng.integers(0, H - size + 1), rng.integers(0, W - size + 1)
        xp, mp = x[y0:y0 + size, x0:x0 + size], m[y0:y0 + size, x0:x0 + size]
        if rng.random() < 0.5:
            xp, mp = xp[:, ::-1], mp[:, ::-1]
        k = rng.integers(4)
        yield np.rot90(xp, k).copy(), np.rot90(mp, k).copy()


def train_unet(train_samples: list, val_samples: list, out_path: str | Path, mode: str = "multiband",
               patch: int = 256, batch_size: int = 16, epochs: int = 40, steps_per_epoch: int = 200,
               base_filters: int = 32, learning_rate: float = 1e-3, seed: int = 0) -> Path:
    tf, keras = _tf()
    keras.utils.set_random_seed(seed)
    C = _channels(mode)
    sig = (tf.TensorSpec((patch, patch, C), tf.float32), tf.TensorSpec((patch, patch, 1), tf.float32))

    def ds(samples, s):
        return (tf.data.Dataset.from_generator(lambda: patch_generator(samples, mode, patch, seed=s), output_signature=sig)
                .batch(batch_size).prefetch(tf.data.AUTOTUNE))

    model = build_unet(C, base_filters)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss=dice_bce,
                  metrics=[keras.metrics.BinaryIoU(target_class_ids=[1], threshold=0.5, name="iou")])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    monitor = "val_iou" if val_samples else "iou"
    cbs = [keras.callbacks.EarlyStopping(monitor=monitor, mode="max", patience=8, restore_best_weights=True),
           keras.callbacks.ModelCheckpoint(str(out_path), monitor=monitor, mode="max", save_best_only=True),
           keras.callbacks.ReduceLROnPlateau(monitor=monitor, mode="max", factor=0.5, patience=4)]
    hist = model.fit(ds(train_samples, seed), epochs=epochs, steps_per_epoch=steps_per_epoch,
                     validation_data=ds(val_samples, seed + 1) if val_samples else None,
                     validation_steps=max(1, steps_per_epoch // 5) if val_samples else None, callbacks=cbs, verbose=2)
    model.save(out_path)
    out_path.with_suffix(".json").write_text(json.dumps({
        "mode": mode, "patch": patch, "batch_size": batch_size, "epochs_run": len(hist.history["loss"]),
        "base_filters": base_filters, "learning_rate": learning_rate, "seed": seed, "tensorflow": tf.__version__,
        "train_chips": [s[3] for s in train_samples], "val_chips": [s[3] for s in val_samples],
        "history": {k: [float(v) for v in vals] for k, vals in hist.history.items()}}, indent=2))
    return out_path


class KerasLavaModel:
    """Tiled inference with overlap for a .keras model or a (TF-TRT) SavedModel directory."""

    def __init__(self, fn, mode: str, patch: int = 256, overlap: int = 64):
        self.fn, self.mode, self.patch, self.overlap = fn, mode, patch, overlap

    @classmethod
    def load(cls, path: str | Path, mode: str | None = None, patch: int = 256):
        tf, keras = _tf()
        path = Path(path)
        cfg = path.with_suffix(".json") if path.suffix == ".keras" else path / "lava_config.json"
        mode = mode or (json.loads(cfg.read_text())["mode"] if cfg.exists() else "multiband")
        if path.suffix == ".keras":
            model = keras.models.load_model(path, custom_objects={"dice_bce": dice_bce})
            return cls(lambda x: model(x, training=False).numpy(), mode, patch)
        sig = tf.saved_model.load(str(path)).signatures["serving_default"]
        name = list(sig.structured_input_signature[1].keys())[0]
        return cls(lambda x: list(sig(**{name: tf.constant(x)}).values())[0].numpy(), mode, patch)

    def predict_proba_image(self, rgb: np.ndarray, bands: dict | None = None) -> np.ndarray:
        x = input_tensor(rgb, bands, self.mode)
        H, W = x.shape[:2]
        P, step = self.patch, self.patch - self.overlap
        xp = _pad_to(x, P)
        Hp, Wp = xp.shape[:2]
        acc, cnt = np.zeros((Hp, Wp), np.float32), np.zeros((Hp, Wp), np.float32)
        for y0 in _starts(Hp, P, step):
            for x0 in _starts(Wp, P, step):
                acc[y0:y0 + P, x0:x0 + P] += self.fn(xp[None, y0:y0 + P, x0:x0 + P])[0, ..., 0]
                cnt[y0:y0 + P, x0:x0 + P] += 1
        return (acc / np.maximum(cnt, 1))[:H, :W]


def export_savedmodel(keras_path: str | Path, out_dir: str | Path, patch: int = 256) -> Path:
    """SavedModel with a fixed tile shape [1, patch, patch, C] (what the tiled inference uses)."""
    tf, keras = _tf()
    keras_path, out_dir = Path(keras_path), Path(out_dir)
    model = keras.models.load_model(keras_path, custom_objects={"dice_bce": dice_bce})
    cfg = json.loads(keras_path.with_suffix(".json").read_text()) if keras_path.with_suffix(".json").exists() else {}
    C = model.input_shape[-1]

    @tf.function(input_signature=[tf.TensorSpec([1, patch, patch, C], tf.float32, name="image")])
    def serve(image):
        return {"lava_prob": model(image, training=False)}

    tf.saved_model.save(model, str(out_dir), signatures={"serving_default": serve})
    (out_dir / "lava_config.json").write_text(json.dumps({"mode": cfg.get("mode", "multiband"), "patch": patch}))
    return out_dir


def convert_tftrt(saved_dir: str | Path, out_dir: str | Path, precision: str = "FP16", patch: int = 256) -> Path:
    """TF-TRT conversion (NVIDIA GPU + TensorRT). Builds the engine for the tile shape used at inference."""
    tf, _ = _tf()
    from tensorflow.python.compiler.tensorrt import trt_convert as trt

    saved_dir, out_dir = Path(saved_dir), Path(out_dir)
    cfg = json.loads((saved_dir / "lava_config.json").read_text())
    C = _channels(cfg["mode"])
    conv = trt.TrtGraphConverterV2(input_saved_model_dir=str(saved_dir),
                                   precision_mode=getattr(trt.TrtPrecisionMode, precision.upper()))
    conv.convert()
    conv.build(input_fn=lambda: [np.zeros((1, patch, patch, C), np.float32)])
    conv.save(str(out_dir))
    (out_dir / "lava_config.json").write_text(json.dumps({**cfg, "precision": precision}))
    return out_dir


def export_onnx(saved_dir: str | Path, out_path: str | Path, opset: int = 17) -> Path:
    """SavedModel -> ONNX via tf2onnx (then ONNX Runtime or `trtexec --onnx=... --fp16`)."""
    subprocess.check_call([sys.executable, "-m", "tf2onnx.convert", "--saved-model", str(saved_dir),
                           "--output", str(out_path), "--opset", str(opset)])
    return Path(out_path)
