"""Configuration-driven experiments and generated result artifacts.

    lava-pipeline experiment --config configs/experiment_cpu_benchmark.yaml
"""
from __future__ import annotations

import dataclasses
import csv
import importlib.util
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from . import __version__  # noqa: E402
from .dataset import (assign_splits, dataset_summary, import_quicklooks, list_chips, load_chip, load_events,  # noqa: E402
                      pseudo_label_dataset)
from .evaluate import (aggregate, evaluate, fmt_ci, graphcut_method, model_method, nhi_method, tabular,  # noqa: E402
                       tex_escape, threshold_method, write_tex)
from .features import pixel_features, to_float  # noqa: E402
from .graphcut import (GraphCutParams, contrast_weights, core_mask, find_rois, gmm_unaries, seeds,  # noqa: E402
                       solve_binary, unary_features)
from .model import LavaPixelModel, OnnxPixelModel  # noqa: E402
from .monitor import LavaMonitor, SceneMeta, overlay  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 8})


# ------------------------------------------------------------------------------------------ helpers
def environment_info() -> dict:
    info = {"lava_pipeline": __version__, "python": platform.python_version(),
            "os": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
            "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count()}
    try:
        info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        pass
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        info["gpu"] = gpu or "none"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        info["gpu"] = "none"
    for pkg in ("numpy", "cv2", "sklearn", "maxflow", "onnxruntime", "tensorflow"):
        if importlib.util.find_spec(pkg):
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "?")
    return info


def _sample(chip, use_bands: bool):
    # References are reserved for evaluation, even if a reference file exists for a training chip.
    return chip.composite, (chip.bands if use_bands else None), chip.pseudo_mask, chip.id


def _crop_to(mask_or_shape, pad: int = 40):
    m = mask_or_shape
    ys, xs = np.where(m)
    if len(ys) == 0:
        return slice(None), slice(None)
    return slice(max(0, ys.min() - pad), ys.max() + pad), slice(max(0, xs.min() - pad), xs.max() + pad)


def _tf_available() -> bool:
    return importlib.util.find_spec("tensorflow") is not None


def _time(fn, repeats: int = 3) -> float:
    fn()  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t0) / repeats


# ------------------------------------------------------------------------------------------ pipeline
class Experiment:
    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        self.cfg = yaml.safe_load(self.config_path.read_text())
        self.root = Path.cwd()
        self.data_dir = Path(self.cfg["data_dir"])
        self.output_dir = Path(self.cfg.get("output_dir", "outputs/experiment"))
        self.gen, self.figs = self.output_dir / "generated", self.output_dir / "figures"
        self.model_dir = Path(self.cfg.get("model_dir", f"models/{self.cfg['name']}"))
        self.params = GraphCutParams(**self.cfg.get("graphcut", {}))
        self.feature_set = self.cfg.get("feature_set", "composite")
        unet_in = self.cfg.get("unet", {}).get("input", "multiband")
        self.use_bands = self.feature_set == "multiband" or ("unet" in self.cfg.get("models", []) and unet_in == "multiband")
        self.results: dict = {"config": self.cfg, "environment": environment_info(),
                              "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    # ---- data
    def prepare_data(self) -> None:
        if self.cfg.get("quicklooks") and not list_chips(self.data_dir):
            import_quicklooks(self.cfg["quicklooks"], self.data_dir, base_dir=self.root)
        paths = list_chips(self.data_dir)
        if not paths:
            raise SystemExit(f"No chips found in {self.data_dir}. Run `lava-pipeline dataset fetch` first.")
        if self.cfg.get("split") in ("by_event", "by_system"):
            systems = None
            if self.cfg["split"] == "by_system":
                systems = {e["id"]: e.get("system", e["id"]) for e in load_events(self.cfg["events_file"])}
            self.results["split_counts"] = assign_splits(self.data_dir, self.cfg["test_events"],
                                                           self.cfg.get("val_events"), systems)
        ref = self.cfg.get("reference", "pseudo")
        self.ref_dir = Path(ref) if ref != "pseudo" and Path(ref).is_dir() else None
        excluded = set(self.cfg.get("exclude_chips", []))
        unknown = excluded - {p.name for p in paths}
        if unknown:
            raise ValueError(f"Configured excluded chips not found: {sorted(unknown)}")
        included = [p for p in paths if p.name not in excluded]
        # Check references before generating any pseudo-labels, especially on reserved test scenes.
        self.chips = [load_chip(p, False, self.ref_dir) for p in included]
        self.results["excluded_chips"] = sorted(excluded)
        if self.cfg.get("split") in ("by_event", "by_system"):
            self.results["split_counts"] = {s: sum(c.meta.get("split") == s for c in self.chips)
                                             for s in ("train", "val", "test")}
        if self.cfg.get("require_manual_references", False):
            if ref == "pseudo":
                raise ValueError("require_manual_references requires a reference mask directory")
            available_events = {c.event for c in self.chips}
            missing_events = (set(self.cfg.get("test_events", [])) | set(self.cfg.get("val_events", []))) - available_events
            if missing_events:
                raise ValueError(f"No chips found for configured holdout events: {sorted(missing_events)}")
            required = [c for c in self.chips if c.meta.get("split") in ("val", "test")]
            if not required:
                raise ValueError("No validation or test chips found for the configured event split")
            if not any(c.meta.get("split") == "test" for c in required) or (self.cfg.get("val_events") and
                    not any(c.meta.get("split") == "val" for c in required)):
                raise ValueError("Configured validation and test splits must contain chips")
            missing = [c.id for c in required if c.ref_mask is None]
            if missing:
                sample = ", ".join(missing[:5])
                raise ValueError(f"Missing manual reference masks for {len(missing)} validation/test chips "
                                 f"in {ref}: {sample}. Export and correct the masks before running the experiment.")
            if self.cfg.get("require_ignore_masks", False):
                missing_ignore = [c.id for c in required if c.ignore_mask is None]
                if missing_ignore:
                    raise ValueError(f"Missing reviewed ignore masks for {len(missing_ignore)} validation/test chips "
                                     f"in {ref}: {', '.join(missing_ignore[:5])}")
            review_manifest = self.cfg.get("review_manifest")
            if review_manifest:
                manifest_path = Path(review_manifest)
                if not manifest_path.exists():
                    raise ValueError(f"Missing annotation review manifest: {manifest_path}")
                with manifest_path.open(newline="") as handle:
                    reviews = {row["chip_id"]: row for row in csv.DictReader(handle)}
                unaccepted = [c.id for c in required if not (reviews.get(c.id, {}).get("annotation_status") == "accepted"
                              and reviews[c.id].get("annotator") and reviews[c.id].get("reviewed_at_utc"))]
                if unaccepted:
                    raise ValueError(f"Missing accepted annotation review records for {len(unaccepted)} "
                                     f"validation/test chips in {manifest_path}: {', '.join(unaccepted[:5])}")
            if not any(c.meta.get("split") == "train" for c in self.chips):
                raise ValueError("No training chips found for the configured event split")
        pseudo_label_dataset(self.data_dir, self.params)
        self.chips = [load_chip(p, self.use_bands, self.ref_dir) for p in included]

    def folds(self):
        if self.cfg.get("split", "leave_one_scene_out") == "leave_one_scene_out":
            for c in self.chips:
                yield c.id, [x for x in self.chips if x.id != c.id], [], [c]
        else:
            by = lambda s: [c for c in self.chips if c.meta.get("split") == s]
            yield self.cfg.get("split", "by_event"), by("train"), by("val"), by("test")

    # ---- models
    def train(self, fold: str, train, val) -> dict:
        models = {}
        tag = fold.replace("/", "_")
        if "hgb" in self.cfg.get("models", ["hgb"]):
            t0 = time.perf_counter()
            m = LavaPixelModel(self.params, self.feature_set).fit([_sample(c, self.use_bands) for c in train])
            m.info["train_time_s"] = time.perf_counter() - t0
            m.save(self.model_dir / f"{tag}_hgb.joblib")
            models["HGB"] = m
        if "unet" in self.cfg.get("models", []):
            if not _tf_available():
                print("  [warning] TensorFlow is not installed; skipping U-Net")
            else:
                from .deep import KerasLavaModel, train_unet

                u = self.cfg.get("unet", {})
                mode = u.get("input", "multiband")
                path = train_unet([_sample(c, mode == "multiband") for c in train],
                                  [_sample(c, mode == "multiband") for c in val], self.model_dir / f"{tag}_unet.keras",
                                  mode=mode, patch=u.get("patch", 256), batch_size=u.get("batch_size", 16),
                                  epochs=u.get("epochs", 40), steps_per_epoch=u.get("steps_per_epoch", 200),
                                  base_filters=u.get("base_filters", 32), learning_rate=u.get("learning_rate", 1e-3))
                models["U-Net"] = KerasLavaModel.load(path)
        return models

    def methods(self, models: dict) -> dict:
        m = {"Threshold (SWIR composite)": threshold_method}
        if self.use_bands:
            m["NHI hot-pixel test"] = nhi_method(self.params)
        m["Graph cut (GMM)"] = graphcut_method(self.params)
        for name, model in models.items():
            m[name] = model_method(model, self.params, refine=False)
            m[f"{name} + graph cut"] = model_method(model, self.params, refine=True)
        return m

    def ablation_variants(self) -> dict[str, GraphCutParams]:
        P = self.params
        rep = dataclasses.replace
        v = {"Full model": P,
             "w/o texture term and halo seeds": rep(P, w_tex=0.0, use_halo_seeds=False),
             "w/o halo seeds": rep(P, use_halo_seeds=False),
             "w/o rim seeds": rep(P, use_rim_seeds=False),
             "w/o proximity prior": rep(P, w_prox=0.0),
             "w/o GMM re-estimation (1 iteration)": rep(P, iterations=1),
             "w/o smoothness ($\\lambda=0$)": rep(P, lam=0.0)}
        if self.use_bands:
            v["w/o NHI seeds"] = rep(P, use_nhi_seeds=False)
        return v

    # ---- run
    def run(self) -> dict:
        self.prepare_data()
        records, ablation, sweep, models_first, test_first = [], [], [], None, []
        for fold, train, val, test in self.folds():
            print(f"[fold {fold}] train={len(train)} val={len(val)} test={len(test)}")
            models = self.train(fold, train, val)
            records += [{**r, "fold": fold} for r in evaluate(self.methods(models), test)]
            if self.cfg.get("ablations", True):
                ablation += [{**r, "fold": fold} for r in
                             evaluate({k: graphcut_method(p) for k, p in self.ablation_variants().items()}, test)]
            for lam in self.cfg.get("lambda_sweep", []):
                for r in evaluate({f"{lam}": graphcut_method(dataclasses.replace(self.params, lam=float(lam)))}, test):
                    sweep.append({**r, "lam": float(lam)})
            if models_first is None:
                models_first, test_first = models, test
        self.results.update(records=records, ablation=ablation, lambda_sweep=sweep)
        self.results["summary"] = aggregate(records)
        self.results["ablation_summary"] = aggregate(ablation)
        self.results["runtime"] = self.runtime(models_first or {}, test_first)
        self.results["timeseries"] = self.timeseries()
        self.write_outputs()
        return self.results

    def runtime(self, models: dict, test: list) -> list[dict]:
        chips = [c for c in test if c.meta.get("role", "eruption") == "eruption"] or test
        if not chips:
            return []
        chip = max(chips, key=lambda c: c.composite.size)
        rois = find_rois(chip.composite, self.params, bands=chip.bands)
        mpx = sum((s[0].stop - s[0].start) * (s[1].stop - s[1].start) for s in rois) / 1e6 or 1e-9
        backends = {}
        if "HGB" in models:
            if "joblib" in self.cfg.get("runtime_backends", ["joblib"]):
                backends["scikit-learn (joblib)"] = ("CPU", models["HGB"])
            if "onnx" in self.cfg.get("runtime_backends", []) and importlib.util.find_spec("skl2onnx"):
                path = models["HGB"].export_onnx(self.model_dir / "hgb.onnx")
                backends["ONNX Runtime"] = ("CPU", OnnxPixelModel(path, providers=["CPUExecutionProvider"]))
        if "U-Net" in models:
            backends["Keras (TensorFlow)"] = ("GPU" if "none" not in self.results["environment"]["gpu"] else "CPU",
                                              models["U-Net"])
        trt = self.cfg.get("tftrt_model")
        if trt and Path(trt).exists() and _tf_available():
            from .deep import KerasLavaModel

            backends["TF-TRT (TensorRT)"] = ("GPU", KerasLavaModel.load(trt))
        rows = [{"backend": "Graph cut only (GMM)", "device": "CPU", "model_ms_per_mpx": float("nan"),
                 "total_ms_per_mpx": 1000 * _time(lambda: graphcut_method(self.params)(chip.composite, chip.bands)) / mpx}]
        for name, (dev, model) in backends.items():
            def infer():
                for sl in rois:
                    b = None if chip.bands is None else {k: v[sl] for k, v in chip.bands.items()}
                    model.predict_proba_image(chip.composite[sl], b)
            t_model = _time(infer)
            t_total = _time(lambda: model_method(model, self.params, refine=True)(chip.composite, chip.bands))
            rows.append({"backend": name, "device": dev, "model_ms_per_mpx": 1000 * t_model / mpx,
                         "total_ms_per_mpx": 1000 * t_total / mpx})
        return rows

    def timeseries(self) -> list[dict]:
        ev = self.cfg.get("timeseries_event") or (self.chips[0].event if self.chips else None)
        chips = sorted([c for c in self.chips if c.event == ev and c.meta.get("role", "eruption") == "eruption"],
                       key=lambda c: str(c.meta.get("date")))
        if not chips:
            return []
        mon = LavaMonitor(self.params)
        if any(c.gsd_m is None for c in chips):  # quicklooks: scale from the clearest scene
            from .graphcut import segment_scene
            from .metrics import CLOUD

            cloud = [float((segment_scene(c.composite) == CLOUD).mean()) for c in chips]
            mon.set_reference(chips[int(np.argmin(cloud))].composite)
        rows = []
        for c in chips:
            date = datetime.fromisoformat(str(c.meta["date"]).replace("Z", "+00:00"))
            r = mon.process(c.composite, SceneMeta(c.id, date, c.meta.get("sensor_label", ""), c.gsd_m), bands=c.bands)
            rows.append({"chip": c.id, "date": date.date().isoformat(), "sensor": c.meta.get("sensor_label", ""),
                         **{k: v for k, v in r.metrics.items() if not isinstance(v, (list, dict))},
                         "change": r.change, "risk": r.risk})
        return rows

    # ---- outputs
    def write_outputs(self) -> None:
        R, gen = self.results, self.gen
        ref_kind = "manual reference masks" if any(r["reference"] == "manual" for r in R["records"]) else \
            "graph-cut pseudo-labels (weak evaluation)"
        write_tex(gen / "exp_meta.tex", "\n".join([
            rf"\def\ExpName{{{tex_escape(self.cfg['name'])}}}", rf"\def\ExpReference{{{ref_kind}}}",
            rf"\def\ExpDate{{{R['started_utc'][:10]}}}", rf"\def\ExpChips{{{len(self.chips)}}}",
            rf"\def\ExpSplit{{{tex_escape(self.cfg.get('split', 'leave_one_scene_out'))}}}"]) + "\n")
        # dataset
        rows = [[tex_escape(d["event"]), tex_escape(d["sensor"]), d["role"], d["split"], d["scenes"], f"{d['lava_px']:,}"]
                for d in dataset_summary(self.data_dir)]
        write_tex(gen / "tab_dataset.tex", tabular(["Event", "Sensor", "Role", "Split", "Scenes", "Pseudo-lava px"], rows))
        # main results
        rows = [[tex_escape(k), fmt_ci(a["iou"]), fmt_ci(a["f1"]), fmt_ci(a["precision"]), fmt_ci(a["recall"]),
                 "--" if np.isnan(a["false_alarm_rate"]) else f"{a['false_alarm_rate']:.2f}", f"{a['ms_per_mpx']:.0f}"]
                for k, a in R["summary"].items()]
        write_tex(gen / "tab_main_results.tex",
                  tabular(["Method", "IoU", "F1", "Precision", "Recall", "False-alarm", "ms/Mpx"], rows, "lcccccc"))
        # per event
        evs = sorted({r["event"] for r in R["records"] if r["role"] == "eruption"})
        meths = [m for m in R["summary"] if m in ("Graph cut (GMM)", "HGB + graph cut", "U-Net + graph cut")]
        rows = []
        for ev in evs:
            row = [tex_escape(ev)]
            for m in meths:
                v = [r["iou"] for r in R["records"] if r["event"] == ev and r["method"] == m]
                row.append(f"{np.mean(v):.3f}" if v else "--")
            rows.append(row)
        write_tex(gen / "tab_per_event.tex", tabular(["Test event"] + [tex_escape(m) for m in meths], rows))
        # ablation
        base = R["ablation_summary"].get("Full model", {}).get("iou", (np.nan,))[0]
        rows = [[k, fmt_ci(a["iou"]), fmt_ci(a["f1"]), f"{a['iou'][0] - base:+.3f}"] for k, a in R["ablation_summary"].items()]
        write_tex(gen / "tab_ablation.tex", tabular(["Variant", "IoU", "F1", r"$\Delta$IoU"], rows, "lccc"))
        # runtime
        rows = [[tex_escape(r["backend"]), r["device"],
                 "--" if np.isnan(r["model_ms_per_mpx"]) else f"{r['model_ms_per_mpx']:.1f}", f"{r['total_ms_per_mpx']:.1f}"]
                for r in R["runtime"]]
        write_tex(gen / "tab_runtime.tex", tabular(["Backend", "Device", "Data term (ms/Mpx)", "Total (ms/Mpx)"], rows, "llcc"))
        # time series
        rows = []
        for t in R["timeseries"]:
            ch = t.get("change") or {}
            mar = "yes" if t.get("ocean_entry") else ("--" if "front_to_sea_m" not in t else f"{t['front_to_sea_m'] / 1000:.2f} km")
            adv = ch.get("front_advance_m_day")
            rows.append([t["date"], tex_escape(t["sensor"]), f"{t['gsd_m']:.1f}", f"{t['area_km2']:.2f}",
                         f"{t.get('core_area_km2', 0):.2f}", f"{t.get('length_km', 0):.2f}", mar,
                         "--" if adv is None else f"{adv:.0f}", f"{100 * t['cloud_fraction_island']:.0f}"])
        write_tex(gen / "tab_timeseries.tex", tabular(["Date", "Sensor", "GSD (m)", "Area (km$^2$)", "Core (km$^2$)",
                                                       "Length (km)", "Front--sea", "Advance (m/d)", "Cloud (\\%)"], rows,
                                                      "llccccccc"))
        # environment
        env = R["environment"]
        write_tex(gen / "tab_environment.tex", tabular(["Item", "Value"], [[tex_escape(k), tex_escape(v)] for k, v in env.items()], "ll"))
        self.figures()
        Path(gen / "results.json").write_text(json.dumps(R, indent=2, default=str))
        print(f"Tables in {gen}/, figures in {self.figs}/")

    def figures(self) -> None:
        self.figs.mkdir(parents=True, exist_ok=True)
        R = self.results
        # dataset overview
        chips = self.chips[:12]
        n = len(chips)
        cols = min(4, n)
        fig, axs = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(3.2 * cols, 3.0 * np.ceil(n / cols)), squeeze=False)
        for a in axs.ravel():
            a.axis("off")
        for a, c in zip(axs.ravel(), chips):
            sc = 600 / max(c.composite.shape[:2])
            ov = overlay(c.composite, c.label if c.label is not None else np.zeros(c.composite.shape[:2], bool), None,
                         max(2, int(2 / sc)))
            a.imshow(cv2.resize(ov, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA))
            a.set_title(f"{c.event}\n{str(c.meta.get('date'))[:10]} · {c.meta.get('sensor', '')}", fontsize=7)
        fig.savefig(self.figs / "fig_dataset_overview.png")
        plt.close(fig)
        # graph-cut stages on the first eruption chip
        erupt = [c for c in self.chips if c.meta.get("role", "eruption") == "eruption" and c.label is not None and c.label.any()]
        if erupt:
            c = erupt[-1]
            rois = find_rois(c.composite, self.params, bands=c.bands)
            sl = max(rois, key=lambda s: (s[0].stop - s[0].start) * (s[1].stop - s[1].start)) if rois else _crop_to(c.label)
            crop = c.composite[sl]
            b = None if c.bands is None else {k: v[sl] for k, v in c.bands.items()}
            rgb = to_float(crop)
            fg, bg, aux = seeds(rgb, self.params, b)
            feat = unary_features(rgb, aux, self.params)
            d_fg, d_bg = gmm_unaries(feat, fg, bg, self.params)
            pw = contrast_weights(pixel_features(rgb), self.params.lam)
            mask = solve_binary(d_fg, d_bg, pw, fg, bg)
            sv = np.zeros_like(crop)
            sv[bg], sv[aux["halo"]], sv[fg] = (0, 150, 0), (60, 90, 255), (255, 0, 0)
            panels = [(crop, "SWIR composite"), (sv, "Seeds: lava / background / halo"),
                      (np.clip(d_bg - d_fg, -30, 30), r"$D_p(\mathrm{bg}) - D_p(\mathrm{lava})$"),
                      (np.minimum(pw[0][1], pw[1][1]), r"Contrast weight $w_{pq}$"),
                      (overlay(crop, mask, core_mask(crop, self.params), 1), "Minimum cut")]
            fig, axs = plt.subplots(1, 5, figsize=(16, 3))
            for a, (im, t), cm in zip(axs, panels, [None, None, "RdBu_r", "gray", None]):
                a.imshow(im, cmap=cm)
                a.set_title(t)
                a.axis("off")
            fig.savefig(self.figs / "fig_graph_stages.png")
            plt.close(fig)
        # qualitative comparison on test chips
        test_ids = list(dict.fromkeys(r["chip"] for r in R["records"] if r["role"] == "eruption"))[:3]
        meths = [m for m in R["summary"] if m in ("Threshold (SWIR composite)", "NHI hot-pixel test", "Graph cut (GMM)",
                                                   "HGB + graph cut", "U-Net + graph cut")]
        if test_ids and meths:
            from .model import load_model

            loso = self.cfg.get("split", "leave_one_scene_out") == "leave_one_scene_out"
            fig, axs = plt.subplots(len(test_ids), len(meths) + 2, figsize=(2.8 * (len(meths) + 2), 2.4 * len(test_ids)),
                                    squeeze=False)
            for i, cid in enumerate(test_ids):
                c = next(x for x in self.chips if x.id == cid)
                sl = _crop_to(c.label if c.label is not None and c.label.any() else core_mask(c.composite, self.params), 60)
                fns = {"Threshold (SWIR composite)": threshold_method, "NHI hot-pixel test": nhi_method(self.params),
                       "Graph cut (GMM)": graphcut_method(self.params)}
                tag = cid if loso else self.cfg.get("split", "by_event")  # model of the held-out fold
                for name, suffix in (("HGB", "hgb.joblib"), ("U-Net", "unet.keras")):
                    path = self.model_dir / f"{tag}_{suffix}"
                    if f"{name} + graph cut" in meths and path.exists():
                        fns[f"{name} + graph cut"] = model_method(load_model(path), self.params, refine=True)
                axs[i, 0].imshow(c.composite[sl])
                axs[i, 1].imshow(overlay(c.composite[sl], c.label[sl], None, 1) if c.label is not None else c.composite[sl])
                axs[i, 0].set_title(f"{c.event} {str(c.meta.get('date'))[:10]}")
                axs[i, 1].set_title("Reference" if c.ref_mask is not None else "Pseudo-label")
                for j, m in enumerate(meths):
                    pred = fns[m](c.composite, c.bands) if m in fns else None
                    axs[i, j + 2].imshow(overlay(c.composite[sl], pred[sl], None, 1) if pred is not None else c.composite[sl])
                    axs[i, j + 2].set_title(m)
            for a in axs.ravel():
                a.axis("off")
            fig.savefig(self.figs / "fig_qualitative.png")
            plt.close(fig)
        # lambda sweep
        if R["lambda_sweep"]:
            lams = sorted({r["lam"] for r in R["lambda_sweep"]})
            fig, ax = plt.subplots(figsize=(3.4, 2.4))
            ax.semilogx(lams, [np.mean([r["iou"] for r in R["lambda_sweep"] if r["lam"] == l and r["role"] == "eruption"])
                               for l in lams], "o-")
            ax.set_xlabel(r"$\lambda$")
            ax.set_ylabel("mean IoU")
            ax.grid(alpha=0.3)
            fig.savefig(self.figs / "fig_lambda.png")
            plt.close(fig)
        # time series
        ts = R["timeseries"]
        if len(ts) > 1:
            d = [datetime.fromisoformat(t["date"]) for t in ts]
            fig, ax = plt.subplots(figsize=(3.4, 2.4))
            ax.plot(d, [t["area_km2"] for t in ts], "o-", c="tab:red", label="active area (km$^2$)")
            ax.plot(d, [t.get("length_km", 0) for t in ts], "^-", c="tab:blue", label="length (km)")
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
            fig.autofmt_xdate()
            fig.savefig(self.figs / "fig_timeseries.png")
            plt.close(fig)


def run_experiment(config_path: str | Path) -> dict:
    return Experiment(config_path).run()
