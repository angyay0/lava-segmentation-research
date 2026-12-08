"""Command line interface (`lava-pipeline ...` or `python -m lava_pipeline ...`).

Dataset
  lava-pipeline dataset fetch --events configs/events.yaml --out data/multievent [--only la_palma_2021] [--max-scenes 8]
  lava-pipeline dataset quicklooks --config configs/experiment_minimal.yaml
  lava-pipeline dataset label --data data/multievent
  lava-pipeline dataset split --data data/multievent --test la_palma_2021 mauna_loa_2022 --val fagradalsfjall_2021
  lava-pipeline dataset annotate --data data/multievent --out annotations/todo
  lava-pipeline dataset summary --data data/multievent
Training / export
  lava-pipeline train hgb  --data data/multievent --split train --feature-set multiband --out models/lava_hgb.joblib
  lava-pipeline train unet --data data/multievent --input multiband --out models/lava_unet.keras --epochs 40
  lava-pipeline export onnx       --model models/lava_hgb.joblib --out models/lava_hgb.onnx
  lava-pipeline export savedmodel --model models/lava_unet.keras --out models/lava_unet_savedmodel
  lava-pipeline export tftrt      --model models/lava_unet_savedmodel --out models/lava_unet_tftrt --precision FP16
  lava-pipeline export unet-onnx  --model models/lava_unet_savedmodel --out models/lava_unet.onnx
Experiments / operation
  lava-pipeline experiment --config configs/experiment_minimal.yaml
  lava-pipeline segment img1.jpg img2.jpg --model models/lava_hgb.joblib --out outputs
  lava-pipeline watch incoming/ --model models/lava_hgb.joblib --out outputs/watch
  lava-pipeline stac --start 2021-09-19 --end 2021-10-05 --out outputs/stac
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import yaml

from .graphcut import GraphCutParams


def _print(res) -> None:
    m, r = res.metrics, res.risk
    sea = "ocean entry" if m.get("ocean_entry") else f"front {m.get('front_to_sea_m', float('nan')):.0f} m from sea"
    print(f"[{res.meta.name}] area={m['area_km2']:.3f} km² length={m.get('length_km', 0):.2f} km {sea} "
          f"risk={r['level']} ({r['score']}) t={sum(res.timings.values()):.1f}s")
    if r["level"] in ("HIGH", "VERY HIGH"):
        print("  ALERT:", "; ".join(r["reasons"]))


def _monitor(args):
    from .model import load_model
    from .monitor import LavaMonitor, load_rgb

    model = load_model(args.model) if getattr(args, "model", None) else None
    mon = LavaMonitor(GraphCutParams(lam=args.lam), model=model, out_dir=args.out)
    if getattr(args, "reference", None):
        print(f"Scale reference: {args.reference} -> GSD {mon.set_reference(load_rgb(args.reference), args.reference_gsd):.2f} m")
    return mon


def _samples(data: str, split: str | None, use_bands: bool, max_chips: int | None):
    from .dataset import list_chips, load_chip

    chips = [load_chip(p, use_bands) for p in list_chips(data, split=split)]
    chips = [c for c in chips if c.label is not None][: max_chips or None]
    if not chips:
        raise SystemExit("No labeled chips found (run `dataset label`)")
    return [(c.composite, c.bands if use_bands else None, c.label, c.id) for c in chips]


# ------------------------------------------------------------------------------------------- dataset
def cmd_dataset(args):
    from . import dataset as ds

    if args.action == "fetch":
        ds.fetch_dataset(ds.load_events(args.events), args.out, args.sensors, args.max_cloud, args.max_scenes, args.only)
    elif args.action == "quicklooks":
        cfg = yaml.safe_load(Path(args.config).read_text())
        print(ds.import_quicklooks(cfg["quicklooks"], args.out or cfg["data_dir"]))
    elif args.action == "label":
        ds.pseudo_label_dataset(args.data, GraphCutParams(lam=args.lam), overwrite=args.overwrite)
    elif args.action == "split":
        systems = ({e["id"]: e.get("system", e["id"]) for e in ds.load_events(args.events)}
                   if args.by_system else None)
        print(ds.assign_splits(args.data, args.test, args.val, systems))
    elif args.action == "annotate":
        print(f"{ds.export_for_annotation(args.data, args.out)} chips exported to {args.out}")
    elif args.action == "summary":
        for row in ds.dataset_summary(args.data):
            print(row)


# ------------------------------------------------------------------------------------------- training
def cmd_train(args):
    if args.kind == "hgb":
        from .model import LavaPixelModel

        samples = _samples(args.data, args.split, args.feature_set == "multiband", args.max_chips)
        model = LavaPixelModel(GraphCutParams(lam=args.lam), args.feature_set).fit(samples, seed=args.seed)
        print(f"Model saved to {model.save(args.out)}  ({model.info['n_pixels']:,} pixels, {len(samples)} chips)")
    else:
        from .deep import train_unet

        mb = args.input == "multiband"
        train = _samples(args.data, args.split, mb, args.max_chips)
        val = _samples(args.data, "val", mb, args.max_chips) if args.split == "train" and args.use_val else []
        print("Model saved to", train_unet(train, val, args.out, mode=args.input, patch=args.patch,
                                               batch_size=args.batch_size, epochs=args.epochs,
                                               steps_per_epoch=args.steps, base_filters=args.base_filters,
                                               learning_rate=args.lr, seed=args.seed))


def cmd_export(args):
    if args.fmt == "onnx":
        from .model import LavaPixelModel

        print(LavaPixelModel.load(args.model).export_onnx(args.out))
    else:
        from . import deep

        fn = {"savedmodel": lambda: deep.export_savedmodel(args.model, args.out, args.patch),
              "tftrt": lambda: deep.convert_tftrt(args.model, args.out, args.precision, args.patch),
              "unet-onnx": lambda: deep.export_onnx(args.model, args.out)}[args.fmt]
        print(fn())


def cmd_experiment(args):
    from .experiments import run_experiment

    res = run_experiment(args.config)
    for k, a in res["summary"].items():
        print(f"{k:32s} IoU={a['iou'][0]:.3f}  F1={a['f1'][0]:.3f}  ms/Mpx={a['ms_per_mpx']:.0f}")


# ------------------------------------------------------------------------------------------- operation
def cmd_segment(args):
    from .monitor import SceneMeta

    mon = _monitor(args)
    for i, p in enumerate(args.images):
        acq = datetime.fromisoformat(args.dates[i]) if args.dates else None
        _print(mon.process_path(p, SceneMeta(Path(p).stem, acq, gsd_m=args.gsd)))


def cmd_watch(args):
    from .sources import FolderWatcher

    mon = _monitor(args)
    print(f"Watching {args.folder} every {args.poll}s (Ctrl+C to stop)")
    FolderWatcher(args.folder, args.poll).run(lambda p: _print(mon.process_path(p)), max_iter=args.max_iter)


def cmd_stac(args):
    from .monitor import SceneMeta
    from .sources import stream_scenes

    mon = _monitor(args)
    for rgb, bands, meta in stream_scenes(args.start, args.end, tuple(args.bbox), args.sensor, args.max_cloud, args.limit):
        res = mon.process(rgb, SceneMeta(meta["id"], meta["acquired"], meta["sensor"], meta["gsd_m"]), bands=bands)
        if (meta.get("cloud_cover") or 0) > 60:
            res.risk["reasons"].append("very cloudy scene: results may be unreliable")
        _print(res)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "series.json").write_text(json.dumps([r.to_dict() for r in mon.history], indent=2,
                                                               ensure_ascii=False, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lava-pipeline", description="Physics-guided graph cuts for active lava segmentation",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("dataset", help="build and label the dataset")
    p.add_argument("action", choices=["fetch", "quicklooks", "label", "split", "annotate", "summary"])
    p.add_argument("--events", default="configs/events.yaml")
    p.add_argument("--config", default="configs/experiment_minimal.yaml")
    p.add_argument("--out")
    p.add_argument("--data")
    p.add_argument("--only", nargs="*")
    p.add_argument("--sensors", nargs="*")
    p.add_argument("--max-cloud", type=float, default=60.0)
    p.add_argument("--max-scenes", type=int, default=8)
    p.add_argument("--test", nargs="*", default=[])
    p.add_argument("--val", nargs="*", default=[])
    p.add_argument("--by-system", action="store_true", help="keep all scenes from each volcanic system together")
    p.add_argument("--lam", type=float, default=12.0)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_dataset)

    p = sub.add_parser("train", help="train HGB (joblib) or U-Net (Keras)")
    p.add_argument("kind", choices=["hgb", "unet"])
    p.add_argument("--data", required=True)
    p.add_argument("--split", default=None, help="train | val | test (default: all chips)")
    p.add_argument("--out", required=True)
    p.add_argument("--feature-set", default="composite", choices=["composite", "multiband"])
    p.add_argument("--input", default="multiband", choices=["composite", "multiband"])
    p.add_argument("--max-chips", type=int)
    p.add_argument("--use-val", action="store_true")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--base-filters", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lam", type=float, default=12.0)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("export", help="export models (ONNX, SavedModel, TF-TRT)")
    p.add_argument("fmt", choices=["onnx", "savedmodel", "tftrt", "unet-onnx"])
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--precision", default="FP16", choices=["FP32", "FP16", "INT8"])
    p.add_argument("--patch", type=int, default=256)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("experiment", help="run the complete experiment and generate tables and figures")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_experiment)

    def common(p):
        p.add_argument("--out", default="outputs")
        p.add_argument("--lam", type=float, default=12.0)
        p.add_argument("--model", default=None, help=".joblib | .onnx | .keras | SavedModel")
        p.add_argument("--reference", default=None, help="clear scene used to set the scale (JPG)")
        p.add_argument("--reference-gsd", type=float, default=None)

    p = sub.add_parser("segment", help="segment individual images")
    common(p)
    p.add_argument("images", nargs="+")
    p.add_argument("--dates", nargs="*")
    p.add_argument("--gsd", type=float)
    p.set_defaults(func=cmd_segment)
    p = sub.add_parser("watch", help="watch a folder")
    common(p)
    p.add_argument("folder")
    p.add_argument("--poll", type=float, default=30.0)
    p.add_argument("--max-iter", type=int)
    p.set_defaults(func=cmd_watch)
    p = sub.add_parser("stac", help="monitor scenes from a STAC catalog")
    common(p)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--bbox", nargs=4, type=float, default=[-18.05, 28.45, -17.70, 28.86])
    p.add_argument("--sensor", default="sentinel-2-l2a", choices=["sentinel-2-l2a", "landsat-c2-l2"])
    p.add_argument("--max-cloud", type=float, default=80.0)
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_stac)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
