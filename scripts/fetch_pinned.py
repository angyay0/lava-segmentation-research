"""Rebuild the CPU benchmark from exact Earth Search STAC item IDs.

Usage: .venv/bin/python scripts/fetch_pinned.py --manifest configs/cpu_benchmark_items.yaml
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml
from pystac_client import Client

from lava_pipeline.dataset import Chip, read_item, save_chip
from lava_pipeline.sensors import SENSORS, composite_from_bands


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="configs/cpu_benchmark_items.yaml")
    parser.add_argument("--out", default="data/cpu_benchmark")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    rows = yaml.safe_load(Path(args.manifest).read_text())["items"]
    clients = {}
    for row in rows:
        sensor = row["sensor"]
        spec = SENSORS[sensor]
        day = str(row["date"])[:10]
        cid = f"{row['event']}__{sensor}__{day}"
        target = Path(args.out) / "chips" / cid
        if target.joinpath("meta.json").exists() and not args.overwrite:
            print(f"skip {cid}")
            continue
        if sensor not in clients:
            clients[sensor] = Client.open(spec.catalog).get_collection(spec.collection)
        item = clients[sensor].get_item(row["item_id"])
        if item is None:
            raise LookupError(f"STAC item not found: {row['item_id']}")
        if item.id != row["item_id"] or item.properties["datetime"][:10] != day:
            raise ValueError(f"STAC item identity/date mismatch for {cid}")
        bands, geo = read_item(item, sensor, row["bbox"])
        meta = {"event": row["event"], "system": row["system"], "role": row["role"],
                "sensor": sensor, "sensor_label": spec.label, "date": item.properties["datetime"],
                "item_id": item.id, "cloud_cover": item.properties.get(spec.cloud_property),
                "bbox": row["bbox"], **geo}
        if "split" in row:
            meta["split"] = row["split"]
        if args.overwrite and target.exists():
            shutil.rmtree(target)
        save_chip(Chip(cid, composite_from_bands(bands), meta, bands), args.out)
        print(f"fetched {cid} {bands['red'].shape}")


if __name__ == "__main__":
    main()
