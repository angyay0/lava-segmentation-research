"""Export optional Sentinel-2 SCL visibility suggestions for held-out annotation chips.

The masks are NOT reviewed ignore masks and must never be copied directly to the
reference directory. They flag SCL no-data, defective, shadow and cloud classes
as candidates for human inspection.

Usage: .venv/bin/python scripts/fetch_scl_suggestions.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
from affine import Affine
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from lava_pipeline.dataset import list_chips
from lava_pipeline.sensors import SENSORS


# Sentinel-2 L2A SCL: 0 no-data, 1 defective/saturated, 3 cloud shadow,
# 8 medium cloud, 9 high cloud, 10 thin cirrus. All are suggestions only.
SUGGESTED_IGNORE_CLASSES = (0, 1, 3, 8, 9, 10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/cpu_benchmark")
    parser.add_argument("--out", default="annotations/cpu_benchmark_todo")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = SENSORS["sentinel-2-l2a"]
    collection = Client.open(spec.catalog).get_collection(spec.collection)
    for path in list_chips(args.data):
        meta = json.loads((path / "meta.json").read_text())
        if meta.get("split") not in ("val", "test") or meta.get("sensor") != "sentinel-2-l2a":
            continue
        item = collection.get_item(meta["item_id"])
        if item is None or "scl" not in item.assets:
            raise LookupError(f"Missing SCL asset for {meta['item_id']}")
        rgb = cv2.imread(str(path / "composite.png"), cv2.IMREAD_COLOR)
        if rgb is None:
            raise FileNotFoundError(path / "composite.png")
        height, width = rgb.shape[:2]
        with rasterio.Env(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            with rasterio.open(item.assets["scl"].href) as source:
                with WarpedVRT(source, crs=meta["crs"], transform=Affine(*meta["transform"]),
                               width=width, height=height, resampling=Resampling.nearest) as vrt:
                    scl = vrt.read(1)
        suggestion = np.isin(scl, SUGGESTED_IGNORE_CLASSES).astype(np.uint8) * 255
        target = out / f"{meta['id']}_ignore_suggestion.png"
        if not cv2.imwrite(str(target), suggestion):
            raise IOError(target)
        print(f"{meta['id']}: {int(np.count_nonzero(suggestion)):,} suggested ignore pixels -> {target}")


if __name__ == "__main__":
    main()
