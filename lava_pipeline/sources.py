"""Scene sources for near-real-time operation.

- FolderWatcher: processes every new image dropped in a folder (e.g. by an automatic downloader).
- stream_scenes: polls a STAC catalogue (Sentinel-2 L2A on Earth Search, Landsat C2 L2 on Planetary Computer)
  and yields radiometric scenes over an AOI (requires the `stac` extra).
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from .dataset import read_item, search_items
from .sensors import SENSORS, composite_from_bands

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
LA_PALMA_BBOX = (-18.05, 28.45, -17.70, 28.86)  # lon_min, lat_min, lon_max, lat_max


class FolderWatcher:
    """Polls a folder and yields new files in modification order."""

    def __init__(self, folder: str | Path, poll_s: float = 30.0):
        self.folder, self.poll_s, self.seen = Path(folder), poll_s, set()

    def new_files(self) -> list[Path]:
        files = sorted((p for p in self.folder.iterdir() if p.suffix.lower() in IMAGE_EXT and p not in self.seen),
                       key=lambda p: p.stat().st_mtime)
        self.seen.update(files)
        return files

    def run(self, handler: Callable[[Path], None], max_iter: int | None = None) -> None:
        i = 0
        while max_iter is None or i < max_iter:
            for f in self.new_files():
                handler(f)
            i += 1
            if max_iter is None or i < max_iter:
                time.sleep(self.poll_s)


def stream_scenes(start: str, end: str, bbox=LA_PALMA_BBOX, sensor: str = "sentinel-2-l2a",
                  max_cloud: float = 80.0, max_items: int = 50) -> Iterator[tuple[np.ndarray, dict, dict]]:
    """Yields (composite_uint8, bands, meta) for every acquisition fully covering the AOI."""
    event = {"id": "stream", "bbox": list(bbox), "start": start, "end": end}
    for item in search_items(event, sensor, max_cloud, max_items):
        bands, geo = read_item(item, sensor, bbox)
        meta = {"id": item.id, "sensor": SENSORS[sensor].label, "cloud_cover": item.properties.get("eo:cloud_cover"),
                "acquired": datetime.fromisoformat(item.properties["datetime"].replace("Z", "+00:00")), **geo}
        yield composite_from_bands(bands), bands, meta
