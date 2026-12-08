"""Sensor definitions: common band names, STAC catalogues and radiometric scaling.

All sensors are mapped to the same six common bands (STAC `eo:common_name`):
blue, green, red, nir08, swir16, swir22. The visual composite used throughout the project is
R = swir22, G = swir16, B = red (Sentinel-2 B12/B11/B4, Landsat-8/9 B7/B6/B4).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

COMMON_BANDS = ("blue", "green", "red", "nir08", "swir16", "swir22")
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
PLANETARY_COMPUTER = "https://planetarycomputer.microsoft.com/api/stac/v1"


@dataclass(frozen=True)
class SensorSpec:
    key: str
    label: str
    catalog: str
    collection: str
    assets: dict = field(default_factory=dict)     # common name -> STAC asset key
    scale: float = 1e-4
    offset: float = 0.0
    gsd_m: float = 20.0
    needs_signing: bool = False
    cloud_property: str = "eo:cloud_cover"

    def radiometry(self, item, band: str) -> tuple[float, float]:
        """Return the asset's DN-to-reflectance scale and offset.

        Earth Search can store post-baseline-04 Sentinel COGs with a nonzero
        ``raster:bands`` offset even when ``earthsearch:boa_offset_applied`` is
        true. The asset metadata, not a scene-level baseline heuristic, tells
        readers what must be applied to the stored digital numbers.
        """
        asset = item.assets[self.assets[band]]
        raster_bands = asset.extra_fields.get("raster:bands") or []
        if raster_bands and "scale" in raster_bands[0] and "offset" in raster_bands[0]:
            return float(raster_bands[0]["scale"]), float(raster_bands[0]["offset"])
        if self.key == "sentinel-2-l2a":
            raise ValueError(f"Missing raster:bands scale/offset for {item.id} asset {band}")
        return self.scale, self.offset


_SAME = {b: b for b in COMMON_BANDS}
SENSORS = {
    "sentinel-2-l2a": SensorSpec("sentinel-2-l2a", "Sentinel-2 MSI L2A", EARTH_SEARCH, "sentinel-2-l2a",
                                 _SAME, scale=1e-4, gsd_m=20.0),
    "landsat-c2-l2": SensorSpec("landsat-c2-l2", "Landsat 8/9 OLI C2 L2", PLANETARY_COMPUTER, "landsat-c2-l2",
                                _SAME, scale=2.75e-5, offset=-0.2, gsd_m=30.0, needs_signing=True),
}


def stretch(band: np.ndarray, lo: float = 0.0, hi: float = 0.45, gamma: float = 0.8) -> np.ndarray:
    return np.clip((band - lo) / (hi - lo), 0, 1) ** gamma


def composite_from_bands(bands: dict[str, np.ndarray]) -> np.ndarray:
    """uint8 SWIR composite (R=swir22, G=swir16, B=red) with a fixed stretch comparable to public quicklooks."""
    rgb = np.dstack([stretch(bands["swir22"]), stretch(bands["swir16"]), stretch(bands["red"], hi=0.25)])
    return (rgb * 255).astype(np.uint8)
