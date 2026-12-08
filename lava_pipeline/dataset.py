"""Multi-event dataset: STAC download, chip storage, pseudo-labels, grouped splits and annotation I/O.

On-disk layout (one directory per chip)::

    <data_dir>/chips/<chip_id>/composite.png     uint8 SWIR composite (R=swir22, G=swir16, B=red)
                              /bands.npz         float16 reflectance of the six common bands (optional)
                              /pseudo_mask.png   graph-cut pseudo-label (0/255)
                              /meta.json         event, role, sensor, date, gsd_m, crs, transform, cloud, split
    <ref_dir>/<chip_id>_ref.png                  manual reference mask (test/val chips)
             /<chip_id>_ignore.png               255 = cloud, ash, missing data or uncertain pixel
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from .graphcut import GraphCutParams, segment_lava
from .sensors import COMMON_BANDS, SENSORS, composite_from_bands


@dataclass
class Chip:
    id: str
    composite: np.ndarray
    meta: dict
    bands: dict[str, np.ndarray] | None = None
    pseudo_mask: np.ndarray | None = None
    ref_mask: np.ndarray | None = None
    path: Path | None = None
    ignore_mask: np.ndarray | None = None

    @property
    def event(self) -> str:
        return self.meta.get("event", "unknown")

    @property
    def gsd_m(self) -> float | None:
        return self.meta.get("gsd_m")

    @property
    def label(self) -> np.ndarray | None:
        """Reference mask if available, otherwise the pseudo-label."""
        return self.ref_mask if self.ref_mask is not None else self.pseudo_mask


def _json_default(o):
    if isinstance(o, (datetime, date)):
        return o.isoformat()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def _write_png(path: Path, img: np.ndarray) -> None:
    out = img[:, :, ::-1] if img.ndim == 3 else img
    if not cv2.imwrite(str(path), out):
        raise IOError(path)


def save_chip(chip: Chip, data_dir: str | Path) -> Path:
    d = Path(data_dir) / "chips" / chip.id
    d.mkdir(parents=True, exist_ok=True)
    _write_png(d / "composite.png", chip.composite)
    if chip.bands is not None:
        np.savez_compressed(d / "bands.npz", **{k: v.astype(np.float16) for k, v in chip.bands.items()})
    if chip.pseudo_mask is not None:
        _write_png(d / "pseudo_mask.png", chip.pseudo_mask.astype(np.uint8) * 255)
    (d / "meta.json").write_text(json.dumps({**chip.meta, "id": chip.id}, indent=2, default=_json_default))
    chip.path = d
    return d


def list_chips(data_dir: str | Path, split: str | None = None, roles: tuple[str, ...] | None = None) -> list[Path]:
    paths = sorted(p.parent for p in (Path(data_dir) / "chips").glob("*/meta.json"))
    out = []
    for p in paths:
        m = json.loads((p / "meta.json").read_text())
        if split is not None and m.get("split") != split:
            continue
        if roles is not None and m.get("role", "eruption") not in roles:
            continue
        out.append(p)
    return out


def load_chip(path: str | Path, with_bands: bool = True, ref_dir: str | Path | None = None) -> Chip:
    d = Path(path)
    meta = json.loads((d / "meta.json").read_text())
    comp = cv2.imread(str(d / "composite.png"), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    bands = None
    if with_bands and (d / "bands.npz").exists():
        with np.load(d / "bands.npz") as z:
            bands = {k: z[k].astype(np.float32) for k in z.files}
    pm = cv2.imread(str(d / "pseudo_mask.png"), cv2.IMREAD_GRAYSCALE) if (d / "pseudo_mask.png").exists() else None
    ref, ignore = None, None
    ref_path = Path(ref_dir) / f"{meta['id']}_ref.png" if ref_dir is not None else None
    if ref_path is not None and ref_path.exists():
        ref_img = cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE)
        if ref_img is None or ref_img.shape != comp.shape[:2]:
            raise ValueError(f"Invalid reference mask {ref_path}: expected image dimensions {comp.shape[:2]}")
        ref = ref_img > 127
        ignore_path = Path(ref_dir) / f"{meta['id']}_ignore.png"
        if ignore_path.exists():
            ignore_img = cv2.imread(str(ignore_path), cv2.IMREAD_GRAYSCALE)
            if ignore_img is None or ignore_img.shape != comp.shape[:2]:
                raise ValueError(f"Invalid ignore mask {ignore_path}: expected image dimensions {comp.shape[:2]}")
            ignore = ignore_img > 127
    return Chip(meta["id"], comp, meta, bands, None if pm is None else pm > 127, ref, d, ignore)


def update_meta(path: str | Path, **kw) -> dict:
    f = Path(path) / "meta.json"
    m = {**json.loads(f.read_text()), **kw}
    f.write_text(json.dumps(m, indent=2, default=_json_default))
    return m


# --------------------------------------------------------------------------------------------- events
def load_events(path: str | Path) -> list[dict]:
    return yaml.safe_load(Path(path).read_text())["events"]


def _client(spec):
    from pystac_client import Client

    if spec.needs_signing:
        import planetary_computer

        return Client.open(spec.catalog, modifier=planetary_computer.sign_inplace)
    return Client.open(spec.catalog)


def search_items(event: dict, sensor: str, max_cloud: float = 60.0, max_items: int = 10) -> list:
    """STAC items fully covering the AOI, one per acquisition day (lowest cloud cover), sorted by date."""
    spec = SENSORS[sensor]
    bbox = event["bbox"]
    query = {spec.cloud_property: {"lt": max_cloud}}
    if sensor == "landsat-c2-l2":
        query["platform"] = {"in": ["landsat-8", "landsat-9"]}
    search = _client(spec).search(collections=[spec.collection], bbox=bbox, query=query,
                                  datetime=f"{event['start']}/{event['end']}")
    best = {}
    for it in search.items():
        b = it.bbox
        if not (b[0] <= bbox[0] and b[1] <= bbox[1] and b[2] >= bbox[2] and b[3] >= bbox[3]):
            continue
        day = it.properties["datetime"][:10]
        cc = it.properties.get(spec.cloud_property, 100)
        if day not in best or cc < best[day].properties.get(spec.cloud_property, 100):
            best[day] = it
    days = sorted(best)
    if len(days) > max_items:  # keep temporal coverage: evenly spaced subset
        days = [days[i] for i in np.linspace(0, len(days) - 1, max_items).round().astype(int)]
    return [best[d] for d in days]


def read_item(item, sensor: str, bbox) -> tuple[dict[str, np.ndarray], dict]:
    """Read the six common bands over the AOI, resampled to the grid of `swir22`."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    spec = SENSORS[sensor]
    bands, geo, shape, calibration = {}, {}, None, {}
    with rasterio.Env(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for name in ("swir22",) + tuple(b for b in COMMON_BANDS if b != "swir22"):
            scale, offset = spec.radiometry(item, name)
            calibration[name] = {"scale": scale, "offset": offset}
            with rasterio.open(item.assets[spec.assets[name]].href) as src:
                win = from_bounds(*transform_bounds("EPSG:4326", src.crs, *bbox), transform=src.transform)
                kw = {"out_shape": shape, "resampling": Resampling.bilinear} if shape else {}
                dn = src.read(1, window=win, boundless=True, fill_value=0, **kw).astype(np.float32)
                if shape is None:
                    shape = dn.shape
                    t = src.window_transform(win)
                    geo = {"crs": str(src.crs), "transform": list(t)[:6], "gsd_m": float(abs(t.a))}
            refl = np.where(dn > 0, dn * scale + offset, np.nan)
            bands[name] = np.nan_to_num(np.clip(refl, 0, 2.0), nan=0.0)
    geo["radiometry"] = calibration
    return bands, geo


def fetch_event(event: dict, sensor: str, data_dir: str | Path, max_cloud: float = 60.0,
                max_items: int = 10, skip_existing: bool = True) -> list[Path]:
    out = []
    for it in search_items(event, sensor, max_cloud, max_items):
        day = it.properties["datetime"][:10]
        chip_id = f"{event['id']}__{sensor}__{day}"
        target = Path(data_dir) / "chips" / chip_id
        if skip_existing and (target / "meta.json").exists():
            out.append(target)
            continue
        bands, geo = read_item(it, sensor, event["bbox"])
        meta = {"event": event["id"], "role": event.get("role", "eruption"), "sensor": sensor,
                "sensor_label": SENSORS[sensor].label, "date": it.properties["datetime"], "item_id": it.id,
                "cloud_cover": it.properties.get(SENSORS[sensor].cloud_property), "bbox": event["bbox"], **geo}
        out.append(save_chip(Chip(chip_id, composite_from_bands(bands), meta, bands), data_dir))
        print(f"  {chip_id}  {bands['red'].shape}  nubes={meta['cloud_cover']}")
    return out


def fetch_dataset(events: list[dict], data_dir: str | Path, sensors: list[str] | None = None,
                  max_cloud: float = 60.0, max_items: int = 10, only: list[str] | None = None) -> list[Path]:
    paths = []
    for ev in events:
        if only and ev["id"] not in only:
            continue
        for sensor in ev.get("sensors", ["sentinel-2-l2a"]):
            if sensors and sensor not in sensors:
                continue
            print(f"[{ev['id']}] {sensor}")
            try:
                paths += fetch_event(ev, sensor, data_dir, max_cloud, max_items)
            except Exception as e:  # a failing catalogue must not abort the whole build
                print(f"  ERROR {type(e).__name__}: {e}")
    return paths


def import_quicklooks(entries: list[dict], data_dir: str | Path, base_dir: str | Path = ".") -> list[Path]:
    """Register RGB quicklooks (already SWIR composites) as chips without radiometric bands."""
    out = []
    for e in entries:
        img = cv2.imread(str(Path(base_dir) / e["path"]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(e["path"])
        day = str(e["date"])[:10]
        chip_id = f"{e.get('event', 'quicklook')}__quicklook__{day}"
        meta = {"event": e.get("event", "quicklook"), "role": e.get("role", "eruption"), "sensor": "quicklook",
                "sensor_label": e.get("sensor", "quicklook"), "date": str(e["date"]), "source": e["path"],
                "gsd_m": e.get("gsd_m")}
        out.append(save_chip(Chip(chip_id, img[:, :, ::-1].copy(), meta), data_dir))
    return out


# --------------------------------------------------------------------------------------- labels/splits
def pseudo_label_dataset(data_dir: str | Path, params: GraphCutParams | None = None, overwrite: bool = False) -> dict:
    """Graph-cut pseudo-labels. Confuser/negative scenes get an empty mask (known absence of lava)."""
    params = params or GraphCutParams()
    stats = {}
    for p in list_chips(data_dir):
        if (p / "pseudo_mask.png").exists() and not overwrite:
            continue
        chip = load_chip(p)
        if chip.meta.get("role", "eruption") == "eruption":
            mask, rois = segment_lava(chip.composite, params, bands=chip.bands)
        else:
            mask, rois = np.zeros(chip.composite.shape[:2], bool), []
        _write_png(p / "pseudo_mask.png", mask.astype(np.uint8) * 255)
        update_meta(p, pseudo_lava_px=int(mask.sum()), pseudo_rois=len(rois))
        stats[chip.id] = int(mask.sum())
        print(f"  {chip.id}: {mask.sum():,} lava pixels")
    return stats


def assign_splits(data_dir: str | Path, test_events: list[str], val_events: list[str] | None = None,
                  event_systems: dict[str, str] | None = None) -> dict:
    """Assign all chips of a volcanic system to one partition when a system map is supplied."""
    val_events = val_events or []
    event_systems = event_systems or {}
    key = lambda event: event_systems.get(event, event)
    test_keys, val_keys = {key(e) for e in test_events}, {key(e) for e in val_events}
    if test_keys & val_keys:
        raise ValueError(f"Systems assigned to both test and validation: {sorted(test_keys & val_keys)}")
    counts = {"train": 0, "val": 0, "test": 0}
    for p in list_chips(data_dir):
        ev = json.loads((p / "meta.json").read_text())["event"]
        system = key(ev)
        split = "test" if system in test_keys else "val" if system in val_keys else "train"
        update_meta(p, split=split, system=system)
        counts[split] += 1
    return counts


def export_for_annotation(data_dir: str | Path, out_dir: str | Path, splits=("test", "val")) -> int:
    """Write images, pseudo-labels and blank ignore templates for manual annotation."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for s in splits:
        for p in list_chips(data_dir, split=s):
            chip = load_chip(p, with_bands=False)
            _write_png(out / f"{chip.id}_image.png", chip.composite)
            if chip.pseudo_mask is not None:
                _write_png(out / f"{chip.id}_pseudo.png", chip.pseudo_mask.astype(np.uint8) * 255)
            _write_png(out / f"{chip.id}_ignore.png", np.zeros(chip.composite.shape[:2], np.uint8))
            n += 1
    return n


def dataset_summary(data_dir: str | Path) -> list[dict]:
    rows = {}
    for p in list_chips(data_dir):
        m = json.loads((p / "meta.json").read_text())
        r = rows.setdefault((m["event"], m.get("sensor", "?")), {"event": m["event"], "sensor": m.get("sensor"),
                                                                  "role": m.get("role"), "split": m.get("split", "-"),
                                                                  "scenes": 0, "lava_px": 0})
        r["scenes"] += 1
        r["lava_px"] += m.get("pseudo_lava_px", 0)
    return list(rows.values())
