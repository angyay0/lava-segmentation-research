"""Check dimensions, values and review records before the final experiment.

This is a mechanical check. It cannot determine whether a lava boundary is correct.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image


BUNDLE = Path("annotations/cpu_final_todo")
REFERENCE = Path("annotations/reference_cpu")
MANIFEST = Path("annotations/cpu_benchmark_manifest.csv")


def main() -> None:
    records = {r["chip_id"]: r for r in csv.DictReader(MANIFEST.open(newline=""))}
    ids = [p.name.removesuffix("_image.png") for p in sorted(BUNDLE.glob("*_image.png"))
           if "2022-11-28" not in p.name]
    problems = []
    for chip_id in ids:
        image_size = Image.open(BUNDLE / f"{chip_id}_image.png").size
        masks = {}
        for kind in ("ref", "ignore"):
            path = REFERENCE / f"{chip_id}_{kind}.png"
            if not path.exists():
                problems.append(f"{chip_id}: missing {kind} mask")
                continue
            with Image.open(path) as im:
                if im.size != image_size:
                    problems.append(f"{chip_id}: {kind} dimensions {im.size} != {image_size}")
                    continue
                a = np.asarray(im.convert("L"))
            if not np.isin(a, [0, 255]).all():
                problems.append(f"{chip_id}: {kind} mask is not binary 0/255")
            masks[kind] = a > 127
        row = records.get(chip_id)
        if row is None:
            problems.append(f"{chip_id}: missing manifest record")
        elif row.get("annotation_status") != "accepted" or not row.get("annotator") or not row.get("reviewed_at_utc"):
            problems.append(f"{chip_id}: manifest needs status accepted, annotator and UTC review date")
        if set(masks) == {"ref", "ignore"}:
            ref, ignore = masks["ref"], masks["ignore"]
            valid = ~ignore
            if not valid.any():
                problems.append(f"{chip_id}: all pixels ignored")
            if "tenerife_fire" in chip_id and ref.any():
                problems.append(f"{chip_id}: wildfire reference contains lava pixels")
            print(f"{chip_id}: lava={int((ref & valid).sum()):,}, ignored={int(ignore.sum()):,}, "
                  f"observable={int(valid.sum()):,}")
    if len(ids) != 7:
        problems.append(f"Expected seven included chips; found {len(ids)}")
    if problems:
        raise SystemExit("Reference check failed:\n- " + "\n- ".join(problems))
    print("All seven reference and ignore masks passed mechanical checks and have accepted manifest records.")


if __name__ == "__main__":
    main()
