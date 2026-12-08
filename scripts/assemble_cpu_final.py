"""Copy the diagnostic pool and reserved Kilauea scenes into a final CPU dataset.

No predictions are made here. Existing destination chips are kept by default.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="data/cpu_benchmark")
    parser.add_argument("--sealed", default="data/sealed_test")
    parser.add_argument("--out", default="data/cpu_final")
    parser.add_argument("--overwrite", action="store_true", help="replace existing copied chips")
    args = parser.parse_args()

    out = Path(args.out) / "chips"
    out.mkdir(parents=True, exist_ok=True)
    names = set()
    for source_dir in (Path(args.benchmark), Path(args.sealed)):
        for meta in sorted(source_dir.glob("chips/*/meta.json")):
            source = meta.parent
            if source.name in names:
                raise ValueError(f"Duplicate chip ID across sources: {source.name}")
            names.add(source.name)
            target = out / source.name
            if target.exists() and args.overwrite:
                shutil.rmtree(target)
            if target.exists():
                print(f"skip {source.name}")
            else:
                shutil.copytree(source, target)
                print(f"copied {source.name}")
    if len(names) != 12:
        raise ValueError(f"Expected 12 acquired chips (10 diagnostic + 2 sealed), found {len(names)}")


if __name__ == "__main__":
    main()
