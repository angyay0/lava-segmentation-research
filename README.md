# Active lava segmentation from multispectral satellite imagery

Research code for physics-guided graph-cut segmentation and a histogram-gradient-boosted pixel classifier trained on graph-cut pseudo-labels. The radiometric experiment uses pinned Sentinel-2 L2A STAC scenes from volcanic eruptions and wildfire confusers. Downloaded imagery, generated masks, trained models and results are reconstructed locally.

**Author:** Angel Eduardo Pérez Cruz  
**Code license:** [MIT](LICENSE)

## What is included

- `lava_pipeline/`: radiometric ingestion, segmentation, features, model training, evaluation and CLI.
- `configs/`: event catalogue, pinned STAC item IDs and experiment settings.
- `scripts/`: data reconstruction, SCL review aids, figure generation and mask checks.
- `annotations/editor.html`, `annotations/README.md` and `annotations/cpu_benchmark_manifest.csv`: reference-mask workflow and review record. Annotated images and accepted masks are not included.
- `tests/`: unit tests; `notebooks/lava_segmentation_science_demo.ipynb`: an outreach demo with outputs cleared.
- `data/external/manifest.json`: provenance and checksums for auxiliary cumulative-flow outlines. The third-party files themselves are not bundled or relicensed under MIT.

## Install and test

Use Python 3.10 or newer. From this directory:

```sh
python -m venv .venv
.venv/bin/python -m pip install -e '.[stac,dev]'
.venv/bin/python -m pytest -q
```

The reported experiment runs on a CPU. TensorFlow is optional and is not needed for the HGB experiment. The STAC fetch requires internet access and may depend on catalogue availability.

## Reconstruct the radiometric experiment

The pinned manifests contain the exact STAC item IDs and geographic bounding boxes. Earth Search's per-asset `raster:bands` scale and offset are applied to each band before analysis.

```sh
.venv/bin/python scripts/fetch_pinned.py \
  --manifest configs/cpu_benchmark_items.yaml --out data/cpu_benchmark
.venv/bin/python scripts/fetch_pinned.py \
  --manifest configs/sealed_test_items.yaml --out data/sealed_test

OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/lava-pipeline experiment \
  --config configs/experiment_cpu_benchmark.yaml

.venv/bin/python scripts/assemble_cpu_final.py
.venv/bin/lava-pipeline dataset annotate \
  --data data/cpu_final --out annotations/cpu_final_todo
.venv/bin/python scripts/fetch_scl_suggestions.py \
  --data data/cpu_final --out annotations/cpu_final_todo
.venv/bin/python scripts/build_review_figures.py
```

The benchmark command trains HGB and writes diagnostic results under `outputs/cpu_benchmark/`. Its overlap scores use algorithm-generated pseudo-labels and **are not independent segmentation accuracy**. `scripts/build_review_figures.py` writes diagnostic figures under `outputs/review_figures/` and an annotation contact sheet under `annotations/`.

The two Kīlauea scenes are reserved for the final test. Do not use them for model selection or turn predictions into reference masks.

## Reference-based evaluation

Follow [the annotation guide](annotations/README.md) to review seven held-out scenes, save both active-lava and ignore masks in `annotations/reference_cpu/`, and mark accepted reviews in `annotations/cpu_benchmark_manifest.csv`. Then run:

```sh
.venv/bin/python scripts/check_reference_masks.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/lava-pipeline experiment \
  --config configs/experiment_cpu_final.yaml
```

The final command stops before training when a required reference, ignore mask or accepted review record is missing. Once the mask gate passes, it writes model files and reference-based tables to ignored output directories. Review per-event errors and uncertainty before interpreting the numbers.

## Data provenance and citation

Satellite scenes are fetched from public STAC catalogues using the pinned IDs; the six-band chips are generated locally. Auxiliary cumulative lava outlines have separate source terms in `data/external/manifest.json` and are **not** contemporaneous active-lava reference masks. The code license applies only to original code and documentation in this repository.

Use [CITATION.cff](CITATION.cff) to cite the [v0.2.0 release](https://github.com/angyay0/lava-segmentation-research/releases/tag/v0.2.0) of this software.
