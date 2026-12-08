# Reference-mask review for the active-lava experiment

The reference class is **thermally active lava visible at the Sentinel-2 acquisition time**. Cooled lava, older flow fields, wildfire and background are not active lava. A second, separate **ignore mask** covers pixels that cannot be judged reliably: clouds, shadows, ash, missing data and uncertain boundaries. Black pixels in the ignore mask are scored; white pixels are excluded.

## Files prepared for review

`cpu_final_todo/` contains the original-size SWIR composite for each validation and test chip. `review_contact_sheet.png` previews the seven included scenes with unreviewed SCL ignore suggestions in translucent blue. The eighth chip, Mauna Loa on 28 November 2022, is a cloud failure case excluded from accuracy scoring. Its SCL suggestion covers 2,220,154 of 2,245,760 pixels (98.9%).

The seven required scenes are:

| Scene | Role | Main review question |
|---|---|---|
| Fagradalsfjall, 4 May 2021 | Validation | Trace the hot lava and separate halo/cloud. |
| Fagradalsfjall, 11 September 2021 | Validation | Inspect clouds and weak hot margins. |
| La Palma, 30 September 2021 | Inspected test | Delineate active, rather than accumulated, lava. |
| Mauna Loa, 8 December 2022 | Inspected test | Mask clouds; check the visible hot channel. |
| Tenerife wildfire, 18 August 2023 | Confuser test | Confirm an empty volcanic-lava reference; review clouds. |
| Kīlauea, 3 March 2021 | Reserved test | Delineate visible active lava lake independently. |
| Kīlauea, 7 May 2021 | Reserved test | Delineate visible active lava lake independently. |

The Kīlauea scenes have **no pseudo-labels or model prediction overlays**. Keep them outside model selection.

## Annotation procedure

1. Open `editor.html` in a local browser and load `<chip_id>_image.png` from `cpu_final_todo/`. Start with the image and independent acquisition-day evidence. Keep the optional pseudo overlay hidden during the first pass.
2. Paint visible thermally active lava in red. Use the blue brush for unobservable and genuinely uncertain pixels. Do not mark obscured pixels as background. The editor preserves the native pixel dimensions.
3. Load `<chip_id>_ignore_suggestion.png` using **Resume ignore mask** only as a draft, then correct it against the image. It uses Sentinel-2 SCL classes 0, 1, 3, 8, 9 and 10; these are suggestions and may misclassify hot lava. The [Sentinel-2 product specification](https://sentinels.copernicus.eu/documents/247904/685211/Sentinel-2-Products-Specification-Document.pdf/fb1fc4dc-12ca-4674-8f78-b06efa871ab9) defines the classes.
4. Save both downloaded files as `annotations/reference_cpu/<chip_id>_ref.png` and `<chip_id>_ignore.png`. An all-black ignore mask is valid only after reviewing the full scene. The Tenerife reference should be all black after confirming that the scene contains no volcanic activity.
5. Independently review at least a predeclared 20% subset with a second annotator, resolve disagreements, then set each included row of `cpu_benchmark_manifest.csv` to `annotation_status=accepted`. Fill `annotator`, `reviewed_at_utc` and notes. Record the second reviewer in `reviewer` where applicable. Do not mark a scene accepted before reviewing its two masks.

Pseudo-labels in the bundle are algorithm output and **must never be copied as reference masks**. Cumulative flow-field polygons also are not contemporaneous active-lava masks.

## Mechanical check and evaluation

From the repository root, after accepting all seven pairs:

```sh
.venv/bin/python scripts/check_reference_masks.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/lava-pipeline experiment --config configs/experiment_cpu_final.yaml
```

The checker verifies file presence, dimensions, binary values and accepted manifest records. It cannot verify that a lava boundary is scientifically correct. The final experiment also refuses to run if any required pair or accepted record is missing. Inspect errors by scene, ignore-mask coverage, false detections and confidence intervals before interpreting the results.
