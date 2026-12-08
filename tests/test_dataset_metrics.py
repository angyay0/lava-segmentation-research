import numpy as np
import pytest
import yaml

from lava_pipeline import dataset as ds
from lava_pipeline.cli import main
from lava_pipeline.evaluate import aggregate, bootstrap_ci, scores
from lava_pipeline.metrics import lava_metrics
from lava_pipeline.experiments import Experiment, _sample
from tests.conftest import synthetic_bands, synthetic_scene


def _chip(i, event, role="eruption"):
    rgb, truth, _ = synthetic_scene(i)
    return ds.Chip(f"{event}__s2__2021-0{i + 1}-01", rgb, {"event": event, "role": role, "date": f"2021-0{i + 1}-01",
                                                          "gsd_m": 20.0}, synthetic_bands(rgb, truth))


def test_chip_roundtrip_splits_and_pseudo_labels(tmp_path):
    for i, (ev, role) in enumerate([("a", "eruption"), ("b", "eruption"), ("fire", "confuser")]):
        ds.save_chip(_chip(i, ev, role), tmp_path)
    paths = ds.list_chips(tmp_path)
    c = ds.load_chip(paths[0])
    assert c.bands is not None and set(c.bands) == {"blue", "green", "red", "nir08", "swir16", "swir22"}
    assert c.composite.dtype == np.uint8 and c.gsd_m == 20.0
    counts = ds.assign_splits(tmp_path, test_events=["b"], val_events=["fire"])
    assert counts == {"train": 1, "val": 1, "test": 1}
    stats = ds.pseudo_label_dataset(tmp_path)
    by_event = {ds.load_chip(p).event: ds.load_chip(p) for p in ds.list_chips(tmp_path)}
    assert by_event["a"].pseudo_mask.sum() > 0
    assert by_event["fire"].pseudo_mask.sum() == 0      # confusers: known absence of lava
    assert len(stats) == 3 and len(ds.list_chips(tmp_path, split="test")) == 1


def test_scores_bootstrap_and_aggregate():
    a = np.zeros((10, 10), bool)
    a[2:6, 2:6] = True
    b = np.zeros_like(a)
    b[3:7, 3:7] = True
    s = scores(a, b)
    assert s["iou"] == pytest.approx(9 / 23) and s["precision"] == pytest.approx(9 / 16)
    m, lo, hi = bootstrap_ci([0.5, 0.6, 0.7, 0.8])
    assert lo <= m <= hi
    recs = [{"method": "x", "role": "eruption", "time_s": 1, "mpx": 1, **s},
            {"method": "x", "role": "confuser", "time_s": 1, "mpx": 1, **scores(a, np.zeros_like(a))}]
    agg = aggregate(recs)["x"]
    assert agg["n_pos"] == 1 and agg["false_alarm_rate"] == 1.0


def test_ignore_pixels_do_not_count_as_errors():
    ref = np.zeros((4, 4), bool)
    ref[1, 1] = True
    pred = ref.copy()
    pred[0, 0] = True
    valid = np.ones((4, 4), bool)
    valid[0, 0] = False
    assert scores(pred, ref, valid)["iou"] == 1.0
    assert scores(pred, ref, valid)["fp_px"] == 0
    with pytest.raises(ValueError, match="No observable pixels"):
        scores(pred, ref, np.zeros_like(valid))


def test_system_split_keeps_nearby_events_together(tmp_path):
    for i, event in enumerate(("la_palma_2021", "la_palma_2021_pre", "fagradalsfjall_2021",
                               "litli_hrutur_2023", "etna_2021")):
        ds.save_chip(_chip(i, event), tmp_path)
    systems = {"la_palma_2021": "la_palma", "la_palma_2021_pre": "la_palma",
               "fagradalsfjall_2021": "reykjanes", "litli_hrutur_2023": "reykjanes"}
    counts = ds.assign_splits(tmp_path, ["la_palma_2021"], ["fagradalsfjall_2021"], systems)
    assert counts == {"train": 1, "val": 2, "test": 2}
    with pytest.raises(ValueError, match="both test and validation"):
        ds.assign_splits(tmp_path, ["la_palma_2021"], ["la_palma_2021_pre"], systems)


def test_flow_metrics_ocean_entry_and_area():
    mask = np.zeros((100, 200), bool)
    mask[45:55, 20:180] = True
    sea = np.zeros_like(mask)
    sea[:, :20] = True
    m = lava_metrics(mask, 10.0, sea=sea)
    assert m["area_km2"] == pytest.approx(mask.sum() * 1e-4)
    assert m["ocean_entry"] and 1.4 < m["length_km"] < 1.7


def test_cli_help():
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0


def test_experiment_requires_independent_references(tmp_path):
    data = tmp_path / "data"
    refs = tmp_path / "refs"
    refs.mkdir()
    for i, event in enumerate(("train", "held_out")):
        chip = _chip(i, event)
        chip.pseudo_mask = np.zeros(chip.composite.shape[:2], bool)
        ds.save_chip(chip, data)
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump({"name": "guard_test", "data_dir": str(data), "output_dir": str(tmp_path / "results"),
                                     "split": "by_event", "test_events": ["held_out"], "reference": str(refs),
                                     "require_manual_references": True}))
    with pytest.raises(ValueError, match="Missing manual reference masks"):
        Experiment(config).prepare_data()
    held_out = ds.load_chip(ds.list_chips(data, split="test")[0])
    cv_mask = np.ones(held_out.composite.shape[:2], np.uint8) * 255
    from lava_pipeline.dataset import _write_png
    _write_png(refs / f"{held_out.id}_ref.png", cv_mask)
    experiment = Experiment(config)
    experiment.prepare_data()
    evaluated = next(c for c in experiment.chips if c.event == "held_out")
    assert evaluated.ref_mask is not None
    assert not _sample(evaluated, False)[2].any()


def test_experiment_requires_reviewed_ignore_masks(tmp_path):
    data, refs = tmp_path / "data", tmp_path / "refs"
    refs.mkdir()
    for i, event in enumerate(("train", "held_out")):
        chip = _chip(i, event)
        chip.pseudo_mask = np.zeros(chip.composite.shape[:2], bool)
        ds.save_chip(chip, data)
    held_out = next(p for p in ds.list_chips(data) if "held_out" in p.name)
    from lava_pipeline.dataset import _write_png
    _write_png(refs / f"{held_out.name}_ref.png", np.zeros(_chip(1, "held_out").composite.shape[:2], np.uint8))
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump({"name": "ignore_guard", "data_dir": str(data),
                                     "output_dir": str(tmp_path / "results"), "split": "by_event",
                                     "test_events": ["held_out"], "reference": str(refs),
                                     "require_manual_references": True, "require_ignore_masks": True}))
    with pytest.raises(ValueError, match="Missing reviewed ignore masks"):
        Experiment(config).prepare_data()
    _write_png(refs / f"{held_out.name}_ignore.png", np.zeros(_chip(1, "held_out").composite.shape[:2], np.uint8))
    Experiment(config).prepare_data()


def test_quality_exclusion_removes_chip_before_reference_gate(tmp_path):
    data, refs = tmp_path / "data", tmp_path / "refs"
    refs.mkdir()
    chips = [_chip(0, "train"), _chip(1, "held_out"), _chip(2, "held_out")]
    for chip in chips:
        chip.pseudo_mask = np.zeros(chip.composite.shape[:2], bool)
        ds.save_chip(chip, data)
    from lava_pipeline.dataset import _write_png
    _write_png(refs / f"{chips[1].id}_ref.png", np.ones(chips[1].composite.shape[:2], np.uint8) * 255)
    _write_png(refs / f"{chips[1].id}_ignore.png", np.zeros(chips[1].composite.shape[:2], np.uint8))
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump({"name": "qc_exclusion", "data_dir": str(data),
                                     "output_dir": str(tmp_path / "results"), "split": "by_event",
                                     "test_events": ["held_out"], "reference": str(refs),
                                     "exclude_chips": [chips[2].id], "require_manual_references": True,
                                     "require_ignore_masks": True}))
    experiment = Experiment(config)
    experiment.prepare_data()
    assert experiment.results["split_counts"] == {"train": 1, "val": 0, "test": 1}
    assert experiment.results["excluded_chips"] == [chips[2].id]
    assert {c.id for c in experiment.chips} == {chips[0].id, chips[1].id}


def test_reference_gate_precedes_sealed_test_pseudo_label(tmp_path):
    data = tmp_path / "data"
    for i, event in enumerate(("train", "sealed_test")):
        ds.save_chip(_chip(i, event), data)
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump({"name": "sealed_guard", "data_dir": str(data),
                                     "output_dir": str(tmp_path / "results"), "split": "by_event",
                                     "test_events": ["sealed_test"],
                                     "reference": str(tmp_path / "not_yet_annotated"),
                                     "require_manual_references": True}))
    with pytest.raises(ValueError, match="Missing manual reference masks"):
        Experiment(config).prepare_data()
    assert not any(data.glob("chips/*/pseudo_mask.png"))


def test_final_experiment_requires_accepted_review_record(tmp_path):
    data, refs = tmp_path / "data", tmp_path / "refs"
    refs.mkdir()
    chips = [_chip(0, "train"), _chip(1, "held_out")]
    for chip in chips:
        ds.save_chip(chip, data)
    from lava_pipeline.dataset import _write_png
    shape = chips[1].composite.shape[:2]
    _write_png(refs / f"{chips[1].id}_ref.png", np.zeros(shape, np.uint8))
    _write_png(refs / f"{chips[1].id}_ignore.png", np.zeros(shape, np.uint8))
    manifest = tmp_path / "reviews.csv"
    manifest.write_text(f"chip_id,annotation_status,annotator,reviewed_at_utc\n"
                        f"{chips[1].id},pending,,\n")
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump({"name": "review_guard", "data_dir": str(data),
                                     "output_dir": str(tmp_path / "results"), "split": "by_event",
                                     "test_events": ["held_out"], "reference": str(refs),
                                     "require_manual_references": True, "require_ignore_masks": True,
                                     "review_manifest": str(manifest)}))
    with pytest.raises(ValueError, match="Missing accepted annotation review records"):
        Experiment(config).prepare_data()
    assert not any(data.glob("chips/*/pseudo_mask.png"))
    manifest.write_text(f"chip_id,annotation_status,annotator,reviewed_at_utc\n"
                        f"{chips[1].id},accepted,researcher,2026-12-07T12:00:00Z\n")
    Experiment(config).prepare_data()
