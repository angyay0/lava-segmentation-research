from types import SimpleNamespace

import pytest

from lava_pipeline.sensors import SENSORS


def test_sentinel_radiometry_uses_asset_metadata_even_when_scene_flag_is_true():
    asset = SimpleNamespace(extra_fields={"raster:bands": [{"scale": 1e-4, "offset": -0.1}]})
    item = SimpleNamespace(id="post_2022", assets={"red": asset},
                           properties={"s2:processing_baseline": "05.09",
                                       "earthsearch:boa_offset_applied": True})
    assert SENSORS["sentinel-2-l2a"].radiometry(item, "red") == (1e-4, -0.1)
    item.assets["red"].extra_fields["raster:bands"][0]["offset"] = 0
    assert SENSORS["sentinel-2-l2a"].radiometry(item, "red") == (1e-4, 0.0)


def test_sentinel_missing_asset_calibration_fails_closed():
    item = SimpleNamespace(id="missing", assets={"red": SimpleNamespace(extra_fields={})})
    with pytest.raises(ValueError, match="Missing raster:bands scale/offset"):
        SENSORS["sentinel-2-l2a"].radiometry(item, "red")


def test_landsat_without_asset_calibration_uses_collection_constants():
    item = SimpleNamespace(id="landsat", assets={"red": SimpleNamespace(extra_fields={})})
    assert SENSORS["landsat-c2-l2"].radiometry(item, "red") == (2.75e-5, -0.2)
