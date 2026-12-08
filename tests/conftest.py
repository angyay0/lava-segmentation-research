import numpy as np
import pytest


def synthetic_scene(seed: int = 0, H: int = 300, W: int = 400):
    """SWIR composite with: sea (left), vegetation, a lava channel (yellow core + mottled red rim),
    a smooth red halo (plume scattering / blooming) and a cloud. Returns (rgb_uint8, lava_truth, halo_mask)."""
    rng = np.random.default_rng(seed)
    rgb = np.empty((H, W, 3), np.float32)
    rgb[:] = (55, 80, 30)
    rgb += rng.normal(0, 6, rgb.shape)
    yy, xx = np.mgrid[:H, :W]
    sea = xx < 40
    rgb[sea] = (8, 10, 25)
    centre = 150 + 20 * np.sin(xx / 60.0)
    core = (np.abs(yy - centre) < 4) & (xx >= 40) & (xx < 360)
    rim = (np.abs(yy - centre) < 10) & ~core & (xx >= 40) & (xx < 360)
    rgb[rim] = np.stack([rng.uniform(215, 255, rim.sum()), rng.uniform(30, 120, rim.sum()),
                         rng.uniform(20, 45, rim.sum())], -1)
    rgb[core] = (254, 248, 35)
    halo = (yy > 30) & (yy < 95) & (xx > 200) & (xx < 340)
    rgb[halo] = np.stack([232 + 12 * np.sin(xx[halo] / 50.0), np.full(halo.sum(), 68.0), np.full(halo.sum(), 40.0)], -1)
    cloud = ((yy - 250) ** 2 + (xx - 300) ** 2) < 30 ** 2
    rgb[cloud] = (226, 229, 236)
    return np.clip(rgb, 0, 255).astype(np.uint8), core | rim, halo


def synthetic_bands(rgb: np.ndarray, lava: np.ndarray) -> dict:
    """Reflectances consistent with the composite; lava pixels emit strongly in SWIR (NHI > 0)."""
    f = rgb.astype(np.float32) / 255.0
    # non-emitting surfaces: reflectance decreases from NIR to SWIR2 (NHI < 0)
    b = {"blue": 0.6 * f[..., 2], "green": 0.5 * f[..., 1] + 0.02, "red": 0.25 * f[..., 2],
         "nir08": 0.35 * f[..., 1] + 0.15, "swir16": 0.30 * f[..., 1] + 0.10, "swir22": 0.18 * f[..., 0]}
    b["swir22"][lava] = 0.9
    b["swir16"][lava] = 0.6
    b["nir08"][lava] = 0.2
    return b


@pytest.fixture
def scene():
    return synthetic_scene(0)


@pytest.fixture
def scene2():
    return synthetic_scene(1)
