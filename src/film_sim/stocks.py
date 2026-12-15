"""Built-in film stock parameter sets.

These are physically parameterised, idealised stocks.  They are calibrated to
plausible ISO speed / characteristic-curve targets, not fitted to scans of a
particular commercial product.
"""

from __future__ import annotations

from .config import CrystalPopulation, FilmStock, LayerSpec

# ---------------------------------------------------------------------------
# ISO 400 general-purpose colour negative (default)
# ---------------------------------------------------------------------------

_GENERIC_POPULATIONS = (
    CrystalPopulation(
        name="fast_coarse",
        areal_density_per_um2=0.50,
        diameter_um=1.25,
        absorption_efficiency=0.50,
        sensitivity=0.88,
        threshold_hits=3,
        dye_yield_um2=1.60,
        cloud_sigma_um=2.2,
    ),
    CrystalPopulation(
        name="medium",
        areal_density_per_um2=2.50,
        diameter_um=0.90,
        absorption_efficiency=0.50,
        sensitivity=0.092,
        threshold_hits=3,
        dye_yield_um2=1.20,
        cloud_sigma_um=1.7,
    ),
    CrystalPopulation(
        name="slow_fine",
        areal_density_per_um2=3.00,
        diameter_um=0.60,
        absorption_efficiency=0.50,
        sensitivity=0.025,
        threshold_hits=3,
        dye_yield_um2=0.60,
        cloud_sigma_um=1.2,
    ),
)


def _three_layers(
    populations: tuple[CrystalPopulation, ...], scatter: tuple[float, float, float]
) -> tuple[LayerSpec, LayerSpec, LayerSpec]:
    return (
        LayerSpec("yellow", 2, populations, forward_scatter_sigma_um=scatter[0]),
        LayerSpec("magenta", 1, populations, forward_scatter_sigma_um=scatter[1]),
        LayerSpec("cyan", 0, populations, forward_scatter_sigma_um=scatter[2]),
    )


GENERIC_400 = FilmStock(
    name="generic400",
    description=(
        "Idealised ISO 400 colour negative: three crystal populations per layer, "
        "moderate anti-halation, 40 um base-scatter radius."
    ),
    iso=400.0,
    layers=_three_layers(_GENERIC_POPULATIONS, (0.9, 0.8, 0.7)),
    fog_fraction=0.002,
    base_reflectance_rgb=(0.55, 0.50, 0.48),
    anti_halation_od=0.55,
    halation_sigma_ref_um=40.0,
    halation_sigma_dispersion=0.5,
)

# ---------------------------------------------------------------------------
# ISO 800 high-halation negative (no effective anti-halation underlayer)
# ---------------------------------------------------------------------------

_REMJET_POPULATIONS = (
    CrystalPopulation(
        name="fast_coarse",
        areal_density_per_um2=0.50,
        diameter_um=1.25,
        absorption_efficiency=0.50,
        sensitivity=1.76,  # 2x the ISO 400 sensitivity; ISO 800 exposure scale is half
        threshold_hits=3,
        dye_yield_um2=1.60,
        cloud_sigma_um=2.4,
    ),
    CrystalPopulation(
        name="medium",
        areal_density_per_um2=2.50,
        diameter_um=0.90,
        absorption_efficiency=0.50,
        sensitivity=0.184,
        threshold_hits=3,
        dye_yield_um2=1.20,
        cloud_sigma_um=1.8,
    ),
    CrystalPopulation(
        name="slow_fine",
        areal_density_per_um2=3.00,
        diameter_um=0.60,
        absorption_efficiency=0.50,
        sensitivity=0.050,
        threshold_hits=3,
        dye_yield_um2=0.60,
        cloud_sigma_um=1.3,
    ),
)

REMJETFREE_800 = FilmStock(
    name="remjetfree800",
    description=(
        "Idealised ISO 800 colour negative without an effective anti-halation "
        "underlayer: base reflections return almost unattenuated into the red layer."
    ),
    iso=800.0,
    layers=_three_layers(_REMJET_POPULATIONS, (1.0, 0.9, 0.8)),
    fog_fraction=0.0025,
    base_reflectance_rgb=(0.58, 0.55, 0.52),
    anti_halation_od=0.02,
    halation_sigma_ref_um=48.0,
    halation_sigma_dispersion=0.5,
)

# ---------------------------------------------------------------------------
# ISO 100 fine-grain negative
# ---------------------------------------------------------------------------

_FINE_POPULATIONS = (
    CrystalPopulation(
        name="fast_coarse",
        areal_density_per_um2=1.00,
        diameter_um=0.90,
        absorption_efficiency=0.50,
        sensitivity=0.450,
        threshold_hits=3,
        dye_yield_um2=0.85,
        cloud_sigma_um=1.6,
    ),
    CrystalPopulation(
        name="medium",
        areal_density_per_um2=5.00,
        diameter_um=0.65,
        absorption_efficiency=0.50,
        sensitivity=0.050,
        threshold_hits=3,
        dye_yield_um2=0.52,
        cloud_sigma_um=1.1,
    ),
    CrystalPopulation(
        name="slow_fine",
        areal_density_per_um2=7.00,
        diameter_um=0.45,
        absorption_efficiency=0.50,
        sensitivity=0.0115,
        threshold_hits=3,
        dye_yield_um2=0.28,
        cloud_sigma_um=0.8,
    ),
)

FINEGRAIN_100 = FilmStock(
    name="finegrain100",
    description=(
        "Idealised ISO 100 fine-grain colour negative: more, smaller crystals and "
        "a stronger anti-halation underlayer."
    ),
    iso=100.0,
    layers=_three_layers(_FINE_POPULATIONS, (0.6, 0.5, 0.45)),
    fog_fraction=0.0015,
    base_reflectance_rgb=(0.55, 0.50, 0.48),
    anti_halation_od=1.0,
    halation_sigma_ref_um=30.0,
    halation_sigma_dispersion=0.5,
)

STOCKS: dict[str, FilmStock] = {
    "generic400": GENERIC_400,
    "remjetfree800": REMJETFREE_800,
    "finegrain100": FINEGRAIN_100,
}


def get_stock(name: str) -> FilmStock:
    """Return a built-in stock by name, with a helpful error for typos."""
    try:
        return STOCKS[name]
    except KeyError as exc:
        available = ", ".join(sorted(STOCKS))
        raise KeyError(
            f"unknown stock {name!r}; available stocks: {available}"
        ) from exc
