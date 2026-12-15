"""Silver-halide crystal statistics and their development into dye clouds.

Physical picture
----------------
Each layer is a three-dimensional suspension of crystals, represented at the
film plane as a Poisson point field for each population (fast/coarse, medium,
slow/fine).  A crystal of population k absorbs, on average, ``lambda_k``
photons during exposure.  Latent-image formation is a multi-hit process:
the crystal becomes developable only if at least ``threshold_hits`` photons
are absorbed, so

    p_k = P(Poisson(lambda_k) >= m_k) = gammainc(m_k, lambda_k).

A small exposure-independent fog probability is added.  Because independent
thinning of a Poisson field is again a Poisson field, the number of developed
crystals of population k in a microcell of area A is drawn exactly from

    K_k ~ Poisson(N_k * A * p_k).

Each developed crystal is a point source of dye: its dye cloud contributes an
integrated absorbance of ``dye_yield_um2`` and is spread by a normalised
Gaussian diffusion kernel.  Summing the clouds gives a decadic optical-density
field for that layer.  There is no grain texture and no noise overlay: every
density fluctuation is counting noise from finite crystals (plus fog).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from scipy.special import gammainc

from .config import LAYER_DYES, FilmStock, LayerSpec, SimulationConfig
from .optics import ExposureResult

LN10 = float(np.log(10.0))


@dataclass(frozen=True)
class DevelopmentResult:
    """Per-pixel output of crystal development.

    dye_density                  (H, W, 3) decadic optical density at peak, Y/M/C
    developed_crystals_per_um2   (H, W, 3) areal density of developed crystals
    stats                        per-layer / per-population audit numbers
    """

    dye_density: np.ndarray
    developed_crystals_per_um2: np.ndarray
    stats: dict[str, object]


def mean_effective_hits(
    E_abs: np.ndarray | float, layer: LayerSpec, pop_index: int
) -> np.ndarray:
    """Mean Poisson hits for crystals of population ``pop_index`` in ``layer``.

    ``E_abs`` is the absorbed photon fluence (photons / um^2) in the layer.
    Every absorbed photon is shared among populations in proportion to their
    total absorption cross-section, so a crystal of population k sees
    ``E_abs * sigma_k / tau_layer`` absorbed photons on average.  The
    population's relative sensitivity multiplies this count.
    """
    pop = layer.populations[pop_index]
    tau = layer.total_peak_cross_section_per_um2
    return (
        pop.sensitivity
        * pop.peak_absorption_cross_section_um2
        * np.asarray(E_abs)
        / tau
    )


def developability_probability(
    mean_hits: np.ndarray | float,
    threshold_hits: int,
    fog_fraction: float,
) -> np.ndarray:
    """Probability that a crystal is developed, including spontaneous fog.

    ``gammainc(m, lambda)`` is the regularised lower incomplete gamma
    function, equal to ``P(Poisson(lambda) >= m)`` for integer ``m >= 1``.
    """
    lam = np.maximum(np.asarray(mean_hits, dtype=np.float64), 0.0)
    latent = gammainc(float(threshold_hits), lam)
    p = fog_fraction + (1.0 - fog_fraction) * latent
    return np.clip(p, 0.0, 1.0)


def expected_population_probabilities(
    E_abs: np.ndarray | float, stock: FilmStock, layer_index: int
) -> np.ndarray:
    """Developed probabilities for all populations: shape (n_populations, ...)."""
    layer = stock.layers[layer_index]
    probs = []
    for k, pop in enumerate(layer.populations):
        lam = mean_effective_hits(E_abs, layer, k)
        probs.append(
            developability_probability(lam, pop.threshold_hits, stock.fog_fraction)
        )
    return np.stack(probs, axis=0)


def expected_dye_density(
    E_abs: np.ndarray | float, stock: FilmStock, layer_index: int
) -> np.ndarray:
    """Expected decadic dye density (noiseless limit) for a homogeneous layer."""
    layer = stock.layers[layer_index]
    probs = expected_population_probabilities(E_abs, stock, layer_index)
    total = np.zeros_like(np.asarray(E_abs, dtype=np.float64))
    for k, pop in enumerate(layer.populations):
        total = total + pop.areal_density_per_um2 * probs[k] * pop.dye_yield_um2
    return total / LN10


def expected_developed_density(
    E_abs: np.ndarray | float, stock: FilmStock, layer_index: int
) -> np.ndarray:
    """Expected developed crystal areal density (# / um^2), fog included."""
    layer = stock.layers[layer_index]
    probs = expected_population_probabilities(E_abs, stock, layer_index)
    total = np.zeros_like(np.asarray(E_abs, dtype=np.float64))
    for k, pop in enumerate(layer.populations):
        total = total + pop.areal_density_per_um2 * probs[k]
    return total


def characteristic_curve(
    stock: FilmStock,
    absorbed_photons_per_um2: np.ndarray,
    layer_index: int = 0,
) -> dict[str, np.ndarray]:
    """Noiseless D-log E curve of one layer for absorbed photon fluence values."""
    e = np.asarray(absorbed_photons_per_um2, dtype=np.float64)
    layer = stock.layers[layer_index]
    probs = expected_population_probabilities(e, stock, layer_index)
    fog_probs = expected_population_probabilities(0.0, stock, layer_index)
    developed_density = sum(
        pop.areal_density_per_um2 * probs[k] for k, pop in enumerate(layer.populations)
    )
    return {
        "absorbed_photons_per_um2": e,
        "dye_density": expected_dye_density(e, stock, layer_index),
        "fog_dye_density": np.full_like(
            e, float(expected_dye_density(0.0, stock, layer_index))
        ),
        "developed_fraction": developed_density / layer.total_crystal_density_per_um2,
        "population_probabilities": probs,
        "fog_population_probabilities": fog_probs,
    }


def upsample_exposure(field: np.ndarray, oversample: int) -> np.ndarray:
    """Bilinearly resample a layer's exposure onto the crystal micro-lattice."""
    arr = np.asarray(field, dtype=np.float32)
    if oversample == 1:
        return arr
    up = zoom(
        arr, zoom=oversample, order=1, mode="nearest", grid_mode=True, prefilter=False
    )
    return np.asarray(up, dtype=np.float32)


def downsample_micro(array_micro: np.ndarray, oversample: int) -> np.ndarray:
    """Area-average a micro-lattice field back to output pixels."""
    if oversample == 1:
        return np.asarray(array_micro, dtype=np.float32)
    h, w = array_micro.shape[0] // oversample, array_micro.shape[1] // oversample
    return array_micro.reshape(h, oversample, w, oversample).mean(
        axis=(1, 3), dtype=np.float32
    )


def _develop_layer_micro(
    E_abs_micro: np.ndarray,
    stock: FilmStock,
    layer_index: int,
    microcell_area_um2: float,
    microcell_pitch_um: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Develop one layer on the micro-lattice and return per-microcell fields."""
    layer = stock.layers[layer_index]
    dye_micro = np.zeros(E_abs_micro.shape, dtype=np.float32)
    developed_micro = np.zeros(E_abs_micro.shape, dtype=np.float32)
    n_cells = E_abs_micro.size
    total_area = n_cells * microcell_area_um2
    pop_stats: list[dict[str, object]] = []

    for k, pop in enumerate(layer.populations):
        lam = np.asarray(mean_effective_hits(E_abs_micro, layer, k), dtype=np.float64)
        p = developability_probability(
            lam, pop.threshold_hits, stock.fog_fraction
        ).astype(np.float32)
        expected_per_cell = (
            p * np.float32(pop.areal_density_per_um2 * microcell_area_um2)
        ).astype(np.float32)
        counts = rng.poisson(expected_per_cell).astype(np.float32, copy=False)

        developed_micro += counts
        if pop.dye_yield_um2 > 0.0:
            # counts * yield / (A * ln 10) is decadic optical density contributed
            # by the crystals in each microcell; diffusion spreads the cloud.
            weighted = counts * np.float32(
                pop.dye_yield_um2 / (microcell_area_um2 * LN10)
            )
            sigma_cells = pop.cloud_sigma_um / microcell_pitch_um
            if sigma_cells > 1e-3:
                weighted = gaussian_filter(
                    weighted, sigma=sigma_cells, mode="reflect", truncate=4.0
                )
            dye_micro += weighted

        mean_p = float(np.mean(p, dtype=np.float64))
        realized_density = float(np.sum(counts, dtype=np.float64)) / total_area
        pop_stats.append(
            {
                "name": pop.name,
                "crystals_per_um2": float(pop.areal_density_per_um2),
                "diameter_um": float(pop.diameter_um),
                "sensitivity": float(pop.sensitivity),
                "threshold_hits": int(pop.threshold_hits),
                "dye_yield_um2": float(pop.dye_yield_um2),
                "mean_developability_probability": mean_p,
                "mean_effective_hits": float(np.mean(lam, dtype=np.float64)),
                "expected_developed_crystals_per_um2": pop.areal_density_per_um2
                * mean_p,
                "realized_developed_crystals_per_um2": realized_density,
            }
        )

    # Convert integer counts to areal density (# / um^2) on the micro-lattice.
    developed_micro /= np.float32(microcell_area_um2)
    stats: dict[str, object] = {
        "dye": layer.dye,
        "crystal_populations": pop_stats,
        "expected_developed_fraction": float(
            sum(s["expected_developed_crystals_per_um2"] for s in pop_stats)  # type: ignore[misc]
            / layer.total_crystal_density_per_um2
        ),
        "realized_developed_fraction": float(
            sum(s["realized_developed_crystals_per_um2"] for s in pop_stats)  # type: ignore[misc]
            / layer.total_crystal_density_per_um2
        ),
    }
    return dye_micro, developed_micro, stats


def develop_layers(
    exposures: ExposureResult,
    stock: FilmStock,
    config: SimulationConfig,
    pixel_pitch_um: float,
    rng: np.random.Generator,
) -> DevelopmentResult:
    """Simulate crystal development and dye-cloud formation in all three layers.

    Exposures are bilinearly sampled onto a micro-lattice that is
    ``oversample`` times finer than the output in each axis.  Each microcell is
    therefore below one output pixel; dye density is area-averaged back to the
    output grid only after clouds have diffused.  This keeps granularity tied
    to the physical crystal density and pixel area.
    """
    total = exposures.total
    if total.ndim != 3 or total.shape[0] != 3:
        raise ValueError(
            f"layer exposures must have shape (3, H, W); got {total.shape}"
        )
    _, h, w = total.shape
    os_factor = int(config.oversample)
    micro_pitch = pixel_pitch_um / os_factor
    micro_area = micro_pitch * micro_pitch

    dye_out = np.empty((h, w, 3), dtype=np.float32)
    developed_out = np.empty((h, w, 3), dtype=np.float32)
    layer_stats: dict[str, object] = {}

    for l_idx, layer in enumerate(stock.layers):
        e_micro = upsample_exposure(total[l_idx], os_factor)
        dye_micro, developed_micro, stats = _develop_layer_micro(
            e_micro, stock, l_idx, micro_area, micro_pitch, rng
        )
        dye_out[:, :, l_idx] = downsample_micro(dye_micro, os_factor)
        developed_out[:, :, l_idx] = downsample_micro(developed_micro, os_factor)
        stats["mean_dye_density"] = float(
            np.mean(dye_out[:, :, l_idx], dtype=np.float64)
        )
        stats["max_dye_density"] = float(np.max(dye_out[:, :, l_idx]))
        stats["mean_developed_crystals_per_um2"] = float(
            np.mean(developed_out[:, :, l_idx], dtype=np.float64)
        )
        layer_stats[layer.dye] = stats
        del e_micro, dye_micro, developed_micro

    return DevelopmentResult(
        dye_density=dye_out,
        developed_crystals_per_um2=developed_out,
        stats={
            "layer_order": list(LAYER_DYES),
            "oversample": os_factor,
            "microcell_pitch_um": micro_pitch,
            "microcell_area_um2": micro_area,
            "layers": layer_stats,
        },
    )
