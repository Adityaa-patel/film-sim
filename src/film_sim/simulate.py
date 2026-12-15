"""End-to-end simulation orchestration and provenance manifest."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ._version import __version__
from .config import SimulationConfig
from .crystals import DevelopmentResult, develop_layers
from .optics import ExposureResult, compute_exposure, incident_photons
from .scan import (
    InversionResult,
    invert_negative,
    scan_summary,
    scanner_density,
    scanner_raw_linear,
)
from .spectral import SpectralModel, build_spectral_model

INVARIANTS = [
    "No grain texture, noise overlay, halation LUT, bloom, glow or filter effect is applied.",
    "Granularity is counting noise from a Poisson field of finite silver-halide crystals.",
    "Halation is light that crossed the stack, reflected diffusely from the base/backing and was re-absorbed in the halide layers.",
    "Scene-linear raw values are never clipped, auto-exposed, auto-white-balanced, denoised, sharpened or tone-mapped.",
    "The raw negative is linear scanner transmittance through the processed dye clouds, orange mask and support.",
    "The optional inverted positive uses one fixed print-contrast curve and one stock-level dye-unmixing matrix; it uses no per-image statistics.",
]


@dataclass
class SimulationResult:
    """Complete output of one simulation, with the raw arrays kept accessible."""

    raw_linear: (
        np.ndarray
    )  # (H, W, 3) float32, scanner RGB transmittance incl. mask/support
    status_density: np.ndarray  # (H, W, 3) float32, decadic scanner density
    dye_density_ymc: np.ndarray  # (H, W, 3) float32, ground-truth layer dye density
    developed_crystals_per_um2: (
        np.ndarray
    )  # (H, W, 3) float32, developed crystal areal density
    exposure: ExposureResult
    development: DevelopmentResult
    inversion: InversionResult | None
    config: SimulationConfig
    pixel_pitch_um: float
    spectral_model: SpectralModel
    manifest: dict[str, Any]


def to_jsonable(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays and Paths to JSON-safe values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def stock_description(config: SimulationConfig) -> dict[str, Any]:
    stock = config.stock
    return {
        "name": stock.name,
        "description": stock.description,
        "iso": stock.iso,
        "layers_top_to_bottom": [
            {
                **asdict(layer),
                "populations": [asdict(p) for p in layer.populations],
                "peak_optical_depth": layer.total_peak_cross_section_per_um2,
                "total_crystal_density_per_um2": layer.total_crystal_density_per_um2,
            }
            for layer in stock.layers
        ],
        "fog_fraction": stock.fog_fraction,
        "yellow_filter_tau_peak": stock.filter_tau_peak,
        "yellow_filter_cutoff_nm": stock.filter_cutoff_nm,
        "yellow_filter_width_nm": stock.filter_width_nm,
        "base_reflectance_rgb": stock.base_reflectance_rgb,
        "anti_halation_od": stock.anti_halation_od,
        "halation_sigma_ref_um": stock.halation_sigma_ref_um,
        "halation_sigma_dispersion": stock.halation_sigma_dispersion,
        "support_density": stock.support_density,
        "mask_peak_density": stock.mask_peak_density,
        "mask_cutoff_nm": stock.mask_cutoff_nm,
        "mask_width_nm": stock.mask_width_nm,
    }


def simulate(
    rgb: np.ndarray,
    config: SimulationConfig,
    *,
    source_metadata: dict[str, Any] | None = None,
) -> SimulationResult:
    """Expose, develop, dye-couple and scan a scene-linear RGB raw frame.

    Parameters
    ----------
    rgb : ndarray, shape (H, W, 3), floating point
        Scene-linear raw values.  0.18 is mid-grey; highlights may exceed 1.
    config : SimulationConfig
        Stock, spectral bands, format, exposure trim, seed and micro-lattice
        oversampling.  The ``inverted`` flag only adds the optional positive
        rendering; it never changes the negative physics.
    source_metadata : dict, optional
        JSON-friendly provenance for the input frame.
    """
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"scene-linear RGB must have shape (H, W, 3); got {arr.shape}")
    h, w, _ = arr.shape
    if h < 1 or w < 1:
        raise ValueError("scene-linear RGB must not be empty")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(
            "scene-linear raw input must be floating point (linear light, not integer code values)"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("scene-linear raw input contains NaN or infinite values")
    if np.any(arr < 0):
        raise ValueError("scene-linear raw input contains negative values")

    pixel_pitch_um = config.format.pixel_pitch_um(h, w)
    covered_w_mm, covered_h_mm = config.format.covered_mm(h, w)
    model = build_spectral_model(config.stock, config.spectral)

    incident = incident_photons(arr, config)
    exposure = compute_exposure(incident, model, config, pixel_pitch_um)
    rng = np.random.default_rng(config.seed)
    development = develop_layers(exposure, config.stock, config, pixel_pitch_um, rng)

    raw = scanner_raw_linear(development.dye_density, model)
    density = scanner_density(raw).astype(np.float32)

    inversion: InversionResult | None = None
    if config.inverted:
        inversion = invert_negative(raw, model)

    manifest: dict[str, Any] = {
        "schema": "film-sim.manifest.v2",
        "film_sim_version": __version__,
        "created_utc": datetime.now(UTC).isoformat(),
        "conventions": {
            "array_channel_order": ["R", "G", "B"],
            "dye_and_layer_order": ["yellow", "magenta", "cyan"],
            "layer_record_channels": {"yellow": "B", "magenta": "G", "cyan": "R"},
            "raw_units": "scene-linear; 0.18 = mid-grey; values above 1.0 = highlights",
            "length_units": "micrometres unless suffixed _mm or _nm",
        },
        "stock": stock_description(config),
        "geometry": {
            "format": config.format.name,
            "image_area_mm": [
                config.format.image_width_mm,
                config.format.image_height_mm,
            ],
            "strip_width_mm": config.format.strip_width_mm,
            "height_px": h,
            "width_px": w,
            "pixel_pitch_um": pixel_pitch_um,
            "covered_width_mm": covered_w_mm,
            "covered_height_mm": covered_h_mm,
            "microcell_pitch_um": pixel_pitch_um / config.oversample,
        },
        "simulation": {
            "seed": config.seed,
            "oversample": config.oversample,
            "exposure_stops": config.exposure_stops,
            "inverted": config.inverted,
            "film_plane_photons_per_raw_unit": config.film_plane_photons_per_raw_unit,
        },
        "spectral": model.describe(),
        "optics": exposure.summary(model),
        "development": development.stats,
        "scan": scan_summary(raw, model),
        "invariants": INVARIANTS,
        "source": to_jsonable(source_metadata or {}),
    }

    if inversion is not None:
        manifest["inversion"] = {
            "method": "fixed print-curve inversion with stock-level dye unmixing",
            "print_contrast": inversion.print_contrast,
            "white_density": inversion.white_density,
            "formula": "positive_linear = clip(complementary_dye_density / white_density, 0, 1) ** print_contrast",
            "reference_dye_density_ymc": list(inversion.reference_dye_density_ymc),
            "unmixing_matrix": inversion.unmixing_matrix.tolist(),
            "positive_linear_min": float(inversion.positive_linear.min()),
            "positive_linear_mean": float(inversion.positive_linear.mean()),
            "positive_linear_max": float(inversion.positive_linear.max()),
            "auto_exposure": False,
            "auto_white_balance": False,
        }

    return SimulationResult(
        raw_linear=raw,
        status_density=density,
        dye_density_ymc=development.dye_density,
        developed_crystals_per_um2=development.developed_crystals_per_um2,
        exposure=exposure,
        development=development,
        inversion=inversion,
        config=config,
        pixel_pitch_um=pixel_pitch_um,
        spectral_model=model,
        manifest=to_jsonable(manifest),
    )
