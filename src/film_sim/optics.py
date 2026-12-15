"""Exposure optics: photons through the layers, forward scatter and halation.

No glow, bloom, light-leak or "film look" kernel is applied.  The only spatial
redistribution comes from (a) multiple scattering inside each emulsion layer
(a small Gaussian forward-scatter kernel) and (b) one diffuse reflection at
the base/backing that travels back up through the stack (halation).  The
strength and spectrum of both come from the stock's physical parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .config import LAYER_DYES, SimulationConfig
from .spectral import SpectralModel


@dataclass(frozen=True)
class ExposureResult:
    """Absorbed photon fluences per layer, in photons / um^2.

    Arrays are (3, height, width) in layer order Y, M, C (blue-, green- and
    red-sensitive layers).  ``total = direct + halation``.
    """

    direct: np.ndarray
    halation: np.ndarray
    total: np.ndarray

    def summary(self, model: SpectralModel) -> dict[str, object]:
        return {
            "layer_order": list(LAYER_DYES),
            "mean_absorbed_photons_per_um2": [
                float(np.mean(self.total[i])) for i in range(3)
            ],
            "mean_direct_fraction_of_total": [
                float(np.mean(self.direct[i]) / max(np.mean(self.total[i]), 1e-30))
                for i in range(3)
            ],
            "mean_halation_fraction_of_total": [
                float(np.mean(self.halation[i]) / max(np.mean(self.total[i]), 1e-30))
                for i in range(3)
            ],
            "base_reflected_fraction_rgb": model.base_reflected_fraction.tolist(),
        }


def incident_photons(rgb: np.ndarray, config: SimulationConfig) -> np.ndarray:
    """Convert scene-linear raw RGB to band photon exposure at the film plane.

    The conversion is a single global exposure calibration (film speed and
    optional exposure trim).  It never normalises, clips highlights, applies a
    tone curve or looks at image statistics.
    """
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"scene-linear RGB must have shape (H, W, 3); got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(
            "scene-linear raw input must be floating point (values are linear, not code values)"
        )
    arr64 = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr64)):
        raise ValueError("scene-linear raw input contains NaN or infinite values")
    if np.any(arr64 < 0):
        raise ValueError("scene-linear raw input contains negative values")
    return arr64 * config.film_plane_photons_per_raw_unit


def _blur(field: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 1e-3:
        return field
    return gaussian_filter(field, sigma=sigma_px, mode="reflect", truncate=4.0)


def compute_exposure(
    incident: np.ndarray,
    model: SpectralModel,
    config: SimulationConfig,
    pixel_pitch_um: float,
) -> ExposureResult:
    """Propagate incident band exposures through the physical emulsion stack."""
    if incident.ndim != 3 or incident.shape[2] != 3:
        raise ValueError(
            f"incident exposure must have shape (H, W, 3); got {incident.shape}"
        )
    h, w, _ = incident.shape
    stock = config.stock

    # Lateral spread of the base reflection for each exposing band.  This is
    # the physical origin of halation: photons that traverse the stack, bounce
    # off the base and are re-absorbed by a halide layer away from the source.
    halation_conv = np.empty((h, w, 3), dtype=np.float64)
    for c in range(3):
        sigma_px = model.halation_sigma_per_channel_um[c] / pixel_pitch_um
        halation_conv[:, :, c] = _blur(incident[:, :, c], sigma_px)

    direct = np.zeros((3, h, w), dtype=np.float64)
    halation = np.zeros((3, h, w), dtype=np.float64)

    for l_idx, layer in enumerate(stock.layers):
        fwd_sigma_px = layer.forward_scatter_sigma_um / pixel_pitch_um
        for c in range(3):
            a_down = model.direct_absorption[l_idx, c]
            if a_down > 0.0:
                direct[l_idx] += a_down * _blur(incident[:, :, c], fwd_sigma_px)
            a_up = model.halation_absorption[l_idx, c]
            if a_up > 0.0:
                halation[l_idx] += a_up * halation_conv[:, :, c]

    return ExposureResult(direct=direct, halation=halation, total=direct + halation)
