"""Spectral optics of the emulsion stack.

Everything here is evaluated on a wavelength grid so that the exposing bands,
halide sensitization, yellow filter, base/anti-halation optics, orange mask,
dyes and scanner response all share one physical description.  The result is
:class:`SpectralModel`, which the optics, development and scanning stages use.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    CHANNEL_ORDER,
    LAYER_DYES,
    LAYER_RECORD_CHANNEL,
    FilmStock,
    SpectralConfig,
)

# Scanner channel geometry (RGB order).  The scanner is an ideal broadband
# transmission densitometer, not a creative "film look" stage.
SCANNER_CENTERS_RGB_NM: tuple[float, float, float] = (650.0, 550.0, 450.0)
SCANNER_FWHM_RGB_NM: tuple[float, float, float] = (50.0, 45.0, 55.0)
SCANNER_ILLUMINANT_K: float = 5500.0


@dataclass(frozen=True)
class SpectralModel:
    """Wavelength-resolved film stack and its band-integrated coefficients.

    Array conventions
    -----------------
    band_profiles            (3, L)  exposing bands,   channel order R, G, B
    layer_profiles           (3, L)  halide sensitization (peak 1), layer order Y, M, C
    optical_depth            (3, L)  layer optical depth tau_l(lambda)
    dye_spectra              (3, L)  Y, M, C dye absorption spectra (peak 1)
    scanner_response         (3, L)  scanner R, G, B response * illuminant (integral 1)
    direct_absorption        (3, 3)  [layer Y,M,C, channel R,G,B]
    halation_absorption      (3, 3)  [layer Y,M,C, channel R,G,B] after one base bounce
    """

    lam_nm: np.ndarray
    weights_nm: np.ndarray
    band_profiles: np.ndarray
    layer_profiles: np.ndarray
    optical_depth: np.ndarray
    filter_transmission: np.ndarray
    mask_density: np.ndarray
    base_reflectance: np.ndarray
    effective_base_reflectance: np.ndarray
    halation_sigma_per_wavelength_um: np.ndarray
    dye_spectra: np.ndarray
    scanner_response: np.ndarray
    scanner_dye_weights: np.ndarray
    record_centers_nm: np.ndarray
    tau_peak: np.ndarray
    direct_absorption: np.ndarray
    base_reflected_fraction: np.ndarray
    halation_absorption: np.ndarray
    halation_sigma_per_channel_um: np.ndarray
    band_effective_wavelength_nm: np.ndarray

    def describe(self) -> dict[str, object]:
        """JSON-friendly summary used in manifests."""
        return {
            "wavelength_grid_nm": [
                float(self.lam_nm[0]),
                float(self.lam_nm[-1]),
                float(self.lam_nm[1] - self.lam_nm[0]),
            ],
            "channel_order": list(CHANNEL_ORDER),
            "layer_order": list(LAYER_DYES),
            "record_centers_rgb_nm": [float(v) for v in self.record_centers_nm],
            "layer_peak_optical_depth": [float(v) for v in self.tau_peak],
            "direct_absorption_layer_by_rgb_channel": self.direct_absorption.tolist(),
            "base_reflected_fraction_rgb": self.base_reflected_fraction.tolist(),
            "halation_absorption_layer_by_rgb_channel": self.halation_absorption.tolist(),
            "halation_sigma_rgb_um": [
                float(v) for v in self.halation_sigma_per_channel_um
            ],
            "halation_effective_wavelength_rgb_nm": [
                float(v) for v in self.band_effective_wavelength_nm
            ],
            "base_reflectance_rgb_control": [
                float(np.interp(wl, self.lam_nm, self.base_reflectance))
                for wl in (650.0, 550.0, 450.0)
            ],
            "effective_base_reflectance_rgb_control": [
                float(np.interp(wl, self.lam_nm, self.effective_base_reflectance))
                for wl in (650.0, 550.0, 450.0)
            ],
            "note": "Matrices are indexed [layer (Y,M,C), channel (R,G,B)].",
        }


def wavelength_grid(cfg: SpectralConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return wavelengths in nm and trapezoidal integration weights."""
    n = round((cfg.lambda_max_nm - cfg.lambda_min_nm) / cfg.step_nm) + 1
    lam = np.linspace(cfg.lambda_min_nm, cfg.lambda_max_nm, n, dtype=np.float64)
    weights = np.empty_like(lam)
    dx = np.diff(lam)
    weights[0] = dx[0] / 2.0
    weights[-1] = dx[-1] / 2.0
    weights[1:-1] = (dx[:-1] + dx[1:]) / 2.0
    return lam, weights


def gaussian_band(lam: np.ndarray, center_nm: float, fwhm_nm: float) -> np.ndarray:
    """Peak-normalised Gaussian band."""
    sigma = fwhm_nm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return np.exp(-0.5 * ((lam - center_nm) / sigma) ** 2)


def _trapezoid(y: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(y * weights))


def _planck_relative(lam_nm: np.ndarray, temperature_k: float) -> np.ndarray:
    """Planck spectral radiance, normalised to its maximum (arbitrary units)."""
    lam_m = lam_nm * 1e-9
    h = 6.62607015e-34
    c = 2.99792458e8
    k_b = 1.380649e-23
    radiance = (2.0 * h * c**2 / lam_m**5) / np.expm1(
        h * c / (lam_m * k_b * temperature_k)
    )
    return radiance / np.max(radiance)


def dye_spectra(lam: np.ndarray) -> np.ndarray:
    """Idealised absorption spectra of the three image dyes (Y, M, C), peak 1.

    * Yellow absorbs mainly blue (~445 nm).
    * Magenta absorbs green (~545 nm) with its characteristic blue unwanted
      absorption (~430 nm).
    * Cyan absorbs red (~678 nm) with green and blue unwanted absorptions.
    """
    g = gaussian_band
    yellow = 1.00 * g(lam, 445.0, 55.0) + 0.035 * g(lam, 560.0, 70.0)
    magenta = (
        0.92 * g(lam, 545.0, 42.0)
        + 0.32 * g(lam, 430.0, 55.0)
        + 0.04 * g(lam, 650.0, 60.0)
    )
    cyan = (
        1.00 * g(lam, 678.0, 55.0)
        + 0.25 * g(lam, 540.0, 48.0)
        + 0.10 * g(lam, 430.0, 65.0)
    )
    spectra = np.vstack([yellow, magenta, cyan])
    return spectra / np.max(spectra, axis=1, keepdims=True)


def filter_transmission(lam: np.ndarray, stock: FilmStock) -> np.ndarray:
    """Transmittance of the yellow filter layer below the blue-sensitive layer.

    It is a short-wavelength absorber: optical depth falls smoothly from
    ``filter_tau_peak`` below ``filter_cutoff_nm`` to zero in the green.
    """
    x = np.clip((lam - stock.filter_cutoff_nm) / stock.filter_width_nm, -60.0, 60.0)
    tau = stock.filter_tau_peak / (1.0 + np.exp(x))
    return 10.0 ** (-tau)


def mask_optical_density(lam: np.ndarray, stock: FilmStock) -> np.ndarray:
    """Decadic optical density of support + orange mask in unexposed film."""
    x = np.clip((lam - stock.mask_cutoff_nm) / stock.mask_width_nm, -60.0, 60.0)
    return stock.support_density + stock.mask_peak_density / (1.0 + np.exp(x))


def base_reflectance_spectrum(lam: np.ndarray, stock: FilmStock) -> np.ndarray:
    """Diffuse base reflectance interpolated from R, G, B control values.

    The stock stores reflectance in RGB order.  The control wavelengths are
    the scanner/record band centres 650, 550, 450 nm.
    """
    r, g, b = stock.base_reflectance_rgb
    return np.interp(lam, [450.0, 550.0, 650.0], [b, g, r])


def halation_sigma_spectrum(lam: np.ndarray, stock: FilmStock) -> np.ndarray:
    """Base-scatter radius versus wavelength (um)."""
    return (
        stock.halation_sigma_ref_um
        * (np.maximum(lam, 200.0) / 650.0) ** stock.halation_sigma_dispersion
    )


def scanner_response(lam: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Scanner R, G, B response times a 5500 K illuminant; each row integrates to 1."""
    illuminant = _planck_relative(lam, SCANNER_ILLUMINANT_K)
    resp = np.vstack(
        [
            illuminant * gaussian_band(lam, c, f)
            for c, f in zip(SCANNER_CENTERS_RGB_NM, SCANNER_FWHM_RGB_NM)
        ]
    )
    resp /= np.sum(resp * weights[None, :], axis=1, keepdims=True)
    return resp


def build_spectral_model(stock: FilmStock, cfg: SpectralConfig) -> SpectralModel:
    """Build the complete wavelength-resolved model and band-integrated matrices."""
    lam, weights = wavelength_grid(cfg)

    # Exposing band profiles: unit integral over wavelength for each channel.
    band_profiles = np.empty((3, lam.size), dtype=np.float64)
    for c in range(3):
        shape = gaussian_band(lam, cfg.record_centers_nm[c], cfg.record_fwhm_nm[c])
        band_profiles[c] = shape / _trapezoid(shape, weights)

    # Each halide layer is sensitised across the same band as its raw channel.
    layer_profiles = np.empty((3, lam.size), dtype=np.float64)
    tau_peak = np.empty(3, dtype=np.float64)
    optical_depth = np.empty((3, lam.size), dtype=np.float64)
    for l_idx, layer in enumerate(stock.layers):
        channel = LAYER_RECORD_CHANNEL[l_idx]
        layer_profiles[l_idx] = gaussian_band(
            lam, cfg.record_centers_nm[channel], cfg.record_fwhm_nm[channel]
        )
        tau_peak[l_idx] = layer.total_peak_cross_section_per_um2
        optical_depth[l_idx] = tau_peak[l_idx] * layer_profiles[l_idx]

    yf_t = filter_transmission(lam, stock)
    dense = mask_optical_density(lam, stock)
    r_base = base_reflectance_spectrum(lam, stock)
    r_eff = r_base * (10.0 ** (-stock.anti_halation_od))
    support_pass = 10.0 ** (-stock.support_density)
    sigma_lam = halation_sigma_spectrum(lam, stock)
    dyes = dye_spectra(lam)
    scan_resp = scanner_response(lam, weights)

    tau_total = np.sum(optical_depth, axis=0)
    # Transmission through every halide layer and the yellow filter to the base.
    to_base = np.exp(-tau_total) * yf_t

    direct = np.zeros((3, 3), dtype=np.float64)
    base_reflected = np.zeros(3, dtype=np.float64)
    halation_abs = np.zeros((3, 3), dtype=np.float64)
    hal_sigma_c = np.zeros(3, dtype=np.float64)
    hal_lam_c = np.zeros(3, dtype=np.float64)

    for c in range(3):
        s = band_profiles[c]
        e_above = np.ones_like(lam)
        for l_idx in range(3):
            # Layer 0 is above the yellow filter; layers 1 and 2 are below it.
            enter = s * e_above * (yf_t if l_idx >= 1 else 1.0)
            direct[l_idx, c] = _trapezoid(
                enter * (1.0 - np.exp(-optical_depth[l_idx])), weights
            )
            e_above = e_above * np.exp(-optical_depth[l_idx])

        # One diffuse bounce at the base/backing.  The reflected spectrum
        # starts up through the red layer (index 2) first.
        w0 = s * to_base * support_pass * r_eff
        reflected = _trapezoid(w0, weights)
        base_reflected[c] = reflected
        if reflected > 0:
            hal_lam_c[c] = _trapezoid(w0 * lam, weights) / reflected
            hal_sigma_c[c] = np.sqrt(
                max(_trapezoid(w0 * sigma_lam**2, weights) / reflected, 0.0)
            )
        else:
            hal_lam_c[c] = cfg.record_centers_nm[c]
            hal_sigma_c[c] = (
                stock.halation_sigma_ref_um
                * (cfg.record_centers_nm[c] / 650.0) ** stock.halation_sigma_dispersion
            )

        # Upward path: red layer (2) -> green layer (1) -> yellow filter -> blue layer (0).
        w_up = w0.copy()
        for l_idx in (2, 1, 0):
            halation_abs[l_idx, c] = _trapezoid(
                w_up * (1.0 - np.exp(-optical_depth[l_idx])), weights
            )
            w_up = w_up * np.exp(-optical_depth[l_idx])
            if l_idx == 1:
                w_up = w_up * yf_t

    # Linearised scanner dye crosstalk weights at zero dye density:
    # weight[c, d] = weighted mean of dye spectrum d under scanner channel c
    # through the mask.  Used only by the fixed negative inverter.
    scanner_dye_weights = np.empty((3, 3), dtype=np.float64)
    for c in range(3):
        denom = _trapezoid(scan_resp[c] * 10.0 ** (-dense), weights)
        for d_idx in range(3):
            scanner_dye_weights[c, d_idx] = (
                _trapezoid(scan_resp[c] * 10.0 ** (-dense) * dyes[d_idx], weights)
                / denom
            )

    return SpectralModel(
        lam_nm=lam,
        weights_nm=weights,
        band_profiles=band_profiles,
        layer_profiles=layer_profiles,
        optical_depth=optical_depth,
        filter_transmission=yf_t,
        mask_density=dense,
        base_reflectance=r_base,
        effective_base_reflectance=r_eff,
        halation_sigma_per_wavelength_um=sigma_lam,
        dye_spectra=dyes,
        scanner_response=scan_resp,
        scanner_dye_weights=scanner_dye_weights,
        record_centers_nm=np.asarray(cfg.record_centers_nm, dtype=np.float64),
        tau_peak=tau_peak,
        direct_absorption=direct,
        base_reflected_fraction=base_reflected,
        halation_absorption=halation_abs,
        halation_sigma_per_channel_um=hal_sigma_c,
        band_effective_wavelength_nm=hal_lam_c,
    )
