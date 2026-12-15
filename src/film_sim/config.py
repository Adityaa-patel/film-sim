"""Immutable configuration objects for film-sim.

Conventions used throughout the package
----------------------------------------
* Image arrays are ``(height, width, 3)`` in **R, G, B** channel order.
* Emulsion layers are stored top-to-bottom: blue-sensitive (yellow dye),
  green-sensitive (magenta dye), red-sensitive (cyan dye).  Internal dye
  arrays therefore use the order **Y, M, C**.
* Lengths are micrometres unless a field name says otherwise.
* Raw scene values are linear.  ``0.18`` is mid-grey; values above 1.0 are
  valid highlight values and are never clipped by the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import isfinite, log, sqrt
from typing import Literal

_MAX_SPECTRAL_SAMPLES = 2001

CHANNEL_ORDER: tuple[str, str, str] = ("R", "G", "B")
LAYER_DYES: tuple[str, str, str] = ("yellow", "magenta", "cyan")
LAYER_RECORD_CHANNEL: tuple[int, int, int] = (2, 1, 0)  # B, G, R

# Standard record centres (R, G, B) and the blue-longer preset, which moves
# the blue record past red (700 nm > 650 nm).  Input channel identities stay
# the same; the spectral band and its matching halide layer move together.
STANDARD_RECORD_CENTERS_RGB_NM: tuple[float, float, float] = (650.0, 550.0, 450.0)
BLUE_LONGER_CENTERS_RGB_NM: tuple[float, float, float] = (650.0, 550.0, 700.0)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class CrystalPopulation:
    """One halide-crystal population (a fast, medium or slow emulsion class).

    The crystal field is a Poisson point process with areal density
    ``areal_density_per_um2``.  Absorption cross-section at the peak of the
    layer's sensitization band is ``q * pi * d^2 / 4`` (geometric optics with
    peak absorption efficiency ``q``).  A crystal becomes developable when a
    Poisson-distributed number of absorbed photons reaches ``threshold_hits``.
    ``sensitivity`` is the relative latent-image yield of the population and
    ``dye_yield_um2`` is the integrated absorbance cross-section of the dye
    cloud left behind by one developed crystal.
    """

    name: str
    areal_density_per_um2: float
    diameter_um: float
    absorption_efficiency: float
    sensitivity: float
    threshold_hits: int
    dye_yield_um2: float
    cloud_sigma_um: float

    def __post_init__(self) -> None:
        _require(self.name != "", "crystal population name must not be empty")
        numeric = (
            ("areal_density_per_um2", self.areal_density_per_um2),
            ("diameter_um", self.diameter_um),
            ("absorption_efficiency", self.absorption_efficiency),
            ("sensitivity", self.sensitivity),
            ("dye_yield_um2", self.dye_yield_um2),
            ("cloud_sigma_um", self.cloud_sigma_um),
        )
        _require(
            all(isfinite(float(value)) for _, value in numeric),
            f"{self.name}: numeric parameters must be finite",
        )
        _require(self.areal_density_per_um2 > 0, f"{self.name}: density must be > 0")
        _require(self.diameter_um > 0, f"{self.name}: diameter must be > 0")
        _require(
            0 < self.absorption_efficiency <= 1,
            f"{self.name}: absorption_efficiency must be in (0, 1]",
        )
        _require(self.sensitivity > 0, f"{self.name}: sensitivity must be > 0")
        _require(
            isinstance(self.threshold_hits, int)
            and not isinstance(self.threshold_hits, bool)
            and self.threshold_hits >= 1,
            f"{self.name}: threshold_hits must be an integer >= 1",
        )
        _require(self.dye_yield_um2 >= 0, f"{self.name}: dye_yield_um2 must be >= 0")
        _require(self.cloud_sigma_um >= 0, f"{self.name}: cloud_sigma_um must be >= 0")

    @property
    def geometric_cross_section_um2(self) -> float:
        """Projected area of an equivalent sphere."""
        return 3.141592653589793 * self.diameter_um**2 / 4.0

    @property
    def peak_absorption_cross_section_um2(self) -> float:
        """Absorption cross-section at the peak of the sensitization band."""
        return self.geometric_cross_section_um2 * self.absorption_efficiency


@dataclass(frozen=True)
class LayerSpec:
    """A colour-forming emulsion layer.

    ``record_channel`` is the index (R=0, G=1, B=2) of the raw channel that
    exposes this layer.  Layer order in :class:`FilmStock` is top-to-bottom and
    is validated to be yellow, magenta, cyan.
    """

    dye: Literal["yellow", "magenta", "cyan"]
    record_channel: Literal[0, 1, 2]
    populations: tuple[CrystalPopulation, ...]
    forward_scatter_sigma_um: float = 0.8

    def __post_init__(self) -> None:
        _require(
            len(self.populations) > 0, f"{self.dye}: at least one population required"
        )
        _require(
            isfinite(self.forward_scatter_sigma_um)
            and self.forward_scatter_sigma_um >= 0,
            f"{self.dye}: forward_scatter_sigma_um must be finite and >= 0",
        )
        names = [p.name for p in self.populations]
        _require(
            len(names) == len(set(names)),
            f"{self.dye}: population names must be unique",
        )

    @property
    def total_crystal_density_per_um2(self) -> float:
        return sum(p.areal_density_per_um2 for p in self.populations)

    @property
    def total_peak_cross_section_per_um2(self) -> float:
        """Peak optical depth of the layer (sum of N_k * sigma_k)."""
        return sum(
            p.areal_density_per_um2 * p.peak_absorption_cross_section_um2
            for p in self.populations
        )

    def absorption_share(self, population_index: int) -> float:
        """Fraction of photons absorbed in this layer that hit population k."""
        tau = self.total_peak_cross_section_per_um2
        p = self.populations[population_index]
        return p.areal_density_per_um2 * p.peak_absorption_cross_section_um2 / tau


@dataclass(frozen=True)
class FilmFormat:
    """Physical frame geometry.

    A 35 mm still-camera frame is 36 mm along the strip by 24 mm across it.
    Input pixels are square.  The image is fitted (without cropping or
    stretching) inside the 36 x 24 mm image area; a 3:2 image fills it exactly.
    """

    name: str = "35mm"
    image_width_mm: float = 36.0
    image_height_mm: float = 24.0
    strip_width_mm: float = 35.0

    def __post_init__(self) -> None:
        _require(
            all(
                isfinite(float(v))
                for v in (
                    self.image_width_mm,
                    self.image_height_mm,
                    self.strip_width_mm,
                )
            )
            and self.image_width_mm > 0
            and self.image_height_mm > 0,
            "frame dimensions must be finite and > 0",
        )
        _require(self.strip_width_mm > 0, "strip width must be > 0")

    def pixel_pitch_um(self, height: int, width: int) -> float:
        """Square pixel pitch when fitted inside the 36 x 24 mm image area."""
        _require(height > 0 and width > 0, "image dimensions must be > 0")
        width_limited = self.image_width_mm * 1000.0 / width
        height_limited = self.image_height_mm * 1000.0 / height
        return float(min(width_limited, height_limited))

    def covered_mm(self, height: int, width: int) -> tuple[float, float]:
        pitch = self.pixel_pitch_um(height, width)
        return width * pitch / 1000.0, height * pitch / 1000.0


@dataclass(frozen=True)
class FilmStock:
    """A complete colour-negative stock model.

    The default parameters describe an idealised ISO 400 colour negative, not
    a measured profile of any product.  ``base_reflectance_rgb`` is the diffuse
    reflectance of the base/backing *before* the anti-halation underlayer,
    whose double-pass optical density is ``anti_halation_od``.
    """

    name: str
    description: str
    iso: float
    layers: tuple[LayerSpec, LayerSpec, LayerSpec]
    fog_fraction: float = 0.002
    # Yellow filter layer between the blue- and green-sensitive layers.
    filter_tau_peak: float = 2.2
    filter_cutoff_nm: float = 495.0
    filter_width_nm: float = 12.0
    # Base and halation.
    base_reflectance_rgb: tuple[float, float, float] = (0.55, 0.50, 0.48)
    anti_halation_od: float = 0.55
    halation_sigma_ref_um: float = 40.0
    halation_sigma_dispersion: float = 0.5
    # Support (base) density and orange mask.
    support_density: float = 0.05
    mask_peak_density: float = 0.95
    mask_cutoff_nm: float = 505.0
    mask_width_nm: float = 45.0

    def __post_init__(self) -> None:
        _require(len(self.layers) == 3, "a colour negative needs exactly three layers")
        _require(
            tuple(layer.dye for layer in self.layers) == LAYER_DYES,
            f"layers must be ordered {LAYER_DYES} (top to bottom)",
        )
        _require(
            tuple(layer.record_channel for layer in self.layers)
            == LAYER_RECORD_CHANNEL,
            "layer record channels must be B, G, R for yellow, magenta, cyan layers",
        )
        numeric = (
            ("iso", self.iso),
            ("fog_fraction", self.fog_fraction),
            ("filter_tau_peak", self.filter_tau_peak),
            ("filter_cutoff_nm", self.filter_cutoff_nm),
            ("filter_width_nm", self.filter_width_nm),
            ("anti_halation_od", self.anti_halation_od),
            ("halation_sigma_ref_um", self.halation_sigma_ref_um),
            ("halation_sigma_dispersion", self.halation_sigma_dispersion),
            ("support_density", self.support_density),
            ("mask_peak_density", self.mask_peak_density),
            ("mask_cutoff_nm", self.mask_cutoff_nm),
            ("mask_width_nm", self.mask_width_nm),
        )
        _require(
            all(isfinite(float(value)) for _, value in numeric)
            and len(self.base_reflectance_rgb) == 3
            and all(isfinite(float(v)) for v in self.base_reflectance_rgb),
            "stock parameters must be finite",
        )
        _require(self.iso > 0, "iso must be > 0")
        _require(0 <= self.fog_fraction < 1, "fog_fraction must be in [0, 1)")
        _require(
            self.filter_tau_peak >= 0 and self.filter_width_nm > 0,
            "invalid yellow-filter parameters",
        )
        _require(
            len(self.base_reflectance_rgb) == 3
            and all(0 <= v <= 1 for v in self.base_reflectance_rgb),
            "base_reflectance_rgb must contain three values in [0, 1]",
        )
        _require(self.anti_halation_od >= 0, "anti_halation_od must be >= 0")
        _require(self.halation_sigma_ref_um >= 0, "halation_sigma_ref_um must be >= 0")
        _require(
            self.halation_sigma_dispersion >= 0,
            "halation_sigma_dispersion must be >= 0",
        )
        _require(self.support_density >= 0, "support_density must be >= 0")
        _require(self.mask_peak_density >= 0, "mask_peak_density must be >= 0")
        _require(self.mask_width_nm > 0, "mask_width_nm must be > 0")

    @property
    def effective_base_reflectance_rgb(self) -> tuple[float, float, float]:
        """Diffuse base reflectance after attenuation by the anti-halation layer."""
        ah = 10.0 ** (-self.anti_halation_od)
        return tuple(v * ah for v in self.base_reflectance_rgb)  # type: ignore[return-value]


@dataclass(frozen=True)
class SpectralConfig:
    """Spectral bands for the three raw channels, in R, G, B order."""

    lambda_min_nm: float = 360.0
    lambda_max_nm: float = 780.0
    step_nm: float = 5.0
    record_centers_nm: tuple[float, float, float] = STANDARD_RECORD_CENTERS_RGB_NM
    record_fwhm_nm: tuple[float, float, float] = (50.0, 45.0, 55.0)

    def __post_init__(self) -> None:
        bounds = (self.lambda_min_nm, self.lambda_max_nm, self.step_nm)
        _require(
            all(isfinite(float(v)) for v in bounds),
            "wavelength bounds and step_nm must be finite",
        )
        _require(self.lambda_min_nm < self.lambda_max_nm, "invalid wavelength range")
        _require(self.step_nm > 0, "step_nm must be > 0")
        span_steps = (self.lambda_max_nm - self.lambda_min_nm) / self.step_nm
        n_steps = round(span_steps)
        _require(
            n_steps >= 1,
            "wavelength grid must contain at least two samples; "
            "lambda_max_nm - lambda_min_nm must be >= step_nm",
        )
        _require(
            abs(span_steps - n_steps) <= 1e-9 * max(1.0, abs(span_steps)),
            "lambda_max_nm - lambda_min_nm must be an integer multiple of step_nm",
        )
        _require(
            n_steps + 1 <= _MAX_SPECTRAL_SAMPLES,
            f"wavelength grid has too many samples ({n_steps + 1} > {_MAX_SPECTRAL_SAMPLES})",
        )
        _require(
            len(self.record_centers_nm) == 3, "record_centers_nm needs R, G, B values"
        )
        _require(len(self.record_fwhm_nm) == 3, "record_fwhm_nm needs R, G, B values")
        for center, fwhm in zip(self.record_centers_nm, self.record_fwhm_nm):
            _require(
                isfinite(float(center)) and isfinite(float(fwhm)) and fwhm > 0,
                "record centres and FWHMs must be finite, with FWHM > 0",
            )
        self._validate_centers(self.record_centers_nm)

    def _validate_centers(self, centers_rgb_nm: tuple[float, float, float]) -> None:
        """Require each band to fit inside the integration grid to 3 sigma."""
        if len(centers_rgb_nm) != 3:
            raise ValueError("record centres need R, G, B values")
        for center, fwhm in zip(centers_rgb_nm, self.record_fwhm_nm):
            if not isfinite(float(center)):
                raise ValueError(f"record centre {center!r} nm must be finite")
            sigma = fwhm / (2.0 * sqrt(2.0 * log(2.0)))
            low = center - 3.0 * sigma
            high = center + 3.0 * sigma
            if low < self.lambda_min_nm - 1e-9 or high > self.lambda_max_nm + 1e-9:
                raise ValueError(
                    f"record centre {center:g} nm with FWHM {fwhm:g} nm spans "
                    f"{low:.1f}-{high:.1f} nm, outside the {self.lambda_min_nm:g}-"
                    f"{self.lambda_max_nm:g} nm grid; widen lambda_min_nm/lambda_max_nm"
                )

    def with_centers(
        self, centers_rgb_nm: tuple[float, float, float]
    ) -> SpectralConfig:
        if len(centers_rgb_nm) != 3:
            raise ValueError("record centres need R, G, B values")
        centers = tuple(float(c) for c in centers_rgb_nm)
        self._validate_centers(centers)  # type: ignore[arg-type]
        return replace(self, record_centers_nm=centers)  # type: ignore[arg-type]

    def with_blue_wavelength(self, wavelength_nm: float) -> SpectralConfig:
        return self.with_centers(
            (self.record_centers_nm[0], self.record_centers_nm[1], float(wavelength_nm))
        )

    def with_blue_longer(self) -> SpectralConfig:
        """Move the blue record to 700 nm, past red at 650 nm."""
        return self.with_centers(BLUE_LONGER_CENTERS_RGB_NM)


@dataclass(frozen=True)
class SimulationConfig:
    """Everything needed to turn a scene-linear raw frame into a film negative."""

    stock: FilmStock
    spectral: SpectralConfig = field(default_factory=SpectralConfig)
    format: FilmFormat = field(default_factory=FilmFormat)
    exposure_stops: float = 0.0
    oversample: int = 3
    seed: int = 0
    look: Literal["natural", "cinematic"] = "natural"

    def __post_init__(self) -> None:
        _require(
            isinstance(self.oversample, int)
            and not isinstance(self.oversample, bool)
            and 3 <= self.oversample <= 8,
            "oversample must be an integer between 3 and 8",
        )
        _require(
            isfinite(self.exposure_stops) and -30 <= self.exposure_stops <= 30,
            "exposure_stops must be finite and within [-30, 30]",
        )
        _require(
            isinstance(self.seed, int)
            and not isinstance(self.seed, bool)
            and self.seed >= 0,
            "seed must be a non-negative integer",
        )
        _require(
            self.look in ("natural", "cinematic"),
            "look must be 'natural' or 'cinematic'",
        )

    @property
    def film_plane_photons_per_raw_unit(self) -> float:
        """Band photon exposure (photons / um^2) for raw = 1.0 before exposure trim.

        Film speed follows the ISO arithmetic speed relation: at raw = 1.0,
        H = 78 / ISO lux seconds.  A photopic-equivalent photon flux of
        4090 photons / (lux s um^2) at 550 nm converts this to photons / um^2.
        The same exposure scale is used for every record channel; spectral
        sensitivity differences come from the physics of the stack.
        """
        return (78.0 / self.stock.iso) * 4090.0 * (2.0**self.exposure_stops)
