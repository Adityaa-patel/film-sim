# Physics of film-sim

This document describes the model implemented in `src/film_sim/`. Units are micrometres unless a symbol says otherwise.

## 1. Conventions

* Raw images are `(H, W, 3)` floating-point **R, G, B** scene-linear values. Raw 0.18 is mid-grey; values above 1 are valid highlights and are never clipped.
* Emulsion layers are ordered top-to-bottom: **blue-sensitive → yellow dye**, **green-sensitive → magenta dye**, **red-sensitive → cyan dye**. Dye fields are stored in **Y, M, C** order. Layer index 0 is the top blue layer; index 2 is the bottom red layer.
* Each raw channel *c* is assigned to one layer: R → cyan layer, G → magenta layer, B → yellow layer. The exposing band and the matching layer's sensitization band share the same record centre and FWHM.
* Wavelength grid: 360–780 nm in 5 nm steps (85 samples); integrals use the trapezoidal rule. Each record band must fit inside the grid with its 3σ tails, otherwise `SpectralConfig` raises `ValueError`.

## 2. Exposure scale

The scene-linear raw value is converted to film-plane **band photon exposure** in photons/µm²:

```
E_c(x,y) = raw_c(x,y) * K * 2^exposure_stops
K = (78 / ISO) * 4090   photons / µm² per raw unit
```

`H = 78 / ISO` lx·s at raw = 1.0 follows the ISO arithmetic speed relation; 4090 photons/(lx·s·µm²) is the photopic-equivalent flux near 550 nm. The same `K` is used for all three channels. `raw = 0.18` is therefore the mid-grey exposure. No image statistics, histogram or auto-exposure enters this step.

## 3. Spectral stack

### 3.1 Exposing bands and halide sensitization

For channel *c* with centre λ_c and FWHM Δλ_c:

```
S_c(λ) = Gaussian(λ; λ_c, Δλ_c) / ∫ Gaussian dλ        (unit area)
```

`S_c` describes how band photons are distributed in wavelength. Standard centres: R 650 nm, G 550 nm, B 450 nm; FWHMs 50, 45, 55 nm.

Each layer *l* has crystal populations *k*. Population *k* has areal density `N_k` (crystals/µm²), equivalent-sphere diameter `d_k`, peak absorption efficiency `q_k`, relative sensitivity `s_k`, multi-hit threshold `m_k`, dye yield `Y_k` (integrated absorbance cross-section of one cloud, µm²) and cloud-diffusion sigma `σ_cloud,k`.

```
σ_k = q_k * π d_k² / 4                                  peak absorption cross-section (µm²)
A_l(λ) = Gaussian(λ; λ_layer(l), Δλ_layer(l))           peak-normalised sensitization spectrum
τ_l(λ) = (Σ_k N_k σ_k) * A_l(λ)                         optical depth of layer l
```

All populations in a layer share the same absorption spectrum shape, so the fraction of photons absorbed in layer *l* that hit population *k* is wavelength-independent: `N_k σ_k / Σ_j N_j σ_j`. A crystal of population *k* therefore absorbs on average `E_abs * σ_k / (Σ_j N_j σ_j)` photons.

### 3.2 Yellow filter

Between the blue- and green-sensitive layers sits a short-wavelength absorber:

```
T_yf(λ) = 10^(−τ_yf(λ)),
τ_yf(λ) = τ_filter_peak / (1 + exp((λ − λ_cut) / w_cut))
```

Default `τ_filter_peak = 2.2`, `λ_cut = 495 nm`, `w_cut = 12 nm`. It removes blue light that was not absorbed by the top layer before it can reach the green/red layers. It is a real absorbing layer in the stack; in the standard configuration almost no 450 nm photon reaches the base.

### 3.3 Direct exposure

For unit band photon fluence of channel *c*, the fraction absorbed directly in layer *l* is

```
A_down[l, c] = ∫ S_c(λ) * exp(−Σ_{j<l} τ_j(λ)) * [T_yf(λ) if l ≥ 1] * (1 − exp(−τ_l(λ))) dλ
```

Standard stack (`generic400`), rows Y/M/C, columns R/G/B:

```
A_down = [[0.0000, 0.0046, 0.6246],
          [0.0020, 0.5689, 0.0011],
          [0.6243, 0.0019, 0.0000]]
```

Summing over layers cannot exceed 1 for any channel; the remainder is transmitted through the yellow filter (blue) or reaches the base (mostly red and some green).

### 3.4 Base bounce and halation

Light reaching the base has spectrum `S_c(λ) * exp(−Σ_j τ_j(λ)) * T_yf(λ)`. A diffuse fraction is returned upward:

```
R_base(λ) = interp(λ; [450, 550, 650], [R_B, R_G, R_R])      stock effective reflectance before AH
R_eff(λ) = R_base(λ) * 10^(−OD_AH)                            anti-halation attenuation
w0(λ) = S_c(λ) * exp(−Σ_j τ_j(λ)) * T_yf(λ) * 10^(−2·D_support) * R_eff(λ)
```

`w0(λ)` is the reflected spectrum starting upward from the base. It traverses the red layer, green layer, yellow filter and blue layer in that order. The fraction of incident band photons that are reflected and then re-absorbed in layer *l* is

```
l = 2 (cyan):   A_up[2,c] = ∫ w0(λ) * (1 − exp(−τ_2)) dλ
l = 1 (magenta):A_up[1,c] = ∫ w0(λ) e^(−τ_2) (1 − exp(−τ_1)) dλ
l = 0 (yellow): A_up[0,c] = ∫ w0(λ) e^(−τ_2) e^(−τ_1) T_yf (1 − exp(−τ_0)) dλ
```

Standard stack:

```
A_up   = [[0.00000, 0.00003, 0.00001],
          [0.00016, 0.01993, 0.00008],
          [0.02438, 0.00020, 0.00000]]
base_reflected_fraction = [0.0455, 0.0355, 0.0009]      (R, G, B)
```

So for red-record light the returned exposure is 2.44 % of the incident band fluence and lands almost entirely in the red-sensitive layer, giving a red/orange halo in the positive. Returned light crosses the support twice (once on the way down and once on the way back up), so `support_pass = 10**(-2 * D_support)`. Raising `anti_halation_od` by one unit divides every `A_up` entry by 10; setting `anti_halation_od` to 0.02 (as in `remjetfree800`) multiplies it by roughly 3.4 relative to `generic400`.

The lateral spread of the returned light is a normalised Gaussian whose radius follows

```
σ_hal(λ) = σ_ref * (λ / 650 nm)^p
σ_eff,c = sqrt( ∫ w0(λ) σ_hal(λ)² dλ / ∫ w0(λ) dλ )
```

Defaults: `σ_ref = 40 µm`, `p = 0.5` (`remjetfree800`: 48 µm). At 30 µm output pitch, a 40 µm sigma is ~1.3 px; the halo is visible over several pixels around small highlights. `A_up` uses the unblurred spectrum; the spatial convolution with `σ_eff,c` is performed on the incident band exposure field per channel. This is one diffuse bounce, not an iterative interreflection.

### 3.5 Forward scatter

Each layer adds a small Gaussian forward-scatter kernel with stock sigma `σ_fwd,l` (0.6–1.0 µm) to its direct exposure, representing multiple scattering inside the gelatin. It is applied on the output pixel grid and is negligible unless the pixel pitch approaches the micrometre scale. Base-return light is not forward-scattered again.

### 3.6 Absorbed exposure field

For layer *l* at output pixel (x, y):

```
E_abs,l(x,y) = Σ_c [ A_down[l,c] * (G_{σ_fwd,l} * E_c)(x,y)
                   + A_up[l,c]   * (G_{σ_hal,c} * E_c)(x,y) ]
```

`G` is a normalised Gaussian with reflect boundary handling. Halation is therefore linear in scene radiance like the rest of exposure; it is not thresholded or added as an overlay.

## 4. Silver-halide crystals

### 4.1 Multi-hit developability

For population *k* in layer *l*:

```
λ_k(x,y) = s_k * σ_k / (Σ_j N_j σ_j) * E_abs,l(x,y)       mean absorbed photons per crystal
p_k(x,y) = clip( fog + (1 − fog) * gammainc(m_k, λ_k), 0, 1 )
```

`gammainc(m, λ)` is the regularised lower incomplete gamma function, equal to `P(Poisson(λ) ≥ m)` for integer `m ≥ 1`. This is the probability that a crystal absorbs at least `m_k` photons and holds a developable latent image. The default threshold is 3 hits for all populations; the fast/medium/slow populations differ in size, density, sensitivity and dye yield.

### 4.2 Characteristic curve in the noiseless limit

For homogeneous absorbed fluence the expected decadic dye density of layer *l* is

```
D_l = (1 / ln 10) * Σ_k N_k * p_k(E_abs) * Y_k
```

The fog-only density `D_l(0)` is obtained with `λ = 0` and `p = fog`. `generic400` populations:

| Population | N (µm⁻²) | d (µm) | q | σ (µm²) | sensitivity s | m | Y (µm²) | cloud σ (µm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fast_coarse | 0.50 | 1.25 | 0.50 | 0.6136 | 0.88 | 3 | 1.60 | 2.2 |
| medium | 2.50 | 0.90 | 0.50 | 0.3181 | 0.092 | 3 | 1.20 | 1.7 |
| slow_fine | 3.00 | 0.60 | 0.50 | 0.1414 | 0.025 | 3 | 0.60 | 1.2 |

Fog = 0.002. `ln 10 * D_max = 0.50·1.60 + 2.50·1.20 + 3.00·0.60 = 5.60` → `D_max = 2.432`.

The fast population is the only one meaningfully active at the speed point; it saturates early (toe), the medium population builds the mid-tones, and the slow population carries highlights into the shoulder. Noiseless `generic400` characteristic values (blue layer, including uniform-field halation):

| Raw value | Relative to mid-grey | E_abs (photons/µm²) | Dye D | D above fog |
|---:|---:|---:|---:|---:|
| 0.0 | — | 0.0 | 0.0049 | 0.0 |
| 0.01026 | −4.13 EV | 5.1 | 0.0992 | 0.0943 |
| 0.18 | 0 EV | 89.7 | 0.6750 | 0.6701 |
| 0.36 | +1 EV | 179.4 | 1.2267 | 1.2218 |
| 0.72 | +2 EV | 358.7 | 1.6502 | 1.6453 |
| 1.44 | +3 EV | 717.4 | 1.8332 | 1.8283 |
| 5.76 | +5 EV | 2869.5 | 2.4019 | 2.3970 |
| ∞ | — | — | 2.432 | 2.427 |

`remjetfree800` doubles the sensitivities because the ISO 800 exposure scale is half of ISO 400 (more uniform halation adds a little density). `finegrain100` uses populations (N, d, s, Y, cloud σ) = (1.0, 0.90 µm, 0.45, 0.85, 1.6), (5.0, 0.65 µm, 0.050, 0.52, 1.1), (7.0, 0.45 µm, 0.0115, 0.28, 0.8), ISO 100, fog 0.0015, D_max 2.35.

### 4.3 Poisson thinning on the micro-lattice

Output pixels are coarser than crystals. The crystal field is simulated on a micro-lattice that is `oversample` times finer per axis (default 3). Each microcell has pitch `Δ = pixel_pitch / oversample` and area `A_m = Δ²`. Layer exposure is bilinearly sampled onto the micro-lattice.

A Poisson point process of crystals with density `N_k`, independently thinned by developability probability `p_k(x,y)`, is again a Poisson process with local mean `N_k p_k`. Thus the developed count in microcell (i,j) is drawn exactly as

```
K_k(i,j) ~ Poisson( N_k * A_m * p_k(i,j) )
```

including fog. This is not an approximation for a locally uniform exposure: it preserves the correct mean and counting variance, including at high exposure where `p → 1`. At low exposure the non-developing crystals are invisible, exactly as undeveloped halide is removed by bleach/fix in a colour process.

### 4.4 Dye clouds

Each developed crystal of population *k* creates one dye cloud of its layer colour with integrated absorbance `Y_k`. In a microcell:

```
D_l,micro = Σ_k [ ( K_k * Y_k / (A_m * ln 10) ) ⊛ G(σ_cloud,k / Δ) ]
```

`G` is a normalised Gaussian diffusion kernel applied with reflect boundaries. Clouds are additive in decadic optical density (Beer–Lambert). Larger fast crystals yield larger, softer clouds; fine crystals yield small clouds. The per-layer micro-lattice optical density and developed crystal density are area-averaged back to output pixels only after cloud diffusion:

```
D_l(x,y) = blockmean_{oversample×oversample}(D_l,micro)
```

Granularity relative standard deviation scales as `1/sqrt(N_dev A_m)` for a fixed lattice, so lowering `N_k` (or making pixels smaller) increases grain. There is no procedural noise texture.

## 5. Raw negative scan

Dye density fields are ground truth `D_Y, D_M, D_C` on output pixels. The film's spectral transmittance is

```
T(λ, x, y) = 10^(−D_mask(λ)) * 10^(−[D_Y s_Y(λ) + D_M s_M(λ) + D_C s_C(λ)])
D_mask(λ) = D_support + D_mask_peak / (1 + exp((λ − λ_mask_cut) / w_mask))
```

Defaults: `D_support = 0.05`, `D_mask_peak = 0.95`, `λ_mask_cut = 505 nm`, `w_mask = 45 nm`. Unwanted dye absorptions are explicit:

* Yellow: main band 445 nm, FWHM 55 nm, plus a tiny green tail.
* Magenta: 545 nm FWHM 42 nm, plus blue unwanted absorption at 430 nm (weight 0.32) and a small red tail.
* Cyan: 678 nm FWHM 55 nm, plus green unwanted absorption at 540 nm (weight 0.25) and a blue tail at 430 nm (weight 0.10).

Scanner channel `c` has response `R_c(λ)` (Gaussian at 650/550/450 nm with FWHM 50/45/55 nm) under a 5500 K Planck illuminant, normalised so `∫ R_c w dλ = 1`. Linear raw scanner RGB is

```
Z_c(x,y) = ∫ w(λ) R_c(λ) * 10^(−D_mask(λ)) * 10^(−Σ_d D_d(x,y) s_d(λ)) dλ
```

`Z_c` is the raw `.npz` field `raw_scanner_linear` (transmittance, 0..1). Unexposed film gives the orange mask: approximately R 0.8124, G 0.4938, B 0.1739, i.e. status densities R 0.0902, G 0.3064, B 0.7597.

The implementation loops over wavelengths and accumulates three RGB arrays, so no full spectral cube is stored. When `--negative` is requested, the 16-bit raw PNG quantises `Z_c` linearly (`round(65535 * Z_c)`) with no gamma, and the 8-bit negative-view PNG applies the sRGB transfer function only as a display convenience.

## 6. Positive print

The primary output is rendered from the simulated dye densities `D_Y, D_M, D_C`, using the same fixed print calibration for every image. Complementary mapping sends cyan to red, magenta to green and yellow to blue.

The mid-grey white point comes from the stock model. For a neutral raw exposure of 0.18, using the ISO exposure scale without any exposure trim,

```
K0 = (78 / ISO) * 4090
E_abs,l = 0.18 * K0 * (Σ_c A_down[l,c] + Σ_c A_up[l,c])
D_ref,l = expected_dye_density(E_abs,l, stock, layer l)
```

The neutral RGB density vector is `D_ref,rgb = (D_ref,C, D_ref,M, D_ref,Y)`. With `print_contrast = 1.25` and `mid_target = 0.18`, the channel white points are

```
white_rgb = D_ref,rgb / mid_target^(1 / print_contrast)
print_rgb = clip(D_rgb / white_rgb, 0, 1) ** print_contrast
```

A mild chroma step around Rec.709 luminance produces the final linear positive:

```
Y = 0.2126 R + 0.7152 G + 0.0722 B
V = clip(Y + saturation * (print_rgb - Y), 0, 1)
```

The two fixed looks differ only in these constants:

| Look | `print_contrast` | `mid_target` | `saturation` |
|---|---:|---:|---:|
| `natural` | 1.25 | 0.18 | 1.20 |
| `cinematic` | 1.35 | 0.19 | 1.55 |

The transform is pointwise: no histogram, auto exposure or per-image constants. `<stem>_positive.png` encodes `V` with the sRGB OETF to 16 bits. The manifest's `positive` block records the look, neutral calibration, white points, contrast and saturation. The raw scanner data and optional negative preview remain available for inspection, but no scanner inversion is used for the primary image.

## 7. Blue-longer preset

`--blue-longer` (CLI) and `SpectralConfig.with_blue_longer()` (library) change only the spectral description of the records:

```
(R, G, B) centres: (650, 550, 450) -> (650, 550, 700) nm
```

Every layer's sensitization band uses its record's new centre and width. `S_B` moves to 700 nm, and the blue-sensitive (yellow-forming) layer is now sensitised around 700 nm. The yellow filter cutoff is unchanged. The 360–780 nm grid contains the 3σ tails of the 700 nm band, so recomputing the integrals gives

```
A_down = [[0.2287, 0.0000, 0.6248],
          [0.0020, 0.5696, 0.0000],
          [0.4953, 0.0019, 0.0933]]
base_reflected_fraction = [0.0333, 0.0356, 0.0347]
A_up   = [[0.00243, 0.00000, 0.01684],
          [0.00016, 0.01997, 0.00000],
          [0.01869, 0.00020, 0.00490]]
halation sigma (µm) = [39.7, 37.0, 41.8]
effective base-bounce wavelengths (nm) = [641.0, 555.4, 710.3]
```

Effects from the same transport equations:

* Long-wave "blue" photons are no longer blocked by the yellow filter: 9.3 % are absorbed by the red-sensitised layer (crosstalk), and 3.5 % are reflected at the base. 1.7 % of the incident blue-record fluence returns into the top yellow layer and 0.49 % into the bottom cyan layer after the bounce.
* Red-record photons at 650 nm now also expose the top layer sensitised around 700 nm (22.9 % absorption) and generate a blue-layer halation contribution.
* The effective blue-record halation radius grows from 34.6 µm to 41.8 µm, larger than the green radius of 37.0 µm.
* In the demo scene, white lamps and red tail lights shift toward magenta and gain a stronger halo.

`--blue-wavelength-nm` overrides the 700 nm preset. Arbitrary centres can be set via `--red-wavelength-nm`, `--green-wavelength-nm`, `--blue-wavelength-nm` or `SpectralConfig.with_centers`, provided each band's 3σ tails fit inside the grid.

## 8. Numerical choices and performance

* Micro-lattice oversampling 3..8 (default 3). For a 1500 × 1000 frame at 24 µm pitch with oversampling 3, microcells are 8 µm, area 64 µm², giving 15 million microcells per layer and ~100–800 crystals per microcell in `generic400`. A render takes roughly 25–30 s and peak memory of a few GB on the development machine.
* The RNG is `numpy.random.default_rng(seed)`. Layers, then populations, are consumed in fixed order. The same seed yields bit-identical results for a fixed input/config; whether `--negative` is set does not change the simulation.
* Downsampling is exact block averaging because oversampling is an integer per axis.
* `--exposure-stops` scales incident photon exposure linearly in stops (multiplicative in photons). It is the only global exposure control.

## 9. Known simplifications

* Dye spectra, sensitization curves, mask shape, base reflectance and filter are smooth idealised functions, not measured product data.
* Base bounce is single-pass and Gaussian. There is no multiple reflection, no wavelength-dependent penetration inside a layer (uniform layer excitation is assumed), and no polarization.
* The crystal field is a thinned Poisson point process on a lattice; it does not simulate individual crystal growth, ripening, tabular grains, sensitization dye adsorption or reciprocity failure. All-or-nothing development uses a fixed multi-hit threshold per population.
* No chemical diffusion beyond Gaussian dye-cloud blur, no adjacency/inhibition, no DIR-coupler or interimage effects, no tanning, no swell/curl, no drying marks.
* No lens, shutter, dust, scratches, light leaks, scanner flare or camera colour processing. Scene input is assumed to be the light falling on the film.
* The positive is a fixed print transform, as described in §6, not a calibrated product profile.
* The demo scene is stylised vector art authored in linear RGB; the bright discs and glows in the input are part of the depicted light sources and lens-visible emission, not film halation. Film halation is the extra returned-light component computed in §3.4.

See the manifest inside any film-data `.npz` for the exact parameter values and audit matrices used for that render.
