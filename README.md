# film-sim

**A first-principles 35 mm colour-negative film simulator.** Scene-linear photons go in; silver-halide crystals absorb them, become developable by a Poisson multi-hit process, and leave diffusing dye clouds in three emulsion layers. A physical scanner then measures the light transmitted by the processed negative. Grain and halation are not effects bolted on at the end — they are consequences of finite crystals, a Poisson point field, dye diffusion, Beer–Lambert absorption and one diffuse reflection at the film base.

![film-sim gallery](examples/renders/contact_sheet.png)

The gallery shows the same synthetic night-cinema scene rendered four ways: `generic400` inverted positive, the raw orange-masked negative, `remjetfree800` with its much weaker anti-halation underlayer, and the **what-if blue-longer** counterfactual. Full-size images are in [`examples/renders/`](examples/renders) (8-bit display previews; the CLI writes 16-bit PNGs and float32 raw arrays).

**What this repo is not:** a LUT pack, a grain overlay, a bloom shader, a camera app or a UI. There is no UI. It is a library and CLI with tests, a physics notebook in Markdown, and a synthetic demo scene.

---

## Quick start

Requires Python 3.11+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1            # Windows; use source .venv/bin/activate elsewhere
pip install -e ".[raw,examples,dev]"    # or just: pip install -e .
```

Render the demo scene (already committed, or regenerate it with `python examples/make_demo_scene.py`):

```powershell
# Standard ISO 400 negative + fixed-curve inverted positive
film-sim render examples/demo_scene.npz -o renders/generic400 --inverted --stem generic400

# High-halation stock (almost no anti-halation underlayer)
film-sim render examples/demo_scene.npz -o renders/remjet800 --stock remjetfree800 --inverted --stem remjet800

# Counterfactual physics: the record called "blue" is 700 nm, longer than red (650 nm)
film-sim render examples/demo_scene.npz -o renders/blue-longer --what-if blue-longer --inverted --stem blue-longer
```

Each command writes a raw-negative `.npz` with full per-pixel float32 data, a 16-bit linear raw-scan PNG, a display-transfer preview of the negative, and — with `--inverted` — a 16-bit positive PNG plus a positive `.npz`. A manifest records every parameter, the computed optical matrices, development statistics and SHA-256 hashes.

No input image is included from a camera. Use your own scene-linear `.npy` / `.npz` RGB or a camera RAW file (DNG, CR2, CR3, NEF, ARW, RAF, ORF, RW2, ...):

```powershell
film-sim inspect photo.CR3
film-sim render photo.CR3 -o renders/photo --inverted
```

---

## What is actually simulated

| Stage | Physics | Where |
|---|---|---|
| **1. Bare raw input** | No camera pipeline. Canonical input is floating-point scene-linear RGB (0.18 = mid-grey; values > 1.0 are valid highlights and are never clipped). Camera RAW is read as a photosite mosaic through rawpy: black-level subtraction, metadata/linear gains and bilinear CFA reconstruction only. `rawpy.postprocess()` is never called. | `raw_io.py` |
| **2. Spectral emulsion stack** | Wavelength grid 380–720 nm, 5 nm. Three layers top-to-bottom: blue-sensitive → yellow dye, green-sensitive → magenta dye, red-sensitive → cyan dye. Each crystal population has a projected area and peak absorption efficiency, giving wavelength-dependent layer optical depth. A yellow filter under the blue layer absorbs leaked short-wavelength light. | `spectral.py` |
| **3. Exposure transport** | Photons are absorbed layer by layer (Beer–Lambert). Small Gaussian forward scatter inside each layer models multiple scattering in gelatin. Photons that traverse the whole stack hit the base; a diffuse fraction bounces back, attenuated by the anti-halation underlayer (10^−OD), spreads laterally with a wavelength-dependent base-scatter radius, and is re-absorbed by the layers above. That returned light is **halation**. | `optics.py` |
| **4. Halide crystals → latent image** | Each layer has fast/coarse, medium and slow/fine crystal populations. A crystal of population *k* absorbs on average `λ_k` photons. It develops only if at least `m_k` photons are absorbed: `p_k = P(Poisson(λ_k) ≥ m_k) = gammainc(m_k, λ_k)`. A small exposure-independent fog probability is added. | `crystals.py` |
| **5. Development → dye clouds** | Poisson thinning of the crystal field gives the exact developed count in each microcell: `K_k ~ Poisson(N_k · A · p_k)`. Every developed crystal is a point source of dye with a class-dependent yield; its cloud diffuses by a normalised Gaussian. Summing clouds yields decadic yellow, magenta and cyan optical-density fields. | `crystals.py` |
| **6. Raw negative scan** | Beer–Lambert transmittance of the three dye fields plus the support and orange mask, spectrally integrated against a 5500 K scanner illuminant and three broadband scanner responses. Output is linear scanner RGB transmittance, 0..1, with no gamma, auto exposure, white balance, denoise, sharpening or local tone mapping. | `scan.py` |
| **7. Optional inversion** | Fixed contact-print curve and one stock-level dye-unmixing matrix. Same constants for every pixel and every image; no histogram stretch or auto levels. Off by default because the product is a negative. | `scan.py` |

The complete equations, default parameters and calibration are in [`docs/PHYSICS.md`](docs/PHYSICS.md).

### Where grain and halation come from

There is no grain texture, noise overlay, bloom pass, glow kernel, halation LUT, light-leak asset, sharpening filter or film LUT in the codebase.

* **Grain** is counting noise. A microcell of area `A` receives `Poisson(N_k A p_k)` developed crystals. Change crystal density `N_k`, crystal size, film speed or output resolution and the granularity changes because the number statistics change. At zero exposure, spontaneous fog still produces a faint stochastic density.
* **Halation** is the upward path of the base-bounce calculation. Its amplitude follows `10^(−anti_halation_od)`. Red-record photons penetrate deepest and return mainly into the red-sensitive layer near the base; with the default stock the base-reflected fraction is about 5.1 % for red, 4.0 % for green and 0.1 % for blue. Set `anti_halation_od` near zero (as in `remjetfree800`) and the red halo grows; remove the filter or move the blue record past red and the long-wave "blue" light starts reaching the base as well.
* **Softness** comes from forward scattering in each layer, dye-cloud diffusion and the fixed print curve — not from a blur slider.

---

## Options that change the physics

### `--what-if blue-longer` (and arbitrary record wavelengths)

In the standard stack, record centres are **R 650 nm, G 550 nm, B 450 nm**. `--what-if blue-longer` moves the blue record and the sensitization of the blue-sensitive layer to **700 nm**, past red:

| | R record | G record | B record |
|---|---:|---:|---:|
| standard | 650 nm | 550 nm | 450 nm |
| blue-longer | 650 nm | 550 nm | 700 nm |

The input pixels are still called R, G and B. What changes is the spectrum they represent and the layer that is sensitised to it. The transport matrices are recomputed from scratch:

| Effect | Standard B @ 450 nm | What-if B @ 700 nm |
|---|---:|---:|
| Blue-record photons absorbed in yellow layer | 0.625 | 0.670 |
| Blue-record photons absorbed in cyan layer (crosstalk) | ~0 | 0.116 |
| Red-record photons absorbed in yellow layer (crosstalk) | ~0 | 0.229 |
| Fraction of blue-record photons reflected at base | 0.001 | 0.030 |
| Blue-record photons re-absorbed after base bounce | ~0 | 0.023 total (yellow layer 0.016, cyan layer 0.007) |

Nothing about the output is hand-tuned for the scenario. The purple/magenta shift and extra halo in the gallery come from those numbers.

You can also set any centre directly. Overrides are applied after `--what-if`:

```powershell
film-sim render frame.npz -o out --blue-wavelength-nm 690 --green-wavelength-nm 560 --red-wavelength-nm 630
film-sim physics --what-if blue-longer          # inspect optical matrices without rendering
```

### `--inverted`

Default polarity is the **negative**: raw scanner transmittance with the orange mask, dark where the scene was bright. `--inverted` adds a positive rendering without altering any negative physics. With `R, G, B` input order and `Y, M, C` dye order:

1. Subtract the stock's unexposed status density (support + orange mask).
2. Convert scanner densities to estimated layer dye densities with one fixed 3×3 inverse crosstalk matrix (`reference_dye_density = 0.4`).
3. Map complementary dyes to print channels: `C → R`, `M → G`, `Y → B`.
4. Apply the fixed curve `positive_linear = clip(e / 2.4, 0, 1) ** 1.25`, then encode with the sRGB transfer function only for display.

No per-image constants are solved. It is an approximate print model, not a calibrated RA-4 paper simulation; see [Limitations](#honesty-and-limitations).

---

## Raw input: bare pixels, no computational photography

### Canonical scene-linear raw RGB (`.npy` / `.npz`)

* Shape `(H, W, 3)`, floating point (float16/32/64), values ≥ 0, finite. `0.18` is mid-grey; `> 1.0` is fine.
* `.npz` looks for keys `rgb`, `scene_linear`, `scene_linear_rgb`, `raw`, or `image`; if the archive has exactly one array, that array is used.
* Loaded exactly as stored, converted to float32. No clipping, normalisation, white balance, gamma, demosaic or resampling.
* `examples/demo_scene.npz` (key `scene_linear_rgb`) is a synthetic example authored directly in linear light.

```python
import numpy as np
from film_sim import SimulationConfig, get_stock, simulate

scene = np.load("my_scene.npy")                 # (H, W, 3), scene-linear RGB
cfg = SimulationConfig(stock=get_stock("generic400"), oversample=3, seed=0, inverted=False)
res = simulate(scene, cfg)

res.raw_linear                 # (H, W, 3) float32 raw scanner RGB transmittance
res.dye_density_ymc            # (H, W, 3) float32 layer dye optical density (Y, M, C)
res.developed_crystals_per_um2 # (H, W, 3) float32 developed crystals / µm²
res.exposure.total             # (3, H, W) absorbed photons / µm² per layer
```

### Camera RAW files (DNG, CR2, CR3, NEF, ARW, RAF, ORF, RW2, ...)

`load_camera_raw_mosaic` reads the untouched visible photosite lattice (`raw_image_visible`, `raw_colors_visible`), CFA pattern, black/white levels and calibration metadata. `load_camera_raw` then performs only:

1. per-CFA-channel black subtraction and white-level scaling,
2. linear channel gains from metadata (`camera_whitebalance` or `daylight_whitebalance`, normalised so green = 1), overridable with `--raw-wb` or `--raw-gains R,G,B`,
3. bilinear CFA reconstruction so the film receives three band exposures per output pixel.

It does **not** apply a camera colour matrix, tone curve, gamma, highlight recovery, denoise, sharpening, lens correction or auto brightness. `rawpy.postprocess()` is deliberately never called. `film-sim inspect photo.CR3` shows the raw mosaic and calibration tags without interpolating anything.

A camera RAW file is one band per photosite. Turning it into three band exposures requires *some* spatial interpolation; bilinear CFA reconstruction is the minimum and is disclosed here rather than hidden. If you need a completely interpolation-free path, export your own scene-linear RGB planes as `.npy` / `.npz` and feed those.

`rawpy` is an optional dependency: `pip install "film-sim[raw]"`. Without it, `.npy` / `.npz` input and everything else still work.

---

## Outputs and individual-pixel access

For `film-sim render ... --stem NAME`, the output directory contains:

| File | Contents |
|---|---|
| `NAME_raw_negative.npz` | **Raw per-pixel data.** `raw_scanner_linear` (H,W,3 float32, RGB linear transmittance including support and orange mask, 0..1); `status_density` (H,W,3 float32, −log10 of the above); `dye_density_ymc` (H,W,3 float32, decadic peak optical density of yellow, magenta and cyan layers); `developed_crystals_per_um2` (H,W,3 float32, Y/M/C); `absorbed_photons_per_um2` (3,H,W float32, total absorbed in layers Y/M/C); `halation_absorbed_photons_per_um2` (3,H,W float32, the base-return part); `dye_order`; `channel_order`; `metadata_json`. |
| `NAME_negative_raw_16bit.png` | 16-bit RGB PNG of the bare scan, linearly quantised transmittance; no gamma or curve. |
| `NAME_negative_view.png` | 8-bit display-transfer preview of the negative (sRGB OETF only, for viewing on a normal display). Not raw data. |
| `NAME_positive.png` | Only with `--inverted`: 16-bit sRGB-encoded inverted positive. |
| `NAME_positive.npz` | Only with `--inverted`: `positive_linear` and `estimated_dye_density_ymc` as float32 arrays. |
| `NAME_manifest.json` | Stock parameters, spectral bands, direct/halation absorption matrices, base/scatter parameters, seed, oversampling, microcell pitch, crystal development audit numbers, scan statistics, invariants, input provenance and file hashes. |

```python
from film_sim.io import load_raw_negative

raw = load_raw_negative("renders/generic400/generic400_raw_negative.npz")
pixel = raw["raw_scanner_linear"][420, 610]       # RGB transmittance at one pixel
dyes  = raw["dye_density_ymc"][420, 610]          # Y, M, C optical density there
```

Each pixel's data is exact and independent of any viewer; there is no hidden colour management or display transform inside the `.npz` files.

### Film geometry

Input pixels are square. The image is fitted inside the 36 × 24 mm image area of 35 mm film **without cropping or stretching**. A 3:2 image fills it exactly, so a 1500 × 1000 render has a 24 µm pixel pitch and covers 36 × 24 mm. Other aspect ratios fit inside the frame; the actual covered size and pitch are recorded in the manifest. A 35 mm strip is 35 mm wide, while the still-camera image area is 36 mm along the strip × 24 mm across it.

---

## Built-in stocks

All three are idealised physical parameter sets, not measured profiles of commercial products.

| Preset | ISO | Anti-halation OD | Base-scatter σ at 650 nm | Character |
|---|---:|---:|---:|---|
| `generic400` (default) | 400 | 0.55 | 40 µm | General-purpose colour negative; moderate red/orange halation; 3 crystal populations per layer, 6 crystals/µm². |
| `remjetfree800` | 800 | 0.02 | 48 µm | No effective anti-halation underlayer: the base returns almost all light that reaches it, giving stronger, wider halation. |
| `finegrain100` | 100 | 1.0 | 30 µm | More, smaller crystals (13/µm²), stronger anti-halation, tighter clouds. |

The noiseless characteristic curve of `generic400` (blue-sensitive layer, dye density above fog, including the uniform-field halation contribution) is approximately:

| Scene raw value | 0.0103 (speed point) | 0.18 (mid-grey) | 0.72 (+2 EV) | 1.44 (+3 EV) | 5.76 (+5 EV) | → ∞ |
|---|---:|---:|---:|---:|---:|---:|
| Dye density | 0.10 | 0.67 | 1.64 | 1.82 | 2.40 | 2.43 |

Film speed uses the ISO arithmetic relation `H = 78 / ISO lx·s` at raw = 1.0 and a 5500 K-type photon flux of 4090 photons/(lx·s·µm²); `--exposure-stops` multiplies film-plane photon exposure by 2^stops. See [`docs/PHYSICS.md`](docs/PHYSICS.md) for all parameters.

---

## CLI reference

```text
film-sim render INPUT -o DIR [--stock generic400|remjetfree800|finegrain100]
                          [--seed 0] [--oversample 3] [--exposure-stops 0.0]
                          [--what-if standard|blue-longer]
                          [--red-wavelength-nm N] [--green-wavelength-nm N] [--blue-wavelength-nm N]
                          [--inverted] [--stem render]
                          [--raw-wb metadata|daylight|none] [--raw-gains R,G,B]
film-sim inspect INPUT
film-sim stocks
film-sim physics [--stock STOCK] [--what-if standard|blue-longer] [wavelength overrides]
```

* `--oversample N` (3..8, default 3): the crystal micro-lattice is N×N microcells per output pixel. Higher N resolves smaller dye clouds/grain structures and costs N² more memory/time.
* `--seed`: deterministic RNG seed for crystal development. `--inverted` never changes the negative, so the same seed + scene + stock + spectrum gives identical raw arrays regardless of polarity.
* Memory guard: the CLI refuses more than 250 million microcells per layer and prints a note above 60 million. At 1500 × 1000 with `--oversample 3` a render takes roughly half a minute on the development machine and produces an ~80 MB raw `.npz`; use `--oversample 2` or a crop for multi-megapixel camera RAW files.
* Exit codes: `0` success, `2` handled error or argparse error, with a `film-sim: error: ...` message (no traceback for handled errors).

---

## Validation

```powershell
pytest -q
```

The 51 tests cover:

* **Spectral stack**: normalisation, 35 mm geometry, clean standard colour separation, wavelength-dependent direct absorption, yellow-filter cut, base-bounce halation strength/decay/exponential anti-halation dependence, crosstalk and halation changes under `blue-longer`.
* **Crystals**: `gammainc` identity against `scipy.stats.poisson.sf`, multi-hit thresholds, fog, monotone characteristic curves and calibrated speed-point/mid-grey/Dmax ranges for all three stocks, mean-vs-expected developed density, counting-noise variance scaling as ~1/√N, cloud diffusion conserving density while reducing step contrast, seed determinism.
* **Scan and inversion**: orange mask, complementary dye absorption, crosstalk matrix, fixed curve output ordering, image-statistics independence, PNG 8/16-bit byte-level round trips, NPZ/manifest/hash integrity.
* **Raw input**: canonical `.npy`/`.npz` strict validation, bilinear CFA reconstruction on constant and linear ramps, black/white/gain handling, highlight preservation above white level, minimal camera-RAW path without any camera rendering.
* **End-to-end and CLI**: negative polarity independent of `--inverted`, raw-tone and colour ordering, halation halo emerging from base reflection and growing when anti-halation is removed, no global glow, blue-longer crosstalk in simulated pixels, uniform scenes producing real counting noise and fog, CLI outputs and error handling.

A demo-scene test is intentionally not part of the fast suite (the gallery renders take about a minute each). `python examples/make_demo_scene.py` regenerates `examples/demo_scene.npz`; the committed gallery images were produced with the commands in [Quick start](#quick-start).

---

## Repository layout

```text
film-sim/
├── README.md
├── LICENSE
├── pyproject.toml
├── docs/
│   └── PHYSICS.md            equations, parameters, calibration, limitations
├── examples/
│   ├── make_demo_scene.py    synthetic scene authored directly in scene-linear RGB
│   ├── demo_scene.npz        float16 linear scene, 1500 × 1000 (3:2, fills 36 × 24 mm)
│   ├── demo_scene_view.png   plain sRGB preview of the input scene (no film sim)
│   └── renders/              gallery PNGs + manifests note
├── src/film_sim/
│   ├── config.py             immutable stock/format/spectral/simulation configs, what-if
│   ├── stocks.py             generic400, remjetfree800, finegrain100
│   ├── spectral.py           λ-resolved stack, absorption/halation matrices, scanner weights
│   ├── optics.py             incident photons, forward scatter, base-bounce halation
│   ├── crystals.py           Poisson multi-hit + thinning, dye-cloud development
│   ├── scan.py               Beer–Lambert scan, crosstalk, fixed inversion, sRGB helpers
│   ├── raw_io.py             scene-linear .npy/.npz + minimal camera-RAW mosaic loader
│   ├── io.py                 raw NPZ, 16-bit PNG encoder, manifest/hash writer
│   ├── simulate.py           orchestration + provenance manifest
│   └── cli.py                render / inspect / stocks / physics
└── tests/                    51 unit, physics and CLI tests
```

---

## Honesty and limitations

This is a physically structured simulator with plausible parameters, not a metrologically calibrated model of a specific Kodak/Fuji/ORWO product. Things it deliberately simplifies:

* Dye spectra, sensitization bands, base reflectance and the mask are smooth idealised curves, not measured spectrophotometric data.
* The crystal field is a Poisson point process thinned on a micro-lattice; it captures counting statistics, size/sensitivity classes and fog, but not crystal growth, ripening, tabular morphology, reciprocity failure or molecular-scale latent-image chemistry.
* Base reflection is a single diffuse bounce approximated by a Gaussian whose radius scales weakly with wavelength. Multiple bounces, light piping, backing texture and edge effects are omitted.
* Chemical adjacency effects (development inhibition/adjacency, DIR couplers, interimage effects, tanning) and gelatin swelling are not simulated.
* Forward scatter is a small Gaussian per layer; lens aberrations, vignetting, dust, scratches and scanner flare are not simulated. They are not filters; they are simply out of scope.
* The optional inverter is a fixed approximate print model (one linearised unmixing matrix at reference dye density 0.4 and a power-law print curve), not a full spectral positive-paper simulation. It intentionally compresses high dye densities slightly and pushes values below 0 or above the white density to 0/1. The raw negative arrays are the ground truth.
* Camera RAW decoding uses bilinear CFA reconstruction. It avoids the camera's computational photography, but it is still an interpolation; use `.npy`/`.npz` scene-linear RGB if you want zero spatial processing on input.
* The three stocks are not endorsed by or affiliated with any film manufacturer. Brand-like behaviour (orange mask, remjet-like halation differences) is modelled generically.

If you need metrological accuracy for a specific stock, replace the curves and parameters in `stocks.py` / `spectral.py` with measured data; the stage boundaries are kept separate for that reason.

## License

MIT © 2026 Aditya Patel and Mayank. See [`LICENSE`](LICENSE).
