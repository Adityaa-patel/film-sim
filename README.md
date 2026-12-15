# film-sim

35 mm colour-negative film simulator in Python. Scene-linear light exposes silver-halide crystals in three emulsion layers; development turns exposed crystals into diffusing dye clouds, and a scanner reads the processed negative. Grain, halation and colour crosstalk come from the simulation, not from post effects.

![film-sim demo renders](examples/renders/contact_sheet.png)

The image shows the demo scene rendered as a `generic400` positive and raw negative, a high-halation `remjetfree800` positive, and a `--blue-longer` positive. Full-size previews and a halation crop comparison are in [`examples/renders/`](examples/renders).

## Install

Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[raw,examples,dev]"
```

`raw` adds rawpy for camera RAW input, `examples` adds Pillow for regenerating the demo scene, and `dev` adds pytest. The core package only needs NumPy and SciPy.

## Render the demo

The demo scene is saved in `examples/demo_scene.npz` (1500 x 1000, scene-linear RGB, 0.18 mid-grey, highlights above 1.0). Regenerate it with `python examples/make_demo_scene.py` if needed.

```powershell
film-sim render examples/demo_scene.npz -o renders/generic400 --inverted --stem generic400
film-sim render examples/demo_scene.npz -o renders/remjet800 --stock remjetfree800 --inverted --stem remjet800
film-sim render examples/demo_scene.npz -o renders/blue-longer --blue-longer --inverted --stem blue-longer
```

Use your own image by passing a scene-linear `.npy`/`.npz` frame or a camera RAW file:

```powershell
film-sim render photo.CR3 -o renders/photo --inverted
```

## Outputs

Each render writes these files for `--stem NAME`:

| File | Contents |
|---|---|
| `NAME_raw_negative.npz` | Per-pixel float32 arrays: `raw_scanner_linear` (H,W,3 RGB linear transmittance including support and orange mask), `status_density`, `dye_density_ymc` (Y/M/C decadic optical density), `developed_crystals_per_um2`, `absorbed_photons_per_um2` (3,H,W), `halation_absorbed_photons_per_um2` (3,H,W), channel/dye labels and `metadata_json`. |
| `NAME_negative_raw_16bit.png` | Bare scan quantised linearly to 16 bits, with no gamma or curve. |
| `NAME_negative_view.png` | 8-bit preview of the negative using the sRGB transfer function. |
| `NAME_positive.png` | Present with `--inverted`: 16-bit sRGB-encoded positive. |
| `NAME_positive.npz` | Present with `--inverted`: `positive_linear` and `estimated_dye_density_ymc` as float32 arrays. |
| `NAME_manifest.json` | Parameters, computed transport matrices, crystal development statistics, scan summaries, input provenance and SHA-256 hashes. |

```python
from film_sim.io import load_raw_negative

raw = load_raw_negative("renders/generic400/generic400_raw_negative.npz")
rgb = raw["raw_scanner_linear"][420, 610]   # one pixel, raw negative transmittance
ymc = raw["dye_density_ymc"][420, 610]      # yellow, magenta, cyan density there
```

The default output is the negative. `--inverted` adds a positive from the same negative without changing any exposure or development values. It subtracts the stock's unexposed status density, unmixes the dye densities with one 3x3 matrix, maps cyan/magenta/yellow to red/green/blue print density, and applies a fixed curve, `clip(e / 2.4, 0, 1) ** 1.25`. No per-image exposure or white balance is used.

## Film model

| Stage | Implementation |
|---|---|
| Spectral stack | Wavelength grid from 360 to 780 nm at 5 nm. Exposing bands and halide sensitization are Gaussians with centres at 650, 550 and 450 nm for R, G and B. Layers run top to bottom: blue-sensitive (yellow dye), green-sensitive (magenta dye), red-sensitive (cyan dye). |
| Absorption | Each crystal population has an areal density and absorption cross-section. Layer optical depths give direct absorption and a yellow filter below the blue layer removes short-wavelength leakage. |
| Base reflection | Light crossing the whole stack can reflect diffusely from the base/backing, attenuated by `10 ** -anti_halation_od`. It spreads laterally with a wavelength-dependent Gaussian radius and is re-absorbed on the way back up through the layers. This produces halation. |
| Latent image | Each layer has fast/coarse, medium and slow/fine crystal populations. A crystal of population `k` absorbs on average `lambda_k` photons and develops with probability `P(Poisson(lambda_k) >= m_k) = gammainc(m_k, lambda_k)`, plus a small fog probability. |
| Development | Thinning the Poisson crystal field gives the developed count per microcell as `Poisson(N_k * area * p_k)`, where the microcell is `1 / oversample` of an output pixel per axis. Developed crystals become Gaussian dye clouds with population-specific yield and diffusion radius. Summed clouds give the yellow, magenta and cyan optical-density fields. |
| Scan | Beer-Lambert transmittance of the three dye fields through the support and orange mask (unexposed film has 0.812, 0.494, 0.174 linear RGB transmittance). Integrates against a 5500 K scanner illuminant and broadband R/G/B responses. |

Grain is counting noise from finite crystals on the micro-lattice. Halation strength decreases exponentially with `anti_halation_od`. With `generic400`, the direct absorbed fractions of the matched R/G/B bands are about 0.624, 0.569 and 0.625, the base-reflected fractions are 0.046, 0.036 and 0.0009, and the base-return fractions reabsorbed in the red and green layers are 0.024 and 0.020. No grain texture, bloom, halation LUT, sharpening or tone curve is applied to the raw negative.

The full equations and parameter tables are in [`docs/PHYSICS.md`](docs/PHYSICS.md).

## Command line

```text
film-sim render INPUT -o DIR [--stock generic400|remjetfree800|finegrain100]
                          [--seed 0] [--oversample 3] [--exposure-stops 0.0]
                          [--blue-longer] [--red-wavelength-nm N]
                          [--green-wavelength-nm N] [--blue-wavelength-nm N]
                          [--inverted] [--stem render] [--crop X,Y,W,H]
                          [--raw-wb metadata|daylight|none] [--raw-gains R,G,B]
film-sim inspect INPUT
film-sim stocks
film-sim physics [--stock STOCK] [--blue-longer] [wavelength options]
```

`--blue-longer` moves the blue record and the sensitization of the blue-sensitive layer from 450 nm to 700 nm, past red at 650 nm. The transport, halation and crosstalk matrices are recalculated from the new spectra. `--blue-wavelength-nm` overrides the preset; all three record centres can be set directly. Bands must fit inside the 360 to 780 nm grid with their 3-sigma tails, otherwise the command exits with an error.

| Blue-record quantity | Standard (450 nm) | `--blue-longer` (700 nm) |
|---|---:|---:|
| Blue photons absorbed directly in yellow layer | 0.625 | 0.625 |
| Blue photons absorbed directly in cyan layer | ~0 | 0.093 |
| Red photons absorbed directly in yellow layer | ~0 | 0.229 |
| Blue photons reflected at base | 0.0009 | 0.035 |
| Reflected blue photons reabsorbed in layers | ~0 | 0.022 |
| Effective blue halation sigma | 34.6 um | 41.8 um |

`--oversample` accepts 3 to 8 (default 3). Memory and time grow with its square. The CLI refuses grids above 60 million microcells per layer and prints a note above 25 million. A 1500 x 1000 render at oversampling 3 takes about 27 seconds and writes an approximately 80 MB raw `.npz`. Full-frame camera RAW files (24 MP and up) exceed the limit at oversampling 3, so crop them first with `--crop X,Y,W,H` in input pixels; crops up to about 6.6 million pixels fit.

## Stocks

| Preset | ISO | Anti-halation OD | Base-scatter sigma | Notes |
|---|---:|---:|---:|---|
| `generic400` | 400 | 0.55 | 40 um | Default. 6 crystals/um^2 per layer in three populations. |
| `remjetfree800` | 800 | 0.02 | 48 um | Weak anti-halation underlayer; stronger, wider halation. |
| `finegrain100` | 100 | 1.0 | 30 um | 13 smaller crystals/um^2, tighter clouds, stronger anti-halation. |

All three are idealised parameter sets, not measured profiles of specific film products. For `generic400`, noiseless dye density above fog is 0.094 at the ISO speed point, 0.670 at raw 0.18, 1.646 at +2 stops, 2.397 at +5 stops and 2.427 at saturation. The speed scale follows `H = 78 / ISO` lx s at raw 1.0. `--exposure-stops` scales film-plane photon exposure by `2 ** stops`.

## Raw input

Scene-linear float RGB in `.npy` or `.npz`, shape `(H, W, 3)`, values >= 0, is loaded without clipping, normalisation, demosaicing or gamma. `.npz` files may use the key `rgb`, `scene_linear`, `scene_linear_rgb`, `raw` or `image`, or contain a single array. Integer arrays are rejected because they hold display code values.

Camera RAW files (DNG, CR2, CR3, NEF, ARW, RAF, ORF, RW2) go through `rawpy` but never through `rawpy.postprocess()`. The loader reads the visible photosite mosaic, subtracts black levels, scales by white levels, applies linear channel gains from camera metadata normalised to green = 1 (or `--raw-gains`), and reconstructs full RGB with bilinear CFA interpolation. It applies no camera colour matrix, tone curve, gamma, denoise, sharpening, lens correction or auto brightness. Non-Bayer files such as sRAW, Foveon and linear DNG are rejected with a message to supply scene-linear `.npy`/`.npz` instead. Use `film-sim inspect photo.NEF` to read the mosaic and calibration tags without interpolating.

If you need an input path with no spatial interpolation at all, supply scene-linear RGB planes in `.npy`/`.npz`.

No RAW files handy? Get one from [raw.pixls.us](https://raw.pixls.us/) (free sample library, mostly CC0) or Wikimedia Commons. Use a native Bayer file (CR2/CR3, NEF, ARW, PEF, ORF, RW2, mosaic DNG); avoid sRAW, X-Trans RAF, X3F and linear DNG.

## Demo renders

The committed gallery images are 8-bit display previews of the 16-bit outputs; the raw `.npz` files are not committed because of their size. Commands for reproducing every image are in [`examples/renders/README.md`](examples/renders/README.md). The scene is synthetic vector-style art authored directly in linear light. Bright lamps, windows and neon in the input are part of the depicted light sources; film halation is added only by the base-reflection step in the simulation.

### Real photo: before / negative / positive

Pentax K-3 Mark III RAW ([raw.pixls.us](https://raw.pixls.us/data/Pentax/K-3%20Mark%20III/IMGP9854.PEF)), cropped to 2400x1600. The left image is the bare RAW decode with only the sRGB display transfer; the other two are the simulated negative and the fixed-curve positive.

| Bare RAW decode | Film-sim raw negative | Film-sim inverted positive |
|---|---|---|
| ![Before](examples/renders/castle_before.jpg) | ![Negative](examples/renders/castle_negative.jpg) | ![Positive](examples/renders/castle_positive.jpg) |

```powershell
film-sim render IMGP9854.PEF -o renders/castle --crop 1700,1100,2400,1600 --inverted --stem castle
```

## Tests

```powershell
pytest -q
```

The 54 tests cover spectral transport and halation, blue-longer crosstalk and band validation, Poisson crystal statistics and characteristic curves for all stocks, dye-cloud diffusion and counting noise, scanning and fixed inversion, 8/16-bit PNG encoding, raw NPZ and manifest integrity, canonical and camera RAW loading (synthetic mosaics), non-finite input rejection, cropping, and CLI behaviour. CI runs on Linux and Windows with Python 3.11 and 3.13.

## Limits

The model uses smooth idealised spectra rather than measured dye or sensitization data, one diffuse base bounce with a Gaussian spread, and a thinned Poisson crystal field with three size/sensitivity classes per layer. It omits crystal growth and ripening, reciprocity failure, development adjacency and DIR-coupler effects, multiple reflections, lens aberrations, dust, scratches and scanner flare. The positive inverter is a fixed approximation that compresses high densities; the raw negative arrays are the primary data. See [`docs/PHYSICS.md`](docs/PHYSICS.md) for the model details and simplifications.

## License

MIT. See [`LICENSE`](LICENSE).
