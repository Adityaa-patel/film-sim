# film-sim

Take a raw frame and expose it through a physical 35 mm colour-negative film model: silver-halide crystals, three emulsion layers, development into dye clouds, base-reflection halation, and a positive print. The positive is the normal output. The raw negative scan is an optional extra.

![film-sim demo renders](examples/renders/contact_sheet.png)

The gallery shows three cinematic positive renders and the optional raw-negative preview. The model produces the grain, halation and colour response; no grain texture, halation asset or film LUT is applied.

## Install

Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[raw,examples,dev]"
```

`raw` adds rawpy for camera RAW files, `examples` adds Pillow for the demo scene script, and `dev` adds pytest. The core needs only NumPy and SciPy.

## Web UI

```powershell
film-sim serve
```

This opens a local page at `http://127.0.0.1:8000/`. Drop in a RAW, `.npy` or `.npz` frame, choose a stock, look, exposure, seed and oversampling, and develop a positive. The raw negative preview is a checkbox, not the main result. Files are processed locally; uploads are capped at 260 MB.

![film-sim web UI](examples/renders/ui.jpg)

`film-sim serve --no-open --port 9000` starts it without opening a browser. The UI and the CLI use the same simulation code.

## CLI

```powershell
film-sim render examples/demo_scene.npz -o renders/generic400 --stem generic400
film-sim render examples/demo_scene.npz -o renders/remjet800 --stock remjetfree800 --stem remjet800
film-sim render examples/demo_scene.npz -o renders/blue-longer --blue-longer --stem blue-longer
film-sim render examples/demo_scene.npz -o renders/cinematic --look cinematic --stem cinematic
```

The positive is written automatically. `--look cinematic` uses the more graphic print: more contrast and chroma, less literal than the calibrated `natural` print. Add `--negative` if you also want the raw negative PNG previews:

```powershell
film-sim render examples/demo_scene.npz -o renders/negative --negative --stem negative
```

Camera RAW files and scene-linear arrays work the same way:

```powershell
film-sim render photo.CR3 -o renders/photo
film-sim render photo.CR3 -o renders/photo --negative
```

Use `--crop X,Y,W,H` for full-frame RAW files above the micro-lattice limit, and `film-sim inspect photo.CR3` to read the bare mosaic without rendering.

## Outputs

For a stem `NAME`:

| File | Contents |
|---|---|
| `NAME_positive.png` | Primary output: 16-bit sRGB-encoded positive. |
| `NAME_film_data.npz` | Per-pixel float32 data: `positive_linear`, `raw_scanner_linear`, `status_density`, `dye_density_ymc`, `developed_crystals_per_um2`, `absorbed_photons_per_um2`, `halation_absorbed_photons_per_um2`, labels and `metadata_json`. |
| `NAME_negative_raw_16bit.png` | Only with `--negative`: raw negative quantised linearly to 16 bits. |
| `NAME_negative_view.png` | Only with `--negative`: 8-bit negative preview. |
| `NAME_manifest.json` | Parameters, positive calibration, transport matrices, development statistics, file hashes. |

```python
from film_sim.io import load_film_data

data = load_film_data("renders/generic400/generic400_film_data.npz")
positive = data["positive_linear"][420, 610]   # R, G, B
dyes = data["dye_density_ymc"][420, 610]       # yellow, magenta, cyan
```

The positive transform is fixed per stock, spectrum and look: complementary dye mapping, a neutral mid-grey calibration from the model, a print-contrast curve and a saturation step. `natural` uses the calibrated contrast and chroma; `cinematic` increases both for a more graphic result. No image histogram or auto exposure is used. Details are in [`docs/PHYSICS.md`](docs/PHYSICS.md).

## Film model

| Stage | Implementation |
|---|---|
| Raw input | Scene-linear float RGB, or camera RAW read as a visible photosite mosaic. Camera RAW loading subtracts black levels, applies metadata white-balance gains normalised to green, and uses bilinear CFA reconstruction. It never calls `rawpy.postprocess()`. |
| Spectral stack | 360–780 nm grid at 5 nm. Blue-, green- and red-sensitive layers with a yellow filter, wavelength-dependent halide absorption and a diffuse base reflection. |
| Latent image | Fast, medium and slow crystal populations. A crystal develops with probability `P(Poisson(lambda) >= m)`, plus fog. |
| Development | Poisson thinning on a micro-lattice gives developed crystal counts; each crystal leaves a Gaussian dye cloud. Summed yellow, magenta and cyan densities form the negative. |
| Scan | Beer–Lambert transmittance through the dyes, support and orange mask, integrated against a 5500 K scanner illuminant and broadband RGB responses. |
| Positive | Fixed print transform from the simulated dye densities, with `natural` and `cinematic` look presets. |

For `generic400`, the matched band absorptions are about R 0.624, G 0.569, B 0.625. Base-reflected fractions are R 0.046, G 0.036, B 0.001; the red and green halation return fractions are 0.024 and 0.020. Halation strength falls exponentially with `anti_halation_od`. See [`docs/PHYSICS.md`](docs/PHYSICS.md) for the equations.

## Command line reference

```text
film-sim render INPUT -o DIR [--stock generic400|remjetfree800|finegrain100]
                          [--look natural|cinematic]
                          [--seed 0] [--oversample 3] [--exposure-stops 0.0]
                          [--blue-longer] [--red-wavelength-nm N]
                          [--green-wavelength-nm N] [--blue-wavelength-nm N]
                          [--negative] [--stem render] [--crop X,Y,W,H]
                          [--raw-wb metadata|daylight|none] [--raw-gains R,G,B]
film-sim inspect INPUT
film-sim stocks
film-sim physics [--stock STOCK] [--blue-longer] [wavelength options]
film-sim serve [--host 127.0.0.1] [--port 8000] [--no-open]
```

`--blue-longer` moves the blue record and the blue-sensitive layer from 450 nm to 700 nm, past red at 650 nm. All transport and halation matrices are recomputed; `--blue-wavelength-nm` overrides the preset. Bands must fit inside the 360–780 nm grid with their 3-sigma tails.

`--look` selects `natural` (the calibrated print, default) or `cinematic` (more contrast and chroma). Both are fixed transforms and both write the same raw film data.

`--oversample` is 3 by default and accepts 3 to 8. Memory and time grow with its square. The CLI refuses grids above 60 million microcells per layer and prints a note above 25 million. Crops up to about 6.6 million pixels fit at oversampling 3.

## Real photo example

Pentax K-3 Mark III RAW from [raw.pixls.us](https://raw.pixls.us/data/Pentax/K-3%20Mark%20III/IMGP9854.PEF), cropped to 2400×1600. The left image is a bare RAW decode with only the sRGB transfer; the middle is the film-sim positive in the `cinematic` look; the right is the optional raw negative.

| Bare RAW decode | Film-sim positive | Raw negative (extra) |
|---|---|---|
| ![Before](examples/renders/castle_before.jpg) | ![Positive](examples/renders/castle_positive.jpg) | ![Negative](examples/renders/castle_negative.jpg) |

```powershell
film-sim render IMGP9854.PEF -o renders/castle --crop 1700,1100,2400,1600 --look cinematic --negative --stem castle
```

## Stocks

| Preset | ISO | Anti-halation OD | Base-scatter sigma | Notes |
|---|---:|---:|---:|---|
| `generic400` | 400 | 0.55 | 40 um | Default. 6 crystals/um² in three populations. |
| `remjetfree800` | 800 | 0.02 | 48 um | Weak anti-halation underlayer; stronger and wider halation. |
| `finegrain100` | 100 | 1.0 | 30 um | 13 smaller crystals/um², tighter clouds. |

All three are idealised stocks, not measured product profiles. `--exposure-stops` scales film-plane photon exposure by `2 ** stops`.

## Raw input

Canonical input is floating-point scene-linear RGB in `.npy` or `.npz`, shape `(H, W, 3)`, values ≥ 0. `.npz` may use the keys `rgb`, `scene_linear`, `scene_linear_rgb`, `raw` or `image`. Loaded values are not clipped, normalised or tone-mapped; integer arrays are rejected.

Camera RAW files use the visible Bayer mosaic. The loader applies black subtraction, white-level scaling, linear metadata gains normalised to green, and bilinear CFA reconstruction. It applies no camera colour matrix, tone curve, denoise, sharpening or auto brightness. sRAW, Foveon, X-Trans RAF and linear DNG are rejected with a message to supply `.npy`/`.npz` instead.

No RAW files handy: [raw.pixls.us](https://raw.pixls.us/) is a free sample library (mostly CC0), and Wikimedia Commons hosts freely licensed RAW originals. Use a native Bayer file; avoid sRAW, X-Trans RAF, X3F and linear DNG.

## Tests

```powershell
pytest -q
```

There are 59 tests covering spectral transport and halation, blue-longer crosstalk and band validation, crystal statistics and stock curves, dye-cloud diffusion, positive calibration and colour order, natural/cinematic looks, scanning, 8/16-bit PNG encoding, NPZ/manifest integrity, raw loading and crop handling, the local web server, and CLI behaviour. CI runs on Linux and Windows with Python 3.11 and 3.13.

## Limits

The model uses smooth idealised spectra, a single diffuse base bounce, and three crystal size/sensitivity classes per layer. It omits crystal growth, reciprocity failure, development adjacency and DIR-coupler effects, multiple reflections, lens aberrations and dust/scratches. The positive is a fixed print transform, not a calibrated product profile; the raw film data is the physical source. See [`docs/PHYSICS.md`](docs/PHYSICS.md).

## License

MIT. See [`LICENSE`](LICENSE).
