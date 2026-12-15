# Demo renders

All images here come from the synthetic scene in `examples/demo_scene.npz` (1500 × 1000, 3:2, 24 µm pixel pitch, fills the 36 × 24 mm frame).

The committed PNGs are **8-bit display previews** of the full 16-bit outputs, kept small for GitHub. The raw `.npz` files are not committed (each is ~80 MB); run the commands below to regenerate the complete 16-bit/raw deliverables, manifests and SHA-256 hashes.

| File | Content | Command (from repo root) |
|---|---|---|
| `generic400_positive.png` | `generic400`, standard spectra, inverted positive | `film-sim render examples/demo_scene.npz -o renders/generic400 --stock generic400 --oversample 3 --seed 0 --inverted --stem generic400` |
| `generic400_negative.png` | same render, raw negative (`_negative_view.png`, sRGB display transfer only) | same as above |
| `remjetfree800_positive.png` | `remjetfree800`, inverted positive | `film-sim render examples/demo_scene.npz -o renders/remjet800 --stock remjetfree800 --oversample 3 --seed 0 --inverted --stem remjetfree800` |
| `blue_longer_positive.png` | `generic400` with `--what-if blue-longer`, inverted positive | `film-sim render examples/demo_scene.npz -o renders/blue-longer --what-if blue-longer --oversample 3 --seed 0 --inverted --stem blue-longer` |
| `halation_compare.png` | native-resolution crops around the car tail lights from the three inverted positives | — |
| `contact_sheet.png` | 2 × 2 gallery used in the README | — |

`demo_scene_view.png` in the parent folder is the input scene displayed with the sRGB transfer function only; it is not a film simulation. The glow around lamps and neon in the input is part of the depicted light sources. Film halation, dye-cloud blur, counting grain and the orange mask are produced by the simulation.

To keep your own renders out of git, write them to `renders/` or `out/` at the repo root; both are ignored.
