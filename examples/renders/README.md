# Demo renders

All images use the synthetic scene in `examples/demo_scene.npz` (1500 x 1000, 3:2, 24 um pixel pitch, filling the 36 x 24 mm frame). The committed PNGs are 8-bit display previews of the 16-bit outputs. Raw `.npz` files are not committed because each is about 80 MB; run the commands below to regenerate them and the manifests.

| File | Content | Command from the repo root |
|---|---|---|
| `generic400_positive.png` | `generic400` inverted positive | `film-sim render examples/demo_scene.npz -o renders/generic400 --stock generic400 --oversample 3 --seed 0 --inverted --stem generic400` |
| `generic400_negative.png` | Raw negative display preview from the same render | same as above |
| `remjetfree800_positive.png` | `remjetfree800` inverted positive | `film-sim render examples/demo_scene.npz -o renders/remjet800 --stock remjetfree800 --oversample 3 --seed 0 --inverted --stem remjetfree800` |
| `blue_longer_positive.png` | `generic400 --blue-longer` inverted positive | `film-sim render examples/demo_scene.npz -o renders/blue-longer --blue-longer --oversample 3 --seed 0 --inverted --stem blue-longer` |
| `halation_compare.png` | Crops around the car tail lights from the three positives | made from the PNGs above |
| `contact_sheet.png` | Gallery used in the README | made from the PNGs above |

`demo_scene_view.png` in the parent folder is the input scene with the sRGB transfer function applied, not a film simulation. Glow around lamps and neon in the input is part of the scene. Film halation, counting grain, dye-cloud blur and the orange mask are produced by the simulation.

Local renders written to `renders/` or `out/` at the repo root are ignored by git.
