# Demo renders

The synthetic images use `examples/demo_scene.npz` (1500 x 1000, 3:2, 24 um pixel pitch, filling the 36 x 24 mm frame). The castle images use a real Pentax K-3 Mark III RAW file. The committed files are 8-bit previews; raw `.npz` outputs are not committed because each is about 80 MB.

| File | Content | Command from the repo root |
|---|---|---|
| `generic400_positive.png` | `generic400` inverted positive | `film-sim render examples/demo_scene.npz -o renders/generic400 --stock generic400 --oversample 3 --seed 0 --inverted --stem generic400` |
| `generic400_negative.png` | Raw negative display preview from the same render | same as above |
| `remjetfree800_positive.png` | `remjetfree800` inverted positive | `film-sim render examples/demo_scene.npz -o renders/remjet800 --stock remjetfree800 --oversample 3 --seed 0 --inverted --stem remjetfree800` |
| `blue_longer_positive.png` | `generic400 --blue-longer` inverted positive | `film-sim render examples/demo_scene.npz -o renders/blue-longer --blue-longer --oversample 3 --seed 0 --inverted --stem blue-longer` |
| `castle_before.jpg` | Bare RAW decode of the castle crop with sRGB display transfer, for comparison | not a film-sim render |
| `castle_negative.jpg` | Castle raw negative preview | `film-sim render IMGP9854.PEF -o renders/castle --crop 1700,1100,2400,1600 --inverted --stem castle` |
| `castle_positive.jpg` | Castle inverted positive preview | same as above |
| `halation_compare.png` | Crops around the car tail lights from the three synthetic positives | made from the PNGs above |
| `contact_sheet.png` | Synthetic gallery used in the README | made from the PNGs above |

The castle RAW comes from raw.pixls.us: <https://raw.pixls.us/data/Pentax/K-3%20Mark%20III/IMGP9854.PEF> (CC0 sample; check the gallery page before redistributing the RAW itself). Only the previews are committed, not the 32 MB PEF.

`demo_scene_view.png` in the parent folder is the input scene with the sRGB transfer function applied, not a film simulation. Glow around lamps and neon in the input is part of the scene. Film halation, counting grain, dye-cloud blur and the orange mask are produced by the simulation.

Local renders written to `renders/` or `out/` at the repo root are ignored by git.
