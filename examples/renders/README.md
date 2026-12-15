# Demo renders

The synthetic images use `examples/demo_scene.npz` (1500 x 1000, 3:2, 24 um pixel pitch, filling the 36 x 24 mm frame). The castle images use a real Pentax K-3 Mark III RAW file. Committed files are 8-bit previews; full outputs are 16-bit PNG and float32 NPZ, and are not committed because of their size.

| File | Content | Command from the repo root |
|---|---|---|
| `generic400_positive.png` | `generic400` cinematic positive | `film-sim render examples/demo_scene.npz -o renders/generic400 --stock generic400 --look cinematic --oversample 3 --seed 0 --stem generic400` |
| `remjetfree800_positive.png` | `remjetfree800` cinematic positive | `film-sim render examples/demo_scene.npz -o renders/remjet800 --stock remjetfree800 --look cinematic --oversample 3 --seed 0 --stem remjet800` |
| `blue_longer_positive.png` | `generic400 --blue-longer` cinematic positive | `film-sim render examples/demo_scene.npz -o renders/blue-longer --blue-longer --look cinematic --oversample 3 --seed 0 --stem blue-longer` |
| `generic400_negative.png` | Raw negative preview, optional extra | add `--negative` to the `generic400` command |
| `castle_before.jpg` | Bare RAW decode of the castle crop, sRGB display transfer only | not a film-sim render |
| `castle_positive.jpg` | Castle cinematic positive | `film-sim render IMGP9854.PEF -o renders/castle --crop 1700,1100,2400,1600 --look cinematic --negative --stem castle` |
| `castle_negative.jpg` | Castle raw negative preview, optional extra | same as above |
| `ui.jpg` | Local web UI after a small render | `film-sim serve` |
| `halation_compare.png` | Tail-light crops from the three synthetic positives | made from the PNGs above |
| `contact_sheet.png` | Gallery used in the README | made from the PNGs above |

The castle RAW comes from raw.pixls.us: <https://raw.pixls.us/data/Pentax/K-3%20Mark%20III/IMGP9854.PEF>. Only the previews are committed, not the 32 MB PEF.

`demo_scene_view.png` in the parent folder is the input scene with the sRGB transfer function applied, not a film simulation. Glow around lamps and neon in the input is part of the scene. Film halation, counting grain, dye-cloud blur and the orange mask are produced by the simulation.

Local renders written to `renders/` or `out/` at the repo root are ignored by git.
