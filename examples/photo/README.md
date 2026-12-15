# Photo example from a real RAW file

The previews here (`castle_positive.jpg`, `castle_negative.jpg`) were rendered from a real camera RAW file, not the synthetic scene in `examples/demo_scene.npz`. They are downscaled JPEG previews of the 16-bit PNG outputs. The 32 MB RAW file itself is not committed to this repository.

## Source file

| | |
|---|---|
| File | `IMGP9854.PEF` (Pentax K-3 Mark III, Bayer mosaic, 6224 x 4160 visible) |
| Downloaded from | raw.pixls.us, the free RAW sample library used by darktable/RawTherapee testing |
| Direct download | <https://raw.pixls.us/data/Pentax/K-3%20Mark%20III/IMGP9854.PEF> |
| License | raw.pixls.us uploads are released by the uploader under CC0. Check the file's gallery page on raw.pixls.us before redistributing it yourself. |

## Reproduce it

```powershell
film-sim inspect IMGP9854.PEF
film-sim render IMGP9854.PEF -o renders/castle --crop 1700,1100,2400,1600 --stock generic400 --oversample 3 --seed 0 --inverted --stem castle
```

Notes:

- `--crop X,Y,W,H` is in input pixels. A full 26 MP frame at `--oversample 3` would need about 234 million microcells, above the CLI limit, so a crop is used. Crops up to about 6.6 million pixels fit at oversampling 3.
- The render writes the usual raw `.npz`, 16-bit negative PNG, negative view and inverted positive, plus a manifest with the source metadata and crop.
- The inverted positive uses the fixed print curve, so colours look muted next to the camera JPEG. The raw negative arrays are the primary output.

## Finding your own RAW file

Good sources for a demo image:

- **raw.pixls.us** — free library of camera RAW files (mostly CC0, check each file). Browse the gallery on the site, or clone the Git LFS mirror and take one file: `git clone https://raw.pixls.us/data.lfs.git`. Individual files also download directly from `https://raw.pixls.us/data/<Make>/<Model>/<file>`.
- **Wikimedia Commons** — many freely licensed `.NEF`, `.CR2`, `.ARW` and `.DNG` originals. Search Commons, open the file page, check the licence, and download the original rather than a thumbnail.
- **rawsamples.ch** — per-camera sample files. Rights stay with each photographer, so check the licence stated for the file.

Pick a file format film-sim can read as a plain Bayer mosaic:

- Good: Canon `.CR2`/`.CR3`, Nikon `.NEF`, Sony `.ARW`, Pentax `.PEF`/camera DNG, Olympus/OM `.ORF`, Panasonic `.RW2`.
- Avoid: Canon sRAW (stacked multi-channel file, rejected), Fujifilm X-Trans `.RAF` (the bilinear reconstruction here assumes a 2x2 Bayer pattern), Sigma `.X3F`, linear DNGs that are already demosaiced, and JPEG/PNG files.
- For a useful demo, prefer a daylight scene with saturated colour, bright highlights against dark areas (halation shows there), fine detail and shadow (grain shows there), and landscape 3:2 framing.

Do not commit the RAW file itself (typically 25–60 MB). Commit the rendered previews, the source URL and licence note, and the exact render command instead, as done here.
