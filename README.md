# Cross-checking scroll traces

Two small Python tools for the Vesuvius Challenge scrolls.

- **`crosscheck.py`** compares two traces of the same sheet made by two unlike tools and keeps only the parts where they agree. What is left is much more likely to be on the right sheet. No published surface is needed.
- **`pacegrow.py`** is the second tracer to compare against. It grows a surface from one seed point using only the raw scan. No surface prediction, no trained model, no GPU.

Both read and write normal tifxyz folders, so the results open in VC3D and work with the existing rendering and ink tools.

## Why

If an ink reader shows nothing, there are two possible reasons: the papyrus is blank, or the trace slipped onto the next sheet. The reader's picture looks the same either way. On an unread scroll there is no answer key to check the trace against.

GrowPatch (`vc_grow_seg_from_seed`) follows the surface prediction. `pacegrow.py` follows the papyrus face in the raw scan. Because they work from different information, they mostly go wrong in different places.

## Does it work?

We checked on three scrolls that do have a published surface: PHerc0358, PHerc0306B and PHerc0343. "Right" means within 6 voxels of the published surface.

![GrowPatch before and after the cross-check on three scrolls](images/crosscheck.png)

GrowPatch traces, about 16 mm (PHerc0358) or 15 mm wide, before and after keeping only what `pacegrow.py` agrees with:

| Scroll and start | Right before | Right after | Surface kept | Wrong area removed | Right area lost |
|---|---|---|---|---|---|
| PHerc0358, 1 | 76% | 97% | 57% | 91% | 22% |
| PHerc0358, 2 | 70% | 96% | 53% | 92% | 22% |
| PHerc0358, 3 | 78% | 96% | 61% | 90% | 23% |
| PHerc0306B, 1 | 98% | 100% | 77% | 100% | 22% |
| PHerc0306B, 2 | 72% | 96% | 55% | 93% | 32% |
| PHerc0343, 1 | 63% | 94% | 41% | 92% | 30% |
| PHerc0343, 3 | 43% | 68% | 19% | 89% | 67% |
| **Average** | **71%** | **92%** | **52%** | **92%** | **31%** |

Is a second tracer really needed, or would a simpler rule do? We let each rule keep the same amount of surface. This was scored with our research script, which differs by a point or two from the table above:

| What we kept | Right |
|---|---|
| Everything | 71% |
| The part nearest the start | 81% |
| Where GrowPatch agrees with itself, start moved slightly | 86% |
| Where GrowPatch agrees with itself, other random seed | 87% |
| **Where `pacegrow.py` agrees** | **93%** |

At one start (PHerc0343, 1) the moved start did equally well. Nowhere did a simpler rule do better.

## What it does not do

- **It is a filter, not a proof.** On PHerc0343 start 3, only 68% of what survived was right.
- **It loses good surface too**, about a third on average.
- **`pacegrow.py` is not a better tracer than GrowPatch.** It was closer to the published surface on PHerc0358, the scroll it was developed on. On the other two scrolls GrowPatch was closer at 3 of 4 starts. Its value here is that it is different.
- **Seven starts on three scrolls is a small test.** The three PHerc0358 starts overlap, so they count for less than three.
- **Two starts are not in the table.** We set them aside before running the cross-check. At PHerc0306B start 3 the published surface follows no clear sheet, and the cross-check did not help (15% right before, 14% after). At PHerc0343 start 2 the seed sits in an air gap, and `pacegrow.py` traced almost nothing.
- The 6-voxel limit was fixed before the first run. The comparison with simpler rules was added afterwards, to try to break the result.

## Use

```
pip install -r requirements.txt
```

**1. Trace a square with `pacegrow.py`.** Arguments: scroll, volume, output folder, seed x y z, scroll centre x y, half width and half height, all in full-resolution voxels. Scan blocks are downloaded from the public bucket and cached in `./cache` (set `SCROLL_CACHE` to move it).

```
python pacegrow.py PHerc0358 20250821151737-9.362um-1.2m-113keV-masked.zarr out/ours 2291.3 4070.7 9295.4 3458 4432 850 850
```

**2. Trace the same start with GrowPatch**, in VC3D or with `vc_grow_seg_from_seed`.

**3. Cross-check.**

```
python crosscheck.py out/growpatch out/ours out/checked
```

`out/checked` is the GrowPatch surface with the unconfirmed points removed, plus `agree.tif`, the map of what was kept. Swap the first two arguments to filter the `pacegrow.py` surface instead. If one trace was made in a cropped volume, add the crop origin with `--shift-a X Y Z`. If you have a published surface, `--reference` prints the figures in the table above and `--png` draws the map.

`crosscheck.py` does not care which tools made the two traces.

## How `pacegrow.py` works

It fills a grid outward from the seed, one cell every 4 voxels. Each new cell is predicted from the cells around it, then moved onto the papyrus face found in the raw scan within 4 voxels of that prediction. The search is kept that short so a single step cannot reach the next sheet. Cells where no clear face is found are placed on the prediction and marked as not confident. At the end every cell is checked again from all sides. The settings are listed at the top of the script.

Known limits: it needs a seed on a papyrus face, small moves of the seed can change the result, and it reads only 8-bit volumes stored as uncompressed 128-voxel blocks.

`pacescore.py` scores a `pacegrow.py` surface against a reference in more detail.

## Licence

MIT. AI assistance was used in writing the code.

## Also here

`facecheck/`: is a reader mark on our page, or on the sheet across the gap? A test on known letters in three scrolls. See `facecheck/README.md`.
