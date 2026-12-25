# facecheck: is a reader mark on our page, or on the sheet across the gap?

Ink readers read about 17 layers around a traced face. On tightly wound scrolls the next sheet is often inside that window, so a mark could come from it. This test erases one sheet at a time in the raw scan and reads again.

## Steps

Input: a traced surface `out/<run>/tifxyz_fl/{x,y,z}.tif` with its trust map `facelock_conf.npy`, and its layer stack `out/<run>/read_fl/thick.zarr` (the stack the ink reader takes, 79 layers, face at layer 39).

1. `python facing.py <run> -` finds our page's face and the facing sheet's edge in every column, from the raw scan only. Writes `out/<run>/facing.npz`.
2. `python facetest.py <run>` builds four stacks in `out/<run>/ft/`:
   - `snap`: both sheets, every column moved so the face is the middle layer
   - `blank`: facing sheet erased (replaced by the gap's own grey)
   - `alone`: our page erased, facing sheet kept
   - `slide`: facing sheet swapped for the one 4.2 mm further along
3. `bash run.sh <run> v4 <reader-v4.pth> [cuda|directml|cpu]`, and the same for `m4` and `v3`. Uses the `vesuvius` package's ink inference (`--device directml` needs ScrollPrize/villa PR #3085).
4. `python facescore.py <run> <marks.txt|-> <out.png>` prints the lit share (>= 128) per stack and reader, and per mark if a marks file is given (`name x y z` per line). Writes the picture.

## Rule (fixed before the first read)

A mark is OUR PAGE if it keeps at least 60% of its lit area with the facing sheet erased and at most 25% with our page erased; FACING SHEET if the reverse; otherwise undecided.

## Known letters, share of trusted page lit forward

| scroll | reader | both sheets | facing erased | our page erased | facing swapped |
|---|---|---|---|---|---|
| PHerc0358 | V4 | .115 | .117 | .008 | .118 |
| PHerc0358 | m4 | .141 | .146 | .000 | .146 |
| PHerc0306B | V4 | .043 | .042 | .012 | .021 |
| PHerc0306B | m4 | .074 | .077 | .002 | .035 |
| PHerc0306B | V3 | .066 | .075 | .004 | .025 |
| PHerc0343 | V4 | .087 | .088 | .002 | .027 |
| PHerc0343 | m4 | .133 | .129 | .001 | .085 |
| PHerc0343 | V3 | .116 | .136 | .001 | .052 |

Pictures: `images/` (top row V4, bottom row m4; columns as in the table).

## Limits

- Every known case is ink on our own page. The test has not been shown to say FACING SHEET.
- It shows a mark does not need the facing sheet. A papyrus feature of our own page passes too.
- Swapping the facing sheet halves the lit letters on PHerc0306B and PHerc0343: what lies across the gap changes the readers' output.
- On PHerc0306B, V4 keeps 28% with our page erased, just over the 25% line (faint blobs, no letters).

## Cost

About 10 minutes per page for three readers, both directions, on an AMD graphics card through DirectML; a few minutes of CPU for steps 1 and 2.
