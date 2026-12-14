# Magik Make Tiles (SEGS)

Extract this folder into `ComfyUI/custom_nodes/`, then restart ComfyUI.
Find the node under **Magik**.

**Magik Make Tiles (SEGS)** (`MagikMakeTileSEGS`) covers the input image with a
regular grid of tiles and returns them as Impact Pack `SEGS`, so tile-based
detailer workflows process an image region by region. Feed in an `IMAGE`, set
the tile size, and connect the `SEGS` output to any SEGS consumer such as
Impact Pack's detailer-pipe nodes.

- Inputs: `images` (IMAGE), `bbox_width`/`bbox_height` (default 512, 64–4096,
  step 8), `crop_factor` (3.0, 1.0–10.0), `min_overlap` (5, 0–512),
  `filter_segs_dilation` (20, −255–255), `mask_irregularity` (0.0, 0.0–1.0),
  `irregular_mask_mode` (`Reuse fast` / `Reuse quality` / `All random fast` /
  `All random quality`). Optional: `filter_in_segs_opt` and
  `filter_out_segs_opt` (SEGS). Output: `SEGS`.
- With `filter_in_segs_opt`, tiling is limited to the area those SEGS cover;
  `filter_out_segs_opt` excludes its area. Both are dilated by
  `filter_segs_dilation` (negative values shrink). Tiles whose mask ends up all
  zero are skipped.
- Overlap is spread evenly across the grid and tiles are clamped to the image
  edges. `min_overlap` is automatically lowered when it reaches half of the
  smaller bbox dimension, and bbox sizes are clamped to the image resolution.
- `mask_irregularity` > 0 replaces the hard rectangular mask with a soft
  random one (bbox/overlap are auto-compensated); `irregular_mask_mode`
  controls whether that mask is reused for every tile (at fast or quality
  resolution) or regenerated per tile. Corner regions are pad-filled so edge
  tiles keep coverage.

**Required dependency: `comfyui-impact-pack` (ComfyUI Impact Pack).** The node
imports `impact.core`/`impact.utils` at load time, so Impact Pack must be
installed in `custom_nodes/` for this pack to load.
