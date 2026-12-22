"""Tier 2 tests for the Magik Make Tiles (SEGS) ComfyUI node.

These run without a ComfyUI install and without the Impact Pack: impact,
impact.core and impact.utils are stubbed via sys.modules (same conventions as
comfyui-magik-metadata-extract/tests/test_node.py), and the pack directory
(its name contains hyphens, so it cannot be imported by name) is loaded as a
synthetic package.

The stubs mimic the production Impact Pack source (ComfyUI 0.48.2 era,
modules/impact layout, verified read-only against
/mnt/PNY1To/comfyui/custom_nodes/comfyui-impact-pack):

- utils.resize_mask adds a batch dimension (make_4d_mask), interpolates and
  squeezes only ONE dimension, so it returns (1, ih, iw). This is the exact
  contract that the TestFilterSegs regression cases depend on: the node must
  drop the leading singleton before indexing filter masks as plain (h, w).
- utils.make_crop_region / normalize_region replicate the production
  expand-and-clamp behavior.
- utils.dilate_mask replicates square-kernel dilation/erosion semantics
  (shift-based instead of cv2.dilate/cv2.erode, no OpenCV dependency).
- core.SEG is the same 7-field namedtuple with defaults=[None].
- core.mask_to_segs is simplified to one SEG per mask channel (the node only
  consumes the combined=True path and reads b[0].crop_region).
- core.random_mask fills the bbox region with thresholded noise and records
  the size/factor/seed it was called with, so irregular-mask mode tests can
  assert which resolution each mode uses and that each tile gets a distinct
  seed (upstream MakeTileSEGS passes seed=j * n_horizontal + i).

    python3 tests/test_magik_make_tiles_segs.py
"""

import importlib.util
import os
import sys
import types
import unittest
from collections import namedtuple

import numpy as np
import torch

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_NAME = "magik_make_tiles_segs_pkg"

SEG = namedtuple("SEG",
                 ['cropped_image', 'cropped_mask', 'confidence', 'crop_region',
                  'bbox', 'label', 'control_net_wrapper'],
                 defaults=[None])

# Recorded calls for the irregular-mask mode tests.
RANDOM_MASK_CALLS = []
ADAPTIVE_PASTE_CALLS = []


# ---------------------------------------------------------------------------
# Impact Pack stubs (see module docstring for fidelity notes)
# ---------------------------------------------------------------------------

def _core_random_mask(mask, bbox, factor, size=128, seed=0):
    RANDOM_MASK_CALLS.append({"size": size, "factor": factor, "seed": seed})
    x1, y1, x2, y2 = bbox
    rng = np.random.default_rng(seed)
    noise = rng.random((y2 - y1, x2 - x1)).astype(np.float32)
    mask[y1:y2, x1:x2] = (noise > factor).astype(np.float32)


def _core_adaptive_mask_paste(dest_mask, src_mask, bbox):
    ADAPTIVE_PASTE_CALLS.append(bbox)
    x1, y1, x2, y2 = bbox
    h = min(src_mask.shape[0], y2 - y1)
    w = min(src_mask.shape[1], x2 - x1)
    dest_mask[y1:y1 + h, x1:x1 + w] = np.maximum(
        dest_mask[y1:y1 + h, x1:x1 + w], src_mask[:h, :w])


def _core_segs_to_combined_mask(segs):
    shape, seglist = segs
    mask = np.zeros(shape, dtype=np.uint8)  # production accumulator is uint8
    for seg in seglist:
        cropped_mask = seg.cropped_mask
        cropped_mask = cropped_mask.cpu().numpy() if isinstance(cropped_mask, torch.Tensor) else cropped_mask
        if cropped_mask.ndim == 3:
            cropped_mask = cropped_mask.max(axis=0)
        cx1, cy1, cx2, cy2 = seg.crop_region
        mask[cy1:cy2, cx1:cx2] |= (cropped_mask * 255).astype(np.uint8)
    return torch.from_numpy(mask.astype(np.float32) / 255.0)


def _core_mask_to_segs(mask, combined, crop_factor, bbox_fill, drop_size=1,
                       label='A', crop_min_size=None, detailer_hook=None,
                       is_contour=True):
    drop_size = max(drop_size, 1)
    if mask is None:
        return ([],)
    if isinstance(mask, torch.Tensor):
        mask = mask.numpy()
    if len(mask.shape) == 2:
        mask = np.expand_dims(mask, axis=0)
    result = []
    for i in range(mask.shape[0]):
        mask_i = mask[i]
        indices = np.nonzero(mask_i)
        if len(indices[0]) > 0 and len(indices[1]) > 0:
            bbox = (int(np.min(indices[1])), int(np.min(indices[0])),
                    int(np.max(indices[1])) + 1, int(np.max(indices[0])) + 1)
            crop_region = _utils_make_crop_region(
                mask_i.shape[1], mask_i.shape[0], bbox, crop_factor)
            x1, y1, x2, y2 = crop_region
            cropped_mask = mask_i[y1:y2, x1:x2]
            if bbox_fill:
                bx1, by1, bx2, by2 = bbox
                cropped_mask = cropped_mask.copy()
                cropped_mask[by1 - y1:by2 - y1, bx1 - x1:bx2 - x1] = 1.0
            result.append(SEG(None, cropped_mask, 1.0, crop_region, bbox, label, None))
    return (mask.shape[1], mask.shape[2]), result


def _normalize_region(limit, startp, size):
    if startp < 0:
        new_endp = min(limit, size)
        new_startp = 0
    elif startp + size > limit:
        new_startp = max(0, limit - size)
        new_endp = limit
    else:
        new_startp = startp
        new_endp = min(limit, startp + size)
    return int(new_startp), int(new_endp)


def _utils_make_crop_region(w, h, bbox, crop_factor, crop_min_size=None):
    x1, y1, x2, y2 = bbox
    bbox_w = x2 - x1
    bbox_h = y2 - y1
    crop_w = bbox_w * crop_factor
    crop_h = bbox_h * crop_factor
    if crop_min_size is not None:
        crop_w = max(crop_min_size, crop_w)
        crop_h = max(crop_min_size, crop_h)
    kernel_x = x1 + bbox_w / 2
    kernel_y = y1 + bbox_h / 2
    new_x1 = int(kernel_x - crop_w / 2)
    new_y1 = int(kernel_y - crop_h / 2)
    new_x1, new_x2 = _normalize_region(w, new_x1, crop_w)
    new_y1, new_y2 = _normalize_region(h, new_y1, crop_h)
    return [new_x1, new_y1, new_x2, new_y2]


def _utils_make_3d_mask(mask):
    if len(mask.shape) == 4:
        return mask.squeeze(0)
    elif len(mask.shape) == 2:
        return mask.unsqueeze(0)
    return mask


def _utils_resize_mask(mask, size):
    m = mask
    if len(m.shape) == 2:
        m = m.unsqueeze(0)
    if len(m.shape) == 3:
        m = m.unsqueeze(0)
    resized = torch.nn.functional.interpolate(
        m, size=size, mode='bilinear', align_corners=False)
    # Production squeezes only the batch dimension: result is (1, ih, iw).
    return resized.squeeze(0)


def _utils_dilate_mask(mask, dilation_factor, iter=1):
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[0]
    if dilation_factor == 0:
        return mask.astype(np.float32)
    m = mask.astype(bool)
    for _ in range(max(iter, 1)):
        out = m.copy()
        if dilation_factor > 0:
            for s in range(1, dilation_factor + 1):
                out[s:, :] |= m[:-s, :]
                out[:-s, :] |= m[s:, :]
                out[:, s:] |= m[:, :-s]
                out[:, :-s] |= m[:, s:]
        else:
            for s in range(1, -dilation_factor + 1):
                out[:-s, :] &= m[s:, :]
                out[s:, :] &= m[:-s, :]
                out[:, :-s] &= m[:, s:]
                out[:, s:] &= m[:, :-s]
        m = out
    return m.astype(np.float32)


def install_impact_stubs():
    impact = types.ModuleType("impact")
    core = types.ModuleType("impact.core")
    utils = types.ModuleType("impact.utils")

    core.SEG = SEG
    core.random_mask = _core_random_mask
    core.adaptive_mask_paste = _core_adaptive_mask_paste
    core.segs_to_combined_mask = _core_segs_to_combined_mask
    core.mask_to_segs = _core_mask_to_segs

    utils.make_crop_region = _utils_make_crop_region
    utils.make_3d_mask = _utils_make_3d_mask
    utils.resize_mask = _utils_resize_mask
    utils.dilate_mask = _utils_dilate_mask

    impact.core = core
    impact.utils = utils
    sys.modules["impact"] = impact
    sys.modules["impact.core"] = core
    sys.modules["impact.utils"] = utils


def load_package():
    """Load the hyphen-named pack directory as a synthetic package."""
    for name in list(sys.modules):
        if name == PKG_NAME or name.startswith(PKG_NAME + "."):
            del sys.modules[name]
    init_path = os.path.join(PACK_DIR, "__init__.py")
    spec = importlib.util.spec_from_file_location(
        PKG_NAME, init_path, submodule_search_locations=[PACK_DIR]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[PKG_NAME] = pkg
    spec.loader.exec_module(pkg)
    return pkg


install_impact_stubs()
PKG = load_package()
NODE_CLASS = PKG.NODE_CLASS_MAPPINGS["MagikMakeTileSEGS"]

IMAGE = torch.zeros((1, 1024, 1024, 3))


def run_node(images=None, **overrides):
    defaults = dict(bbox_width=512, bbox_height=512, crop_factor=3.0,
                    min_overlap=5, filter_segs_dilation=20,
                    mask_irregularity=0, irregular_mask_mode="Reuse fast",
                    filter_in_segs_opt=None, filter_out_segs_opt=None)
    defaults.update(overrides)
    return NODE_CLASS.doit(IMAGE if images is None else images, **defaults)[0]


def make_rect_segs(h, w, x1, y1, x2, y2):
    """SEGS covering one rectangle, as Impact Pack would produce it."""
    mask = np.zeros((h, w), dtype=np.float32)
    mask[y1:y2, x1:x2] = 1.0
    return ((h, w), [SEG(None, torch.from_numpy(mask), 1.0,
                          (0, 0, w, h), (0, 0, w, h), "", None)])


def tile_mask_image_coords(seg):
    """Global (y, x) coords of every nonzero pixel of a tile mask."""
    ys, xs = np.nonzero(seg.cropped_mask > 0)
    return seg.crop_region[1] + ys, seg.crop_region[0] + xs


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRegistration(unittest.TestCase):
    def test_mappings(self):
        self.assertIn("MagikMakeTileSEGS", PKG.NODE_CLASS_MAPPINGS)
        self.assertEqual(PKG.NODE_DISPLAY_NAME_MAPPINGS["MagikMakeTileSEGS"],
                         "Magik Make Tiles (SEGS)")

    def test_node_contract(self):
        self.assertEqual(NODE_CLASS.RETURN_TYPES, ("SEGS",))
        self.assertEqual(NODE_CLASS.FUNCTION, "doit")
        self.assertEqual(NODE_CLASS.CATEGORY, "Magik")

    def test_input_types(self):
        spec = NODE_CLASS.INPUT_TYPES()
        required = spec["required"]
        self.assertEqual(set(required), {
            "images", "bbox_width", "bbox_height", "crop_factor",
            "min_overlap", "filter_segs_dilation", "mask_irregularity",
            "irregular_mask_mode"})
        # Values are ("TYPE", options-dict) tuples.
        self.assertEqual(required["bbox_width"][1]["default"], 512)
        self.assertEqual(required["bbox_height"][1]["default"], 512)
        self.assertEqual(required["crop_factor"][1]["default"], 3.0)
        self.assertEqual(required["min_overlap"][1]["default"], 5)
        self.assertEqual(required["filter_segs_dilation"][1]["default"], 20)
        self.assertEqual(required["mask_irregularity"][1]["default"], 0)
        self.assertEqual(list(required["irregular_mask_mode"][0]),
                         ["Reuse fast", "Reuse quality",
                          "All random fast", "All random quality"])
        self.assertEqual(set(spec["optional"]),
                         {"filter_in_segs_opt", "filter_out_segs_opt"})


class TestTiling(unittest.TestCase):
    def test_basic_grid(self):
        shape, segs = run_node()
        self.assertEqual(shape, (1024, 1024))
        # ceil(1024/(512-5)) = 3 tiles per axis, uniform 512px tiles.
        self.assertEqual(len(segs), 9)
        cover = np.zeros((1024, 1024), dtype=bool)
        for seg in segs:
            bx1, by1, bx2, by2 = seg.bbox
            self.assertGreaterEqual(bx1, 0)
            self.assertGreaterEqual(by1, 0)
            self.assertLessEqual(bx2, 1024)
            self.assertLessEqual(by2, 1024)
            self.assertEqual(bx2 - bx1, 512)
            self.assertEqual(by2 - by1, 512)
            cover[by1:by2, bx1:bx2] = True
        self.assertTrue(cover.all())

    def test_overlap_spread_evenly(self):
        # 1024px, 256px tiles, min_overlap 64 -> 6 tiles/axis, one shared
        # overlap budget: w_overlap_sum = 256*6-1024 = 512 over 5 gaps.
        shape, segs = run_node(bbox_width=256, bbox_height=256, min_overlap=64)
        xs = sorted({s.bbox[0] for s in segs})
        self.assertEqual(len(xs), 6)
        steps = [b - a for a, b in zip(xs, xs[1:])]
        # Even stride between interior tiles; the last tile is clamped to
        # the image edge (1024-256), which shortens the final step.
        interior = 256 - int(512 / 5)
        self.assertTrue(all(s == interior for s in steps[:-1]))
        self.assertEqual(xs[-1], 1024 - 256)

    def test_bbox_larger_than_image_clamped(self):
        shape, segs = run_node(bbox_width=4096, bbox_height=4096)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].bbox, (0, 0, 1024, 1024))

    def test_small_image(self):
        small = torch.zeros((1, 64, 96, 3))
        shape, segs = run_node(images=small)
        self.assertEqual(shape, (64, 96))
        cover = np.zeros((64, 96), dtype=bool)
        for seg in segs:
            cover[seg.bbox[1]:seg.bbox[3], seg.bbox[0]:seg.bbox[2]] = True
        self.assertTrue(cover.all())

    def test_min_overlap_auto_lowered(self):
        # 64px bbox with min_overlap 50 exceeds half the bbox dimension;
        # the node must lower it instead of producing an invalid grid.
        shape, segs = run_node(bbox_width=64, bbox_height=64, min_overlap=50)
        self.assertGreaterEqual(len(segs), 1)
        cover = np.zeros((1024, 1024), dtype=bool)
        for seg in segs:
            cover[seg.bbox[1]:seg.bbox[3], seg.bbox[0]:seg.bbox[2]] = True
        self.assertTrue(cover.all())

    def test_rectangular_bbox(self):
        shape, segs = run_node(bbox_width=640, bbox_height=384, min_overlap=300)
        self.assertGreaterEqual(len(segs), 1)
        for seg in segs:
            bx1, by1, bx2, by2 = seg.bbox
            self.assertLessEqual(bx2 - bx1, 640)
            self.assertLessEqual(by2 - by1, 384)


class TestFilterSegs(unittest.TestCase):
    """Regression tests for the 3D filter-mask indexing bug.

    resize_mask returns (1, ih, iw); indexing it with 2D slices raised
    IndexError on the first tile. These cases exercise both optional inputs
    end to end.
    """

    def test_filter_in_limits_tiles_to_region(self):
        region = make_rect_segs(1024, 1024, 0, 0, 512, 1024)  # left half
        shape, segs = run_node(filter_in_segs_opt=region,
                               filter_segs_dilation=0)
        self.assertGreaterEqual(len(segs), 1)
        for seg in segs:
            ys, xs = tile_mask_image_coords(seg)
            self.assertGreater(len(ys), 0)
            self.assertTrue((xs < 512).all(),
                            "tile mask extends outside the filter-in region")
            self.assertTrue((ys >= 0).all() and (ys < 1024).all())

    def test_filter_in_with_dilation(self):
        region = make_rect_segs(1024, 1024, 256, 256, 768, 768)
        shape, segs = run_node(filter_in_segs_opt=region,
                               filter_segs_dilation=20)
        self.assertGreaterEqual(len(segs), 1)
        for seg in segs:
            ys, xs = tile_mask_image_coords(seg)
            self.assertTrue(((xs >= 256 - 20) & (xs < 768 + 20)).all())
            self.assertTrue(((ys >= 256 - 20) & (ys < 768 + 20)).all())

    def test_filter_out_excludes_region(self):
        region = make_rect_segs(1024, 1024, 0, 0, 512, 1024)  # left half
        shape, segs = run_node(filter_out_segs_opt=region,
                               filter_segs_dilation=0)
        self.assertGreaterEqual(len(segs), 1)
        for seg in segs:
            ys, xs = tile_mask_image_coords(seg)
            inside = (xs < 512) & (ys >= 0)
            self.assertFalse(inside.any(),
                             "tile mask overlaps the filter-out region")

    def test_filter_in_and_out_combined(self):
        include = make_rect_segs(1024, 1024, 0, 0, 1024, 1024)
        exclude = make_rect_segs(1024, 1024, 400, 400, 624, 624)
        shape, segs = run_node(filter_in_segs_opt=include,
                               filter_out_segs_opt=exclude,
                               filter_segs_dilation=0)
        self.assertGreaterEqual(len(segs), 1)
        for seg in segs:
            ys, xs = tile_mask_image_coords(seg)
            inside = (xs >= 400) & (xs < 624) & (ys >= 400) & (ys < 624)
            self.assertFalse(inside.any())

    def test_empty_filter_in_returns_empty_segs(self):
        zero = SEG(None, torch.zeros((1024, 1024)), 1.0,
                   (0, 0, 1024, 1024), (0, 0, 1024, 1024), "", None)
        res = NODE_CLASS.doit(IMAGE, 512, 512, 3.0, 5, 20, 0, "Reuse fast",
                              ((1024, 1024), [zero]), None)
        shape, segs = res[0]
        self.assertEqual(shape, (1024, 1024))
        self.assertEqual(segs, [])


class TestIrregularMasks(unittest.TestCase):
    def _run_mode(self, mode):
        RANDOM_MASK_CALLS.clear()
        ADAPTIVE_PASTE_CALLS.clear()
        shape, segs = run_node(mask_irregularity=0.5, irregular_mask_mode=mode)
        return segs

    def test_all_modes_produce_tiles(self):
        for mode in ["Reuse fast", "Reuse quality",
                     "All random fast", "All random quality"]:
            with self.subTest(mode=mode):
                segs = self._run_mode(mode)
                self.assertGreater(len(segs), 1)

    def test_reuse_modes_call_random_mask_once(self):
        self._run_mode("Reuse fast")
        self.assertEqual(len(RANDOM_MASK_CALLS), 1)
        self.assertGreater(len(ADAPTIVE_PASTE_CALLS), 0)
        self._run_mode("Reuse quality")
        self.assertEqual(len(RANDOM_MASK_CALLS), 1)

    def test_reuse_fast_uses_128_quality(self):
        self._run_mode("Reuse fast")
        self.assertEqual(RANDOM_MASK_CALLS[0]["size"], 128)

    def test_reuse_quality_uses_512(self):
        self._run_mode("Reuse quality")
        self.assertEqual(RANDOM_MASK_CALLS[0]["size"], 512)

    def test_all_random_regenerates_per_tile(self):
        for mode, expected_size in [("All random fast", 128),
                                    ("All random quality", 512)]:
            with self.subTest(mode=mode):
                segs = self._run_mode(mode)
                self.assertGreater(len(RANDOM_MASK_CALLS), 1)
                self.assertEqual(len(RANDOM_MASK_CALLS), len(segs))
                self.assertTrue(all(c["size"] == expected_size
                                    for c in RANDOM_MASK_CALLS))

    def test_all_random_passes_varying_seed_per_tile(self):
        # Regression: the port dropped the upstream seed argument
        # (impact-pack segs_nodes.py: core.random_mask(..., seed=j * n_horizontal + i)),
        # so every tile reused the default seed=0 and produced identical noise.
        for mode in ["All random fast", "All random quality"]:
            with self.subTest(mode=mode):
                segs = self._run_mode(mode)
                self.assertGreater(len(RANDOM_MASK_CALLS), 1)
                self.assertTrue(all("seed" in c for c in RANDOM_MASK_CALLS))
                seeds = [c["seed"] for c in RANDOM_MASK_CALLS]
                self.assertEqual(len(set(seeds)), len(seeds),
                                 f"seeds must vary per tile, got {seeds}")
                # exact upstream formula: row-major tile index
                self.assertEqual(seeds, list(range(len(segs))))

    def test_corner_padding_filled(self):
        # Edge tiles get a 1.0 pad strip (bbox/8 wide) so the irregular mask
        # does not drop corner coverage.
        segs = self._run_mode("Reuse fast")
        corner = next(s for s in segs if s.bbox[0] == 0 and s.bbox[1] == 0)
        # bbox is compensated for the irregular mask: width = 512 + 2*16.
        pad = int((corner.bbox[2] - corner.bbox[0]) / 8)
        self.assertTrue((corner.cropped_mask[:pad, :pad] == 1.0).all())


class TestSegContract(unittest.TestCase):
    def test_seg_fields(self):
        shape, segs = run_node()
        for seg in segs:
            self.assertEqual(len(seg), 7)
            self.assertIsNone(seg.cropped_image)
            self.assertEqual(seg.confidence, 1.0)
            self.assertEqual(seg.label, "")
            cx1, cy1, cx2, cy2 = seg.crop_region
            self.assertEqual(seg.cropped_mask.shape, (cy2 - cy1, cx2 - cx1))
            self.assertEqual(seg.cropped_mask.dtype, np.float32)
            self.assertGreaterEqual(float(seg.cropped_mask.min()), 0.0)
            self.assertLessEqual(float(seg.cropped_mask.max()), 1.0)

    def test_output_shape_consumable_by_segs_to_combined_mask(self):
        shape, segs = run_node()
        combined = _core_segs_to_combined_mask((shape, segs))
        self.assertEqual(combined.shape, torch.Size((1024, 1024)))
        cover = np.zeros((1024, 1024), dtype=bool)
        for seg in segs:
            cover[seg.bbox[1]:seg.bbox[3], seg.bbox[0]:seg.bbox[2]] = True
        self.assertTrue((combined.numpy()[cover] > 0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)