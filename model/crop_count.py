"""Adaptive crop-and-merge inference for high-count images (CountGD++-style).

When the full-image *predicted* count reaches ``count_threshold - slack`` the raw
image is sliced into overlapping square tiles, the model is run on every tile and
the per-tile point predictions are mapped back to the original image and merged.

This mirrors CountGD++ ``engine_inference.py`` adaptive cropping:

* trigger on the *predicted* count (``pred_cnt >= num_select - slack`` in
  CountGD++), *not* on GT.  For this point-based model the predicted count is the
  number of points above ``score_threshold`` (``point_count``).
* the few-shot exemplar boxes and the text prompt are passed *unchanged* to every
  tile (CountGD++ few-shot setting).

Everything is driven by ``trainer.crop.*`` in the Hydra config, so the mechanism
is off by default and can be toggled per experiment.
"""

from __future__ import annotations

import logging
import math
from typing import Any, List, Tuple

import torch
from torchvision.transforms import functional as TF

from sam3.model.data_misc import BatchedDatapoint, FindStage
from sam3.model.utils.misc import copy_data_to_device


# --------------------------------------------------------------------------- #
# Tiling
# --------------------------------------------------------------------------- #
def make_tiles(pil_img, tile_size: int, overlap: int, min_splits: int = 2):
    """Slice ``pil_img`` into an overlapping grid of tiles.

    The grid is ``ceil(w/tile_size) x ceil(h/tile_size)``; images smaller than
    ``tile_size`` are still split into ``min_splits x min_splits`` tiles (each
    upscaled to the model input later), matching CountGD++'s "crop then resize
    every piece to input size" behaviour instead of bailing out.

    Returns a list of ``(tile_pil, left, top, tile_w, tile_h)``.
    """
    w, h = pil_img.size
    if tile_size <= 0:
        tile_size = 1

    cols = max(1, math.ceil(w / tile_size))
    rows = max(1, math.ceil(h / tile_size))
    if cols * rows <= 1:
        cols = max(cols, int(min_splits))
        rows = max(rows, int(min_splits))

    # Cap overlap so a tile never exceeds the image in either dimension.
    ov_x = min(max(int(overlap), 0), max(w - 1, 0))
    ov_y = min(max(int(overlap), 0), max(h - 1, 0))

    tw = (w + (cols - 1) * ov_x) / cols
    th = (h + (rows - 1) * ov_y) / rows
    step_x = tw - ov_x
    step_y = th - ov_y

    tiles = []
    for r in range(rows):
        for c in range(cols):
            left = int(round(c * step_x))
            top = int(round(r * step_y))
            right = min(int(round(left + tw)), w)
            bottom = min(int(round(top + th)), h)
            if right <= left:
                right = min(left + 1, w)
            if bottom <= top:
                bottom = min(top + 1, h)
            tile = pil_img.crop((left, top, right, bottom))
            tiles.append((tile, left, top, right - left, bottom - top))
    return tiles


# --------------------------------------------------------------------------- #
# Preprocessing (mirrors the val transforms: resize -> to_tensor -> normalize)
# --------------------------------------------------------------------------- #
def _find_transform(transforms, cls_name: str):
    """Recursively find a transform object by class name."""
    if transforms is None:
        return None
    if transforms.__class__.__name__ == cls_name:
        return transforms
    for attr in ("transforms", "transforms1", "transforms2"):
        sub = getattr(transforms, attr, None)
        if sub is None:
            continue
        if isinstance(sub, (list, tuple)):
            for t in sub:
                found = _find_transform(t, cls_name)
                if found is not None:
                    return found
        else:
            found = _find_transform(sub, cls_name)
            if found is not None:
                return found
    return None


def extract_val_preprocess(val_dataset) -> Tuple[int, bool, List[float], List[float]]:
    """Return ``(resize_size, square, mean, std)`` from the instantiated val
    transforms so tile preprocessing matches the full-image preprocessing
    exactly."""
    transforms = getattr(getattr(val_dataset, "dataset", None), "_transforms", None)
    resize_t = _find_transform(transforms, "RandomResizeAPI")
    norm_t = _find_transform(transforms, "NormalizeAPI")

    size = 1008
    square = True
    if resize_t is not None and getattr(resize_t, "sizes", None):
        size = int(resize_t.sizes[0])
        square = bool(getattr(resize_t, "square", True))

    mean = [0.5, 0.5, 0.5]
    std = [0.5, 0.5, 0.5]
    if norm_t is not None:
        mean = [float(x) for x in norm_t.mean]
        std = [float(x) for x in norm_t.std]

    return size, square, mean, std


def preprocess_tile(pil_tile, size: int, square: bool, mean, std) -> torch.Tensor:
    """Resize + to_tensor + normalize a single tile (matches val pipeline)."""
    if square:
        resized = TF.resize(pil_tile, (size, size))
    else:
        # The current val configs all use ``square: true``.  Non-square resize
        # would require padding to ``size`` as well; not supported for tiles.
        raise NotImplementedError(
            "crop inference currently requires the val RandomResizeAPI to use "
            "square=true (all shipped configs do)."
        )
    tensor = TF.to_tensor(resized)
    return TF.normalize(tensor, mean=mean, std=std)


# --------------------------------------------------------------------------- #
# Tile batch construction
# --------------------------------------------------------------------------- #
def build_tile_batch(
    orig_batch: BatchedDatapoint,
    img_idx: int,
    tile_tensors: List[torch.Tensor],
    tiles: List[Tuple],
    raw_w: int,
    raw_h: int,
    device: torch.device,
) -> BatchedDatapoint:
    """Build a minimal :class:`BatchedDatapoint` for the tiles of one image.

    Prompt modality mirrors CountGD++'s crop path:

    * text available -> tiles are run **text-only** (empty exemplars), matching
      CountGD++ which passes ``crop_exemplars = torch.tensor([])``.
    * exemplar-only (no text) -> the few-shot exemplar boxes are re-projected onto
      each tile (PiPCount encodes exemplars by RoIAlign on the query-image
      features, so they must be relative to the tile).  Exemplars whose center
      falls outside a tile are masked out (and given a tiny valid box to avoid
      degenerate RoIAlign).

    ``find_targets`` is ``None`` because tile inference does not need matching.
    """
    num_tiles = len(tile_tensors)
    img_batch = torch.stack([t.to(device) for t in tile_tensors], dim=0)

    orig_input = orig_batch.find_inputs[0]

    # input_boxes: (num_boxes, B, 4) normalized CxCyWH.
    exemplars = orig_input.input_boxes[:, img_idx]  # (num_boxes, 4)
    num_boxes = exemplars.shape[0]

    text_id = int(orig_input.text_ids[img_idx].item())
    text = (
        orig_batch.find_text_batch[text_id]
        if 0 <= text_id < len(orig_batch.find_text_batch)
        else ""
    )
    has_text = bool(str(text).strip())

    if (not has_text) and num_boxes > 0:
        # exemplar-only: re-project exemplars onto each tile.
        input_boxes = torch.zeros(
            num_boxes, num_tiles, 4, device=device, dtype=exemplars.dtype
        )
        input_boxes_mask = torch.zeros(num_tiles, num_boxes, dtype=torch.bool, device=device)
        input_boxes_label = torch.ones(num_boxes, num_tiles, dtype=torch.long, device=device)

        cx_raw = exemplars[:, 0] * raw_w
        cy_raw = exemplars[:, 1] * raw_h
        w_raw = exemplars[:, 2] * raw_w
        h_raw = exemplars[:, 3] * raw_h

        for t, (_, left, top, tw, th) in enumerate(tiles):
            cx_tile = (cx_raw - left) / tw
            cy_tile = (cy_raw - top) / th
            w_tile = (w_raw / tw).clamp(min=1e-3, max=1.0)
            h_tile = (h_raw / th).clamp(min=1e-3, max=1.0)

            inside = (
                (cx_tile >= 0.0) & (cx_tile <= 1.0)
                & (cy_tile >= 0.0) & (cy_tile <= 1.0)
            )

            # Masked-out boxes keep a tiny valid box so RoIAlign never sees a
            # degenerate [0,0,0,0] box; their features are zeroed via the mask.
            safe_cx = torch.where(
                inside, cx_tile.clamp(0.0, 1.0), torch.full_like(cx_tile, 0.5)
            )
            safe_cy = torch.where(
                inside, cy_tile.clamp(0.0, 1.0), torch.full_like(cy_tile, 0.5)
            )
            safe_w = torch.where(inside, w_tile, torch.full_like(w_tile, 0.01))
            safe_h = torch.where(inside, h_tile, torch.full_like(h_tile, 0.01))

            input_boxes[:, t, 0] = safe_cx
            input_boxes[:, t, 1] = safe_cy
            input_boxes[:, t, 2] = safe_w
            input_boxes[:, t, 3] = safe_h
            input_boxes_mask[t, :] = ~inside
    else:
        # text available (or no exemplars): text-only tiles.
        input_boxes = orig_input.input_boxes.new_zeros(0, num_tiles, 4)
        input_boxes_mask = torch.zeros(num_tiles, 0, dtype=torch.bool, device=device)
        input_boxes_label = torch.ones(0, num_tiles, dtype=torch.long, device=device)

    img_ids = torch.arange(num_tiles, dtype=torch.long, device=device)
    text_ids = torch.zeros(num_tiles, dtype=torch.long, device=device)

    if orig_input.input_points is not None:
        input_points = orig_input.input_points.new_empty(0)
        input_points_mask = orig_input.input_points_mask.new_empty(0)
    else:
        input_points = torch.empty(0, device=device)
        input_points_mask = torch.empty(0, device=device)

    find_input = FindStage(
        img_ids=img_ids,
        text_ids=text_ids,
        input_boxes=input_boxes,
        input_boxes_mask=input_boxes_mask,
        input_boxes_label=input_boxes_label,
        input_points=input_points,
        input_points_mask=input_points_mask,
        object_ids=None,
    )

    return BatchedDatapoint(
        img_batch=img_batch,
        find_text_batch=orig_batch.find_text_batch,
        find_inputs=[find_input],
        find_targets=[None],
        find_metadatas=[None],
        raw_images=None,
    )


# --------------------------------------------------------------------------- #
# Merge helpers
# --------------------------------------------------------------------------- #
def deduplicate_points(points: torch.Tensor, scores: torch.Tensor, dist: float):
    """Greedy score-ordered dedup keeping points at least ``dist`` pixels apart."""
    if points.numel() == 0 or points.shape[0] <= 1:
        return points, scores
    order = torch.argsort(scores, descending=True)
    points = points[order]
    scores = scores[order]
    keep = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
    for i in range(points.shape[0]):
        if not keep[i]:
            continue
        d = (points[i + 1 :] - points[i]).norm(dim=-1)
        keep[i + 1 :] &= d > dist
    return points[keep], scores[keep]


class AdaptiveCropCounter:
    """Stateful helper that detects high-count images and runs tile inference."""

    def __init__(
        self,
        crop_conf: Any,
        score_threshold: float,
        tempture: float,
        preprocess: Tuple[int, bool, List[float], List[float]],
        device: torch.device,
    ) -> None:
        self.enabled = bool(getattr(crop_conf, "enabled", False))
        self.count_threshold = int(getattr(crop_conf, "count_threshold", 900))
        self.slack = int(getattr(crop_conf, "slack", 100))
        self.tile_size = int(getattr(crop_conf, "tile_size", 1008))
        self.overlap = int(getattr(crop_conf, "overlap", 200))
        self.min_splits = int(getattr(crop_conf, "min_splits", 2))
        self.merge_mode = str(getattr(crop_conf, "merge_mode", "concat"))
        self.dedup_distance = float(getattr(crop_conf, "dedup_distance", 3.0))
        self.use_density = bool(getattr(crop_conf, "use_density", False))
        self.use_gt_trigger = bool(getattr(crop_conf, "use_gt_trigger", False))
        self.force_image_ids = set(
            int(x) for x in (getattr(crop_conf, "force_image_ids", None) or [])
        )
        self.supercrop_dir = getattr(crop_conf, "supercrop_dir", None) or None
        self.score_threshold = float(score_threshold)
        self.tempture = float(tempture)
        self.preprocess = preprocess
        self.device = device

    # -- trigger -------------------------------------------------------------
    @property
    def trigger_threshold(self) -> int:
        return self.count_threshold - self.slack

    def _scores(self, out_dict, img_idx: int) -> torch.Tensor:
        logits = out_dict["pred_logits"][img_idx]  # [N, 2]
        return logits.float().softmax(-1)[..., 1]

    def count(self, out_dict, img_idx: int) -> float:
        if self.use_density:
            density = out_dict["density"][img_idx]
            return float((density / self.tempture).sum().item())
        return int((self._scores(out_dict, img_idx) > self.score_threshold).sum().item())

    # -- tile inference + merge ---------------------------------------------
    def _supercrop_tiles(self, stem: str, orig_w: int, orig_h: int):
        """Load CountGD++-style super-resolution crops from ``supercrop_dir``.

        Crop files are named ``crop-{row}-{col}-{stem}.png`` and tile the original
        image as a non-overlapping ``num_rows x num_cols`` grid.  Each crop's
        (left, top, tw, th) offset in the original image is reconstructed from the
        grid position so the shared merge code can map points back unchanged.
        """
        import glob as _glob
        import os as _os

        from PIL import Image as _PIL

        pattern = _os.path.join(self.supercrop_dir, f"crop-*-{stem}*.png")
        paths = sorted(_glob.glob(pattern))
        if not paths:
            logging.info(
                "[crop] supercrop: no crops found for stem=%s in %s",
                stem,
                self.supercrop_dir,
            )
            return None

        parsed = []
        for p in paths:
            base = _os.path.basename(p)
            parts = base.split("-")
            try:
                row = int(parts[1])
                col = int(parts[2])
            except (IndexError, ValueError):
                logging.info("[crop] supercrop: unexpected filename %s; skipping", base)
                continue
            parsed.append((p, row, col))
        if not parsed:
            return None

        num_rows = max(r for _, r, _ in parsed) + 1
        num_cols = max(c for _, _, c in parsed) + 1
        tw = orig_w / num_cols
        th = orig_h / num_rows

        tiles = []
        for p, row, col in sorted(parsed, key=lambda x: (x[1], x[2])):
            left = col * tw
            top = row * th
            tiles.append((_PIL.open(p).convert("RGB"), left, top, tw, th))
        return tiles

    @torch.no_grad()
    def run_and_merge(
        self,
        model,
        batch: BatchedDatapoint,
        img_idx: int,
        full_count: float,
        stem: str = None,
    ):
        raw_images = getattr(batch, "raw_images", None)
        if raw_images is None or raw_images[img_idx] is None:
            logging.info("[crop] raw_images unavailable for sample %s; skipping", img_idx)
            return None

        pil_img = raw_images[img_idx]
        raw_w, raw_h = pil_img.size

        if self.supercrop_dir and stem:
            tiles = self._supercrop_tiles(stem, raw_w, raw_h)
            if tiles is None:
                return None
        else:
            tiles = make_tiles(pil_img, self.tile_size, self.overlap, self.min_splits)

        size, square, mean, std = self.preprocess
        tile_tensors = [
            preprocess_tile(t, size, square, mean, std) for t, *_ in tiles
        ]
        tile_batch = build_tile_batch(
            batch, img_idx, tile_tensors, tiles, raw_w, raw_h, self.device
        )
        tile_batch = copy_data_to_device(tile_batch, self.device, non_blocking=True)

        tile_stages = model(tile_batch)
        tile_out = tile_stages.output[0][-1]  # single-stage output dict

        num_tiles = tile_out["pred_points"].shape[0]
        points_list: List[torch.Tensor] = []
        scores_list: List[torch.Tensor] = []
        density_sum = 0.0

        for t in range(num_tiles):
            scores = tile_out["pred_logits"][t].float().softmax(-1)[..., 1]
            points = tile_out["pred_points"][t]
            keep = scores > self.score_threshold
            points_kept = points[keep]
            scores_kept = scores[keep]

            _, left, top, tw, th = tiles[t]
            scale_x = float(tw) / float(size)
            scale_y = float(th) / float(size)
            offset = points_kept.new_tensor([float(left), float(top)])
            points_orig = points_kept * points_kept.new_tensor([scale_x, scale_y])
            points_orig = points_orig + offset

            points_list.append(points_orig)
            scores_list.append(scores_kept)

            if tile_out.get("density") is not None:
                density_sum += float(tile_out["density"][t].sum().item())

        if not points_list:
            merged_points = torch.zeros(0, 2, device=self.device)
            merged_scores = torch.zeros(0, device=self.device)
        else:
            merged_points = torch.cat(points_list, dim=0)
            merged_scores = torch.cat(scores_list, dim=0)
            if self.merge_mode == "concat":
                merged_points, merged_scores = deduplicate_points(
                    merged_points, merged_scores, self.dedup_distance
                )

        logging.info(
            "[crop] TRIGGERED img=%s trigger_count=%s tiles=%s merged_count=%s "
            "(threshold=%s, slack=%s, score_threshold=%s)",
            img_idx,
            full_count,
            len(tiles),
            int(merged_points.shape[0]),
            self.count_threshold,
            self.slack,
            self.score_threshold,
        )

        return {
            "points": merged_points,
            "scores": merged_scores,
            "density_sum": density_sum,
            "count": int(merged_points.shape[0]),
        }

    # -- write merged result back -------------------------------------------
    def replace_sample(self, out_dict, meta, img_idx: int, merged: dict) -> None:
        pred_points = out_dict["pred_points"]
        pred_logits = out_dict["pred_logits"]
        N = pred_points.shape[1]
        device = pred_points.device
        dtype = pred_points.dtype

        merged_points = merged["points"].to(device=device, dtype=torch.float32)
        merged_scores = merged["scores"].float().to(device=device)

        # The merged points are in ORIGINAL-image pixel coords.  Map them back to
        # PROCESSED-input coords (processed = original * scale + offset) so the
        # postprocessor's existing inverse affine recovers original coords.  We
        # must NOT mutate processed_scale_xy / processed_offset_xy because the
        # same metadata is used to map GT points during visualization.
        scale = meta.processed_scale_xy[img_idx].to(device=device, dtype=torch.float32)
        offset = meta.processed_offset_xy[img_idx].to(device=device, dtype=torch.float32)
        merged_points = (merged_points * scale + offset).to(dtype=dtype)

        M = min(int(merged_points.shape[0]), N)

        padded_points = torch.zeros(N, 2, dtype=dtype, device=device)
        padded_logits = torch.zeros(N, 2, dtype=dtype, device=device)
        # background default: softmax([0, -20])[...,1] ~ 0 -> filtered out later
        padded_logits[:, 1] = -20.0

        if M > 0:
            padded_points[:M] = merged_points[:M]
            s = merged_scores[:M].clamp(1e-6, 1.0 - 1e-6)
            padded_logits[:M, 1] = torch.log(s / (1.0 - s)).to(dtype)

        pred_points[img_idx] = padded_points
        pred_logits[img_idx] = padded_logits

        # density: set a constant map whose sum equals the merged tile density sum
        if out_dict.get("density") is not None:
            density = out_dict["density"]
            H, W = density.shape[-2:]
            value = merged["density_sum"] / max(float(H * W), 1.0)
            density[img_idx] = density[img_idx].new_full((1, H, W), value)
