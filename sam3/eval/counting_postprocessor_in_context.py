# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

import torch
import torch.nn.functional as F
from sam3.model import box_ops
from sam3.model.data_misc import BatchedInferenceMetadata
from torch import nn


SOURCE_RSC = 0
SOURCE_PDC = 1


def _format_threshold_label(threshold: float) -> str:
    return f"{float(threshold):.2f}".rstrip("0").rstrip(".")


def _score_filter(scores: torch.Tensor, threshold: float) -> torch.Tensor:
    if scores.numel() == 0:
        return torch.zeros_like(scores, dtype=torch.bool)
    return scores > float(threshold)


@torch.no_grad()
def get_counts(
    pred_points: torch.Tensor | None = None,
    pred_scores: torch.Tensor | None = None,
    score_threshold: float = 0.55,
):
    if (pred_points is None or pred_scores is None):
        raise ValueError("points/scores are required.")

    point_keep = _score_filter(pred_scores, score_threshold)

    pred_points = pred_points[point_keep]
    pred_scores = pred_scores[point_keep]

    removed_pred_points = pred_points.new_zeros((0, 2))
    removed_pred_scores = pred_scores.new_zeros((0,))
    return {
        "pred_count_points": pred_points,
        "pred_count_scores": pred_scores,
        "pred_count_sources": torch.full(
            (pred_points.shape[0],),
            1,
            dtype=torch.long,
            device=pred_points.device,
        ),
        "kept_pred_points": pred_points,
        "removed_pred_points": removed_pred_points,
        "kept_pred_scores": pred_scores,
        "removed_pred_scores": removed_pred_scores,
    }


class PostProcessor(nn.Module):
    """Count PDC boxes independently before optional RSC/PDC fusion.

    PDC input contract: pred_logits [B,N,2], pred_boxes [B,N,4] in input-pixel
    cxcywh, input_image_size [B,2] in (height,width). Legacy pred_points [B,N,2]
    remains supported when boxes are absent. Optional pdc_grid_shape (H,W,row,
    line) enables local-peak extraction with the loss's reference-grid ordering.

    point_count and pred_counts_by_threshold count valid, thresholded, NMS-filtered
    boxes BEFORE fusion; CountingMeter consumes them for pdc_count_mae metrics.
    The existing result keys are retained. When boxes exist, raw_pdc_boxes
    (original-image xyxy) and raw_pdc_scores are added in raw_pred_points order.
    """

    def __init__(
        self,
        use_original_ids: bool = True,
        score_threshold: float = 0.55,
        eval_thresholds=None,
        use_presence: bool = True,
        to_cpu: bool = True,
        peak_filter_enabled: bool = True,
        tempture: float = 60.0,
    ) -> None:
        super().__init__()
        self.use_original_ids = use_original_ids
        self.tempture = tempture
        self.score_threshold = float(score_threshold)
        if eval_thresholds is None:
            eval_thresholds = [0.05 * i for i in range(1, 11)] + [
                0.55,
                0.60,
                0.65,
                0.70,
                0.75,
                0.80,
                0.85,
                0.90,
                0.95,
            ]
        self.eval_thresholds = tuple(float(thr) for thr in eval_thresholds)
        self.use_presence = bool(use_presence)
        self.to_cpu = bool(to_cpu)
        self.peak_filter_enabled = bool(peak_filter_enabled)
        
    def _get_input_sizes(self, outputs: dict, ref: torch.Tensor) -> torch.Tensor:
        if "input_image_size" in outputs:
            return outputs["input_image_size"].to(ref)
        raise KeyError("Expected input_image_size in model outputs.")

    def _get_point_geometry(self, outputs: dict):
        # PDC boxes are pixel cxcywh, unlike normalized RSC boxes.
        pred_points = outputs["pred_points"]
        logits = outputs["pred_logits"]
        if logits.ndim != 3 or logits.shape[-1] != 2 or pred_points.shape != logits.shape:
            raise ValueError("Point centers/logits must have shape [B, N, 2]")
        pred_scores = logits.float().softmax(-1)[..., 1]
        return list(pred_points), list(pred_scores)

    def _point_peak_masks(self, outputs, scores_list):
        # Same h,w,row,line ordering as the loss. Inference uses a fixed
        # threshold later, not the training-only median threshold.
        shape = outputs.get("pdc_grid_shape")
        if not self.peak_filter_enabled or shape is None:
            return [torch.ones_like(scores, dtype=torch.bool) for scores in scores_list]
        h, w, row, line = map(int, shape)
        if min(h, w, row, line) <= 0:
            raise ValueError("pdc_grid_shape dimensions must be positive")
        masks = []
        for scores in scores_list:
            if scores.numel() != h * w * row * line:
                raise ValueError("pdc_grid_shape does not match PDC predictions")
            safe_scores = torch.where(torch.isfinite(scores), scores, -torch.inf)
            grid = safe_scores.reshape(h, w, row, line).permute(0, 2, 1, 3)
            grid = grid.reshape(1, 1, h * row, w * line)
            peaks = grid == F.max_pool2d(grid, 3, stride=1, padding=1)
            masks.append(peaks.reshape(h, row, w, line).permute(0, 2, 1, 3).reshape(-1))
        return masks

    def _filter_point_indices(self, points, scores, boxes, peak_mask, threshold):
        valid = peak_mask & torch.isfinite(scores) & torch.isfinite(points).all(-1)
        valid &= _score_filter(scores, threshold)
        if boxes is not None:
            valid &= torch.isfinite(boxes).all(-1) & (boxes[:, 2:] > boxes[:, :2]).all(-1)
        indices = valid.nonzero(as_tuple=True)[0]
        return indices

    def _compute_score_stats(self, scores: torch.Tensor) -> dict:
        if scores.numel() == 0:
            return {
                "point_score_max": 0.0,
                "point_score_min": 0.0,
                "point_score_mean": 0.0,
                "point_score_median": 0.0,
                "point_top60_scores": [0.0] * 60,
            }
        topk = min(60, int(scores.numel()))
        top_scores = torch.topk(scores, k=topk, largest=True).values
        if topk < 60:
            pad = scores.new_zeros(60 - topk)
            top_scores = torch.cat([top_scores, pad], dim=0)
        return {
            "point_score_max": float(scores.max().item()),
            "point_score_min": float(scores.min().item()),
            "point_score_mean": float(scores.mean().item()),
            "point_score_median": float(scores.median().item()),
            "point_top60_scores": [float(v.item()) for v in top_scores],
        }

    def _compute_threshold_counts(self, scores: torch.Tensor) -> dict:
        threshold_counts = {}
        for threshold in self.eval_thresholds:
            threshold_counts[_format_threshold_label(threshold)] = int(
                (scores > threshold).sum().item()
            )
        return threshold_counts

    def _scale_points_to_original_size(
        self,
        points_input_space: torch.Tensor,
        input_hw: torch.Tensor,
        original_hw: torch.Tensor,
        processed_scale_xy: torch.Tensor | None = None,
        processed_offset_xy: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if points_input_space.numel() == 0:
            return points_input_space
        if processed_scale_xy is not None and processed_offset_xy is not None:
            scale = processed_scale_xy.to(points_input_space).view(2)
            offset = processed_offset_xy.to(points_input_space).view(2)
            safe_scale = torch.where(scale.abs() < 1e-6, torch.ones_like(scale), scale)
            points_original = (points_input_space - offset) / safe_scale
            max_x = max(float(original_hw[1]) - 1.0, 0.0)
            max_y = max(float(original_hw[0]) - 1.0, 0.0)
            points_original[..., 0].clamp_(min=0.0, max=max_x)
            points_original[..., 1].clamp_(min=0.0, max=max_y)
            return points_original
        scale = points_input_space.new_tensor(
            (
                float(original_hw[1]) / max(float(input_hw[1]), 1.0),
                float(original_hw[0]) / max(float(input_hw[0]), 1.0),
            )
        )
        return points_input_space * scale

    @torch.no_grad()
    def forward(
        self,
        outputs,
        original_sizes,
        processed_scales_xy: torch.Tensor | None = None,
        processed_offsets_xy: torch.Tensor | None = None,
    ):
        pred_points_list, pred_scores_list = self._get_point_geometry(outputs)
        pred_density = outputs.get("density")

        peak_masks = self._point_peak_masks(outputs, pred_scores_list)
        input_sizes = self._get_input_sizes(outputs, pred_density)

        results = []
        for batch_idx in range(pred_density.shape[0]):
            processed_scale_xy = (
                processed_scales_xy[batch_idx]
                if processed_scales_xy is not None
                else None
            )
            processed_offset_xy = (
                processed_offsets_xy[batch_idx]
                if processed_offsets_xy is not None
                else None
            )
            
            points = pred_points_list[batch_idx]
            scores = pred_scores_list[batch_idx]
            
            density = None if pred_density is None else pred_density[batch_idx]
            # decisions for higher-scoring boxes cannot depend on lower scores.
            minimum_threshold = min((self.score_threshold, *self.eval_thresholds))
            candidate_idx = self._filter_point_indices(
                points, scores, None, peak_masks[batch_idx], minimum_threshold)
            point_keep = candidate_idx[_score_filter(scores[candidate_idx], self.score_threshold)]
            raw_pred_points = self._scale_points_to_original_size(
                pred_points_list[batch_idx][point_keep],
                input_hw=input_sizes[batch_idx],
                original_hw=original_sizes[batch_idx],
                processed_scale_xy=processed_scale_xy,
                processed_offset_xy=processed_offset_xy,
            )
            fused = get_counts(
                pred_points=points[point_keep],
                pred_scores=scores[point_keep],
                score_threshold=self.score_threshold,
            )

            pred_count_points = self._scale_points_to_original_size(
                fused["pred_count_points"],
                input_hw=input_sizes[batch_idx],
                original_hw=original_sizes[batch_idx],
                processed_scale_xy=processed_scale_xy,
                processed_offset_xy=processed_offset_xy,
            )
            pred_count_sources = fused["pred_count_sources"]
            pred_count_scores = fused["pred_count_scores"]
            kept_pred_points = self._scale_points_to_original_size(
                fused["kept_pred_points"],
                input_hw=input_sizes[batch_idx],
                original_hw=original_sizes[batch_idx],
                processed_scale_xy=processed_scale_xy,
                processed_offset_xy=processed_offset_xy,
            )
            removed_pred_points = self._scale_points_to_original_size(
                fused["removed_pred_points"],
                input_hw=input_sizes[batch_idx],
                original_hw=original_sizes[batch_idx],
                processed_scale_xy=processed_scale_xy,
                processed_offset_xy=processed_offset_xy,
            )

            result = {
                "pred_count_points": pred_count_points,
                "pred_count_scores": pred_count_scores,
                "pred_count_sources": pred_count_sources,
                "pred_count": int(pred_count_points.shape[0]),
                "point_count": int(pred_count_points.shape[0]),
                "raw_pred_points": raw_pred_points,
                "kept_pred_points": kept_pred_points,
                "removed_pred_points": removed_pred_points,
                "kept_pred_scores": fused["kept_pred_scores"],
                "removed_pred_scores": fused["removed_pred_scores"],
                "pred_count_density": 0 if density is None else (density / self.tempture).sum(),
                "density": None if density is None else density / self.tempture,
            }
            result.update(self._compute_score_stats(pred_scores_list[batch_idx]))
    
            result["point_counts_by_threshold"] = self._compute_threshold_counts(
                scores[candidate_idx]
            )

            if self.to_cpu:
                for key, value in list(result.items()):
                    if torch.is_tensor(value):
                        result[key] = value.cpu()
            results.append(result)

        return results

    @torch.no_grad()
    def process_results(
        self,
        find_stages,
        find_metadatas: list[BatchedInferenceMetadata],
        **kwargs,
    ):
        assert len(find_stages) == len(find_metadatas)
        results = {}
        for outputs, meta in zip(find_stages, find_metadatas):
            stage_results = self(
                outputs=outputs,
                original_sizes=meta.original_size,
                processed_scales_xy=getattr(meta, "processed_scale_xy", None),
                processed_offsets_xy=getattr(meta, "processed_offset_xy", None),
            )
            ids = (
                meta.original_image_id if self.use_original_ids else meta.coco_image_id
            )
            assert len(stage_results) == len(ids)
            conditioning = getattr(meta, "is_conditioning_only", None)
            for sample_idx, (image_id, stage_result) in enumerate(
                zip(ids, stage_results)
            ):
                # 上下文/条件化帧（in-context 数据集里非 query 帧）不参与评测。
                if (
                    conditioning is not None
                    and sample_idx < len(conditioning)
                    and conditioning[sample_idx]
                ):
                    continue
                results[int(image_id.item())] = stage_result
        return results


CountingPostProcessor = PostProcessor
