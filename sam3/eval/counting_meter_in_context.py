# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

import json
import math
import os
from typing import Dict, List

import numpy as np

from sam3.train.utils.distributed import all_gather
from sam3.train.utils.distributed import is_main_process


def _threshold_label_to_key(label: str) -> str:
    return label.replace(".", "_")


class CountingMeter:
    def __init__(
        self,
        postprocessor,
        gather_pred_via_filesys: bool = False,
        detail_records_path: str = None,
        include_points: bool = False,
        include_scores: bool = False,
        deduplicate_by_image_id: bool = True,
        expected_num_records: int = None,
    ) -> None:
        self.postprocessor = postprocessor
        self.gather_pred_via_filesys = bool(gather_pred_via_filesys)
        self.detail_records_path = detail_records_path
        self.include_points = bool(include_points)
        self.include_scores = bool(include_scores)
        self.deduplicate_by_image_id = bool(deduplicate_by_image_id)
        self.expected_num_records = expected_num_records
        self.is_better = lambda cur, best: cur < best
        self.reset()

    @staticmethod
    def _format_points(points, scores=None) -> List[Dict[str, float]]:
        if scores is None:
            scores = [None] * len(points)
        formatted = []
        for point, score in zip(points, scores):
            item = {
                "x": float(point[0]),
                "y": float(point[1]),
            }
            if score is not None:
                item["score"] = float(score)
            formatted.append(item)
        return formatted

    def _make_prediction_record(self, record: Dict) -> Dict:
        return {
            "image_id": record["image_id"],
            "class_name": record.get("class_name", record.get("category_name", "")),
            "gt_count": record["gt_count"],
            "pred_count": record["pred_count"],
            "pred_density_count": record["pred_count_density"],
            "points": self._format_points(
                record.get("pred_points", []),
                record.get("pred_scores") if self.include_scores else None,
            ),
        }

    def reset(self):
        self.records = {} if self.deduplicate_by_image_id else []

    def update(self, find_stages, find_metadatas, batch, **kwargs):
        # Reuse the CountAnything postprocessor, then aggregate one record per
        # image-class sample for distributed MAE/RMSE computation.
        predictions = None
        if self.deduplicate_by_image_id:
            predictions = self.postprocessor.process_results(
                find_stages=find_stages,
                find_metadatas=find_metadatas,
            )

        assert len(batch.find_targets) == len(find_metadatas)
        for stage_outputs, stage_target, stage_meta, stage_input in zip(
            find_stages, batch.find_targets, find_metadatas, batch.find_inputs
        ):
            if self.deduplicate_by_image_id:
                stage_predictions = None
            else:
                stage_predictions = self.postprocessor(
                    outputs=stage_outputs,
                    original_sizes=stage_meta.original_size,
                    processed_scales_xy=getattr(
                        stage_meta, "processed_scale_xy", None
                    ),
                    processed_offsets_xy=getattr(
                        stage_meta, "processed_offset_xy", None
                    ),
                )
            image_ids = (
                stage_meta.original_image_id
                if self.postprocessor.use_original_ids
                else stage_meta.coco_image_id
            )
            gt_counts = stage_target.num_boxes.detach().cpu().tolist()

            text_ids = stage_input.text_ids.detach().cpu().tolist()

            conditioning = getattr(stage_meta, "is_conditioning_only", None)
            for sample_idx, (image_id, gt_count, text_id) in enumerate(
                zip(image_ids.detach().cpu().tolist(), gt_counts, text_ids)
            ):
                # 上下文/条件化帧（in-context 数据集里非 query 帧）不参与评测。
                if (
                    conditioning is not None
                    and sample_idx < len(conditioning)
                    and conditioning[sample_idx]
                ):
                    continue
                pred = (
                    predictions[int(image_id)]
                    if self.deduplicate_by_image_id
                    else stage_predictions[sample_idx]
                )
                record = {
                    "image_id": int(image_id),
                    "gt_count": int(gt_count),
                    "pred_count": int(pred["pred_count"]),
                    "point_count": int(pred["point_count"]),
                    "pred_count_density": int(pred["pred_count_density"]),
                    "point_counts_by_threshold": dict(pred["point_counts_by_threshold"]),
                    "point_score_max": float(pred["point_score_max"]),
                    "point_score_min": float(pred["point_score_min"]),
                    "point_score_mean": float(pred["point_score_mean"]),
                    "point_score_median": float(pred["point_score_median"]),
                    "point_top60_scores": list(pred["point_top60_scores"]),
                }
                record["class_name"] = (
                    batch.find_text_batch[text_id]
                    if 0 <= text_id < len(batch.find_text_batch)
                    else ""
                )
                if self.include_points:
                    record["pred_points"] = (
                        pred["pred_count_points"].detach().cpu().tolist()
                    )
                if self.include_scores:
                    record["pred_scores"] = (
                        pred["pred_count_scores"].detach().cpu().tolist()
                    )
                if self.deduplicate_by_image_id:
                    self.records[int(image_id)] = record
                else:
                    self.records.append(record)

    def _compute_metrics_from_records(self, records: List[Dict]) -> Dict[str, float]:
        threshold_labels = [
            f"{float(threshold):.2f}".rstrip("0").rstrip(".")
            for threshold in self.postprocessor.eval_thresholds
        ]
        if len(records) == 0:
            out = {
                "mae": 0.0,
                "mse": 0.0,
                "rmse": 0.0,
                "nae": 0.0,
                "density_nae": 0.0,
                "gt_count_avg": 0.0,
                "point_count_avg": 0.0,
                "point_score_max": 0.0,
                "point_score_min": 0.0,
                "point_score_mean": 0.0,
                "point_score_median": 0.0,
                "point_count_mae": 0.0,
                "density_count_mae": 0.0,
                "point_count_mse": 0.0,
                "density_count_mse": 0.0,
                "point_count_rmse": 0.0,
                "density_count_rmse": 0.0,
                "num_images": 0.0,
            }
            for topk_idx in range(1, 61):
                out[f"point_top60_score_{topk_idx:02d}"] = 0.0
            for threshold_label in threshold_labels:
                key_suffix = _threshold_label_to_key(threshold_label)
                out[f"point_count_mae_thr_{key_suffix}"] = 0.0
                out[f"point_count_mse_thr_{key_suffix}"] = 0.0
            return out

        gt = np.asarray([record["gt_count"] for record in records], dtype=np.float64)

        pdc = np.asarray([record["point_count"] for record in records], dtype=np.float64)
        density_count = np.asarray([record["pred_count_density"] for record in records], dtype=np.float64)
        point_score_max = np.asarray(
            [record["point_score_max"] for record in records], dtype=np.float64
        )
        point_score_min = np.asarray(
            [record["point_score_min"] for record in records], dtype=np.float64
        )
        point_score_mean = np.asarray(
            [record["point_score_mean"] for record in records], dtype=np.float64
        )
        point_score_median = np.asarray(
            [record["point_score_median"] for record in records], dtype=np.float64
        )
        point_top60_scores = np.asarray(
            [record["point_top60_scores"] for record in records], dtype=np.float64
        )

        pdc_abs = np.abs(pdc - gt)
        density_abs = np.abs(density_count - gt)

        pdc_sq = np.square(pdc - gt)
        density_sq = np.square(density_count - gt)

        out = {
            "mae": float(pdc_abs.mean()),
            "rmse": float(math.sqrt(pdc_sq.mean())),
            "density_count_mae": float(density_abs.mean()),
            "density_count_rmse": float(math.sqrt(density_sq.mean())),
            "point_count_mae": float(pdc_abs.mean()),
            "point_count_rmse": float(math.sqrt(pdc_sq.mean())),
            "nae": float((pdc_abs / (gt + 1e-6)).mean()),
            "density_nae": float((density_abs / (gt + 1e-6)).mean()),
            "gt_count_avg": float(gt.mean()),
            "point_count_avg": float(pdc.mean()),
            "point_score_max": float(point_score_max.max()),
            "point_score_min": float(point_score_min.min()),
            "point_score_mean": float(point_score_mean.mean()),
            "point_score_median": float(np.median(point_score_median)),
            "num_images": float(len(records)),
        }

        for topk_idx in range(1, 61):
            top_score = float(point_top60_scores[:, topk_idx - 1].mean())
            out[f"point_top60_score_{topk_idx:02d}"] = top_score

        for threshold_label in threshold_labels:
            key_suffix = _threshold_label_to_key(threshold_label)
            
            pdc_threshold_counts = np.asarray(
                [
                    record["point_counts_by_threshold"][threshold_label]
                    for record in records
                ],
                dtype=np.float64,
            )
            pdc_sq_thr = np.square(pdc_threshold_counts - gt)
            out[f"point_count_mae_thr_{key_suffix}"] = float(
                np.abs(pdc_threshold_counts - gt).mean()
            )
            out[f"point_count_mse_thr_{key_suffix}"] = float(pdc_sq_thr.mean())

        return out

    def compute(self):
        records = (
            list(self.records.values())
            if self.deduplicate_by_image_id
            else list(self.records)
        )
        return self._compute_metrics_from_records(records)

    def compute_synced(self):
        ## 新添代码
        # 步骤一：把每张图的局部 count 记录做跨进程聚合。
        # 步骤二：按 image_id 去重，避免分布式或重复采样时同一张图被重复统计。
        # 步骤三：最终只输出 counting 任务真正需要的 MAE / RMSE 指标，不再依赖 COCO evaluator。
        local_records = (
            list(self.records.values())
            if self.deduplicate_by_image_id
            else list(self.records)
        )
        gathered_records = all_gather(
            local_records,
            force_cpu=True,
            force_filesys=self.gather_pred_via_filesys,
        )

        if self.deduplicate_by_image_id:
            merged_records = {}
            for rank_records in gathered_records:
                for record in rank_records:
                    merged_records[int(record["image_id"])] = record
            merged_record_list = list(merged_records.values())
        else:
            merged_record_list = []
            for rank_records in gathered_records:
                merged_record_list.extend(rank_records)
            if (
                self.expected_num_records is not None
                and len(merged_record_list) > int(self.expected_num_records)
            ):
                merged_record_list = merged_record_list[: int(self.expected_num_records)]

        out = self._compute_metrics_from_records(merged_record_list)
        if self.detail_records_path and is_main_process():
            os.makedirs(os.path.dirname(self.detail_records_path), exist_ok=True)
            sort_key = (
                (lambda record: record["image_id"])
                if self.deduplicate_by_image_id
                else None
            )
            records_to_dump = (
                sorted(merged_record_list, key=sort_key)
                if sort_key is not None
                else merged_record_list
            )
            payload = (
                {
                    "predictions": [
                        self._make_prediction_record(record)
                        for record in records_to_dump
                    ]
                }
                if self.include_points
                else {
                    "metrics": out,
                    "records": records_to_dump,
                }
            )
            with open(self.detail_records_path, "w", encoding="utf-8") as f:
                json.dump(
                    payload,
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        self.reset()
        return out
        ## 新添代码
