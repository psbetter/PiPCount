# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

import json
import math
import os
from typing import Dict, List

import numpy as np

from sam3.train.utils.distributed import all_gather
from sam3.train.utils.distributed import is_main_process

_SCALE_EDGES = (0.0, 16.0, 32.0, 64.0, 128.0, float("inf"))
_SCALE_LABELS = ("s_0_16", "s_16_32", "s_32_64", "s_64_128", "s_128_inf")

def _scale_bucket(s: float):
    for i in range(len(_SCALE_EDGES) - 1):
        if _SCALE_EDGES[i] <= s < _SCALE_EDGES[i + 1]:
            return _SCALE_LABELS[i]
    return None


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

        self.gt_instance_by_image_id = {}
        gt_scale_annotation_file = "/home/pengshun/datasets/FSC-147/test_split_expanded_by_class_add_bbox.json"
        if gt_scale_annotation_file:
            self._load_gt_instance_meta(gt_scale_annotation_file)

    def _load_gt_instance_meta(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for entry in data.values():
            idx = int(entry.get("idx", -1))
            if idx < 0:
                continue
            cls = entry["classes"][0]
            ann = entry["annotation"][cls]
            points = ann["point"]
            boxes = ann.get("bbox", [])
            has_box = ann.get("has_box", [False] * len(points))
            scales = []
            for b, hb in zip(boxes, has_box):
                if hb:
                    x1, y1, x2, y2 = b
                    scales.append(float(np.sqrt(max(0.0, x2 - x1) * max(0.0, y2 - y1))))
                else:
                    scales.append(2.0)  # fallback, 后续用 has_box 过滤掉
            self.gt_instance_by_image_id[idx] = {
                "gt_points": points,
                "gt_boxes": boxes, 
                "gt_scales": scales,
                "gt_has_box": has_box,
            }

    def _compute_scale_instance_metrics(self, records, margin=2.0, n_bins=5, dup_radius=7.0):
        """按 GT 尺度逐对象分桶的实例级指标。

        匹配：每个 GT box 匹配其 box 内离中心最近的预测点（一对一）。
        两个比例（均 ∈ [0,1]，逐对象归桶）：
        - miss_rate = 漏匹配 GT 数 / GT 总数
        - dup_rate  = 有重复的 GT 数 / GT 总数
                        有重复 = box 内预测点数 − 匹配数 ≥ 1（≥2 个预测落同一 box）
        注：false_loc（不在任何 box 内的预测）与尺度感知机制无关，不计入。
        """
        # acc = {lab: {"n": 0.0, "miss": 0.0, "dup_obj": 0.0} for lab in _SCALE_LABELS}
        # 等频分桶：从全部 has_box=True 的尺度算分位数边界（每桶实例数相等）
        all_scales = []
        for r in records:
            sc = np.asarray(r.get("gt_scales") or [], dtype=np.float64)
            hb = np.asarray(r.get("gt_has_box") or [], dtype=bool)
            if sc.size and hb.shape == sc.shape:
                all_scales.extend(sc[hb].tolist())
        edges = np.quantile(
            np.asarray(all_scales, dtype=np.float64),
            np.linspace(0.0, 1.0, n_bins + 1)[1:-1],   # 5 桶 -> [0.2,0.4,0.6,0.8]
        )
        labels = [f"q{i+1}" for i in range(n_bins)]
        acc = {lab: {"n": 0.0, "miss": 0.0, "dup_obj": 0.0} for lab in labels}

        for record in records:
            gt_boxes = np.asarray(record.get("gt_boxes") or [], dtype=np.float64)   # [N,4] xyxy
            scales = np.asarray(record.get("gt_scales") or [], dtype=np.float64)
            has_box = np.asarray(record.get("gt_has_box") or [], dtype=bool)
            pred = np.asarray(record.get("raw_pdc_points") or [], dtype=np.float64)  # [K,2]
            pred = np.asarray(record.get("raw_pdc_points") or [], dtype=np.float64)
            if pred.ndim == 1:
                pred = pred.reshape(-1, 2)   # 空 -> (0,2)；即使异常扁平也强制变 (K,2)

            n_gt = gt_boxes.shape[0]

            n = int(min(gt_boxes.shape[0], scales.shape[0]))
            if n == 0:
                continue
            # 然后 guard：
            if pred.size == 0:
                for j in range(n_gt):
                    lab = labels[int(np.searchsorted(edges, scales[j]))]
                    acc[lab]["n"] += 1.0
                    acc[lab]["miss"] += 1.0
                continue

            if gt_boxes.size == 0:
                continue
            keep = has_box
            gt_boxes, scales = gt_boxes[keep], scales[keep]
            if gt_boxes.size == 0:
                continue

            n_gt = gt_boxes.shape[0]
            K = pred.shape[0]
            centers = (gt_boxes[:, :2] + gt_boxes[:, 2:]) / 2.0   # box 中心 [N,2]

            # if K == 0:
            #     for j in range(n_gt):
            #         lab = _scale_bucket(scales[j])
            #         if lab is None:
            #             continue
            #         acc[lab]["n"] += 1.0
            #         acc[lab]["miss"] += 1.0
            #     continue

            px, py = pred[:, 0], pred[:, 1]
            inside = (
                (px[:, None] >= gt_boxes[:, 0][None, :] - margin) &
                (px[:, None] <= gt_boxes[:, 2][None, :] + margin) &
                (py[:, None] >= gt_boxes[:, 1][None, :] - margin) &
                (py[:, None] <= gt_boxes[:, 3][None, :] + margin)
            )                                                        # [K, N]
            inside_count = inside.sum(axis=0)                        # [N] 每个 box 内预测点数
            dist_c = np.linalg.norm(pred[:, None, :] - centers[None, :, :], axis=-1)  # [K,N]

            # 一对一贪心匹配：每个 box 找 box 内离中心最近且未用的预测点
            used = np.zeros((K,), dtype=bool)
            matched_gt = np.zeros((n_gt,), dtype=bool)
            for j in range(n_gt):
                cand = np.where(inside[:, j] & ~used)[0]
                if cand.size == 0:
                    continue
                m = cand[np.argmin(dist_c[cand, j])]
                used[m] = True
                matched_gt[j] = True

            # dup：目标中心 dup_radius 内 ≥2 个预测点（F4 堆叠）
            center_count = (dist_c <= dup_radius).sum(axis=0) 

            # 逐对象归桶
            for j in range(n_gt):
                lab = labels[int(np.searchsorted(edges, scales[j]))]   # 0..n_bins-1
                a = acc[lab]
                a["n"] += 1.0
                if not matched_gt[j]:
                    a["miss"] += 1.0
                # if int(inside_count[j]) - int(matched_gt[j]) >= 1:
                #     a["dup_obj"] += 1.0
                if center_count[j] >= 2:                               # 关键改动
                    a["dup_obj"] += 1.0

        out = {}
        for lab, a in acc.items():
            n = a["n"]
            out[f"inst_n_{lab}"] = n
            out[f"inst_miss_rate_{lab}"] = (a["miss"] / n) if n else float("nan")
            out[f"inst_dup_rate_{lab}"] = (a["dup_obj"] / n) if n else float("nan")
        return out

    def _compute_sparsity_metrics(self, records, n_bins=5):
        """按图像稀疏度（GT 数量）等频分桶的图级计数指标。

        稀疏度 = 每张图的 gt_count；按 gt_count 分位数把图像分成等数量的桶。
        指标（图级）：MAE / NAE / RMSE（用 pdc_count，与全局 mae/nae 口径一致）。
        """
        gt = np.asarray([r["gt_count"] for r in records], dtype=np.float64)
        pdc = np.asarray([r["pdc_count"] for r in records], dtype=np.float64)
        if gt.size == 0:
            return {}

        edges = np.quantile(gt, np.linspace(0.0, 1.0, n_bins + 1)[1:-1])
        labels = [f"sp{i+1}" for i in range(n_bins)]
        bin_idx = np.clip(np.searchsorted(edges, gt), 0, n_bins - 1)

        abs_err = np.abs(pdc - gt)
        nae = abs_err / (gt + 1e-6)

        out = {}
        for i, lab in enumerate(labels):
            m = bin_idx == i
            out[f"sparsity_n_{lab}"] = float(m.sum())
            if not m.any():
                out[f"sparsity_mae_{lab}"] = float("nan")
                out[f"sparsity_nae_{lab}"] = float("nan")
                out[f"sparsity_rmse_{lab}"] = float("nan")
                continue
            out[f"sparsity_gt_min_{lab}"] = float(gt[m].min())
            out[f"sparsity_gt_max_{lab}"] = float(gt[m].max())
            out[f"sparsity_mae_{lab}"] = float(abs_err[m].mean())
            out[f"sparsity_nae_{lab}"] = float(nae[m].mean())
            out[f"sparsity_rmse_{lab}"] = float(np.sqrt(np.square(pdc[m] - gt[m]).mean()))
        return out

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

            for sample_idx, (image_id, gt_count, text_id) in enumerate(
                zip(image_ids.detach().cpu().tolist(), gt_counts, text_ids)
            ):
                pred = (
                    predictions[int(image_id)]
                    if self.deduplicate_by_image_id
                    else stage_predictions[sample_idx]
                )
                record = {
                    "image_id": int(image_id),
                    "gt_count": int(gt_count),
                    "pred_count": int(pred["pred_count"]),
                    "rsc_count": int(pred["rsc_count"]),
                    "pdc_count": int(pred["pdc_count"]),
                    "pred_count_density": int(pred["pred_count_density"]),
                    "rsc_counts_by_threshold": dict(pred["rsc_counts_by_threshold"]),
                    "pdc_counts_by_threshold": dict(pred["pdc_counts_by_threshold"]),
                    "pdc_score_max": float(pred["pdc_score_max"]),
                    "pdc_score_min": float(pred["pdc_score_min"]),
                    "pdc_score_mean": float(pred["pdc_score_mean"]),
                    "pdc_score_median": float(pred["pdc_score_median"]),
                    "pdc_top60_scores": list(pred["pdc_top60_scores"]),
                }
                meta = self.gt_instance_by_image_id.get(int(image_id))
                if meta is not None:
                    record["gt_points"] = meta["gt_points"]
                    record["gt_boxes"]  = meta["gt_boxes"]
                    record["gt_scales"] = meta["gt_scales"]
                    record["gt_has_box"] = meta["gt_has_box"]
                record["class_name"] = (
                    batch.find_text_batch[text_id]
                    if 0 <= text_id < len(batch.find_text_batch)
                    else ""
                )
                if self.include_points:
                    record["pred_points"] = (
                        pred["pred_count_points"].detach().cpu().tolist()
                    )
                    record["raw_pdc_points"] = (
                        pred["raw_pdc_points"].detach().cpu().tolist()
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
                "fused_count_avg": 0.0,
                "rsc_count_avg": 0.0,
                "pdc_count_avg": 0.0,
                "pdc_score_max": 0.0,
                "pdc_score_min": 0.0,
                "pdc_score_mean": 0.0,
                "pdc_score_median": 0.0,
                "fused_count_mae": 0.0,
                "rsc_count_mae": 0.0,
                "pdc_count_mae": 0.0,
                "density_count_mae": 0.0,
                "fused_count_mse": 0.0,
                "rsc_count_mse": 0.0,
                "pdc_count_mse": 0.0,
                "density_count_mse": 0.0,
                "fused_count_rmse": 0.0,
                "rsc_count_rmse": 0.0,
                "pdc_count_rmse": 0.0,
                "density_count_rmse": 0.0,
                "num_images": 0.0,
            }
            for topk_idx in range(1, 61):
                out[f"pdc_top60_score_{topk_idx:02d}"] = 0.0
            for threshold_label in threshold_labels:
                key_suffix = _threshold_label_to_key(threshold_label)
                out[f"rsc_count_mae_thr_{key_suffix}"] = 0.0
                out[f"rsc_count_mse_thr_{key_suffix}"] = 0.0
                out[f"pdc_count_mae_thr_{key_suffix}"] = 0.0
                out[f"pdc_count_mse_thr_{key_suffix}"] = 0.0
            return out

        gt = np.asarray([record["gt_count"] for record in records], dtype=np.float64)
        fused = np.asarray(
            [record["pred_count"] for record in records], dtype=np.float64
        )
        rsc = np.asarray([record["rsc_count"] for record in records], dtype=np.float64)
        pdc = np.asarray([record["pdc_count"] for record in records], dtype=np.float64)
        density_count = np.asarray([record["pred_count_density"] for record in records], dtype=np.float64)
        pdc_score_max = np.asarray(
            [record["pdc_score_max"] for record in records], dtype=np.float64
        )
        pdc_score_min = np.asarray(
            [record["pdc_score_min"] for record in records], dtype=np.float64
        )
        pdc_score_mean = np.asarray(
            [record["pdc_score_mean"] for record in records], dtype=np.float64
        )
        pdc_score_median = np.asarray(
            [record["pdc_score_median"] for record in records], dtype=np.float64
        )
        pdc_top60_scores = np.asarray(
            [record["pdc_top60_scores"] for record in records], dtype=np.float64
        )

        fused_abs = np.abs(fused - gt)
        rsc_abs = np.abs(rsc - gt)
        pdc_abs = np.abs(pdc - gt)
        density_abs = np.abs(density_count - gt)

        fused_sq = np.square(fused - gt)
        rsc_sq = np.square(rsc - gt)
        pdc_sq = np.square(pdc - gt)
        density_sq = np.square(density_count - gt)

        out = {
            # "mae": float(fused_abs.mean()),
            # "mse": float(fused_sq.mean()),
            # "rmse": float(math.sqrt(fused_sq.mean())),
            "mae": float(pdc_abs.mean()),
            # "mse": float(density_sq.mean()),
            "rmse": float(math.sqrt(pdc_sq.mean())),
            # "fused_count_mae": float(fused_abs.mean()),
            # "rsc_count_mae": float(rsc_abs.mean()),
            "density_count_mae": float(density_abs.mean()),
            "density_count_rmse": float(math.sqrt(density_sq.mean())),
            "pdc_count_mae": float(pdc_abs.mean()),
            "pdc_count_rmse": float(math.sqrt(pdc_sq.mean())),
            # "fused_count_mse": float(fused_sq.mean()),
            # "rsc_count_mse": float(rsc_sq.mean()),
            # "pdc_count_mse": float(pdc_sq.mean()),
            # "density_count_mse": float(density_sq.mean()),
            # "fused_count_rmse": float(math.sqrt(fused_sq.mean())),
            # "rsc_count_rmse": float(math.sqrt(rsc_sq.mean())),
            "nae": float((pdc_abs / (gt + 1e-6)).mean()),
            "density_nae": float((density_abs / (gt + 1e-6)).mean()),
            "gt_count_avg": float(gt.mean()),
            "fused_count_avg": float(fused.mean()),
            "rsc_count_avg": float(rsc.mean()),
            "pdc_count_avg": float(pdc.mean()),
            "pdc_score_max": float(pdc_score_max.max()),
            "pdc_score_min": float(pdc_score_min.min()),
            "pdc_score_mean": float(pdc_score_mean.mean()),
            "pdc_score_median": float(np.median(pdc_score_median)),
            "num_images": float(len(records)),
        }

        for topk_idx in range(1, 61):
            top_score = float(pdc_top60_scores[:, topk_idx - 1].mean())
            out[f"pdc_top60_score_{topk_idx:02d}"] = top_score

        for threshold_label in threshold_labels:
            key_suffix = _threshold_label_to_key(threshold_label)
            rsc_threshold_counts = np.asarray(
                [
                    record["rsc_counts_by_threshold"][threshold_label]
                    for record in records
                ],
                dtype=np.float64,
            )
            pdc_threshold_counts = np.asarray(
                [
                    record["pdc_counts_by_threshold"][threshold_label]
                    for record in records
                ],
                dtype=np.float64,
            )
            rsc_sq_thr = np.square(rsc_threshold_counts - gt)
            pdc_sq_thr = np.square(pdc_threshold_counts - gt)
            out[f"rsc_count_mae_thr_{key_suffix}"] = float(
                np.abs(rsc_threshold_counts - gt).mean()
            )
            out[f"rsc_count_mse_thr_{key_suffix}"] = float(rsc_sq_thr.mean())
            out[f"pdc_count_mae_thr_{key_suffix}"] = float(
                np.abs(pdc_threshold_counts - gt).mean()
            )
            out[f"pdc_count_mse_thr_{key_suffix}"] = float(pdc_sq_thr.mean())

        out.update(self._compute_scale_instance_metrics(records))
        out.update(self._compute_sparsity_metrics(records))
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
