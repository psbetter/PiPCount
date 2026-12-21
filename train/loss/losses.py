"""Pixel-level dense counter loss and matchers."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

from sam3.train.loss.loss_fns import LossWithWeights


def _get_pred_logits(outputs):
    if "pred_logits" in outputs:
        return outputs["pred_logits"]
    raise KeyError("Pixel-level dense counter output missing required key: pred_logits")


def _get_pred_points(outputs):
    if "pred_points" in outputs:
        return outputs["pred_points"]
    raise KeyError("Pixel-level dense counter output missing required key: pred_points")


def _get_pred_image_size(outputs):
    if "input_image_size" in outputs:
        return outputs["input_image_size"]
    raise KeyError(
        "Pixel-level dense counter output missing required key: input_image_size"
    )


class SpacingAwareHungarianMatcher(torch.nn.Module):
    """Basic Hungarian + scale-normalized distance (kNN scale only).

    ``C = cost_point * ||p_hat_i - p_j|| / s_j - cost_class * p_i[label_j]``
    with ``s_j = beta * d_j`` (distance to the nearest *other* GT; a single GT
    gets ``fallback_scale``).

    No radius window, no ignore ring, no repair: the only delta over the plain
    Hungarian matcher is dividing the distance term by the instance scale.
    """

    def __init__(
        self,
        cost_class: float = 1.0,
        cost_point: float = 1.0,
        knn_scale_factor: float = 1.0,   # beta: s_j = beta * d_j
        fallback_scale: float = 24.0,    # single-GT scale (no kNN neighbour)
    ):
        super().__init__()
        if cost_class < 0 or cost_point < 0:
            raise ValueError("costs must be nonnegative")
        if cost_class == 0 and cost_point == 0:
            raise ValueError("all costs cant be 0")
        if knn_scale_factor <= 0 or fallback_scale <= 0:
            raise ValueError("scale parameters must be positive")

        self.cost_class = float(cost_class)
        self.cost_point = float(cost_point)
        self.knn_scale_factor = float(knn_scale_factor)
        self.fallback_scale = float(fallback_scale)


    def _knn_scales(self, gt_points: np.ndarray) -> np.ndarray:
        """Per-GT instance scale ``s_j = beta * d_j`` (kNN neighbour distance)."""
        n = gt_points.shape[0]
        if n == 0:
            return np.zeros((0,), dtype=np.float64)
        if n == 1:
            return np.full((1,), self.fallback_scale, dtype=np.float64)

        dists, _ = cKDTree(gt_points).query(gt_points, k=2, workers=-1)
        d = np.asarray(dists[:, 1], dtype=np.float64)
        return np.maximum(self.knn_scale_factor * d, 1e-6)

    @torch.no_grad()
    def forward(self, outputs, targets):
        logits_all = _get_pred_logits(outputs)  # [B, Q, C]
        points_all = _get_pred_points(outputs)  # [B, Q, 2]
        probs_all = logits_all.detach().float().softmax(dim=-1).cpu().numpy()
        points_np = points_all.detach().float().cpu().numpy()

        batch_size, num_pred = logits_all.shape[:2]
        indices: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for b in range(batch_size):
            gt_points = (
                targets[b]["point"].detach().float().cpu()
                .reshape(-1, 2).numpy().astype(np.float64)
            )
            gt_labels = (
                targets[b]["labels"].detach().long().cpu()
                .reshape(-1).numpy().astype(np.int64)
            )
            num_gt = gt_points.shape[0]

            if num_gt == 0 or num_pred == 0:
                indices.append(
                    (
                        torch.empty(0, dtype=torch.int64),
                        torch.empty(0, dtype=torch.int64),
                    )
                )
                continue

            probs = probs_all[b]        # [Q, C]
            pts = points_np[b]          # [Q, 2]

            dist = np.linalg.norm(pts[:, None, :] - gt_points[None, :, :], axis=-1)  # [Q, N]

            scales = self._knn_scales(gt_points)                    # [N]
            cost = self.cost_point * (dist / scales[None, :]) \
                - self.cost_class * probs[:, gt_labels]             # [Q, N]

            # rows = predictions (src), cols = GT (tgt).
            src, tgt = linear_sum_assignment(cost)
            indices.append(
                (
                    torch.as_tensor(src, dtype=torch.int64),
                    torch.as_tensor(tgt, dtype=torch.int64),
                )
            )

        return indices


class HungarianMatcher(torch.nn.Module):

    def __init__(self, cost_class: float = 1.0, cost_point: float = 1.0):
        super().__init__()
        self.cost_class = float(cost_class)
        self.cost_point = float(cost_point)
        self.last_unmatched_gt_before_repair = []
        self.last_unmatched_gt_before_repair_avg = 0.0
        assert self.cost_class != 0 or self.cost_point != 0, "all costs cant be 0"

    @torch.no_grad()
    def forward(self, outputs, targets):
        pred_logits_all = _get_pred_logits(outputs)
        pred_points_all = _get_pred_points(outputs)
        bs, num_queries = pred_logits_all.shape[:2]
        indices = []
        unmatched_before_repair_per_batch = []

        for b in range(bs):
            pred_logits = pred_logits_all[b]
            pred_points = pred_points_all[b]
            tgt_labels = targets[b]["labels"]
            tgt_points = targets[b]["point"]

            num_pred = int(num_queries)
            num_gt = int(tgt_points.shape[0])

            if num_pred == 0 or num_gt == 0:
                unmatched_before_repair_per_batch.append(float(num_gt))
                indices.append(
                    (
                        torch.empty(0, dtype=torch.int64),
                        torch.empty(0, dtype=torch.int64),
                    )
                )
                continue

            out_prob = pred_logits.softmax(-1)
            cost_class = -out_prob[:, tgt_labels]
            cost_point = torch.cdist(pred_points, tgt_points, p=2)
            cost = self.cost_point * cost_point + self.cost_class * cost_class
            row_ind, col_ind = linear_sum_assignment(cost.cpu().numpy())
            unmatched_before_repair_per_batch.append(float(num_gt - len(col_ind)))
            indices.append(
                (
                    torch.as_tensor(row_ind, dtype=torch.int64),
                    torch.as_tensor(col_ind, dtype=torch.int64),
                )
            )

        self.last_unmatched_gt_before_repair = unmatched_before_repair_per_batch
        self.last_unmatched_gt_before_repair_avg = (
            float(np.mean(unmatched_before_repair_per_batch))
            if unmatched_before_repair_per_batch
            else 0.0
        )
        return indices


class PiPCountLoss(LossWithWeights):
    def __init__(
        self,
        weight_dict=None,
        compute_aux=False,
        eos_coef=0.5,
        matcher_cost_class=1.0,
        matcher_cost_point=0.05,
        tempture = 60,
    ):
        super().__init__(weight_dict, compute_aux, supports_o2m_loss=False)
        self.eos_coef = eos_coef

        self.matcher = SpacingAwareHungarianMatcher(
            cost_class=matcher_cost_class,
            cost_point=matcher_cost_point,
        )

        empty_weight = torch.ones(2)
        empty_weight[0] = eos_coef
        self.register_buffer("empty_weight", empty_weight)
        self.target_keys.append("points")

        self.tempture = tempture


    def _build_pred_targets(self, outputs, targets):
        target_list = []
        input_image_size = _get_pred_image_size(outputs)
        for batch_idx, num_gt in enumerate(targets["num_boxes"].tolist()):
            gt_points = targets["points_padded"][batch_idx, :num_gt]
            image_h, image_w = input_image_size[batch_idx]
            scale = gt_points.new_tensor((image_w, image_h))
            gt_points = gt_points * scale
            target_list.append(
                {
                    "labels": torch.ones(
                        num_gt, dtype=torch.long, device=gt_points.device
                    ),
                    "point": gt_points,
                }
            )
        return target_list

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat(
            [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]
        )
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _loss_labels(self, outputs, pred_targets, indices):
        src_logits = _get_pred_logits(outputs)
        if sum(len(src) for src, _ in indices) == 0:
            target_classes = torch.zeros(
                src_logits.shape[:2], dtype=torch.int64, device=src_logits.device
            )
        else:
            idx = self._get_src_permutation_idx(indices)
            target_classes_o = torch.cat(
                [t["labels"][j] for t, (_, j) in zip(pred_targets, indices)]
            )
            target_classes = torch.full(
                src_logits.shape[:2], 0, dtype=torch.int64, device=src_logits.device
            )
            target_classes[idx] = target_classes_o
        loss_ce = F.cross_entropy(
            src_logits.transpose(1, 2),
            target_classes,
            self.empty_weight.to(src_logits.device),
        )

        log_probs = F.log_softmax(src_logits, dim=-1)
        pos_mask = target_classes == 1
        neg_mask = target_classes == 0

        loss_ce_pos = (
            (-log_probs[..., 1][pos_mask]).sum()
            if pos_mask.any()
            else src_logits.sum() * 0.0
        )
        loss_ce_neg = (
            (-log_probs[..., 0][neg_mask]).sum()
            if neg_mask.any()
            else src_logits.sum() * 0.0
        )
        return loss_ce, loss_ce_pos, loss_ce_neg

    def _loss_points(self, outputs, pred_targets, indices, num_boxes):
        pred_points = _get_pred_points(outputs)
        if sum(len(src) for src, _ in indices) == 0:
            return pred_points.sum() * 0.0
        idx = self._get_src_permutation_idx(indices)
        src_points = pred_points[idx]
        target_points = torch.cat(
            [t["point"][j] for t, (_, j) in zip(pred_targets, indices)], dim=0
        )
        loss_point = F.mse_loss(src_points, target_points, reduction="none")
        return loss_point.sum() / num_boxes

    
    def _get_density_targets(self, targets):
        density = targets.get("density")
        assert density is not None, f"gt density must not be None"
        if density.dim() == 3:
            density = density.unsqueeze(1)  # (B, H, W) -> (B, 1, H, W)
        return density * self.tempture

    def _loss_density(self, outputs, targets, indices):
        if "density" in outputs:
            pred =  outputs["density"]
        else:
            raise KeyError(
                f"density regression output missing required key: {pred_key} "
                f"(available keys: {sorted(outputs.keys())})"
            )
        density_map = self._get_density_targets(targets)

        if pred.dim() == 3:
            pred = pred.unsqueeze(1)  # (B, H, W) -> (B, 1, H, W)
        assert pred.dim() == 4, f"pred density must be 3D/4D, got {pred.dim()}D"
        assert pred.shape[1] == 1, (
            f"pred density should have 1 channel, got {pred.shape[1]}"
        )

        density_map = density_map.to(device=pred.device, dtype=pred.dtype)

        if pred.shape != density_map.shape:
            raise ValueError(
                f"pred density {tuple(pred.shape)} and GT density "
                f"{tuple(density_map.shape)} must match after downsampling. "
            )

        loss = F.mse_loss(pred, density_map, reduction="mean")
        return loss


    def get_loss(self, outputs, targets, indices, num_boxes):
        _ = indices
        assert (
            "pred_logits" in outputs
            and "pred_points" in outputs
            and "input_image_size" in outputs
        )
        pred_targets = self._build_pred_targets(outputs, targets)
        pred_indices = self.matcher(outputs, pred_targets)
        loss_ce, loss_ce_pos, loss_ce_neg = self._loss_labels(
            outputs, pred_targets, pred_indices
        )
        loss_point = self._loss_points(outputs, pred_targets, pred_indices, num_boxes)
        
        loss_density = self._loss_density(
            outputs, targets, None
        )

        return {
            "loss_cls": loss_ce,
            "loss_point": loss_point,
            "loss_density": loss_density,
        }


__all__ = [
    "PiPCountLoss",
]
