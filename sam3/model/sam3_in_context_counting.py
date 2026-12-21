# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

"""Video-like (multi-frame) counting forward with cross-frame context propagation.

``Sam3Image.forward`` 目前 ``assert num_frames == 1``，只能处理单帧图像，且其
编码器只做单帧内的 self-attention + 文本 cross-attention，没有跨帧信息交换。
为了不改动 ``sam3/model/sam3_image.py``，这里新增一个 ``Sam3Image`` 的子类：

1. 整段 ``img_batch``（N 帧，datapoint-major 排列）只跑一次 backbone；
2. 对每个帧做一次 ``forward_grounding``，得到该帧的 counting 输出；
3. **跨帧上下文**：把同一条 clip 里“其它帧”的 backbone 特征池化成一个上下文 token，
   经一个可学习投影 ``context_proj`` 追加到该帧的 prompt（文本 + 几何 prompt）末尾。
   ``context_pooling`` 支持两种：
     - ``"gt_points"``（默认）：在其它帧特征图上按该帧 GT point 双线性采样再均值池化，
       得到“带标签的类原型”（FSS/FSC 标准做法）；
     - ``"global"``：其它帧特征做全局平均池化（无标签视觉上下文，用于 A/B 对比）。
   编码器的 image→prompt cross-attention 与 segmentation head 的
   ``cross_attend_prompt`` 都是 mask-aware 的，因此查询帧的图像 token 会 attend 到
   这个上下文 token，实现“查询帧被上下文帧条件化”。

这和 FSS-SANSA 的“support↔query self-attention”思路一致（support 特征注入
query），只是这里用轻量的“池化上下文 token 注入 prompt”来实现，改动最小、可训练
（``context_proj`` 随机初始化，随训练学习）。

数据布局约定（collator 产出）：
    img_batch: [dp0_f0, dp0_f1, ..., dp0_fN-1, dp1_f0, ...]  （datapoint-major）
    find_inputs[t].img_ids = [t, N+t, 2N+t, ...]              （第 t 帧的所有 clip）
因此同一 clip 的 N 帧在 ``img_batch`` / ``backbone_fpn`` 里是连续的。

用法（config）：
    model:
      _target_: sam3.model.sam3_video_counting.build_sam3_video_counting_model
      use_cross_frame_context: true
      context_pooling: gt_points   # 或 global（无标签上下文基线）
      ...（其余参数与 build_pipcount_model 完全一致）
"""

import pkg_resources

import torch
import torch.nn.functional as F
from torch import nn

from sam3.model.data_misc import BatchedDatapoint
from sam3.model.geometry_encoders import Prompt
from sam3.model.model_misc import SAM3Output
from sam3.model.sam3_image import Sam3Image

from sam3.model.maskformer_segmentation_in_context import PixelDecoder, UniversalSegmentationHead
from sam3.model.model_misc import (
    MultiheadAttentionWrapper as MultiheadAttention,
)


class Sam3VideoCounting(Sam3Image):
    """Multi-frame counting forward + cross-frame context propagation.

    只覆盖 ``forward`` 和 ``_encode_prompt``；其余（``forward_grounding``、
    ``back_convert``、backbone、segmentation head、PixelLevelDenseCounter、
    checkpoint 加载）全部继承自 ``Sam3Image``，因此权重/ckpt 键与现有图像模型
    保持一致，仅新增 ``context_proj`` 参数。
    """

    def __init__(
        self,
        *args,
        context_dim: int = 256,
        use_cross_frame_context: bool = True,
        context_pooling: str = "gt_points",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.context_dim = context_dim
        self.use_cross_frame_context = use_cross_frame_context
        assert context_pooling in {"gt_points", "global"}, (
            f"context_pooling must be 'gt_points' or 'global', got {context_pooling!r}"
        )
        self.context_pooling = context_pooling
        self._current_context_embed = None
        if self.use_cross_frame_context:
            # 把池化后的跨帧特征投影成 prompt token。
            self.context_proj = nn.Sequential(
                nn.Linear(context_dim, context_dim),
                nn.LayerNorm(context_dim),
            )

    # ------------------------------------------------------------------ #
    # 跨帧上下文
    # ------------------------------------------------------------------ #
    def _compute_frame_features(self, backbone_out, input, num_frames) -> torch.Tensor:
        """计算每帧的上下文特征 -> (B, N, C)。

        - ``gt_points``：在每帧顶层 backbone 特征上用该帧 GT point 做双线性采样，
          再求均值，得到“带标签的类原型”（FSS/FSC 标准做法）。
        - ``global``：每帧顶层特征做全局平均池化（无标签视觉上下文，基线）。
        """
        feats = backbone_out["backbone_fpn"]
        if isinstance(feats, (list, tuple)):
            feats = feats[0]  # 最高分辨率层级（288x288），点采样更精细

        per_stage = []
        for stage_id in range(num_frames):
            img_ids = input.find_inputs[stage_id].img_ids
            feats_k = feats[img_ids]  # (B, C, H, W)

            if (
                self.context_pooling == "gt_points"
                and input.find_targets is not None
                and input.find_targets[stage_id] is not None
            ):
                target = input.find_targets[stage_id]
                per_stage.append(
                    self._pool_at_gt_points(
                        feats_k, target.points_padded, target.num_boxes
                    )
                )
            else:
                per_stage.append(feats_k.mean(dim=(-2, -1)))  # (B, C)

        return torch.stack(per_stage, dim=1)  # (B, N, C)

    def _pool_at_gt_points(self, feats, points_padded, num_boxes) -> torch.Tensor:
        """在特征图上按 GT point 双线性采样并均值池化 -> (B, C)。

        Args:
            feats: (B, C, H, W)
            points_padded: (B, P, 2) 归一化坐标 [0,1]，padding 位置为 (0,0)
            num_boxes: (B,) 每帧有效 point 数
        """
        if (
            points_padded is None
            or num_boxes is None
            or points_padded.numel() == 0
        ):
            return feats.mean(dim=(-2, -1))

        P = points_padded.shape[1]
        grid = points_padded * 2.0 - 1.0  # (B, P, 2) -> [-1, 1]
        grid = grid[:, None, :, :].to(dtype=feats.dtype)  # (B, 1, P, 2)
        sampled = F.grid_sample(
            feats,
            grid,
            mode="bilinear",
            align_corners=True,
            padding_mode="border",
        )  # (B, C, 1, P)
        sampled = sampled[:, :, 0, :].permute(0, 2, 1)  # (B, P, C)

        # 只对有效 point 求均值，忽略 padding。
        mask = (
            torch.arange(P, device=points_padded.device)[None, :]
            < num_boxes[:, None]
        )  # (B, P)
        valid = mask.to(dtype=sampled.dtype).unsqueeze(-1)  # (B, P, 1)
        proto = (sampled * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)  # (B, C)
        return proto

    def _gather_context_embed(
        self, frame_features: torch.Tensor, stage_id: int, num_frames: int
    ):
        """对第 ``stage_id`` 帧，取同一 clip 中其它帧特征的均值作为上下文。"""
        if num_frames <= 1:
            return None
        keep = torch.ones(num_frames, dtype=torch.bool, device=frame_features.device)
        keep[stage_id] = False
        ctx = frame_features[:, keep, :].mean(dim=1)  # (B, C)
        return self.context_proj(ctx)  # (B, C)

    # ------------------------------------------------------------------ #
    # prompt 增强：追加跨帧上下文 token
    # ------------------------------------------------------------------ #
    def _encode_prompt(
        self,
        backbone_out,
        find_input,
        geometric_prompt,
        visual_prompt_embed=None,
        visual_prompt_mask=None,
        encode_text=True,
        prev_mask_pred=None,
    ):
        prompt, prompt_mask, backbone_out = super()._encode_prompt(
            backbone_out,
            find_input,
            geometric_prompt,
            visual_prompt_embed=visual_prompt_embed,
            visual_prompt_mask=visual_prompt_mask,
            encode_text=encode_text,
            prev_mask_pred=prev_mask_pred,
        )
        ctx = self._current_context_embed
        if ctx is not None:
            # prompt: (seq, B, 256) seq-first；prompt_mask: (B, seq)，False=valid。
            prompt = torch.cat([prompt, ctx.unsqueeze(0)], dim=0)
            ctx_mask = prompt_mask.new_zeros((prompt_mask.shape[0], 1))
            prompt_mask = torch.cat([prompt_mask, ctx_mask], dim=1)
        return prompt, prompt_mask, backbone_out

    # ------------------------------------------------------------------ #
    # 多帧 forward
    # ------------------------------------------------------------------ #
    def forward(self, input: BatchedDatapoint):
        # if not hasattr(self, "_logged_shape"):
        #     print(
        #         f"[Sam3VideoCounting] img_batch={tuple(input.img_batch.shape)} "
        #         f"num_frames={len(input.find_inputs)}",
        #         flush=True,
        #     )
        #     self._logged_shape = True
        device = self.device
        backbone_out = {"img_batch_all_stages": input.img_batch}
        backbone_out.update(self.backbone.forward_image(input.img_batch))
        num_frames = len(input.find_inputs)

        text_outputs = self.backbone.forward_text(input.find_text_batch, device=device)
        backbone_out.update(text_outputs)

        frame_features = None
        if self.use_cross_frame_context and num_frames > 1:
            frame_features = self._compute_frame_features(backbone_out, input, num_frames)

        previous_stages_out = SAM3Output(
            iter_mode=SAM3Output.IterMode.LAST_STEP_PER_STAGE
        )

        for stage_id in range(num_frames):
            find_input = input.find_inputs[stage_id]
            find_target = (
                input.find_targets[stage_id]
                if input.find_targets is not None
                else None
            )

            self._current_context_embed = (
                self._gather_context_embed(frame_features, stage_id, num_frames)
                if frame_features is not None
                else None
            )

            geometric_prompt = Prompt(
                box_embeddings=find_input.input_boxes,
                box_mask=find_input.input_boxes_mask,
                box_labels=find_input.input_boxes_label,
            )

            out = self.forward_grounding(
                backbone_out=backbone_out,
                find_input=find_input,
                find_target=find_target,
                geometric_prompt=geometric_prompt,
            )
            previous_stages_out.append([out])

        self._current_context_embed = None
        return previous_stages_out

def _create_segmentation_head(compile_mode=None):
    """Create segmentation head with pixel decoder."""
    pixel_decoder = PixelDecoder(
        num_upsampling_stages=3,
        interpolation_mode="nearest",
        hidden_dim=256,
        compile_mode=compile_mode,
    )

    cross_attend_prompt = MultiheadAttention(
        num_heads=8,
        dropout=0,
        embed_dim=256,
    )

    segmentation_head = UniversalSegmentationHead(
        hidden_dim=256,
        upsampling_stages=3,
        aux_masks=False,
        presence_head=False,
        dot_product_scorer=None,
        act_ckpt=True,
        cross_attend_prompt=cross_attend_prompt,
        pixel_decoder=pixel_decoder,
    )
    return segmentation_head

def build_sam3_video_counting_model(
    bpe_path=None,
    device="cuda" if torch.cuda.is_available() else "cpu",
    eval_mode=True,
    checkpoint_path=None,
    load_from_HF=True,
    ref_row=2,
    ref_line=2,
    enable_inst_interactivity=False,
    enable_encoder_cross_attn_lora=False,
    encoder_cross_attn_lora_r=8,
    encoder_cross_attn_lora_alpha=8,
    encoder_cross_attn_lora_dropout=0.0,
    compile=False,
    context_dim=256,
    use_cross_frame_context=True,
    context_pooling="gt_points",
):
    """构建多帧 counting 模型（含跨帧上下文）。

    组件构建 / checkpoint 加载 / device 逻辑与 ``build_sam3_image_model`` 一致，
    只是最终实例化成 ``Sam3VideoCounting``，并额外带上 ``context_proj``。
    """
    from sam3 import model_builder as mb

    if bpe_path is None:
        bpe_path = pkg_resources.resource_filename(
            "sam3", "assets/bpe_simple_vocab_16e6.txt.gz"
        )

    compile_mode = "default" if compile else None
    vision_encoder = mb._create_vision_backbone(
        compile_mode=compile_mode,
        enable_inst_interactivity=enable_inst_interactivity,
    )
    text_encoder = mb._create_text_encoder(bpe_path)
    backbone = mb._create_vl_backbone(vision_encoder, text_encoder)
    transformer = mb._create_sam3_transformer(
        enable_encoder_cross_attn_lora=enable_encoder_cross_attn_lora,
        encoder_cross_attn_lora_r=encoder_cross_attn_lora_r,
        encoder_cross_attn_lora_alpha=encoder_cross_attn_lora_alpha,
        encoder_cross_attn_lora_dropout=encoder_cross_attn_lora_dropout,
    )
    dot_prod_scoring = mb._create_dot_product_scoring()
    segmentation_head = _create_segmentation_head(compile_mode=compile_mode)
    pred_head = mb._create_pred_head(row=ref_row, line=ref_line)
    input_geometry_encoder = mb._create_geometry_encoder()

    matcher = None
    if not eval_mode:
        from sam3.train.matcher import DensePointHungarianMatcher

        matcher = DensePointHungarianMatcher(cost_class=1.0, cost_point=0.05)

    model = Sam3VideoCounting(
        backbone=backbone,
        transformer=transformer,
        input_geometry_encoder=input_geometry_encoder,
        segmentation_head=segmentation_head,
        pdc_branch=pred_head,
        num_feature_levels=1,
        o2m_mask_predict=True,
        dot_prod_scoring=dot_prod_scoring,
        use_instance_query=False,
        multimask_output=True,
        inst_interactive_predictor=None,
        matcher=matcher,
        context_dim=context_dim,
        use_cross_frame_context=use_cross_frame_context,
        context_pooling=context_pooling,
    )

    if checkpoint_path is None:
        checkpoint_path = mb._resolve_local_checkpoint_path()
        if checkpoint_path is not None:
            print(f"Using local checkpoint: {checkpoint_path}")
    if load_from_HF and checkpoint_path is None:
        checkpoint_path = mb.download_ckpt_from_hf()
    if checkpoint_path is not None:
        mb._load_checkpoint(model, checkpoint_path)

    model = mb._setup_device_and_mode(model, device, eval_mode)
    return model


__all__ = ["Sam3VideoCounting", "build_sam3_video_counting_model"]
