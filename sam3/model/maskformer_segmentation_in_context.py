# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

from .model_misc import MLP

from model.counter_heads import DensityRegressor
from model.feature_enhancer import AdaptivelyScaleFeatureEnhancer


class LinearPresenceHead(nn.Sequential):
    def __init__(self, d_model):
        # a hack to make `LinearPresenceHead` compatible with old checkpoints
        super().__init__(nn.Identity(), nn.Identity(), nn.Linear(d_model, 1))

    def forward(self, hs, prompt, prompt_mask):
        return super().forward(hs)


class MaskPredictor(nn.Module):
    def __init__(self, hidden_dim, mask_dim):
        super().__init__()
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)

    def forward(self, obj_queries, pixel_embed):
        if len(obj_queries.shape) == 3:
            if pixel_embed.ndim == 3:
                # batch size was omitted
                mask_preds = torch.einsum(
                    "bqc,chw->bqhw", self.mask_embed(obj_queries), pixel_embed
                )
            else:
                mask_preds = torch.einsum(
                    "bqc,bchw->bqhw", self.mask_embed(obj_queries), pixel_embed
                )
        else:
            # Assumed to have aux masks
            if pixel_embed.ndim == 3:
                # batch size was omitted
                mask_preds = torch.einsum(
                    "lbqc,chw->lbqhw", self.mask_embed(obj_queries), pixel_embed
                )
            else:
                mask_preds = torch.einsum(
                    "lbqc,bchw->lbqhw", self.mask_embed(obj_queries), pixel_embed
                )

        return mask_preds


class SegmentationHead(nn.Module):
    def __init__(
        self,
        hidden_dim,
        upsampling_stages,
        use_encoder_inputs=False,
        aux_masks=False,
        no_dec=False,
        pixel_decoder=None,
        act_ckpt=False,
        shared_conv=False,
        compile_mode_pixel_decoder=None,
    ):
        super().__init__()
        self.use_encoder_inputs = use_encoder_inputs
        self.aux_masks = aux_masks
        if pixel_decoder is not None:
            self.pixel_decoder = pixel_decoder
        else:
            self.pixel_decoder = PixelDecoder(
                hidden_dim,
                upsampling_stages,
                shared_conv=shared_conv,
                compile_mode=compile_mode_pixel_decoder,
            )
        self.no_dec = no_dec
        ## 新添代码
        # 旧的 mask 预测路径先保留注释，当前 counting 版本只保留 pixel decoder 输出，
        # 在 pixel_embed 之后不再继续进入 mask 相关的数据流。
        #
        # if no_dec:
        #     self.mask_predictor = nn.Conv2d(
        #         hidden_dim, 1, kernel_size=3, stride=1, padding=1
        #     )
        # else:
        #     self.mask_predictor = MaskPredictor(hidden_dim, mask_dim=hidden_dim)
        self.mask_predictor = None
        ## 新添代码

        self.act_ckpt = act_ckpt

        # used to update the output dictionary
        ## 新添代码
        # 不再向外暴露 query 级 mask 输出，因此这里不再登记 instance key。
        self.instance_keys = []
        ## 新添代码

    @property
    def device(self):
        self._device = getattr(self, "_device", None) or next(self.parameters()).device
        return self._device

    def to(self, *args, **kwargs):
        # clear cached _device in case the model is moved to a different device
        self._device = None
        return super().to(*args, **kwargs)

    def _embed_pixels(
        self,
        backbone_feats: List[torch.Tensor],
        image_ids,
        encoder_hidden_states,
        image_size: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        feature_device = backbone_feats[0].device  # features could be on CPU
        model_device = self.device
        image_ids_ = image_ids.to(feature_device)
        if self.use_encoder_inputs:
            if backbone_feats[0].shape[0] > 1:
                # For bs > 1, we construct the per query backbone features
                backbone_visual_feats = []
                for feat in backbone_feats:
                    # Copy the img features per query (pixel decoder won't share img feats)
                    backbone_visual_feats.append(feat[image_ids_, ...].to(model_device))
            else:
                # Bs=1, we rely on broadcasting for query-based processing
                backbone_visual_feats = [bb_feat.clone() for bb_feat in backbone_feats]
            # Extract visual embeddings
            encoder_hidden_states = encoder_hidden_states.permute(1, 2, 0)
            spatial_dim = math.prod(backbone_feats[-1].shape[-2:])
            encoder_visual_embed = encoder_hidden_states[..., :spatial_dim].reshape(
                -1, *backbone_feats[-1].shape[1:]
            )

            backbone_visual_feats[-1] = encoder_visual_embed
            if self.act_ckpt:
                if image_size is None:
                    image_size = backbone_visual_feats[0].new_tensor((0, 0))
                pixel_embed = checkpoint.checkpoint(
                    self.pixel_decoder,
                    backbone_visual_feats,
                    image_size,
                    use_reentrant=False,
                )
            else:
                pixel_embed = self.pixel_decoder(
                    backbone_visual_feats, image_size=image_size
                )
        else:
            backbone_feats = [x.to(model_device) for x in backbone_feats]
            pixel_embed = self.pixel_decoder(backbone_feats, image_size=image_size)
            if pixel_embed.shape[0] == 1:
                # For batch_size=1 training, we can avoid the indexing to save memory
                pixel_embed = pixel_embed.squeeze(0)
            else:
                pixel_embed = pixel_embed[image_ids, ...]
        return pixel_embed

    def forward(
        self,
        backbone_feats: List[torch.Tensor],
        obj_queries: torch.Tensor,
        image_ids,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        image_size: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        if self.use_encoder_inputs:
            assert encoder_hidden_states is not None

        pixel_embed = self._embed_pixels(
            backbone_feats=backbone_feats,
            image_ids=image_ids,
            encoder_hidden_states=encoder_hidden_states,
            image_size=image_size,
        )
        ## 新添代码
        # 旧的 mask 输出路径先保留注释，方便之后人工核对删除范围。
        #
        # if self.no_dec:
        #     mask_pred = self.mask_predictor(pixel_embed)
        # elif self.aux_masks:
        #     mask_pred = self.mask_predictor(obj_queries, pixel_embed)
        # else:
        #     mask_pred = self.mask_predictor(obj_queries[-1], pixel_embed)
        #
        # return {"pred_masks": mask_pred}
        return {"pixel_embed": pixel_embed}
        ## 新添代码


class PixelDecoder(nn.Module):
    def __init__(
        self,
        hidden_dim,
        num_upsampling_stages,
        interpolation_mode="nearest",
        shared_conv=False,
        compile_mode=None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_upsampling_stages = num_upsampling_stages
        self.interpolation_mode = interpolation_mode
        conv_layers = []
        norms = []
        num_convs = 1 if shared_conv else num_upsampling_stages
        for _ in range(num_convs):
            conv_layers.append(nn.Conv2d(self.hidden_dim, self.hidden_dim, 3, 1, 1))
            norms.append(nn.GroupNorm(8, self.hidden_dim))

        self.conv_layers = nn.ModuleList(conv_layers)
        self.norms = nn.ModuleList(norms)
        self.shared_conv = shared_conv
        self.out_dim = self.conv_layers[-1].out_channels
        if compile_mode is not None:
            self.forward = torch.compile(
                self.forward, mode=compile_mode, dynamic=True, fullgraph=True
            )
            # Needed to make checkpointing happy. But we don't know if the module is checkpointed, so we disable it by default.
            torch._dynamo.config.optimize_ddp = False

    def forward(
        self, backbone_feats: List[torch.Tensor], image_size: Optional[torch.Tensor] = None
    ):
        # Assumes backbone features are already projected (C == hidden dim)
        prev_fpn = backbone_feats[-1]
        fpn_feats = backbone_feats[:-1]

        if image_size is None or int(image_size[0].item()) <= 0:
            for layer_idx, bb_feat in enumerate(fpn_feats[::-1]):
                curr_fpn = bb_feat
                prev_fpn = curr_fpn + F.interpolate(
                    prev_fpn, size=curr_fpn.shape[-2:], mode=self.interpolation_mode
                )
                if self.shared_conv:
                    # only one conv layer
                    layer_idx = 0
                prev_fpn = self.conv_layers[layer_idx](prev_fpn)
                prev_fpn = F.relu(self.norms[layer_idx](prev_fpn))
            return prev_fpn

        ## 新添代码
        # 步骤一：当前 image/counting 主线实际送入 PixelDecoder 的层级是：
        #         `x1 / x2 / es`，其中 `es` 已经替换了原最低分辨率特征。
        # 步骤二：因此这里保留原始 `es -> x2` 的 progressive 融合，再把 `x1` 下采样回 `x2` 分辨率融合。
        # 步骤三：当前实验版本不再继续把该特征插值到 1/8；
        #         直接保留融合后的 `1/7` 特征图，交给 stride-7 的 P2P 分支。
        assert len(fpn_feats) >= 2, "Counting pixel decoder expects x1/x2 plus encoder feature."

        x1 = fpn_feats[0]
        lower_feats = fpn_feats[1:]
        for layer_idx, bb_feat in enumerate(lower_feats[::-1]):
            curr_fpn = bb_feat
            prev_fpn = curr_fpn + F.interpolate(
                prev_fpn, size=curr_fpn.shape[-2:], mode=self.interpolation_mode
            )
            if self.shared_conv:
                layer_idx = 0
            prev_fpn = self.conv_layers[layer_idx](prev_fpn)
            prev_fpn = F.relu(self.norms[layer_idx](prev_fpn))

        top_layer_idx = 0 if self.shared_conv else len(lower_feats)
        x1_down = F.interpolate(
            x1,
            size=prev_fpn.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        prev_fpn = prev_fpn + x1_down
        prev_fpn = self.conv_layers[top_layer_idx](prev_fpn)
        prev_fpn = F.relu(self.norms[top_layer_idx](prev_fpn))

        return prev_fpn
        ## 新添代码


class UniversalSegmentationHead(SegmentationHead):
    """This module handles semantic+instance segmentation"""

    def __init__(
        self,
        hidden_dim,
        upsampling_stages,
        pixel_decoder,
        aux_masks=False,
        no_dec=False,
        act_ckpt=False,
        presence_head: bool = False,
        dot_product_scorer=None,
        cross_attend_prompt=None,
    ):
        super().__init__(
            hidden_dim=hidden_dim,
            upsampling_stages=upsampling_stages,
            use_encoder_inputs=True,
            aux_masks=aux_masks,
            no_dec=no_dec,
            pixel_decoder=pixel_decoder,
            act_ckpt=act_ckpt,
        )
        self.d_model = hidden_dim

        if dot_product_scorer is not None:
            assert presence_head, "Specifying a dot product scorer without a presence head is likely a mistake"

        self.presence_head = None
        if presence_head:
            self.presence_head = (
                dot_product_scorer
                if dot_product_scorer is not None
                else LinearPresenceHead(self.d_model)
            )

        self.cross_attend_prompt = cross_attend_prompt
        if self.cross_attend_prompt is not None:
            self.cross_attn_norm = nn.LayerNorm(self.d_model)

        ## 新添代码
        # 旧的两个 1x1 conv 先保留注释，当前版本在 pixel_embed 之后直接截断，
        # 不再继续构造 semantic_seg / instance_embeds。
        #
        # self.semantic_seg_head = nn.Conv2d(
        #     self.pixel_decoder.out_dim, 1, kernel_size=1
        # )
        # self.instance_seg_head = nn.Conv2d(
        #     self.pixel_decoder.out_dim, self.d_model, kernel_size=1
        # )
        self.semantic_seg_head = None
        self.instance_seg_head = None

        self.density = DensityRegressor(256)
        self.den_feat_enhancer = AdaptivelyScaleFeatureEnhancer(channels=256)
        ## 新添代码

    def forward(
        self,
        backbone_feats: List[torch.Tensor],
        obj_queries: torch.Tensor,
        image_ids,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        prompt: Optional[torch.Tensor] = None,
        prompt_mask: Optional[torch.Tensor] = None,
        image_size: Optional[torch.Tensor] = None,
        out = None,
        **kwargs,
    ) -> Dict[str, Optional[torch.Tensor]]:
        assert encoder_hidden_states is not None
        bs = encoder_hidden_states.shape[1]

        if self.cross_attend_prompt is not None:
            tgt2 = self.cross_attn_norm(encoder_hidden_states)
            tgt2 = self.cross_attend_prompt(
                query=tgt2,
                key=prompt,
                value=prompt,
                key_padding_mask=prompt_mask,
            )[0]
            encoder_hidden_states = tgt2 + encoder_hidden_states

        presence_logit = None
        if self.presence_head is not None:
            pooled_enc = encoder_hidden_states.mean(0)
            presence_logit = (
                self.presence_head(
                    pooled_enc.view(1, bs, 1, self.d_model),
                    prompt=prompt,
                    prompt_mask=prompt_mask,
                )
                .squeeze(0)
                .squeeze(1)
            )

        #### get density features
        # 多帧时 backbone_feats 含整段 clip 的 B*N 帧，而 encoder 只有当前 stage 的 B 帧；
        # 先按 image_ids 选出当前 stage 的帧，使 density 的 vis_feats 与 vl_sim_feats 批量一致。
        device = backbone_feats[0].device
        image_ids_sel = image_ids.to(device)
        backbone_feats_sel = [feat[image_ids_sel] for feat in backbone_feats]
        local_image_ids = torch.arange(
            len(image_ids_sel), device=device, dtype=image_ids_sel.dtype
        )

        vis_feat_sizes = [x.shape[-2:] for x in backbone_feats_sel]
        img_feats = [x.flatten(2).permute(2, 0, 1) for x in backbone_feats_sel]
        vis_feats = self._get_multi_scale_features(img_feats, vis_feat_sizes)
        vl_sim_feats = self._get_multi_scale_features(out["encoder_hidden_states"], out["prev_encoder_out"]["spatial_shapes"])
        density, den_feats = self.density(vl_sim_feats, vis_feats)

        ### feature enhancer
        den_feats = self.den_feat_enhancer(den_feats)

        ####

        pixel_embed = self._embed_pixels(
            # backbone_feats=backbone_feats,
            backbone_feats=den_feats,
            image_ids=local_image_ids,
            encoder_hidden_states=encoder_hidden_states,
            image_size=image_size,
        )

        return {
            "pixel_embed": pixel_embed,
            "presence_logit": presence_logit,
            "density": density,
        }
        ## 新添代码


    def _get_multi_scale_features(self, feats, feat_sizes):
        """Restore sequence-first features to a list of (B, C, H, W) maps.

        Accept either per-level (H*W, B, C) tensors from the backbone or
        concatenated (sum(H*W), B, C) encoder output. Preserve level order.
        """
        sizes = list(feat_sizes)

        if not sizes or any(len(size) != 2 or min(size) <= 0 for size in sizes):
            raise ValueError("feat_sizes must contain positive (H, W) pairs")
        lengths = [h * w for h, w in sizes]
        if isinstance(feats, torch.Tensor):
            if feats.ndim != 3 or feats.shape[0] != sum(lengths):
                raise ValueError("Expected concatenated features of shape (sum(H*W), B, C)")
            feats = feats.split(lengths, dim=0)
        elif not isinstance(feats, (list, tuple)):
            raise TypeError("feats must be a tensor or a list/tuple of tensors")
        if len(feats) != len(sizes):
            raise ValueError("Number of feature levels must match feat_sizes")

        maps = []
        for feat, (height, width) in zip(feats, sizes):
            if feat.ndim != 3 or feat.shape[0] != height * width:
                raise ValueError("Each feature level must have shape (H*W, B, C)")
            maps.append(
                feat.permute(1, 2, 0)
                .reshape(feat.shape[1], feat.shape[2], height, width)
                .contiguous()
            )
        return maps
