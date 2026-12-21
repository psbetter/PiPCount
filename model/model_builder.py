"""Public PiPCount model builder."""

import torch
from sam3.model_builder import build_sam3_image_model


def build_pipcount_model(
    *,
    bpe_path=None,
    device="cuda" if torch.cuda.is_available() else "cpu",
    eval_mode=True,
    checkpoint_path=None,
    load_from_HF=True,
    ref_row=2,
    ref_line=2,
    compile=False,
    enable_encoder_cross_attn_lora=False,
    encoder_cross_attn_lora_r=8,
    encoder_cross_attn_lora_alpha=8,
    encoder_cross_attn_lora_dropout=0.0,
    task_setup="tgc",
):
    """Build PiPCount

    The underlying implementation still delegates to the SAM3 image-model
    builder so upstream `sam3.pt` checkpoint keys stay valid.
    """

    return build_sam3_image_model(
        bpe_path=bpe_path,
        device=device,
        eval_mode=eval_mode,
        checkpoint_path=checkpoint_path,
        load_from_HF=load_from_HF,
        ref_row=ref_row,
        ref_line=ref_line,
        compile=compile,
        enable_encoder_cross_attn_lora=enable_encoder_cross_attn_lora,
        encoder_cross_attn_lora_r=encoder_cross_attn_lora_r,
        encoder_cross_attn_lora_alpha=encoder_cross_attn_lora_alpha,
        encoder_cross_attn_lora_dropout=encoder_cross_attn_lora_dropout,
        task_setup=task_setup,
    )


__all__ = ["build_pipcount_model"]
