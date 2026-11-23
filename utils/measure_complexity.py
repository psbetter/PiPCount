#!/usr/bin/env python3

import argparse
import sys

import numpy as np
import torch
import torch.nn as nn

from model.model_builder import build_pipcount_model
from sam3.model.data_misc import BatchedDatapoint, FindStage, convert_my_tensors
from sam3.model.utils.misc import copy_data_to_device


# --------------------------------------------------------------------------- #
# 构造 dummy 输入: 文本计数查询, 无 box / point 提示
# --------------------------------------------------------------------------- #
def make_dummy_input(device, size=1008, text_prompt="apple ."):
    """构造一个 batch=1、文本提示的 BatchedDatapoint。"""
    # 与 config 中 NormalizeAPI(mean=0.5, std=0.5) 保持一致
    img = torch.rand(1, 3, size, size, device=device)
    img = (img - 0.5) / 0.5

    # 与 collate_fn_api 中 text-only 查询的默认构造一致 (0 个 box / 0 个 point)
    stage = FindStage(
        img_ids=[0],
        text_ids=[0],
        input_boxes=[torch.zeros(0, 4)],
        input_boxes_mask=[torch.ones(0, dtype=torch.bool)],
        input_boxes_label=[torch.zeros(0, dtype=torch.long)],
        input_points=[torch.empty(0, 257)],
        input_points_mask=[torch.empty(0)],
        object_ids=[],
    )
    stage = convert_my_tensors(stage)

    batch = BatchedDatapoint(
        img_batch=img,
        find_text_batch=[text_prompt],
        find_inputs=[stage],
        find_targets=[None],      # 统计复杂度阶段不需要 GT
        find_metadatas=[None],
    )
    return copy_data_to_device(batch, device)


class CountWrapper(nn.Module):
    """把 BatchedDatapoint 的构造包进 forward, 便于 thop 直接 profile 张量输入。"""

    def __init__(self, model, text_prompt):
        super().__init__()
        self.model = model
        self.text_prompt = text_prompt

    def forward(self, img):
        batch = make_dummy_input(
            img.device, size=img.shape[-1], text_prompt=self.text_prompt
        )
        return self.model(batch)


# --------------------------------------------------------------------------- #
# 模型构建
# --------------------------------------------------------------------------- #
def build_model(args, device):
    # 仓库的 _setup_device_and_mode 用 `device == "cuda"` 判断,
    # 传 torch.device 对象会被判为 False, 导致模型没搬到 GPU。
    # 因此这里传字符串, 并在构建后再显式 .to(device) 兜底。
    model = build_pipcount_model(
        device="cuda" if device.type == "cuda" else "cpu",
        eval_mode=True,
        checkpoint_path=args.checkpoint,   # None => 按仓库默认自动探测本地权重
        load_from_HF=False,
        ref_row=args.ref_row,
        ref_line=args.ref_line,
        enable_encoder_cross_attn_lora=not args.no_lora,
        encoder_cross_attn_lora_r=args.lora_r,
        encoder_cross_attn_lora_alpha=args.lora_alpha,
        encoder_cross_attn_lora_dropout=args.lora_dropout,
    )
    model = model.to(device)   # 显式兜底: 确保所有参数/缓冲区都在目标设备
    return model


def main():
    parser = argparse.ArgumentParser(description="PiPCount 模型复杂度测量")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="模型权重路径; None 时按仓库默认自动探测本地权重")
    parser.add_argument("--image_size", type=int, default=1008)
    parser.add_argument("--iters", type=int, default=50, help="时延平均次数")
    parser.add_argument("--text", type=str, default="apple .", help="文本计数提示")
    parser.add_argument("--model-name", type=str, default="PiPCount",
                        help="汇总输出中的模型名")

    parser.add_argument("--ref-row", type=int, default=1)
    parser.add_argument("--ref-line", type=int, default=1)
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[Error] 需要 CUDA GPU 才能测量 Latency / Memory / FLOPs。")
        sys.exit(1)

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_model(args, device)
    model.eval()
    print("PiPCount 模型构建完成")

    # 1) Params
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[Params] total = {total/1e6:.2f} M, trainable = {trainable/1e6:.2f} M")

    # 2) GPU
    props = torch.cuda.get_device_properties(0)
    print(f"[GPU] {props.name}, VRAM = {props.total_memory/1e9:.1f} GB")

    size = args.image_size
    iters = args.iters
    batch = make_dummy_input(device, size, args.text)

    # 4) Latency (ms) —— warmup + CUDA event 计时
    with torch.no_grad():
        for _ in range(3):
            model(batch)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            model(batch)
        end.record()
        torch.cuda.synchronize()
        latency_ms = start.elapsed_time(end) / iters
    print(f"[Latency] {latency_ms:.2f} ms/forward  (输入 {size}x{size}, 平均 {iters} 次)")

    # 5) Memory (GB) —— 峰值显存
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        model(batch)
        torch.cuda.synchronize()
    mem = torch.cuda.max_memory_allocated() / 1e9
    print(f"[Memory] peak allocated = {mem:.3f} GB")

    # 3) FLOPs —— thop (hook 计数, 不依赖 cupti)
    total_flops = 0.0
    try:
        from thop import profile as thop_profile

        wrapper = CountWrapper(model, args.text)
        img = batch.img_batch  # [1, 3, H, W], 已在 cuda
        macs, params_thop = thop_profile(wrapper, (img,), verbose=False)
        total_flops = macs * 2    # thop 返回 MACs, FLOPs = 2 * MACs
        print(f"[FLOPs] {total_flops/1e9:.3f} GFLOPs (thop, forward)")
        print(f"        (thop params = {params_thop/1e6:.2f} M, 可与 Params 交叉核对)")
    except Exception as e:
        print(f"[FLOPs] thop 测量失败: {e}")
        print("        请先 pip install thop 再重试")

    print("\n===== Table 6 =====")
    print("\nLaTeX Table:")
    print(f"    {args.model_name} & {total/1e6:.2f} M & {total_flops/1e9:.3f} G & "
          f"{props.name} & {latency_ms:.2f} & {mem:.3f} \\\\")


if __name__ == "__main__":
    main()