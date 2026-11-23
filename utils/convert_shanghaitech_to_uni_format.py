#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 ShanghaiTech 标注文件（.mat）转换为 CLOC 标注格式（仅 test_split_expanded_by_class.json）。

输入（ShanghaiTech 官方 test_data）:
  - {part}_final/test_data/ground_truth/GT_IMG_{n}.mat
      每个 .mat 的 `image_info` 结构体包含:
        location : 2xN 矩阵（第 0 行 = x 坐标，第 1 行 = y 坐标，即人头中心点）
        number   : 人数（本脚本不使用，点坐标已足以表达标注）
  - 对应图像: {part}_final/test_data/images/IMG_{n}.jpg

输出（与 CLOC 条目 schema 完全一致，字段对齐 CLOC 中已收录的 ShanghaiTech 条目）:
  - test_split_expanded_by_class.json

规则:
  1. 类别统一为 "people's heads"（与 CLOC 已收录的 ShanghaiTech 条目一致）。
  2. image_from 为 "ShanghaiTech-partA-test" / "ShanghaiTech-partB-test"。
  3. image_path 使用 CLOC 相对路径:
       images/ShanghaiTech/{part}_final/test_data/images/IMG_{n}.jpg
  4. 与 CLOC 一致: test 条目的 annotation 仅含 "point"（不输出 bbox）。
  5. idx 为顺序编号（默认从 0 开始，可用 --start-idx 指定，保证与其它 split 唯一）。

示例:
  python convert_shanghaitech_to_cloc.py \
      --root /home/pengshun/datasets/CLOC/data/images/ShanghaiTech \
      --out test_split_expanded_by_class.json
"""
import argparse
import glob
import json
import os
import posixpath
import re

import numpy as np
import scipy.io as sio

# part 目录名 -> CLOC 的 image_from 后缀
PART_TAG = {"part_A_final": "partA", "part_B_final": "partB"}


def unwrap(a):
    """解开 scipy.loadmat 产生的 (1,1) 嵌套包装，直到拿到真实数组/标量。"""
    while isinstance(a, np.ndarray) and a.shape == (1, 1):
        a = a[0, 0]
    return a


def load_head_points(mat_path):
    """读取 ShanghaiTech .mat 标注，返回 [[x, y], ...] 点列表。"""
    mat = sio.loadmat(mat_path)
    if "image_info" not in mat:
        raise KeyError(f"{mat_path} 中缺少 image_info 字段")

    info = unwrap(mat["image_info"])  # 得到含 location / number 的结构体元素

    # 取 location 字段（兼容 scipy 不同版本解包后得到的 struct 数组 / void / 直接矩阵）
    names = getattr(getattr(info, "dtype", None), "names", None)
    if names and "location" in names:
        location = info["location"]
    elif isinstance(info, dict) and "location" in info:
        location = info["location"]
    else:
        location = info

    location = unwrap(location)
    arr = np.asarray(location, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{mat_path}: location 不是二维矩阵 (shape={arr.shape})")

    # 统一为 2xN：第 0 行 x，第 1 行 y
    if arr.shape[0] != 2 and arr.shape[1] == 2:
        arr = arr.T
    if arr.shape[0] != 2:
        raise ValueError(f"{mat_path}: location 行列数异常 (shape={arr.shape})")

    xs = arr[0].tolist()
    ys = arr[1].tolist()
    return [[float(x), float(y)] for x, y in zip(xs, ys)]


def numeric_key(path):
    m = re.search(r"(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else 0


def load_test_list(path):
    """读取 test 图片名列表（每行一个，可带 .jpg/.mat 后缀或完整路径），返回去扩展名的名字集合。"""
    names = set()
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            names.add(os.path.splitext(os.path.basename(line))[0])
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/home/pengshun/datasets/CLOC/data/images/ShanghaiTech",
                    help="ShanghaiTech 根目录（内含 part_A_final、part_B_final）")
    ap.add_argument("--parts", default="part_B_final",
                    help="逗号分隔的 part 目录名，默认 part_A_final,part_B_final")
    ap.add_argument("--out", default="part_b_test.json",
                    help="输出 JSON 路径")
    ap.add_argument("--test-list", default=None,
                    help="可选：test 划分图片名列表 txt（每行一个 IMG_{n} 或 IMG_{n}.jpg）；"
                         "缺省时处理 ground_truth 下全部图片")
    ap.add_argument("--image-prefix", default="",
                    help="image_path 的 CLOC 相对前缀")
    ap.add_argument("--class-name", default="people's heads", help="类别名")
    ap.add_argument("--modality", default="General Scene", help="modality 字段")
    ap.add_argument("--start-idx", type=int, default=0, help="idx 起始值")
    ap.add_argument("--include-bbox", action="store_true",
                    help="额外输出 bbox 字段（默认与 CLOC 一致仅输出 point）")
    args = ap.parse_args()

    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    test_names = load_test_list(args.test_list) if args.test_list else None
    out = {}
    idx = args.start_idx
    total_points = 0
    skipped = 0

    for part in parts:
        tag = PART_TAG.get(part)
        if tag is None:
            raise SystemExit(f"[error] 未知 part: {part}（应为 part_A_final / part_B_final）")

        gt_dir = os.path.join(args.root, part, "test_data", "ground_truth")
        if not os.path.isdir(gt_dir):
            raise SystemExit(f"[error] 找不到标注目录: {gt_dir}")

        mat_files = sorted(glob.glob(os.path.join(gt_dir, "GT_IMG_*.mat")), key=numeric_key)
        if not mat_files:
            raise SystemExit(f"[error] 在 {gt_dir} 未找到 GT_IMG_*.mat")

        image_from = f"ShanghaiTech-{tag}-test"
        for mat_path in mat_files:
            base = os.path.splitext(os.path.basename(mat_path))[0]  # GT_IMG_{n}
            img_name = base.replace("GT_", "", 1) + ".jpg"           # IMG_{n}.jpg
            if test_names is not None and base.replace("GT_", "", 1) not in test_names:
                skipped += 1
                continue
            points = load_head_points(mat_path)
            total_points += len(points)

            ann_value = {"point": points}
            if args.include_bbox:
                ann_value["bbox"] = [[x, y, x, y] for x, y in points]

            entry = {
                "idx": idx,
                "image_path": posixpath.join(
                    args.image_prefix, part, "test_data", "images", img_name),
                "image_from": image_from,
                "classes": [args.class_name],
                "annotation": {args.class_name: dict(ann_value)},
                "status": "original",
                "modality": args.modality,
                "split": "test",
                "selected_classes": [args.class_name],
                "ignored_classes": [],
                "selected_annotation": {args.class_name: dict(ann_value)},
            }
            out[f"{idx}__{args.class_name}"] = entry
            idx += 1

        print(f"[{part}] {len(mat_files)} 张图像 (image_from={image_from})")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)

    print(f"写出 {args.out}: {len(out)} 条 (idx {args.start_idx}..{idx - 1}), "
          f"共 {total_points} 个标注点")
    if test_names is not None:
        print(f"跳过（不在 test 列表）: {skipped} 张")


if __name__ == "__main__":
    main()
