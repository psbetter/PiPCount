#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 FSC147 标注文件转换为 CLOC 标注格式（train/val/test 三个 JSON）。

输入（FSC147 官方标注，位于本目录）:
  - annotation_FSC147_384.json     图像尺寸 + 点标注（384 空间坐标）
  - FSC-147-D.json                 图像元信息（text_description）
  - Train_Test_Val_FSC_147.json    官方 train/val/test 划分
  - ImageClasses_FSC147.txt        官方 图片名 -> 类别 映射（用户提供）

参考（CLOC 标注，用于格式与类别命名对齐）:
  - <cloc_dir>/train/val/test_split_expanded_by_class.json

输出（与 CLOC 条目 schema 完全一致）:
  - train_split_expanded_by_class.json
  - val_split_expanded_by_class.json
  - test_split_expanded_by_class.json

规则:
  1. 划分采用 FSC147 官方 Train_Test_Val_FSC_147.json（train/val/test）。
  2. 类别命名采用 CLOC 命名约定：
     - CLOC 已收录的 5578 张 -> 直接使用 CLOC 条目中的类别名；
     - 其余图像 -> 官方 ImageClasses_FSC147.txt 的类别名，若该官方名在
       CLOC 已收录图像中存在改名映射则使用 CLOC 名，否则保留官方名
       （若官方名与 CLOC 类别体系完全一致则直接一致）。
  3. point 坐标直接拷贝 annotation_FSC147_384.json 中的 points（已是 384 空间）。
  4. 与 CLOC 一致：train/val 条目的 annotation 含空 "bbox": [] 字段，test 条目仅 "point"。
  5. idx 为跨三个文件的全局顺序编号（train 起始），保证唯一。
  6. 不在官方划分中的 11 张图像不输出。
"""
import argparse
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def load_cloc_fsc147(cloc_dir):
    """从 CLOC 三个 split 文件中提取所有 FSC147 条目: {img -> (CLOC 类别名, split)}。"""
    img2cls = {}
    for split in ("train", "val", "test"):
        path = os.path.join(cloc_dir, f"{split}_split_expanded_by_class.json")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for key, entry in data.items():
            if entry.get("image_from") != "FSC147":
                continue
            img = entry["image_path"].split("/")[-1]
            img2cls[img] = entry["classes"][0]
    return img2cls


def load_cloc_taxonomy(cloc_dir):
    """CLOC 类别体系（seen_unseen_split.json + class_group.json）。"""
    with open(os.path.join(cloc_dir, "seen_unseen_split.json"), "r", encoding="utf-8") as f:
        sus = json.load(f)
    with open(os.path.join(cloc_dir, "class_group.json"), "r", encoding="utf-8") as f:
        cg = json.load(f)
    classes = set()
    for split_key in ("train_class", "val_seen", "val_unseen", "test_seen", "test_unseen"):
        for lst in sus[split_key].values():
            classes.update(lst)
    for fam in cg.values():
        for members in fam.values():
            classes.update(members)
    return classes


def normalize_to_cloc(official_name, cloc_classes):
    """将官方类别名对齐到 CLOC 类别体系的规范写法。

    规则（仅作机械式单复数/大小写对齐，不做语义推断）:
      1. 完全一致 -> 直接使用；
      2. 大小写不敏感且单复数变体中恰好命中一个 CLOC 类别 -> 使用该规范写法；
      3. 否则保留官方名。
    """
    if official_name in cloc_classes:
        return official_name
    variants = {official_name, official_name.lower(), official_name.title()}
    if official_name.endswith("s") and len(official_name) > 1:
        variants.add(official_name[:-1])
        variants.add(official_name[:-1].title())
    else:
        variants.add(official_name + "s")
    hits = {c for c in cloc_classes if c.lower() in {v.lower() for v in variants}}
    if len(hits) == 1:
        return hits.pop()
    return official_name


def load_official_classes(txt_path):
    """官方 ImageClasses_FSC147.txt: 每行 '图片名.jpg 类别名'。"""
    img2official = {}
    with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            img = parts[0]
            cls = " ".join(parts[1:])
            img2official[img] = cls
    return img2official


def build_official_to_cloc_map(img2official, img2cloc):
    """由 CLOC 已收录图像学习 官方类别名 -> CLOC 类别名 的改名映射。"""
    official2cloc = {}
    for img, cloc_cls in img2cloc.items():
        official = img2official.get(img)
        if official is None:
            continue
        if official not in official2cloc:
            official2cloc[official] = cloc_cls
        elif official2cloc[official] != cloc_cls:
            # 同一官方名映射到多个 CLOC 名（数据异常），保留首次出现并告警
            print(f"[warn] 官方类 '{official}' 映射冲突: "
                  f"{official2cloc[official]} vs {cloc_cls} (img={img})")
    return official2cloc


def numeric_key(img_name):
    m = re.match(r"(\d+)", img_name)
    return int(m.group(1)) if m else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloc-dir", default=os.path.join(os.path.dirname(HERE), "cloc"),
                    help="CLOC 标注目录（含三个 split JSON）")
    ap.add_argument("--classes-txt", default=os.path.join(HERE, "ImageClasses_FSC147.txt"),
                    help="官方 ImageClasses_FSC147.txt 路径")
    ap.add_argument("--out-dir", default=HERE, help="输出目录")
    args = ap.parse_args()

    # ---------- 读取输入 ----------
    with open(os.path.join(HERE, "annotation_FSC147_384.json"), "r", encoding="utf-8") as f:
        annotations = json.load(f)
    with open(os.path.join(HERE, "FSC-147-D.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(HERE, "Train_Test_Val_FSC_147.json"), "r", encoding="utf-8") as f:
        splits = json.load(f)

    img2cloc = load_cloc_fsc147(args.cloc_dir)
    cloc_classes = load_cloc_taxonomy(args.cloc_dir)
    img2official = load_official_classes(args.classes_txt)
    official2cloc = build_official_to_cloc_map(img2official, img2cloc)

    print(f"FSC147 标注图像: {len(annotations)}")
    print(f"CLOC 已收录 FSC147 图像: {len(img2cloc)}")
    print(f"官方映射图像: {len(img2official)}")
    print(f"官方名->CLOC 名 改名映射: {len(official2cloc)} 条")
    print(f"CLOC 类别体系: {len(cloc_classes)} 个类")

    # ---------- 决定每张图的类别（CLOC 命名约定） ----------
    img2class = {}
    unresolved = []
    for img in annotations:
        if img in img2cloc:
            img2class[img] = img2cloc[img]
            continue
        official = img2official.get(img)
        if official is None:
            unresolved.append((img, "官方映射缺失"))
            continue
        if official in official2cloc:
            img2class[img] = official2cloc[official]
        else:
            img2class[img] = normalize_to_cloc(official, cloc_classes)
    print(f"类别已确定: {len(img2class)} | 未确定: {len(unresolved)}")
    for img, why in unresolved[:20]:
        print(f"  [unresolved] {img}: {why}")

    # ---------- 按官方划分组装条目 ----------
    official_splits = {
        "train": list(splits["train"]),
        "val": list(splits["val"]),
        "test": list(splits["test"]),
    }
    # 仅保留在 annotation 中且有类别的图像
    per_split = {s: [im for im in imgs if im in img2class] for s, imgs in official_splits.items()}
    for s, imgs in per_split.items():
        print(f"官方 {s}: {len(imgs)} 张")

    # 全局顺序 idx（train -> val -> test，图内按数字名排序）
    idx = 0
    out = {"train": {}, "val": {}, "test": {}}
    for split in ("train", "val", "test"):
        for img in sorted(per_split[split], key=numeric_key):
            cls = img2class[img]
            ann = annotations[img]
            # 与 CLOC 一致：train/val 条目含空 bbox 字段，test 条目仅 point
            if split == "test":
                ann_value = {"point": ann["points"]}
            else:
                ann_value = {"point": ann["points"], "bbox": []}
            entry = {
                "idx": idx,
                "image_path": f"images_384_VarV2/{img}",
                "image_from": "FSC147",
                "classes": [cls],
                "annotation": {cls: dict(ann_value)},
                "status": "original",
                "modality": "General Scene",
                "split": split,
                "selected_classes": [cls],
                "ignored_classes": [],
                "selected_annotation": {cls: dict(ann_value)},
            }
            out[split][f"{idx}__{cls}"] = entry
            idx += 1

    # ---------- 写出 ----------
    for split in ("train", "val", "test"):
        path = os.path.join(args.out_dir, f"{split}_split_expanded_by_class.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out[split], f, ensure_ascii=False)
        print(f"写出 {path}: {len(out[split])} 条")


if __name__ == "__main__":
    main()
