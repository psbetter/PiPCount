#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用 FSC-147-D.json 的文本描述(text_description)替换类别名，作为训练时加载的文本提示，
生成与 test_split_expanded_by_class.json 相同格式的文件，便于直接替换。

输入（两个官方标注文件 + 一个参考文件）:
  - annotation_FSC147_384.json              点标注（points，384 空间）
  - FSC-147-D.json                          文本描述 text_description + 划分 data_split
  - test_split_expanded_by_class.json       参考文件（由 ImageClasses_FSC147.txt 生成，
                                            用于严格保证样本名、样本量、idx、顺序一致）

输出:
  - test_split_expanded_by_class_fsc147d.json
    （与参考文件 schema 完全一致，仅 classes / selected_classes / annotation 的 key
      由类别名替换为 FSC-147-D 的 text_description）

一致性保证:
  1. 样本名：以参考文件的 image_path 为唯一基准，逐条生成（顺序、idx 均一致）；
  2. 样本量：严格等于参考文件条数（FSC147 test = 1190）；
  3. 断言检查：参考样本名集合 == FSC-147-D 中 data_split=='test' 的集合；
  4. 每个样本必须同时存在于 annotation 与 FSC-147-D，缺失则报错退出；
  5. point 直接取 annotation_FSC147_384.json 的 points，并与参考文件的 point 校验一致。
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann-json", default="annotation_FSC147_384.json",
                    help="annotation_FSC147_384.json 路径")
    ap.add_argument("--d-json", default="FSC-147-D.json",
                    help="FSC-147-D.json 路径")
    ap.add_argument("--ref-json", default="test_split_expanded_by_class.json",
                    help="参考 test_split_expanded_by_class.json 路径")
    ap.add_argument("--out", default="test_split_expanded_by_class_fsc147d.json",
                    help="输出 JSON 路径")
    args = ap.parse_args()

    ann = json.load(open(args.ann_json, "r", encoding="utf-8"))
    fscd = json.load(open(args.d_json, "r", encoding="utf-8"))
    ref = json.load(open(args.ref_json, "r", encoding="utf-8"))

    # ---------- 以参考文件为唯一基准，抽取 (idx, 图片名, 原始条目) ----------
    ref_items = []          # (idx, image_name, ref_entry)
    for key, entry in ref.items():
        image_name = os.path.basename(entry["image_path"])
        ref_items.append((entry["idx"], image_name, entry))

    ref_names = {name for _, name, _ in ref_items}
    fscd_test_names = {k for k, v in fscd.items() if v.get("data_split") == "test"}

    # ---------- 一致性检查（失败直接报错） ----------
    print(f"参考 test 样本数        : {len(ref_items)}")
    print(f"FSC-147-D test 样本数   : {len(fscd_test_names)}")

    assert ref_names == fscd_test_names, (
        "样本名不一致！参考文件与 FSC-147-D 的 test 划分存在差异：\n"
        f"  仅参考有 {sorted(ref_names - fscd_test_names)[:10]}\n"
        f"  仅FSC-147-D有 {sorted(fscd_test_names - ref_names)[:10]}"
    )

    missing_ann = ref_names - set(ann.keys())
    assert not missing_ann, f"以下样本缺失于 annotation_FSC147_384.json: {sorted(missing_ann)[:10]}"
    missing_d = ref_names - set(fscd.keys())
    assert not missing_d, f"以下样本缺失于 FSC-147-D.json: {sorted(missing_d)[:10]}"

    # ---------- 逐条生成（point 取自 annotation，文本取自 FSC-147-D） ----------
    out = {}
    point_mismatch = 0
    for idx, image_name, ref_entry in ref_items:
        text = fscd[image_name]["text_description"]
        points = ann[image_name]["points"]

        # 校验 point 与参考文件一致（仅告警，不阻断）
        ref_cls = ref_entry["classes"][0]
        if ref_entry["annotation"][ref_cls]["point"] != points:
            point_mismatch += 1

        ann_value = {"point": points}
        entry = {
            "idx": idx,
            "image_path": ref_entry["image_path"],
            "image_from": ref_entry.get("image_from", "FSC147"),
            "classes": [text],
            "annotation": {text: ann_value},
            "status": ref_entry.get("status", "original"),
            "modality": ref_entry.get("modality", "General Scene"),
            "split": ref_entry.get("split", "test"),
            "selected_classes": [text],
            "ignored_classes": [],
            "selected_annotation": {text: dict(ann_value)},
        }
        out[f"{idx}__{text}"] = entry

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)

    print(f"写出 {args.out}: {len(out)} 条 (idx {min(o['idx'] for o in out.values())}.."
          f"{max(o['idx'] for o in out.values())})")
    print(f"point 与参考文件不一致的样本数: {point_mismatch}")
    assert len(out) == len(ref_items), "样本量不一致！"
    assert {os.path.basename(o['image_path']) for o in out.values()} == ref_names, "样本名不一致！"
    print("校验通过：样本名、样本量、idx、顺序均与参考文件一致。")


if __name__ == "__main__":
    main()
