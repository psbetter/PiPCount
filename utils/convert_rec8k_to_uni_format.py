#!/usr/bin/env python3
"""Convert REC8K annotations to CLOC annotation format.

CLOC format (per entry, key = "<idx>__<class>"):
    idx, image_path, image_from, classes, annotation,
    status, modality, split, selected_classes, ignored_classes, selected_annotation

For the REC8K -> CLOC conversion (referring-expression task):
    * the referring-expression text is used as the class name
    * annotation stores the expression's point coordinates from REC8K
    * idx is an image-level index, globally unique across all splits
"""
import json
import re
from collections import OrderedDict

REC8K_DIR = "./datasets/rec-8k"

with open(f"{REC8K_DIR}/annotations.json") as f:
    annotations = json.load(f)  # image -> {expression -> {class, attribute, points, type}}
with open(f"{REC8K_DIR}/splits.json") as f:
    splits = json.load(f)      # split -> [[image, expression], ...]

SRC_PAT = re.compile(r"^\d+-([a-z0-9]+)-")


def image_from(filename: str) -> str:
    """Extract the source dataset tag from REC8K filenames (e.g. fsc147 -> FSC147)."""
    m = SRC_PAT.match(filename)
    return m.group(1).upper() if m else "REC8K"


def build_entries(split_name: str, pairs, idx_of):
    entries = OrderedDict()
    for image, expression in pairs:
        info = annotations[image][expression]
        idx = idx_of[image]
        point_ann = {"point": info["points"]}
        entry = OrderedDict([
            ("idx", idx),
            ("image_path", f"rec-8k/{image}"),
            ("image_from", image_from(image)),
            ("classes", [expression]),
            ("annotation", {expression: point_ann}),
            ("status", "original"),
            ("modality", "General Scene"),
            ("split", split_name),
            ("selected_classes", [expression]),
            ("ignored_classes", []),
            ("selected_annotation", {expression: point_ann}),
        ])
        entries[f"{idx}__{expression}"] = entry
    return entries


def main():
    # Global image-level idx: unique per image, ordered by first appearance in
    # train -> val -> test (mirrors how CLOC numbers images across splits).
    idx_of = {}
    for split_name in ("train", "val", "test"):
        for image, _ in splits[split_name]:
            if image not in idx_of:
                idx_of[image] = len(idx_of)

    # Sanity: expressions must not contain the "__" key separator.
    bad = [e for e in {p[1] for sp in splits.values() for p in sp} if "__" in e]
    if bad:
        print("WARNING: expressions containing '__':", bad[:10])

    for split_name in ("train", "val", "test"):
        entries = build_entries(split_name, splits[split_name], idx_of)
        out_path = f"{REC8K_DIR}/{split_name}_split_expanded_by_class.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=1)
        n_img = len({e["idx"] for e in entries.values()})
        print(f"{split_name}: {len(entries)} entries, {n_img} images -> {out_path}")

    print("total unique images:", len(idx_of))


if __name__ == "__main__":
    main()
