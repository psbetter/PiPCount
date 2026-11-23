#!/usr/bin/env python3
"""Offline point localization evaluation (original-image pixel coordinates).

Requires numpy and scipy. Matches predictions.image_id to annotations.idx.
Uses Hungarian minimum-distance assignment, then strict distance < radius,
matching the supplied reference implementation. Reports micro P/R/F1.
Repeated prediction IDs are retained; ambiguous annotation matches fail.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def points_array(points):
    values = [[p['x'], p['y']] if isinstance(p, dict) else p for p in points]
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 2))
    if arr.ndim != 2 or arr.shape[1] != 2 or not np.isfinite(arr).all():
        raise ValueError('Points must be finite [x,y] pairs or {x,y} objects.')
    return arr


def metrics(tp, fp, fn, samples):
    return dict(num_samples=samples, tp=int(tp), fp=int(fp), fn=int(fn),
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn) if tp + fn else 0.0,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)


def evaluate(predictions, annotations, radius_px):
    if not math.isfinite(radius_px) or radius_px <= 0:
        raise ValueError('radius_px must be finite and positive')
    if isinstance(predictions, dict):
        predictions = predictions.get('predictions', predictions.get('records'))
    if not isinstance(predictions, list):
        raise ValueError('Expected a list or predictions/records wrapper.')
    index = defaultdict(list)
    records = annotations.values() if isinstance(annotations, dict) else annotations
    for record in records:
        classes = record['annotation']
        selected = record.get('class_name')
        if selected is not None:
            classes = {selected: classes[selected]}
        for name, annotation in classes.items():
            index[int(record['idx'])].append((name, record.get('modality', 'unknown'), annotation['point']))
    totals = [0, 0, 0, 0]
    details = []
    for pred in predictions:
        image_id = int(pred['image_id'])
        candidates = index[image_id]
        name = pred.get('class_name', pred.get('category_name'))
        if name is not None:
            candidates = [c for c in candidates if c[0] == name]
        # Identical duplicate annotation entries do not create ambiguity.
        unique = {json.dumps(c, sort_keys=True): c for c in candidates}
        if len(unique) != 1:
            raise ValueError(f'image_id={image_id}: {len(unique)} candidate GTs; '
                             'provide class_name/category_name in predictions and matching annotations. '
                             'GT count or record order cannot safely identify a category.')
        name, domain, raw_gt = next(iter(unique.values()))
        gt = points_array(raw_gt)
        raw_pred = pred.get('points', pred.get('pred_points'))
        if raw_pred is None:
            raise ValueError(f'image_id={image_id}: missing prediction points; counts alone are insufficient.')
        pts = points_array(raw_pred)
        if 'gt_count' in pred and pred['gt_count'] != len(gt):
            raise ValueError(f'image_id={image_id}: gt_count disagrees with annotation points')
        if 'pred_count' in pred and pred['pred_count'] != len(pts):
            raise ValueError(f'image_id={image_id}: pred_count disagrees with saved points')
        tp = 0
        if len(pts) and len(gt):
            distances = cdist(pts, gt)
            rows, cols = linear_sum_assignment(distances)
            tp = int((distances[rows, cols] < radius_px).sum())
        fp, fn = len(pts) - tp, len(gt) - tp
        domain = str(domain or 'unknown')
        for i, value in enumerate((tp, fp, fn, 1)):
            totals[i] += value
        details.append(dict(image_id=image_id, class_name=name, domain=domain,
                            **metrics(tp, fp, fn, 1)))
    overall = totals
    return dict(radius_px=radius_px, matching='hungarian_distance_then_strict_radius',
                coordinate_space='original_image_pixels', averaging='micro',
                scope='supplied prediction records only; repeated IDs retained',
                **metrics(*overall),
                records=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--annotations', required=True, type=Path)
    parser.add_argument('--radius-px', required=True, type=float,
                        help='Strict matching radius in original-image pixels')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    with args.predictions.open(encoding='utf-8') as f:
        predictions = json.load(f)
    with args.annotations.open(encoding='utf-8') as f:
        annotations = json.load(f)
    result = evaluate(predictions, annotations, args.radius_px)
    print(f'Samples: {result["num_samples"]} | Radius: {args.radius_px:g} px')
    print(f'TP: {result["tp"]} | FP: {result["fp"]} | FN: {result["fn"]}')
    print(f'Precision: {result["precision"]:.6f} | Recall: {result["recall"]:.6f} | F1: {result["f1"]:.6f}')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
