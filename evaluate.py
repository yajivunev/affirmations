#!/usr/bin/env python3
"""Score a predicted segmentation against ground truth using metrics.py."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from affms.zarr_io import read_zarr_meta_nm, resolve_array
from metrics import (
    Table,
    ari_from_table,
    contingency,
    pq_from_table,
    rand_error_from_table,
    voi_from_table,
)


def _nvi_components(table: Table) -> tuple[float, float, float]:
    """Normalized Variation of Information (sum, split, merge) divided by H(gt, pred)."""
    _, _, counts, total = table
    if total == 0:
        return 0.0, 0.0, 0.0
    joint = counts / total
    h_joint = -float((joint * np.log2(joint)).sum())
    if h_joint <= 0.0:
        return 0.0, 0.0, 0.0
    voi = voi_from_table(table, base="bits")
    nvi_split = float(np.clip(voi["voi_split"] / h_joint, 0.0, 1.0))
    nvi_merge = float(np.clip(voi["voi_merge"] / h_joint, 0.0, 1.0))
    nvi_sum = float(np.clip((voi["voi_split"] + voi["voi_merge"]) / h_joint, 0.0, 1.0))
    return nvi_sum, nvi_split, nvi_merge


def nvi_from_table(table: Table) -> float:
    """Normalized Variation of Information (VOI_split + VOI_merge) / H(gt, pred) in [0, 1]."""
    return _nvi_components(table)[0]


def foreground_iou(gt: np.ndarray, pred: np.ndarray) -> float:
    """Background-aware binary foreground IoU over all voxels (penalizes spill onto gt == 0)."""
    gt_arr = np.asarray(gt)
    pred_arr = np.asarray(pred)
    if gt_arr.shape != pred_arr.shape:
        raise ValueError(f"Shape mismatch: gt={gt_arr.shape}, pred={pred_arr.shape}")
    gt_fg = gt_arr > 0
    pred_fg = pred_arr > 0
    union = int(np.count_nonzero(gt_fg | pred_fg))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(gt_fg & pred_fg) / union)


def score_with_nvi(gt: np.ndarray, pred: np.ndarray, pq_iou: float = 0.5) -> dict:
    """Compute all metrics.py instance scores plus NVI and background-aware foreground IoU."""
    table = contingency(gt, pred, ignore_id=0)
    voi = voi_from_table(table, base="bits")
    scores = {
        "ari": ari_from_table(table),
        "arand": rand_error_from_table(table),
        "voi_total": voi["voi_sum"],
        "voi_over": voi["voi_split"],
        "voi_under": voi["voi_merge"],
    }
    scores.update(pq_from_table(table, pq_iou, background_id=0))
    scores["pq_iou"] = pq_iou
    nvi_sum, nvi_split, nvi_merge = _nvi_components(table)
    scores["nvi"] = nvi_sum
    scores["nvi_over"] = nvi_split
    scores["nvi_under"] = nvi_merge
    scores["fg_iou"] = foreground_iou(gt, pred)
    return scores


def align_seg_to_gt(gt_path: Path, seg_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read overlapping GT and segmentation arrays aligned by physical voxel centers."""
    gt_array, gt_axes, gt_voxels, gt_offsets = read_zarr_meta_nm(gt_path)
    seg_array, seg_axes, seg_voxels, seg_offsets = read_zarr_meta_nm(seg_path)
    if gt_array.ndim != seg_array.ndim or gt_array.ndim not in (2, 3):
        raise ValueError(f"Expected matching 2D or 3D arrays, got gt={gt_array.shape}, seg={seg_array.shape}")
    if set(gt_axes) != set(seg_axes):
        raise ValueError(f"Incompatible spatial axes: gt={gt_axes}, seg={seg_axes}")

    ndim = gt_array.ndim
    axis_order = [seg_axes.index(axis) for axis in gt_axes]
    aligned_seg_voxels = [seg_voxels[idx] for idx in axis_order]
    aligned_seg_offsets = [seg_offsets[idx] for idx in axis_order]
    aligned_seg_shape = [seg_array.shape[idx] for idx in axis_order]

    gt_slices = []
    seg_indices = []
    for gt_size, gt_voxel, gt_offset, seg_size, seg_voxel, seg_offset in zip(
        gt_array.shape, gt_voxels, gt_offsets, aligned_seg_shape, aligned_seg_voxels, aligned_seg_offsets
    ):
        centers_nm = gt_offset + (np.arange(gt_size, dtype=np.float64) + 0.5) * gt_voxel
        indices = np.floor((centers_nm - seg_offset) / seg_voxel).astype(np.int64)
        valid = (indices >= 0) & (indices < seg_size)
        if not valid.any():
            raise ValueError(f"No physical overlap between {gt_path} and {seg_path}")
        first_valid = int(np.flatnonzero(valid)[0])
        last_valid = int(np.flatnonzero(valid)[-1]) + 1
        gt_slices.append(slice(first_valid, last_valid))
        seg_indices.append(indices[first_valid:last_valid])

    gt = np.asarray(gt_array[tuple(gt_slices)])
    if gt.shape != gt_array.shape:
        print(f"Warning: evaluating overlapping sub-box {gt.shape} of GT {gt_array.shape}")

    inverse_order = [axis_order.index(idx) for idx in range(ndim)]
    seg_slices = tuple(
        slice(int(seg_indices[inverse_order[idx]].min()), int(seg_indices[inverse_order[idx]].max()) + 1)
        for idx in range(ndim)
    )
    seg_crop = np.asarray(seg_array[seg_slices])
    if axis_order != list(range(ndim)):
        seg_crop = np.transpose(seg_crop, axis_order)
    local_indices = [indices - int(indices.min()) for indices in seg_indices]
    seg = seg_crop[np.ix_(*local_indices)]
    return gt, seg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gt", type=Path, help="Ground-truth labels Zarr path")
    parser.add_argument("seg", type=Path, help="Predicted segmentation Zarr path")
    args = parser.parse_args()

    gt_path = resolve_array(args.gt.resolve())
    seg_path = resolve_array(args.seg.resolve())
    gt, seg = align_seg_to_gt(gt_path, seg_path)
    scores = score_with_nvi(gt, seg)

    print(f"GT:   {gt_path} {gt.shape}")
    print(f"Seg:  {seg_path}")
    print(f"ARI:       {scores['ari']:.4f}")
    print(f"ARAND:     {scores['arand']:.4f}")
    print(
        f"VOI:       {scores['voi_total']:.4f} "
        f"(split={scores['voi_over']:.4f}, merge={scores['voi_under']:.4f})"
    )
    print(
        f"NVI:       {scores['nvi']:.4f} "
        f"(split={scores['nvi_over']:.4f}, merge={scores['nvi_under']:.4f})"
    )
    print(
        f"PQ@{scores['pq_iou']:g}:    {scores['pq']:.4f} "
        f"(SQ={scores['sq']:.4f}, RQ={scores['rq']:.4f}, "
        f"TP={scores['pq_tp']}, FP={scores['pq_fp']}, FN={scores['pq_fn']})"
    )
    print(f"FG IoU:    {scores['fg_iou']:.4f}")
    print(f"Objects:   gt={scores['gt_objects']}, pred={scores['pred_objects']}")


if __name__ == "__main__":
    main()
