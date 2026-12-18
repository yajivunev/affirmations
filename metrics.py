"""
Voxel-level instance metrics from ONE sparse contingency table: ARI, adapted Rand error, VOI, panoptic quality.
"""
from __future__ import annotations
import math
import numpy as np

DENSE_TABLE_LIMIT = 1 << 27
Table = tuple[np.ndarray, np.ndarray, np.ndarray, int]  # (gt_ids, pred_ids, counts, total)

def _factorize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low = int(values.min())
    span = int(values.max()) - low + 1
    if 0 < span <= max(4 * values.size, 1 << 22) and span < (1 << 31):
        shifted = (values - low).astype(np.int64, copy=False)
        occupied = np.bincount(shifted, minlength=span)
        present = np.flatnonzero(occupied)
        table = np.zeros(span, dtype=np.int32)
        table[present] = np.arange(present.size, dtype=np.int32)
        return present.astype(np.int64) + low, table[shifted]
    distinct, codes = np.unique(values, return_inverse=True)
    return distinct, codes.astype(np.int32, copy=False)

def contingency(truth: np.ndarray, prediction: np.ndarray, ignore_id: int | None = None) -> Table:
    truth = np.asarray(truth).ravel()
    prediction = np.asarray(prediction).ravel()
    if truth.shape != prediction.shape:
        raise ValueError(f"truth has {truth.size} voxels and the prediction {prediction.size}; they must cover the same region")
    if ignore_id is not None:
        keep = truth != ignore_id
        truth, prediction = truth[keep], prediction[keep]
    if truth.size == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty, 0
    true_ids, true_codes = _factorize(truth)
    pred_ids, pred_codes = _factorize(prediction.astype(np.int64, copy=False) if prediction.dtype == np.uint64 else prediction)
    key = true_codes.astype(np.int64) * pred_ids.size + pred_codes
    table_size = true_ids.size * pred_ids.size
    if table_size <= DENSE_TABLE_LIMIT:
        counts = np.bincount(key, minlength=table_size)
        occupied = np.flatnonzero(counts)
        return true_ids[occupied // pred_ids.size], pred_ids[occupied % pred_ids.size], counts[occupied], int(truth.size)
    keys, counts = np.unique(key, return_counts=True)
    return true_ids[keys // pred_ids.size], pred_ids[keys % pred_ids.size], counts, int(truth.size)

def _group_sums(ids: np.ndarray, counts: np.ndarray) -> np.ndarray:
    if ids.size == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(ids, kind="stable")
    ids, counts = ids[order], counts[order]
    boundaries = np.flatnonzero(np.diff(ids)) + 1
    return np.add.reduceat(counts, np.concatenate([[0], boundaries]))

def voi_from_table(table: Table, base: str = "bits") -> dict[str, float]:
    ids_t, ids_p, counts, total = table
    if total == 0:
        return {"voi_split": 0.0, "voi_merge": 0.0, "voi_sum": 0.0}
    log = np.log2 if base == "bits" else np.log
    joint = counts / total
    p_true = _group_sums(ids_t, counts) / total
    p_pred = _group_sums(ids_p, counts) / total
    h_joint = -float((joint * log(joint)).sum())
    h_true = -float((p_true * log(p_true)).sum())
    h_pred = -float((p_pred * log(p_pred)).sum())
    mutual = h_true + h_pred - h_joint
    split = max(0.0, h_pred - mutual)
    merge = max(0.0, h_true - mutual)
    return {"voi_split": split, "voi_merge": merge, "voi_sum": split + merge}

def rand_error_from_table(table: Table) -> float:
    ids_t, ids_p, counts, _ = table
    if counts.size == 0:
        return 1.0
    sum_joint = float((counts.astype(np.float64) ** 2).sum())
    squared_pred = float((_group_sums(ids_p, counts).astype(np.float64) ** 2).sum())
    squared_true = float((_group_sums(ids_t, counts).astype(np.float64) ** 2).sum())
    if squared_pred == 0.0 or squared_true == 0.0:
        return 1.0
    precision, recall = sum_joint / squared_pred, sum_joint / squared_true
    return 1.0 - 2.0 * precision * recall / (precision + recall) if precision + recall else 1.0

def ari_from_table(table: Table) -> float:
    ids_t, ids_p, counts, total = table
    if total == 0:
        return float("nan")
    comb = lambda x: x * (x - 1.0) / 2.0
    sum_ij = comb(counts.astype(np.float64)).sum()
    sum_a = comb(_group_sums(ids_t, counts).astype(np.float64)).sum()
    sum_b = comb(_group_sums(ids_p, counts).astype(np.float64)).sum()
    expected = sum_a * sum_b / comb(float(total))
    max_index = 0.5 * (sum_a + sum_b)
    if max_index == expected:
        return 1.0
    return float((sum_ij - expected) / (max_index - expected))

def pq_from_table(table: Table, iou_threshold: float = 0.5, background_id: int | None = 0) -> dict[str, float]:
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}")
    ids_t, ids_p, counts, _ = table
    size_t = dict(zip(np.unique(ids_t).tolist(), _group_sums(ids_t, counts).tolist()))
    size_p = dict(zip(np.unique(ids_p).tolist(), _group_sums(ids_p, counts).tolist()))
    real_p = {i for i in size_p if background_id is None or i != background_id}
    matched_iou, matched_t, matched_p = [], set(), set()
    for t, p, overlap in zip(ids_t.tolist(), ids_p.tolist(), counts.tolist()):
        if p not in real_p:
            continue
        iou = overlap / (size_t[t] + size_p[p] - overlap)
        if iou > iou_threshold:
            matched_iou.append(iou)
            matched_t.add(t)
            matched_p.add(p)
    tp = len(matched_iou)
    fn = len(size_t) - len(matched_t)
    fp = len(real_p) - len(matched_p)
    denominator = tp + 0.5 * fp + 0.5 * fn
    sq = float(np.mean(matched_iou)) if matched_iou else 0.0
    rq = tp / denominator if denominator else 0.0
    return {"pq": sq * rq, "sq": sq, "rq": rq, "pq_tp": tp, "pq_fp": fp, "pq_fn": fn,
            "gt_objects": len(size_t), "pred_objects": len(real_p)}

def score_segmentation(gt: np.ndarray, pred: np.ndarray, pq_iou: float = 0.5) -> dict:
    table = contingency(gt, pred, ignore_id=0)
    voi = voi_from_table(table, base="bits")
    out = {"ari": ari_from_table(table), "arand": rand_error_from_table(table),
           "voi_total": voi["voi_sum"], "voi_over": voi["voi_split"], "voi_under": voi["voi_merge"]}
    out.update(pq_from_table(table, pq_iou, background_id=0))
    out["pq_iou"] = pq_iou
    return out

def bits_to_nats(x: float) -> float:
    return x * math.log(2.0)