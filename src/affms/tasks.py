"""Thin Volara 2.x / Daisy 2.x task runner and RAG LUT size filter."""
from __future__ import annotations

import numpy as np
from funlib.geometry import Roi
from volara.lut import LUT


def run_task(task, multiprocessing: bool = True) -> None:
    """Drop stale block-done markers, run a Volara task, and raise on any failed, orphaned, or abandoned task."""
    task.drop()
    states = task.run_blockwise(multiprocessing=multiprocessing)
    failed = {
        task_id: (state.failed_count, state.orphaned_count, getattr(state, "abandoned", False))
        for task_id, state in states.items()
        if state.failed_count or state.orphaned_count or getattr(state, "abandoned", False)
    }
    if failed:
        raise RuntimeError(f"Blockwise task failed: {failed}")


def filter_lut_by_size(db, lut: LUT, roi: Roi | None, min_size: int) -> None:
    """Zero out stitched segments whose total voxel size across fragments is below min_size."""
    if min_size <= 0:
        return
    provider = db.open("r")
    if hasattr(provider, "read_arrays"):
        nodes, _ = provider.read_arrays(roi, node_attrs=["size"], edge_attrs=[])
        node_ids = nodes["id"].tolist()
        node_sizes = nodes["size"].tolist()
    else:
        graph = provider.read_graph(roi, node_attrs=["size"], edge_attrs=[])
        node_ids = [int(node) for node in graph.nodes]
        node_sizes = [int(graph.nodes[node].get("size", 0)) for node in graph.nodes]

    lut_array = lut.load()
    frag_to_seg = (
        {int(frag): int(seg) for frag, seg in lut_array.T}
        if lut_array is not None and lut_array.size
        else {}
    )

    segment_sizes: dict[int, int] = {}
    for frag_id, size in zip(node_ids, node_sizes):
        seg_id = frag_to_seg.get(frag_id, frag_id)
        segment_sizes[seg_id] = segment_sizes.get(seg_id, 0) + int(size)

    filtered_segments = [
        0 if segment_sizes[frag_to_seg.get(frag_id, frag_id)] < min_size else frag_to_seg.get(frag_id, frag_id)
        for frag_id in node_ids
    ]
    lut.save(np.array([node_ids, filtered_segments], dtype=np.int64))
