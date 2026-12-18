#!/usr/bin/env python3
"""Blockwise Volara mutex watershed (MWS) segmentation pipeline."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import zarr
from funlib.geometry import Coordinate, Roi
from volara.blockwise import AffAgglom, ExtractFrags, GraphMWS, Relabel
from volara.datasets import Affs, Labels
from volara.dbs import CSR
from volara.logging import set_log_basedir
from volara.lut import LUT

from affms.tasks import filter_lut_by_size, run_task
from affms.zarr_io import parse_voxel_roi, resolve_array, write_ome_attrs

ROOT = Path(__file__).resolve().parents[1]
IN_AFFS = ROOT / "outputs/affs.zarr/s0"
OUT_ZARR = ROOT / "outputs/seg_mws.zarr"

BIAS = [-0.4, -0.4, -0.4, -0.9, -0.9, -0.9]
WEIGHTS = [1.0, 1.0, 1.0, 0.9, 0.9, 0.9]
STRIDES = [(1, 1, 1), (1, 1, 1), (1, 1, 1), (5, 5, 5), (5, 5, 5), (5, 5, 5)]
RANDOMIZED_STRIDES = True
NOISE_EPS: float | None = 1e-4
REMOVE_DEBRIS = 64
GLOBAL_WEIGHTS = {
    "xyz_aff": (1.0, -0.4),
    "lr_aff": (1.0, -0.6),
}
MIN_SEGMENT_SIZE = 25000
BLOCK_SIZE = (128, 128, 128)
EXTRACT_CONTEXT = (12, 12, 12)
AGGLOM_CONTEXT = (10, 10, 10)
NUM_WORKERS = 24
DEFAULT_NEIGHBORHOOD = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (10, 0, 0), (0, 10, 0), (0, 0, 10)]


def _read_neighborhood(in_affs: Path) -> list[Coordinate]:
    affs_meta = zarr.open_array(in_affs, mode="r").attrs.asdict()
    return [
        Coordinate(*offset)
        for offset in (affs_meta.get("neighborhood") or affs_meta.get("offsets") or DEFAULT_NEIGHBORHOOD)
    ]


def _match_channels(values: list, channel_count: int) -> list:
    if len(values) >= channel_count:
        return list(values[:channel_count])
    return [values[idx] if idx < 3 else values[-1] for idx in range(channel_count)]


def segment(
    in_affs: Path = IN_AFFS,
    out_zarr: Path = OUT_ZARR,
    bias: list[float] | None = None,
    weights: list[float] | None = None,
    strides: list[tuple[int, int, int]] | None = None,
    randomized_strides: bool = RANDOMIZED_STRIDES,
    noise_eps: float | None = NOISE_EPS,
    remove_debris: int = REMOVE_DEBRIS,
    global_weights: dict[str, tuple[float, float]] | None = None,
    min_segment_size: int = MIN_SEGMENT_SIZE,
    block_size: tuple[int, int, int] = BLOCK_SIZE,
    extract_context: tuple[int, int, int] = EXTRACT_CONTEXT,
    agglom_context: tuple[int, int, int] = AGGLOM_CONTEXT,
    num_workers: int = NUM_WORKERS,
    roi: Roi | None = None,
    log_dir: Path | None = None,
) -> None:
    in_affs = resolve_array(in_affs)
    resolved_logs = (out_zarr.parent / "logs" / out_zarr.stem) if log_dir is None else log_dir
    resolved_logs.mkdir(parents=True, exist_ok=True)
    set_log_basedir(resolved_logs)

    if out_zarr.exists():
        shutil.rmtree(out_zarr)
    zarr.open_group(out_zarr, mode="w")

    neighborhood = _read_neighborhood(in_affs)
    channel_count = len(neighborhood)
    channel_bias = _match_channels(BIAS if bias is None else bias, channel_count)
    channel_weights = _match_channels(WEIGHTS if weights is None else weights, channel_count)
    channel_strides = [
        Coordinate(*stride) for stride in _match_channels(STRIDES if strides is None else strides, channel_count)
    ]
    scores = {"xyz_aff": neighborhood[:3], **({"lr_aff": neighborhood[3:]} if channel_count > 3 else {})}
    graph_weights = {name: (global_weights or GLOBAL_WEIGHTS)[name] for name in scores}

    affs = Affs(store=in_affs, neighborhood=neighborhood, writable=False)
    affs_array = affs.array("r")
    total_roi = affs_array.roi.intersect(roi) if roi is not None else affs_array.roi
    if total_roi.empty:
        raise ValueError(f"Requested roi {roi} does not overlap input {affs_array.roi}")

    work_dir = out_zarr.with_name(out_zarr.stem + "_work")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    cell_size = float(max(64, min(block_size) * min(affs_array.voxel_size) // 2))
    db = CSR(path=work_dir / "rag.csr", edge_attrs={name: "float" for name in graph_weights}, cell_size=cell_size)
    frags = Labels(store=work_dir / "fragments.zarr")
    segs = Labels(store=out_zarr / "s0")
    lut = LUT(path=work_dir / "lut.npz")

    tasks = [
        (
            ExtractFrags(
                db=db,
                affs_data=affs,
                frags_data=frags,
                block_size=Coordinate(*block_size),
                context=Coordinate(*extract_context),
                bias=channel_bias,
                weights=channel_weights,
                strides=channel_strides,
                randomized_strides=randomized_strides,
                noise_eps=noise_eps if (noise_eps is not None and noise_eps > 0) else None,
                remove_debris=remove_debris,
                roi=total_roi,
                num_workers=num_workers,
            ),
            num_workers > 1,
        ),
        (
            AffAgglom(
                db=db,
                affs_data=affs,
                frags_data=frags,
                block_size=Coordinate(*block_size),
                context=Coordinate(*agglom_context),
                scores=scores,
                roi=total_roi,
                num_workers=num_workers,
            ),
            num_workers > 1,
        ),
        (GraphMWS(db=db, lut=lut, weights=graph_weights, roi=total_roi, bounded_read=roi is not None), False),
    ]
    for task, use_mp in tasks:
        run_task(task, multiprocessing=use_mp)

    filter_lut_by_size(db, lut, total_roi if roi is not None else None, min_segment_size)
    run_task(
        Relabel(
            frags_data=frags,
            seg_data=segs,
            lut=lut,
            block_size=Coordinate(*block_size),
            roi=total_roi,
            num_workers=num_workers,
        ),
        multiprocessing=num_workers > 1,
    )

    write_ome_attrs(
        out_zarr,
        affs_array.voxel_size,
        total_roi.offset,
        list(affs_array.axis_names[-3:]),
        {
            "method": "volara_mws",
            "source_affs": str(in_affs),
            "bias": channel_bias,
            "weights": channel_weights,
            "strides": [list(stride) for stride in channel_strides],
            "randomized_strides": randomized_strides,
            "noise_eps": noise_eps,
            "remove_debris": remove_debris,
            "min_segment_size": min_segment_size,
            "block_size": list(block_size),
            "extract_context": list(extract_context),
            "agglom_context": list(agglom_context),
            "global_weights": {name: list(value) for name, value in graph_weights.items()},
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("in_affs", nargs="?", type=Path, default=IN_AFFS, help="Input affinities Zarr path")
    parser.add_argument("out_zarr", nargs="?", type=Path, default=OUT_ZARR, help="Output segmentation Zarr directory")
    parser.add_argument("--roi", type=str, default=None, help="Voxel box z0:z1,y0:y1,x0:x1")
    parser.add_argument("--workers", type=int, default=NUM_WORKERS, help="Daisy worker count")
    args = parser.parse_args()

    in_affs = resolve_array(args.in_affs.resolve())
    roi = (
        parse_voxel_roi(
            args.roi,
            Affs(store=in_affs, neighborhood=_read_neighborhood(in_affs), writable=False).array("r").voxel_size,
        )
        if args.roi
        else None
    )
    segment(in_affs=in_affs, out_zarr=args.out_zarr.resolve(), num_workers=args.workers, roi=roi)


if __name__ == "__main__":
    main()
