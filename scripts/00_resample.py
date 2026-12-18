#!/usr/bin/env python3
"""Blockwise CPU trilinear resampling and percentile normalization into 8 nm isotropic uint8."""
from __future__ import annotations

import argparse
from pathlib import Path

from funlib.geometry import Coordinate, Roi
from volara.datasets import Raw
from volara.logging import set_log_basedir

from affms.resample import Resample, percentile_bounds
from affms.tasks import run_task
from affms.zarr_io import parse_voxel_roi, resolve_array

ROOT = Path(__file__).resolve().parents[1]
IN_RAW = ROOT / "data/ExM_Mouse_Cortex.zarr/raw/s0"
OUT_ZARR = ROOT / "data/raw_8nm.zarr"

NATIVE_VOXEL_NM = (25, 10, 10)
TARGET_VOXEL_NM = (8, 8, 8)
BLOCK_SIZE = (128, 128, 128)
CLIP_PERCENTILES = (0.1, 99.9)
NUM_WORKERS = 8


def resample(
    in_raw: Path = IN_RAW,
    out_zarr: Path = OUT_ZARR,
    native_voxel_nm: tuple[int, int, int] = NATIVE_VOXEL_NM,
    target_voxel_nm: tuple[int, int, int] = TARGET_VOXEL_NM,
    block_size: tuple[int, int, int] = BLOCK_SIZE,
    num_workers: int = NUM_WORKERS,
    roi: Roi | None = None,
    log_dir: Path | None = None,
) -> None:
    in_raw = resolve_array(in_raw)
    resolved_logs = (out_zarr.parent / "logs" / out_zarr.stem) if log_dir is None else log_dir
    resolved_logs.mkdir(parents=True, exist_ok=True)
    set_log_basedir(resolved_logs)

    bounds = percentile_bounds(in_raw, *CLIP_PERCENTILES)
    task = Resample(
        in_data=Raw(
            store=in_raw,
            voxel_size=Coordinate(*native_voxel_nm),
            offset=Coordinate(0, 0, 0),
            writable=False,
        ),
        out_data=Raw(store=out_zarr / "raw/s0"),
        target_voxel_size=Coordinate(*target_voxel_nm),
        block_size=Coordinate(*block_size),
        clip_bounds=bounds,
        clip_percentiles=CLIP_PERCENTILES,
        roi=roi,
        num_workers=num_workers,
    )
    run_task(task, multiprocessing=num_workers > 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("in_raw", nargs="?", type=Path, default=IN_RAW, help="Input native raw Zarr path")
    parser.add_argument("out_zarr", nargs="?", type=Path, default=OUT_ZARR, help="Output 8 nm Zarr directory")
    parser.add_argument("--roi", type=str, default=None, help="Output voxel box z0:z1,y0:y1,x0:x1")
    parser.add_argument("--workers", type=int, default=NUM_WORKERS, help="Daisy worker count")
    args = parser.parse_args()

    roi = parse_voxel_roi(args.roi, Coordinate(*TARGET_VOXEL_NM)) if args.roi else None
    resample(in_raw=args.in_raw.resolve(), out_zarr=args.out_zarr.resolve(), num_workers=args.workers, roi=roi)


if __name__ == "__main__":
    main()
