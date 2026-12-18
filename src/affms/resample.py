"""Blockwise CPU trilinear resampling and streaming uint16 percentile bounds."""
import math
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import dask.array as da
import numpy as np
import zarr
from funlib.geometry import Coordinate, Roi
from scipy.ndimage import affine_transform
from volara.artifacts import Artifact
from volara.blockwise import BlockwiseTask
from volara.datasets import Raw
from volara.utils import PydanticCoordinate

from .zarr_io import write_ome_attrs


def percentile_bounds(array_path: Path, low_pct: float, high_pct: float) -> tuple[float, float]:
    """Compute exact uint16 intensity percentiles via streaming dask histogram."""
    dask_raw = da.from_zarr(array_path)
    counts, _ = da.histogram(dask_raw, bins=65536, range=(0, 65536))
    cdf = np.cumsum(counts.compute(), dtype=np.float64) / dask_raw.size
    return float(np.searchsorted(cdf, low_pct / 100.0)), float(np.searchsorted(cdf, high_pct / 100.0))


class Resample(BlockwiseTask):
    """Resample a 3D uint16 raw volume to target isotropic voxel spacing and uint8."""

    task_type: Literal["resample"] = "resample"
    in_data: Raw
    out_data: Raw
    target_voxel_size: PydanticCoordinate
    block_size: PydanticCoordinate
    clip_bounds: tuple[float, float]
    clip_percentiles: tuple[float, float] = (0.1, 99.9)
    fit: Literal["shrink"] = "shrink"
    read_write_conflict: Literal[False] = False

    @property
    def task_name(self) -> str:
        return f"resample-{Path(self.out_data.store).parent.parent.stem}"

    @property
    def out_shape(self) -> Coordinate:
        in_array = self.in_data.array("r")
        return Coordinate(
            math.ceil(size * native / target)
            for size, native, target in zip(in_array.shape, in_array.voxel_size, self.target_voxel_size)
        )

    @property
    def write_roi(self) -> Roi:
        full_roi = Roi((0,) * self.out_shape.dims, self.out_shape * self.target_voxel_size)
        return full_roi.intersect(self.roi) if self.roi is not None else full_roi

    @property
    def write_size(self) -> Coordinate:
        return self.block_size * self.target_voxel_size

    @property
    def context_size(self) -> Coordinate:
        return Coordinate((0,) * self.block_size.dims)

    @property
    def artifacts(self) -> list[Artifact]:
        return [self.out_data]

    def drop_artifacts(self) -> None:
        raw_group = Path(self.out_data.store).parent
        if raw_group.name == "raw" and raw_group.exists():
            shutil.rmtree(raw_group)
        else:
            self.out_data.drop()

    def init(self) -> None:
        in_array = self.in_data.array("r")
        if self.write_roi.empty:
            raise ValueError(f"Requested roi {self.roi} does not overlap resampled volume {self.out_shape}")
        spatial_axes = list(in_array.axis_names[-3:])
        target_shape = self.write_roi.shape // self.target_voxel_size
        chunks = Coordinate(*(min(int(b), int(s)) for b, s in zip(self.block_size, target_shape)))
        out_store = Path(self.out_data.store)
        zarr.open_group(out_store.parent.parent, mode="a")
        zarr.open_group(out_store.parent, mode="a")
        self.out_data.prepare(
            shape=target_shape,
            chunk_shape=chunks,
            offset=self.write_roi.offset,
            voxel_size=self.target_voxel_size,
            axis_names=spatial_axes,
            units=["nm", "nm", "nm"],
            types=["space", "space", "space"],
            dtype=np.dtype(np.uint8),
        )
        write_ome_attrs(
            out_store.parent,
            self.target_voxel_size,
            self.write_roi.offset,
            spatial_axes,
            {
                "source_raw": str(self.in_data.store),
                "native_voxel_nm": list(in_array.voxel_size),
                "clip_percentiles": list(self.clip_percentiles),
                "clip_bounds": list(self.clip_bounds),
            },
            array_name=out_store.name,
        )

    @contextmanager
    def process_block_func(self):
        in_array = self.in_data.array("r")
        source_zarr = in_array._source_data
        source_shape = in_array.shape
        native_voxel = in_array.voxel_size
        out_array = self.out_data.array("r+")
        target_voxel = self.target_voxel_size
        scales = [target / native for target, native in zip(target_voxel, native_voxel)]
        clip_low, clip_high = self.clip_bounds
        intensity_scale = 255.0 / (clip_high - clip_low) if clip_high > clip_low else 0.0

        def process_block(block):
            block_start = block.write_roi.offset // target_voxel
            block_end = block.write_roi.end // target_voxel
            block_shape = tuple(end - start for start, end in zip(block_start, block_end))

            source_slices = []
            local_offsets = []
            for start, end, source_size, scale in zip(block_start, block_end, source_shape, scales):
                first_coord = min(source_size - 1.0, max(0.0, (start + 0.5) * scale - 0.5))
                last_coord = min(source_size - 1.0, max(0.0, (end - 1 + 0.5) * scale - 0.5))
                source_start = int(math.floor(first_coord))
                source_end = min(source_size, int(math.ceil(last_coord)) + 1)
                source_slices.append(slice(source_start, source_end))
                local_offsets.append((start + 0.5) * scale - 0.5 - source_start)

            source_block = np.asarray(source_zarr[tuple(source_slices)], dtype=np.float32)
            resampled = affine_transform(
                source_block,
                matrix=scales,
                offset=local_offsets,
                output_shape=block_shape,
                order=1,
                mode="nearest",
            )
            normalized = np.rint((np.clip(resampled, clip_low, clip_high) - clip_low) * intensity_scale)
            out_array[block.write_roi] = np.clip(normalized, 0, 255).astype(np.uint8)

        yield process_block
