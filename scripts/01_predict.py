#!/usr/bin/env python3
"""Blockwise blended 3D affinity prediction with Volara across GPUs."""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import cloudpickle
import daisy
import numpy as np
import zarr
from funlib.geometry import Coordinate, Roi
from pydantic import ConfigDict
from volara.artifacts import Artifact
from volara.blockwise import BlockwiseTask
from volara.datasets import Affs, Raw
from volara.logging import set_log_basedir
from volara.utils import PydanticCoordinate

from affms.tasks import run_task
from affms.zarr_io import parse_voxel_roi, resolve_array, write_ome_attrs

ROOT = Path(__file__).resolve().parents[1]
IN_RAW = ROOT / "data/raw_8nm.zarr/raw/s0"
OUT_ZARR = ROOT / "outputs/affs.zarr"
MODEL_DIR = ROOT / "models/lmd-vitl-p8-affinity-lvd"

GPUS = [0]
WINDOW_SIZE = 256
STRIDE = 128
CHUNK_SIZE = 128
BLOCK_SIZE = (512, 512, 512)
LOGIT_SCALE = 0.2
NEIGHBORHOOD = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (10, 0, 0), (0, 10, 0), (0, 0, 10)]


def tile_origins(extent: int, window: int = WINDOW_SIZE, stride: int = STRIDE) -> list[int]:
    """In-bounds lattice tile origins covering [0, extent) without border padding."""
    if extent < window:
        raise ValueError(f"Extent {extent} is smaller than prediction window {window}")
    origins = list(range(0, extent - window + 1, stride))
    if origins[-1] + window < extent:
        origins.append(extent - window)
    return origins


def blend_weight(shape: tuple[int, int, int] = (WINDOW_SIZE, WINDOW_SIZE, WINDOW_SIZE)) -> np.ndarray:
    """3D chessboard distance weight to the outside of a tile; adapted from mia-train
    (https://github.com/AI-HHMI/mia-train/blob/0fe38721d1e7a72c9116e333fab3e387ae45ae54/src/prediction/dense.py#L24-L47)."""
    weight: np.ndarray | None = None
    for axis, extent in enumerate(shape):
        idx = np.arange(extent)
        ramp = (np.minimum(idx, extent - 1 - idx) + 1).astype(np.float32)
        view = [1, 1, 1]
        view[axis] = -1
        broadcast = ramp.reshape(view)
        weight = broadcast if weight is None else np.minimum(weight, broadcast)
    assert weight is not None
    return np.broadcast_to(weight, shape).astype(np.float32)


def axis_mapping(
    storage_axes: list[str],
    model_axes: list[str],
    model_offsets: list[tuple[int, int, int]],
    target_offsets: list[tuple[int, int, int]] = NEIGHBORHOOD,
) -> tuple[list[int], list[int], list[int]]:
    """Permutations between storage and model spatial axes plus affinity channel remap."""
    if sorted(storage_axes) != sorted(model_axes):
        raise ValueError(f"Incompatible storage axes {storage_axes} and model axes {model_axes}")
    to_model = [storage_axes.index(axis) for axis in model_axes]
    to_storage = [model_axes.index(axis) for axis in storage_axes]
    where = {tuple(offset[idx] for idx in to_storage): ch for ch, offset in enumerate(model_offsets)}
    channel_remap = [where[tuple(offset)] for offset in target_offsets]
    return to_model, to_storage, channel_remap


def resolve_gpu_ordinals(gpus: list[int] | None) -> tuple[int, ...]:
    """Resolve requested GPUs to logical CUDA device ordinals (empty tuple = CPU)."""
    if gpus is not None and len(gpus) == 0:
        return ()
    env_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env_cvd is not None:
        visible = [gpu.strip() for gpu in env_cvd.split(",") if gpu.strip()]
        if not visible:
            return ()
        if gpus is None:
            return tuple(range(len(visible)))
        ordinals: list[int] = []
        for gpu in gpus:
            if str(gpu) in visible:
                ordinals.append(visible.index(str(gpu)))
            elif 0 <= int(gpu) < len(visible):
                ordinals.append(int(gpu))
            else:
                raise ValueError(f"Requested GPU {gpu} is not in CUDA_VISIBLE_DEVICES={env_cvd!r}")
        return tuple(ordinals)
    chosen = GPUS if gpus is None else gpus
    return tuple(int(gpu) for gpu in chosen)


def load_affinity_model(model_dir: Path, device) -> tuple[object, dict]:
    import torch
    from layers.common.dense_heads import UNETRHead
    from models.dinov3_vit3d import DinoVisionTransformer3D
    from safetensors.torch import load_file

    config = json.loads((model_dir / "config.json").read_text())

    class AffinityNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = DinoVisionTransformer3D(**config["model"]["kwargs"])
            self.decoder_out = UNETRHead(**config["head"]["kwargs"])
            self.skip_layers = config["skip_layers"]

        def forward(self, volume):
            features = self.encoder.get_intermediate_layers(volume, n=self.skip_layers, reshape=True)
            return self.decoder_out(list(features), volume)

    net = AffinityNet()
    net.load_state_dict(load_file(str(model_dir / "model.safetensors")), strict=True)
    return net.to(device).eval(), config


def _validate_geometry(
    in_shape: tuple[int, ...],
    out_shape: tuple[int, ...],
    block_shape: tuple[int, ...],
) -> None:
    """Validate positive chunk-aligned block shape and input extent >= WINDOW_SIZE."""
    for axis, (blk, ext) in enumerate(zip(block_shape, out_shape)):
        if blk <= 0:
            raise ValueError(f"block_shape[{axis}]={blk} must be positive")
        if blk < ext and blk % CHUNK_SIZE != 0:
            raise ValueError(
                f"block_shape[{axis}]={blk} must be a multiple of CHUNK_SIZE={CHUNK_SIZE} when < {ext}"
            )
    for ext in in_shape:
        tile_origins(int(ext), WINDOW_SIZE, STRIDE)


class PredictAffinities(BlockwiseTask):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_type: Literal["predict_affinities"] = "predict_affinities"
    in_data: Raw
    out_data: Affs
    model_dir: Path = MODEL_DIR
    block_shape: PydanticCoordinate
    gpu_ordinals: tuple[int, ...] = (0,)
    fit: Literal["shrink"] = "shrink"
    read_write_conflict: Literal[False] = False
    uses_gpu: bool = True

    @property
    def task_name(self) -> str:
        return f"predict-{Path(self.out_data.store).parent.stem}"

    @property
    def write_roi(self) -> Roi:
        roi = self.in_data.array("r").roi
        return roi.intersect(self.roi) if self.roi is not None else roi

    @property
    def write_size(self) -> Coordinate:
        return self.block_shape * self.in_data.array("r").voxel_size

    @property
    def context_size(self) -> Coordinate:
        return Coordinate(0, 0, 0)

    @property
    def artifacts(self) -> list[Artifact]:
        return [self.out_data]

    def init(self) -> None:
        in_array = self.in_data.array("r")
        voxel_size = in_array.voxel_size
        out_shape = tuple(self.write_roi.shape // voxel_size)
        _validate_geometry(tuple(in_array.shape), out_shape, tuple(self.block_shape))

        spatial_axes = list(in_array.axis_names[-3:])
        out_root = Path(self.out_data.store).parent
        zarr.open_group(out_root, mode="a")
        chunks = (len(NEIGHBORHOOD), *(min(CHUNK_SIZE, ext) for ext in out_shape))
        self.out_data.prepare(
            shape=(len(NEIGHBORHOOD), *out_shape),
            chunk_shape=chunks,
            offset=self.write_roi.offset,
            voxel_size=voxel_size,
            units=in_array.units,
            axis_names=["c^", *spatial_axes],
            types=["channel", "space", "space", "space"],
            dtype=np.dtype(np.uint8),
        )
        write_ome_attrs(
            out_root,
            voxel_size,
            self.write_roi.offset,
            spatial_axes,
            {
                "neighborhood": [list(offset) for offset in NEIGHBORHOOD],
                "offsets": [list(offset) for offset in NEIGHBORHOOD],
                "squash": f"sigmoid({LOGIT_SCALE:g} * logit)",
                "logit_scale": LOGIT_SCALE,
                "steps_per_patch": WINDOW_SIZE // STRIDE,
                "source_raw": str(self.in_data.store),
                "model_path": str(self.model_dir),
            },
            channels=True,
        )

    @contextmanager
    def process_block_func(self):
        import torch

        worker_id = int(daisy.Context.from_env()["worker_id"]) if daisy.Context.ENV_VARIABLE in os.environ else 0
        num_gpus = torch.cuda.device_count() if self.gpu_ordinals else 0
        if self.gpu_ordinals and num_gpus > 0:
            ordinal = self.gpu_ordinals[worker_id % len(self.gpu_ordinals)]
            if ordinal >= num_gpus:
                raise RuntimeError(f"Requested CUDA ordinal {ordinal}, but torch sees {num_gpus} GPU(s)")
            device = torch.device(f"cuda:{ordinal}")
        else:
            device = torch.device("cpu")
        net, config = load_affinity_model(self.model_dir, device)

        in_array = self.in_data.array("r")
        source_zarr = in_array._source_data
        in_offset = in_array.roi.offset
        voxel_size = in_array.voxel_size
        out_array = self.out_data.array("r+")

        storage_axes = list(in_array.axis_names[-3:])
        model_axes = list(config["input"]["spatial_axes"])
        model_offsets = [tuple(int(v) for v in o) for o in config["offsets"]]
        to_model, to_storage, channel_remap = axis_mapping(storage_axes, model_axes, model_offsets)

        lattice = [tile_origins(int(ext), WINDOW_SIZE, STRIDE) for ext in in_array.shape]
        single_weight = blend_weight((WINDOW_SIZE, WINDOW_SIZE, WINDOW_SIZE))
        n_channels = len(NEIGHBORHOOD)

        def process_block(block):
            write_roi = block.write_roi.intersect(out_array.roi)
            lo = tuple(int(v) for v in (write_roi.offset - in_offset) // voxel_size)
            hi = tuple(int(v) for v in (write_roi.end - in_offset) // voxel_size)
            shape = tuple(h - l for l, h in zip(lo, hi))

            overlapping = [
                [origin for origin in axis_origins if origin < h and origin + WINDOW_SIZE > l]
                for axis_origins, l, h in zip(lattice, lo, hi)
            ]
            union_lo = tuple(origins[0] for origins in overlapping)
            union_hi = tuple(origins[-1] + WINDOW_SIZE for origins in overlapping)
            raw_slab = np.asarray(
                source_zarr[tuple(slice(u_lo, u_hi) for u_lo, u_hi in zip(union_lo, union_hi))]
            )

            total = np.zeros((n_channels, *shape), dtype=np.float32)
            weight = np.zeros(shape, dtype=np.float32)

            for origin in itertools.product(*overlapping):
                tile = raw_slab[
                    tuple(slice(o - u_lo, o - u_lo + WINDOW_SIZE) for o, u_lo in zip(origin, union_lo))
                ]
                tile_gpu = torch.from_numpy(np.ascontiguousarray(tile)).to(device)
                if to_model != [0, 1, 2]:
                    tile_gpu = tile_gpu.permute(*to_model).contiguous()
                volume = tile_gpu.to(torch.float32).div_(255.0)[None, None]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = net(volume)
                probs = torch.sigmoid(LOGIT_SCALE * logits.float())[0]
                if to_storage != [0, 1, 2]:
                    probs = probs.permute(0, *(1 + ax for ax in to_storage))
                if channel_remap != [0, 1, 2, 3, 4, 5]:
                    probs = probs[channel_remap]
                stored = probs.contiguous().cpu().numpy()

                inside = tuple(
                    slice(max(o, l) - o, min(o + WINDOW_SIZE, h) - o)
                    for o, l, h in zip(origin, lo, hi)
                )
                window = tuple(
                    slice(max(o, l) - l, min(o + WINDOW_SIZE, h) - l)
                    for o, l, h in zip(origin, lo, hi)
                )
                w = single_weight[inside]
                total[(slice(None), *window)] += stored[(slice(None), *inside)] * w[None]
                weight[window] += w

            del raw_slab
            out_block = np.empty(total.shape, dtype=np.uint8)
            for start in range(0, shape[0], 64):
                stop = min(start + 64, shape[0])
                quotient = total[:, start:stop] / weight[None, start:stop]
                out_block[:, start:stop] = np.rint(np.clip(quotient, 0.0, 1.0) * 255.0).astype(np.uint8)
            del total, weight
            out_array[write_roi] = out_block

        try:
            yield process_block
        finally:
            del net
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()


def predict(
    in_raw: Path = IN_RAW,
    out_zarr: Path = OUT_ZARR,
    model_dir: Path = MODEL_DIR,
    gpus: list[int] | None = None,
    block_size: tuple[int, int, int] = BLOCK_SIZE,
    roi: Roi | None = None,
    log_dir: Path | None = None,
) -> None:
    in_raw = resolve_array(in_raw)
    gpu_ordinals = resolve_gpu_ordinals(gpus)
    num_workers = max(1, len(gpu_ordinals))

    resolved_logs = (out_zarr.parent / "logs" / out_zarr.stem) if log_dir is None else log_dir
    resolved_logs.mkdir(parents=True, exist_ok=True)
    set_log_basedir(resolved_logs)

    in_data = Raw(store=in_raw, writable=False)
    in_array = in_data.array("r")
    target_roi = in_array.roi.intersect(roi) if roi is not None else in_array.roi
    if target_roi.empty:
        raise ValueError(f"Requested roi {roi} does not overlap input {in_array.roi}")
    _validate_geometry(tuple(in_array.shape), tuple(target_roi.shape // in_array.voxel_size), block_size)

    task = PredictAffinities(
        in_data=in_data,
        out_data=Affs(store=out_zarr / "s0", neighborhood=[Coordinate(*offset) for offset in NEIGHBORHOOD]),
        model_dir=model_dir,
        block_shape=Coordinate(*block_size),
        gpu_ordinals=gpu_ordinals,
        uses_gpu=bool(gpu_ordinals),
        roi=roi,
        num_workers=num_workers,
    )
    run_task(task, multiprocessing=num_workers > 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Reads CUDA_VISIBLE_DEVICES (defaults to GPU 0).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("in_raw", nargs="?", type=Path, default=IN_RAW, help="Input 8 nm raw Zarr path")
    parser.add_argument("out_zarr", nargs="?", type=Path, default=OUT_ZARR, help="Output affinities Zarr directory")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="Checkpoint directory")
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE[0], help="Cubic write block size in voxels")
    parser.add_argument("--roi", type=str, default=None, help="Output voxel box z0:z1,y0:y1,x0:x1")
    args = parser.parse_args()

    in_raw = resolve_array(args.in_raw.resolve())
    roi = parse_voxel_roi(args.roi, Raw(store=in_raw, writable=False).array("r").voxel_size) if args.roi else None
    predict(
        in_raw=in_raw,
        out_zarr=args.out_zarr.resolve(),
        model_dir=args.model_dir.resolve(),
        block_size=(args.block_size, args.block_size, args.block_size),
        roi=roi,
    )


if __name__ == "__main__":
    main()
elif __name__ in sys.modules:
    cloudpickle.register_pickle_by_value(sys.modules[__name__])

