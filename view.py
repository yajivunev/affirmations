#!/usr/bin/env python3
"""Open any number of OME-Zarr or Zarr arrays in Neuroglancer."""
from __future__ import annotations

import argparse
import re
import socket
import urllib.parse
from pathlib import Path

import neuroglancer
import numpy as np
import zarr

from affms.zarr_io import UNIT_TO_NM, read_zarr_meta, resolve_array

SEG_WORDS = {"label", "labels", "gt", "seg", "segmentation", "frag", "fragments", "mask"}
RGB_SHADER = (
    "void main() {\n"
    "  emitRGB(vec3(toNormalized(getDataValue(0)), toNormalized(getDataValue(1)), toNormalized(getDataValue(2))));\n"
    "}"
)


def _format_bound(value: float) -> str:
    return f"{value:.12g}"


def grayscale_shader(array: zarr.Array, axis_names: list[str]) -> str:
    if any(size == 0 for size in array.shape):
        low, high = 0.0, 1.0
    else:
        spatial = [idx for idx, name in enumerate(axis_names) if name != "c^"]
        index: list[int | slice] = [slice(None)] * array.ndim
        for idx, name in enumerate(axis_names):
            if name == "c^":
                index[idx] = 0
        for idx in spatial[:-2]:
            index[idx] = array.shape[idx] // 2
        for idx in spatial[-2:]:
            stride = max(1, array.shape[idx] // 2048)
            if stride > 1:
                index[idx] = slice(None, None, stride)
        mid_slice = np.asarray(array[tuple(index)])
        finite = mid_slice[np.isfinite(mid_slice)] if np.issubdtype(mid_slice.dtype, np.floating) else mid_slice
        if finite.size == 0:
            low, high = 0.0, 1.0
        else:
            low, high = (float(value) for value in np.percentile(finite, [1.0, 99.5]))
            if not (np.isfinite(low) and np.isfinite(high)):
                low, high = 0.0, 1.0
            elif np.issubdtype(array.dtype, np.integer):
                info = np.iinfo(array.dtype)
                if high <= low:
                    if low >= info.max:
                        low, high = float(info.max - 1), float(info.max)
                    else:
                        high = low + 1.0
            if high <= low or _format_bound(high) == _format_bound(low):
                step = max(1e-6, abs(low) * 1e-6)
                candidate = low + step
                if np.isfinite(candidate) and _format_bound(candidate) != _format_bound(low):
                    high = candidate
                else:
                    low, high = low - step, low
    return (
        f"#uicontrol invlerp normalized(range=[{_format_bound(low)}, {_format_bound(high)}], clamp=true)\n"
        "void main() {\n  emitGrayscale(normalized());\n}"
    )


def _dataset_group(array_path: Path) -> Path:
    return array_path.parent if re.fullmatch(r"s\d+", array_path.name) else array_path


def _is_segmentation(array_path: Path, array: zarr.Array, axis_names: list[str]) -> bool:
    if "c^" in axis_names or not np.issubdtype(array.dtype, np.integer):
        return False
    if array.dtype.itemsize >= 4:
        return True
    group = _dataset_group(array_path)
    parts = [group.name.removesuffix(".zarr")]
    if not group.name.endswith(".zarr") and group.parent.name.lower() in SEG_WORDS:
        parts.append(group.parent.name)
    tokens = set(re.split(r"[^a-z0-9]+", " ".join(parts).lower()))
    return bool(tokens & SEG_WORDS)


def _layer_name(array_path: Path, counts: dict[str, int]) -> str:
    group = _dataset_group(array_path)
    if group.name == "raw" and group.parent.name.endswith(".zarr"):
        base = group.parent.stem
    else:
        base = group.name.removesuffix(".zarr")
    counts[base] = counts.get(base, 0) + 1
    return base if counts[base] == 1 else f"{base} {counts[base]}"


def _build_source(
    array: zarr.Array,
    axis_names: list[str],
    axis_units: list[str],
    scales: list[float],
    translations: list[float],
    is_seg: bool,
):
    dims = neuroglancer.CoordinateSpace(names=axis_names, units=axis_units, scales=scales)
    exact_offset = [
        0.0 if name == "c^" else translation / scale
        for name, scale, translation in zip(axis_names, scales, translations)
    ]
    int_offset = [round(val) for val in exact_offset]
    residual = [exact - rounded for exact, rounded in zip(exact_offset, int_offset)]
    volume = neuroglancer.LocalVolume(
        data=array,
        dimensions=dims,
        voxel_offset=int_offset,
        volume_type="segmentation" if is_seg else "image",
    )
    if any(abs(delta) > 1e-6 for delta in residual):
        matrix = np.eye(len(axis_names), len(axis_names) + 1, dtype=np.float64)
        matrix[:, -1] = residual
        transform = neuroglancer.CoordinateSpaceTransform(output_dimensions=dims, matrix=matrix)
        return neuroglancer.LayerDataSource(url=volume, transform=transform)
    return volume


def configure_state(state: neuroglancer.ViewerState, paths: list[str | Path]) -> None:
    """Add each array as a Neuroglancer layer and center on the last segmentation (or last layer)."""
    name_counts: dict[str, int] = {}
    spatial_scales: dict[str, float] = {}
    center: dict[str, float] = {}
    has_seg_center = False

    for raw_path in paths:
        array_path = resolve_array(Path(raw_path).resolve())
        array, axis_names, axis_units, scales, translations = read_zarr_meta(array_path)
        layer_name = _layer_name(array_path, name_counts)
        is_seg = _is_segmentation(array_path, array, axis_names)
        source = _build_source(array, axis_names, axis_units, scales, translations, is_seg)

        if is_seg:
            state.layers.append(name=layer_name, layer=neuroglancer.SegmentationLayer(source=source))
            kind = "seg"
        elif "c^" in axis_names and array.shape[axis_names.index("c^")] >= 3:
            state.layers.append(name=layer_name, layer=neuroglancer.ImageLayer(source=source, shader=RGB_SHADER))
            kind = "rgb"
        else:
            state.layers.append(
                name=layer_name,
                layer=neuroglancer.ImageLayer(source=source, shader=grayscale_shader(array, axis_names)),
            )
            kind = "gray"

        spatial_indices = [idx for idx, name in enumerate(axis_names) if name != "c^"]
        scales_nm = [scales[idx] * UNIT_TO_NM.get(axis_units[idx], 1.0) for idx in spatial_indices]
        translations_nm = [translations[idx] * UNIT_TO_NM.get(axis_units[idx], 1.0) for idx in spatial_indices]
        for idx, scale_nm in zip(spatial_indices, scales_nm):
            axis = axis_names[idx]
            spatial_scales[axis] = min(scale_nm, spatial_scales.get(axis, scale_nm))

        layer_center = {
            axis_names[idx]: trans_nm + 0.5 * array.shape[idx] * scale_nm
            for idx, scale_nm, trans_nm in zip(spatial_indices, scales_nm, translations_nm)
        }
        if is_seg or not has_seg_center:
            center.update(layer_center)
            if is_seg:
                has_seg_center = True
        else:
            for axis, value in layer_center.items():
                center.setdefault(axis, value)

        voxel_summary = [round(scale_nm, 4) for scale_nm in scales_nm]
        offset_summary = [round(trans_nm, 1) for trans_nm in translations_nm]
        print(f"{layer_name:<18} {kind:<5} {str(array.shape):<20} vox_nm={voxel_summary} off_nm={offset_summary}  {array_path}")

    axis_order = [axis for axis in ("x", "y", "z") if axis in spatial_scales] + [
        axis for axis in spatial_scales if axis not in ("x", "y", "z")
    ]
    state.dimensions = neuroglancer.CoordinateSpace(
        names=axis_order,
        units=["nm"] * len(axis_order),
        scales=[spatial_scales[axis] for axis in axis_order],
    )
    if center:
        state.position = [center.get(axis, 0.0) / spatial_scales[axis] for axis in axis_order]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("paths", nargs="+", help="One or more OME-Zarr or Zarr array paths")
    parser.add_argument("-b", "--bind", default="0.0.0.0", help="Server bind address")
    args = parser.parse_args()

    neuroglancer.set_server_bind_address(args.bind)
    viewer = neuroglancer.Viewer()
    with viewer.txn() as state:
        configure_state(state, args.paths)

    url = viewer.get_viewer_url()
    parts = urllib.parse.urlsplit(url)
    print(f"\n{url}")
    print(urllib.parse.urlunsplit((parts.scheme, f"{socket.getfqdn()}:{parts.port}", parts.path, parts.query, parts.fragment)))
    try:
        input("Press Enter to exit...")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        neuroglancer.stop()


if __name__ == "__main__":
    main()
