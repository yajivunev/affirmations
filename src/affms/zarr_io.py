"""OME-Zarr 0.5 and funlib array metadata helpers."""
from pathlib import Path

import zarr
from funlib.geometry import Coordinate, Roi

UNIT_TO_NM = {
    "nanometer": 1.0,
    "nanometre": 1.0,
    "nm": 1.0,
    "micrometer": 1e3,
    "micrometre": 1e3,
    "um": 1e3,
    "µm": 1e3,
    "μm": 1e3,
    "millimeter": 1e6,
    "millimetre": 1e6,
    "mm": 1e6,
    "meter": 1e9,
    "metre": 1e9,
    "m": 1e9,
    "": 1.0,
}

UNIT_ABBREV = {
    "nanometer": "nm",
    "nanometre": "nm",
    "micrometer": "um",
    "micrometre": "um",
    "µm": "um",
    "μm": "um",
    "millimeter": "mm",
    "millimetre": "mm",
    "meter": "m",
    "metre": "m",
    "nm": "nm",
    "um": "um",
    "mm": "mm",
    "m": "m",
    "": "",
}


def parse_voxel_roi(spec: str, voxel_size: Coordinate) -> Roi:
    """Parse 'z0:z1,y0:y1,x0:x1' voxel bounds into a world-coordinate Roi."""
    parts = [part.strip() for part in spec.split(",")]
    if len(parts) != len(voxel_size):
        raise ValueError(f"Expected {len(voxel_size)} comma-separated 'start:stop' ranges, got {spec!r}")
    starts: list[int] = []
    extents: list[int] = []
    for part in parts:
        bounds = part.split(":")
        if len(bounds) != 2:
            raise ValueError(f"Invalid range {part!r} in --roi {spec!r}; expected start:stop")
        lo, hi = int(bounds[0]), int(bounds[1])
        if hi <= lo:
            raise ValueError(f"Empty or inverted range {part!r} in --roi {spec!r}")
        starts.append(lo)
        extents.append(hi - lo)
    return Roi(Coordinate(*starts) * voxel_size, Coordinate(*extents) * voxel_size)


def resolve_array(path: Path) -> Path:
    """Resolve a zarr group or OME-Zarr multiscale path to its highest-resolution array."""
    if not path.exists():
        raise FileNotFoundError(f"Zarr path does not exist: {path}")
    if path.is_file() and path.name in ("zarr.json", ".zarray", ".zgroup"):
        path = path.parent
    if not any((path / marker).exists() for marker in ("zarr.json", ".zarray", ".zgroup")):
        if (path / "raw").exists():
            return resolve_array(path / "raw")
        if (path / "s0").exists():
            return resolve_array(path / "s0")
    node = zarr.open(path, mode="r")
    if isinstance(node, zarr.Array):
        return path
    multiscales = node.attrs.get("ome", {}).get("multiscales") or node.attrs.get("multiscales")
    if multiscales and multiscales[0].get("datasets"):
        return path / multiscales[0]["datasets"][0]["path"]
    if not (path / "s0").exists() and (path / "raw").exists():
        return resolve_array(path / "raw")
    if (path / "s0").exists():
        return path / "s0"
    raise FileNotFoundError(f"No Zarr array found under group: {path}")


def _spatial_values(raw, axis_names: list[str], default):
    spatial_count = sum(1 for name in axis_names if name != "c^")
    if raw is None:
        return [default] * spatial_count
    if isinstance(raw, (str, int, float)):
        return [raw] * spatial_count
    seq = list(raw)
    if len(seq) == len(axis_names):
        return [val for name, val in zip(axis_names, seq) if name != "c^"]
    return seq


def read_zarr_meta(array_path: Path) -> tuple[zarr.Array, list[str], list[str], list[float], list[float]]:
    """Return (array, axis_names, axis_units, scales, translations) from OME-Zarr or funlib attrs."""
    array = zarr.open_array(array_path, mode="r")
    parent_attrs = {}
    if any((array_path.parent / marker).exists() for marker in ("zarr.json", ".zgroup")):
        parent_node = zarr.open(array_path.parent, mode="r")
        if isinstance(parent_node, zarr.Group):
            parent_attrs = parent_node.attrs.asdict()
    multiscales = parent_attrs.get("ome", {}).get("multiscales") or parent_attrs.get("multiscales")
    if multiscales:
        dataset = next(
            (item for item in multiscales[0].get("datasets", []) if item.get("path") == array_path.name),
            None,
        )
        if dataset is not None:
            scales = [1.0] * array.ndim
            translations = [0.0] * array.ndim
            for transform in dataset.get("coordinateTransformations", []):
                if transform.get("type") == "scale":
                    scales = [float(value) for value in transform["scale"]]
                elif transform.get("type") == "translation":
                    translations = [float(value) for value in transform["translation"]]
            axes = multiscales[0]["axes"]
            axis_names = [
                "c^" if (axis.get("type") == "channel" or axis["name"] in ("c", "c^")) else axis["name"]
                for axis in axes
            ]
            axis_units = [
                "" if name == "c^" else UNIT_ABBREV.get(axis.get("unit", "nm"), "nm")
                for name, axis in zip(axis_names, axes)
            ]
            return array, axis_names, axis_units, scales, translations

    attrs = array.attrs.asdict()
    default_names = ["c^", "z", "y", "x"] if array.ndim == 4 else ["z", "y", "x"][-array.ndim:]
    raw_names = attrs.get("axis_names") or default_names
    axis_names = ["c^" if (name in ("c", "c^") or name.endswith("^")) else name for name in raw_names]
    voxel_iter = iter(_spatial_values(attrs.get("voxel_size") or attrs.get("resolution"), axis_names, 1.0))
    offset_iter = iter(_spatial_values(attrs.get("offset"), axis_names, 0.0))
    unit_iter = iter(_spatial_values(attrs.get("units"), axis_names, "nm"))
    axis_units = ["" if name == "c^" else UNIT_ABBREV.get(next(unit_iter, "nm"), "nm") for name in axis_names]
    scales = [1.0 if name == "c^" else float(next(voxel_iter, 1.0)) for name in axis_names]
    translations = [0.0 if name == "c^" else float(next(offset_iter, 0.0)) for name in axis_names]
    return array, axis_names, axis_units, scales, translations


def read_zarr_meta_nm(array_path: Path) -> tuple[zarr.Array, list[str], list[float], list[float]]:
    """Return (array, axis_names, scales_nm, translations_nm) converted to nanometers."""
    array, axis_names, axis_units, scales, translations = read_zarr_meta(array_path)
    factors = [UNIT_TO_NM.get(unit, 1.0) for unit in axis_units]
    scales_nm = [scale * factor for scale, factor in zip(scales, factors)]
    translations_nm = [translation * factor for translation, factor in zip(translations, factors)]
    return array, axis_names, scales_nm, translations_nm


def write_ome_attrs(
    group_path: Path,
    voxel_size: Coordinate,
    offset: Coordinate,
    spatial_axes: list[str],
    meta: dict,
    *,
    array_name: str = "s0",
    channels: bool = False,
) -> None:
    """Write OME-Zarr 0.5 multiscales metadata and custom attributes to group and array."""
    axes = ([{"name": "c", "type": "channel"}] if channels else []) + [
        {"name": axis, "type": "space", "unit": "nanometer"} for axis in spatial_axes
    ]
    scales = ([1.0] if channels else []) + [float(value) for value in voxel_size]
    translations = ([0.0] if channels else []) + [float(value) for value in offset]
    group = zarr.open_group(group_path, mode="a")
    group.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [{
            "axes": axes,
            "datasets": [{
                "path": array_name,
                "coordinateTransformations": [
                    {"type": "scale", "scale": scales},
                    {"type": "translation", "translation": translations},
                ],
            }],
        }],
    }
    group.attrs.update(meta)
    zarr.open_array(group_path / array_name, mode="r+").attrs.update(meta)
