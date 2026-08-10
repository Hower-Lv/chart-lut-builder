from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CubeLUT:
    path: Path
    title: str
    size: int
    domain_min: np.ndarray
    domain_max: np.ndarray
    table: np.ndarray
    comments: tuple[str, ...]


def write_cube_lut(
    path: str | Path,
    transform: Callable[[np.ndarray], np.ndarray],
    *,
    size: int = 33,
    title: str = "Chart-trained LUT",
    comments: Iterable[str] = (),
) -> Path:
    if size < 2:
        raise ValueError("size must be at least 2")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    grid = np.asarray(
        [
            [red / (size - 1), green / (size - 1), blue / (size - 1)]
            for blue in range(size)
            for green in range(size)
            for red in range(size)
        ],
        dtype=np.float64,
    )
    output = np.clip(np.asarray(transform(grid), dtype=np.float64), 0.0, 1.0)
    if output.shape != grid.shape or not np.all(np.isfinite(output)):
        raise ValueError("transform must return a finite Nx3 array")
    lines = [
        f'TITLE "{title}"',
        *[f"# {comment}" for comment in comments],
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
        "",
    ]
    lines.extend("\t".join(f"{channel:.8f}" for channel in row) for row in output)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def read_cube_lut(path: str | Path) -> CubeLUT:
    source = Path(path)
    title = source.stem
    size = 0
    domain_min = np.zeros(3, dtype=np.float64)
    domain_max = np.ones(3, dtype=np.float64)
    comments: list[str] = []
    rows: list[list[float]] = []
    for raw_line in source.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            comments.append(line[1:].strip())
            continue
        parts = line.split()
        key = parts[0].upper()
        if key == "TITLE":
            title = line[len(parts[0]) :].strip().strip('"')
        elif key == "LUT_3D_SIZE":
            size = int(parts[1])
        elif key == "DOMAIN_MIN":
            domain_min = np.asarray([float(value) for value in parts[1:4]])
        elif key == "DOMAIN_MAX":
            domain_max = np.asarray([float(value) for value in parts[1:4]])
        elif len(parts) >= 3:
            rows.append([float(value) for value in parts[:3]])
    if size < 2 or len(rows) != size**3:
        raise ValueError(f"invalid 3D LUT table in {source}")
    table = np.asarray(rows, dtype=np.float64).reshape(size, size, size, 3)
    table = table.transpose(2, 1, 0, 3)
    return CubeLUT(source, title, size, domain_min, domain_max, table, tuple(comments))


def apply_cube_lut(rgb: np.ndarray, lut: CubeLUT) -> np.ndarray:
    values = np.asarray(rgb, dtype=np.float64)
    original_shape = values.shape
    flat = values.reshape(-1, 3)
    span = np.maximum(lut.domain_max - lut.domain_min, 1e-12)
    grid = np.clip((flat - lut.domain_min) / span, 0.0, 1.0) * (lut.size - 1)
    low = np.floor(grid).astype(np.int64)
    high = np.minimum(low + 1, lut.size - 1)
    fraction = grid - low
    r0, g0, b0 = low.T
    r1, g1, b1 = high.T
    fr, fg, fb = fraction.T
    c000 = lut.table[r0, g0, b0]
    c001 = lut.table[r0, g0, b1]
    c010 = lut.table[r0, g1, b0]
    c011 = lut.table[r0, g1, b1]
    c100 = lut.table[r1, g0, b0]
    c101 = lut.table[r1, g0, b1]
    c110 = lut.table[r1, g1, b0]
    c111 = lut.table[r1, g1, b1]
    c00 = c000 * (1 - fb[:, None]) + c001 * fb[:, None]
    c01 = c010 * (1 - fb[:, None]) + c011 * fb[:, None]
    c10 = c100 * (1 - fb[:, None]) + c101 * fb[:, None]
    c11 = c110 * (1 - fb[:, None]) + c111 * fb[:, None]
    c0 = c00 * (1 - fg[:, None]) + c01 * fg[:, None]
    c1 = c10 * (1 - fg[:, None]) + c11 * fg[:, None]
    return (c0 * (1 - fr[:, None]) + c1 * fr[:, None]).reshape(original_shape)


def gray_axis_diagnostics(lut: CubeLUT, samples: int = 10001) -> dict[str, float | int]:
    inputs = np.linspace(0.0, 1.0, samples)
    output = apply_cube_lut(np.column_stack([inputs, inputs, inputs]), lut)
    luma = output @ np.asarray([0.2126, 0.7152, 0.0722])
    channel_spread = np.max(output, axis=1) - np.min(output, axis=1)
    return {
        "reverse_luma_steps": int(np.count_nonzero(np.diff(luma) < -1e-8)),
        "minimum_luma_step": float(np.min(np.diff(luma))),
        "maximum_channel_spread": float(np.max(channel_spread)),
        "minimum_value": float(np.min(output)),
        "maximum_value": float(np.max(output)),
    }
