from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .model import build_model, leave_one_capture_out
from .tone import ToneCurve


def _read_tone_knots(path: Path) -> ToneCurve:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    encoded = [float(row.get("encoded", row.get("input_code"))) for row in rows]
    linear = [float(row.get("linear", row.get("linear_value"))) for row in rows]
    return ToneCurve.from_samples(encoded, linear)


def _read_patches(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    def value(row: dict[str, str], *names: str) -> float:
        for name in names:
            if row.get(name) is not None:
                return float(row[name])
        raise ValueError(f"missing one of columns: {names}")

    encoded = np.asarray(
        [
            [value(row, "input_r", "r"), value(row, "input_g", "g"), value(row, "input_b", "b")]
            for row in rows
        ]
    )
    target = np.asarray(
        [
            [value(row, "target_x", "x"), value(row, "target_y", "y"), value(row, "target_z", "z")]
            for row in rows
        ]
    )
    captures = [row.get("capture_id", row.get("capture", "all")) for row in rows]
    return encoded, target, captures


def _parse_white(value: str) -> np.ndarray:
    values = np.asarray([float(part) for part in value.replace(",", " ").split()], dtype=np.float64)
    if values.shape != (3,):
        raise ValueError("white point must contain three numbers")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export a chart-calibrated .cube LUT")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="fit a chart model and export a .cube LUT")
    build.add_argument(
        "--patches", type=Path, required=True, help="CSV with input RGB and target XYZ"
    )
    build.add_argument(
        "--tone-knots", type=Path, required=True, help="CSV with encoded,linear tone knots"
    )
    build.add_argument("--output", type=Path, required=True, help="output .cube path")
    build.add_argument("--model", choices=["3x3", "3x7", "3x9"], default="3x9")
    build.add_argument("--ridge", type=float, default=1e-3)
    build.add_argument("--source-white", default="0.95047,1,1.08883")
    build.add_argument("--destination-white", default="0.95047,1,1.08883")
    build.add_argument("--size", type=int, default=33)
    build.add_argument("--neutral-width-cells", type=int, default=1)
    args = parser.parse_args()
    if args.command != "build":
        parser.error("unknown command")

    encoded_rgb, target_xyz, captures = _read_patches(args.patches)
    tone_curve = _read_tone_knots(args.tone_knots)
    model_options = {
        "color_model": args.model,
        "ridge": args.ridge,
        "source_white": _parse_white(args.source_white),
        "destination_white": _parse_white(args.destination_white),
        "lut_size": args.size,
        "neutral_width_cells": args.neutral_width_cells,
    }
    model = build_model(
        encoded_rgb,
        target_xyz,
        tone_curve,
        **model_options,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.write_cube(str(args.output))
    validation = model.validate_cube(str(args.output), encoded_rgb, target_xyz)
    model_path = args.output.with_suffix(".model.json")
    model_path.write_text(
        json.dumps(model.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    validation_path = args.output.with_suffix(".validation.csv")
    with validation_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row", "capture_id", "delta_e00"])
        writer.writeheader()
        writer.writerows(
            {"row": index + 1, "capture_id": captures[index], "delta_e00": value}
            for index, value in enumerate(validation["delta_e00"])
        )
    leave_one_out = leave_one_capture_out(
        encoded_rgb,
        target_xyz,
        captures,
        tone_curve,
        **model_options,
    )
    summary = {
        "cube": str(args.output),
        "model": str(model_path),
        "validation": str(validation_path),
        **{key: value for key, value in validation.items() if key != "delta_e00"},
        "leave_one_capture_out": leave_one_out,
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({**summary, "summary": str(summary_path)}, indent=2))


if __name__ == "__main__":
    main()
