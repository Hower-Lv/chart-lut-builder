from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from chart_lut_builder import D65_WHITE, SRGB_TO_XYZ, ToneCurve, build_model


def main() -> None:
    rng = np.random.default_rng(23)
    output = Path("outputs/synthetic_lut")
    output.mkdir(parents=True, exist_ok=True)

    # Generate three captures from a known scene-referred log encoding.
    linear_rgb = rng.uniform(0.01, 0.85, size=(30, 3))
    log_scale = 18.0
    encoded_rgb = np.log1p(log_scale * linear_rgb) / np.log1p(log_scale)
    tone_curve = ToneCurve(
        np.linspace(0.0, 1.0, 257),
        (np.expm1(np.linspace(0.0, 1.0, 257) * np.log1p(log_scale))) / log_scale,
    )
    coefficients = np.zeros((9, 3), dtype=np.float64)
    coefficients[:3] = SRGB_TO_XYZ.T
    coefficients[3:] = np.array(
        [
            [0.004, -0.002, 0.001],
            [-0.002, 0.003, 0.001],
            [0.001, 0.001, -0.003],
            [0.003, -0.001, 0.000],
            [-0.001, 0.002, 0.001],
            [0.000, -0.001, 0.002],
        ],
        dtype=np.float64,
    )
    target_xyz = (
        np.column_stack(
            [
                linear_rgb[:, 0],
                linear_rgb[:, 1],
                linear_rgb[:, 2],
                linear_rgb[:, 0] * linear_rgb[:, 1],
                linear_rgb[:, 1] * linear_rgb[:, 2],
                linear_rgb[:, 2] * linear_rgb[:, 0],
                linear_rgb**2,
            ]
        )
        @ coefficients
    )
    rows = []
    for capture_id in ("A", "B", "C"):
        noise = rng.normal(0.0, 0.0004, size=encoded_rgb.shape)
        measured = np.clip(encoded_rgb + noise, 0.0, 1.0)
        for index, (rgb, xyz) in enumerate(zip(measured, target_xyz, strict=True), start=1):
            rows.append(
                {
                    "capture_id": capture_id,
                    "patch_id": f"{index:02d}",
                    "input_r": rgb[0],
                    "input_g": rgb[1],
                    "input_b": rgb[2],
                    "target_x": xyz[0],
                    "target_y": xyz[1],
                    "target_z": xyz[2],
                }
            )
    patches_path = output / "synthetic_patches.csv"
    with patches_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    knots_path = output / "synthetic_tone_knots.csv"
    with knots_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["encoded", "linear"])
        for encoded, linear in zip(tone_curve.encoded, tone_curve.linear, strict=True):
            writer.writerow([encoded, linear])

    model = build_model(
        np.asarray([[row["input_r"], row["input_g"], row["input_b"]] for row in rows]),
        np.asarray([[row["target_x"], row["target_y"], row["target_z"]] for row in rows]),
        tone_curve,
        color_model="3x9",
        ridge=1e-5,
        source_white=D65_WHITE,
        destination_white=D65_WHITE,
        lut_size=33,
        neutral_width_cells=1,
    )
    cube_path = output / "synthetic_chart_trained.cube"
    model.write_cube(str(cube_path))
    validation = model.validate_cube(
        str(cube_path),
        np.asarray([[row["input_r"], row["input_g"], row["input_b"]] for row in rows]),
        np.asarray([[row["target_x"], row["target_y"], row["target_z"]] for row in rows]),
    )
    (output / "synthetic_model.json").write_text(
        json.dumps(model.to_dict(), indent=2), encoding="utf-8"
    )
    (output / "validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "cube": str(cube_path),
                **{key: value for key, value in validation.items() if key != "delta_e00"},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
