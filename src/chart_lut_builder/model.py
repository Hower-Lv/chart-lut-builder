from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .color import (
    D65_WHITE,
    SRGB_TO_XYZ,
    XYZ_TO_SRGB,
    apply_color_model,
    bradford_matrix,
    delta_e_2000,
    fit_color_model,
    linear_to_srgb,
    srgb_to_linear,
    xyz_to_lab,
)
from .cube import apply_cube_lut, gray_axis_diagnostics, read_cube_lut, write_cube_lut
from .tone import ToneCurve


@dataclass(frozen=True)
class ChartLUTModel:
    tone_curve: ToneCurve
    coefficients: np.ndarray
    color_model: str
    feature_names: tuple[str, ...]
    source_white: np.ndarray
    destination_white: np.ndarray
    lut_size: int = 33
    neutral_width_cells: int = 1

    def __post_init__(self) -> None:
        if self.coefficients.ndim != 2 or self.coefficients.shape[1] != 3:
            raise ValueError("coefficients must have shape feature_count x 3")
        if self.source_white.shape != (3,) or self.destination_white.shape != (3,):
            raise ValueError("white points must have shape (3,)")
        if not np.allclose(self.destination_white, D65_WHITE, rtol=0.0, atol=1e-4):
            raise ValueError(
                "the current output space is sRGB and therefore requires a D65 destination white"
            )

    @property
    def adaptation(self) -> np.ndarray:
        return bradford_matrix(self.source_white, self.destination_white)

    def _core_transform(self, encoded_rgb: np.ndarray) -> np.ndarray:
        linear_camera = self.tone_curve.decode(encoded_rgb)
        xyz_source = apply_color_model(linear_camera, self.coefficients, self.color_model)
        xyz_destination = xyz_source @ self.adaptation.T
        linear_srgb = xyz_destination @ XYZ_TO_SRGB.T
        return linear_to_srgb(np.clip(linear_srgb, 0.0, 1.0))

    def transform(self, encoded_rgb: np.ndarray) -> np.ndarray:
        values = np.asarray(encoded_rgb, dtype=np.float64)
        original_shape = values.shape
        flat = values.reshape(-1, 3)
        output = self._core_transform(flat)
        if self.neutral_width_cells > 0:
            axis_inputs = np.linspace(0.0, 1.0, max(1025, self.lut_size * 32 + 1))
            axis_output = self._core_transform(np.column_stack([axis_inputs] * 3))
            axis_luma = np.maximum.accumulate(axis_output @ np.asarray([0.2126, 0.7152, 0.0722]))
            axis_luma[0] = 0.0
            axis_luma[-1] = 1.0
            width = self.neutral_width_cells / (self.lut_size - 1)
            near_neutral = np.ptp(flat, axis=1) <= width + 1e-12
            if np.any(near_neutral):
                levels = np.interp(np.mean(flat[near_neutral], axis=1), axis_inputs, axis_luma)
                output[near_neutral] = levels[:, None]
        return output.reshape(original_shape)

    def to_dict(self) -> dict[str, object]:
        return {
            "tone_curve": self.tone_curve.to_dict(),
            "coefficients": self.coefficients.tolist(),
            "color_model": self.color_model,
            "feature_names": list(self.feature_names),
            "source_white": self.source_white.tolist(),
            "destination_white": self.destination_white.tolist(),
            "lut_size": self.lut_size,
            "neutral_width_cells": self.neutral_width_cells,
        }

    def write_cube(self, path: str) -> None:
        write_cube_lut(
            path,
            self.transform,
            size=self.lut_size,
            title=f"Chart-trained {self.color_model} camera-to-sRGB LUT",
            comments=[
                "Generated from measured chart targets and an explicit monotonic tone curve.",
                f"Color model: {self.color_model}; neutral width: "
                f"{self.neutral_width_cells} grid cells.",
                "A 3D LUT cannot encode spatial flat-field correction; apply it upstream.",
            ],
        )

    def validate_cube(
        self, path: str, encoded_rgb: np.ndarray, target_xyz: np.ndarray
    ) -> dict[str, object]:
        lut = read_cube_lut(path)
        output = np.clip(apply_cube_lut(encoded_rgb, lut), 0.0, 1.0)
        predicted_xyz = srgb_to_linear(output) @ SRGB_TO_XYZ.T
        target_destination = np.asarray(target_xyz) @ self.adaptation.T
        delta = delta_e_2000(
            xyz_to_lab(predicted_xyz, self.destination_white),
            xyz_to_lab(target_destination, self.destination_white),
        )
        return {
            "mean_delta_e00": float(np.mean(delta)),
            "median_delta_e00": float(np.median(delta)),
            "p95_delta_e00": float(np.percentile(delta, 95)),
            "max_delta_e00": float(np.max(delta)),
            "delta_e00": delta.tolist(),
            "gray_axis": gray_axis_diagnostics(lut),
        }

    def evaluate(self, encoded_rgb: np.ndarray, target_xyz: np.ndarray) -> dict[str, object]:
        output = np.clip(self.transform(encoded_rgb), 0.0, 1.0)
        predicted_xyz = srgb_to_linear(output) @ SRGB_TO_XYZ.T
        target_destination = np.asarray(target_xyz) @ self.adaptation.T
        delta = delta_e_2000(
            xyz_to_lab(predicted_xyz, self.destination_white),
            xyz_to_lab(target_destination, self.destination_white),
        )
        return {
            "mean_delta_e00": float(np.mean(delta)),
            "median_delta_e00": float(np.median(delta)),
            "p95_delta_e00": float(np.percentile(delta, 95)),
            "max_delta_e00": float(np.max(delta)),
            "delta_e00": delta.tolist(),
        }


def build_model(
    encoded_rgb: np.ndarray,
    target_xyz: np.ndarray,
    tone_curve: ToneCurve,
    *,
    color_model: str = "3x9",
    ridge: float = 1e-3,
    source_white: np.ndarray | None = None,
    destination_white: np.ndarray | None = None,
    lut_size: int = 33,
    neutral_width_cells: int = 1,
) -> ChartLUTModel:
    source = np.asarray(source_white if source_white is not None else D65_WHITE, dtype=np.float64)
    destination = np.asarray(
        destination_white if destination_white is not None else D65_WHITE,
        dtype=np.float64,
    )
    linear_camera = tone_curve.decode(encoded_rgb)
    coefficients, feature_names = fit_color_model(
        linear_camera,
        target_xyz,
        model=color_model,
        ridge=ridge,
    )
    return ChartLUTModel(
        tone_curve,
        coefficients,
        color_model,
        feature_names,
        source,
        destination,
        lut_size,
        neutral_width_cells,
    )


def leave_one_capture_out(
    encoded_rgb: np.ndarray,
    target_xyz: np.ndarray,
    capture_ids: list[str],
    tone_curve: ToneCurve,
    **model_options: object,
) -> list[dict[str, object]]:
    encoded = np.asarray(encoded_rgb, dtype=np.float64)
    targets = np.asarray(target_xyz, dtype=np.float64)
    captures = np.asarray(capture_ids)
    if captures.shape != (encoded.shape[0],):
        raise ValueError("capture_ids must contain one value per patch row")
    rows: list[dict[str, object]] = []
    for held_out in sorted(set(capture_ids)):
        training = captures != held_out
        validation = ~training
        if not np.any(training) or not np.any(validation):
            continue
        model = build_model(encoded[training], targets[training], tone_curve, **model_options)
        result = model.evaluate(encoded[validation], targets[validation])
        rows.append(
            {
                "held_out_capture": held_out,
                "training_rows": int(np.count_nonzero(training)),
                "validation_rows": int(np.count_nonzero(validation)),
                **{key: value for key, value in result.items() if key != "delta_e00"},
            }
        )
    return rows
