# Chart LUT Builder

`chart-lut-builder` trains a standard `.cube` 3D LUT from measured chart RGB, target CIE XYZ and an explicit encoded-to-linear tone curve. It turns a color-science calibration model into a deliverable LUT and validates the **written file**, not only the pre-export Python function.

This repository contains a camera-agnostic method and synthetic data. It does not contain camera footage, vendor LUTs, commercial chart reflectance, measured device spectra or device-specific coefficients.

## Why a separate project

A chart CCM, a Log-curve estimate and a deployable 3D LUT are related but not identical:

- a CCM maps approximately linear camera RGB to a colorimetric space;
- a tone model maps encoded RGB back to the approximate linear domain;
- a `.cube` samples the complete tone + color + output-encoding transform on a regular RGB grid;
- spatial flat-field correction depends on image position `(x,y)` and therefore cannot be stored in an ordinary RGB-only 3D LUT.

This project makes those boundaries explicit.

## Pipeline

```mermaid
flowchart LR
    A["Chart encoded RGB"] --> B["Monotonic inverse tone curve"]
    B --> C["Approximate linear camera RGB"]
    C --> D["3x3 / 3x7 / 3x9 ridge color model"]
    D --> E["Source-illuminant XYZ"]
    E --> F["Bradford chromatic adaptation"]
    F --> G["Linear sRGB"]
    G --> H["sRGB OETF"]
    H --> I["Neutral-axis monotonic constraint"]
    I --> J["Sample 17^3 / 33^3 / 65^3 grid"]
    J --> K["Write and re-read .cube"]
    K --> L["Patch DeltaE00 + gray-axis validation"]
```

## Features

- Monotonic encoded-to-linear tone curves from measured gray-axis anchors.
- `3x3`, `3x7` and `3x9` camera RGB-to-XYZ models with ridge regularization.
- Bradford adaptation from the measured illuminant white to D65.
- Standard sRGB output encoding.
- Configurable neutral-axis neighborhood constrained to neutral, monotonic output.
- `.cube` writing in the standard blue-major, red-fastest row order.
- Trilinear `.cube` parsing and application for final-file validation.
- CIEDE2000 patch evaluation and 10001-point gray-axis diagnostics.
- Complete-capture leave-one-out validation when `capture_id` is present.
- A synthetic 33³ example LUT that runs without private data.

## Installation

```powershell
python -m pip install -e ".[dev]"
pytest
```

## Quick start

Patch CSV:

```text
capture_id,input_r,input_g,input_b,target_x,target_y,target_z
A,0.41,0.36,0.29,0.121,0.108,0.061
```

Tone-knot CSV:

```text
encoded,linear
0.0,0.0
0.18,0.012
0.50,0.180
1.0,1.0
```

Build a 33³ LUT:

```powershell
chart-lut-build build `
  --patches measured_patches.csv `
  --tone-knots tone_knots.csv `
  --model 3x9 `
  --ridge 0.001 `
  --source-white "0.9519,1,1.0663" `
  --destination-white "0.95047,1,1.08883" `
  --size 33 `
  --neutral-width-cells 1 `
  --output outputs/camera_log_to_srgb.cube
```

Outputs:

- `camera_log_to_srgb.cube`: the deployable LUT;
- `camera_log_to_srgb.model.json`: tone, color-model and white-point parameters;
- `camera_log_to_srgb.validation.csv`: one DeltaE00 value per input row;
- `camera_log_to_srgb.summary.json`: final-file metrics, gray-axis checks and capture-level validation.

## Synthetic example

```powershell
python examples/synthetic_demo.py
```

The included example generates three noisy captures from a known synthetic Log encoding, trains a `3x9` model and exports a 33³ LUT. The checked-in output is available at [examples/artifacts/synthetic_chart_trained.cube](examples/artifacts/synthetic_chart_trained.cube).

Current synthetic final-file result:

| Metric | Value |
|---|---:|
| Mean DeltaE00 | 0.045 |
| Maximum DeltaE00 | 0.154 |
| Reverse gray-axis steps | 0 |
| Maximum gray-axis channel spread | 0 |

Synthetic performance verifies implementation and interpolation; it is not a camera accuracy claim.

## Validation rules

1. Fit tone and color only in the measured exposure range.
2. Keep complete captures together during validation; do not randomly split patches from one frame.
3. Compare the re-read `.cube`, because grid interpolation and clipping can differ from the continuous model.
4. Inspect mean, P95 and maximum DeltaE00 instead of selecting a model from training mean alone.
5. Report clipping, neutral-axis monotonicity and the measured input range.
6. Apply spatial flat-field correction before this LUT and only for the geometry in which it was measured.

## Method boundary

This project produces an empirical display transform. It does not prove a manufacturer's internal OETF, ISP order or color matrix. A model fitted under one illuminant, exposure range and camera mode must not be described as universal without independent cross-illuminant and cross-exposure validation.

The original research progression was:

- V1: gray-axis tone interpolation + affine linear-sRGB color fit;
- V2: upstream one-dimensional vertical flat field + refitted tone and color model;
- V3: upstream per-channel 2D flat field + measured black anchor + `3x9` ridge model + neutral-axis constraint.

Only the reusable algorithm is published here. Device-specific V1/V2/V3 coefficients and source material remain outside the repository.

## License

MIT

