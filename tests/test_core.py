import numpy as np

from chart_lut_builder import (
    D65_WHITE,
    ToneCurve,
    apply_cube_lut,
    build_model,
    read_cube_lut,
)


def test_tone_curve_is_monotonic() -> None:
    curve = ToneCurve.from_samples(np.array([0.5, 0.0, 1.0, 0.5]), np.array([0.2, 0.0, 0.9, 0.1]))
    assert np.all(np.diff(curve.linear) >= 0)
    np.testing.assert_allclose(curve.decode(np.array([0.0, 0.5, 1.0])), [0.0, 0.15, 0.9])


def test_cube_round_trip_and_neutral_axis(tmp_path) -> None:
    curve = ToneCurve(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    rgb = np.array([[0.1, 0.3, 0.8], [0.8, 0.7, 0.2], [0.5, 0.5, 0.5]])
    target = rgb @ np.array(
        [
            [0.4124564, 0.2126729, 0.0193339],
            [0.3575761, 0.7151522, 0.1191920],
            [0.1804375, 0.0721750, 0.9503041],
        ]
    )
    model = build_model(
        rgb,
        target,
        curve,
        color_model="3x3",
        ridge=0.0,
        source_white=D65_WHITE,
        destination_white=D65_WHITE,
        lut_size=9,
        neutral_width_cells=1,
    )
    path = tmp_path / "test.cube"
    model.write_cube(str(path))
    lut = read_cube_lut(path)
    restored = apply_cube_lut(rgb, lut)
    assert restored.shape == rgb.shape
    assert np.all(np.isfinite(restored))
    assert np.allclose(restored[2, 0], restored[2, 1], atol=1e-8)
    assert np.allclose(restored[2, 1], restored[2, 2], atol=1e-8)
