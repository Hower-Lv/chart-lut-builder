from __future__ import annotations

import numpy as np

D65_WHITE = np.asarray([0.95047, 1.0, 1.08883], dtype=np.float64)
SRGB_TO_XYZ = np.asarray(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
XYZ_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ)


def bradford_matrix(source_white: np.ndarray, destination_white: np.ndarray) -> np.ndarray:
    cone_matrix = np.asarray(
        [
            [0.8951, 0.2664, -0.1614],
            [-0.7502, 1.7135, 0.0367],
            [0.0389, -0.0685, 1.0296],
        ],
        dtype=np.float64,
    )
    source_cone = cone_matrix @ np.asarray(source_white, dtype=np.float64)
    destination_cone = cone_matrix @ np.asarray(destination_white, dtype=np.float64)
    return np.linalg.inv(cone_matrix) @ np.diag(destination_cone / source_cone) @ cone_matrix


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    values = np.asarray(linear, dtype=np.float64)
    return np.where(
        values <= 0.0031308, 12.92 * values, 1.055 * np.maximum(values, 0.0) ** (1 / 2.4) - 0.055
    )


def srgb_to_linear(encoded: np.ndarray) -> np.ndarray:
    values = np.asarray(encoded, dtype=np.float64)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def polynomial_features(rgb: np.ndarray, model: str = "3x9") -> tuple[np.ndarray, tuple[str, ...]]:
    values = np.asarray(rgb, dtype=np.float64)
    if values.shape[-1] != 3:
        raise ValueError("rgb must have a final dimension of 3")
    flat = values.reshape(-1, 3)
    red, green, blue = flat.T
    if model == "3x3":
        features = np.column_stack([red, green, blue])
        names = ("R", "G", "B")
    elif model == "3x7":
        features = np.column_stack(
            [red, green, blue, red * green, green * blue, blue * red, np.ones_like(red)]
        )
        names = ("R", "G", "B", "RG", "GB", "BR", "1")
    elif model == "3x9":
        features = np.column_stack(
            [red, green, blue, red * green, green * blue, blue * red, red**2, green**2, blue**2]
        )
        names = ("R", "G", "B", "RG", "GB", "BR", "R2", "G2", "B2")
    else:
        raise ValueError(f"unsupported color model: {model}")
    return features, names


def fit_color_model(
    linear_rgb: np.ndarray,
    target_xyz: np.ndarray,
    *,
    model: str = "3x9",
    ridge: float = 1e-3,
) -> tuple[np.ndarray, tuple[str, ...]]:
    features, names = polynomial_features(linear_rgb, model)
    target = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    if features.shape[0] != target.shape[0]:
        raise ValueError("linear_rgb and target_xyz must have the same number of rows")
    if ridge < 0:
        raise ValueError("ridge must be non-negative")
    if ridge == 0:
        coefficients, *_ = np.linalg.lstsq(features, target, rcond=None)
        return coefficients, names
    regularizer = np.eye(features.shape[1], dtype=np.float64) * ridge
    if names[-1] == "1":
        regularizer[-1, -1] = 0.0
    coefficients = np.linalg.solve(features.T @ features + regularizer, features.T @ target)
    return coefficients, names


def apply_color_model(linear_rgb: np.ndarray, coefficients: np.ndarray, model: str) -> np.ndarray:
    values = np.asarray(linear_rgb, dtype=np.float64)
    original_shape = values.shape[:-1] + (3,)
    features, _ = polynomial_features(values, model)
    return (features @ np.asarray(coefficients, dtype=np.float64)).reshape(original_shape)


def xyz_to_lab(xyz: np.ndarray, white: np.ndarray = D65_WHITE) -> np.ndarray:
    values = np.asarray(xyz, dtype=np.float64) / np.asarray(white, dtype=np.float64)
    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(values > epsilon, np.cbrt(values), (kappa * values + 16.0) / 116.0)
    output = np.empty_like(f)
    output[..., 0] = 116.0 * f[..., 1] - 16.0
    output[..., 1] = 500.0 * (f[..., 0] - f[..., 1])
    output[..., 2] = 200.0 * (f[..., 1] - f[..., 2])
    return output


def delta_e_2000(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    first = np.asarray(lab_a, dtype=np.float64)
    second = np.asarray(lab_b, dtype=np.float64)
    l1, a1, b1 = first[..., 0], first[..., 1], first[..., 2]
    l2, a2, b2 = second[..., 0], second[..., 1], second[..., 2]
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    c_bar = (c1 + c2) / 2.0
    g = 0.5 * (1.0 - np.sqrt(c_bar**7 / (c_bar**7 + 25.0**7)))
    a1_prime, a2_prime = (1.0 + g) * a1, (1.0 + g) * a2
    c1_prime, c2_prime = np.hypot(a1_prime, b1), np.hypot(a2_prime, b2)
    h1 = np.degrees(np.arctan2(b1, a1_prime)) % 360.0
    h2 = np.degrees(np.arctan2(b2, a2_prime)) % 360.0
    delta_h = np.where(h2 - h1 > 180.0, h2 - h1 - 360.0, h2 - h1)
    delta_h = np.where(delta_h < -180.0, delta_h + 360.0, delta_h)
    delta_h = np.where(c1_prime * c2_prime == 0.0, 0.0, delta_h)
    delta_l = l2 - l1
    delta_c = c2_prime - c1_prime
    delta_big_h = 2.0 * np.sqrt(c1_prime * c2_prime) * np.sin(np.radians(delta_h / 2.0))
    l_bar = (l1 + l2) / 2.0
    c_bar_prime = (c1_prime + c2_prime) / 2.0
    h_sum = h1 + h2
    h_difference = np.abs(h1 - h2)
    h_bar = np.where(
        c1_prime * c2_prime == 0.0,
        h_sum,
        np.where(
            h_difference <= 180.0,
            h_sum / 2.0,
            np.where(h_sum < 360.0, (h_sum + 360.0) / 2.0, (h_sum - 360.0) / 2.0),
        ),
    )
    t = 1.0 - 0.17 * np.cos(np.radians(h_bar - 30.0)) + 0.24 * np.cos(np.radians(2.0 * h_bar))
    t += 0.32 * np.cos(np.radians(3.0 * h_bar + 6.0)) - 0.20 * np.cos(
        np.radians(4.0 * h_bar - 63.0)
    )
    delta_theta = 30.0 * np.exp(-(((h_bar - 275.0) / 25.0) ** 2))
    r_c = 2.0 * np.sqrt(c_bar_prime**7 / (c_bar_prime**7 + 25.0**7))
    s_l = 1.0 + 0.015 * (l_bar - 50.0) ** 2 / np.sqrt(20.0 + (l_bar - 50.0) ** 2)
    s_c = 1.0 + 0.045 * c_bar_prime
    s_h = 1.0 + 0.015 * c_bar_prime * t
    r_t = -np.sin(np.radians(2.0 * delta_theta)) * r_c
    l_term, c_term, h_term = delta_l / s_l, delta_c / s_c, delta_big_h / s_h
    return np.sqrt(l_term**2 + c_term**2 + h_term**2 + r_t * c_term * h_term)
