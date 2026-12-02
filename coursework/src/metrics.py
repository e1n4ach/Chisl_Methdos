import numpy as np
from scipy.linalg import norm


def l2(vector):
    return float(norm(vector, check_finite=False))


def relative(value, scale):
    if scale == 0:
        return 0.0 if value == 0 else float("inf")
    return value / scale


def quality(matrix, b, x, exact):
    residual = l2(b - matrix @ x)
    error = l2(x - exact)
    return {
        "absolute_residual": residual,
        "relative_residual": relative(residual, l2(b)),
        "absolute_error": error,
        "relative_error": relative(error, l2(exact)),
    }
