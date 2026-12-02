from dataclasses import dataclass
from math import isqrt, pi
from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, kronsum


FAMILIES = {
    "controlled": "Заданная обусловленность",
    "tridiagonal": "Трёхдиагональная",
    "poisson": "Двумерный Пуассон",
}


@dataclass(frozen=True)
class MatrixConfig:
    family: str = "controlled"
    n: int = 1024
    kappa: float = 10000.0
    shift: float = 0.0
    seed: int = 42


@dataclass(frozen=True)
class Problem:
    config: MatrixConfig
    matrix: csr_matrix
    b: np.ndarray
    exact: np.ndarray
    lambda_min: float
    lambda_max: float
    jacobi_kappa: float
    symmetry_defect: float

    @property
    def kappa(self):
        return self.lambda_max / self.lambda_min


def _laplacian_1d(n):
    return diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")


def _endpoints(n):
    angle = pi / (2 * (n + 1))
    return 4 * np.sin(angle)**2, 4 * np.cos(angle)**2


def _controlled(n, kappa, rng):
    eigenvalues = rng.permutation(np.geomspace(1.0, kappa, n))
    pairs = n // 2
    first, second = eigenvalues[:2 * pairs].reshape(-1, 2).T
    c, s = np.cos(0.18), np.sin(0.18)
    diagonal = eigenvalues.copy()
    diagonal[:2 * pairs:2] = c**2 * first + s**2 * second
    diagonal[1:2 * pairs:2] = s**2 * first + c**2 * second
    coupling = c * s * (first - second)
    off_diagonal = np.zeros(n - 1)
    off_diagonal[:2 * pairs - 1:2] = coupling
    correlations = np.abs(coupling) / np.sqrt(diagonal[:2 * pairs:2] * diagonal[1:2 * pairs:2])
    largest = float(np.max(correlations))
    matrix = diags([off_diagonal, diagonal, off_diagonal], [-1, 0, 1], format="csr")
    return matrix, (1.0, kappa), (1 + largest) / (1 - largest)


def build_problem(config):
    n, family = config.n, config.family
    if not isinstance(n, Integral) or n < 2 or family not in FAMILIES:
        raise ValueError("Выберите семейство матриц и размерность n ≥ 2")
    if not isinstance(config.seed, Integral) or config.seed < 0:
        raise ValueError("Seed должен быть неотрицательным целым числом")
    if not np.isfinite(config.shift) or config.shift < 0:
        raise ValueError("Диагональный сдвиг должен быть конечным и неотрицательным")
    if not np.isfinite(config.kappa) or not 1 <= config.kappa <= 1e10:
        raise ValueError("Задайте 1 ≤ κ₂ ≤ 10¹⁰ для экспериментов в float64")

    rng = np.random.default_rng(config.seed)
    exact = rng.standard_normal(n)
    if family == "controlled":
        matrix, (minimum, maximum), jacobi_kappa = _controlled(n, config.kappa, rng)
    else:
        if family == "poisson":
            side = isqrt(n)
            if side**2 != n:
                raise ValueError("Для Пуассона n должно быть квадратом числа внутренних узлов по оси")
            matrix = kronsum(_laplacian_1d(side), _laplacian_1d(side), format="csr")
            minimum, maximum = (2 * endpoint for endpoint in _endpoints(side))
        else:
            matrix = _laplacian_1d(n)
            minimum, maximum = _endpoints(n)
        if config.shift:
            matrix = matrix + config.shift * eye(n, format="csr")
            minimum += config.shift
            maximum += config.shift
        jacobi_kappa = maximum / minimum

    matrix.eliminate_zeros()
    difference = matrix - matrix.T
    defect = float(np.max(np.abs(difference.data), initial=0))
    if defect > 0 or not np.isfinite(matrix.data).all() or not 0 < minimum <= maximum:
        raise ArithmeticError("Проверка свойств построенной матрицы завершилась ошибкой")
    return Problem(config, matrix, matrix @ exact, exact, minimum, maximum, jacobi_kappa, defect)
