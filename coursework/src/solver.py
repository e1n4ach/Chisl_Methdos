from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.sparse import issparse

from .metrics import l2, relative


@dataclass(frozen=True)
class Solution:
    x: np.ndarray
    iterations: int
    status: str
    relative_residual: float
    detail: str = ""


def _prepared(matrix, b, x0, epsilon, max_iter):
    if not issparse(matrix) or matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("Требуется непустая квадратная разреженная матрица")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Точность должна быть положительным конечным числом")
    if not isinstance(max_iter, Integral) or max_iter < 0:
        raise ValueError("Лимит должен быть целым неотрицательным числом")
    if np.issubdtype(matrix.dtype, np.complexfloating) or np.iscomplexobj(b) or np.iscomplexobj(x0):
        raise ValueError("Поддерживаются вещественные системы")
    matrix = matrix.tocsr().astype(np.float64, copy=False)
    b = np.asarray(b, dtype=float)
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=float, copy=True)
    if b.shape != (matrix.shape[0],) or x.shape != b.shape:
        raise ValueError("Размеры A, b и x₀ не согласованы")
    if not all(np.isfinite(values).all() for values in (matrix.data, b, x)):
        raise ValueError("Входные данные должны быть конечными")
    return matrix, b, x


def solve(matrix, b, *, x0=None, epsilon=1e-8, max_iter=5000, observe=None):
    """Solve a real SPD system with the conjugate gradient method. observe(k, x, rho) receives the true residual norm ratio."""
    matrix, b, x = _prepared(matrix, b, x0, epsilon, max_iter)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        return _iterate(matrix, b, x, epsilon, max_iter, observe)


def bicg_solve(matrix, b, *, x0=None, epsilon=1e-8, max_iter=5000, observe=None):
    """Solve a real nonsingular system with the biconjugate gradient method.

    The shadow residual starts as a copy of r₀. Positive definiteness is not required.
    observe(k, x, rho) receives the true residual norm ratio.
    """
    matrix, b, x = _prepared(matrix, b, x0, epsilon, max_iter)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        return _bicg_iterate(matrix, b, x, epsilon, max_iter, observe)


def _bicg_iterate(matrix, b, x, epsilon, max_iter, observe):
    scale = l2(b)
    if scale == 0:
        x.fill(0)
        if observe is not None:
            observe(0, x, 0.0)
        return Solution(x, 0, "converged", 0.0, "Однородная система, x = 0")

    residual = b - matrix @ x
    shadow = residual.copy()
    rho = relative(l2(residual), scale) if np.isfinite(scale) else float("inf")
    if observe is not None:
        observe(0, x, rho)
    if not np.isfinite(scale) or not np.isfinite(rho):
        return Solution(x, 0, "breakdown", rho, "Переполнение начальной нормы")
    if rho <= epsilon:
        return Solution(x, 0, "converged", rho)
    if max_iter == 0:
        return Solution(x, 0, "max_iter", rho)

    product = np.dot(shadow, residual)
    direction = residual
    shadow_direction = shadow
    completed = 0
    detail = ""
    for iteration in range(1, max_iter + 1):
        if not np.isfinite(product) or product == 0:
            detail = "Скалярное произведение тень-невязки и невязки нулевое или неконечное"
            break
        image = matrix @ direction
        curvature = np.dot(shadow_direction, image)
        if not np.isfinite(curvature) or curvature == 0:
            detail = "Кривизна p̃ᵀAp нулевая или неконечна"
            break
        alpha = product / curvature
        candidate = x + alpha * direction
        next_residual = residual - alpha * image
        next_shadow = shadow - alpha * (matrix.T @ shadow_direction)
        if not np.isfinite(candidate).all() or not np.isfinite(next_residual).all() \
                or not np.isfinite(next_shadow).all():
            detail = "Переполнение при обновлении"
            break
        x, residual, shadow, completed = candidate, next_residual, next_shadow, iteration
        recursive_rho = l2(residual) / scale
        verify = recursive_rho <= epsilon
        if verify or observe is not None:
            true_residual = b - matrix @ x
            rho = l2(true_residual) / scale
            if observe is not None:
                observe(iteration, x, rho)
            if not np.isfinite(rho):
                detail = "Истинная невязка неконечна"
                break
        if verify:
            if rho <= epsilon:
                return Solution(x, completed, "converged", rho)
            # The recursively updated residuals lost accuracy. Restart both from b - A @ x.
            residual = true_residual
            shadow = true_residual
        if iteration == max_iter:
            break
        next_product = np.dot(shadow, residual)
        if verify:
            direction = residual
            shadow_direction = shadow
        else:
            beta = next_product / product
            direction = residual + beta * direction
            shadow_direction = shadow + beta * shadow_direction
        product = next_product

    rho = l2(b - matrix @ x) / scale
    if np.isfinite(rho) and rho <= epsilon:
        return Solution(x, completed, "converged", rho)
    if not np.isfinite(rho) and not detail:
        detail = "Итоговая невязка неконечна"
    return Solution(x, completed, "breakdown" if detail else "max_iter", rho, detail)


def _iterate(matrix, b, x, epsilon, max_iter, observe):
    scale = l2(b)
    if scale == 0:
        x.fill(0)
        if observe is not None:
            observe(0, x, 0.0)
        return Solution(x, 0, "converged", 0.0, "Однородная система, x = 0")

    residual = b - matrix @ x
    rho = relative(l2(residual), scale) if np.isfinite(scale) else float("inf")
    if observe is not None:
        observe(0, x, rho)
    if not np.isfinite(scale) or not np.isfinite(rho):
        return Solution(x, 0, "breakdown", rho, "Переполнение начальной нормы")
    if rho <= epsilon:
        return Solution(x, 0, "converged", rho)
    if max_iter == 0:
        return Solution(x, 0, "max_iter", rho)

    product = np.dot(residual, residual)
    direction = residual
    completed = 0
    detail = ""
    for iteration in range(1, max_iter + 1):
        if not np.isfinite(product) or product <= 0:
            detail = "Скалярное произведение невязки неположительно или неконечно"
            break
        image = matrix @ direction
        curvature = np.dot(direction, image)
        if not np.isfinite(curvature) or curvature <= 0:
            detail = "Кривизна pᵀAp неположительна или неконечна"
            break
        alpha = product / curvature
        candidate = x + alpha * direction
        next_residual = residual - alpha * image
        if alpha <= 0 or not np.isfinite(candidate).all() or not np.isfinite(next_residual).all():
            detail = "Некорректный шаг α или переполнение при обновлении"
            break
        x, residual, completed = candidate, next_residual, iteration
        recursive_rho = l2(residual) / scale
        verify = recursive_rho <= epsilon
        if verify or observe is not None:
            true_residual = b - matrix @ x
            rho = l2(true_residual) / scale
            if observe is not None:
                observe(iteration, x, rho)
            if not np.isfinite(rho):
                detail = "Истинная невязка неконечна"
                break
        if verify:
            if rho <= epsilon:
                return Solution(x, completed, "converged", rho)
            # The recursively updated residual lost accuracy. Restart with b - A @ x.
            residual = true_residual
        if iteration == max_iter:
            break
        next_product = np.dot(residual, residual)
        if verify:
            direction = residual
        else:
            beta = next_product / product
            direction = residual + beta * direction
        product = next_product

    rho = l2(b - matrix @ x) / scale
    if np.isfinite(rho) and rho <= epsilon:
        return Solution(x, completed, "converged", rho)
    if not np.isfinite(rho) and not detail:
        detail = "Итоговая невязка неконечна"
    return Solution(x, completed, "breakdown" if detail else "max_iter", rho, detail)
