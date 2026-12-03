from dataclasses import asdict, dataclass, field, replace
from numbers import Integral
from platform import machine, python_version, system
from statistics import median
from threading import Lock
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from .metrics import l2, quality, relative
from .problems import MatrixConfig, build_problem
from .solver import bicg_solve, solve

METHODS = ("CG", "BiCG")


STARTS = {"zero": "Нулевой вектор", "ones": "Единичные компоненты", "random": "Случайный вектор"}
SECTIONS = ("solution", "tolerance", "size", "conditioning", "tridiagonal")
BENCHMARK_LOCK = Lock()

# Отдельное исследование трёхдиагональной матрицы A = tridiag(1, -2, 1).
TRIDIAGONAL_SIZES = (20, 40, 80, 160, 320, 640, 1280)
TRIDIAGONAL_EPSILON = 1e-8
TRIDIAGONAL_MAX_ITER = 20000
AX_RHS = "b = Ax*"
ONES_RHS = "b = (1, …, 1)"


@dataclass(frozen=True)
class Experiment:
    matrix: MatrixConfig = field(default_factory=MatrixConfig)
    start: str = "zero"
    epsilon: float = 1e-8
    max_iter: int = 5000
    repeats: int = 3
    sizes: tuple[int, ...] = (100, 400, 1600, 3600, 6400, 10000)
    tolerances: tuple[float, ...] = (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
    kappas: tuple[float, ...] = (10.0, 100.0, 1000.0, 10000.0)


@dataclass(frozen=True)
class Study:
    section: str
    config: Experiment
    tables: dict[str, pd.DataFrame]
    matrices: dict[str, csr_matrix] = field(default_factory=dict)


def _initial(problem, start):
    if start == "zero":
        return np.zeros_like(problem.b)
    if start == "ones":
        return np.ones_like(problem.b)
    return np.random.default_rng([problem.config.seed, 1]).standard_normal(problem.config.n)


def _description(problem, config):
    matrix = problem.matrix
    return {
        **asdict(problem.config),
        "kappa": problem.kappa,
        "lambda_min": problem.lambda_min,
        "lambda_max": problem.lambda_max,
        "symmetry_defect": problem.symmetry_defect,
        "nnz": matrix.nnz,
        "density": matrix.nnz / problem.config.n**2,
        "csr_bytes": matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes,
        "start": config.start, "epsilon": config.epsilon, "max_iter": config.max_iter,
        "repeats": config.repeats,
    }


def _measure(problem, config, initial, trace, method="CG"):
    def run(observe=None):
        if method == "BiCG":
            return bicg_solve(problem.matrix, problem.b, x0=initial, epsilon=config.epsilon,
                              max_iter=config.max_iter, observe=observe)
        return solve(problem.matrix, problem.b, x0=initial, epsilon=config.epsilon,
                     max_iter=config.max_iter, observe=observe)

    run()
    elapsed = []
    for _ in range(config.repeats):
        before = perf_counter()
        result = run()
        elapsed.append(perf_counter() - before)
    trajectory = []
    x, iterations, status, detail = result.x, result.iterations, result.status, result.detail
    metrics = quality(problem.matrix, problem.b, x, problem.exact)
    if trace:
        exact_norm = l2(problem.exact)

        def observe(iteration, point, rho):
            trajectory.append({
                "iteration": iteration, "relative_residual": rho,
                "relative_error": relative(l2(point - problem.exact), exact_norm),
            })

        run(observe)
    summary = {
        "status": status, "detail": detail, "iterations": iterations,
        "seconds": median(elapsed), "seconds_min": min(elapsed), "seconds_max": max(elapsed),
        **metrics,
    }
    return x, summary, trajectory, elapsed


def _validate(section, config):
    if section not in SECTIONS or config.start not in STARTS:
        raise ValueError("Неизвестный режим или начальное приближение")
    if (not isinstance(config.repeats, Integral) or config.repeats < 1
            or not isinstance(config.max_iter, Integral) or config.max_iter < 1
            or not np.isfinite(config.epsilon) or config.epsilon <= 0):
        raise ValueError("Проверьте точность, лимит итераций и число замеров")
    series = {"size": config.sizes, "tolerance": config.tolerances, "conditioning": config.kappas}
    if section in series and len(set(series[section])) < 2:
        raise ValueError("Для серии нужны не менее двух различных значений")


def _cases(section, config):
    if section == "size":
        for n in sorted(set(config.sizes)):
            yield replace(config, matrix=replace(config.matrix, n=n))
    elif section == "tolerance":
        for epsilon in sorted(set(config.tolerances), reverse=True):
            yield replace(config, epsilon=epsilon)
    elif section == "conditioning":
        for kappa in sorted(set(config.kappas)):
            matrix = replace(config.matrix, family="controlled", kappa=kappa, shift=0.0)
            yield replace(config, matrix=matrix)
    else:
        yield config


def _ones_exact(n):
    """Точное решение SPD-системы B x = (1, …, 1) для B = tridiag(-1, 2, 1)."""
    index = np.arange(1, n + 1, dtype=float)
    return index * (n + 1 - index) / 2


def run_study(section, config):
    _validate(section, config)
    summaries, history, timings = [], [], []
    tables = {}
    matrices = {}
    trace = section in ("solution", "conditioning")
    # BLAS thread limits apply to the whole process, including other Streamlit sessions.
    with BENCHMARK_LOCK, threadpool_limits(limits=1, user_api="blas"):
        if section == "tridiagonal":
            for n in TRIDIAGONAL_SIZES:
                case = replace(config, matrix=replace(config.matrix, family="tridiagonal", n=n, shift=0.0, seed=42),
                               start="zero", epsilon=TRIDIAGONAL_EPSILON, max_iter=TRIDIAGONAL_MAX_ITER)
                problem = build_problem(case.matrix)
                variants = (
                    (AX_RHS, problem),
                    (ONES_RHS, replace(problem, b=np.ones_like(problem.b), exact=_ones_exact(n))),
                )
                for rhs, variant in variants:
                    initial = _initial(variant, case.start)
                    metadata = _description(variant, case)
                    for method in METHODS:
                        x, summary, trajectory, elapsed = _measure(variant, case, initial, trace, method)
                        summaries.append({**metadata, **summary, "rhs": rhs, "method": method})
        else:
            for case in _cases(section, config):
                problem = build_problem(case.matrix)
                initial = _initial(problem, case.start)
                metadata = _description(problem, case)
                if section == "solution":
                    matrices[problem.config.family] = problem.matrix
                x, summary, trajectory, elapsed = _measure(problem, case, initial, trace)
                summaries.append({**metadata, **summary})
                labels = dict(metadata)
                history.extend({**labels, **step} for step in trajectory)
                timings.extend({**labels, "repeat": i, "seconds": seconds}
                               for i, seconds in enumerate(elapsed, 1))
                if section == "solution":
                    tables["values"] = pd.DataFrame({
                        "index": np.arange(1, case.matrix.n + 1), "x": x,
                        "x_exact": problem.exact, "b": problem.b, "x0": initial,
                        "residual": problem.b - problem.matrix @ x,
                        "absolute_error": np.abs(x - problem.exact),
                    })
    tables["summary"] = pd.DataFrame(summaries)
    tables["timings"] = pd.DataFrame(timings)
    if history:
        tables["history"] = pd.DataFrame(history)
    return Study(section, config, tables, matrices)


def manifest(config, sections):
    return {
        "config": asdict(config), "sections": list(sections),
        "environment": {
            "python": python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "system": system(), "arch": machine(), "blas_threads": 1,
        },
    }


def restore(data):
    options = dict(data["config"])
    options["matrix"] = MatrixConfig(**options["matrix"])
    for name in ("sizes", "tolerances", "kappas"):
        options[name] = tuple(options[name])
    return Experiment(**options), tuple(data["sections"])
