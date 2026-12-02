from dataclasses import asdict, dataclass, field, replace
from math import isqrt
from numbers import Integral
from platform import machine, python_version, system
from statistics import median
from threading import Lock
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
from scipy.sparse.linalg import cg as scipy_cg
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from .metrics import l2, quality, relative
from .problems import MatrixConfig, build_problem
from .solver import solve


STARTS = {"zero": "Нулевой вектор", "ones": "Единичные компоненты", "random": "Случайный вектор"}
SECTIONS = ("solution", "comparison", "comparison_pair", "tolerance", "size", "conditioning")
METHODS = ("CG", "PCG")
COMPARISONS = ("comparison", "comparison_pair")
BENCHMARK_LOCK = Lock()


@dataclass(frozen=True)
class Experiment:
    matrix: MatrixConfig = field(default_factory=MatrixConfig)
    method: str = "CG"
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


def comparison_dimension(n):
    if not isinstance(n, Integral) or n < 2:
        raise ValueError("Для сравнения требуется целая размерность n ≥ 2")
    side = max(2, isqrt(n))
    return min((side**2, (side + 1)**2), key=lambda size: abs(n - size))


def comparison_cases(study):
    if study.section == "comparison":
        yield "", study
        return
    for family, matrix in study.matrices.items():
        tables = {name: table.loc[table.family == family] for name, table in study.tables.items()}
        yield f"{family}_", replace(study, section="comparison", tables=tables, matrices={family: matrix})


def _initial(problem, start):
    if start == "zero":
        return np.zeros_like(problem.b)
    if start == "ones":
        return np.ones_like(problem.b)
    return np.random.default_rng([problem.config.seed, 1]).standard_normal(problem.config.n)


def _scipy_solve(problem, config, initial):
    iterations = 0

    def count(_):
        nonlocal iterations
        iterations += 1

    x, info = scipy_cg(
        problem.matrix, problem.b, x0=initial, rtol=config.epsilon, atol=0,
        maxiter=config.max_iter, callback=count,
    )
    return x, iterations, info


def _description(problem, config):
    matrix = problem.matrix
    return {
        **asdict(problem.config),
        "kappa": problem.kappa,
        "lambda_min": problem.lambda_min,
        "lambda_max": problem.lambda_max,
        "jacobi_kappa": problem.jacobi_kappa,
        "symmetry_defect": problem.symmetry_defect,
        "nnz": matrix.nnz,
        "density": matrix.nnz / problem.config.n**2,
        "csr_bytes": matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes,
        "start": config.start, "epsilon": config.epsilon, "max_iter": config.max_iter,
        "repeats": config.repeats,
    }


def _measure(problem, config, initial, method, trace):
    reference = method == "SciPy CG"

    def run(observe=None):
        if reference:
            return _scipy_solve(problem, config, initial)
        return solve(problem.matrix, problem.b, method=method, x0=initial,
                     epsilon=config.epsilon, max_iter=config.max_iter, observe=observe)

    run()
    elapsed = []
    for _ in range(config.repeats):
        before = perf_counter()
        result = run()
        elapsed.append(perf_counter() - before)
    trajectory = []
    if reference:
        x, iterations, info = result
        metrics = quality(problem.matrix, problem.b, x, problem.exact)
        status = "converged" if metrics["relative_residual"] <= config.epsilon else "max_iter"
        detail = f"SciPy info = {info}"
        if info < 0 or not np.isfinite(metrics["relative_residual"]):
            status = "breakdown"
        elif info == 0 and status != "converged":
            status = "criterion_mismatch"
    else:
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
        "method": method, "status": status, "detail": detail, "iterations": iterations,
        "seconds": median(elapsed), "seconds_min": min(elapsed), "seconds_max": max(elapsed),
        **metrics,
    }
    return x, summary, trajectory, elapsed


def _validate(section, config):
    if section not in SECTIONS or config.start not in STARTS or config.method not in METHODS:
        raise ValueError("Неизвестный режим, метод или начальное приближение")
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
            yield replace(config, matrix=replace(config.matrix, n=n)), METHODS
    elif section == "tolerance":
        for epsilon in sorted(set(config.tolerances), reverse=True):
            yield replace(config, epsilon=epsilon), METHODS
    elif section == "conditioning":
        for kappa in sorted(set(config.kappas)):
            matrix = replace(config.matrix, family="controlled", kappa=kappa, shift=0.0)
            yield replace(config, matrix=matrix), METHODS
    elif section == "comparison":
        yield config, (*METHODS, "SciPy CG")
    elif section == "comparison_pair":
        n = comparison_dimension(config.matrix.n)
        for family in ("controlled", "poisson"):
            shift = config.matrix.shift if family == "poisson" else 0.0
            matrix = replace(config.matrix, n=n, family=family, shift=shift)
            yield replace(config, matrix=matrix), (*METHODS, "SciPy CG")
    else:
        yield config, (config.method,)


def run_study(section, config):
    _validate(section, config)
    summaries, history, timings = [], [], []
    tables = {}
    matrices = {}
    trace = section in ("solution", "conditioning", *COMPARISONS)
    # BLAS thread limits apply to the whole process, including other Streamlit sessions.
    with BENCHMARK_LOCK, threadpool_limits(limits=1, user_api="blas"):
        for case, methods in _cases(section, config):
            problem = build_problem(case.matrix)
            initial = _initial(problem, case.start)
            metadata = _description(problem, case)
            solutions = {}
            case_rows = []
            if section in ("solution", *COMPARISONS):
                matrices[case.matrix.family] = problem.matrix
            for method in methods:
                x, summary, trajectory, elapsed = _measure(problem, case, initial, method, trace)
                case_rows.append({**metadata, **summary})
                if section in COMPARISONS:
                    solutions[method] = x
                labels = {**metadata, "method": method}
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
            if section in COMPARISONS:
                reference = solutions["SciPy CG"]
                norm_reference = l2(reference)
                for row in case_rows:
                    row["relative_gap_to_scipy"] = relative(
                        l2(solutions[row["method"]] - reference), norm_reference
                    )
            summaries.extend(case_rows)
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
