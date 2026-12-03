from math import isqrt
from textwrap import fill

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator

from .problems import FAMILIES
from .experiments import STARTS


COLOR = "#006A73"
COLORS = ("#006A73", "#A74D22", "#564D99", "#3B7136", "#9B3D69", "#596471",
          "#962E30", "#2D6BA6", "#90702B", "#424A43")
FAILED_COLOR = "#922238"
RESIDUAL = "Относительная невязка ‖b − Axₖ‖₂ / ‖b‖₂"
ERROR = "Относительная ошибка ‖xₖ − x*‖₂ / ‖x*‖₂"


def _caption(study):
    rows = study.tables["summary"]
    row = rows.iloc[0]
    spread = study.section in ("size", "tridiagonal")
    parts = [FAMILIES[row.family], f"n = {row.n:,}".replace(",", " ") if not spread else
             f"n от {rows.n.min()} до {rows.n.max()}"]
    if study.section != "conditioning" and (not spread or row.family == "controlled"):
        parts.append(f"κ₂ = {row.kappa:.4g}")
    if row.family == "poisson":
        parts.append(f"сдвиг = {row['shift']:.4g}")
        if study.section != "size":
            side = isqrt(row.n)
            parts.append(f"сетка {side} × {side}")
    parts.append(f"ε = {row.epsilon:.4g}" if study.section != "tolerance" else
                 f"ε от {rows.epsilon.min():.4g} до {rows.epsilon.max():.4g}")
    parts.extend((f"x₀: {STARTS[row.start].lower()}", f"seed = {row.seed}", f"лимит = {row.max_iter}"))
    return fill(" · ".join(parts), 70)


def _figure(study, title, *, columns=1, extra=""):
    figure = Figure(figsize=(8.6 if columns == 1 else 11.6, 5.3), facecolor="white", layout="constrained")
    figure.suptitle(f"{title}\n{_caption(study)}{extra}", fontsize=12, color="#15283A",
                    linespacing=1.5)
    return figure, figure.subplots(1, columns)


def _axes(axis, x_label, y_label, *, log_y=False, integer_x=False):
    axis.set(xlabel=x_label, ylabel=y_label)
    axis.set_facecolor("#F8FAFC")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(color="#D5DFE8", linewidth=0.7)
    axis.set_axisbelow(True)
    if log_y:
        axis.set_yscale("log")
        axis.yaxis.set_major_locator(LogLocator(numticks=10))
    if integer_x:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))


def _legend(axis, columns=1):
    axis.legend(fontsize=9, ncols=columns, framealpha=0.96, edgecolor="#D5DFE8")


def _positive(series):
    return series.where((series > 0) & np.isfinite(series))


def _note_empty_log(axis, series):
    if _positive(series).isna().all():
        axis.text(0.5, 0.5, "На логарифмической шкале видны только\nположительные конечные значения",
                  transform=axis.transAxes, ha="center", va="center", color="#475569", fontsize=9)


def _structure(study):
    family, csr = next(iter(study.matrices.items()))
    matrix = csr.tocoo()
    n = matrix.shape[0]
    fragment = min(n, isqrt(n) + 4 if family == "poisson" else 16)
    figure, (full, zoom) = _figure(study, "Структура разреженной матрицы", columns=2)
    mask = (matrix.row < fragment) & (matrix.col < fragment)
    for axis, rows, cols, size, limit, title in (
        (full, matrix.row, matrix.col, 2, n, f"Вся матрица · nnz = {matrix.nnz:,}".replace(",", " ")),
        (zoom, matrix.row[mask], matrix.col[mask], 15, fragment, f"Строки и столбцы 1–{fragment}"),
    ):
        axis.scatter(cols + 1, rows + 1, s=size, color=COLOR, linewidths=0, label="Ненулевые элементы")
        axis.set(title=title, aspect="equal", xlim=(0.5, limit + 0.5), ylim=(limit + 0.5, 0.5))
        _axes(axis, "Индекс столбца", "Индекс строки", integer_x=True)
        _legend(axis)
    return figure


def _history(study, title, metric, y_label):
    figure, axis = _figure(study, title)
    rows = study.tables["history"]
    colors = {value: COLORS[index % len(COLORS)] for index, value in enumerate(rows.kappa.unique())}
    conditioning = study.section == "conditioning"
    for kappa, group in rows.groupby("kappa", sort=False):
        color = colors[kappa] if conditioning else COLOR
        label = f"κ₂ = {kappa:.4g}" if conditioning else None
        axis.plot(group.iteration, _positive(group[metric]), color=color,
                  label=label, linewidth=1.55, marker="o" if len(group) < 3 else None, markersize=4)
    _axes(axis, "Итерация k", y_label, log_y=True, integer_x=True)
    if metric == "relative_residual":
        axis.axhline(study.config.epsilon, color="#475569", linestyle=":", label="Порог ε")
    else:
        _note_empty_log(axis, rows[metric])
    if conditioning:
        _legend(axis, columns=min(3, (len(colors) + 1) // 2))
    return figure


def _sweep(axis, rows, x, y, x_label, y_label, *, log_y=False):
    _axes(axis, x_label, y_label, log_y=log_y)
    values = _positive(rows[y]) if log_y else rows[y]
    axis.plot(rows[x], values, marker="o", markersize=4, color=COLOR)
    if y == "seconds":
        spread = np.vstack((values - rows.seconds_min, rows.seconds_max - values))
        axis.errorbar(rows[x], values, yerr=spread, fmt="none", ecolor=COLOR,
                      capsize=3, linewidth=1.1, alpha=0.75)
    failed = rows.status != "converged"
    if failed.any():
        axis.scatter(rows[x][failed], values[failed], color=FAILED_COLOR, marker="x",
                     zorder=4, s=62, label="Порог не достигнут")
        _legend(axis)
    axis.set_xscale("log")
    if x == "n":
        sizes = sorted(rows[x].unique())
        if len(sizes) <= 6 and all(right / left >= 1.25 for left, right in zip(sizes, sizes[1:])):
            axis.set_xticks(sizes)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " ")))
        axis.xaxis.set_minor_locator(NullLocator())
    if log_y:
        _note_empty_log(axis, rows[y])


def _tridiagonal(study, title, extra, methods):
    figure, axis = _figure(study, title, extra=extra)
    rows = study.tables["summary"]
    rows = rows.loc[rows.method.isin(methods)]
    styles = {"CG": "-", "BiCG": "--"}
    for color, (rhs, rhs_group) in zip(COLORS, rows.groupby("rhs", sort=False)):
        for method, group in rhs_group.groupby("method", sort=False):
            axis.plot(group.n, group.iterations, styles.get(method, "-"), marker="o", markersize=4,
                      color=color, label=f"{method} · {rhs}")
    _axes(axis, "Размерность n", "Количество итераций", integer_x=True)
    _legend(axis)
    return figure


def figures(study):
    rows = study.tables["summary"]
    if study.section == "solution":
        return {
            "sparsity": _structure(study),
            "residual": _history(study, "Невязка по итерациям", "relative_residual", RESIDUAL),
            "error": _history(study, "Фактическая ошибка по итерациям", "relative_error", ERROR),
        }
    if study.section == "tridiagonal":
        return {
            "tridiagonal_size": _tridiagonal(
                study, "Итерации CG и BiCG от размерности трёхдиагональной матрицы",
                "\nМатрица A = tridiag(1, −2, 1): CG решает эквивалентную систему с B = −A, "
                "BiCG работает с B напрямую", ("CG", "BiCG")),
            "tridiagonal_bicg": _tridiagonal(
                study, "Итерации BiCG от размерности трёхдиагональной матрицы",
                "\nМатрица A = tridiag(1, −2, 1), BiCG не требует положительной определённости",
                ("BiCG",)),
        }
    if study.section == "conditioning":
        return {"conditioning": _history(study, "Влияние обусловленности на сходимость",
                                          "relative_residual", RESIDUAL)}
    if study.section == "tolerance":
        figure, axes = _figure(study, "Влияние порога остановки на итерации и ошибку", columns=2)
        _sweep(axes[0], rows, "epsilon", "iterations", "Порог ε", "Количество итераций")
        _sweep(axes[1], rows, "epsilon", "relative_error", "Порог ε", "Итоговая относительная ошибка", log_y=True)
        for axis in axes:
            axis.invert_xaxis()
        return {"tolerance": figure}
    iterations, axis = _figure(study, "Количество итераций от размерности")
    _sweep(axis, rows, "n", "iterations", "Размерность n", "Количество итераций")
    timing, axis = _figure(study, "Время решения от размерности",
                           extra=f"\nМедиана и диапазон {study.config.repeats} замеров после прогрева")
    _sweep(axis, rows, "n", "seconds", "Размерность n", "Время решения, с", log_y=True)
    return {"size_iterations": iterations, "size_time": timing}
