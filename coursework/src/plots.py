from math import isqrt
from textwrap import fill

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator

from .experiments import COMPARISONS, STARTS, comparison_cases
from .problems import FAMILIES


COLORS = ("#006A73", "#A74D22", "#564D99", "#3B7136", "#9B3D69", "#596471",
          "#962E30", "#2D6BA6", "#90702B", "#424A43")
STYLES = {"CG": "-", "PCG": "--"}
RESIDUAL = "Относительная невязка ‖b − Axₖ‖₂ / ‖b‖₂"
ERROR = "Относительная ошибка ‖xₖ − x*‖₂ / ‖x*‖₂"


def _caption(study):
    rows = study.tables["summary"]
    row = rows.iloc[0]
    parts = [FAMILIES[row.family], f"n = {row.n:,}".replace(",", " ") if study.section != "size" else
             f"n от {rows.n.min()} до {rows.n.max()}"]
    if study.section != "conditioning" and (study.section != "size" or row.family == "controlled"):
        parts.append(f"κ₂ = {row.kappa:.4g}")
    if row.family != "controlled":
        parts.append(f"сдвиг = {row['shift']:.4g}")
        if row.family == "poisson" and study.section != "size":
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
        axis.scatter(cols + 1, rows + 1, s=size, color=COLORS[0], linewidths=0, label="Ненулевые элементы")
        axis.set(title=title, aspect="equal", xlim=(0.5, limit + 0.5), ylim=(limit + 0.5, 0.5))
        _axes(axis, "Индекс столбца", "Индекс строки", integer_x=True)
        _legend(axis)
    return figure


def _history(study, title, metric, y_label):
    figure, axis = _figure(study, title)
    rows = study.tables["history"]
    colors = {value: COLORS[index % len(COLORS)] for index, value in enumerate(rows.kappa.unique())}
    conditioning = study.section == "conditioning"
    for (kappa, method), group in rows.groupby(["kappa", "method"], sort=False):
        color = colors[kappa] if conditioning else COLORS[int(method == "PCG")]
        label = f"{method}, κ₂ = {kappa:.4g}" if conditioning else method
        axis.plot(group.iteration, _positive(group[metric]), STYLES[method], color=color,
                  label=label, linewidth=1.55, marker="o" if len(group) < 3 else None, markersize=4)
    _axes(axis, "Итерация k", y_label, log_y=True, integer_x=True)
    if metric == "relative_residual":
        axis.axhline(study.config.epsilon, color="#475569", linestyle=":", label="Порог ε")
    else:
        _note_empty_log(axis, rows[metric])
    _legend(axis, columns=min(3, (len(colors) + 1) // 2) if conditioning else 1)
    return figure


def _sweep(axis, rows, x, y, x_label, y_label, *, log_y=False):
    _axes(axis, x_label, y_label, log_y=log_y)
    failed_label = "Порог не достигнут"
    for color, (method, group) in zip(COLORS, rows.groupby("method", sort=False)):
        values = _positive(group[y]) if log_y else group[y]
        axis.plot(group[x], values, STYLES[method], marker="o", markersize=4, color=color, label=method)
        if y == "seconds":
            spread = np.vstack((values - group.seconds_min, group.seconds_max - values))
            axis.errorbar(group[x], values, yerr=spread, fmt="none", ecolor=color,
                          capsize=3, linewidth=1.1, alpha=0.75)
        failed = group.status != "converged"
        if failed.any():
            axis.scatter(group[x][failed], values[failed], color="#922238", marker="x",
                         zorder=4, s=62, label=failed_label)
            failed_label = "_nolegend_"
    axis.set_xscale("log")
    if x == "n":
        sizes = sorted(rows[x].unique())
        if len(sizes) <= 6 and all(right / left >= 1.25 for left, right in zip(sizes, sizes[1:])):
            axis.set_xticks(sizes)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " ")))
        axis.xaxis.set_minor_locator(NullLocator())
    if log_y:
        _note_empty_log(axis, rows[y])
    _legend(axis)


def figures(study):
    rows = study.tables["summary"]
    if study.section == "solution":
        return {
            "sparsity": _structure(study),
            "residual": _history(study, "Невязка по итерациям", "relative_residual", RESIDUAL),
            "error": _history(study, "Фактическая ошибка по итерациям", "relative_error", ERROR),
        }
    if study.section in COMPARISONS:
        charts = {}
        for prefix, case in comparison_cases(study):
            charts[f"{prefix}comparison"] = _history(case, "Сходимость CG и PCG", "relative_residual", RESIDUAL)
            charts[f"{prefix}sparsity"] = _structure(case)
        return charts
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
