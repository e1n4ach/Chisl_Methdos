from dataclasses import dataclass
from math import isclose, isfinite

from .experiments import COMPARISONS, comparison_cases


STATUS = {
    "converged": "Порог достигнут",
    "max_iter": "Достигнут лимит",
    "breakdown": "Численный срыв",
    "criterion_mismatch": "Расхождение критериев",
}


@dataclass(frozen=True)
class Explanation:
    shows: str
    observation: str
    reason: str
    takeaway: str


def _structure(row):
    shapes = {
        "controlled": "Поворот смешивает пары собственных направлений внутри блоков 2×2. "
                      "Если оба значения в паре равны, связь внутри блока обнуляется.",
        "poisson": "Один узел связан с четырьмя соседями. На краю внутренних узлов соседей меньше.",
        "tridiagonal": "Каждая неизвестная связана с ближайшими соседями слева и справа.",
    }
    return Explanation(
        "Позиции ненулевых коэффициентов во всей матрице и в её верхнем левом фрагменте.",
        f"При n = {row.n} в CSR хранится {row.nnz} ненулевых элементов ({row.density:.3%}). "
        f"По спектру κ₂(A) = {row.kappa:.4g}.",
        shapes[row.family],
        "Разреженное умножение использует только сохранённые коэффициенты. "
        f"Для этой матрицы массивы CSR занимают {row.csr_bytes / 1024:.2f} КиБ.",
    )


def _residual(row, history):
    rho = history.relative_residual
    increases = int((rho.diff() > 0).sum())
    return Explanation(
        "Истинную относительную невязку на каждом шаге и заданный порог ε.",
        f"От {rho.iloc[0]:.3e} до {row.relative_residual:.3e} за {row.iterations} шагов. "
        f"Локальных увеличений: {increases}. {STATUS[row.status]}.",
        "CG минимизирует ошибку в энергетической норме. Евклидова норма невязки может подниматься на отдельных шагах.",
        f"При ε = {row.epsilon:.3g} итоговая невязка "
        + ("удовлетворяет критерию." if row.status == "converged" else "оставила порог недостигнутым."),
    )


def _error(row, history):
    if not isfinite(row.relative_error) or not isfinite(row.relative_residual):
        takeaway = "При неконечных метриках точность следует оценивать по статусу и диагностике расчёта."
    elif row.relative_error > row.relative_residual:
        takeaway = "В этом расчёте расстояние до решения больше относительной невязки."
    elif row.relative_error < row.relative_residual:
        takeaway = "В этом расчёте расстояние до решения меньше относительной невязки."
    else:
        takeaway = "В этом расчёте итоговые значения двух метрик совпали."
    return Explanation(
        "Расстояние от xₖ до известного x* в относительной евклидовой норме.",
        f"Ошибка изменилась с {history.relative_error.iloc[0]:.3e} до {row.relative_error:.3e}. "
        f"Итоговая невязка равна {row.relative_residual:.3e}.",
        "Невязка содержит действие A на ошибку. Компоненты вдоль разных собственных векторов меняют её по-разному.",
        takeaway,
    )


def _comparison(rows):
    cg, pcg = (rows.loc[rows.method == method].iloc[0] for method in ("CG", "PCG"))
    if cg.family in ("poisson", "tridiagonal"):
        diagonal = (4 if cg.family == "poisson" else 2) + cg["shift"]
        reason = (f"Диагональ постоянна, M = {diagonal:g}·I. Якоби масштабирует весь спектр одним числом. "
                  f"Обусловленность остаётся {cg.kappa:.4g}, а шаги в точной арифметике совпадают.")
    elif isclose(cg.kappa, cg.jacobi_kappa):
        reason = f"После диагонального масштабирования κ₂ остаётся примерно {cg.kappa:.4g}."
    else:
        change = "снижается" if cg.jacobi_kappa < cg.kappa else "растёт"
        reason = (f"Якоби делит компоненты невязки на диагональные элементы. "
                  f"Обусловленность симметрично масштабированной матрицы {change} "
                  f"с {cg.kappa:.4g} до {cg.jacobi_kappa:.4g}.")

    if cg.status != "converged" or pcg.status != "converged":
        takeaway = "Скорость достижения одного порога можно сравнить, когда оба метода его достигли."
    else:
        if pcg.iterations == cg.iterations:
            steps = "По числу шагов выигрыш отсутствует."
        else:
            fewer, more = sorted((cg, pcg), key=lambda row: row.iterations)
            steps = f"{fewer.method} сделал на {more.iterations - fewer.iterations} шагов меньше."
        if max(cg.seconds_min, pcg.seconds_min) <= min(cg.seconds_max, pcg.seconds_max):
            time = "Диапазоны замеров перекрываются."
        else:
            faster, slower = sorted((cg, pcg), key=lambda row: row.seconds)
            time = f"В этой серии медиана времени {faster.method} меньше в {slower.seconds / faster.seconds:.2f} раза."
        takeaway = f"{steps} {time}"
    return Explanation(
        "Истинную невязку CG и PCG при одинаковых A, b, x₀ и ε.",
        f"CG: {cg.iterations} шагов, {cg.seconds * 1000:.2f} мс ({STATUS[cg.status].lower()}). "
        f"PCG: {pcg.iterations} шагов, {pcg.seconds * 1000:.2f} мс ({STATUS[pcg.status].lower()}).",
        reason,
        takeaway,
    )


def _endpoints(rows, metric, format_value):
    return " · ".join(f"{method}: {format_value(group.iloc[0][metric])} → {format_value(group.iloc[-1][metric])}"
                      for method, group in rows.groupby("method", sort=False))


def _sweep_takeaway(rows, takeaway):
    incomplete = int((rows.status != "converged").sum())
    if incomplete:
        return f"В {incomplete} из {len(rows)} запусков порог остался недостигнут. У этих результатов число шагов означает затраченную работу."
    return takeaway


def _endpoint_trend(rows, metric):
    changes = []
    for method, group in rows.groupby("method", sort=False):
        first, last = group[metric].iloc[[0, -1]]
        direction = "снизилось" if last < first else "выросло" if last > first else "совпало"
        changes.append(f"{method} — {direction}")
    return ", ".join(changes)


def _tolerance(rows):
    ordered = rows.sort_values("epsilon", ascending=False, kind="stable")
    iterations = _endpoints(ordered, "iterations", str)
    error = _endpoints(ordered, "relative_error", lambda value: f"{value:.2e}")
    return Explanation(
        "Слева число шагов, справа итоговую ошибку при изменении ε и одной матрице.",
        f"При ужесточении ε от {ordered.epsilon.max():.2g} до {ordered.epsilon.min():.2g} "
        f"число шагов изменилось так: {iterations}. Ошибка: {error}.",
        "Строгий допуск требует уменьшать невязку дольше. Ошибка может снижаться с иной скоростью из-за спектра A и округления.",
        _sweep_takeaway(rows, f"Итоговое значение ошибки при двух крайних допусках: "
                        f"{_endpoint_trend(ordered, 'relative_error')}."),
    )


def _size(rows, *, timing=False):
    ordered = rows.sort_values("n", kind="stable")
    left, right = ordered.iloc[0], ordered.iloc[-1]
    limits = f"От n = {left.n} до n = {right.n}"
    if timing:
        times = _endpoints(ordered, "seconds", lambda value: f"{value * 1000:.2f} мс")
        return Explanation(
            "Медиану времени решения и минимум и максимум замеров после прогрева.",
            f"{limits} медианы изменились так: {times}.",
            f"Число ненулевых элементов меняется с {left.nnz} до {right.nnz}. "
            "Время складывается из стоимости одного шага и числа выполненных шагов.",
            _sweep_takeaway(rows, f"Время между крайними размерами: {_endpoint_trend(ordered, 'seconds')}. "
                            "Для повторного замера учитывайте нагрузку машины."),
        )
    iterations = _endpoints(ordered, "iterations", str)
    if left.family == "poisson":
        reason = "На более мелкой сетке растёт число обусловленности, поэтому общий порог может потребовать больше шагов."
    else:
        reason = "При изменении n меняются собственные значения и компоненты правой части, даже если крайние значения закреплены."
    return Explanation(
        "Число шагов при разных n и общем ε.",
        f"{limits} число шагов изменилось так: {iterations}. κ₂(A): {left.kappa:.4g} → {right.kappa:.4g}.",
        reason,
        _sweep_takeaway(rows, f"Число шагов между крайними размерами: {_endpoint_trend(ordered, 'iterations')}. "
                        "Размерность и число итераций характеризуют разные части стоимости."),
    )


def _conditioning(rows):
    ordered = rows.sort_values("kappa", kind="stable")
    iterations = _endpoints(ordered, "iterations", str)
    left, right = ordered.iloc[0], ordered.iloc[-1]
    return Explanation(
        "Историю невязки при разных κ₂ и фиксированном n. Цвет задаёт κ₂, стиль линии — метод.",
        f"При изменении κ₂(A) от {left.kappa:.4g} до {right.kappa:.4g} шаги изменились так: {iterations}.",
        "Чем шире размах собственных значений, тем сложнее одновременно погасить компоненты ошибки. "
        "Для PCG существенен спектр после масштабирования Якоби.",
        _sweep_takeaway(rows, f"Число шагов при двух крайних κ₂: {_endpoint_trend(ordered, 'iterations')}. "
                        "Для оценки требуемых шагов важен весь спектр."),
    )


def explanations(study):
    rows = study.tables["summary"]
    row = rows.iloc[0]
    if study.section == "solution":
        history = study.tables["history"]
        return {"sparsity": _structure(row), "residual": _residual(row, history), "error": _error(row, history)}
    if study.section in COMPARISONS:
        notes = {}
        for prefix, case in comparison_cases(study):
            data = case.tables["summary"]
            notes[f"{prefix}comparison"] = _comparison(data)
            notes[f"{prefix}sparsity"] = _structure(data.iloc[0])
        return notes
    if study.section == "tolerance":
        return {"tolerance": _tolerance(rows)}
    if study.section == "conditioning":
        return {"conditioning": _conditioning(rows)}
    return {"size_iterations": _size(rows), "size_time": _size(rows, timing=True)}
