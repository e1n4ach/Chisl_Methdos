from dataclasses import dataclass
from math import isfinite

from .experiments import AX_RHS, STARTS


STATUS = {
    "converged": "Порог достигнут",
    "max_iter": "Достигнут лимит",
    "breakdown": "Численный срыв",
}


@dataclass(frozen=True)
class Explanation:
    shows: str
    observation: str
    reason: str
    takeaway: str


def algorithm(row):
    """Пошаговое описание итераций CG с числами текущего прогона."""
    starts = {
        "zero": "нулевому вектору $x_0 = 0$",
        "ones": "вектору из единиц $x_0 = (1,\\ldots,1)^{\\mathsf T}$",
        "random": f"случайному вектору (seed = {row.seed})",
    }
    return f"""
**Шаг 0 · Начало.** Начальное приближение равно {starts[row.start]}. Вычисляется истинная невязка, и она же становится первым направлением поиска:

$$r_0 = b - Ax_0, \\qquad p_0 = r_0$$

**Каждая итерация $k = 0, 1, 2, \\ldots$ состоит из пяти действий.**

1. Единственное умножение на матрицу — действие $A$ на направление:
$$y_k = Ap_k$$
2. Длина шага вдоль направления:
$$\\alpha_k = \\frac{{r_k^{{\\mathsf T}}r_k}}{{p_k^{{\\mathsf T}}Ap_k}}$$
3. Сдвиг решения:
$$x_{{k+1}} = x_k + \\alpha_k p_k$$
4. Дешёвое обновление невязки без нового умножения на $A$:
$$r_{{k+1}} = r_k - \\alpha_k y_k$$
5. Проверка остановки. Рекуррентная невязка сверяется с порогом, а достигнутый порог подтверждается истинной невязкой $\\rho_{{k+1}} = \\lVert b - Ax_{{k+1}}\\rVert_2 / \\lVert b\\rVert_2 \\le \\varepsilon = {row.epsilon:.3g}$. Если рекуррентная невязка указала на сходимость, а истинная — нет, невязка перезапускается от $b - Ax$ и шаг повторяется с новым направлением.

**Новое направление.** Следующий шаг не должен портить сделанное, поэтому он $A$-сопряжён с предыдущим:

$$\\beta_k = \\frac{{r_{{k+1}}^{{\\mathsf T}}r_{{k+1}}}}{{r_k^{{\\mathsf T}}r_k}}, \\qquad p_{{k+1}} = r_{{k+1}} + \\beta_k p_k$$

Цикл повторяется, пока истинная невязка не опустится ниже $\\varepsilon$ или не будет исчерпан лимит {row.max_iter} итераций.
"""


def _structure(row):
    shapes = {
        "controlled": "Поворот смешивает пары собственных направлений внутри блоков 2×2. "
                      "Если оба значения в паре равны, связь внутри блока обнуляется.",
        "poisson": "Один узел связан с четырьмя соседями. На краю внутренних узлов соседей меньше.",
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


def _sweep_takeaway(rows, takeaway):
    incomplete = int((rows.status != "converged").sum())
    if incomplete:
        return f"В {incomplete} из {len(rows)} запусков порог остался недостигнут. У этих результатов число шагов означает затраченную работу."
    return takeaway


def _endpoint_trend(rows, metric):
    first, last = rows[metric].iloc[0], rows[metric].iloc[-1]
    if last < first:
        return "снизилось"
    return "выросло" if last > first else "совпало"


def _endpoints(rows, metric, format_value):
    return f"{format_value(rows[metric].iloc[0])} → {format_value(rows[metric].iloc[-1])}"


def _tolerance(rows):
    ordered = rows.sort_values("epsilon", ascending=False, kind="stable")
    return Explanation(
        "Слева число шагов, справа итоговую ошибку при изменении ε и одной матрице.",
        f"При ужесточении ε от {ordered.epsilon.max():.2g} до {ordered.epsilon.min():.2g} "
        f"число шагов изменилось так: {_endpoints(ordered, 'iterations', str)}. "
        f"Ошибка: {_endpoints(ordered, 'relative_error', lambda value: f'{value:.2e}')}.",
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


def _tridiagonal(rows):
    ax = rows.loc[(rows.rhs == AX_RHS) & (rows.method == "CG")].sort_values("n", kind="stable")
    ones = rows.loc[(rows.rhs != AX_RHS) & (rows.method == "CG")].sort_values("n", kind="stable")
    first, last = ax.iloc[0], ax.iloc[-1]
    if (ax.n.to_numpy() == ax.iterations.to_numpy()).all() and (ones.n.to_numpy() == 2 * ones.iterations.to_numpy()).all():
        steps = (f"Правая часть b = Ax* требует ровно n шагов, а b = (1, …, 1) — ровно n/2: "
                 f"от {first.iterations} и {ones.iloc[0].iterations} при n = {first.n} "
                 f"до {last.iterations} и {ones.iloc[-1].iterations} при n = {last.n}.")
    else:
        steps = (f"При росте n от {first.n} до {last.n} число шагов увеличилось с {first.iterations} до {last.iterations} "
                 f"для b = Ax* и с {ones.iloc[0].iterations} до {ones.iloc[-1].iterations} для b = (1, …, 1).")
    cg = rows.loc[rows.method == "CG"].set_index(["n", "rhs"]).iterations
    bicg = rows.loc[rows.method == "BiCG"].set_index(["n", "rhs"]).iterations
    agreement = "совпадают с CG во всех точках" if (cg == bicg).all() else \
        f"отличаются от CG максимум на {int((cg - bicg).abs().max())} шагов"
    return Explanation(
        "Зависимость числа итераций CG и BiCG от размерности n для трёхдиагональной матрицы A = tridiag(1, −2, 1) и двух правых частей.",
        f"Число шагов растёт линейно по n. {steps} Сплошные линии (CG) и пунктирные (BiCG) "
        f"совпадают: шаги BiCG {agreement}.",
        "Матрица отрицательно определённая, поэтому CG применяется к эквивалентной системе с B = −A = tridiag(−1, 2, 1). "
        "BiCG не требует положительной определённости: он работает с парой невязок r и тень-невязкой r̃ и использует "
        "два умножения за шаг — на A и Aᵀ. Для симметричной матрицы при тень-невязке r̃₀ = r₀ формулы BiCG дают те же "
        "α и β, что и CG, поэтому в точной арифметике шаги методов совпадают. "
        "В точной арифметике оба завершаются не более чем за n шагов — по числу различных собственных значений. "
        "Случайная правая часть содержит компоненты по всем n собственным векторам, поэтому нужны все n шагов. "
        "Вектор из единиц раскладывается по синус-собственным векторам с ненулевыми коэффициентами только при нечётных "
        "индексах, поэтому задача эффективно живёт в пространстве половинной размерности.",
        "Число итераций определяется не только спектром, но и проекциями правой части на собственные векторы: "
        "гладкая правая часть b = (1, …, 1) сходится вдвое быстрее случайной при той же матрице, ε и x₀. "
        "На симметричных системах BiCG повторяет CG, но каждый его шаг дороже — требуются произведения на A и Aᵀ.",
    )


def _conditioning(rows):
    ordered = rows.sort_values("kappa", kind="stable")
    left, right = ordered.iloc[0], ordered.iloc[-1]
    return Explanation(
        "Историю невязки при разных κ₂ и фиксированном n. Цвет задаёт κ₂.",
        f"При изменении κ₂(A) от {left.kappa:.4g} до {right.kappa:.4g} шаги изменились так: "
        f"{_endpoints(ordered, 'iterations', str)}.",
        "Чем шире размах собственных значений, тем сложнее одновременно погасить компоненты ошибки.",
        _sweep_takeaway(rows, f"Число шагов при двух крайних κ₂: {_endpoint_trend(ordered, 'iterations')}. "
                        "Для оценки требуемых шагов важен весь спектр."),
    )


def explanations(study):
    rows = study.tables["summary"]
    row = rows.iloc[0]
    if study.section == "solution":
        history = study.tables["history"]
        return {"sparsity": _structure(row), "residual": _residual(row, history), "error": _error(row, history)}
    if study.section == "tolerance":
        return {"tolerance": _tolerance(rows)}
    if study.section == "conditioning":
        return {"conditioning": _conditioning(rows)}
    if study.section == "tridiagonal":
        return {"tridiagonal_size": _tridiagonal(rows)}
    return {"size_iterations": _size(rows), "size_time": _size(rows, timing=True)}
