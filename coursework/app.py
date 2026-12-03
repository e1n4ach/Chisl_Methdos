from dataclasses import replace
from pathlib import Path
import sys

import streamlit as st

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from coursework.src.experiments import STARTS, Experiment, run_study
from coursework.src.explanations import STATUS, algorithm, explanations
from coursework.src.export import csv_bytes, save_ui_study, study_files, zip_study
from coursework.src.problems import FAMILIES, MatrixConfig


RESULTS_DIR = Path(__file__).resolve().parent / "results" / "ui"

SUMMARY_LABELS = {
    "n": "n", "kappa": "κ₂(A)", "epsilon": "ε",
    "start": "Начальное приближение", "iterations": "Итерации", "seconds": "Медиана, мс",
    "seconds_min": "Мин., мс", "seconds_max": "Макс., мс",
    "relative_residual": "Отн. невязка", "relative_error": "Отн. ошибка", "status": "Статус",
    "rhs": "Правая часть", "method": "Метод", "detail": "Диагностика",
}


def sidebar_config():
    with st.sidebar:
        st.header("Параметры расчёта")
        family = st.selectbox("Тип матрицы", list(FAMILIES), format_func=FAMILIES.get)
        if family == "poisson":
            side = st.number_input("Внутренних узлов по оси", 10, 316, 32, step=1)
            n = side**2
            st.caption(f"Размерность системы · n = {n:,}".replace(",", " "))
        else:
            n = st.number_input("Размерность системы n", 100, 100000, 1024, step=1)
        kappa = 1e4
        shift = 0.0
        if family == "controlled":
            kappa = st.number_input("Число обусловленности κ₂", 1.0, 1e10, 1e4, format="%.4g")
        else:
            shift = st.number_input("Диагональный сдвиг σ", 0.0, 100.0, 0.0, step=0.01, format="%.3g")
        start = st.selectbox("Начальное приближение x₀", list(STARTS), format_func=STARTS.get)
        epsilon = st.number_input("Порог относительной невязки ε", 1e-16, 1.0, 1e-8, format="%.3e")
        max_iter = st.number_input("Максимум итераций", 1, 20000, 5000)
        with st.expander("Воспроизводимость и замеры"):
            seed = st.number_input("Seed", 0, 2**32 - 1, 42)
            repeats = st.number_input("Количество замеров времени", 1, 9, 3)
        submit = st.button("Рассчитать", type="primary", width="stretch", key="run_solution")
    return Experiment(MatrixConfig(family, n, kappa, shift, seed), start, epsilon,
                      max_iter, repeats), submit


def execute(section, config):
    try:
        with st.spinner("Расчёт и построение графиков…"):
            study = run_study(section, config)
            files = study_files(study)
    except (ValueError, ArithmeticError) as error:
        st.error(str(error))
        return
    saved = None
    try:
        saved = save_ui_study(RESULTS_DIR, study, files)
    except OSError as error:
        st.warning(f"Сохранение на диске недоступно. Файлы можно скачать. {error}")
    st.session_state[section] = (study, files, zip_study(study, files), saved)


def run_series(section, config, label, values, parser, valid):
    raw = st.text_input(label, " ".join(f"{value:g}" for value in values), key=f"{section}_values")
    if st.button("Выполнить серию", key=f"run_{section}"):
        try:
            series = tuple(parser(value) for value in raw.split())
            if not 2 <= len(set(series)) <= 10 or not all(valid(value) for value in series):
                raise ValueError
        except ValueError:
            st.error("Введите от 2 до 10 различных значений через пробел в указанном диапазоне.")
        else:
            field = {"tolerance": "tolerances", "size": "sizes", "conditioning": "kappas"}[section]
            execute(section, replace(config, **{field: series}))


def show_table(data):
    labels = {name: text for name, text in SUMMARY_LABELS.items() if name in data.columns}
    table = data[list(labels)].copy()
    table["status"] = table.status.map(STATUS)
    table["start"] = table.start.map(STARTS)
    time_columns = ["seconds", "seconds_min", "seconds_max"]
    table[time_columns] *= 1000
    scientific = ("epsilon", "relative_residual", "relative_error")
    column_config = {labels[name]: st.column_config.NumberColumn(format="%.3e")
                     for name in scientific if name in labels}
    st.dataframe(table.rename(columns=labels), hide_index=True, column_config=column_config)


def show_chart(section, name, files, notes):
    filename = f"{name}.png"
    st.image(files[filename], width="stretch")
    note = notes[name]
    st.markdown("  \n".join((
        f"**Что показывает** · {note.shows}",
        f"**Что видим** · {note.observation}",
        f"**Почему так** · {note.reason}",
        f"**Вывод** · {note.takeaway}",
    )))
    st.download_button("Скачать PNG", files[filename], file_name=filename, mime="image/png",
                       key=f"png_{section}_{name}", on_click="ignore")


def show_downloads(section, files, archive, saved):
    left, right = st.columns(2)
    left.download_button("Скачать PNG, CSV и параметры", archive, file_name=f"{section}.zip",
                         mime="application/zip", key=f"zip_{section}", on_click="ignore")
    right.download_button("Скачать итоговую таблицу CSV", files["summary.csv"],
                          file_name=f"{section}_summary.csv", mime="text/csv", key=f"csv_{section}",
                          on_click="ignore")
    if saved is not None:
        st.caption(f"Файлы на диске · {saved}")


def show_results(section):
    if section not in st.session_state:
        return
    study, files, archive, saved = st.session_state[section]
    notes = explanations(study)
    data = study.tables["summary"]
    row = data.iloc[0]
    st.caption(f"Выполненный расчёт · x₀ – {STARTS[row.start].lower()} · seed = {row.seed}"
               f" · лимит = {row.max_iter} · замеров = {row.repeats}")

    if section == "solution":
        show_solution(study)
        left, right = st.columns(2)
        with left:
            show_chart(section, "residual", files, notes)
        with right:
            show_chart(section, "error", files, notes)
        with st.container(width=940):
            show_chart(section, "sparsity", files, notes)
    elif section == "size":
        show_table(data)
        left, right = st.columns(2)
        with left:
            show_chart(section, "size_iterations", files, notes)
        with right:
            show_chart(section, "size_time", files, notes)
    else:
        show_table(data)
        name, = notes
        show_chart(section, name, files, notes)

    show_downloads(section, files, archive, saved)


def show_solution(study):
    row = study.tables["summary"].iloc[0]
    st.subheader(f"Метод сопряжённых градиентов · {STATUS[row.status]}")
    if row.detail:
        st.caption(row.detail)
    cols = st.columns(4)
    cols[0].metric("Итерации", int(row.iterations))
    cols[1].metric("Относительная невязка", f"{row.relative_residual:.3e}")
    cols[2].metric("Фактическая отн. ошибка", f"{row.relative_error:.3e}")
    cols[3].metric("Медиана времени", f"{row.seconds * 1000:.2f} мс")
    st.caption(f"ε = {row.epsilon:.3g} · ‖b − Ax‖₂ = {row.absolute_residual:.3e}"
               f" · ‖x − x*‖₂ = {row.absolute_error:.3e}")
    with st.expander("Как метод идёт по шагам на этом прогоне"):
        st.markdown(algorithm(row))
        steps = study.tables["history"][["iteration", "relative_residual", "relative_error"]].head(6)
        steps = steps.rename(columns={
            "iteration": "Итерация k",
            "relative_residual": "Отн. невязка ρₖ",
            "relative_error": "Отн. ошибка ηₖ",
        })
        st.dataframe(steps, hide_index=True, column_config={
            "Отн. невязка ρₖ": st.column_config.NumberColumn(format="%.3e"),
            "Отн. ошибка ηₖ": st.column_config.NumberColumn(format="%.3e"),
        })
        st.caption("Полная история шагов доступна в `history.csv` внутри ZIP-архива.")
    with st.expander("Свойства матрицы и вектор решения"):
        st.markdown(
            f"**CSR** · {row.nnz} ненулевых · плотность {row.density:.3%} · {row.csr_bytes:,} байт\n\n"
            f"**Спектр** · λₘᵢₙ = {row.lambda_min:.4g} · λₘₐₓ = {row.lambda_max:.4g}"
            f" · κ₂(A) = {row.kappa:.4g}\n\n"
            f"**Проверка симметрии** · max |Aᵢⱼ − Aⱼᵢ| = {row.symmetry_defect:.0e}"
        )
        values = study.tables["values"]
        st.dataframe(values.head(200), hide_index=True)
        st.download_button("Скачать полный вектор CSV", csv_bytes(values), file_name="values.csv",
                           mime="text/csv", key="solution_values", on_click="ignore")


def main():
    st.set_page_config(page_title="Сопряжённые градиенты", layout="wide")
    st.title("Метод сопряжённых градиентов")
    st.markdown("Курсовая работа МАИ · Решение больших разреженных СЛАУ")
    config, submit = sidebar_config()
    solution, tolerance, scaling, tridiagonal = st.tabs(
        ["Решение системы", "Сходимость и точность", "Размерность и обусловленность",
         "Трёхдиагональная (−2, 1, 1)"]
    )
    with solution:
        if submit:
            execute("solution", config)
        if "solution" not in st.session_state:
            st.info("Задайте параметры слева и нажмите «Рассчитать».")
        show_results("solution")
    with tolerance:
        run_series("tolerance", config, "Пороги ε от 10⁻¹⁶ до 1",
                   config.tolerances, float, lambda value: 1e-16 <= value <= 1)
        show_results("tolerance")
    with scaling:
        st.subheader("Серия по размерности")
        st.write("Семейство матриц берётся из левой панели. Для Пуассона введите квадраты числа узлов по оси.")
        run_series("size", config, "Размерности n от 100 до 100 000",
                   config.sizes, int, lambda value: 100 <= value <= 100000)
        show_results("size")
        st.divider()
        st.subheader("Серия по обусловленности")
        st.write("Размерность фиксируется по левой панели. Во всей серии используется семейство с заданным κ₂.")
        run_series("conditioning", config, "Значения κ₂ от 1 до 10¹⁰",
                   config.kappas, float, lambda value: 1 <= value <= 1e10)
        show_results("conditioning")
    with tridiagonal:
        st.subheader("Число итераций CG и BiCG от размерности")
        st.write("Матрица A = tridiag(1, −2, 1) отрицательно определённая, поэтому для CG решается "
                 "эквивалентная система с B = −A. BiCG не требует положительной определённости и работает "
                 "с B напрямую. Размеры n = 20, 40, 80, 160, 320, 640, 1280, ε = 1e-8, x₀ = 0, seed = 42. "
                 "Сравниваются правая часть b = Ax* и b = (1, …, 1).")
        if st.button("Выполнить исследование", type="primary", key="run_tridiagonal"):
            execute("tridiagonal", config)
        show_results("tridiagonal")


if __name__ == "__main__":
    main()
