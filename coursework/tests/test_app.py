import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from coursework.src.export import save_ui_study


class AppTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        mock = patch("coursework.src.export.save_ui_study",
                     side_effect=lambda _, study, files: save_ui_study(self.output, study, files))
        mock.start()
        self.addCleanup(mock.stop)

    def test_solution_all_studies_and_sidebar_persistence(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=45)
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 4)
        app.sidebar.number_input[0].set_value(100)
        app.sidebar.number_input[1].set_value(100.0)
        app.button(key="run_solution").click().run()
        self.assertFalse(app.exception)
        self.assertIn("сопряжённых градиентов", app.subheader[0].value)
        self.assertEqual(len(app.metric), 4)
        self.assertIn("values.csv", app.session_state["solution"][1])
        app.sidebar.selectbox[0].set_value("poisson").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.sidebar.number_input[0].label, "Внутренних узлов по оси")
        app.sidebar.number_input[0].set_value(10).run()
        for section, values in (("tolerance", "1e-4 1e-8"), ("size", "100 400"),
                                ("conditioning", "10 100")):
            with self.subTest(section=section):
                app.text_input(key=f"{section}_values").set_value(values)
                app.button(key=f"run_{section}").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.session_state[section][0].tables["summary"]), 2)
        self.assertIn("solution", app.session_state)
        self.assertEqual(len(app.tabs), 4)
        notes = [element.value for element in app.markdown if "Что показывает" in element.value]
        self.assertEqual(len(notes), 7)
        app.text_input(key="size_values").set_value("100 101")
        app.button(key="run_size").click().run()
        self.assertTrue(app.error)
        self.assertFalse(app.exception)
        app.button(key="run_tridiagonal").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["tridiagonal"][0].tables["summary"]), 28)

    def test_explanations_and_exports(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=45)
        app.run()
        app.sidebar.number_input[0].set_value(100).run()
        app.button(key="run_solution").click().run()
        self.assertFalse(app.exception)
        study, files, _, saved = app.session_state["solution"]
        self.assertEqual(study.tables["summary"].iloc[0].n, 100)
        for name in ("residual", "error", "sparsity"):
            path = saved / "solution" / f"{name}.png"
            self.assertEqual(path.read_bytes(), files[path.name])
        self.assertTrue((saved / "experiment.json").is_file())
        self.assertTrue((saved / "solution" / "summary.csv").is_file())
        notes = [element.value for element in app.markdown if "Что показывает" in element.value]
        self.assertEqual(len(notes), 3)
        for note in notes:
            self.assertTrue(all(label in note for label in ("Что видим", "Почему так", "Вывод")))
        downloads = [item.proto.label for item in app.get("download_button")]
        self.assertEqual(downloads.count("Скачать PNG"), 3)
        self.assertIn("Скачать итоговую таблицу CSV", downloads)
        self.assertIn("Скачать полный вектор CSV", downloads)
        app.run()
        self.assertEqual(len(list(self.output.iterdir())), 1)
