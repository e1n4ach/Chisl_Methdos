import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import diags, isspmatrix_csr
from scipy.sparse.linalg import eigsh

from coursework.cli import main
from coursework.src.explanations import explanations
from coursework.src.experiments import Experiment, restore, run_study
from coursework.src.export import study_files, zip_study
from coursework.src.problems import MatrixConfig, build_problem


class ProblemTests(unittest.TestCase):
    def test_spectrum_of_matrices(self):
        for family, n in (("tridiagonal", 29), ("poisson", 25), ("controlled", 29)):
            with self.subTest(family=family):
                problem = build_problem(MatrixConfig(family, n, kappa=100, shift=0.02))
                matrix = problem.matrix
                self.assertTrue(isspmatrix_csr(matrix))
                self.assertEqual((matrix - matrix.T).nnz, 0)
                assert_array_equal(problem.b, matrix @ problem.exact)
                minimum = eigsh(matrix, k=1, which="SA", return_eigenvectors=False, tol=1e-10)[0]
                maximum = eigsh(matrix, k=1, which="LA", return_eigenvectors=False, tol=1e-10)[0]
                self.assertGreater(minimum, 0)
                assert_allclose([minimum, maximum], [problem.lambda_min, problem.lambda_max], rtol=1e-9)

    def test_stencils_and_large_sparse_storage(self):
        tri = build_problem(MatrixConfig("tridiagonal", 10))
        # Для CG хранится B = −A: у требуемой A = tridiag(1, −2, 1) диагональ −2, соседи 1.
        assert_array_equal(tri.matrix.diagonal(), 2 * np.ones(10))
        assert_array_equal(tri.matrix.diagonal(1), -np.ones(9))
        self.assertEqual(tri.matrix.nnz, 3 * 10 - 2)
        poisson = build_problem(MatrixConfig("poisson", 10000))
        self.assertEqual(poisson.matrix.nnz, 5 * 10000 - 4 * 100)
        self.assertEqual(poisson.matrix[99, 100], 0)
        self.assertEqual(poisson.matrix[0, 100], -1)
        self.assertLess(poisson.matrix.data.nbytes, 400000)
        controlled = build_problem(MatrixConfig("controlled", 10000, kappa=1))
        self.assertEqual(controlled.matrix.nnz, 10000)
        self.assertEqual(controlled.kappa, 1.0)
        with self.assertRaises(ValueError):
            build_problem(MatrixConfig("poisson", 101))


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.config = Experiment(matrix=MatrixConfig(n=100, kappa=100), repeats=1,
                                 sizes=(100, 400), tolerances=(1e-4, 1e-8), kappas=(10, 100))

    def test_solution_and_cli_replay(self):
        study = run_study("solution", self.config)
        summary = study.tables["summary"]
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary.iloc[0].status, "converged")
        self.assertLessEqual(summary.iloc[0].relative_residual, self.config.epsilon)
        self.assertGreater(summary.iloc[0].seconds, 0)
        history = study.tables["history"]
        self.assertEqual(len(history), summary.iloc[0].iterations + 1)
        self.assertAlmostEqual(history.iloc[-1].relative_error, summary.iloc[0].relative_error)
        files = study_files(study)
        self.assertTrue(files["residual.png"].startswith(b"\x89PNG\r\n\x1a\n"))
        with ZipFile(BytesIO(zip_study(study, files))) as archive:
            settings = archive.read("experiment.json")
            self.assertEqual(archive.read("solution/summary.csv"), files["summary.csv"])
        self.assertEqual(restore(json.loads(settings)), (self.config, ("solution",)))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config_file = root / "input.json"
            config_file.write_bytes(settings)
            main(["--from-config", str(config_file), "--output", str(root)])
            replay = pd.read_csv(root / "solution" / "summary.csv")
            fields = ["iterations", "relative_error", "relative_residual", "status"]
            pd.testing.assert_frame_equal(replay[fields], summary[fields])

    def test_sweeps_change_only_intended_inputs(self):
        config = replace(self.config, matrix=MatrixConfig("poisson", 100))
        for section, column, expected in (
            ("tolerance", "epsilon", config.tolerances),
            ("size", "n", config.sizes),
            ("conditioning", "kappa", config.kappas),
        ):
            with self.subTest(section=section):
                study = run_study(section, config)
                table = study.tables["summary"]
                self.assertEqual(set(table[column]), set(expected))
                self.assertEqual(len(table), len(expected))
                self.assertEqual(set(table.seed), {config.matrix.seed})
                self.assertEqual(set(table.family), {"controlled" if section == "conditioning" else "poisson"})
                self.assertTrue(any(name.endswith(".png") for name in study_files(study)))

    def test_tridiagonal_negative_matrix_study(self):
        from coursework.src.experiments import AX_RHS, ONES_RHS, METHODS, TRIDIAGONAL_SIZES
        study = run_study("tridiagonal", self.config)
        table = study.tables["summary"]
        self.assertEqual(len(table), 2 * len(METHODS) * len(TRIDIAGONAL_SIZES))
        self.assertEqual(set(table.n), set(TRIDIAGONAL_SIZES))
        self.assertEqual(set(table.family), {"tridiagonal"})
        self.assertEqual(set(table.rhs), {AX_RHS, ONES_RHS})
        self.assertEqual(set(table.method), {"CG", "BiCG"})
        self.assertEqual(set(table.seed), {42})
        self.assertEqual(set(table.epsilon), {1e-8})
        self.assertEqual(set(table.start), {"zero"})
        self.assertTrue((table.status == "converged").all())
        self.assertTrue((table.relative_residual <= 1e-8).all())
        self.assertTrue((table.relative_error < 1e-8).all())
        ax = table.loc[(table.rhs == AX_RHS) & (table.method == "CG")].sort_values("n")
        ones = table.loc[(table.rhs == ONES_RHS) & (table.method == "CG")].sort_values("n")
        # Случайная правая часть возбуждает все n спектральных компонент, единичная — половину.
        self.assertEqual(ax.iterations.tolist(), ax.n.tolist())
        self.assertEqual(ones.iterations.tolist(), (ones.n // 2).tolist())
        self.assertTrue((ax.iterations.to_numpy() >= ones.iterations.to_numpy()).all())
        # BiCG с тень-невязкой r̃₀ = r₀ на симметричной матрице повторяет шаги CG.
        cg = table.loc[table.method == "CG"].set_index(["n", "rhs"]).iterations
        bicg = table.loc[table.method == "BiCG"].set_index(["n", "rhs"]).iterations
        self.assertTrue((cg == bicg).all())
        files = study_files(study)
        self.assertTrue(files["tridiagonal_size.png"].startswith(b"\x89PNG\r\n\x1a\n"))
        notes = explanations(study)
        self.assertIn("ровно n/2", notes["tridiagonal_size"].observation)
        self.assertIn("BiCG", notes["tridiagonal_size"].reason)

    def test_explanation_uses_failure_status(self):
        study = run_study("solution", replace(self.config, max_iter=1))
        notes = explanations(study)
        self.assertIn("Достигнут лимит", notes["residual"].observation)
        self.assertIn("оставила порог недостигнутым", notes["residual"].takeaway)
