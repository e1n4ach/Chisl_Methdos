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
    def test_spectrum_of_matrices_and_preconditioned_operators(self):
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
                scale = diags(1 / np.sqrt(matrix.diagonal()))
                scaled = scale @ matrix @ scale
                low = eigsh(scaled, k=1, which="SA", return_eigenvectors=False, tol=1e-10)[0]
                high = eigsh(scaled, k=1, which="LA", return_eigenvectors=False, tol=1e-10)[0]
                self.assertAlmostEqual(high / low, problem.jacobi_kappa, places=7)

    def test_stencils_and_large_sparse_storage(self):
        tri = build_problem(MatrixConfig("tridiagonal", 10000))
        self.assertEqual(tri.matrix.nnz, 3 * 10000 - 2)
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

    def test_comparison_and_cli_replay(self):
        study = run_study("comparison", self.config)
        summary = study.tables["summary"]
        self.assertEqual(list(summary.method), ["CG", "PCG", "SciPy CG"])
        self.assertTrue((summary.status == "converged").all())
        self.assertTrue((summary.relative_residual <= self.config.epsilon).all())
        self.assertTrue((summary.seconds > 0).all())
        for method, history in study.tables["history"].groupby("method"):
            row = summary.loc[summary.method == method].iloc[0]
            self.assertEqual(len(history), row.iterations + 1)
            self.assertAlmostEqual(history.iloc[-1].relative_error, row.relative_error)
        files = study_files(study)
        self.assertTrue(files["comparison.png"].startswith(b"\x89PNG\r\n\x1a\n"))
        with ZipFile(BytesIO(zip_study(study, files))) as archive:
            settings = archive.read("experiment.json")
            self.assertEqual(archive.read("comparison/summary.csv"), files["summary.csv"])
        self.assertEqual(restore(json.loads(settings)), (self.config, ("comparison",)))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config_file = root / "input.json"
            config_file.write_bytes(settings)
            main(["--from-config", str(config_file), "--output", str(root)])
            replay = pd.read_csv(root / "comparison" / "summary.csv")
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
                self.assertEqual(len(table), 2 * len(expected))
                self.assertEqual(set(table.seed), {config.matrix.seed})
                self.assertEqual(set(table.family), {"controlled" if section == "conditioning" else "poisson"})
                self.assertTrue(any(name.endswith(".png") for name in study_files(study)))

    def test_paired_comparison_uses_common_inputs_and_correct_reference(self):
        config = replace(self.config, matrix=MatrixConfig("controlled", 1024, 1e4))
        study = run_study("comparison_pair", config)
        rows = study.tables["summary"]
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows.n.unique().tolist(), [1024])
        self.assertTrue((rows.status == "converged").all())
        self.assertTrue((rows.relative_residual <= config.epsilon).all())
        self.assertTrue((rows.seconds_min <= rows.seconds).all())
        self.assertTrue((rows.seconds <= rows.seconds_max).all())
        for family in ("controlled", "poisson"):
            solo = run_study("comparison", replace(config, matrix=replace(config.matrix, family=family)))
            methods = rows.loc[rows.family == family].reset_index(drop=True)
            stable_columns = [name for name in rows if not name.startswith("seconds")]
            pd.testing.assert_frame_equal(methods[stable_columns], solo.tables["summary"][stable_columns])
            self.assertEqual(study.matrices[family].nnz, methods.nnz.iloc[0])
        controlled = rows.loc[rows.family == "controlled"].set_index("method")
        self.assertLess(controlled.loc["PCG", "iterations"], controlled.loc["CG", "iterations"])
        self.assertLess(controlled.loc["CG", "relative_gap_to_scipy"], 1e-10)
        poisson = rows.loc[rows.family == "poisson"].set_index("method")
        self.assertEqual(poisson.loc["CG", "iterations"], poisson.loc["PCG", "iterations"])
        self.assertEqual(poisson.loc["PCG", "jacobi_kappa"], poisson.loc["PCG", "kappa"])
        notes = explanations(study)
        self.assertIn("PCG сделал на", notes["controlled_comparison"].takeaway)
        self.assertIn("M = 4·I", notes["poisson_comparison"].reason)
        self.assertIn("выигрыш отсутствует", notes["poisson_comparison"].takeaway)

    def test_explanation_uses_failure_status(self):
        study = run_study("comparison_pair", replace(self.config, max_iter=1))
        notes = explanations(study)
        self.assertIn("достигнут лимит", notes["controlled_comparison"].observation)
        self.assertIn("когда оба метода", notes["controlled_comparison"].takeaway)
