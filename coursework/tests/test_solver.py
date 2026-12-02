import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_array, csr_matrix, diags, eye
from scipy.sparse.linalg import cg as scipy_cg

from coursework.src.metrics import quality
from coursework.src.problems import MatrixConfig, build_problem
from coursework.src.solver import solve


class SolverTests(unittest.TestCase):
    def setUp(self):
        self.matrix = csr_matrix([[4.0, 1.0], [1.0, 3.0]])
        self.b = np.array([1.0, 2.0])
        self.exact = np.array([1 / 11, 7 / 11])

    def test_known_solution_and_first_iteration(self):
        for method in ("CG", "PCG"):
            with self.subTest(method=method):
                points = []
                result = solve(self.matrix, self.b, method=method, epsilon=1e-14,
                               observe=lambda k, x, rho: points.append((k, x.copy(), rho)))
                self.assertEqual(result.status, "converged")
                self.assertEqual(result.iterations, 2)
                self.assertEqual([point[0] for point in points], [0, 1, 2])
                direction = self.b if method == "CG" else self.b / np.array([4.0, 3.0])
                alpha = (self.b @ direction) / (direction @ (self.matrix @ direction))
                assert_allclose(points[1][1], alpha * direction)
                assert_allclose(result.x, self.exact, rtol=0, atol=1e-15)
                for _, x, rho in points:
                    self.assertAlmostEqual(rho, np.linalg.norm(self.b - self.matrix @ x) / np.linalg.norm(self.b))

    def test_zero_rhs_and_exact_nonzero_start(self):
        initial = np.ones(2)
        zero = solve(self.matrix, np.zeros(2), x0=initial)
        assert_array_equal(zero.x, np.zeros(2))
        assert_array_equal(initial, np.ones(2))
        self.assertEqual((zero.iterations, zero.status, zero.relative_residual), (0, "converged", 0.0))
        exact = solve(self.matrix, self.b, x0=self.exact)
        self.assertEqual((exact.iterations, exact.status), (0, "converged"))

    def test_iteration_limit(self):
        for limit in (0, 1):
            result = solve(self.matrix, self.b, max_iter=limit, epsilon=1e-14)
            self.assertEqual((result.status, result.iterations), ("max_iter", limit))
            self.assertGreater(result.relative_residual, 1e-14)
        exact_on_limit = solve(eye(2), self.b, max_iter=1)
        self.assertEqual((exact_on_limit.status, exact_on_limit.iterations), ("converged", 1))

    def test_breakdown_on_curvature_overflow_and_invalid_diagonal(self):
        cases = [
            ("CG", diags([-1.0, -1.0]), "Кривизна"),
            ("CG", diags([1e308, 1e308]), "Кривизна"),
            ("PCG", diags([0.0, 1.0]), "Якоби"),
        ]
        for method, matrix, detail in cases:
            with self.subTest(method=method, detail=detail):
                result = solve(matrix, self.b, method=method)
                self.assertEqual((result.status, result.iterations), ("breakdown", 0))
                self.assertIn(detail, result.detail)
                self.assertTrue(np.isfinite(result.x).all())

    def test_false_recursive_convergence(self):
        for method in ("CG", "PCG"):
            settings = {"x0": np.array([1e16]), "epsilon": 1e-12, "method": method}
            stopped = solve(eye(1), np.ones(1), max_iter=1, **settings)
            self.assertEqual((stopped.status, stopped.relative_residual), ("max_iter", 1.0))
            restarted = solve(eye(1), np.ones(1), max_iter=2, **settings)
            self.assertEqual((restarted.status, restarted.iterations), ("converged", 2))
            assert_array_equal(restarted.x, np.ones(1))

    def test_matches_scipy_for_all_families(self):
        for family in ("poisson", "tridiagonal", "controlled"):
            with self.subTest(family=family):
                problem = build_problem(MatrixConfig(family, 100, kappa=100, shift=0.1))
                reference, info = scipy_cg(problem.matrix, problem.b, rtol=1e-10, atol=0)
                self.assertEqual(info, 0)
                for method in ("CG", "PCG"):
                    result = solve(problem.matrix, problem.b, method=method, epsilon=1e-10)
                    self.assertEqual(result.status, "converged")
                    metrics = quality(problem.matrix, problem.b, result.x, problem.exact)
                    self.assertLessEqual(metrics["relative_residual"], 1e-10)
                    self.assertLess(metrics["relative_error"], 1e-8)
                    assert_allclose(result.x, reference, rtol=0, atol=5e-8)

    def test_invalid_inputs(self):
        for b in (np.ones(3), np.array([np.nan, 0.0]), np.array([1j, 0])):
            with self.assertRaises(ValueError):
                solve(self.matrix, b)
        with self.assertRaises(ValueError):
            solve(csr_array([1.0, 2.0]), self.b)
