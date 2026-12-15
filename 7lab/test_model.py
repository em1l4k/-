import unittest
import numpy as np
from model import L, VMAX, simulate, step, speed_unit


class TrafficTests(unittest.TestCase):
    def test_ring(self):
        for n in (1, 20, 75, 99, L):
            x, v = simulate(n, .3, 7, 200)
            self.assertTrue(all(len(set(row)) == n for row in x))
            self.assertTrue(((0 <= v) & (v <= VMAX)).all())
            np.testing.assert_array_equal((x[:-1] + v[1:]) % L, x[1:])

    def test_full_road(self):
        x, v = simulate(L, .3, 1, 30)
        self.assertFalse(v.any())

    def test_free_road(self):
        _, v = simulate(1, 0, 1, 7)
        self.assertEqual(v[:, 0].tolist(), [0, 1, 2, 3, 4, 5, 5, 5])

    def test_brake_before_wrap(self):
        x, v = step(np.array([98, 1]), np.array([5, 2]), 0, np.random.default_rng(1))
        self.assertEqual(v.tolist(), [2, 3])
        self.assertEqual(x.tolist(), [0, 4])

    def test_random_braking(self):
        _, v = simulate(1, 1, 4, 10)
        self.assertFalse(v.any())

    def test_units(self):
        self.assertAlmostEqual(speed_unit(.75), 9)

    def test_repeatability(self):
        np.testing.assert_array_equal(simulate(20, .3, 7, 150), simulate(20, .3, 7, 150))
