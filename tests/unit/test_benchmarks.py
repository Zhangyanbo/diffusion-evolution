import unittest
import torch
from src.diffevo.benchmarks import (
    CMAES_benchmark,
    DiffEvo_benchmark,
    OpenES_benchmark,
    MAPElite_benchmark,
    LatentDiffEvo_benchmark,
    PEPG_benchmark,
    EliteGenerator_benchmark,
    PG_benchmark,
)

class TestBenchmarks(unittest.TestCase):

    def setUp(self):
        self.objs = ["rosenbrock", "beale"]
        self.num_steps = 2

    def test_cmaes_benchmark(self):
        records = CMAES_benchmark(self.objs, self.num_steps)
        self.assertIn("rosenbrock", records)
        self.assertIn("fitnesses", records["rosenbrock"])

    def test_diffevo_benchmark(self):
        records = DiffEvo_benchmark(self.objs, self.num_steps, disable_bar=True)
        self.assertIn("rosenbrock", records)
        self.assertIn("fitnesses", records["rosenbrock"])

    def test_openes_benchmark(self):
        records = OpenES_benchmark(self.objs, self.num_steps)
        self.assertIn("rosenbrock", records)
        self.assertIn("fitnesses", records["rosenbrock"])

    def test_mapelite_benchmark(self):
        records = MAPElite_benchmark(self.objs, self.num_steps)
        self.assertIn("rosenbrock", records)
        self.assertIn("fitnesses", records["rosenbrock"])

    def test_latentdiffevo_benchmark(self):
        records = LatentDiffEvo_benchmark(self.objs, self.num_steps, disable_bar=True)
        self.assertIn("rosenbrock", records)
        self.assertIn("fitnesses", records["rosenbrock"])

    def test_pepg_benchmark(self):
        records = PEPG_benchmark(self.objs, self.num_steps)
        self.assertIn("rosenbrock", records)
        self.assertIn("fitnesses", records["rosenbrock"])

    def test_elite_generator_benchmark(self):
        records = EliteGenerator_benchmark(self.objs, self.num_steps, disable_bar=True)
        self.assertIn("rosenbrock", records)
        self.assertIn("fitnesses", records["rosenbrock"])

    def test_pg_benchmark(self):
        records = PG_benchmark(self.objs, self.num_steps)
        self.assertIn("rosenbrock", records)
        self.assertIn("fitnesses", records["rosenbrock"])

if __name__ == '__main__':
    unittest.main()
