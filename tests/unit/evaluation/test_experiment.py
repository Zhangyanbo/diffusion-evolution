import unittest
import torch
import os
import numpy as np
import pandas as pd
from src.diffevo.evaluation.experiment import Experiment

class TestExperiment(unittest.TestCase):

    def setUp(self):
        self.output_dir = 'test_results'
        os.makedirs(self.output_dir, exist_ok=True)
        self.mock_method = lambda objs, **kwargs: {obj: {'fitnesses': [np.random.rand(10) for _ in range(5)]} for obj in objs}

    def tearDown(self):
        import shutil
        if os.path.exists(self.output_dir):
            shutil.rmtree(self.output_dir)

    def test_experiment_run(self):
        experiment = Experiment(name='test_exp', method=self.mock_method, num_steps=5)
        records = experiment.run(num_experiments=2, output_dir=self.output_dir)
        self.assertIn('test_exp', records)
        self.assertEqual(len(records['test_exp']), 2)
        self.assertTrue(os.path.exists(os.path.join(self.output_dir, 'test_exp.pt')))
        self.assertTrue(os.path.exists(os.path.join(self.output_dir, 'test_exp_report.csv')))

    def test_generate_report_with_data(self):
        experiment = Experiment(name='test_report', method=self.mock_method, num_steps=5)
        records = [{'rosenbrock': {'fitnesses': [[0.1, 0.2], [0.3, 0.4]]}}]
        experiment.generate_report(records, self.output_dir)
        report_path = os.path.join(self.output_dir, 'test_report_report.csv')
        self.assertTrue(os.path.exists(report_path))
        df = pd.read_csv(report_path)
        self.assertEqual(len(df), 1)
        self.assertAlmostEqual(df['mean_best_fitness'][0], 0.4)

    def test_generate_report_with_empty_data(self):
        experiment = Experiment(name='test_empty_report', method=self.mock_method, num_steps=5)
        records = []
        experiment.generate_report(records, self.output_dir)
        report_path = os.path.join(self.output_dir, 'test_empty_report_report.csv')
        self.assertTrue(os.path.exists(report_path))
        df = pd.read_csv(report_path)
        self.assertEqual(len(df), 0)

    def test_generate_plots_with_data(self):
        experiment = Experiment(name='test_plots', method=self.mock_method, num_steps=5)
        records = [{'rosenbrock': {'fitnesses': [np.array([0.1, 0.2]), np.array([0.3, 0.4])]}}]
        experiment.generate_plots(records, self.output_dir)
        plot_path = os.path.join(self.output_dir, 'test_plots_rosenbrock_plot.png')
        self.assertTrue(os.path.exists(plot_path))

    def test_generate_plots_with_no_fitness_data(self):
        experiment = Experiment(name='test_no_fitness_plots', method=self.mock_method, num_steps=5)
        records = [{'rosenbrock': {'fitnesses': []}}]
        experiment.generate_plots(records, self.output_dir)
        plot_path = os.path.join(self.output_dir, 'test_no_fitness_plots_rosenbrock_plot.png')
        self.assertFalse(os.path.exists(plot_path))

if __name__ == '__main__':
    unittest.main()
