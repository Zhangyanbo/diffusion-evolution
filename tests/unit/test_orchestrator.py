import unittest
import os
import yaml
from diffevo.config import ExperimentConfig
from diffevo.orchestrator import Orchestrator

class TestOrchestrator(unittest.TestCase):

    def test_smoketest_run(self):
        """
        Tests a full run of the orchestrator with the smoketest config.
        """
        config_path = "configs/smoketest.yaml"
        output_dir = "results/test_run"

        with open(config_path, 'r') as f:
            config_data = yaml.safe_load(f)

        config = ExperimentConfig(**config_data)

        orchestrator = Orchestrator(config=config, output_dir=output_dir)
        orchestrator.run()

        # Verify that the output directory and some artifact files were created
        self.assertTrue(os.path.exists(orchestrator.output_dir))
        self.assertTrue(os.path.exists(os.path.join(orchestrator.output_dir, "config.yaml")))
        self.assertTrue(os.path.exists(os.path.join(orchestrator.output_dir, "fitness_log.csv")))
        self.assertTrue(os.path.exists(os.path.join(orchestrator.output_dir, "fitness_progression.png")))

if __name__ == '__main__':
    unittest.main()
