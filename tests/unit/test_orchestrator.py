import unittest
import os
import yaml
from collections.abc import Mapping
from diffevo.config import ExperimentConfig
from diffevo.orchestrator import Orchestrator

def deep_merge(d1, d2):
    """Recursively merges d2 into d1."""
    for k, v in d2.items():
        if k in d1 and isinstance(d1[k], Mapping) and isinstance(v, Mapping):
            d1[k] = deep_merge(d1[k], v)
        else:
            d1[k] = v
    return d1

def load_config_for_test(config_path):
    """Loads a YAML configuration for testing, handling base configurations."""
    with open(config_path, 'r') as f:
        config_data = yaml.safe_load(f)

    if 'base' in config_data:
        base_path = os.path.join(os.path.dirname(config_path), config_data['base'])
        base_config = load_config_for_test(base_path)
        del config_data['base']
        return deep_merge(base_config, config_data)

    return config_data

class TestOrchestrator(unittest.TestCase):

    def test_smoketest_run(self):
        """
        Tests a full run of the orchestrator with the smoketest config.
        """
        config_path = "configs/smoketest.yaml"
        output_dir = "results/test_run"

        config_data = load_config_for_test(config_path)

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
