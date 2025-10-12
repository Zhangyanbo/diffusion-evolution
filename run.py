import argparse
import logging
import sys
import os
import yaml
from collections.abc import Mapping

# --- Main Application Logic ---

# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def deep_merge(d1, d2):
    """Recursively merges d2 into d1."""
    for k, v in d2.items():
        if k in d1 and isinstance(d1[k], Mapping) and isinstance(v, Mapping):
            d1[k] = deep_merge(d1[k], v)
        else:
            d1[k] = v
    return d1

def load_config(config_path):
    """Loads a YAML configuration, handling base configurations."""
    with open(config_path, 'r') as f:
        config_data = yaml.safe_load(f)

    if 'base' in config_data:
        base_path = os.path.join(os.path.dirname(config_path), config_data['base'])
        base_config = load_config(base_path)
        del config_data['base']
        return deep_merge(base_config, config_data)

    return config_data

def main():
    """Main function to run the evaluation script from a config file."""
    from diffevo.config import ExperimentConfig
    from diffevo.orchestrator import Orchestrator
    parser = argparse.ArgumentParser(description='Run a Diffusion Evolution experiment from a configuration file.')
    parser.add_argument('config_path', type=str, help='Path to the YAML configuration file for the experiment.')
    parser.add_argument('--output_dir', type=str, default='results', help='The base directory to save experiment results.')
    parser.add_argument('--smoketest', action='store_true', help='Run in smoketest mode, overriding with smoketest.yaml.')
    args = parser.parse_args()

    config_path = args.config_path
    if args.smoketest:
        config_path = 'configs/smoketest.yaml'

    logging.info(f"Loading configuration from: {config_path}")

    try:
        config_data = load_config(config_path)

        if args.smoketest:
            smoketest_overrides = {
                'optimizer': {
                    'params': {
                        'num_steps': 1,
                        'pop_size': 10
                    }
                },
                'problem': {
                    'params': {
                        'dim': 2
                    }
                }
            }
            config_data = deep_merge(config_data, smoketest_overrides)
            config_data['name'] = f"smoketest_{config_data.get('name', 'experiment')}"

        config = ExperimentConfig(**config_data)

        logging.info(f"Successfully loaded configuration: {config.name}")

        orchestrator = Orchestrator(config=config, output_dir=args.output_dir)
        orchestrator.run()

        logging.info("Experiment run completed successfully.")

    except FileNotFoundError:
        logging.error(f"Configuration file not found at: {config_path}")
    except Exception as e:
        logging.error(f"An error occurred: {e}", exc_info=True)

if __name__ == '__main__':
    main()
