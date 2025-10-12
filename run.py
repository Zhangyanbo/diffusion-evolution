import os
import sys
import subprocess
import argparse
import logging

# --- Virtual Environment Bootstrapping ---

# Get the directory where run.py is located and project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.path.join(SCRIPT_DIR, ".venv")

def in_virtual_environment():
    """Returns True if the script is running in the project's virtual environment."""
    return sys.prefix == VENV_DIR

def bootstrap():
    """Creates a virtual environment, installs dependencies, and re-launches the script."""
    print("First-time setup: Creating a virtual environment and installing dependencies. Please wait...")
    try:
        if not os.path.exists(VENV_DIR):
            subprocess.run([sys.executable, "-m", "venv", VENV_DIR], check=True, cwd=SCRIPT_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        venv_python = os.path.join(VENV_DIR, "bin", "python") if sys.platform != "win32" else os.path.join(VENV_DIR, "Scripts", "python.exe")

        # Install dependencies, capturing output for error reporting
        subprocess.run([venv_python, "-m", "pip", "install", "-r", "requirements-dev.txt"], check=True, cwd=SCRIPT_DIR, capture_output=True)
        subprocess.run([venv_python, "-m", "pip", "install", "-e", "."], check=True, cwd=SCRIPT_DIR, capture_output=True)

    except subprocess.CalledProcessError as e:
        print("\n--- ERROR: Failed to set up the environment ---", file=sys.stderr)
        print(f"--- Command '{' '.join(e.cmd)}' returned non-zero exit status {e.returncode}. ---", file=sys.stderr)
        if e.stdout:
            print("\n--- STDOUT ---", file=sys.stderr)
            print(e.stdout.decode(), file=sys.stderr)
        if e.stderr:
            print("\n--- STDERR ---", file=sys.stderr)
            print(e.stderr.decode(), file=sys.stderr)
        sys.exit(1)

    print("Setup complete. Running the script...")
    os.execv(venv_python, [venv_python, __file__] + sys.argv[1:])

if not in_virtual_environment():
    bootstrap()

# --- Main Application Logic ---

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    """Main function to run the evaluation script from a config file."""
    import yaml
    from diffevo.config import ExperimentConfig
    from diffevo.orchestrator import Orchestrator
    parser = argparse.ArgumentParser(description='Run a Diffusion Evolution experiment from a configuration file.')
    parser.add_argument('config_path', type=str, help='Path to the YAML configuration file for the experiment.')
    parser.add_argument('--output_dir', type=str, default='results', help='The base directory to save experiment results.')
    args = parser.parse_args()

    logging.info(f"Loading configuration from: {args.config_path}")

    try:
        with open(args.config_path, 'r') as f:
            config_data = yaml.safe_load(f)

        config = ExperimentConfig(**config_data)

        logging.info(f"Successfully loaded configuration: {config.name}")

        orchestrator = Orchestrator(config=config, output_dir=args.output_dir)
        orchestrator.run()

        logging.info("Experiment run completed successfully.")

    except FileNotFoundError:
        logging.error(f"Configuration file not found at: {args.config_path}")
    except Exception as e:
        logging.error(f"An error occurred: {e}", exc_info=True)

if __name__ == '__main__':
    main()
