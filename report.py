import subprocess
import sys
import os

# --- Experiment Sequencing and Reporting Script ---

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.path.join(SCRIPT_DIR, ".venv")
RUN_PY = os.path.join(SCRIPT_DIR, "run.py")

def get_venv_python():
    """Returns the path to the python executable in the virtual environment."""
    if sys.platform != "win32":
        return os.path.join(VENV_DIR, "bin", "python")
    return os.path.join(VENV_DIR, "Scripts", "python.exe")

def run_experiment(config_path, smoketest=False):
    """Runs a single experiment using run.py."""
    venv_python = get_venv_python()
    if not os.path.exists(venv_python):
        print(f"Error: Virtual environment python not found at '{venv_python}'.")
        print("Please run 'python init.py' first.")
        sys.exit(1)

    cmd = [venv_python, RUN_PY, config_path]
    if smoketest:
        cmd.append('--smoketest')

    print(f"--- Running experiment: {' '.join(cmd)} ---")
    try:
        subprocess.run(cmd, check=True)
        print(f"--- Experiment '{config_path}' completed successfully. ---")
    except subprocess.CalledProcessError as e:
        print(f"--- ERROR: Experiment '{config_path}' failed with exit code {e.returncode}. ---", file=sys.stderr)
    except FileNotFoundError:
        print(f"--- ERROR: Could not find 'run.py' at '{RUN_PY}'. ---", file=sys.stderr)


def main():
    """Runs a sequence of experiments and generates a report."""
    # For now, we only run the smoketest as a demonstration.
    # In the future, this could be expanded to run a full suite of experiments.
    experiments = [
        'configs/smoketest.yaml'
    ]

    print("--- Starting experiment sequence for report generation ---")

    for experiment in experiments:
        run_experiment(experiment, smoketest=True)

    print("\n--- All experiments completed. ---")
    # In the future, a report generation step would be added here.
    print("Report generation is not yet implemented.")


if __name__ == '__main__':
    main()
