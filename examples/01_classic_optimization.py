
import subprocess
import sys

def main():
    """
    This example demonstrates how to run an experiment using the command-line interface.
    It runs the smoketest configuration, which uses the DiffEvo optimizer on the TwoPeakDensity problem.
    """
    command = [
        sys.executable,
        "run.py",
        "configs/smoketest.yaml",
        "--smoketest"
    ]

    print(f"Running command: {' '.join(command)}")
    subprocess.run(command, check=True)

if __name__ == "__main__":
    main()
