
import subprocess
import sys

def main():
    """
    This example demonstrates how to run an experiment using the command-line interface.
    It runs the image_evolution configuration.
    """
    command = [
        sys.executable,
        "run.py",
        "configs/image_evolution.yaml",
        "--smoketest"
    ]

    print(f"Running command: {' '.join(command)}")
    subprocess.run(command, check=True)

if __name__ == "__main__":
    main()
