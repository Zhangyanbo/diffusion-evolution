import os
import sys
import subprocess
import shutil

# --- Environment Setup Script ---

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.path.join(SCRIPT_DIR, ".venv")

def prompt_reset():
    """Prompts the user to reset the environment and returns their choice."""
    while True:
        response = input(f"A virtual environment already exists at '{VENV_DIR}'.\n"
                         "Would you like to reset it? (y/n): ").lower().strip()
        if response in ['y', 'yes']:
            return True
        if response in ['n', 'no']:
            return False
        print("Invalid input. Please enter 'y' or 'n'.")

def setup_environment():
    """
    Sets up the virtual environment, handling creation, dependency installation,
    and user prompts for resetting.
    """
    if os.path.exists(VENV_DIR):
        if not prompt_reset():
            print("Setup aborted. Using the existing environment.")
            sys.exit(0)
        print("Resetting the virtual environment...")
        shutil.rmtree(VENV_DIR)

    print("Creating a new virtual environment...")
    try:
        subprocess.run([sys.executable, "-m", "venv", VENV_DIR], check=True, cwd=SCRIPT_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        venv_python = os.path.join(VENV_DIR, "bin", "python") if sys.platform != "win32" else os.path.join(VENV_DIR, "Scripts", "python.exe")

        print("Installing dependencies...")
        subprocess.run([venv_python, "-m", "pip", "install", "--upgrade", "pip"], check=True, cwd=SCRIPT_DIR, capture_output=True)
        subprocess.run([venv_python, "-m", "pip", "install", "-r", "requirements-dev.txt"], check=True, cwd=SCRIPT_DIR, capture_output=True)
        subprocess.run([venv_python, "-m", "pip", "install", "-e", "."], check=True, cwd=SCRIPT_DIR, capture_output=True)

        print("\n--- Environment setup complete! ---")
        print(f"To activate it, run: source {os.path.join(os.path.basename(VENV_DIR), 'bin', 'activate')}")
        print("You can now run experiments using 'python run.py <config_file>'.")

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
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    setup_environment()
