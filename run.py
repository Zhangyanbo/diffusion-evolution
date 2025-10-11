import os
import sys
import subprocess

# --- Virtual Environment Bootstrapping ---

# Get the directory where run.py is located and project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.path.join(SCRIPT_DIR, ".venv")

def in_virtual_environment():
    """
    Returns True if the script is running in the project's virtual environment.
    """
    # Check if the Python executable is within the project's venv directory
    return sys.prefix == VENV_DIR

def bootstrap():
    """
    Creates a virtual environment, installs dependencies,
    and re-launches the script within it.
    """
    print("First-time setup: Creating a virtual environment and installing dependencies. Please wait...")

    # Create venv if it doesn't exist
    if not os.path.exists(VENV_DIR):
        subprocess.run(
            [sys.executable, "-m", "venv", VENV_DIR],
            check=True, cwd=SCRIPT_DIR,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    # Determine platform-specific executable paths
    if sys.platform == "win32":
        venv_python = os.path.join(VENV_DIR, "Scripts", "python.exe")
    else:
        venv_python = os.path.join(VENV_DIR, "bin", "python")

    # Install dependencies, hiding the output
    subprocess.run(
        [venv_python, "-m", "pip", "install", "-r", "requirements-dev.txt"],
        check=True, cwd=SCRIPT_DIR,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    subprocess.run(
        [venv_python, "-m", "pip", "install", "-e", "."],
        check=True, cwd=SCRIPT_DIR,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

    # Relaunch the script
    print("Setup complete. Running the script...")
    os.execv(venv_python, [venv_python, "main.py"] + sys.argv[1:])

# Only bootstrap if not already in a venv
if not in_virtual_environment():
    bootstrap()

# --- Original Script ---
import main

if __name__ == '__main__':
    main.main()
