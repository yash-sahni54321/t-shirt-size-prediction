"""
Setup script to install dependencies with Python 3.13 compatibility
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Running: {command}")
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            capture_output=True,
            text=True
        )
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error: {e.stderr}")
        return False

def main():
    print("=" * 60)
    print("T-shirt Size Prediction - Environment Setup")
    print("=" * 60)
    print(f"Python version: {sys.version}")
    
    # Step 1: Upgrade pip
    if not run_command(
        f"{sys.executable} -m pip install --upgrade pip",
        "Step 1: Upgrading pip"
    ):
        print("Failed to upgrade pip. Please run manually: python -m pip install --upgrade pip")
        return False
    
    # Step 2: Install build tools first
    if not run_command(
        f"{sys.executable} -m pip install --upgrade setuptools wheel",
        "Step 2: Installing build tools (setuptools, wheel)"
    ):
        print("Failed to install build tools.")
        return False
    
    # Step 3: Install core dependencies
    if not run_command(
        f"{sys.executable} -m pip install numpy pandas scikit-learn",
        "Step 3: Installing core ML libraries"
    ):
        print("Failed to install core libraries.")
        return False
    
    # Step 4: Install visualization libraries
    if not run_command(
        f"{sys.executable} -m pip install matplotlib seaborn",
        "Step 4: Installing visualization libraries"
    ):
        print("Failed to install visualization libraries.")
        return False
    
    # Step 5: Install remaining dependencies
    if not run_command(
        f"{sys.executable} -m pip install joblib jupyter ipykernel",
        "Step 5: Installing remaining dependencies"
    ):
        print("Failed to install remaining dependencies.")
        return False
    
    # Step 6: Verify installation
    print("\n" + "=" * 60)
    print("Verifying installation...")
    print("=" * 60)
    
    try:
        import numpy
        import pandas
        import sklearn
        import matplotlib
        import seaborn
        import joblib
        print("✓ All packages installed successfully!")
        print(f"  numpy: {numpy.__version__}")
        print(f"  pandas: {pandas.__version__}")
        print(f"  scikit-learn: {sklearn.__version__}")
        print(f"  matplotlib: {matplotlib.__version__}")
        print(f"  seaborn: {seaborn.__version__}")
        print(f"  joblib: {joblib.__version__}")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n" + "=" * 60)
        print("Setup completed successfully!")
        print("=" * 60)
        print("\nNext steps:")
        print("1. Generate dataset: python src/data_generator.py")
        print("2. Train model: python src/train_model.py")
        print("3. Make predictions: python src/predict.py")
    else:
        print("\n" + "=" * 60)
        print("Setup encountered errors. Please check the output above.")
        print("=" * 60)
        sys.exit(1)

