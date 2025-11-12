@echo off
REM Batch script to activate virtual environment
REM Run this script to activate the venv

echo Activating virtual environment...

REM Check if venv exists
if exist "venv\Scripts\activate.bat" (
    REM Activate virtual environment
    call venv\Scripts\activate.bat
    
    echo Virtual environment activated!
    echo You should see (venv) at the beginning of your prompt.
    echo.
    echo To verify, run: python -c "import sys; print(sys.executable)"
    echo.
    echo To deactivate, run: deactivate
) else (
    echo Error: Virtual environment not found!
    echo Please create it first: python -m venv venv
)

