# PowerShell script to activate virtual environment
# Run this script to activate the venv

Write-Host "Activating virtual environment..." -ForegroundColor Green

# Check if venv exists
if (Test-Path "venv\Scripts\Activate.ps1") {
    # Activate virtual environment
    & "venv\Scripts\Activate.ps1"
    
    Write-Host "Virtual environment activated!" -ForegroundColor Green
    Write-Host "You should see (venv) at the beginning of your prompt." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "To verify, run: python -c 'import sys; print(sys.executable)'" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "To deactivate, run: deactivate" -ForegroundColor Cyan
} else {
    Write-Host "Error: Virtual environment not found!" -ForegroundColor Red
    Write-Host "Please create it first: python -m venv venv" -ForegroundColor Yellow
}

