# PowerShell script for setting up the T-shirt Size Prediction project
# This script handles Python 3.13 compatibility issues

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "T-shirt Size Prediction - Environment Setup" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Check if virtual environment is activated
if (-not $env:VIRTUAL_ENV) {
    Write-Host "`nWarning: Virtual environment not activated." -ForegroundColor Yellow
    Write-Host "Please activate it first: venv\Scripts\activate" -ForegroundColor Yellow
    Write-Host "`nPress any key to continue anyway, or Ctrl+C to exit..." -ForegroundColor Yellow
    $null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
}

# Step 1: Upgrade pip
Write-Host "`n[Step 1] Upgrading pip..." -ForegroundColor Green
python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to upgrade pip" -ForegroundColor Red
    exit 1
}

# Step 2: Install build tools
Write-Host "`n[Step 2] Installing build tools (setuptools, wheel)..." -ForegroundColor Green
python -m pip install --upgrade setuptools wheel
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to install build tools" -ForegroundColor Red
    exit 1
}

# Step 3: Install core packages
Write-Host "`n[Step 3] Installing core ML libraries..." -ForegroundColor Green
python -m pip install numpy pandas scikit-learn
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to install core libraries" -ForegroundColor Red
    exit 1
}

# Step 4: Install visualization packages
Write-Host "`n[Step 4] Installing visualization libraries..." -ForegroundColor Green
python -m pip install matplotlib seaborn
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to install visualization libraries" -ForegroundColor Red
    exit 1
}

# Step 5: Install remaining packages
Write-Host "`n[Step 5] Installing remaining dependencies..." -ForegroundColor Green
python -m pip install joblib jupyter ipykernel
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to install remaining dependencies" -ForegroundColor Red
    exit 1
}

# Verify installation
Write-Host "`n[Step 6] Verifying installation..." -ForegroundColor Green
python -c "import numpy, pandas, sklearn, matplotlib, seaborn, joblib; print('✓ All packages installed successfully!'); print(f'  numpy: {numpy.__version__}'); print(f'  pandas: {pandas.__version__}'); print(f'  scikit-learn: {sklearn.__version__}'); print(f'  matplotlib: {matplotlib.__version__}'); print(f'  seaborn: {seaborn.__version__}'); print(f'  joblib: {joblib.__version__}')"

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n============================================================" -ForegroundColor Cyan
    Write-Host "Setup completed successfully!" -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "`nNext steps:" -ForegroundColor Yellow
    Write-Host "1. Generate dataset: python src/data_generator.py" -ForegroundColor White
    Write-Host "2. Train model: python src/train_model.py" -ForegroundColor White
    Write-Host "3. Make predictions: python src/predict.py" -ForegroundColor White
} else {
    Write-Host "`nSetup encountered errors. Please check the output above." -ForegroundColor Red
    exit 1
}

