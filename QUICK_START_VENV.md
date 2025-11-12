# Quick Start with Virtual Environment

## 🚀 Activate Virtual Environment (Windows)

### Option 1: Using PowerShell Script (Easiest)

1. **Right-click** on `activate_venv.ps1` and select **"Run with PowerShell"**

OR

2. **Open PowerShell** in the project directory and run:
   ```powershell
   .\activate_venv.ps1
   ```

### Option 2: Using Batch Script

1. **Double-click** `activate_venv.bat`

OR

2. **Open Command Prompt** in the project directory and run:
   ```cmd
   activate_venv.bat
   ```

### Option 3: Manual Activation (PowerShell)

```powershell
venv\Scripts\Activate.ps1
```

If you get an execution policy error:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then try activating again.

### Option 4: Manual Activation (Command Prompt)

```cmd
venv\Scripts\activate.bat
```

## ✅ Verify Activation

After activation, you should see `(venv)` at the beginning of your prompt:

```
(venv) C:\Users\yashs\Projects\T-shirt>
```

### Check Python Path

```bash
python -c "import sys; print(sys.executable)"
```

Should show:
```
C:\Users\yashs\Projects\T-shirt\venv\Scripts\python.exe
```

## 📦 Install Dependencies

Once venv is activated, install dependencies:

```bash
pip install -r requirements.txt
```

## 🔍 Verify Installation

```bash
pip list
```

You should see all packages installed in the venv.

## 🛑 Deactivate

When done working:

```bash
deactivate
```

## 📚 Full Guide

See [VENV_SETUP.md](VENV_SETUP.md) for complete virtual environment setup guide.

---

**Remember: Always activate venv before installing packages!**

