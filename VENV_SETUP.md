# Virtual Environment Setup Guide

## 🎯 Why Use Virtual Environment?

- **Isolate dependencies**: Keep project dependencies separate from system packages
- **Avoid conflicts**: Different projects can use different package versions
- **Clean environment**: Easy to delete and recreate if needed
- **Best practice**: Recommended for all Python projects

## 🚀 Quick Setup

### Step 1: Activate Virtual Environment

**On Windows (PowerShell):**
```powershell
venv\Scripts\Activate.ps1
```

**On Windows (Command Prompt):**
```cmd
venv\Scripts\activate.bat
```

**On macOS/Linux:**
```bash
source venv/bin/activate
```

### Step 2: Verify Activation

After activation, you should see `(venv)` in your terminal prompt:

```
(venv) C:\Users\yashs\Projects\T-shirt>
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
pip list
```

You should see all the installed packages.

## 📋 Step-by-Step Instructions

### Windows PowerShell

1. **Open PowerShell** in the project directory:
   ```powershell
   cd C:\Users\yashs\Projects\T-shirt
   ```

2. **Activate virtual environment**:
   ```powershell
   venv\Scripts\Activate.ps1
   ```

3. **If you get an execution policy error**, run:
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```
   Then try activating again.

4. **Verify activation** - You should see `(venv)` in the prompt.

5. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

### Windows Command Prompt (CMD)

1. **Open Command Prompt** in the project directory:
   ```cmd
   cd C:\Users\yashs\Projects\T-shirt
   ```

2. **Activate virtual environment**:
   ```cmd
   venv\Scripts\activate.bat
   ```

3. **Verify activation** - You should see `(venv)` in the prompt.

4. **Install dependencies**:
   ```cmd
   pip install -r requirements.txt
   ```

### macOS/Linux

1. **Open Terminal** in the project directory:
   ```bash
   cd ~/Projects/T-shirt
   ```

2. **Activate virtual environment**:
   ```bash
   source venv/bin/activate
   ```

3. **Verify activation** - You should see `(venv)` in the prompt.

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🔍 How to Check if Venv is Active

### Method 1: Check Prompt
Look for `(venv)` at the beginning of your terminal prompt:
```
(venv) C:\Users\yashs\Projects\T-shirt>
```

### Method 2: Check Python Path
```bash
python -c "import sys; print(sys.executable)"
```

If venv is active, the path should include `venv`:
```
C:\Users\yashs\Projects\T-shirt\venv\Scripts\python.exe
```

### Method 3: Check pip Location
```bash
pip --version
```

If venv is active, pip should be from venv:
```
pip 25.3 from C:\Users\yashs\Projects\T-shirt\venv\Lib\site-packages\pip (python 3.13)
```

## 🛑 Deactivating Virtual Environment

When you're done working, deactivate the virtual environment:

```bash
deactivate
```

The `(venv)` indicator will disappear from your prompt.

## 🔄 Recreating Virtual Environment

If you need to recreate the virtual environment:

1. **Deactivate** current venv (if active):
   ```bash
   deactivate
   ```

2. **Delete** the venv folder:
   ```bash
   # Windows
   rmdir /s venv
   
   # macOS/Linux
   rm -rf venv
   ```

3. **Create** new venv:
   ```bash
   python -m venv venv
   ```

4. **Activate** venv:
   ```bash
   # Windows PowerShell
   venv\Scripts\Activate.ps1
   
   # Windows CMD
   venv\Scripts\activate.bat
   
   # macOS/Linux
   source venv/bin/activate
   ```

5. **Install** dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 💡 Tips

### 1. Always Activate Venv First
Always activate the virtual environment before:
- Installing packages
- Running Python scripts
- Using pip

### 2. Add to .gitignore
Make sure `venv/` is in `.gitignore` (it should already be there):
```
venv/
```

### 3. Use Requirements File
Always use `requirements.txt` to install dependencies:
```bash
pip install -r requirements.txt
```

### 4. Update Requirements File
After installing new packages, update requirements:
```bash
pip freeze > requirements.txt
```

### 5. IDE Integration
Most IDEs (VS Code, PyCharm) can automatically detect and use the virtual environment.

## 🐛 Common Issues

### Issue: "Activate.ps1 cannot be loaded"

**Error**: `execution of scripts is disabled on this system`

**Solution**: Run PowerShell as Administrator and execute:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then try activating again.

### Issue: "venv\Scripts\activate.bat" not found

**Solution**: Make sure you're in the project directory:
```bash
cd C:\Users\yashs\Projects\T-shirt
```

### Issue: Packages installed globally instead of venv

**Solution**: Make sure venv is activated before installing:
1. Check if `(venv)` appears in prompt
2. Verify Python path includes `venv`
3. Reactivate venv if needed

### Issue: "Python not found" after activating venv

**Solution**: Make sure Python is installed and in PATH:
```bash
python --version
```

If not found, reinstall Python or add it to PATH.

## 📝 Quick Reference

### Activation Commands

**Windows PowerShell:**
```powershell
venv\Scripts\Activate.ps1
```

**Windows CMD:**
```cmd
venv\Scripts\activate.bat
```

**macOS/Linux:**
```bash
source venv/bin/activate
```

### Deactivation

```bash
deactivate
```

### Installation

```bash
pip install -r requirements.txt
```

### Verification

```bash
pip list
python -c "import sys; print(sys.executable)"
```

## 🎯 Workflow Example

```bash
# 1. Navigate to project directory
cd C:\Users\yashs\Projects\T-shirt

# 2. Activate virtual environment
venv\Scripts\Activate.ps1

# 3. Verify activation (should see (venv) in prompt)
# (venv) C:\Users\yashs\Projects\T-shirt>

# 4. Install dependencies
pip install -r requirements.txt

# 5. Run your scripts
python src/data_generator.py
python src/train_model.py
python src/predict.py

# 6. When done, deactivate
deactivate
```

## 🔗 Related Documentation

- [README.md](README.md) - Main project documentation
- [IMAGE_BASED_GUIDE.md](IMAGE_BASED_GUIDE.md) - Image-based prediction guide
- [requirements.txt](requirements.txt) - Project dependencies

---

**Happy Coding! 🎉**

Remember: Always activate your virtual environment before working on the project!

