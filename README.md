# T-shirt Size Prediction Project

A machine learning project that predicts T-shirt sizes based on body measurements using Random Forest classification.

## 📚 Documentation

**📖 [Documentation Index](DOCS_INDEX.md)** - Complete index of all documentation files

- **[Complete Documentation](DOCUMENTATION.md)** - Comprehensive guide covering how the project works, how it was built, ML concepts, code walkthrough, and learning resources
- **[Image-Based Guide](IMAGE_BASED_GUIDE.md)** - **NEW!** Complete guide for image-based T-shirt size prediction using deep learning
- **[Presentation Guide](PRESENTATION_GUIDE.md)** - Step-by-step presentation guide for teaching students about the project
- **[Quick Reference](QUICK_REFERENCE.md)** - Quick reference guide with commands, code snippets, and troubleshooting tips
- **[Architecture Diagrams](ARCHITECTURE.md)** - Visual architecture and data flow diagrams

## 🆕 New Feature: Image-Based Prediction

**Now you can predict T-shirt sizes from person images!**

### Quick Start (Image-Based)

```bash
# 1. Generate image dataset
python src/image_data_generator.py

# 2. Train image model
python src/train_image_model.py

# 3. Test the model
python src/predict_image.py
# Or test with sample images
python test_image_model.py
```

### Usage Example

```python
from src.predict_image import TShirtSizeImagePredictor

predictor = TShirtSizeImagePredictor()
result = predictor.predict_from_image_path('person_image.jpg', show_image=True)
print(f"Predicted Size: {result['predicted_size']}")
print(f"Confidence: {result['confidence']:.2%}")
```

**See [IMAGE_BASED_GUIDE.md](IMAGE_BASED_GUIDE.md) for complete documentation.**
**See [TESTING_GUIDE.md](TESTING_GUIDE.md) for complete testing guide.**

## 📋 Project Overview

This project uses machine learning to predict the appropriate T-shirt size (XS, S, M, L, XL, XXL) based on:
- Height (cm)
- Weight (kg)
- Chest size (cm)
- Age (years)
- Gender (0: Female, 1: Male)

## 🚀 Quick Start

### Step 1: Set Up the Environment

**Python Version Requirements:**
- Python 3.8 or higher (Python 3.11 or 3.12 recommended for best compatibility)
- Python 3.13 is supported but may require additional setup steps

1. **Create a virtual environment** (recommended):
```bash
python -m venv venv
```

2. **Activate the virtual environment** (IMPORTANT: Do this before installing packages):
   
   **On Windows (PowerShell):**
   ```powershell
   venv\Scripts\Activate.ps1
   ```
   
   If you get an execution policy error, run:
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```
   
   **On Windows (CMD):**
   ```cmd
   venv\Scripts\activate.bat
   ```
   
   **On macOS/Linux:**
   ```bash
   source venv/bin/activate
   ```
   
   **Verify activation**: You should see `(venv)` at the beginning of your prompt:
   ```
   (venv) C:\Users\yashs\Projects\T-shirt>
   ```
   
   📖 **See [VENV_SETUP.md](VENV_SETUP.md) for detailed virtual environment setup guide**

3. **Install dependencies**:

   **Option A: Automatic Setup (Recommended for Python 3.13)**
   ```bash
   python setup_environment.py
   ```
   This script will handle Python 3.13 compatibility issues automatically.

   **Option B: Manual Installation**
   ```bash
   # First, upgrade pip and build tools
   python -m pip install --upgrade pip setuptools wheel
   
   # Then install dependencies
   pip install -r requirements.txt
   ```

   **Option C: Step-by-step Installation (If Option A fails)**
   ```bash
   # Upgrade pip
   python -m pip install --upgrade pip
   
   # Install build tools
   python -m pip install --upgrade setuptools wheel
   
   # Install core packages
   pip install numpy pandas scikit-learn
   pip install matplotlib seaborn joblib
   pip install jupyter ipykernel
   ```

### Step 2: Generate Dataset

Generate a synthetic dataset for training:
```bash
python src/data_generator.py
```

This will create `data/tshirt_data.csv` with 1000 samples.

### Step 3: Train the Model

Train the machine learning model:
```bash
python src/train_model.py
```

This will:
- Load and preprocess the data
- Split data into training and testing sets
- Train a Random Forest classifier
- Evaluate the model performance
- Save the trained model to `models/tshirt_size_model.pkl`
- Generate visualization plots (confusion matrix and feature importance)

### Step 4: Test the Model

**Quick Test:**
```bash
python src/predict.py
```

**Test with Custom Data:**
```bash
python test_csv_model.py
```

**Test Model Accuracy:**
```bash
python test_model_accuracy.py
```

**Or use the predictor in your own code:**
```python
from src.predict import TShirtSizePredictor

# Initialize predictor
predictor = TShirtSizePredictor()

# Predict size for a single person
size, probabilities = predictor.predict(
    height=175,  # cm
    weight=75,   # kg
    chest=100,   # cm
    age=30,      # years
    gender=1     # 1: Male, 0: Female
)

print(f"Predicted Size: {size}")
print(f"Probabilities: {probabilities}")
```

📖 **See [TESTING_GUIDE.md](TESTING_GUIDE.md) for complete testing documentation**

## 📁 Project Structure

```
T-shirt/
│
├── data/                          # Dataset directory
│   └── tshirt_data.csv           # Generated dataset
│
├── models/                        # Trained models directory
│   ├── tshirt_size_model.pkl     # Trained model
│   ├── label_encoder.pkl         # Label encoder
│   ├── feature_columns.pkl       # Feature columns
│   ├── confusion_matrix.png      # Confusion matrix visualization
│   └── feature_importance.png    # Feature importance plot
│
├── src/                           # Source code
│   ├── __init__.py
│   ├── data_generator.py         # Dataset generation script
│   ├── train_model.py            # Model training script
│   └── predict.py                # Prediction script
│
├── requirements.txt               # Python dependencies
├── .gitignore                    # Git ignore file
└── README.md                     # Project documentation
```

## 🔧 Step-by-Step Build Instructions

### 1. Environment Setup
- Install Python 3.8 or higher
- Create and activate a virtual environment
- Install all required packages from `requirements.txt`

### 2. Data Preparation
- Run `data_generator.py` to create synthetic data
- Alternatively, replace `data/tshirt_data.csv` with your own dataset
- Ensure your dataset has columns: `height`, `weight`, `chest`, `age`, `gender`, `size`

### 3. Model Training
- Run `train_model.py` to train the model
- The script will automatically:
  - Load and preprocess data
  - Split data (80% training, 20% testing)
  - Train Random Forest classifier
  - Evaluate performance
  - Save model and visualizations

### 4. Model Evaluation
- Check the accuracy score in the console output
- Review the confusion matrix plot in `models/confusion_matrix.png`
- Check feature importance in `models/feature_importance.png`

### 5. Making Predictions
- Use `predict.py` for example predictions
- Import `TShirtSizePredictor` class in your own scripts
- Provide measurements to get size predictions

## 📊 Model Details

- **Algorithm**: Random Forest Classifier
- **Features**: Height, Weight, Chest, Age, Gender
- **Target**: T-shirt Size (XS, S, M, L, XL, XXL)
- **Evaluation Metric**: Accuracy, Classification Report, Confusion Matrix

## 🎯 Usage Examples

### Single Prediction
```python
from src.predict import TShirtSizePredictor

predictor = TShirtSizePredictor()
size, probs = predictor.predict(height=175, weight=75, chest=100, age=30, gender=1)
print(f"Predicted Size: {size}")
```

### Batch Prediction
```python
import pandas as pd
from src.predict import TShirtSizePredictor

predictor = TShirtSizePredictor()

data = pd.DataFrame([
    {"height": 175, "weight": 75, "chest": 100, "age": 30, "gender": 1},
    {"height": 165, "weight": 60, "chest": 90, "age": 25, "gender": 0},
])

results = predictor.predict_batch(data)
print(results[['height', 'weight', 'predicted_size']])
```

## 🔄 Customization

### Using Your Own Dataset
1. Replace `data/tshirt_data.csv` with your dataset
2. Ensure it has the required columns: `height`, `weight`, `chest`, `age`, `gender`, `size`
3. Run `train_model.py` to retrain the model

### Adjusting Model Parameters
Edit `src/train_model.py` and modify the `train_model()` function:
```python
model = RandomForestClassifier(
    n_estimators=200,      # Increase number of trees
    max_depth=15,          # Adjust tree depth
    min_samples_split=10,  # Adjust split criteria
    random_state=42
)
```

### Adding New Features
1. Update `data_generator.py` to include new features
2. Modify `preprocess_data()` in `train_model.py` to include new features
3. Retrain the model

## 📈 Next Steps

1. **Improve the Model**:
   - Try different algorithms (SVM, XGBoost, Neural Networks)
   - Perform hyperparameter tuning
   - Use cross-validation for better evaluation

2. **Enhance the Dataset**:
   - Collect real-world data
   - Add more features (waist, shoulder width, etc.)
   - Increase dataset size

3. **Create a Web Application**:
   - Build a Flask/FastAPI REST API
   - Create a web interface for predictions
   - Deploy the model

4. **Model Deployment**:
   - Containerize with Docker
   - Deploy to cloud platforms (AWS, GCP, Azure)
   - Create an API endpoint

## 🐛 Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'distutils'" (Python 3.13)
**Problem**: Python 3.13 removed the `distutils` module, causing installation errors with older packages.

**Solution**: 
1. Use the automatic setup script: `python setup_environment.py`
2. Or manually install build tools first:
   ```bash
   python -m pip install --upgrade pip setuptools wheel
   pip install -r requirements.txt
   ```
3. If issues persist, try installing packages individually:
   ```bash
   pip install --upgrade setuptools wheel
   pip install numpy pandas scikit-learn matplotlib seaborn joblib
   ```
4. **Alternative**: Use Python 3.11 or 3.12 for better compatibility (recommended)

### Issue: "Data file not found"
**Solution**: Run `python src/data_generator.py` first to generate the dataset.

### Issue: "Model files not found"
**Solution**: Run `python src/train_model.py` first to train and save the model.

### Issue: Import errors
**Solution**: 
1. Make sure you've activated the virtual environment
2. Install all dependencies: `pip install -r requirements.txt`
3. If using Python 3.13, run `python setup_environment.py` instead

### Issue: Package installation fails
**Solution**:
1. Upgrade pip: `python -m pip install --upgrade pip`
2. Clear pip cache: `pip cache purge`
3. Try installing without cache: `pip install --no-cache-dir -r requirements.txt`
4. Use the setup script: `python setup_environment.py`

## 📝 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Feel free to fork this project and submit pull requests for any improvements!

## 📧 Contact

For questions or suggestions, please open an issue in the repository.

---

**Happy Coding! 🎉**

