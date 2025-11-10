# T-shirt Size Prediction - Quick Reference Guide

## 🚀 Quick Start Commands

```bash
# 1. Generate dataset
python src/data_generator.py

# 2. Train model
python src/train_model.py

# 3. Make predictions
python src/predict.py
```

## 📊 Project Structure

```
T-shirt/
├── data/              # Dataset (generated)
├── models/            # Trained models (generated)
├── src/               # Source code
│   ├── data_generator.py
│   ├── train_model.py
│   └── predict.py
├── requirements.txt   # Dependencies
└── README.md         # Main documentation
```

## 🔑 Key Concepts

### Machine Learning Pipeline
```
Data → Preprocessing → Training → Model → Prediction → Output
```

### Random Forest
- **Type**: Ensemble learning (multiple decision trees)
- **How**: Each tree votes, majority wins
- **Why**: Robust, handles non-linear relationships

### Data Split
- **Training**: 80% (teach the model)
- **Testing**: 20% (evaluate the model)

## 💻 Code Snippets

### Generate Data
```python
from src.data_generator import generate_tshirt_data
df = generate_tshirt_data(n_samples=1000)
```

### Train Model
```python
python src/train_model.py
```

### Make Prediction
```python
from src.predict import TShirtSizePredictor

predictor = TShirtSizePredictor()
size, probs = predictor.predict(
    height=175, weight=75, chest=100, age=30, gender=1
)
print(f"Predicted Size: {size}")
```

## 📈 Model Parameters

### Random Forest
- **n_estimators**: 100 (number of trees)
- **max_depth**: 10 (maximum tree depth)
- **min_samples_split**: 5 (minimum samples to split)
- **min_samples_leaf**: 2 (minimum samples in leaf)

## 🎯 Features

### Input Features
- **height**: Height in cm
- **weight**: Weight in kg
- **chest**: Chest size in cm
- **age**: Age in years
- **gender**: 0 (Female) or 1 (Male)

### Output
- **size**: XS, S, M, L, XL, or XXL
- **probabilities**: Confidence scores for each size

## 📊 Evaluation Metrics

### Accuracy
- Percentage of correct predictions
- Typically 85-95%

### Confusion Matrix
- Shows which sizes are confused
- Saved as: `models/confusion_matrix.png`

### Feature Importance
- Shows which features matter most
- Saved as: `models/feature_importance.png`

## 🔧 Common Tasks

### Add New Feature
1. Update `data_generator.py`
2. Update `train_model.py` preprocessing
3. Retrain model
4. Update `predict.py`

### Change Model Parameters
```python
# In train_model.py
model = RandomForestClassifier(
    n_estimators=200,  # Increase trees
    max_depth=15,      # Increase depth
)
```

### Use Different Algorithm
```python
# Replace RandomForestClassifier with:
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
```

## 🐛 Troubleshooting

### Issue: ModuleNotFoundError
**Solution**: Install dependencies
```bash
pip install -r requirements.txt
```

### Issue: File not found
**Solution**: Generate data first
```bash
python src/data_generator.py
```

### Issue: Model not found
**Solution**: Train model first
```bash
python src/train_model.py
```

## 📚 Key Files

### `src/data_generator.py`
- Generates synthetic dataset
- Creates CSV file with measurements and sizes

### `src/train_model.py`
- Trains Random Forest model
- Evaluates performance
- Saves model and visualizations

### `src/predict.py`
- Loads trained model
- Makes predictions
- Returns size and probabilities

## 🎓 Learning Checklist

### Beginner
- [ ] Understand what machine learning is
- [ ] Run the project end-to-end
- [ ] Understand the data flow
- [ ] Make predictions

### Intermediate
- [ ] Understand Random Forest algorithm
- [ ] Modify model parameters
- [ ] Add new features
- [ ] Improve accuracy

### Advanced
- [ ] Try different algorithms
- [ ] Implement hyperparameter tuning
- [ ] Create web application
- [ ] Deploy model

## 🔗 Important Links

### Documentation
- **Full Documentation**: `DOCUMENTATION.md`
- **Presentation Guide**: `PRESENTATION_GUIDE.md`
- **Quick Start**: `README.md`

### External Resources
- **Scikit-learn**: https://scikit-learn.org/
- **Pandas**: https://pandas.pydata.org/
- **NumPy**: https://numpy.org/
- **Kaggle Learn**: https://www.kaggle.com/learn

## 💡 Tips

### For Learning
1. **Start simple**: Understand basics first
2. **Experiment**: Try different parameters
3. **Practice**: Build your own projects
4. **Ask questions**: Use communities and forums
5. **Read code**: Study the source code

### For Improvement
1. **More data**: Collect more training samples
2. **Better features**: Add relevant features
3. **Tune parameters**: Optimize model settings
4. **Try algorithms**: Test different ML algorithms
5. **Evaluate thoroughly**: Use multiple metrics

## 📝 Notes

### Model Performance
- Accuracy depends on data quality
- More data usually improves accuracy
- Feature engineering is crucial
- Hyperparameter tuning helps

### Best Practices
- Always split data (train/test)
- Evaluate on unseen data
- Save models for reuse
- Document your code
- Version control your work

---

**Keep this guide handy for quick reference! 📌**

