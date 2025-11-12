# Quick Testing Guide

## 🚀 Quick Testing After Training

### CSV-Based Model Testing

#### 1. Quick Test (Example Predictions)
```bash
python src/predict.py
```

#### 2. Test with Custom Data
```bash
python test_csv_model.py
```

#### 3. Test Model Accuracy
```bash
python test_model_accuracy.py
```

### Image-Based Model Testing

#### 1. Quick Test (Sample Images)
```bash
python src/predict_image.py
```

#### 2. Test with Sample Images
```bash
python test_image_model.py
```

#### 3. Test with Your Own Image
```python
from src.predict_image import TShirtSizeImagePredictor

predictor = TShirtSizeImagePredictor()
result = predictor.predict_from_image_path('your_image.jpg', show_image=True)
print(f"Predicted Size: {result['predicted_size']}")
```

## 📊 What Each Test Does

### `src/predict.py` (CSV-Based)
- Loads trained model
- Makes predictions on example data
- Displays results with probabilities

### `test_csv_model.py` (CSV-Based)
- Tests with custom test cases
- Shows predictions and confidence scores
- Displays probability distribution

### `test_model_accuracy.py` (CSV-Based)
- Tests on test dataset
- Calculates accuracy metrics
- Generates confusion matrix
- Creates visualization

### `src/predict_image.py` (Image-Based)
- Loads trained image model
- Tests on sample images from dataset
- Displays predictions with confidence

### `test_image_model.py` (Image-Based)
- Tests on sample images
- Shows expected vs predicted sizes
- Displays accuracy per image
- Shows top probabilities

## 🎯 Expected Results

### CSV-Based Model
- **Accuracy**: 85-95%
- **Test Time**: <1 second
- **Output**: Size prediction with probabilities

### Image-Based Model
- **Accuracy**: 70-85%
- **Test Time**: <1 second per image
- **Output**: Size prediction with confidence scores

## 📝 Testing Checklist

### Before Testing
- [ ] Model trained successfully
- [ ] Model files exist in `models/` directory
- [ ] Test data available
- [ ] Dependencies installed
- [ ] Virtual environment activated

### CSV-Based Model
- [ ] Run `python src/predict.py`
- [ ] Run `python test_csv_model.py`
- [ ] Run `python test_model_accuracy.py`
- [ ] Check accuracy metrics
- [ ] Verify predictions make sense

### Image-Based Model
- [ ] Run `python src/predict_image.py`
- [ ] Run `python test_image_model.py`
- [ ] Test with your own images
- [ ] Check accuracy metrics
- [ ] Verify predictions make sense

## 🐛 Troubleshooting

### Issue: "Model not found"
**Solution**: Train the model first
```bash
# CSV-based
python src/train_model.py

# Image-based
python src/train_image_model.py
```

### Issue: "Test data not found"
**Solution**: Generate test data
```bash
# CSV-based
python src/data_generator.py

# Image-based
python src/image_data_generator.py
```

### Issue: "Import errors"
**Solution**: Install dependencies
```bash
pip install -r requirements.txt
```

### Issue: "Low accuracy"
**Solution**:
- Check data quality
- Retrain with more data
- Adjust model parameters
- Check for data leakage

## 📚 Related Documentation

- [TESTING_GUIDE.md](TESTING_GUIDE.md) - Complete testing guide
- [README.md](README.md) - Main documentation
- [IMAGE_BASED_GUIDE.md](IMAGE_BASED_GUIDE.md) - Image-based guide

---

**Happy Testing! 🎉**

For more details, see [TESTING_GUIDE.md](TESTING_GUIDE.md).

