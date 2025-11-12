# Testing Guide - After Training

## 🎯 Overview

This guide explains how to test your trained models after training. There are two models:
1. **CSV-based Model** (Random Forest) - Predicts from measurements
2. **Image-based Model** (CNN) - Predicts from person images

## 📋 Quick Testing

### CSV-Based Model Testing

```bash
# Test with example predictions
python src/predict.py
```

### Image-Based Model Testing

```bash
# Test with sample images
python src/predict_image.py
```

## 🔍 Detailed Testing Guide

### 1. CSV-Based Model Testing

#### Method 1: Using the Predict Script

```bash
# Run the prediction script
python src/predict.py
```

This will:
- Load the trained model
- Make predictions on example data
- Display results with probabilities

#### Method 2: Test with Custom Data

Create a test script `test_csv_model.py`:

```python
from src.predict import TShirtSizePredictor

# Initialize predictor
predictor = TShirtSizePredictor()

# Test cases
test_cases = [
    {"height": 175, "weight": 75, "chest": 100, "age": 30, "gender": 1, "name": "Male, 175cm"},
    {"height": 165, "weight": 60, "chest": 90, "age": 25, "gender": 0, "name": "Female, 165cm"},
    {"height": 180, "weight": 85, "chest": 110, "age": 35, "gender": 1, "name": "Male, 180cm"},
]

print("=" * 60)
print("Testing CSV-Based Model")
print("=" * 60)

for case in test_cases:
    name = case.pop("name")
    size, probabilities = predictor.predict(**case)
    
    print(f"\n{name}:")
    print(f"  Predicted Size: {size}")
    print(f"  Confidence: {max(probabilities.values()):.2%}")
    print(f"  Probabilities:")
    for sz, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
        print(f"    {sz}: {prob:.2%}")
```

Run it:
```bash
python test_csv_model.py
```

#### Method 3: Test on Test Dataset

Create `test_model_accuracy.py`:

```python
import pandas as pd
from src.predict import TShirtSizePredictor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Load test data
test_data = pd.read_csv('data/tshirt_data.csv')
test_data = test_data.sample(n=200, random_state=42)  # Use 200 samples for testing

# Initialize predictor
predictor = TShirtSizePredictor()

# Make predictions
predictions = []
true_labels = []

for idx, row in test_data.iterrows():
    # Get true label
    true_label = row['size']
    true_labels.append(true_label)
    
    # Make prediction
    predicted_size, _ = predictor.predict(
        height=row['height'],
        weight=row['weight'],
        chest=row['chest'],
        age=row['age'],
        gender=row['gender']
    )
    predictions.append(predicted_size)

# Calculate accuracy
accuracy = accuracy_score(true_labels, predictions)
print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Classification report
print("\nClassification Report:")
print(classification_report(true_labels, predictions))

# Confusion matrix
cm = confusion_matrix(true_labels, predictions)
print("\nConfusion Matrix:")
print(cm)
```

Run it:
```bash
python test_model_accuracy.py
```

### 2. Image-Based Model Testing

#### Method 1: Using the Predict Script

```bash
# Test with sample images
python src/predict_image.py
```

This will:
- Load the trained image model
- Test on sample images from the dataset
- Display predictions with confidence scores

#### Method 2: Test with Single Image

Create `test_single_image.py`:

```python
from src.predict_image import TShirtSizeImagePredictor

# Initialize predictor
predictor = TShirtSizeImagePredictor()

# Test with a single image
image_path = 'data/images/L/L_0001.jpg'  # Replace with your image path

result = predictor.predict_from_image_path(
    image_path,
    detect_person=False,  # Set to True if you want person detection
    show_image=True       # Set to True to display image
)

print("=" * 60)
print("Image-Based Model Test")
print("=" * 60)
print(f"Image: {image_path}")
print(f"Predicted Size: {result['predicted_size']}")
print(f"Confidence: {result['confidence']:.2%}")
print("\nProbabilities:")
for size, prob in sorted(result['probabilities'].items(), 
                        key=lambda x: x[1], reverse=True):
    print(f"  {size}: {prob:.2%}")
```

Run it:
```bash
python test_single_image.py
```

#### Method 3: Test on Test Dataset

Create `test_image_model_accuracy.py`:

```python
import os
import pandas as pd
import numpy as np
from src.predict_image import TShirtSizeImagePredictor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Load metadata
metadata_path = 'data/images/metadata.csv'
if not os.path.exists(metadata_path):
    print("Metadata file not found. Please generate images first.")
    exit(1)

df = pd.read_csv(metadata_path)

# Split into train and test (use same split as training)
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['size'])

# Initialize predictor
predictor = TShirtSizeImagePredictor()

# Make predictions on test set
predictions = []
true_labels = []

print("Testing on test dataset...")
print(f"Test samples: {len(test_df)}")

for idx, row in test_df.iterrows():
    image_path = row['image_path']
    true_label = row['size']
    
    if os.path.exists(image_path):
        try:
            result = predictor.predict_from_image_path(
                image_path,
                detect_person=False,
                show_image=False
            )
            predictions.append(result['predicted_size'])
            true_labels.append(true_label)
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
    else:
        print(f"Image not found: {image_path}")

# Calculate accuracy
if len(predictions) > 0:
    accuracy = accuracy_score(true_labels, predictions)
    print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(true_labels, predictions))
    
    # Confusion matrix
    cm = confusion_matrix(true_labels, predictions)
    print("\nConfusion Matrix:")
    print(cm)
else:
    print("No predictions made. Please check image paths.")
```

Run it:
```bash
python test_image_model_accuracy.py
```

#### Method 4: Test with Your Own Images

Create `test_custom_images.py`:

```python
from src.predict_image import TShirtSizeImagePredictor
import os

# Initialize predictor
predictor = TShirtSizeImagePredictor()

# List of your custom images
custom_images = [
    'path/to/your/image1.jpg',
    'path/to/your/image2.jpg',
    'path/to/your/image3.jpg',
]

print("=" * 60)
print("Testing with Custom Images")
print("=" * 60)

for image_path in custom_images:
    if os.path.exists(image_path):
        try:
            result = predictor.predict_from_image_path(
                image_path,
                detect_person=True,  # Detect person in image
                show_image=True      # Display image with prediction
            )
            
            print(f"\nImage: {os.path.basename(image_path)}")
            print(f"Predicted Size: {result['predicted_size']}")
            print(f"Confidence: {result['confidence']:.2%}")
            print("Probabilities:")
            for size, prob in sorted(result['probabilities'].items(), 
                                    key=lambda x: x[1], reverse=True):
                print(f"  {size}: {prob:.2%}")
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
    else:
        print(f"Image not found: {image_path}")
```

Run it:
```bash
python test_custom_images.py
```

## 📊 Evaluation Metrics

### CSV-Based Model Metrics

```python
from src.predict import TShirtSizePredictor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd

# Load test data
test_data = pd.read_csv('data/tshirt_data.csv')
test_data = test_data.sample(n=200, random_state=42)

predictor = TShirtSizePredictor()

predictions = []
true_labels = []

for idx, row in test_data.iterrows():
    true_labels.append(row['size'])
    size, _ = predictor.predict(
        height=row['height'],
        weight=row['weight'],
        chest=row['chest'],
        age=row['age'],
        gender=row['gender']
    )
    predictions.append(size)

# Calculate metrics
accuracy = accuracy_score(true_labels, predictions)
precision = precision_score(true_labels, predictions, average='weighted')
recall = recall_score(true_labels, predictions, average='weighted')
f1 = f1_score(true_labels, predictions, average='weighted')

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
```

### Image-Based Model Metrics

```python
from src.image_model import TShirtSizeImageClassifier
from src.image_data_generator import ImageDatasetGenerator
from sklearn.model_selection import train_test_split
import numpy as np

# Load data
generator = ImageDatasetGenerator(output_dir='data/images')
images, labels, size_classes = generator.load_image_dataset()

# Split data (same as training)
train_images, test_images, train_labels, test_labels = train_test_split(
    images, labels, test_size=0.2, random_state=42, stratify=np.argmax(labels, axis=1)
)

# Load model
classifier = TShirtSizeImageClassifier()
classifier.load_model('models/tshirt_size_image_model.h5')

# Evaluate model
results = classifier.evaluate(test_images, test_labels)
print(f"Test Loss: {results['loss']:.4f}")
print(f"Test Accuracy: {results['accuracy']:.4f}")
```

## 🎯 Interactive Testing

### CSV-Based Interactive Test

Create `interactive_test_csv.py`:

```python
from src.predict import TShirtSizePredictor

predictor = TShirtSizePredictor()

print("=" * 60)
print("Interactive CSV-Based Model Test")
print("=" * 60)
print("Enter measurements to predict T-shirt size")
print("(Press Ctrl+C to exit)")
print()

while True:
    try:
        height = float(input("Height (cm): "))
        weight = float(input("Weight (kg): "))
        chest = float(input("Chest size (cm): "))
        age = int(input("Age (years): "))
        gender = int(input("Gender (0: Female, 1: Male): "))
        
        size, probabilities = predictor.predict(height, weight, chest, age, gender)
        
        print(f"\nPredicted Size: {size}")
        print(f"Confidence: {max(probabilities.values()):.2%}")
        print("Probabilities:")
        for sz, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
            print(f"  {sz}: {prob:.2%}")
        print()
        
    except KeyboardInterrupt:
        print("\nExiting...")
        break
    except Exception as e:
        print(f"Error: {e}\n")
```

Run it:
```bash
python interactive_test_csv.py
```

### Image-Based Interactive Test

Create `interactive_test_image.py`:

```python
from src.predict_image import TShirtSizeImagePredictor
import os

predictor = TShirtSizeImagePredictor()

print("=" * 60)
print("Interactive Image-Based Model Test")
print("=" * 60)
print("Enter image path to predict T-shirt size")
print("(Press Ctrl+C to exit)")
print()

while True:
    try:
        image_path = input("Image path: ").strip()
        
        if not os.path.exists(image_path):
            print("Image not found. Please check the path.\n")
            continue
        
        result = predictor.predict_from_image_path(
            image_path,
            detect_person=True,
            show_image=True
        )
        
        print(f"\nPredicted Size: {result['predicted_size']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print("Probabilities:")
        for size, prob in sorted(result['probabilities'].items(), 
                                key=lambda x: x[1], reverse=True):
            print(f"  {size}: {prob:.2%}")
        print()
        
    except KeyboardInterrupt:
        print("\nExiting...")
        break
    except Exception as e:
        print(f"Error: {e}\n")
```

Run it:
```bash
python interactive_test_image.py
```

## 📝 Testing Checklist

### Before Testing

- [ ] Model trained successfully
- [ ] Model files exist in `models/` directory
- [ ] Test data available
- [ ] Dependencies installed
- [ ] Virtual environment activated (if using)

### CSV-Based Model Testing

- [ ] Test with example predictions
- [ ] Test with custom data
- [ ] Test on test dataset
- [ ] Check accuracy metrics
- [ ] Verify predictions make sense

### Image-Based Model Testing

- [ ] Test with sample images
- [ ] Test with single image
- [ ] Test on test dataset
- [ ] Test with custom images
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

### Issue: "Low accuracy"
**Solution**:
- Check data quality
- Retrain with more data
- Adjust model parameters
- Check for data leakage

### Issue: "Import errors"
**Solution**: Install dependencies
```bash
pip install -r requirements.txt
```

## 📚 Related Documentation

- [README.md](README.md) - Main project documentation
- [IMAGE_BASED_GUIDE.md](IMAGE_BASED_GUIDE.md) - Image-based guide
- [DOCUMENTATION.md](DOCUMENTATION.md) - Complete documentation

---

**Happy Testing! 🎉**

For more details, see the main documentation files.

