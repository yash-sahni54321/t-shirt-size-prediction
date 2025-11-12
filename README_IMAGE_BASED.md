# Image-Based T-shirt Size Prediction - Quick Reference

## 🎯 Overview

Predict T-shirt sizes from **person images** using **Deep Learning** and **Computer Vision**.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install tensorflow keras opencv-python Pillow scikit-image albumentations
```

Or install all dependencies:

```bash
pip install -r requirements.txt
```

### 2. Generate Image Dataset

```bash
# Generate CSV data (if not already done)
python src/data_generator.py

# Generate images from CSV
python src/image_data_generator.py
```

### 3. Train Model

```bash
python src/train_image_model.py
```

### 4. Predict from Images

```bash
python src/predict_image.py
```

## 💻 Usage

### Predict from Single Image

```python
from src.predict_image import TShirtSizeImagePredictor

predictor = TShirtSizeImagePredictor()
result = predictor.predict_from_image_path('person_image.jpg', show_image=True)

print(f"Predicted Size: {result['predicted_size']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Predict from Multiple Images

```python
image_paths = ['image1.jpg', 'image2.jpg', 'image3.jpg']
results = predictor.predict_batch(image_paths)

for result in results:
    print(f"{result['image_path']}: {result['predicted_size']}")
```

## 📁 Project Structure

```
data/
└── images/
    ├── XS/          # XS size images
    ├── S/           # S size images
    ├── M/           # M size images
    ├── L/           # L size images
    ├── XL/          # XL size images
    ├── XXL/         # XXL size images
    └── metadata.csv # Image metadata

models/
├── tshirt_size_image_model.h5  # Trained model
└── image_size_classes.pkl      # Size classes
```

## 🔧 Configuration

### Use Different Base Models

```python
# MobileNet (fast, mobile-friendly)
classifier = TShirtSizeImageClassifier(base_model='mobilenet')

# ResNet (better accuracy)
classifier = TShirtSizeImageClassifier(base_model='resnet')

# VGG (good accuracy)
classifier = TShirtSizeImageClassifier(base_model='vgg')
```

## 📊 Expected Performance

- **Accuracy**: 70-85% (depends on data quality)
- **Training Time**: 10-30 minutes
- **Inference Time**: <1 second per image

## 🐛 Troubleshooting

### Model not found
```bash
python src/train_image_model.py
```

### Image dataset not found
```bash
python src/image_data_generator.py
```

### Out of memory
- Reduce batch size
- Use smaller model (MobileNet)
- Reduce image size

## 📚 Documentation

See [IMAGE_BASED_GUIDE.md](IMAGE_BASED_GUIDE.md) for complete documentation.

---

**For CSV-based approach, see main [README.md](README.md)**

