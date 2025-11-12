# Image-Based T-shirt Size Prediction - Setup Guide

## 🎯 Quick Setup

### Step 1: Install Dependencies

```bash
# Install deep learning and image processing libraries
pip install tensorflow keras opencv-python Pillow scikit-image albumentations

# Or install all dependencies
pip install -r requirements.txt
```

### Step 2: Generate Image Dataset

```bash
# 1. Generate CSV data (if not already done)
python src/data_generator.py

# 2. Generate images from CSV
python src/image_data_generator.py
```

This creates:
- `data/images/` directory with images organized by size
- `data/images/metadata.csv` with image paths and labels

### Step 3: Train Image Model

```bash
python src/train_image_model.py
```

This will:
- Load image dataset
- Train CNN model (using transfer learning with MobileNet)
- Evaluate model performance
- Save model to `models/tshirt_size_image_model.h5`

### Step 4: Test Prediction

```bash
python src/predict_image.py
```

## 📁 File Structure

```
T-shirt/
├── data/
│   ├── tshirt_data.csv          # CSV measurements
│   └── images/                   # Image dataset
│       ├── XS/                   # XS size images
│       ├── S/                    # S size images
│       ├── M/                    # M size images
│       ├── L/                    # L size images
│       ├── XL/                   # XL size images
│       ├── XXL/                  # XXL size images
│       └── metadata.csv          # Image metadata
│
├── models/
│   ├── tshirt_size_image_model.h5    # Trained image model
│   ├── image_size_classes.pkl        # Size classes
│   ├── image_confusion_matrix.png    # Evaluation
│   └── image_training_history.png    # Training curves
│
└── src/
    ├── image_utils.py            # Image preprocessing
    ├── image_model.py            # CNN model
    ├── image_data_generator.py   # Image dataset generator
    ├── train_image_model.py      # Training script
    └── predict_image.py          # Prediction script
```

## 🔧 Configuration

### Model Options

**MobileNet** (Default - Fast, Mobile-friendly):
- Fast training and inference
- Good for mobile applications
- Lower accuracy than ResNet

**ResNet** (Better accuracy):
- Higher accuracy
- Slower training and inference
- Better for desktop/server applications

**VGG** (Good accuracy):
- Good accuracy
- Slower than MobileNet
- Good baseline model

### Training Parameters

```python
# In train_image_model.py, you can adjust:
epochs=30              # Number of training epochs
batch_size=32          # Batch size
use_data_augmentation=True  # Enable data augmentation
```

## 💻 Usage Examples

### Example 1: Predict from Image

```python
from src.predict_image import TShirtSizeImagePredictor

# Initialize predictor
predictor = TShirtSizeImagePredictor()

# Predict from image file
result = predictor.predict_from_image_path(
    'path/to/person/image.jpg',
    detect_person=True,
    show_image=True
)

print(f"Predicted Size: {result['predicted_size']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Example 2: Batch Prediction

```python
from src.predict_image import TShirtSizeImagePredictor

predictor = TShirtSizeImagePredictor()

# List of image paths
image_paths = ['image1.jpg', 'image2.jpg', 'image3.jpg']

# Batch prediction
results = predictor.predict_batch(image_paths, detect_person=True)

# Display results
for result in results:
    print(f"{result['image_path']}: {result['predicted_size']} ({result['confidence']:.2%})")
```

## 🐛 Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'tensorflow'"
**Solution**: Install TensorFlow
```bash
pip install tensorflow
```

### Issue: "Model not found"
**Solution**: Train the model first
```bash
python src/train_image_model.py
```

### Issue: "Image dataset not found"
**Solution**: Generate image dataset
```bash
python src/image_data_generator.py
```

### Issue: "Out of memory"
**Solution**: 
- Reduce batch size (e.g., batch_size=16)
- Use smaller model (MobileNet)
- Reduce image size
- Close other applications

### Issue: "Low accuracy"
**Solution**:
- Collect more training data
- Improve image quality
- Use data augmentation
- Try different base models
- Fine-tune hyperparameters

## 📊 Expected Performance

- **Accuracy**: 70-85% (depends on data quality)
- **Training Time**: 10-30 minutes (depending on dataset size and hardware)
- **Inference Time**: <1 second per image

## 🚀 Next Steps

1. **Collect Real Data**: Gather real person images with size labels
2. **Improve Detection**: Use better person detection methods (YOLO, MediaPipe)
3. **Fine-tune Model**: Unfreeze and fine-tune base model layers
4. **Deploy**: Create web API or mobile app
5. **Monitor**: Track model performance in production

## 📚 Documentation

- **Complete Guide**: [IMAGE_BASED_GUIDE.md](IMAGE_BASED_GUIDE.md)
- **Main README**: [README.md](README.md)
- **Quick Reference**: [README_IMAGE_BASED.md](README_IMAGE_BASED.md)

## 🔗 Related Files

- `src/image_utils.py` - Image preprocessing utilities
- `src/image_model.py` - CNN model architecture
- `src/image_data_generator.py` - Image dataset generator
- `src/train_image_model.py` - Training script
- `src/predict_image.py` - Prediction script

---

**Happy Learning! 🎉**

For more details, see [IMAGE_BASED_GUIDE.md](IMAGE_BASED_GUIDE.md).

