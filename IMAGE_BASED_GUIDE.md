# Image-Based T-shirt Size Prediction - Complete Guide

## 🎯 Overview

This guide explains how to use **real person images** to predict T-shirt sizes using **Deep Learning** and **Computer Vision** techniques.

## 🔄 What Changed?

### Previous Approach (CSV-based)
- **Input**: Body measurements (height, weight, chest, age, gender)
- **Model**: Random Forest (Traditional ML)
- **Data**: CSV file with measurements

### New Approach (Image-based)
- **Input**: Person images (photos)
- **Model**: Convolutional Neural Network (CNN) / Deep Learning
- **Data**: Image files organized by size classes

## 🏗️ Architecture

### Image-Based Prediction Pipeline

```
Person Image
    ↓
Image Preprocessing
    ↓
Person Detection (Optional)
    ↓
Image Resizing & Normalization
    ↓
CNN Model (MobileNet/ResNet)
    ↓
Feature Extraction
    ↓
Size Classification
    ↓
Predicted Size + Confidence
```

## 📋 Requirements

### New Dependencies

```bash
# Deep Learning
tensorflow>=2.15.0
keras>=2.15.0

# Image Processing
opencv-python>=4.8.0
Pillow>=10.0.0
scikit-image>=0.22.0

# Data Augmentation
albumentations>=1.3.0
```

### Installation

```bash
# Install all dependencies
pip install -r requirements.txt

# Or install image-specific dependencies
pip install tensorflow keras opencv-python Pillow scikit-image albumentations
```

## 🚀 Quick Start

### Step 1: Generate Image Dataset

```bash
# First, generate CSV data (if not already done)
python src/data_generator.py

# Then, generate images from CSV data
python src/image_data_generator.py
```

This will create:
- `data/images/` directory with images organized by size
- `data/images/metadata.csv` with image paths and labels

### Step 2: Train Image Model

```bash
python src/train_image_model.py
```

This will:
- Load image dataset
- Train CNN model (using transfer learning)
- Evaluate model performance
- Save trained model to `models/tshirt_size_image_model.h5`

### Step 3: Predict from Images

```bash
python src/predict_image.py
```

Or use in your code:

```python
from src.predict_image import TShirtSizeImagePredictor

# Initialize predictor
predictor = TShirtSizeImagePredictor()

# Predict from image
result = predictor.predict_from_image_path('path/to/person/image.jpg', show_image=True)
print(f"Predicted Size: {result['predicted_size']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## 📁 Project Structure

```
T-shirt/
├── data/
│   ├── tshirt_data.csv          # CSV measurements (original)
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
│   ├── image_confusion_matrix.png    # Evaluation results
│   └── image_training_history.png    # Training curves
│
└── src/
    ├── image_utils.py            # Image preprocessing
    ├── image_model.py            # CNN model architecture
    ├── image_data_generator.py   # Image dataset generator
    ├── train_image_model.py      # Training script
    └── predict_image.py          # Prediction script
```

## 🧠 How It Works

### 1. Image Preprocessing

**Purpose**: Prepare images for model input

**Steps**:
1. **Load Image**: Read image file
2. **Person Detection**: Detect and crop person (optional)
3. **Resize**: Resize to standard size (224x224)
4. **Normalize**: Normalize pixel values to [0, 1]

**Code**:
```python
from src.image_utils import ImagePreprocessor

preprocessor = ImagePreprocessor(target_size=(224, 224))
processed_image = preprocessor.preprocess('image.jpg', detect_person_flag=True)
```

### 2. CNN Model Architecture

**Transfer Learning**: Uses pre-trained models (MobileNet, ResNet, VGG)

**Architecture**:
```
Input Image (224x224x3)
    ↓
Pre-trained Base Model (MobileNet/ResNet/VGG)
    ↓
Global Average Pooling
    ↓
Dense Layer (128 units)
    ↓
Dropout (0.2)
    ↓
Dense Layer (64 units)
    ↓
Dropout (0.2)
    ↓
Output Layer (6 classes: XS, S, M, L, XL, XXL)
```

**Why Transfer Learning?**
- Pre-trained models learned features from ImageNet
- Faster training with less data
- Better performance
- Can fine-tune for specific task

### 3. Training Process

**Data Augmentation**: Increases dataset diversity
- Rotation, shifting, zooming
- Horizontal flipping
- Color adjustments

**Training Steps**:
1. Load and preprocess images
2. Split into train/test sets
3. Apply data augmentation
4. Train CNN model
5. Evaluate on test set
6. Save trained model

### 4. Prediction

**Process**:
1. Load trained model
2. Preprocess input image
3. Pass through CNN
4. Get probability distribution
5. Return predicted size and confidence

## 💻 Code Examples

### Example 1: Predict from Single Image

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
print("Probabilities:")
for size, prob in result['probabilities'].items():
    print(f"  {size}: {prob:.2%}")
```

### Example 2: Predict from Multiple Images

```python
from src.predict_image import TShirtSizeImagePredictor

predictor = TShirtSizeImagePredictor()

# List of image paths
image_paths = [
    'image1.jpg',
    'image2.jpg',
    'image3.jpg'
]

# Batch prediction
results = predictor.predict_batch(image_paths, detect_person=True)

# Display results
for result in results:
    print(f"{result['image_path']}: {result['predicted_size']} ({result['confidence']:.2%})")
```

### Example 3: Custom Training

```python
from src.image_model import TShirtSizeImageClassifier
from src.image_data_generator import ImageDatasetGenerator
import numpy as np

# Load data
generator = ImageDatasetGenerator(output_dir='data/images')
images, labels, size_classes = generator.load_image_dataset()

# Initialize classifier
classifier = TShirtSizeImageClassifier(
    input_shape=(224, 224, 3),
    num_classes=6,
    use_transfer_learning=True,
    base_model='resnet'  # Use ResNet instead of MobileNet
)

# Train model
history = classifier.train(
    train_images=images,
    train_labels=labels,
    epochs=50,
    batch_size=32,
    use_data_augmentation=True
)

# Save model
classifier.save_model('models/custom_model.h5')
```

## 🎨 Image Requirements

### Supported Formats
- JPEG (.jpg, .jpeg)
- PNG (.png)
- Other formats supported by OpenCV

### Image Quality
- **Resolution**: Minimum 224x224 pixels (higher is better)
- **Aspect Ratio**: Any (will be resized)
- **Lighting**: Good lighting preferred
- **Background**: Clean background helps person detection
- **Person Visibility**: Full or upper body visible

### Best Practices
- Use front-facing photos
- Good lighting conditions
- Person centered in image
- Clear view of body proportions
- Consistent image quality

## 🔧 Configuration Options

### Model Selection

**MobileNet** (Default - Fast, Mobile-friendly):
```python
classifier = TShirtSizeImageClassifier(base_model='mobilenet')
```

**ResNet** (Better accuracy, slower):
```python
classifier = TShirtSizeImageClassifier(base_model='resnet')
```

**VGG** (Good accuracy, slower):
```python
classifier = TShirtSizeImageClassifier(base_model='vgg')
```

### Training Parameters

```python
classifier.train(
    train_images=images,
    train_labels=labels,
    epochs=50,              # Number of training epochs
    batch_size=32,          # Batch size
    use_data_augmentation=True,  # Enable data augmentation
    callbacks=[...]         # Custom callbacks
)
```

### Preprocessing Options

```python
preprocessor = ImagePreprocessor(target_size=(224, 224))

# With person detection
processed = preprocessor.preprocess('image.jpg', detect_person_flag=True)

# Without person detection (use full image)
processed = preprocessor.preprocess('image.jpg', detect_person_flag=False)
```

## 📊 Model Performance

### Expected Performance

- **Accuracy**: 70-85% (depends on data quality)
- **Training Time**: 10-30 minutes (depending on dataset size)
- **Inference Time**: <1 second per image

### Improving Performance

1. **More Data**: Collect more training images
2. **Better Quality**: Use high-quality images
3. **Data Augmentation**: Increase dataset diversity
4. **Fine-tuning**: Unfreeze base model layers
5. **Hyperparameter Tuning**: Optimize learning rate, batch size, etc.
6. **Advanced Models**: Use larger models (ResNet, EfficientNet)

## 🐛 Troubleshooting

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
- Reduce batch size
- Use smaller model (MobileNet)
- Reduce image size
- Use data generators

### Issue: "Low accuracy"
**Solution**:
- Collect more training data
- Improve image quality
- Use data augmentation
- Try different base models
- Fine-tune hyperparameters

### Issue: "Person detection not working"
**Solution**:
- Use `detect_person_flag=False` to use full image
- Improve image quality
- Use better person detection methods (YOLO, MediaPipe)

## 🚀 Advanced Features

### 1. Using Real Person Images

Instead of synthetic images, use real photos:

```python
# Organize your images
# data/images/
#   ├── XS/
#   │   ├── person1.jpg
#   │   ├── person2.jpg
#   │   └── ...
#   ├── S/
#   │   └── ...
#   └── ...

# Create metadata CSV
# metadata.csv:
# image_path,size
# data/images/XS/person1.jpg,XS
# data/images/S/person2.jpg,S
# ...

# Load and train
generator = ImageDatasetGenerator()
images, labels, classes = generator.load_image_dataset('metadata.csv')
```

### 2. Fine-tuning Pre-trained Models

```python
# Unfreeze base model layers for fine-tuning
base_model = classifier.model.layers[0]
base_model.trainable = True

# Recompile with lower learning rate
classifier.model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Continue training
classifier.train(...)
```

### 3. Custom Data Augmentation

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.3,
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=False,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)
```

### 4. Using MediaPipe for Better Person Detection

```python
import mediapipe as mp

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# Detect pose and extract person
results = pose.process(image)
# Extract person based on pose landmarks
```

## 📚 Learning Resources

### Deep Learning
- [TensorFlow Tutorials](https://www.tensorflow.org/tutorials)
- [Keras Documentation](https://keras.io/)
- [Deep Learning Book](https://www.deeplearningbook.org/)

### Computer Vision
- [OpenCV Tutorials](https://docs.opencv.org/master/d9/df8/tutorial_root.html)
- [Computer Vision Course](https://www.coursera.org/learn/computer-vision)

### Transfer Learning
- [Transfer Learning Guide](https://www.tensorflow.org/tutorials/images/transfer_learning)
- [Pre-trained Models](https://www.tensorflow.org/api_docs/python/tf/keras/applications)

## 🎯 Next Steps

1. **Collect Real Data**: Gather real person images with size labels
2. **Improve Detection**: Use better person detection methods
3. **Fine-tune Model**: Unfreeze and fine-tune base model
4. **Deploy**: Create web API or mobile app
5. **Monitor**: Track model performance in production

## 🔗 Related Files

- `src/image_utils.py` - Image preprocessing utilities
- `src/image_model.py` - CNN model architecture
- `src/image_data_generator.py` - Image dataset generator
- `src/train_image_model.py` - Training script
- `src/predict_image.py` - Prediction script

## ❓ FAQ

### Q: Can I use my own images?
**A**: Yes! Organize images by size class and create metadata CSV.

### Q: How many images do I need?
**A**: Minimum 50-100 images per class for good results. More is better.

### Q: Can I use photos from mobile phones?
**A**: Yes, as long as images are clear and person is visible.

### Q: How accurate is the model?
**A**: Typically 70-85% accuracy, depends on data quality and quantity.

### Q: Can I use this in production?
**A**: Yes, but you may need to:
- Collect more real-world data
- Fine-tune the model
- Add error handling
- Create API or web interface

---

**Happy Learning! 🎉**

For more details, see the main [DOCUMENTATION.md](DOCUMENTATION.md) file.

