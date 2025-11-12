"""
Train CNN model for T-shirt size prediction from images
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
try:
    from tensorflow.keras.utils import to_categorical
except ImportError:
    from keras.utils import to_categorical
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from src.image_model import TShirtSizeImageClassifier
from src.image_data_generator import ImageDatasetGenerator
from src.image_utils import ImagePreprocessor

def load_and_prepare_data(data_dir: str = 'data/images', metadata_path: str = None):
    """
    Load and prepare image data for training
    
    Parameters:
    -----------
    data_dir : str
        Directory containing images
    metadata_path : str, optional
        Path to metadata CSV file
    
    Returns:
    --------
    tuple
        (train_images, train_labels, test_images, test_labels, size_classes)
    """
    generator = ImageDatasetGenerator(output_dir=data_dir)
    
    # Load dataset
    images, labels, size_classes = generator.load_image_dataset(metadata_path)
    
    # Split into train and test
    train_images, test_images, train_labels, test_labels = train_test_split(
        images, labels, test_size=0.2, random_state=42, stratify=np.argmax(labels, axis=1)
    )
    
    print(f"Training samples: {len(train_images)}")
    print(f"Test samples: {len(test_images)}")
    print(f"Image shape: {train_images.shape[1:]}")
    print(f"Number of classes: {len(size_classes)}")
    
    return train_images, train_labels, test_images, test_labels, size_classes

def train_image_model(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    size_classes: list,
    use_transfer_learning: bool = True,
    base_model: str = 'mobilenet',
    epochs: int = 50,
    batch_size: int = 32
):
    """
    Train the image classification model
    
    Parameters:
    -----------
    train_images : np.ndarray
        Training images
    train_labels : np.ndarray
        Training labels (one-hot encoded)
    test_images : np.ndarray
        Test images
    test_labels : np.ndarray
        Test labels (one-hot encoded)
    size_classes : list
        List of size class names
    use_transfer_learning : bool
        Whether to use transfer learning
    base_model : str
        Base model for transfer learning
    epochs : int
        Number of training epochs
    batch_size : int
        Batch size
    """
    print("=" * 60)
    print("Training Image-Based T-shirt Size Prediction Model")
    print("=" * 60)
    
    # Initialize classifier
    classifier = TShirtSizeImageClassifier(
        input_shape=train_images.shape[1:],
        num_classes=len(size_classes),
        use_transfer_learning=use_transfer_learning,
        base_model=base_model
    )
    
    # Build model
    print("\nBuilding model...")
    model = classifier.build_model()
    model.summary()
    
    # Train model
    print("\nTraining model...")
    history = classifier.train(
        train_images=train_images,
        train_labels=train_labels,
        validation_images=test_images,
        validation_labels=test_labels,
        epochs=epochs,
        batch_size=batch_size,
        use_data_augmentation=True
    )
    
    # Evaluate model
    print("\nEvaluating model...")
    test_loss, test_accuracy = classifier.model.evaluate(test_images, test_labels, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Make predictions
    predictions = classifier.predict(test_images)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(test_labels, axis=1)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        true_classes,
        predicted_classes,
        target_names=size_classes
    ))
    
    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=size_classes, yticklabels=size_classes)
    plt.title('Confusion Matrix - Image-Based Model')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    os.makedirs('models', exist_ok=True)
    plt.savefig('models/image_confusion_matrix.png')
    print("\nConfusion matrix saved to models/image_confusion_matrix.png")
    plt.close()
    
    # Plot training history
    plot_training_history(history)
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/tshirt_size_image_model.h5'
    classifier.save_model(model_path)
    
    # Save size classes
    import joblib
    joblib.dump(size_classes, 'models/image_size_classes.pkl')
    print(f"Size classes saved to models/image_size_classes.pkl")
    
    return classifier, history

def plot_training_history(history):
    """
    Plot training history
    
    Parameters:
    -----------
    history : keras.callbacks.History
        Training history
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot loss
    axes[1].plot(history.history['loss'], label='Training Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Model Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    os.makedirs('models', exist_ok=True)
    plt.savefig('models/image_training_history.png')
    print("Training history saved to models/image_training_history.png")
    plt.close()

def main():
    """
    Main training pipeline
    """
    print("=" * 60)
    print("Image-Based T-shirt Size Prediction - Model Training")
    print("=" * 60)
    
    # Step 1: Check if image dataset exists
    if not os.path.exists('data/images/metadata.csv'):
        print("\nImage dataset not found. Generating from CSV data...")
        from src.image_data_generator import ImageDatasetGenerator
        
        generator = ImageDatasetGenerator(output_dir='data/images')
        if os.path.exists('data/tshirt_data.csv'):
            generator.generate_dataset_from_csv('data/tshirt_data.csv')
        else:
            print("Error: CSV data file not found.")
            print("Please run: python src/data_generator.py first")
            return
    
    # Step 2: Load and prepare data
    print("\n1. Loading and preparing data...")
    train_images, train_labels, test_images, test_labels, size_classes = load_and_prepare_data()
    
    # Step 3: Train model
    print("\n2. Training model...")
    classifier, history = train_image_model(
        train_images=train_images,
        train_labels=train_labels,
        test_images=test_images,
        test_labels=test_labels,
        size_classes=size_classes,
        use_transfer_learning=True,
        base_model='mobilenet',
        epochs=30,  # Reduced for faster training
        batch_size=32
    )
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    print("\nModel saved to: models/tshirt_size_image_model.h5")
    print("You can now use this model to predict T-shirt sizes from images!")
    print("\nNext steps:")
    print("1. Test the model: python src/predict_image.py")
    print("2. Use with your own images")

if __name__ == "__main__":
    main()

