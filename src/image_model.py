"""
CNN-based model for T-shirt size prediction from images
"""

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2, ResNet50, VGG16
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
except ImportError:
    import keras
    from keras import layers, models
    from keras.applications import MobileNetV2, ResNet50, VGG16
    from keras.preprocessing.image import ImageDataGenerator

import numpy as np
from typing import Tuple, Optional

class TShirtSizeImageClassifier:
    """
    CNN-based classifier for T-shirt size prediction from person images
    """
    
    def __init__(
        self, 
        input_shape: Tuple[int, int, int] = (224, 224, 3),
        num_classes: int = 6,
        use_transfer_learning: bool = True,
        base_model: str = 'mobilenet'
    ):
        """
        Initialize the image classifier
        
        Parameters:
        -----------
        input_shape : tuple
            Input image shape (height, width, channels)
        num_classes : int
            Number of size classes (XS, S, M, L, XL, XXL)
        use_transfer_learning : bool
            Whether to use transfer learning with pre-trained models
        base_model : str
            Base model for transfer learning ('mobilenet', 'resnet', 'vgg')
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.use_transfer_learning = use_transfer_learning
        self.base_model_name = base_model
        self.model = None
        self.history = None
    
    def build_model(self) -> keras.Model:
        """
        Build the CNN model
        
        Returns:
        --------
        keras.Model
            Compiled model
        """
        if self.use_transfer_learning:
            return self._build_transfer_learning_model()
        else:
            return self._build_custom_cnn_model()
    
    def _build_transfer_learning_model(self) -> keras.Model:
        """
        Build model using transfer learning
        
        Returns:
        --------
        keras.Model
            Compiled transfer learning model
        """
        # Load base model
        if self.base_model_name == 'mobilenet':
            base_model = MobileNetV2(
                input_shape=self.input_shape,
                include_top=False,
                weights='imagenet'
            )
        elif self.base_model_name == 'resnet':
            base_model = ResNet50(
                input_shape=self.input_shape,
                include_top=False,
                weights='imagenet'
            )
        elif self.base_model_name == 'vgg':
            base_model = VGG16(
                input_shape=self.input_shape,
                include_top=False,
                weights='imagenet'
            )
        else:
            raise ValueError(f"Unknown base model: {self.base_model_name}")
        
        # Freeze base model layers (optional - can unfreeze for fine-tuning)
        base_model.trainable = False
        
        # Build model
        inputs = keras.Input(shape=self.input_shape)
        
        # Preprocess input
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(64, activation='relu')(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = keras.Model(inputs, outputs)
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _build_custom_cnn_model(self) -> keras.Model:
        """
        Build custom CNN model from scratch
        
        Returns:
        --------
        keras.Model
            Compiled custom CNN model
        """
        model = models.Sequential([
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Fourth convolutional block
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Flatten and dense layers
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(64, activation='relu'),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(
        self,
        train_images: np.ndarray,
        train_labels: np.ndarray,
        validation_images: Optional[np.ndarray] = None,
        validation_labels: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32,
        use_data_augmentation: bool = True,
        callbacks: Optional[list] = None
    ):
        """
        Train the model
        
        Parameters:
        -----------
        train_images : np.ndarray
            Training images
        train_labels : np.ndarray
            Training labels (one-hot encoded)
        validation_images : np.ndarray, optional
            Validation images
        validation_labels : np.ndarray, optional
            Validation labels (one-hot encoded)
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size
        use_data_augmentation : bool
            Whether to use data augmentation
        callbacks : list, optional
            Keras callbacks
        """
        # Build model if not already built
        if self.model is None:
            self.model = self.build_model()
        
        # Prepare data augmentation
        if use_data_augmentation:
            datagen = ImageDataGenerator(
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                fill_mode='nearest'
            )
        else:
            datagen = ImageDataGenerator()
        
        # Default callbacks
        if callbacks is None:
            callbacks = [
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=0.00001
                ),
                keras.callbacks.ModelCheckpoint(
                    'models/best_image_model.h5',
                    monitor='val_loss',
                    save_best_only=True
                )
            ]
        
        # Train model
        if validation_images is not None:
            validation_data = (validation_images, validation_labels)
        else:
            validation_data = None
        
        self.history = self.model.fit(
            datagen.flow(train_images, train_labels, batch_size=batch_size),
            steps_per_epoch=len(train_images) // batch_size,
            epochs=epochs,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def predict(self, images: np.ndarray) -> np.ndarray:
        """
        Predict T-shirt sizes from images
        
        Parameters:
        -----------
        images : np.ndarray
            Input images
        
        Returns:
        --------
        np.ndarray
            Predicted probabilities for each class
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        return self.model.predict(images)
    
    def predict_single(self, image: np.ndarray) -> Tuple[int, np.ndarray]:
        """
        Predict T-shirt size for a single image
        
        Parameters:
        -----------
        image : np.ndarray
            Single input image
        
        Returns:
        --------
        tuple
            (predicted_class, probabilities)
        """
        # Add batch dimension if needed
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        probabilities = self.predict(image)[0]
        predicted_class = np.argmax(probabilities)
        
        return predicted_class, probabilities
    
    def save_model(self, filepath: str):
        """
        Save the trained model
        
        Parameters:
        -----------
        filepath : str
            Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a trained model
        
        Parameters:
        -----------
        filepath : str
            Path to the saved model
        """
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    def evaluate(self, test_images: np.ndarray, test_labels: np.ndarray) -> dict:
        """
        Evaluate the model
        
        Parameters:
        -----------
        test_images : np.ndarray
            Test images
        test_labels : np.ndarray
            Test labels (one-hot encoded)
        
        Returns:
        --------
        dict
            Evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        results = self.model.evaluate(test_images, test_labels, verbose=0)
        
        return {
            'loss': results[0],
            'accuracy': results[1]
        }

