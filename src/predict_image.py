"""
Predict T-shirt size from person images
"""

import os
import numpy as np
try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    import keras

import joblib
import matplotlib.pyplot as plt
from PIL import Image

from src.image_model import TShirtSizeImageClassifier
from src.image_utils import ImagePreprocessor

class TShirtSizeImagePredictor:
    """
    Predict T-shirt size from person images
    """
    
    def __init__(
        self,
        model_path: str = 'models/tshirt_size_image_model.h5',
        size_classes_path: str = 'models/image_size_classes.pkl'
    ):
        """
        Initialize the image predictor
        
        Parameters:
        -----------
        model_path : str
            Path to trained model
        size_classes_path : str
            Path to size classes file
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found: {model_path}. Please train the model first using train_image_model.py"
            )
        
        if not os.path.exists(size_classes_path):
            raise FileNotFoundError(
                f"Size classes file not found: {size_classes_path}. Please train the model first."
            )
        
        # Load model
        self.model = keras.models.load_model(model_path)
        self.size_classes = joblib.load(size_classes_path)
        
        # Initialize preprocessor
        self.preprocessor = ImagePreprocessor(target_size=(224, 224))
        
        print(f"Model loaded from: {model_path}")
        print(f"Size classes: {self.size_classes}")
    
    def predict_from_image_path(
        self,
        image_path: str,
        detect_person: bool = True,
        show_image: bool = False
    ) -> dict:
        """
        Predict T-shirt size from image file path
        
        Parameters:
        -----------
        image_path : str
            Path to image file
        detect_person : bool
            Whether to detect and crop person
        show_image : bool
            Whether to display the image
        
        Returns:
        --------
        dict
            Prediction results with size and probabilities
        """
        # Preprocess image
        processed_image = self.preprocessor.preprocess(
            image_path,
            detect_person_flag=detect_person
        )
        
        # Add batch dimension
        image_batch = np.expand_dims(processed_image, axis=0)
        
        # Make prediction
        probabilities = self.model.predict(image_batch, verbose=0)[0]
        predicted_class_idx = np.argmax(probabilities)
        predicted_size = self.size_classes[predicted_class_idx]
        confidence = probabilities[predicted_class_idx]
        
        # Create probability dictionary
        prob_dict = {
            size: float(prob) for size, prob in zip(self.size_classes, probabilities)
        }
        
        # Display image if requested
        if show_image:
            self._display_prediction(image_path, predicted_size, confidence, prob_dict)
        
        return {
            'predicted_size': predicted_size,
            'confidence': float(confidence),
            'probabilities': prob_dict,
            'image_path': image_path
        }
    
    def predict_from_image_array(self, image_array: np.ndarray) -> dict:
        """
        Predict T-shirt size from image array
        
        Parameters:
        -----------
        image_array : np.ndarray
            Image as numpy array (already preprocessed)
        
        Returns:
        --------
        dict
            Prediction results
        """
        # Add batch dimension if needed
        if len(image_array.shape) == 3:
            image_array = np.expand_dims(image_array, axis=0)
        
        # Make prediction
        probabilities = self.model.predict(image_array, verbose=0)[0]
        predicted_class_idx = np.argmax(probabilities)
        predicted_size = self.size_classes[predicted_class_idx]
        confidence = probabilities[predicted_class_idx]
        
        # Create probability dictionary
        prob_dict = {
            size: float(prob) for size, prob in zip(self.size_classes, probabilities)
        }
        
        return {
            'predicted_size': predicted_size,
            'confidence': float(confidence),
            'probabilities': prob_dict
        }
    
    def predict_batch(self, image_paths: list, detect_person: bool = True) -> list:
        """
        Predict T-shirt sizes for multiple images
        
        Parameters:
        -----------
        image_paths : list
            List of image file paths
        detect_person : bool
            Whether to detect and crop person
        
        Returns:
        --------
        list
            List of prediction results
        """
        results = []
        
        for image_path in image_paths:
            try:
                result = self.predict_from_image_path(
                    image_path,
                    detect_person=detect_person,
                    show_image=False
                )
                results.append(result)
            except Exception as e:
                print(f"Error predicting from {image_path}: {e}")
                results.append({
                    'predicted_size': None,
                    'confidence': 0.0,
                    'probabilities': {},
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return results
    
    def _display_prediction(
        self,
        image_path: str,
        predicted_size: str,
        confidence: float,
        probabilities: dict
    ):
        """
        Display image with prediction results
        
        Parameters:
        -----------
        image_path : str
            Path to image
        predicted_size : str
            Predicted size
        confidence : float
            Confidence score
        probabilities : dict
            Probability distribution
        """
        # Load and display image
        image = Image.open(image_path)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Display image
        axes[0].imshow(image)
        axes[0].set_title(f'Input Image\nPredicted Size: {predicted_size}\nConfidence: {confidence:.2%}')
        axes[0].axis('off')
        
        # Display probabilities
        sizes = list(probabilities.keys())
        probs = list(probabilities.values())
        colors = ['green' if s == predicted_size else 'blue' for s in sizes]
        
        axes[1].barh(sizes, probs, color=colors)
        axes[1].set_xlabel('Probability')
        axes[1].set_title('Size Probability Distribution')
        axes[1].set_xlim(0, 1)
        axes[1].grid(True, axis='x', alpha=0.3)
        
        # Add probability values
        for i, (size, prob) in enumerate(zip(sizes, probs)):
            axes[1].text(prob + 0.01, i, f'{prob:.2%}', va='center')
        
        plt.tight_layout()
        plt.show()


def main():
    """
    Example usage of the image predictor
    """
    print("=" * 60)
    print("T-shirt Size Prediction from Images")
    print("=" * 60)
    
    try:
        # Initialize predictor
        predictor = TShirtSizeImagePredictor()
        
        # Check if sample images exist
        sample_images_dir = 'data/images'
        if os.path.exists(sample_images_dir):
            # Find sample images
            sample_images = []
            for size_dir in os.listdir(sample_images_dir):
                size_path = os.path.join(sample_images_dir, size_dir)
                if os.path.isdir(size_path):
                    images = [os.path.join(size_path, f) for f in os.listdir(size_path) 
                             if f.endswith(('.jpg', '.jpeg', '.png'))]
                    sample_images.extend(images[:2])  # Take 2 samples per class
            
            if sample_images:
                print(f"\nFound {len(sample_images)} sample images")
                print("\nMaking predictions on sample images...")
                print("-" * 60)
                
                # Make predictions
                for image_path in sample_images[:5]:  # Test first 5 images
                    try:
                        result = predictor.predict_from_image_path(
                            image_path,
                            detect_person=False,  # Synthetic images don't need detection
                            show_image=False
                        )
                        
                        print(f"\nImage: {os.path.basename(image_path)}")
                        print(f"Predicted Size: {result['predicted_size']}")
                        print(f"Confidence: {result['confidence']:.2%}")
                        print(f"Probabilities:")
                        for size, prob in sorted(result['probabilities'].items(), 
                                                key=lambda x: x[1], reverse=True):
                            print(f"  {size}: {prob:.2%}")
                    except Exception as e:
                        print(f"Error processing {image_path}: {e}")
            else:
                print("\nNo sample images found in data/images/")
                print("Please generate images first using: python src/image_data_generator.py")
        else:
            print("\nImage dataset not found.")
            print("Please generate images first:")
            print("1. python src/data_generator.py  # Generate CSV data")
            print("2. python src/image_data_generator.py  # Generate images")
            print("3. python src/train_image_model.py  # Train model")
        
        # Example: Predict from a single image
        print("\n" + "=" * 60)
        print("Usage Example:")
        print("=" * 60)
        print("""
# Predict from image file
predictor = TShirtSizeImagePredictor()
result = predictor.predict_from_image_path('path/to/image.jpg', show_image=True)
print(f"Predicted Size: {result['predicted_size']}")
print(f"Confidence: {result['confidence']:.2%}")

# Predict from multiple images
results = predictor.predict_batch(['image1.jpg', 'image2.jpg'])
for result in results:
    print(f"{result['image_path']}: {result['predicted_size']}")
        """)
        
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nPlease train the model first:")
        print("1. python src/data_generator.py")
        print("2. python src/image_data_generator.py")
        print("3. python src/train_image_model.py")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

