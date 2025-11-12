"""
Image preprocessing utilities for T-shirt size prediction
"""

import cv2
import numpy as np
from PIL import Image
import os
from typing import Tuple, Optional
import matplotlib.pyplot as plt

class ImagePreprocessor:
    """
    Preprocess images for T-shirt size prediction
    """
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        """
        Initialize image preprocessor
        
        Parameters:
        -----------
        target_size : tuple
            Target image size (width, height)
        """
        self.target_size = target_size
    
    def load_image(self, image_path: str) -> np.ndarray:
        """
        Load image from file path
        
        Parameters:
        -----------
        image_path : str
            Path to image file
        
        Returns:
        --------
        np.ndarray
            Loaded image as numpy array
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Load image using OpenCV
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image
    
    def detect_person(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect and extract person from image using simple method
        For production, use more advanced methods like YOLO, MediaPipe, etc.
        
        Parameters:
        -----------
        image : np.ndarray
            Input image
        
        Returns:
        --------
        np.ndarray or None
            Cropped person image or original image if detection fails
        """
        # Convert to grayscale for detection
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Use Haar Cascade for person detection (simple method)
        # For better results, use YOLO, MediaPipe, or other advanced methods
        cascade_path = cv2.data.haarcascades + 'haarcascade_fullbody.xml'
        
        try:
            cascade = cv2.CascadeClassifier(cascade_path)
            if cascade.empty():
                # If cascade not available, return full image
                return image
            
            # Detect persons
            persons = cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(50, 50)
            )
            
            if len(persons) > 0:
                # Get the largest detection (assuming it's the main person)
                largest = max(persons, key=lambda x: x[2] * x[3])
                x, y, w, h = largest
                
                # Add padding
                padding = 20
                x = max(0, x - padding)
                y = max(0, y - padding)
                w = min(image.shape[1] - x, w + 2 * padding)
                h = min(image.shape[0] - y, h + 2 * padding)
                
                # Crop person
                person_image = image[y:y+h, x:x+w]
                return person_image
            else:
                # No person detected, return full image
                return image
        except Exception as e:
            print(f"Warning: Person detection failed: {e}. Using full image.")
            return image
    
    def resize_image(self, image: np.ndarray, maintain_aspect: bool = True) -> np.ndarray:
        """
        Resize image to target size
        
        Parameters:
        -----------
        image : np.ndarray
            Input image
        maintain_aspect : bool
            Whether to maintain aspect ratio
        
        Returns:
        --------
        np.ndarray
            Resized image
        """
        if maintain_aspect:
            # Maintain aspect ratio and pad if necessary
            h, w = image.shape[:2]
            target_w, target_h = self.target_size
            
            # Calculate scaling factor
            scale = min(target_w / w, target_h / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            
            # Resize image
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            # Create padded image
            padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            
            # Calculate padding
            pad_x = (target_w - new_w) // 2
            pad_y = (target_h - new_h) // 2
            
            # Place resized image in center
            padded[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
            
            return padded
        else:
            # Direct resize without maintaining aspect ratio
            return cv2.resize(image, self.target_size, interpolation=cv2.INTER_AREA)
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image pixel values to [0, 1]
        
        Parameters:
        -----------
        image : np.ndarray
            Input image
        
        Returns:
        --------
        np.ndarray
            Normalized image
        """
        return image.astype(np.float32) / 255.0
    
    def preprocess(self, image_path: str, detect_person_flag: bool = True) -> np.ndarray:
        """
        Complete preprocessing pipeline
        
        Parameters:
        -----------
        image_path : str
            Path to image file
        detect_person_flag : bool
            Whether to detect and crop person
        
        Returns:
        --------
        np.ndarray
            Preprocessed image ready for model
        """
        # Load image
        image = self.load_image(image_path)
        
        # Detect and crop person (optional)
        if detect_person_flag:
            image = self.detect_person(image)
        
        # Resize image
        image = self.resize_image(image, maintain_aspect=True)
        
        # Normalize image
        image = self.normalize_image(image)
        
        return image
    
    def preprocess_batch(self, image_paths: list, detect_person_flag: bool = True) -> np.ndarray:
        """
        Preprocess multiple images
        
        Parameters:
        -----------
        image_paths : list
            List of image file paths
        detect_person_flag : bool
            Whether to detect and crop person
        
        Returns:
        --------
        np.ndarray
            Batch of preprocessed images
        """
        processed_images = []
        
        for image_path in image_paths:
            try:
                processed = self.preprocess(image_path, detect_person_flag)
                processed_images.append(processed)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                # Create a black image as placeholder
                placeholder = np.zeros((*self.target_size, 3), dtype=np.float32)
                processed_images.append(placeholder)
        
        return np.array(processed_images)
    
    def visualize_preprocessing(self, image_path: str, save_path: Optional[str] = None):
        """
        Visualize preprocessing steps
        
        Parameters:
        -----------
        image_path : str
            Path to input image
        save_path : str, optional
            Path to save visualization
        """
        # Load original image
        original = self.load_image(image_path)
        
        # Detect person
        detected = self.detect_person(original.copy())
        
        # Resize
        resized = self.resize_image(detected.copy(), maintain_aspect=True)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(original)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        axes[1].imshow(detected)
        axes[1].set_title('Person Detected')
        axes[1].axis('off')
        
        axes[2].imshow(resized)
        axes[2].set_title('Preprocessed (Resized)')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"Visualization saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


def extract_body_measurements_from_image(image: np.ndarray) -> dict:
    """
    Extract body measurements from image (simplified version)
    In production, use pose estimation (MediaPipe, OpenPose) or depth estimation
    
    Parameters:
    -----------
    image : np.ndarray
        Input image
    
    Returns:
    --------
    dict
        Estimated measurements (height_pixels, width_pixels, etc.)
    """
    # This is a simplified version
    # In production, you would use:
    # - Pose estimation (MediaPipe, OpenPose) to detect body keypoints
    # - Depth estimation to get actual measurements
    # - Computer vision techniques to estimate body proportions
    
    h, w = image.shape[:2]
    
    # Simple heuristic: estimate based on image dimensions and detected person
    # This is just a placeholder - real implementation would be more sophisticated
    measurements = {
        'image_height': h,
        'image_width': w,
        'estimated_height_ratio': 0.7,  # Person typically takes 70% of image height
        'estimated_width_ratio': 0.4,   # Person typically takes 40% of image width
    }
    
    return measurements

