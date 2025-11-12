"""
Generate or organize image dataset for T-shirt size prediction
"""

import os
import shutil
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import cv2
from typing import List, Tuple
import random

class ImageDatasetGenerator:
    """
    Generate synthetic image dataset or organize existing images
    """
    
    def __init__(self, output_dir: str = 'data/images'):
        """
        Initialize dataset generator
        
        Parameters:
        -----------
        output_dir : str
            Output directory for images
        """
        self.output_dir = output_dir
        self.size_classes = ['XS', 'S', 'M', 'L', 'XL', 'XXL']
        os.makedirs(output_dir, exist_ok=True)
    
    def generate_synthetic_person_image(
        self, 
        height_ratio: float,
        width_ratio: float,
        size_label: str,
        save_path: str
    ) -> str:
        """
        Generate a synthetic person image (simplified - for testing)
        In production, use real images or more sophisticated generation
        
        Parameters:
        -----------
        height_ratio : float
            Height ratio (0-1)
        width_ratio : float
            Width ratio (0-1)
        size_label : str
            Size label (XS, S, M, L, XL, XXL)
        save_path : str
            Path to save the image
        
        Returns:
        --------
        str
            Path to saved image
        """
        # Create a simple synthetic image
        # In production, you would use:
        # - Real person images
        # - GANs to generate realistic images
        # - 3D models to render person images
        
        img_width, img_height = 224, 224
        image = Image.new('RGB', (img_width, img_height), color='lightblue')
        draw = ImageDraw.Draw(image)
        
        # Draw a simple person silhouette based on size
        # This is a very simplified version
        person_height = int(img_height * height_ratio)
        person_width = int(img_width * width_ratio)
        
        center_x = img_width // 2
        center_y = img_height // 2
        
        # Draw body (rectangle)
        body_color = (100, 150, 200)
        body_left = center_x - person_width // 2
        body_top = center_y - person_height // 2
        body_right = center_x + person_width // 2
        body_bottom = center_y + person_height // 2
        
        draw.rectangle(
            [body_left, body_top, body_right, body_bottom],
            fill=body_color,
            outline=(50, 100, 150),
            width=2
        )
        
        # Draw head (circle)
        head_radius = person_width // 3
        head_y = body_top - head_radius
        draw.ellipse(
            [center_x - head_radius, head_y - head_radius,
             center_x + head_radius, head_y + head_radius],
            fill=body_color,
            outline=(50, 100, 150),
            width=2
        )
        
        # Add size label text
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except:
            font = ImageFont.load_default()
        
        text = f"Size: {size_label}"
        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        
        text_x = (img_width - text_width) // 2
        text_y = img_height - text_height - 10
        
        draw.text((text_x, text_y), text, fill=(0, 0, 0), font=font)
        
        # Save image
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        image.save(save_path)
        
        return save_path
    
    def generate_dataset_from_csv(
        self, 
        csv_path: str,
        n_samples_per_class: int = 100
    ) -> pd.DataFrame:
        """
        Generate image dataset from CSV data (creates synthetic images)
        
        Parameters:
        -----------
        csv_path : str
            Path to CSV file with measurements
        n_samples_per_class : int
            Number of samples per size class
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with image paths and labels
        """
        # Load CSV data
        df = pd.read_csv(csv_path)
        
        # Create directory structure
        for size in self.size_classes:
            os.makedirs(os.path.join(self.output_dir, size), exist_ok=True)
        
        # Generate images
        image_data = []
        
        for idx, row in df.iterrows():
            size = row['size']
            
            # Calculate ratios based on measurements
            # Normalize height and weight to 0-1 range
            height_ratio = (row['height'] - 150) / 50  # Normalize 150-200 cm
            height_ratio = np.clip(height_ratio, 0.3, 0.9)
            
            width_ratio = (row['chest'] - 80) / 40  # Normalize 80-120 cm
            width_ratio = np.clip(width_ratio, 0.2, 0.6)
            
            # Generate image
            image_filename = f"{size}_{idx:04d}.jpg"
            image_path = os.path.join(self.output_dir, size, image_filename)
            
            self.generate_synthetic_person_image(
                height_ratio=height_ratio,
                width_ratio=width_ratio,
                size_label=size,
                save_path=image_path
            )
            
            image_data.append({
                'image_path': image_path,
                'size': size,
                'height': row['height'],
                'weight': row['weight'],
                'chest': row['chest'],
                'age': row['age'],
                'gender': row['gender']
            })
        
        # Create DataFrame
        image_df = pd.DataFrame(image_data)
        
        # Save metadata
        metadata_path = os.path.join(self.output_dir, 'metadata.csv')
        image_df.to_csv(metadata_path, index=False)
        
        print(f"Generated {len(image_df)} images")
        print(f"Images saved to: {self.output_dir}")
        print(f"Metadata saved to: {metadata_path}")
        
        return image_df
    
    def organize_existing_images(
        self,
        source_dir: str,
        metadata_csv: str
    ) -> pd.DataFrame:
        """
        Organize existing images into class folders
        
        Parameters:
        -----------
        source_dir : str
            Directory containing existing images
        metadata_csv : str
            CSV file with image names and size labels
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with organized image paths and labels
        """
        # Load metadata
        metadata = pd.read_csv(metadata_csv)
        
        # Create directory structure
        for size in self.size_classes:
            os.makedirs(os.path.join(self.output_dir, size), exist_ok=True)
        
        # Organize images
        organized_data = []
        
        for idx, row in metadata.iterrows():
            image_name = row['image_name']  # Assuming column name
            size = row['size']
            
            source_path = os.path.join(source_dir, image_name)
            dest_dir = os.path.join(self.output_dir, size)
            dest_path = os.path.join(dest_dir, image_name)
            
            if os.path.exists(source_path):
                shutil.copy2(source_path, dest_path)
                organized_data.append({
                    'image_path': dest_path,
                    'size': size
                })
        
        # Create DataFrame
        organized_df = pd.DataFrame(organized_data)
        
        # Save metadata
        metadata_path = os.path.join(self.output_dir, 'metadata.csv')
        organized_df.to_csv(metadata_path, index=False)
        
        print(f"Organized {len(organized_df)} images")
        print(f"Images organized in: {self.output_dir}")
        
        return organized_df
    
    def load_image_dataset(self, metadata_path: str = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Load image dataset for training
        
        Parameters:
        -----------
        metadata_path : str, optional
            Path to metadata CSV file
        
        Returns:
        --------
        tuple
            (images, labels, size_classes)
        """
        if metadata_path is None:
            metadata_path = os.path.join(self.output_dir, 'metadata.csv')
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load metadata
        df = pd.read_csv(metadata_path)
        
        # Load images
        images = []
        labels = []
        
        from src.image_utils import ImagePreprocessor
        preprocessor = ImagePreprocessor(target_size=(224, 224))
        
        for idx, row in df.iterrows():
            image_path = row['image_path']
            size = row['size']
            
            if os.path.exists(image_path):
                try:
                    # Preprocess image
                    image = preprocessor.preprocess(image_path, detect_person_flag=False)
                    images.append(image)
                    
                    # Encode label
                    label_idx = self.size_classes.index(size)
                    labels.append(label_idx)
                except Exception as e:
                    print(f"Error loading image {image_path}: {e}")
        
        # Convert to numpy arrays
        images = np.array(images)
        labels = np.array(labels)
        
        # Convert labels to one-hot encoding
        try:
            from tensorflow.keras.utils import to_categorical
        except ImportError:
            from keras.utils import to_categorical
        
        labels_onehot = to_categorical(labels, num_classes=len(self.size_classes))
        
        print(f"Loaded {len(images)} images")
        print(f"Image shape: {images.shape}")
        print(f"Label shape: {labels_onehot.shape}")
        
        return images, labels_onehot, self.size_classes


if __name__ == "__main__":
    # Example usage
    generator = ImageDatasetGenerator(output_dir='data/images')
    
    # Generate dataset from CSV
    if os.path.exists('data/tshirt_data.csv'):
        print("Generating image dataset from CSV...")
        image_df = generator.generate_dataset_from_csv('data/tshirt_data.csv')
        print(f"Generated {len(image_df)} images")
    else:
        print("CSV file not found. Please generate it first using data_generator.py")

