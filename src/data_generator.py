"""
Data Generator for T-shirt Size Prediction
Creates a synthetic dataset with realistic measurements
"""

import pandas as pd
import numpy as np

def generate_tshirt_data(n_samples=1000, random_state=42):
    """
    Generate synthetic T-shirt size prediction dataset
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    pd.DataFrame
        Dataset with features and target size
    """
    np.random.seed(random_state)
    
    # Generate features
    height = np.random.normal(170, 10, n_samples)  # Height in cm
    weight = np.random.normal(70, 12, n_samples)   # Weight in kg
    chest = np.random.normal(95, 8, n_samples)     # Chest size in cm
    age = np.random.randint(18, 65, n_samples)     # Age in years
    gender = np.random.choice([0, 1], n_samples)   # 0: Female, 1: Male
    
    # Adjust measurements based on gender
    height = np.where(gender == 1, height + 8, height)
    weight = np.where(gender == 1, weight + 10, weight)
    chest = np.where(gender == 1, chest + 5, chest)
    
    # Define size mapping based on chest size and height
    # Simplified size prediction logic
    sizes = []
    for i in range(n_samples):
        if chest[i] < 85:
            size = 'XS'
        elif chest[i] < 92:
            size = 'S'
        elif chest[i] < 100:
            size = 'M'
        elif chest[i] < 108:
            size = 'L'
        elif chest[i] < 116:
            size = 'XL'
        else:
            size = 'XXL'
        
        # Adjust based on height for better accuracy
        size_list = ['XS', 'S', 'M', 'L', 'XL', 'XXL']
        size_idx = size_list.index(size)
        
        # If person is short and has larger size, reduce by one size
        if height[i] < 160 and size_idx > 1:  # If size is M or larger
            size_idx = max(0, size_idx - 1)
            size = size_list[size_idx]
        # If person is tall and has smaller size, increase by one size
        elif height[i] > 185 and size_idx < 4:  # If size is XL or smaller
            size_idx = min(5, size_idx + 1)
            size = size_list[size_idx]
        
        sizes.append(size)
    
    # Create DataFrame
    data = pd.DataFrame({
        'height': height,
        'weight': weight,
        'chest': chest,
        'age': age,
        'gender': gender,
        'size': sizes
    })
    
    # Add some noise to make it more realistic
    data['height'] = data['height'] + np.random.normal(0, 1, n_samples)
    data['weight'] = data['weight'] + np.random.normal(0, 2, n_samples)
    data['chest'] = data['chest'] + np.random.normal(0, 1.5, n_samples)
    
    # Round values
    data['height'] = data['height'].round(1)
    data['weight'] = data['weight'].round(1)
    data['chest'] = data['chest'].round(1)
    
    return data

if __name__ == "__main__":
    # Generate dataset
    print("Generating T-shirt size prediction dataset...")
    df = generate_tshirt_data(n_samples=1000)
    
    # Save to CSV
    import os
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/tshirt_data.csv', index=False)
    
    print(f"Dataset generated with {len(df)} samples")
    print("\nDataset preview:")
    print(df.head())
    print("\nSize distribution:")
    print(df['size'].value_counts())

