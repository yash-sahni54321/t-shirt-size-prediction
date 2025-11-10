"""
Example usage script for T-shirt Size Prediction Project
This script demonstrates the complete workflow
"""

import os
import sys

def main():
    print("=" * 60)
    print("T-shirt Size Prediction - Complete Workflow Example")
    print("=" * 60)
    
    # Step 1: Generate dataset
    print("\n[Step 1] Generating dataset...")
    print("-" * 60)
    os.system("python src/data_generator.py")
    
    # Step 2: Train model
    print("\n[Step 2] Training model...")
    print("-" * 60)
    os.system("python src/train_model.py")
    
    # Step 3: Make predictions
    print("\n[Step 3] Making predictions...")
    print("-" * 60)
    os.system("python src/predict.py")
    
    print("\n" + "=" * 60)
    print("Workflow completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Check the model performance in models/confusion_matrix.png")
    print("2. Review feature importance in models/feature_importance.png")
    print("3. Use the TShirtSizePredictor class in your own code")
    print("4. See README.md for more details and customization options")

if __name__ == "__main__":
    main()

