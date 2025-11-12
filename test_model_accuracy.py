"""
Test model accuracy on test dataset
"""

import pandas as pd
from src.predict import TShirtSizePredictor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

def main():
    # Load test data
    if not os.path.exists('data/tshirt_data.csv'):
        print("Error: Test data not found. Please generate it first:")
        print("python src/data_generator.py")
        return
    
    test_data = pd.read_csv('data/tshirt_data.csv')
    # Use 20% of data for testing (same as training split)
    test_data = test_data.sample(n=min(200, len(test_data)), random_state=42)
    
    print("=" * 60)
    print("Testing CSV-Based Model Accuracy")
    print("=" * 60)
    print(f"Test samples: {len(test_data)}\n")
    
    # Initialize predictor
    predictor = TShirtSizePredictor()
    
    # Make predictions
    predictions = []
    true_labels = []
    
    print("Making predictions...")
    for idx, row in test_data.iterrows():
        # Get true label
        true_label = row['size']
        true_labels.append(true_label)
        
        # Make prediction
        try:
            predicted_size, _ = predictor.predict(
                height=row['height'],
                weight=row['weight'],
                chest=row['chest'],
                age=row['age'],
                gender=row['gender']
            )
            predictions.append(predicted_size)
        except Exception as e:
            print(f"Error predicting for row {idx}: {e}")
            predictions.append(None)
    
    # Remove None predictions
    valid_indices = [i for i, p in enumerate(predictions) if p is not None]
    predictions = [predictions[i] for i in valid_indices]
    true_labels = [true_labels[i] for i in valid_indices]
    
    if len(predictions) == 0:
        print("No valid predictions made.")
        return
    
    # Calculate accuracy
    accuracy = accuracy_score(true_labels, predictions)
    print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(true_labels, predictions))
    
    # Confusion matrix
    cm = confusion_matrix(true_labels, predictions)
    
    # Get unique labels
    labels = sorted(set(true_labels + predictions))
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix - Test Dataset')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    os.makedirs('models', exist_ok=True)
    plt.savefig('models/test_confusion_matrix.png')
    print(f"\nConfusion matrix saved to models/test_confusion_matrix.png")
    plt.close()
    
    print("\n" + "=" * 60)
    print("Testing completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()

