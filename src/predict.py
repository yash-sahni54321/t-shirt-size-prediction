"""
Predict T-shirt Size using trained model
"""

import joblib
import numpy as np
import pandas as pd
import os

class TShirtSizePredictor:
    """
    T-shirt Size Prediction Class
    """
    
    def __init__(self, model_path='models/tshirt_size_model.pkl', 
                 encoder_path='models/label_encoder.pkl',
                 feature_columns_path='models/feature_columns.pkl'):
        """
        Initialize the predictor
        
        Parameters:
        -----------
        model_path : str
            Path to the trained model
        encoder_path : str
            Path to the label encoder
        feature_columns_path : str
            Path to the feature columns list
        """
        if not all(os.path.exists(path) for path in [model_path, encoder_path, feature_columns_path]):
            raise FileNotFoundError("Model files not found. Please train the model first using train_model.py")
        
        self.model = joblib.load(model_path)
        self.label_encoder = joblib.load(encoder_path)
        self.feature_columns = joblib.load(feature_columns_path)
    
    def predict(self, height, weight, chest, age, gender):
        """
        Predict T-shirt size
        
        Parameters:
        -----------
        height : float
            Height in cm
        weight : float
            Weight in kg
        chest : float
            Chest size in cm
        age : int
            Age in years
        gender : int
            Gender (0: Female, 1: Male)
        
        Returns:
        --------
        str
            Predicted T-shirt size
        """
        # Create feature array
        features = np.array([[height, weight, chest, age, gender]])
        
        # Make prediction
        prediction = self.model.predict(features)[0]
        
        # Convert to size label
        size = self.label_encoder.inverse_transform([prediction])[0]
        
        # Get prediction probabilities
        probabilities = self.model.predict_proba(features)[0]
        prob_dict = {self.label_encoder.classes_[i]: prob 
                    for i, prob in enumerate(probabilities)}
        
        return size, prob_dict
    
    def predict_batch(self, data):
        """
        Predict T-shirt sizes for multiple samples
        
        Parameters:
        -----------
        data : pd.DataFrame or list of dicts
            Input data with columns: height, weight, chest, age, gender
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with predictions and probabilities
        """
        if isinstance(data, list):
            data = pd.DataFrame(data)
        
        # Ensure correct column order
        features = data[self.feature_columns].values
        
        # Make predictions
        predictions = self.model.predict(features)
        sizes = self.label_encoder.inverse_transform(predictions)
        
        # Get probabilities
        probabilities = self.model.predict_proba(features)
        
        # Create results DataFrame
        results = data.copy()
        results['predicted_size'] = sizes
        
        # Add probability for each class
        for i, class_name in enumerate(self.label_encoder.classes_):
            results[f'prob_{class_name}'] = probabilities[:, i]
        
        return results

def main():
    """
    Example usage of the predictor
    """
    print("=" * 50)
    print("T-shirt Size Prediction")
    print("=" * 50)
    
    try:
        # Initialize predictor
        predictor = TShirtSizePredictor()
        
        # Example predictions
        print("\nExample Predictions:")
        print("-" * 50)
        
        examples = [
            {"height": 175, "weight": 75, "chest": 100, "age": 30, "gender": 1, "name": "Male, 175cm, 75kg"},
            {"height": 165, "weight": 60, "chest": 90, "age": 25, "gender": 0, "name": "Female, 165cm, 60kg"},
            {"height": 180, "weight": 85, "chest": 110, "age": 35, "gender": 1, "name": "Male, 180cm, 85kg"},
            {"height": 170, "weight": 65, "chest": 95, "age": 28, "gender": 0, "name": "Female, 170cm, 65kg"},
        ]
        
        for example in examples:
            name = example.pop("name")
            size, probabilities = predictor.predict(**example)
            print(f"\n{name}:")
            print(f"  Predicted Size: {size}")
            print(f"  Probabilities:")
            for sz, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
                print(f"    {sz}: {prob:.3f}")
        
        # Batch prediction example
        print("\n" + "-" * 50)
        print("Batch Prediction Example:")
        print("-" * 50)
        batch_data = pd.DataFrame([
            {"height": 175, "weight": 75, "chest": 100, "age": 30, "gender": 1},
            {"height": 165, "weight": 60, "chest": 90, "age": 25, "gender": 0},
            {"height": 180, "weight": 85, "chest": 110, "age": 35, "gender": 1},
        ])
        
        batch_results = predictor.predict_batch(batch_data)
        print(batch_results[['height', 'weight', 'chest', 'predicted_size']])
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please train the model first using: python src/train_model.py")

if __name__ == "__main__":
    main()

