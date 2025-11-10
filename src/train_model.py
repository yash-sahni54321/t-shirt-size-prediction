"""
Train Machine Learning Model for T-shirt Size Prediction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(data_path='data/tshirt_data.csv'):
    """
    Load dataset from CSV file
    
    Parameters:
    -----------
    data_path : str
        Path to the CSV file
    
    Returns:
    --------
    pd.DataFrame
        Loaded dataset
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}. Please run data_generator.py first.")
    
    return pd.read_csv(data_path)

def preprocess_data(df):
    """
    Preprocess the dataset for training
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw dataset
    
    Returns:
    --------
    tuple
        Features (X) and target (y) arrays
    """
    # Select features
    feature_columns = ['height', 'weight', 'chest', 'age', 'gender']
    X = df[feature_columns].values
    
    # Encode target labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['size'])
    
    return X, y, label_encoder, feature_columns

def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """
    Train Random Forest classifier
    
    Parameters:
    -----------
    X_train : np.array
        Training features
    y_train : np.array
        Training labels
    n_estimators : int
        Number of trees in the forest
    random_state : int
        Random seed
    
    Returns:
    --------
    RandomForestClassifier
        Trained model
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2
    )
    
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test, label_encoder):
    """
    Evaluate the trained model
    
    Parameters:
    -----------
    model : RandomForestClassifier
        Trained model
    X_test : np.array
        Test features
    y_test : np.array
        Test labels
    label_encoder : LabelEncoder
        Label encoder for inverse transformation
    
    Returns:
    --------
    dict
        Evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    
    # Get class names
    class_names = label_encoder.classes_
    
    # Classification report
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    return {
        'accuracy': accuracy,
        'report': report,
        'confusion_matrix': cm,
        'class_names': class_names
    }

def plot_confusion_matrix(cm, class_names, save_path='models/confusion_matrix.png'):
    """
    Plot and save confusion matrix
    
    Parameters:
    -----------
    cm : np.array
        Confusion matrix
    class_names : list
        List of class names
    save_path : str
        Path to save the plot
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    print(f"Confusion matrix saved to {save_path}")

def plot_feature_importance(model, feature_names, save_path='models/feature_importance.png'):
    """
    Plot and save feature importance
    
    Parameters:
    -----------
    model : RandomForestClassifier
        Trained model
    feature_names : list
        List of feature names
    save_path : str
        Path to save the plot
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title('Feature Importance')
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    print(f"Feature importance plot saved to {save_path}")

def main():
    """
    Main training pipeline
    """
    print("=" * 50)
    print("T-shirt Size Prediction - Model Training")
    print("=" * 50)
    
    # Load data
    print("\n1. Loading data...")
    df = load_data()
    print(f"   Loaded {len(df)} samples")
    print(f"   Features: {df.shape[1] - 1}")
    print(f"   Size distribution:\n{df['size'].value_counts()}")
    
    # Preprocess data
    print("\n2. Preprocessing data...")
    X, y, label_encoder, feature_columns = preprocess_data(df)
    print(f"   Features: {feature_columns}")
    print(f"   Classes: {label_encoder.classes_}")
    
    # Split data
    print("\n3. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Training samples: {len(X_train)}")
    print(f"   Test samples: {len(X_test)}")
    
    # Train model
    print("\n4. Training model...")
    model = train_model(X_train, y_train)
    print("   Model trained successfully!")
    
    # Evaluate model
    print("\n5. Evaluating model...")
    results = evaluate_model(model, X_test, y_test, label_encoder)
    print(f"   Accuracy: {results['accuracy']:.4f}")
    print(f"\n   Classification Report:")
    print(classification_report(y_test, model.predict(X_test), 
                                target_names=results['class_names']))
    
    # Plot confusion matrix
    print("\n6. Generating plots...")
    plot_confusion_matrix(results['confusion_matrix'], results['class_names'])
    plot_feature_importance(model, feature_columns)
    
    # Save model and encoder
    print("\n7. Saving model...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/tshirt_size_model.pkl')
    joblib.dump(label_encoder, 'models/label_encoder.pkl')
    joblib.dump(feature_columns, 'models/feature_columns.pkl')
    print("   Model saved to models/tshirt_size_model.pkl")
    print("   Label encoder saved to models/label_encoder.pkl")
    print("   Feature columns saved to models/feature_columns.pkl")
    
    print("\n" + "=" * 50)
    print("Training completed successfully!")
    print("=" * 50)

if __name__ == "__main__":
    main()

