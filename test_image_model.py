"""
Test image-based model with sample images
"""

import os
from src.predict_image import TShirtSizeImagePredictor

def main():
    # Initialize predictor
    predictor = TShirtSizeImagePredictor()
    
    # Find sample images
    sample_images_dir = 'data/images'
    sample_images = []
    
    if os.path.exists(sample_images_dir):
        # Get images from each size folder
        for size_dir in os.listdir(sample_images_dir):
            size_path = os.path.join(sample_images_dir, size_dir)
            if os.path.isdir(size_path):
                images = [os.path.join(size_path, f) for f in os.listdir(size_path) 
                         if f.endswith(('.jpg', '.jpeg', '.png'))]
                sample_images.extend(images[:2])  # Take 2 samples per class
        
        if sample_images:
            print("=" * 60)
            print("Testing Image-Based Model")
            print("=" * 60)
            print(f"Found {len(sample_images)} sample images\n")
            
            # Test on sample images
            for image_path in sample_images[:10]:  # Test first 10 images
                try:
                    # Get expected size from folder name
                    expected_size = os.path.basename(os.path.dirname(image_path))
                    
                    result = predictor.predict_from_image_path(
                        image_path,
                        detect_person=False,  # Synthetic images don't need detection
                        show_image=False
                    )
                    
                    predicted_size = result['predicted_size']
                    confidence = result['confidence']
                    is_correct = predicted_size == expected_size
                    
                    print(f"Image: {os.path.basename(image_path)}")
                    print(f"  Expected: {expected_size}, Predicted: {predicted_size} {'✓' if is_correct else '✗'}")
                    print(f"  Confidence: {confidence:.2%}")
                    print(f"  Top 3 Probabilities:")
                    sorted_probs = sorted(result['probabilities'].items(), 
                                         key=lambda x: x[1], reverse=True)[:3]
                    for size, prob in sorted_probs:
                        print(f"    {size}: {prob:.2%}")
                    print()
                    
                except Exception as e:
                    print(f"Error processing {image_path}: {e}\n")
        else:
            print("No sample images found in data/images/")
            print("Please generate images first using: python src/image_data_generator.py")
    else:
        print("Image dataset not found.")
        print("Please generate images first:")
        print("1. python src/data_generator.py  # Generate CSV data")
        print("2. python src/image_data_generator.py  # Generate images")
        print("3. python src/train_image_model.py  # Train model")
    
    print("=" * 60)
    print("Testing completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()

