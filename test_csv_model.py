"""
Test CSV-based model with custom test cases
"""

from src.predict import TShirtSizePredictor

def main():
    # Initialize predictor
    predictor = TShirtSizePredictor()
    
    # Test cases
    test_cases = [
        {"height": 175, "weight": 75, "chest": 100, "age": 30, "gender": 1, "name": "Male, 175cm, 75kg"},
        {"height": 165, "weight": 60, "chest": 90, "age": 25, "gender": 0, "name": "Female, 165cm, 60kg"},
        {"height": 180, "weight": 85, "chest": 110, "age": 35, "gender": 1, "name": "Male, 180cm, 85kg"},
        {"height": 170, "weight": 65, "chest": 95, "age": 28, "gender": 0, "name": "Female, 170cm, 65kg"},
        {"height": 185, "weight": 95, "chest": 115, "age": 40, "gender": 1, "name": "Male, 185cm, 95kg"},
    ]
    
    print("=" * 60)
    print("Testing CSV-Based Model")
    print("=" * 60)
    
    for case in test_cases:
        name = case.pop("name")
        size, probabilities = predictor.predict(**case)
        
        print(f"\n{name}:")
        print(f"  Measurements: Height={case['height']}cm, Weight={case['weight']}kg, Chest={case['chest']}cm")
        print(f"  Predicted Size: {size}")
        print(f"  Confidence: {max(probabilities.values()):.2%}")
        print(f"  Probabilities:")
        for sz, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
            marker = "✓" if sz == size else " "
            print(f"    {marker} {sz}: {prob:.2%}")
    
    print("\n" + "=" * 60)
    print("Testing completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()

