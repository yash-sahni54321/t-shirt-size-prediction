# T-shirt Size Prediction - Architecture & Data Flow

## 🏗️ System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     T-SHIRT SIZE PREDICTION SYSTEM              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │
        ┌─────────────────────┴─────────────────────┐
        │                                           │
        ▼                                           ▼
┌───────────────┐                          ┌───────────────┐
│  DATA LAYER   │                          │  MODEL LAYER  │
│               │                          │               │
│  - Generation │                          │  - Training   │
│  - Storage    │                          │  - Evaluation │
│  - Preprocess │                          │  - Persistence│
└───────┬───────┘                          └───────┬───────┘
        │                                           │
        └─────────────────────┬─────────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │ PREDICTION LAYER│
                    │                 │
                    │  - Inference    │
                    │  - Results      │
                    └─────────────────┘
```

## 📊 Data Flow Diagram

### Complete Data Flow

```
┌──────────────────────────────────────────────────────────────────┐
│                        1. DATA GENERATION                        │
└──────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
        ▼                     ▼                     ▼
   ┌────────┐           ┌────────┐           ┌────────┐
   │ Height │           │ Weight │           │ Chest  │
   │ (cm)   │           │ (kg)   │           │ (cm)   │
   └───┬────┘           └───┬────┘           └───┬────┘
       │                    │                    │
       └────────────────────┼────────────────────┘
                            │
                            ▼
                   ┌────────────────┐
                   │  Age, Gender   │
                   └────────┬───────┘
                            │
                            ▼
                   ┌────────────────┐
                   │ Size Assignment│
                   │  (XS-S-M-L-XL) │
                   └────────┬───────┘
                            │
                            ▼
                   ┌────────────────┐
                   │  CSV File      │
                   │  (data/*.csv)  │
                   └────────────────┘


┌──────────────────────────────────────────────────────────────────┐
│                        2. DATA PREPROCESSING                     │
└──────────────────────────────────────────────────────────────────┘
                              │
                            │
                            ▼
                   ┌────────────────┐
                   │  Load CSV      │
                   │  (pandas)      │
                   └────────┬───────┘
                            │
                            ▼
        ┌───────────────────┴───────────────────┐
        │                                       │
        ▼                                       ▼
┌───────────────┐                      ┌───────────────┐
│   Features    │                      │    Labels     │
│               │                      │               │
│ - height      │                      │ - size        │
│ - weight      │                      │   (encoded)   │
│ - chest       │                      │               │
│ - age         │                      │               │
│ - gender      │                      │               │
└───────┬───────┘                      └───────┬───────┘
        │                                       │
        └───────────────┬───────────────────────┘
                        │
                        ▼
            ┌───────────────────────┐
            │   Train/Test Split    │
            │   (80% / 20%)         │
            └───────────┬───────────┘
                        │
        ┌───────────────┴───────────────┐
        │                               │
        ▼                               ▼
┌───────────────┐              ┌───────────────┐
│ Training Data │              │  Test Data    │
│   (800 samples)│             │  (200 samples)│
└───────────────┘              └───────────────┘


┌──────────────────────────────────────────────────────────────────┐
│                        3. MODEL TRAINING                         │
└──────────────────────────────────────────────────────────────────┘
                              │
                            │
                            ▼
                   ┌────────────────┐
                   │ Random Forest  │
                   │  Classifier    │
                   └────────┬───────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
        ▼                   ▼                   ▼
   ┌────────┐          ┌────────┐          ┌────────┐
   │ Tree 1 │          │ Tree 2 │    ...   │ Tree N │
   └───┬────┘          └───┬────┘          └───┬────┘
       │                   │                   │
       └───────────────────┼───────────────────┘
                           │
                           ▼
                   ┌────────────────┐
                   │  Voting        │
                   │  (Majority)    │
                   └────────┬───────┘
                            │
                            ▼
                   ┌────────────────┐
                   │ Trained Model  │
                   │  (.pkl file)   │
                   └────────────────┘


┌──────────────────────────────────────────────────────────────────┐
│                        4. MODEL EVALUATION                       │
└──────────────────────────────────────────────────────────────────┘
                              │
                            │
                            ▼
                   ┌────────────────┐
                   │  Test Data     │
                   │  (Unseen)      │
                   └────────┬───────┘
                            │
                            ▼
                   ┌────────────────┐
                   │  Predictions   │
                   └────────┬───────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
        ▼                   ▼                   ▼
┌───────────────┐  ┌───────────────┐  ┌───────────────┐
│   Accuracy    │  │  Confusion    │  │   Feature     │
│   Score       │  │  Matrix       │  │  Importance   │
└───────────────┘  └───────────────┘  └───────────────┘


┌──────────────────────────────────────────────────────────────────┐
│                        5. PREDICTION                             │
└──────────────────────────────────────────────────────────────────┘
                              │
                            │
                            ▼
                   ┌────────────────┐
                   │  User Input    │
                   │                │
                   │ - height: 175  │
                   │ - weight: 75   │
                   │ - chest: 100   │
                   │ - age: 30      │
                   │ - gender: 1    │
                   └────────┬───────┘
                            │
                            ▼
                   ┌────────────────┐
                   │  Preprocessing │
                   │  [175,75,100,  │
                   │   30,1]        │
                   └────────┬───────┘
                            │
                            ▼
                   ┌────────────────┐
                   │  Load Model    │
                   │  (.pkl file)   │
                   └────────┬───────┘
                            │
                            ▼
                   ┌────────────────┐
                   │  Prediction    │
                   │  (Random Forest)│
                   └────────┬───────┘
                            │
                            ▼
                   ┌────────────────┐
                   │  Decode Label  │
                   │  (3 → "L")     │
                   └────────┬───────┘
                            │
                            ▼
                   ┌────────────────┐
                   │  Output        │
                   │                │
                   │ Size: L        │
                   │ Confidence:    │
                   │ 70%            │
                   └────────────────┘
```

## 🔄 Component Interaction

### Data Generator Component

```
┌─────────────────────────────────────┐
│      data_generator.py              │
├─────────────────────────────────────┤
│                                     │
│  generate_tshirt_data()             │
│  ├─ Generate random measurements   │
│  ├─ Apply gender adjustments       │
│  ├─ Assign sizes                   │
│  ├─ Add noise                      │
│  └─ Save to CSV                    │
│                                     │
└──────────────┬──────────────────────┘
               │
               ▼
        ┌──────────────┐
        │ tshirt_data  │
        │    .csv      │
        └──────────────┘
```

### Model Training Component

```
┌─────────────────────────────────────┐
│       train_model.py                │
├─────────────────────────────────────┤
│                                     │
│  load_data()                        │
│  ├─ Read CSV file                   │
│  └─ Return DataFrame                │
│                                     │
│  preprocess_data()                  │
│  ├─ Extract features                │
│  ├─ Encode labels                   │
│  └─ Return X, y                     │
│                                     │
│  train_model()                      │
│  ├─ Initialize Random Forest        │
│  ├─ Fit to training data            │
│  └─ Return trained model            │
│                                     │
│  evaluate_model()                   │
│  ├─ Make predictions                │
│  ├─ Calculate metrics               │
│  └─ Generate visualizations         │
│                                     │
└──────────────┬──────────────────────┘
               │
        ┌──────┴──────┐
        │             │
        ▼             ▼
┌─────────────┐  ┌─────────────┐
│ model.pkl   │  │ plots.png   │
└─────────────┘  └─────────────┘
```

### Prediction Component

```
┌─────────────────────────────────────┐
│         predict.py                  │
├─────────────────────────────────────┤
│                                     │
│  TShirtSizePredictor                │
│  ├─ __init__()                      │
│  │  └─ Load model & encoder         │
│  │                                  │
│  ├─ predict()                       │
│  │  ├─ Accept measurements          │
│  │  ├─ Make prediction              │
│  │  ├─ Decode label                 │
│  │  └─ Return size & probabilities  │
│  │                                  │
│  └─ predict_batch()                 │
│     ├─ Accept multiple inputs       │
│     ├─ Batch prediction             │
│     └─ Return results DataFrame     │
│                                     │
└─────────────────────────────────────┘
```

## 🎯 Decision Flow

### Size Prediction Logic (Training Data)

```
                    START
                     │
                     ▼
            ┌────────────────┐
            │  Chest Size    │
            │  Measurement   │
            └────────┬───────┘
                     │
        ┌────────────┼────────────┐
        │            │            │
        ▼            ▼            ▼
   chest < 85   85-92 cm    92-100 cm
        │            │            │
        │            │            ▼
        ▼            ▼       ┌────────┐
      "XS"         "S"       │   "M"  │
                             └───┬────┘
                                 │
                    ┌────────────┼────────────┐
                    │            │            │
                    ▼            ▼            ▼
               100-108 cm   108-116 cm   chest > 116
                    │            │            │
                    ▼            ▼            ▼
                   "L"         "XL"        "XXL"
                    │            │            │
                    └────────────┼────────────┘
                                 │
                                 ▼
                          Height Adjustment
                                 │
                    ┌────────────┼────────────┐
                    │            │            │
                    ▼            ▼            ▼
              height < 160   normal    height > 185
                    │            │            │
                    ▼            │            ▼
              Reduce size    Keep size   Increase size
                    │            │            │
                    └────────────┼────────────┘
                                 │
                                 ▼
                           Final Size
                                 │
                                 ▼
                                END
```

### Random Forest Prediction Flow

```
                    START
                     │
                     ▼
            ┌────────────────┐
            │  Input Features│
            │  [h,w,c,a,g]   │
            └────────┬───────┘
                     │
        ┌────────────┼────────────┐
        │            │            │
        ▼            ▼            ▼
   ┌────────┐  ┌────────┐  ┌────────┐
   │ Tree 1 │  │ Tree 2 │  │ Tree N │
   │        │  │        │  │        │
   │  → "L" │  │  → "L" │  │  → "M" │
   └───┬────┘  └───┬────┘  └───┬────┘
       │           │           │
       └───────────┼───────────┘
                   │
                   ▼
            ┌──────────────┐
            │    Voting    │
            │              │
            │  L: 4 votes  │
            │  M: 1 vote   │
            └──────┬───────┘
                   │
                   ▼
            ┌──────────────┐
            │  Prediction  │
            │     "L"      │
            └──────┬───────┘
                   │
                   ▼
            ┌──────────────┐
            │ Probabilities│
            │              │
            │ XS: 1%       │
            │ S:  5%       │
            │ M:  15%      │
            │ L:  70%      │
            │ XL: 8%       │
            │ XXL: 1%      │
            └──────┬───────┘
                   │
                   ▼
                   END
```

## 📦 File Dependencies

```
┌─────────────────────┐
│  data_generator.py  │
└──────────┬──────────┘
           │
           ▼
    ┌──────────────┐
    │ tshirt_data  │
    │    .csv      │
    └──────┬───────┘
           │
           ▼
┌─────────────────────┐
│   train_model.py    │
└──────────┬──────────┘
           │
     ┌─────┴─────┐
     │           │
     ▼           ▼
┌─────────┐  ┌──────────────┐
│ model.  │  │ encoder.pkl  │
│ pkl     │  │              │
└────┬────┘  └──────┬───────┘
     │              │
     └──────┬───────┘
            │
            ▼
┌─────────────────────┐
│    predict.py       │
└─────────────────────┘
```

## 🔍 Data Structure

### Input Data Format

```python
{
    'height': 175.0,    # cm
    'weight': 75.0,     # kg
    'chest': 100.0,     # cm
    'age': 30,          # years
    'gender': 1,        # 0: Female, 1: Male
    'size': 'L'         # XS, S, M, L, XL, XXL
}
```

### Model Input Format

```python
[
    [175.0, 75.0, 100.0, 30, 1]  # Single sample
    # or
    [[175, 75, 100, 30, 1],      # Multiple samples
     [165, 60, 90, 25, 0],
     ...]
]
```

### Model Output Format

```python
{
    'predicted_size': 'L',
    'probabilities': {
        'XS': 0.01,
        'S': 0.05,
        'M': 0.15,
        'L': 0.70,
        'XL': 0.08,
        'XXL': 0.01
    }
}
```

---

## 🎨 Visualization Suggestions

### For Presentations

1. **Use flowcharts** to show data flow
2. **Use diagrams** to show component interaction
3. **Use charts** to show model performance
4. **Use examples** to illustrate predictions

### Tools for Creating Diagrams

- **Draw.io**: Free online diagram tool
- **Lucidchart**: Professional diagram tool
- **PowerPoint**: Built-in shapes and connectors
- **Mermaid**: Markdown-based diagrams
- **PlantUML**: Text-based UML diagrams

---

**This architecture document provides a visual representation of how the system works! 🎯**

