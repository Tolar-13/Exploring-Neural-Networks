# Cancer Diagnosis Using Artificial Neural Networks (ANN) at MD Anderson Cancer Institute

## Overview
This project applies an Artificial Neural Network (ANN) model to diagnose breast cancer using radiological data from fine needle aspirate (FNA) images. The aim is to accurately classify breast masses as **malignant** or **benign** based on 30 numerical features derived from FNA tests.

The model is built using **TensorFlow/Keras**, trained on the **Breast Cancer Wisconsin Diagnostic Dataset**, and evaluated based on standard classification metrics.

---

## Dataset
**Source**: [Kaggle - Breast Cancer Wisconsin Diagnostic Dataset](https://www.kaggle.com/datasets/utkarshx27/breast-cancer-wisconsin-diagnostic-dataset)  
**Features**:  
- 30 numerical features per instance  
- Includes mean, standard error, and worst (largest) values of 10 nuclear features such as:
  - Radius, Texture, Perimeter, Area, Smoothness, Compactness, Concavity, Concave points, Symmetry, Fractal Dimension  
**Target**:  
- `M` = Malignant  
- `B` = Benign  


## Methodology
The project follows a complete machine learning pipeline:

1. **Data Preprocessing**:
   - Removed unnecessary columns
   - Encoded labels (`M` → 1, `B` → 0)
   - Normalised features using `StandardScaler`
   - 80/20 train-test split

2. **Model Development**:
   - Built a Sequential ANN model with:
     - 2 Hidden layers (ReLU)
     - Dropout and L2 regularisation
     - Sigmoid output for binary classification
   - Compiled using `Adam` and `binary_crossentropy`

3. **Training Strategy**:
   - Included `EarlyStopping` to prevent overfitting
   - Applied class weighting to handle data imbalance
   - Tuned classification threshold to 0.35 for higher malignant recall

4. **Evaluation**:
   - Accuracy, Precision, Recall, F1-score
   - Training vs Validation loss/accuracy plots
   - Confusion matrix


## Final Results

| Metric       | Benign | Malignant |
|--------------|--------|-----------|
| Precision    | 0.97   | 0.95      |
| Recall       | 0.97   | 0.95      |
| F1-Score     | 0.97   | 0.95      |
| Accuracy     | -      | 96%       |

---

## Key Insights
- Class weighting and threshold tuning significantly improved malignant recall.
- Validation performance closely mirrored training, indicating good generalisation.
- The model can act as a diagnostic aid in clinical settings, supporting early cancer detection.


## Deliverables
- `Neural_networks.ipynb` – Source notebook with code and commentary
- `brca.csv` – Dataset file
- Plots – Accuracy/Loss curves, confusion matrix
- Documentation (PDF)

---

## References
- Utkarshx27. (2023). Breast Cancer Wisconsin Diagnostic Dataset. Kaggle. https://www.kaggle.com/datasets/utkarshx27/breast-cancer-wisconsin-diagnostic-dataset  
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.  
- Chollet, F. (2018). *Deep Learning with Python*. Manning Publications.  
- Zhang, C. et al. (2019). *Communications of the ACM, 64*(3), 107–115.

---

