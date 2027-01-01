# Credit Card Fraud Detection

End-to-end machine learning system for detecting fraudulent credit card transactions. Addresses the extreme class imbalance challenge (0.17% fraud rate) using SMOTE oversampling and compares Logistic Regression, Random Forest, and XGBoost models.

## Business Problem

Credit card fraud costs the global financial industry over $30 billion annually. A high-recall fraud detection model directly reduces financial losses — missing a fraud case (false negative) is far more costly than a false alarm. This project optimizes for **recall on the fraud class** while maintaining high precision.

## Dataset

| Attribute | Value |
|---|---|
| Source | Kaggle — European cardholders (September 2013) |
| Transactions | 284,807 |
| Fraudulent | 492 (0.17%) |
| Features | 28 PCA-transformed features + Amount + Time |
| Challenge | Severe class imbalance |

## Results

Measured on a stratified 30% held-out test set (85,443 transactions, 148 of them fraud) with the real class ratio. SMOTE is applied to the training split only.

| Model | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.06 | **0.88** | 0.12 | 0.97 |
| Random Forest | **0.87** | 0.79 | **0.83** | 0.95 |
| XGBoost | 0.77 | 0.79 | 0.78 | **0.97** |

Random Forest has the best balance: it catches 79% of the frauds, and 87% of the transactions it flags are really fraud.

### Correction

The notebook and the capstone report show near-perfect scores (1.00 for Random Forest and XGBoost). Those numbers are too optimistic: SMOTE ran on the full dataset before the train/test split, so synthetic copies of the same frauds ended up in both sets and the test set was 50% fraud. `src/train.py` fixes this, and the table above comes from it.

## Methodology

### Class Imbalance — SMOTE
The dataset has a 577:1 class ratio. SMOTE (Synthetic Minority Oversampling Technique) generates synthetic fraud samples in feature space to create a balanced training set, preventing the model from simply predicting "not fraud" every time.

### Model Pipeline
```
Raw Data → EDA → StandardScaler → Train/Test Split
       → SMOTE (train only) → Model Training → Evaluation
```

### Evaluation Strategy
- Prioritize **Recall** over Accuracy (minimize missed fraud)
- Use **ROC-AUC** and **Precision-Recall curve** for imbalanced evaluation
- Confusion matrix analysis per model

## Key Findings

1. **Random Forest** gives the best trade-off on this data (F1 0.83).
2. **Logistic Regression** finds the most fraud (88%) but raises about 15 false alarms per real fraud, so it is not usable at the default threshold.
3. **Where SMOTE is applied matters.** Moving it after the split changed Random Forest from 1.00 to 0.83 F1.

## Project Structure

```
credit-card-fraud-detection/
├── Credit Card Fraud Detection.ipynb   # Original capstone notebook (see Correction)
├── Capstone Project_Final Report.pdf   # Original capstone report (see Correction)
├── src/train.py                        # Corrected pipeline, source of the results above
└── tests/test_pipeline.py
```

## Quick Start

```bash
git clone https://github.com/BedirhanUlas/credit-card-fraud-detection.git
cd credit-card-fraud-detection

# Download dataset from Kaggle
# kaggle datasets download -d mlg-ulb/creditcardfraud

# put creditcard.csv in dataset/
pip install -r requirements.txt
python -m src.train
pytest
```

## Tech Stack

`Python` · `scikit-learn` · `XGBoost` · `imbalanced-learn (SMOTE)` · `pandas` · `NumPy` · `Matplotlib` · `Seaborn`

## Related

- **Part 1 — EDA & Baseline:** [credit-card-fraud-detection-eda](https://github.com/BedirhanUlas/credit-card-fraud-detection-eda) — Exploratory analysis and logistic regression baseline

## Future Work

- Deploy best model as a real-time scoring API (FastAPI + Redis caching)
- Implement streaming fraud detection with Apache Kafka
- Add model drift monitoring with evidently.ai
- Threshold tuning for cost-sensitive classification

## License

MIT
