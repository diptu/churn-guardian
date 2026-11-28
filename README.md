# Customer Churn Prediction using PyTorch

A deep learning project that predicts whether a music streaming subscriber is likely to churn using the **KKBox Churn Prediction Challenge Dataset**.

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![PyTorch](https://img.shields.io/badge/DeepLearning-PyTorch-red.svg)
![FastAPI](https://img.shields.io/badge/API-FastAPI-green.svg)
![Status](https://img.shields.io/badge/Status-Learning%20Project-yellow)

---
## 📌 Tag line
Predicting customer churn with DL techniques
---




The project uses PyTorch to build, train, and evaluate a neural network model based on customer subscription history, transaction records, and user activity.

## Dataset

**KKBox Churn Prediction Challenge**

- Source: [Kaggle - KKBox Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data)
- Dataset type: Real-world subscription and customer behavior data.
- Target variable: `is_churn`
  - `1`: Customer churned.
  - `0`: Customer did not churn.

### Dataset Files

| File | Description |
|---|---|
| `train_v2.csv` | Customer IDs and churn labels |
| `members_v3.csv` | Customer membership information |
| `transactions_v2.csv` | Subscription and payment history |
| `user_logs_v2.csv` | Customer listening activity |

## Technology Stack

- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook

## Project Structure

```text
customer-churn-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── exploratory_data_analysis.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
│
├── models/
│   └── best_model.pth
│
├── outputs/
│   ├── figures/
│   └── metrics/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Model Architecture

A Feedforward Neural Network (MLP) built with PyTorch.

- Input Layer: Customer features
- Hidden Layer 1: 128 neurons + ReLU
- Hidden Layer 2: 64 neurons + ReLU
- Hidden Layer 3: 32 neurons + ReLU
- Output Layer: 1 neuron

**Loss Function:** Binary Cross Entropy with Logits (BCEWithLogitsLoss)

**Optimizer:** Adam

## Project Workflow

1. Download the KKBox dataset.
2. Explore customer behavior and subscription patterns.
3. Clean and preprocess the data.
4. Perform feature engineering.
5. Split data into training, validation, and test sets.
6. Build a neural network using PyTorch.
7. Train and optimize the model.
8. Evaluate churn prediction performance.
9. Analyze important customer features.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- PR-AUC
- Confusion Matrix


## Expected Outcome

A trained PyTorch neural network capable of predicting customer churn probabilities and identifying subscribers who may be at risk of leaving the platform.

## Future Improvements

- Compare MLP with Logistic Regression, Random Forest, and XGBoost.
- Apply class imbalance handling techniques.
- Use SHAP for model explainability.
- Perform hyperparameter optimization.
- Build an interactive churn prediction dashboard.
- Develop a customer retention recommendation system.

## License

This project is intended for educational and research purposes.

**Dataset:** KKBox Churn Prediction Challenge, WSDM Cup 2018.
