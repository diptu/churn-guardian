## Day 1 — Environment & Dataset Exploration
**Estimated time:** 5 hours
**Technology:** Python, Polars, PyArrow

- [ ] Set up project structure and Python virtual environment.
- [ ] Download and inspect KKBox CSV files.
- [ ] Install and configure Polars for memory-efficient data processing.
- [ ] Explore large CSV files using `pl.scan_csv()` (`LazyFrame`).
- [ ] Inspect column names, data types, null values and duplicate records.
- [ ] Analyze churn class distribution (`is_churn`).
- [ ] Test lazy queries and streaming Parquet export.
- [ ] Document dataset sizes, memory usage and data-processing strategy.


##  Day 2 — Memory-Efficient Data Processing & Feature Engineering
**Estimated time:** 6 hours
**Technology:** Polars, PyArrow, Parquet

- [ ] Load customer churn labels from `train_v2.csv` using `pl.scan_csv()`.
- [ ] Extract customer membership features from `members_v3.csv`.
- [ ] Process subscription and payment records from `transactions_v2.csv` using Polars `LazyFrame`.
- [ ] Aggregate transaction records by customer ID (`msno`).
- [ ] Engineer customer-level features:
  - [ ] Transaction count.
  - [ ] Average and total payment amount.
  - [ ] Average subscription duration.
  - [ ] Total cancellations.
  - [ ] Latest auto-renewal status.
  - [ ] Average subscription price.
- [ ] Join customer labels, membership information and transaction aggregates.
- [ ] Handle missing values, invalid records and duplicate customer IDs.
- [ ] Apply chronological sorting and establish the initial prediction cutoff to prevent data leakage.
- [ ] Export the processed customer-level dataset into compressed Parquet format using ZSTD.
- [ ] Validate output schema, row count, file size and memory consumption.

## Day 3 — EDA & Feature Engineering
**Estimated time:** 6 hours
**Technology:** Polars, NumPy, Matplotlib, Seaborn, PyArrow

- [ ] Perform exploratory data analysis (EDA) on the customer-level Parquet dataset.
- [ ] Analyze churn vs. non-churn customer distributions.
- [ ] Investigate subscription, payment, transaction and cancellation patterns.
- [ ] Explore demographic features such as age, gender, city and registration channel.
- [ ] Engineer customer-level features:
  - [ ] Transaction frequency.
  - [ ] Average and total payment amount.
  - [ ] Average subscription duration.
  - [ ] Auto-renewal status.
  - [ ] Cancellation frequency.
  - [ ] Days since last transaction.
- [ ] Handle missing values, invalid values, duplicates and outliers using Polars.
- [ ] Encode categorical variables and prepare numerical features.
- [ ] Analyze feature correlations and distributions.
- [ ] Define prediction cutoff dates and remove temporal data leakage.
- [ ] Create chronological training, validation and test splits.
- [ ] Export the final feature dataset into compressed Parquet format.

## Day 4 — PyTorch Model Development & Training
**Estimated time:** 6 hours
**Technology:** PyTorch, Polars, NumPy, Scikit-learn

- [ ] Load the processed customer-level Parquet dataset using Polars.
- [ ] Perform final data cleaning, categorical encoding and numerical feature scaling.
- [ ] Split data into training and validation sets using a leakage-safe strategy.
- [ ] Convert processed features into PyTorch tensors (`float32`).
- [ ] Implement a custom PyTorch `Dataset` and `DataLoader` for mini-batch training.
- [ ] Build a Feedforward Neural Network (MLP):
  - [ ] Input Layer: Customer features
  - [ ] Hidden Layer 1: 128 neurons + ReLU + Dropout
  - [ ] Hidden Layer 2: 64 neurons + ReLU + Dropout
  - [ ] Hidden Layer 3: 32 neurons + ReLU
  - [ ] Output Layer: 1 neuron (churn probability logit)
- [ ] Configure `BCEWithLogitsLoss` with class weights to handle churn imbalance.
- [ ] Configure Adam optimizer and learning rate (`0.001`).
- [ ] Train the model using mini-batches (start with batch size `1024`).
- [ ] Track training loss and validation ROC-AUC after each epoch.
- [ ] Save model checkpoints and preprocessing artifacts.


## Day 5 — Model Evaluation & Optimization
**Estimated time:** 5 hours
**Technology:** PyTorch, Scikit-learn, Polars, Matplotlib, Seaborn

- [ ] Evaluate the trained PyTorch MLP on the validation dataset.
- [ ] Calculate ROC-AUC, PR-AUC, precision, recall, F1-score and accuracy.
- [ ] Generate confusion matrix, ROC curve and Precision-Recall curve.
- [ ] Analyze class imbalance and experiment with `BCEWithLogitsLoss` and positive class weighting.
- [ ] Tune hyperparameters:
  - [ ] Learning rate
  - [ ] Batch size
  - [ ] Hidden layer dimensions
  - [ ] Dropout rate
- [ ] Experiment with different classification thresholds.
- [ ] Build a Logistic Regression baseline using Scikit-learn.
- [ ] Compare PyTorch MLP against Logistic Regression.
- [ ] Record evaluation metrics and experiment results using Polars.


## Day 6 — Listening Behavior & Model Explainability
**Estimated time:** 6 hours
**Technology:** Polars, PyTorch, SHAP

- [ ] Process the large `user_logs.csv` using Polars `LazyFrame` (`pl.scan_csv()`).
- [ ] Apply date filtering to avoid loading unnecessary records.
- [ ] Aggregate listening behavior by customer using Polars streaming execution.
- [ ] Engineer behavioral features:
  - [ ] Total listening duration.
  - [ ] Total unique songs played.
  - [ ] Number of active listening days.
  - [ ] Song completion statistics (`num_25`, `num_50`, `num_75`, `num_985`).
  - [ ] Average daily listening activity.
- [ ] Export aggregated listening features to compressed Parquet.
- [ ] Merge listening features with the existing customer-level feature dataset.
- [ ] Retrain the PyTorch MLP using the extended feature set.
- [ ] Compare model performance before and after adding listening features.
- [ ] Apply SHAP to identify the most influential churn predictors.

### Expected Deliverables
- `listening_features.parquet`
- Updated customer-level feature dataset
- Retrained PyTorch model
- Baseline vs. enhanced model comparison
- SHAP feature-importance visualization

## Day 7 — Pipeline Finalization & GitHub Deployment
**Estimated time:** 5–6 hours
**Technology:** Polars, PyTorch, Scikit-learn, Git, GitHub

- [ ] Refactor Polars data-processing scripts and optimize `LazyFrame` execution.
- [ ] Finalize the end-to-end pipeline: CSV → Polars → Parquet → PyTorch.
- [ ] Validate data quality, feature consistency and leakage prevention.
- [ ] Save trained PyTorch model (`.pth`), scaler and feature schema.
- [ ] Finalize evaluation metrics: ROC-AUC, PR-AUC, precision, recall and F1-score.
- [ ] Generate final visualizations: confusion matrix, ROC curve, PR curve and feature importance.
- [ ] Create reproducible training and evaluation scripts.
- [ ] Complete `README.md`, `requirements.txt` and `.gitignore`.
- [ ] Exclude raw CSV files, temporary files and large datasets from Git.
- [ ] Push the finalized project to GitHub.
