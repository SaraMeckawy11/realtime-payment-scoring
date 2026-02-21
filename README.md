# Real-Time Payment Fraud Scoring System

A production-grade, end-to-end real-time fraud detection pipeline that ingests credit card transactions via **Apache Kafka**, scores them with a trained **HistGradientBoostingClassifier** ML model, and persists results to **MySQL** — all in Python.

## Architecture

```
┌──────────────┐    Kafka Topic     ┌──────────────────┐     MySQL
│  producer.py │ ──────────────────►│ consumer_scoring  │ ──────────►  transactions
│  (fraud_data │  payment-          │   _to_mysql.py    │              table
│   .csv)      │  transactions      │  (ML scoring)     │
└──────────────┘                    └──────────────────┘
                                           │
                                     model.joblib
                                     (HistGradientBoosting)
```

## Dataset

| Property           | Value                                                       |
| ------------------ | ----------------------------------------------------------- |
| **Source**         | [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/) |
| **File**           | `fraud_data.csv`                                            |
| **Total Records**  | 14,446                                                      |
| **Fraud Rate**     | ~12.77% (1,844 fraud / 12,602 legitimate)                   |
| **Corrupted Rows** | 2 (auto-cleaned via `pd.to_numeric(errors='coerce')`)       |

## Feature Engineering (16 Features)

The model uses 16 engineered features extracted from raw transaction data:

| #   | Feature                | Description                                              |
| --- | ---------------------- | -------------------------------------------------------- |
| 1   | `amt`                  | Transaction amount                                       |
| 2   | `lat`                  | Cardholder latitude                                      |
| 3   | `long`                 | Cardholder longitude                                     |
| 4   | `city_pop`             | City population                                          |
| 5   | `merch_lat`            | Merchant latitude                                        |
| 6   | `merch_long`           | Merchant longitude                                       |
| 7   | `hour`                 | Hour of transaction (0–23)                               |
| 8   | `day_of_week`          | Day of week (0=Mon … 6=Sun)                              |
| 9   | `is_weekend`           | 1 if Saturday/Sunday, else 0                             |
| 10  | `month`                | Month of transaction (1–12)                              |
| 11  | `time_bin`             | Time period (0=night, 1=morning, 2=afternoon, 3=evening) |
| 12  | `distance_to_merchant` | Haversine-style distance between card and merchant       |
| 13  | `log_amt`              | Log-transformed amount (`log1p`)                         |
| 14  | `amt_per_capita`       | Amount divided by city population                        |
| 15  | `age`                  | Cardholder age (derived from `dob`)                      |
| 16  | `category_freq`        | Frequency-encoded merchant category                      |

## Model Comparison on Our Data

Three models were evaluated on the same dataset with identical preprocessing, SMOTE oversampling, and 5-fold Stratified K-Fold cross-validation:

| Metric                | Logistic Regression | Random Forest | HistGradientBoosting ✅ |
| --------------------- | ------------------: | ------------: | ----------------------: |
| **Accuracy**          |              92.45% |        98.96% |              **99.48%** |
| **F1 Score (fraud)**  |              0.7198 |        0.9595 |              **0.9795** |
| **ROC-AUC**           |              0.8773 |        0.9990 |              **0.9998** |
| **Avg Precision**     |              0.7184 |        0.9940 |              **0.9989** |
| **Recall (fraud)**    |                0.76 |          0.96 |                **0.98** |
| **Precision (fraud)** |                0.68 |          0.96 |                **0.98** |
| **CV ROC-AUC**        |       0.8756±0.0057 |  0.9996±0.0001|        **0.9998±0.0001**|

### Why Not Logistic Regression?

- **Linear decision boundary** cannot capture the complex, non-linear fraud patterns in transaction data (time-of-day × amount × distance interactions).
- Lowest recall (0.76) — misses ~24% of actual fraud, which is unacceptable for a fraud detection system.
- ROC-AUC of 0.8773 vs 0.9998 for HistGradientBoosting — a massive gap.
- Suitable as a quick baseline but not for production fraud scoring.
- Full results: run `python train_model_lr.py` → plots saved to `model_output_lr/`.

### Why Not Random Forest?

- Good improvement over Logistic Regression, but still falls behind gradient boosting.
- More prone to overfitting on small imbalanced datasets without careful tuning.
- Slower inference than HistGradientBoosting for equivalent accuracy levels.
- Recall of 0.96 still misses ~4% of fraud cases vs ~2% with HistGradientBoosting.
- Full results: run `python train_model_rf.py` → plots saved to `model_output_rf/`.

### Why HistGradientBoosting? (Selected Model ✅)

- **Native NaN handling** — no need to impute missing values, critical for real-time data that may arrive incomplete.
- **Built-in early stopping** — prevents overfitting automatically via validation set monitoring.
- **Histogram-based splitting** — significantly faster training and inference than traditional gradient boosting.
- **Best across all metrics** — 99.48% accuracy, 0.98 recall means only ~2% of fraud is missed.
- **L2 regularization** — reduces overfitting risk on imbalanced data.
- **scikit-learn native** — no extra dependencies like XGBoost or LightGBM.

## Training Pipeline

### Imbalanced Data Handling

- **SMOTE** (Synthetic Minority Oversampling Technique) with `sampling_strategy=0.5`
- Boosts fraud class from 12.77% → 33.33% in training set
- Applied **only** on training folds during cross-validation (no data leakage)

### Cross-Validation

- **5-fold Stratified K-Fold** — preserves class distribution in each fold
- Essential for imbalanced datasets to ensure every fold contains representative fraud samples
- Mean CV ROC-AUC: **0.9999 ± 0.0001**

### Hyperparameters

```python
HistGradientBoostingClassifier(
    max_iter=500,
    max_depth=8,
    learning_rate=0.05,
    l2_regularization=1.0,
    early_stopping=True,
    min_samples_leaf=15,
    max_bins=255,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=42
)
```

### Final Test Set Results

```
              precision    recall  f1-score   support

           0       1.00      1.00      1.00      2521
           1       0.98      0.98      0.98       368

    accuracy                           0.99      2889
   macro avg       0.99      0.99      0.99      2889
weighted avg       0.99      0.99      0.99      2889
```

## Model Output & Plots

Each training script generates 5 evaluation plots in its own output directory:

| Directory          | Model                | Key Metrics                          |
| ------------------ | -------------------- | ------------------------------------ |
| `model_output/`    | HistGradientBoosting | Acc=99.48%, F1=0.9795, AUC=0.9998   |
| `model_output_rf/` | Random Forest        | Acc=98.96%, F1=0.9595, AUC=0.9990   |
| `model_output_lr/` | Logistic Regression  | Acc=92.45%, F1=0.7198, AUC=0.8773   |

Each directory contains:

| Plot                   | File                         | Description                             |
| ---------------------- | ---------------------------- | --------------------------------------- |
| Confusion Matrix       | `confusion_matrix.png`       | True vs predicted labels heatmap        |
| ROC Curve              | `roc_curve.png`              | Receiver Operating Characteristic curve |
| Precision-Recall Curve | `precision_recall_curve.png` | Precision vs Recall trade-off           |
| Feature Importance     | `feature_importance.png`     | Top features by importance / coefficient|
| Score Distribution     | `score_distribution.png`     | Fraud probability distribution by class |

## Project Structure

```
realtime-payment-scoring/
├── .env                          # Environment configuration
├── .gitignore                    # Git ignore rules
├── requirements.txt              # Python dependencies
├── db_setup.sql                  # MySQL schema setup
├── fraud_data.csv                # Kaggle transaction dataset (14,446 rows)
├── train_model.py                # Model training with SMOTE + CV + 16 features
├── train_model_rf.py             # Random Forest variant (benchmarking)
├── train_model_lr.py             # Logistic Regression variant (benchmarking)
├── producer.py                   # Kafka producer (reads from CSV, 1 txn/sec)
├── consumer_scoring_to_mysql.py  # Kafka consumer + ML scoring + MySQL writer
├── model.joblib                  # Trained HistGradientBoosting model
├── model_features.joblib         # List of 16 feature names
├── producer.log                  # Producer runtime log
├── consumer.log                  # Consumer runtime log
├── model_output/                 # HistGradientBoosting plots
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── precision_recall_curve.png
│   ├── feature_importance.png
│   └── score_distribution.png
├── model_output_rf/              # Random Forest plots
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── precision_recall_curve.png
│   ├── feature_importance.png
│   └── score_distribution.png
└── model_output_lr/              # Logistic Regression plots
    ├── confusion_matrix.png
    ├── roc_curve.png
    ├── precision_recall_curve.png
    ├── feature_coefficients.png
    └── score_distribution.png
```

## Scripts Overview

### `train_model.py`

- Loads `fraud_data.csv`, cleans corrupted rows, engineers 16 features
- Applies SMOTE oversampling (`sampling_strategy=0.5`) on training data
- Runs 5-fold Stratified K-Fold cross-validation
- Trains final `HistGradientBoostingClassifier` with early stopping
- Generates 5 evaluation plots to `model_output/`
- Saves `model.joblib` and `model_features.joblib`

### `train_model_rf.py`

- Same 16-feature pipeline as `train_model.py` but uses **RandomForestClassifier**
- Uses `SimpleImputer(strategy="median")` since RF cannot handle NaN natively
- 300 trees, max_depth=15, class_weight="balanced_subsample"
- Generates 5 plots to `model_output_rf/` (does **not** overwrite `model.joblib`)

### `train_model_lr.py`

- Same 16-feature pipeline but uses **LogisticRegression** with StandardScaler
- L2 penalty, class_weight="balanced", max_iter=1000
- Includes feature coefficient analysis (which features push toward fraud)
- Generates 5 plots to `model_output_lr/` (does **not** overwrite `model.joblib`)

### `producer.py`

- Reads random transactions from `fraud_data.csv`
- Sends one transaction per second to Kafka topic `payment-transactions`
- Handles numpy type serialization for JSON encoding
- Logs to both console and `producer.log`

### `consumer_scoring_to_mysql.py`

- Consumes messages from Kafka topic `payment-transactions`
- Extracts all 16 features at inference time (same pipeline as training)
- Scores each transaction using the loaded model (`model.joblib`)
- Flags transactions as fraud if probability ≥ 0.70 (configurable `FRAUD_THRESHOLD`)
- Writes results to MySQL `transactions` table with `INSERT ON DUPLICATE KEY UPDATE`
- **At-least-once delivery**: manual Kafka offset commit after successful DB write
- Logs to both console and `consumer.log`

## Prerequisites

- **Python 3.11+**
- **Apache Kafka** (KRaft mode, no Zookeeper required)
- **MySQL 8.0+**

## Setup & Installation

### 1. Clone & Create Virtual Environment

```bash
git clone <repo-url>
cd realtime-payment-scoring
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
pip install pandas numpy matplotlib seaborn imbalanced-learn
```

### 3. Configure Environment

Copy `.env` and update values as needed:

```env
KAFKA_BOOTSTRAP=127.0.0.1:9092
KAFKA_TOPIC=payment-transactions
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=pass1234
MYSQL_DB=payments
MODEL_PATH=model.joblib
FRAUD_THRESHOLD=0.70
RETRY_SLEEP=3
```

### 4. Setup MySQL Database

```bash
mysql -u root -p < db_setup.sql
```

### 5. Start Kafka (KRaft Mode)

```bash
# Generate cluster ID (first time only)
kafka-storage.sh random-uuid

# Format storage
kafka-storage.sh format -t <cluster-id> -c config/kraft/server.properties

# Start broker
kafka-server-start.sh config/kraft/server.properties
```

### 6. Train the Model

```bash
python train_model.py
```

### 7. Run the Pipeline

```bash
# Terminal 1 - Start consumer (scoring + MySQL)
python consumer_scoring_to_mysql.py

# Terminal 2 - Start producer (transaction stream)
python producer.py
```

### 8. Verify Results

```sql
SELECT transaction_id, amt, is_fraud, fraud_probability, scored_at
FROM payments.transactions
ORDER BY scored_at DESC
LIMIT 10;
```

## Configuration

All configuration is via `.env` file:

| Variable          | Default                | Description                           |
| ----------------- | ---------------------- | ------------------------------------- |
| `KAFKA_BOOTSTRAP` | `127.0.0.1:9092`       | Kafka broker address                  |
| `KAFKA_TOPIC`     | `payment-transactions` | Kafka topic name                      |
| `MYSQL_HOST`      | `localhost`            | MySQL server host                     |
| `MYSQL_PORT`      | `3306`                 | MySQL server port                     |
| `MYSQL_USER`      | `root`                 | MySQL username                        |
| `MYSQL_PASSWORD`  | `pass1234`             | MySQL password                        |
| `MYSQL_DB`        | `payments`             | MySQL database name                   |
| `MODEL_PATH`      | `model.joblib`         | Path to trained model file            |
| `FRAUD_THRESHOLD` | `0.70`                 | Probability threshold for fraud flag  |
| `RETRY_SLEEP`     | `3`                    | Seconds to wait before retry on error |

## License

MIT
