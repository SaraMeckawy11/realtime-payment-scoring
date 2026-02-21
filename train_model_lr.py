"""
train_model_lr.py
-----------------
Logistic Regression variant of the fraud detection model trainer.
Same pipeline as train_model.py (16 features, SMOTE, StratifiedKFold CV)
but uses LogisticRegression instead of HistGradientBoosting.
"""

import warnings, os, sys
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    f1_score,
    accuracy_score,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42
CSV_PATH = "fraud_data.csv"
OUTPUT_DIR = "model_output_lr"

def banner(text: str) -> None:
    width = 60
    print(f"\n{'═' * width}")
    print(f"  {text}")
    print(f"{'═' * width}")

# ── 1. Load data ─────────────────────────────────────────────────────────────

banner("LOADING DATA")
if not os.path.exists(CSV_PATH):
    print(f"ERROR: '{CSV_PATH}' not found.")
    sys.exit(1)

df = pd.read_csv(CSV_PATH)
df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce")
df.dropna(subset=["is_fraud"], inplace=True)
df["is_fraud"] = df["is_fraud"].astype(int)

print(f"  Rows        : {len(df):,}")
fraud_count = int(df['is_fraud'].sum())
fraud_pct   = df['is_fraud'].mean() * 100
print(f"  Fraud count : {fraud_count}  ({fraud_pct:.2f}%)")

# ── 2. Feature engineering ───────────────────────────────────────────────────

banner("FEATURE ENGINEERING (16 features)")

df["trans_date_trans_time"] = pd.to_datetime(
    df["trans_date_trans_time"], dayfirst=True, errors="coerce"
)

df["hour"]        = df["trans_date_trans_time"].dt.hour
df["day_of_week"] = df["trans_date_trans_time"].dt.dayofweek
df["is_weekend"]  = (df["day_of_week"] >= 5).astype(float)
df["month"]       = df["trans_date_trans_time"].dt.month
df["time_bin"] = pd.cut(
    df["hour"], bins=[-1, 5, 11, 17, 23], labels=[0, 1, 2, 3],
).astype(float)

df["distance_to_merchant"] = (
    np.sqrt((df["merch_lat"] - df["lat"])**2 + (df["merch_long"] - df["long"])**2) * 111
)

df["log_amt"]        = np.log1p(df["amt"])
df["amt_per_capita"] = df["amt"] / df["city_pop"].replace(0, np.nan)

ref_dates = df["trans_date_trans_time"].fillna(pd.Timestamp("2019-06-01"))
dobs      = pd.to_datetime(df["dob"], dayfirst=True, errors="coerce")
df["age"] = (ref_dates - dobs).dt.days / 365.25

cat_freq = df["category"].value_counts(normalize=True)
df["category_freq"] = df["category"].map(cat_freq)

FEATURES = [
    "amt", "lat", "long", "city_pop", "merch_lat", "merch_long",
    "hour", "day_of_week", "is_weekend", "month", "time_bin",
    "distance_to_merchant",
    "log_amt", "amt_per_capita",
    "age",
    "category_freq",
]
TARGET = "is_fraud"

for col in FEATURES + [TARGET]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df.dropna(subset=[TARGET], inplace=True)

X = df[FEATURES]
y = df[TARGET]

print(f"  Features: {len(FEATURES)}")
print(f"  Total samples: {len(X):,}")
print(f"  Fraud rate: {y.mean()*100:.2f}%")

# ── 3. Train/test split ─────────────────────────────────────────────────────

banner("SPLITTING DATA")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y,
)
print(f"  Train : {len(X_train):,}  (fraud {y_train.mean()*100:.2f}%)")
print(f"  Test  : {len(X_test):,}  (fraud {y_test.mean()*100:.2f}%)")

# ── 4. Impute NaN + Scale (LR needs scaling) ────────────────────────────────

banner("IMPUTING & SCALING")
imp = SimpleImputer(strategy="median")
X_train_imp = pd.DataFrame(imp.fit_transform(X_train), columns=FEATURES)
X_test_imp  = pd.DataFrame(imp.transform(X_test), columns=FEATURES)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_imp), columns=FEATURES)
X_test_scaled  = pd.DataFrame(scaler.transform(X_test_imp), columns=FEATURES)
print(f"  Imputed NaN with median, StandardScaler applied.")

# ── 5. SMOTE oversampling ───────────────────────────────────────────────────

if HAS_SMOTE:
    banner("APPLYING SMOTE OVERSAMPLING")
    sm = SMOTE(random_state=SEED, sampling_strategy=0.5)
    X_resampled, y_resampled = sm.fit_resample(X_train_scaled, y_train)
    X_train_scaled = pd.DataFrame(X_resampled, columns=FEATURES)
    y_train = y_resampled
    print(f"  After SMOTE : {len(X_train_scaled):,}  (fraud {y_train.mean()*100:.2f}%)")

# ── 6. Cross-validation ─────────────────────────────────────────────────────

banner("CROSS-VALIDATION (5-fold) — LogisticRegression")
model = LogisticRegression(
    C=1.0,
    penalty="l2",
    solver="lbfgs",
    max_iter=1000,
    class_weight="balanced",
    random_state=SEED,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"  ROC-AUC per fold : {[f'{s:.4f}' for s in cv_scores]}")
print(f"  Mean ROC-AUC     : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── 7. Train final model ────────────────────────────────────────────────────

banner("TRAINING FINAL MODEL")
model.fit(X_train_scaled, y_train)
print(f"  Converged in {model.n_iter_[0]} iterations")
print(f"  Model trained successfully.")

# ── 8. Evaluation on test set ───────────────────────────────────────────────

banner("EVALUATION ON TEST SET")
y_pred  = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

acc = accuracy_score(y_test, y_pred)
f1  = f1_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_proba)
ap  = average_precision_score(y_test, y_proba)

print(f"\n  Accuracy           : {acc:.4f}")
print(f"  F1-Score (fraud)   : {f1:.4f}")
print(f"  ROC-AUC            : {roc:.4f}")
print(f"  Avg Precision (PR) : {ap:.4f}")

print(f"\n{'─' * 55}")
print("  CLASSIFICATION REPORT")
print(f"{'─' * 55}")
print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"], digits=4))

# ── 9. Feature coefficients (LR-specific) ───────────────────────────────────

banner("FEATURE COEFFICIENTS")
coefs = model.coef_[0]
sorted_idx = np.argsort(np.abs(coefs))[::-1]
print(f"  {'Feature':25s}  {'Coefficient':>12s}  {'|Coef|':>8s}")
print(f"  {'─'*25}  {'─'*12}  {'─'*8}")
for idx in sorted_idx:
    c = coefs[idx]
    sign = "+" if c > 0 else "-"
    bar = "█" * int(abs(c) * 5)
    print(f"  {FEATURES[idx]:25s}  {c:12.4f}  {abs(c):8.4f}  {sign} {bar}")

# ── 10. Plots ────────────────────────────────────────────────────────────────

banner("GENERATING PLOTS")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
            xticklabels=["Legitimate", "Fraud"],
            yticklabels=["Legitimate", "Fraud"],
            ax=ax, linewidths=0.5, annot_kws={"fontsize": 16})
ax.set_xlabel("Predicted", fontsize=12)
ax.set_ylabel("Actual", fontsize=12)
ax.set_title(f"Logistic Regression — Confusion Matrix  (Acc={acc:.2%}  F1={f1:.2%})", fontsize=11)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=150)
plt.close(fig)
print(f"  ✔ confusion_matrix.png")

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.plot(fpr, tpr, color="#ea580c", linewidth=2, label=f"Logistic Regression  (AUC = {roc:.4f})")
ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1, label="Random")
ax.fill_between(fpr, tpr, alpha=0.08, color="#ea580c")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curve — Logistic Regression", fontsize=13)
ax.legend(loc="lower right", fontsize=11)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/roc_curve.png", dpi=150)
plt.close(fig)
print(f"  ✔ roc_curve.png")

# Precision-Recall Curve
prec_vals, rec_vals, _ = precision_recall_curve(y_test, y_proba)
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.plot(rec_vals, prec_vals, color="#dc2626", linewidth=2, label=f"Logistic Regression  (AP = {ap:.4f})")
ax.fill_between(rec_vals, prec_vals, alpha=0.08, color="#dc2626")
ax.set_xlabel("Recall", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title("Precision-Recall Curve — Logistic Regression", fontsize=13)
ax.legend(loc="upper right", fontsize=11)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/precision_recall_curve.png", dpi=150)
plt.close(fig)
print(f"  ✔ precision_recall_curve.png")

# Feature Coefficients Bar Chart
fig, ax = plt.subplots(figsize=(9, 6))
sorted_features = [FEATURES[i] for i in sorted_idx]
sorted_coefs    = coefs[sorted_idx]
colors = ["#ea580c" if c > 0 else "#2563eb" for c in sorted_coefs]
ax.barh(range(len(sorted_features)), sorted_coefs, color=colors, edgecolor="white", height=0.6)
ax.set_yticks(range(len(sorted_features)))
ax.set_yticklabels(sorted_features, fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("Coefficient Value", fontsize=12)
ax.set_title("Feature Coefficients — Logistic Regression (orange=+, blue=−)", fontsize=12)
ax.axvline(x=0, color="black", linewidth=0.5)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/feature_coefficients.png", dpi=150)
plt.close(fig)
print(f"  ✔ feature_coefficients.png")

# Score Distribution
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(y_proba[y_test == 0], bins=50, alpha=0.6, color="#22c55e", label="Legitimate", density=True)
ax.hist(y_proba[y_test == 1], bins=50, alpha=0.6, color="#ef4444", label="Fraud", density=True)
ax.axvline(x=0.50, color="black", linestyle="--", linewidth=1.5, label="Threshold (0.50)")
ax.set_xlabel("Fraud Score (Probability)", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.set_title("Score Distribution — Logistic Regression", fontsize=13)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/score_distribution.png", dpi=150)
plt.close(fig)
print(f"  ✔ score_distribution.png")

# ── Summary ──────────────────────────────────────────────────────────────────

banner("TRAINING COMPLETE — LOGISTIC REGRESSION")
print(f"""
  Model           : LogisticRegression (L2, balanced)
  Features        : {len(FEATURES)}
  Training rows   : {len(X_train_scaled):,}  {'(SMOTE-augmented)' if HAS_SMOTE else '(original)'}
  Test rows       : {len(X_test):,}
  ─────────────────────────────────
  Accuracy        : {acc:.4f}
  F1 (fraud)      : {f1:.4f}
  ROC-AUC         : {roc:.4f}
  Avg Precision   : {ap:.4f}
  CV ROC-AUC      : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}
  ─────────────────────────────────
  Plots saved to: {OUTPUT_DIR}/
""")
