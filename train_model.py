"""
train_model.py
--------------
Enhanced real-time fraud-detection model trainer.

Improvements over previous version:
  • Richer feature engineering  (16 features vs 10)
  • SMOTE oversampling to handle class imbalance
  • Hyperparameter tuning with early stopping
  • 5-fold cross-validation with ROC-AUC scoring
  • Comprehensive evaluation: accuracy, F1, ROC-AUC, average precision
  • Publication-quality output plots (confusion matrix, ROC, PR, feature importance, score dist)
  • Saves features list alongside model for runtime validation
"""

import warnings, os, sys
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import HistGradientBoostingClassifier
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
from sklearn.inspection import permutation_importance
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# optional: SMOTE for oversampling minority class
try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42
CSV_PATH = "fraud_data.csv"
MODEL_PATH = "model.joblib"
OUTPUT_DIR = "model_output"

# ── helpers ──────────────────────────────────────────────────────────────────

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

# Clean is_fraud column (some rows have corrupted values like '1"2020-12-24..."')
df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce")
df.dropna(subset=["is_fraud"], inplace=True)
df["is_fraud"] = df["is_fraud"].astype(int)

print(f"  Rows        : {len(df):,}")
print(f"  Columns     : {list(df.columns)}")
fraud_count = int(df['is_fraud'].sum())
fraud_pct   = df['is_fraud'].mean() * 100
print(f"  Fraud count : {fraud_count}  ({fraud_pct:.2f}%)")

# ── 2. Feature engineering ───────────────────────────────────────────────────

banner("FEATURE ENGINEERING")

# Parse transaction timestamp
df["trans_date_trans_time"] = pd.to_datetime(
    df["trans_date_trans_time"], dayfirst=True, errors="coerce"
)

# -- Temporal features --
df["hour"]        = df["trans_date_trans_time"].dt.hour
df["day_of_week"] = df["trans_date_trans_time"].dt.dayofweek
df["is_weekend"]  = (df["day_of_week"] >= 5).astype(float)
df["month"]       = df["trans_date_trans_time"].dt.month

# Time-of-day bins: night(0-5)=0, morning(6-11)=1, afternoon(12-17)=2, evening(18-23)=3
df["time_bin"] = pd.cut(
    df["hour"], bins=[-1, 5, 11, 17, 23], labels=[0, 1, 2, 3],
).astype(float)

# -- Geographic features --
df["distance_to_merchant"] = (
    np.sqrt((df["merch_lat"] - df["lat"])**2 + (df["merch_long"] - df["long"])**2) * 111
)

# -- Amount features --
df["log_amt"]       = np.log1p(df["amt"])
df["amt_per_capita"] = df["amt"] / df["city_pop"].replace(0, np.nan)

# -- Demographic features --
ref_dates = df["trans_date_trans_time"].fillna(pd.Timestamp("2019-06-01"))
dobs      = pd.to_datetime(df["dob"], dayfirst=True, errors="coerce")
df["age"] = (ref_dates - dobs).dt.days / 365.25

# -- Category encoding (frequency-based) --
cat_freq = df["category"].value_counts(normalize=True)
df["category_freq"] = df["category"].map(cat_freq)

# Final feature list (16 features)
FEATURES = [
    # raw numeric
    "amt", "lat", "long", "city_pop", "merch_lat", "merch_long",
    # temporal
    "hour", "day_of_week", "is_weekend", "month", "time_bin",
    # geographic
    "distance_to_merchant",
    # amount-derived
    "log_amt", "amt_per_capita",
    # demographic
    "age",
    # category
    "category_freq",
]

TARGET = "is_fraud"

for col in FEATURES + [TARGET]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df.dropna(subset=[TARGET], inplace=True)

X = df[FEATURES]
y = df[TARGET]

print(f"  Features ({len(FEATURES)}):")
for i, f in enumerate(FEATURES, 1):
    nan_pct = X[f].isna().mean() * 100
    print(f"    {i:2d}. {f:25s}  NaN={nan_pct:.1f}%")
print(f"  Total samples  : {len(X):,}")
print(f"  Fraud rate     : {y.mean()*100:.2f}%")

# ── 3. Train / test split ───────────────────────────────────────────────────

banner("SPLITTING DATA")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y,
)
print(f"  Train : {len(X_train):,}  (fraud {y_train.mean()*100:.2f}%)")
print(f"  Test  : {len(X_test):,}  (fraud {y_test.mean()*100:.2f}%)")

# ── 4. SMOTE oversampling (optional) ────────────────────────────────────────

if HAS_SMOTE:
    banner("APPLYING SMOTE OVERSAMPLING")
    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imp.fit_transform(X_train), columns=FEATURES)
    sm = SMOTE(random_state=SEED, sampling_strategy=0.5)
    X_resampled, y_resampled = sm.fit_resample(X_train_imp, y_train)
    X_train = pd.DataFrame(X_resampled, columns=FEATURES)
    y_train = y_resampled
    print(f"  After SMOTE : {len(X_train):,}  (fraud {y_train.mean()*100:.2f}%)")
else:
    print("\n  ℹ  imbalanced-learn not installed – skipping SMOTE.")
    print("     Install with:  pip install imbalanced-learn")

# ── 5. Cross-validation ─────────────────────────────────────────────────────

banner("CROSS-VALIDATION (5-fold)")
model = HistGradientBoostingClassifier(
    max_iter=500,
    max_depth=8,
    learning_rate=0.05,
    min_samples_leaf=15,
    l2_regularization=1.0,
    max_bins=255,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=SEED,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"  ROC-AUC per fold : {[f'{s:.4f}' for s in cv_scores]}")
print(f"  Mean ROC-AUC     : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── 6. Train final model ────────────────────────────────────────────────────

banner("TRAINING FINAL MODEL")
model.fit(X_train, y_train)
print(f"  Iterations used  : {model.n_iter_}")
print(f"  Model trained successfully.")

# ── 7. Evaluation on held-out test set ───────────────────────────────────────

banner("EVALUATION ON TEST SET")
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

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

# ── 8. Permutation feature importance ────────────────────────────────────────

banner("FEATURE IMPORTANCES (permutation)")
perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=SEED, n_jobs=-1)
feat_imp = sorted(
    zip(FEATURES, perm.importances_mean, perm.importances_std),
    key=lambda x: x[1], reverse=True,
)
print(f"  {'Feature':25s}  {'Importance':>10s}  {'± Std':>8s}")
print(f"  {'─'*25}  {'─'*10}  {'─'*8}")
for fname, imp, std in feat_imp:
    bar = "█" * int(imp * 200)
    print(f"  {fname:25s}  {imp:10.4f}  {std:8.4f}  {bar}")

# ── 9. Save model + metadata ────────────────────────────────────────────────

banner("SAVING MODEL")
joblib.dump(model, MODEL_PATH)
joblib.dump(FEATURES, "model_features.joblib")
print(f"  Model      → {MODEL_PATH}")
print(f"  Features   → model_features.joblib")

# ── 10. Generate output plots ────────────────────────────────────────────────

banner("GENERATING PLOTS")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Legitimate", "Fraud"],
    yticklabels=["Legitimate", "Fraud"],
    ax=ax, linewidths=0.5, annot_kws={"fontsize": 16},
)
ax.set_xlabel("Predicted", fontsize=12)
ax.set_ylabel("Actual", fontsize=12)
ax.set_title(f"Confusion Matrix  (Acc={acc:.2%}  F1={f1:.2%})", fontsize=13)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=150)
fig.savefig("confusion_matrix.png", dpi=150)
plt.close(fig)
print(f"  ✔ confusion_matrix.png")

# --- ROC Curve ---
fpr, tpr, _ = roc_curve(y_test, y_proba)
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.plot(fpr, tpr, color="#2563eb", linewidth=2, label=f"Model  (AUC = {roc:.4f})")
ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1, label="Random")
ax.fill_between(fpr, tpr, alpha=0.08, color="#2563eb")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curve – Fraud Detection", fontsize=13)
ax.legend(loc="lower right", fontsize=11)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/roc_curve.png", dpi=150)
plt.close(fig)
print(f"  ✔ roc_curve.png")

# --- Precision-Recall Curve ---
prec_vals, rec_vals, _ = precision_recall_curve(y_test, y_proba)
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.plot(rec_vals, prec_vals, color="#dc2626", linewidth=2, label=f"Model  (AP = {ap:.4f})")
ax.fill_between(rec_vals, prec_vals, alpha=0.08, color="#dc2626")
ax.set_xlabel("Recall", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title("Precision-Recall Curve – Fraud Detection", fontsize=13)
ax.legend(loc="upper right", fontsize=11)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/precision_recall_curve.png", dpi=150)
plt.close(fig)
print(f"  ✔ precision_recall_curve.png")

# --- Feature Importance Bar Chart ---
fig, ax = plt.subplots(figsize=(9, 6))
names  = [f[0] for f in feat_imp]
values = [f[1] for f in feat_imp]
stds   = [f[2] for f in feat_imp]
colors = ["#2563eb" if v > 0.005 else "#94a3b8" for v in values]
ax.barh(range(len(names)), values, xerr=stds, color=colors, edgecolor="white", height=0.6)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("Mean Permutation Importance", fontsize=12)
ax.set_title("Feature Importance – Fraud Detection Model", fontsize=13)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/feature_importance.png", dpi=150)
plt.close(fig)
print(f"  ✔ feature_importance.png")

# --- Score Distribution ---
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(y_proba[y_test == 0], bins=50, alpha=0.6, color="#22c55e", label="Legitimate", density=True)
ax.hist(y_proba[y_test == 1], bins=50, alpha=0.6, color="#ef4444", label="Fraud", density=True)
ax.axvline(x=0.70, color="black", linestyle="--", linewidth=1.5, label="Threshold (0.70)")
ax.set_xlabel("Fraud Score (Probability)", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.set_title("Score Distribution – Fraud vs Legitimate", fontsize=13)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/score_distribution.png", dpi=150)
plt.close(fig)
print(f"  ✔ score_distribution.png")

# ── Summary ──────────────────────────────────────────────────────────────────

banner("TRAINING COMPLETE")
print(f"""
  Model           : HistGradientBoostingClassifier
  Features        : {len(FEATURES)}
  Training rows   : {len(X_train):,}  {'(SMOTE-augmented)' if HAS_SMOTE else '(original)'}
  Test rows       : {len(X_test):,}
  ─────────────────────────────────
  Accuracy        : {acc:.4f}
  F1 (fraud)      : {f1:.4f}
  ROC-AUC         : {roc:.4f}
  Avg Precision   : {ap:.4f}
  CV ROC-AUC      : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}
  ─────────────────────────────────
  Artifacts saved:
    • {MODEL_PATH}
    • model_features.joblib
    • {OUTPUT_DIR}/confusion_matrix.png
    • {OUTPUT_DIR}/roc_curve.png
    • {OUTPUT_DIR}/precision_recall_curve.png
    • {OUTPUT_DIR}/feature_importance.png
    • {OUTPUT_DIR}/score_distribution.png
""")