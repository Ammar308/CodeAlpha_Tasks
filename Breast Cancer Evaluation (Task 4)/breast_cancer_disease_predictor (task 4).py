import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# ─────────────────────────────────────────────
# Step 1: Load the built-in Breast Cancer dataset
# ─────────────────────────────────────────────
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['diagnosis'] = data.target  # 1 = malignant, 0 = benign

print("=== Breast Cancer Dataset ===")
print(f"Samples: {df.shape[0]}, Features: {df.shape[1] - 1}")
print("Class distribution:")
print(df['diagnosis'].map({1: 'Malignant', 0: 'Benign'}).value_counts())
print()

# ─────────────────────────────────────────────
# Step 2: Define features and target
# ─────────────────────────────────────────────
TARGET_COL = 'diagnosis'
features = [col for col in df.columns if col != TARGET_COL]

X = df[features]
y = df[TARGET_COL]

# ─────────────────────────────────────────────
# Step 3: Train/test split
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ─────────────────────────────────────────────
# Step 4: Scale features (required for SVM & LR)
# ─────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
X_scaled       = scaler.transform(X)  # for full-dataset predictions

# ─────────────────────────────────────────────
# Step 5: Define all four classifiers
# ─────────────────────────────────────────────
models = {
    "SVM": SVC(kernel='rbf', probability=True, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=10000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, random_state=42,
                              eval_metric='logloss', verbosity=0),
}

# Models that need scaled input
SCALED_MODELS = {"SVM", "Logistic Regression"}

# ─────────────────────────────────────────────
# Step 6: Train & evaluate all models
# ─────────────────────────────────────────────
print("=== Model Evaluation ===")
print(f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>9}")
print("-" * 72)

results = {}

for name, model in models.items():
    use_scaled = name in SCALED_MODELS
    Xtr = X_train_scaled if use_scaled else X_train
    Xte = X_test_scaled  if use_scaled else X_test

    model.fit(Xtr, y_train)

    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob)

    results[name] = {"model": model, "scaled": use_scaled, "roc_auc": auc}

    print(f"{name:<22} {acc:>9.4f} {prec:>10.4f} {rec:>8.4f} {f1:>8.4f} {auc:>9.4f}")

# ─────────────────────────────────────────────
# Step 7: Pick best model by ROC-AUC
# ─────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["roc_auc"])
best      = results[best_name]
print(f"\nBest model: {best_name} (ROC-AUC = {best['roc_auc']:.4f})")

# ─────────────────────────────────────────────
# Step 8: Feature importances (Random Forest)
# ─────────────────────────────────────────────
rf_model = results["Random Forest"]["model"]
importance_df = pd.DataFrame({
    'feature':    features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False).head(10)

print("\n--- Top 10 Feature Importances (Random Forest) ---")
print(importance_df.to_string(index=False))

# ─────────────────────────────────────────────
# Step 9: Add prediction probabilities using best model
# ─────────────────────────────────────────────
Xfull = X_scaled if best["scaled"] else X
best_model = best["model"]

df['malignant_probability_%']  = best_model.predict_proba(Xfull)[:, 1] * 100
df['benign_probability_%']     = best_model.predict_proba(Xfull)[:, 0] * 100
df['predicted_diagnosis']      = best_model.predict(Xfull)
df['predicted_diagnosis_label'] = df['predicted_diagnosis'].map({1: 'Malignant', 0: 'Benign'})

# ─────────────────────────────────────────────
# Step 10: Save output CSV
# ─────────────────────────────────────────────
df.to_csv("breast_cancer_with_probabilities.csv", index=False)
print("\nSaved 'breast_cancer_with_probabilities.csv' with disease prediction probabilities.")