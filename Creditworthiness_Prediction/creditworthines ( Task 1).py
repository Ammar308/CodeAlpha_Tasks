import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Step 1: Load the dataset
df = pd.read_csv("credit_data.csv")

# Step 2: Drop non-predictive columns
# 'customer_id' and 'name' are identifiers — they don't help the model
df = df.drop(columns=['customer_id', 'name'])

# Step 3: Encode categorical columns
# 'gender' is the only categorical column (Male/Female)
le = LabelEncoder()
df['gender'] = le.fit_transform(df['gender'])  # Female=0, Male=1

# Step 4: Define features and target
# Target column is 'loan_default' (1 = defaulted, 0 = good)
TARGET_COL = 'loan_default'
features = [col for col in df.columns if col != TARGET_COL]

X = df[features]
y = df[TARGET_COL]

print("Features used:", features)
print("Target column:", TARGET_COL)
print("Class distribution:\n", y.value_counts())

# Step 5: Split data into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Train Random Forest classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Step 7: Evaluate model
y_pred = rf_model.predict(X_test)
y_prob = rf_model.predict_proba(X_test)[:, 1]

print("\n--- Model Evaluation ---")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score :", f1_score(y_test, y_pred, zero_division=0))

# ROC-AUC requires both classes present in test set
if len(y_test.unique()) > 1:
    print("ROC-AUC  :", roc_auc_score(y_test, y_prob))
else:
    print("ROC-AUC  : N/A (only one class in test set — use a larger dataset)")

# Step 8: Feature importance
importance_df = pd.DataFrame({
    'feature': features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)
print("\n--- Feature Importances ---")
print(importance_df.to_string(index=False))

# Step 9: Add creditworthiness probability to full dataset
# Here, creditworthiness = probability of NOT defaulting (class 0)
df['default_probability_%'] = rf_model.predict_proba(X)[:, 1] * 100
df['creditworthiness_%'] = rf_model.predict_proba(X)[:, 0] * 100

# Step 10: Save output
df.to_csv("credit_data_with_probabilities.csv", index=False)
print("\nSaved 'credit_data_with_probabilities.csv' with creditworthiness probabilities.")