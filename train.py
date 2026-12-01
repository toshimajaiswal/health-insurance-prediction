from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

from preprocess import preprocess_dataframe

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "insurance.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "health_insurance_model.pkl"

# -----------------------------
# 1. Load and clean dataset
# -----------------------------
df = pd.read_csv(DATA_PATH)
n_dupes = df.duplicated().sum()
df = df.drop_duplicates().reset_index(drop=True)
print(f"Loaded {len(df)} rows (dropped {n_dupes} duplicate)")

# -----------------------------
# 2. Separate target and preprocess features
# -----------------------------
y = df["charges"]
X = preprocess_dataframe(df.drop("charges", axis=1))

# -----------------------------
# 3. Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

# -----------------------------
# 4. Compare models with 5-fold cross-validation on the TRAINING set only,
#    so the test set stays untouched for the final, honest evaluation.
# -----------------------------
candidates = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=150, min_samples_leaf=3, random_state=42, n_jobs=-1
    ),
}

cv_scores = {}
for name, model in candidates.items():
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
    cv_scores[name] = scores.mean()
    print(f"{name}: CV R2 = {scores.mean():.4f} (+/- {scores.std():.4f})")

best_name = max(cv_scores, key=cv_scores.get)
best_model = candidates[best_name].fit(X_train, y_train)

# -----------------------------
# 5. Final evaluation on the held-out test set
# -----------------------------
pred = best_model.predict(X_test)
print(f"\nBest model: {best_name}")
print("Test R2:  ", round(r2_score(y_test, pred), 4))
print("Test RMSE:", round(np.sqrt(mean_squared_error(y_test, pred)), 2))
print("Test MAE: ", round(mean_absolute_error(y_test, pred), 2))

# -----------------------------
# 6. Save the model (create the folder if it doesn't exist)
# -----------------------------
MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(best_model, MODEL_PATH)
print(f"\nSaved {best_name} to {MODEL_PATH}")