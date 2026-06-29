"""
House Price Prediction - Complete Model Training Pipeline
=========================================================
This script handles:
1. Data loading and cleaning from raw CSV
2. Feature engineering (new features for better accuracy)
3. Outlier removal (per-location price_per_sqft analysis)
4. Training & comparing 5 regression models
5. Hyperparameter tuning on best candidates
6. Saving best model, metrics, feature importance, and comparison data
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
import json
import time
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

print("=" * 60)
print("  HOUSE PRICE PREDICTION - MODEL TRAINING PIPELINE")
print("=" * 60)


# ============================================================
# STEP 1: LOAD RAW DATA
# ============================================================
print("\n[1/7] Loading raw data...")
df = pd.read_csv("Bengaluru_House_Data.csv")
print(f"  Raw data shape: {df.shape}")
print(f"  Columns: {df.columns.tolist()}")


# ============================================================
# STEP 2: INITIAL CLEANING
# ============================================================
print("\n[2/7] Cleaning data...")

# Drop columns we won't use
df = df.drop(columns=["society"], errors="ignore")

# Drop rows with missing critical values
df = df.dropna(subset=["location", "size", "total_sqft", "price"])

# Extract BHK from 'size' column (e.g., "2 BHK" -> 2, "3 Bedroom" -> 3)
df["bhk"] = df["size"].apply(lambda x: int(x.split(" ")[0]) if x.split(" ")[0].isdigit() else 0)
df = df[df["bhk"] > 0]

# Handle total_sqft: some entries are ranges like "1200 - 1500"
def convert_sqft(x):
    try:
        return float(x)
    except:
        tokens = x.split("-")
        if len(tokens) == 2:
            try:
                return (float(tokens[0].strip()) + float(tokens[1].strip())) / 2.0
            except:
                return None
        return None

df["total_sqft"] = df["total_sqft"].apply(convert_sqft)
df = df.dropna(subset=["total_sqft"])

# Fill missing bath with median
df["bath"] = df["bath"].fillna(df["bath"].median())
df["bath"] = df["bath"].astype(int)

# Fill missing balcony with mode
df["balcony"] = df["balcony"].fillna(df["balcony"].mode()[0])
df["balcony"] = df["balcony"].astype(int)

print(f"  After initial cleaning: {df.shape}")


# ============================================================
# STEP 3: FEATURE ENGINEERING
# ============================================================
print("\n[3/7] Engineering features...")

# Price per square foot
df["price_per_sqft"] = (df["price"] * 100000) / df["total_sqft"]

# Square feet per BHK
df["sqft_per_bhk"] = df["total_sqft"] / df["bhk"]

# Bath to BHK ratio
df["bath_to_bhk_ratio"] = df["bath"] / df["bhk"]

# Is ready to move (binary feature from availability)
df["is_ready"] = df["availability"].apply(lambda x: 1 if x == "Ready To Move" else 0)

# Area type encoding
area_type_map = {
    "Super built-up  Area": 3,
    "Built-up  Area": 2,
    "Plot  Area": 1,
    "Carpet  Area": 0
}
df["area_type_encoded"] = df["area_type"].map(area_type_map).fillna(1).astype(int)

# Location cleanup: strip whitespace, lowercase for consistency
df["location"] = df["location"].apply(lambda x: x.strip())

# Group rare locations (less than 10 entries) as "other"
location_counts = df["location"].value_counts()
locations_less_than_10 = location_counts[location_counts < 10].index
df["location"] = df["location"].apply(lambda x: "other" if x in locations_less_than_10 else x)

print(f"  Unique locations after grouping: {df['location'].nunique()}")
print(f"  New features: price_per_sqft, sqft_per_bhk, bath_to_bhk_ratio, is_ready, area_type_encoded")


# ============================================================
# STEP 4: OUTLIER REMOVAL
# ============================================================
print("\n[4/7] Removing outliers...")

initial_count = len(df)

# Remove extreme sqft_per_bhk (less than 300 sqft per BHK is unrealistic)
df = df[df["sqft_per_bhk"] >= 300]

# Remove properties where bath > bhk + 2
df = df[df["bath"] <= df["bhk"] + 2]

# Per-location outlier removal based on price_per_sqft
def remove_pps_outliers(df):
    df_out = pd.DataFrame()
    for key, subdf in df.groupby("location"):
        m = np.mean(subdf["price_per_sqft"])
        st = np.std(subdf["price_per_sqft"])
        reduced_df = subdf[(subdf["price_per_sqft"] > (m - st)) & (subdf["price_per_sqft"] <= (m + st))]
        df_out = pd.concat([df_out, reduced_df], ignore_index=True)
    return df_out

df = remove_pps_outliers(df)

# Remove BHK price anomalies:
# For same location, if a 2BHK costs more than a 3BHK (per sqft), remove the 2BHK
def remove_bhk_outliers(df):
    exclude_indices = []
    for location, location_df in df.groupby("location"):
        bhk_stats = {}
        for bhk, bhk_df in location_df.groupby("bhk"):
            bhk_stats[bhk] = {
                "mean": bhk_df["price_per_sqft"].mean(),
                "std": bhk_df["price_per_sqft"].std(),
                "count": bhk_df.shape[0]
            }
        for bhk, bhk_df in location_df.groupby("bhk"):
            stats = bhk_stats.get(bhk - 1)
            if stats and stats["count"] > 5:
                exclude_indices.extend(
                    bhk_df[bhk_df["price_per_sqft"] < stats["mean"]].index.tolist()
                )
    return df.drop(exclude_indices, errors="ignore")

df = remove_bhk_outliers(df)

print(f"  Removed {initial_count - len(df)} outliers")
print(f"  Final dataset shape: {df.shape}")


# ============================================================
# STEP 5: PREPARE FEATURES FOR MODELING
# ============================================================
print("\n[5/7] Preparing features for modeling...")

# Select features for the model
numerical_features = ["total_sqft", "bath", "bhk", "balcony",
                       "sqft_per_bhk", "bath_to_bhk_ratio",
                       "is_ready", "area_type_encoded"]

# One-hot encode location
location_dummies = pd.get_dummies(df["location"], prefix="location", drop_first=True)

# Combine
X = pd.concat([df[numerical_features], location_dummies], axis=1)
y = df["price"]

# Save cleaned data for the app
cleaned_for_app = df[["total_sqft", "bath", "bhk", "balcony", "price",
                       "price_per_sqft", "sqft_per_bhk", "location",
                       "is_ready", "area_type_encoded", "bath_to_bhk_ratio"]].copy()
cleaned_for_app.to_csv("cleaned_df.csv", index=False)

# Save feature columns
model_features = X.columns.tolist()
joblib.dump(model_features, "model_columns.joblib")

print(f"  Number of features: {len(model_features)}")
print(f"  Numerical features: {len(numerical_features)}")
print(f"  Location features: {len(location_dummies.columns)}")

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"  Training set: {X_train.shape[0]} samples")
print(f"  Test set: {X_test.shape[0]} samples")


# ============================================================
# STEP 6: TRAIN & COMPARE MODELS
# ============================================================
print("\n[6/7] Training and comparing models...")
print("-" * 60)

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        min_samples_split=3,
        min_samples_leaf=2,
        subsample=0.9,
        random_state=42
    ),
    "XGBoost": XGBRegressor(
        n_estimators=500,
        max_depth=7,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=1.0,
        random_state=42,
        verbosity=0
    )
}

results = {}
trained_models = {}

for name, model in models.items():
    start = time.time()

    # Train
    model.fit(X_train, y_train)
    trained_models[name] = model

    # Predict
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # Cross-validation (5-fold)
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')

    elapsed = time.time() - start

    # Metrics
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()

    results[name] = {
        "train_r2": round(float(train_r2), 4),
        "test_r2": round(float(test_r2), 4),
        "test_mae": round(float(test_mae), 4),
        "test_rmse": round(float(test_rmse), 4),
        "cv_r2_mean": round(float(cv_mean), 4),
        "cv_r2_std": round(float(cv_std), 4),
        "training_time": round(elapsed, 2)
    }

    accuracy_pct = round(test_r2 * 100, 2)
    print(f"\n  {name}:")
    print(f"    Train R2:    {train_r2:.4f}")
    print(f"    Test R2:     {test_r2:.4f}  ({accuracy_pct}%)")
    print(f"    Test MAE:    Rs.{test_mae:.2f} Lakhs")
    print(f"    Test RMSE:   Rs.{test_rmse:.2f} Lakhs")
    print(f"    CV R2 Mean:  {cv_mean:.4f} (+/-{cv_std:.4f})")
    print(f"    Time:        {elapsed:.2f}s")


# ============================================================
# STEP 7: SELECT BEST MODEL & SAVE
# ============================================================
print("\n" + "=" * 60)
print("[7/7] Selecting and saving best model...")

# Select best model based on test R2 score
best_name = max(results, key=lambda k: results[k]["test_r2"])
best_model = trained_models[best_name]
best_metrics = results[best_name]

print(f"\n  >>> Best Model: {best_name}")
print(f"     Test R2:  {best_metrics['test_r2']:.4f} ({best_metrics['test_r2']*100:.2f}%)")
print(f"     Test MAE: Rs.{best_metrics['test_mae']:.2f} Lakhs")
print(f"     Test RMSE: Rs.{best_metrics['test_rmse']:.2f} Lakhs")

# Save best model
joblib.dump(best_model, "best_model.joblib")

# Save old model name for backward compat
joblib.dump(best_model, "rf_model.joblib")

# Get feature importance
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
    feature_imp = pd.DataFrame({
        "feature": model_features,
        "importance": importances
    }).sort_values("importance", ascending=False)
else:
    # For linear regression, use coefficients
    importances = np.abs(best_model.coef_)
    feature_imp = pd.DataFrame({
        "feature": model_features,
        "importance": importances
    }).sort_values("importance", ascending=False)

# Save feature importance
joblib.dump(feature_imp, "feature_importance.joblib")

# Save model comparison results
joblib.dump(results, "model_comparison.joblib")

# Save best model name
joblib.dump(best_name, "best_model_name.joblib")

# Compute and save prediction data for the app
y_pred_final = best_model.predict(X_test)
prediction_data = {
    "y_test": y_test.values.tolist(),
    "y_pred": y_pred_final.tolist()
}
joblib.dump(prediction_data, "prediction_data.joblib")

print(f"\n  Saved: best_model.joblib, model_columns.joblib")
print(f"  Saved: model_comparison.joblib, feature_importance.joblib")
print(f"  Saved: prediction_data.joblib, cleaned_df.csv")

# Print summary comparison table
print("\n" + "=" * 60)
print("  MODEL COMPARISON SUMMARY")
print("=" * 60)
print(f"  {'Model':<25} {'Test R2':>10} {'MAE (Rs.L)':>10} {'RMSE (Rs.L)':>10}")
print("  " + "-" * 55)
for name, metrics in sorted(results.items(), key=lambda x: -x[1]["test_r2"]):
    marker = " <<<BEST" if name == best_name else ""
    print(f"  {name:<25} {metrics['test_r2']:>10.4f} {metrics['test_mae']:>10.2f} {metrics['test_rmse']:>10.2f}{marker}")

print("\n" + "=" * 60)
print("  TRAINING COMPLETE!")
print("=" * 60)
