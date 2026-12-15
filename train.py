from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "jahis_history.csv"
MODEL_PATH = BASE_DIR / "models" / "jahis_forecast_model.joblib"

# 1. Load data historis
df = pd.read_csv(DATA_PATH, parse_dates=["date"])

# 2. Feature engineering (sama persis dengan notebook & main.py)
df_feat = df.sort_values(["menu_name", "date"]).copy()
df_feat["day_of_week"] = df_feat["date"].dt.dayofweek
df_feat["is_weekend"] = (df_feat["day_of_week"] >= 5).astype(int)
df_feat["day_of_month"] = df_feat["date"].dt.day
df_feat["month"] = df_feat["date"].dt.month

df_feat["lag_1"] = df_feat.groupby("menu_name")["qty_sold"].shift(1)
df_feat["lag_7"] = df_feat.groupby("menu_name")["qty_sold"].shift(7)
df_feat["rolling_mean_7"] = (
    df_feat.groupby("menu_name")["qty_sold"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)
df_feat = df_feat.dropna().reset_index(drop=True)

df_encoded = pd.get_dummies(df_feat, columns=["menu_name", "category"], drop_first=False, dtype=int)

# 3. Time-based split (80% train, 20% test)
cutoff_date = df_encoded["date"].quantile(0.8)
train_df = df_encoded[df_encoded["date"] <= cutoff_date]
test_df = df_encoded[df_encoded["date"] > cutoff_date]

feature_cols = [c for c in df_encoded.columns if c not in ["date", "qty_sold"]]
X_train, y_train = train_df[feature_cols], train_df["qty_sold"]
X_test, y_test = test_df[feature_cols], test_df["qty_sold"]

# 4. Bandingkan Random Forest vs XGBoost
models = {
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
}

best_model_name, best_mae, best_model = None, float("inf"), None

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"{name:15s} -> MAE: {mae:.2f} | RMSE: {rmse:.2f}")

    if mae < best_mae:
        best_mae = mae
        best_model_name = name
        best_model = model

# 5. Simpan ulang model dengan versi scikit-learn lokal
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({
    "model_name": best_model_name,
    "model": best_model,
    "features": feature_cols
}, MODEL_PATH)

print(f"\nModel terbaik ({best_model_name}) berhasil diperbarui di: {MODEL_PATH}")