from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from datetime import timedelta
import pandas as pd
import joblib

app = FastAPI(
    title="Jahis Coffee Demand Forecasting API",
    description="REST API untuk prediksi penjualan harian & ranking performa menu Jahis Coffee.",
    version="1.0.0"
)

# Aktifkan CORS agar frontend React bisa mengakses API tanpa terblokir browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Ganti dengan URL frontend saat sudah production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Path otomatis mengarah ke folder root proyek (jahis-coffee-forecasting/)
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "jahis_forecast_model.joblib"
DATA_PATH = BASE_DIR / "data" / "jahis_history.csv"

# Load model saat server pertama kali dijalankan
if not MODEL_PATH.exists():
    raise RuntimeError(f"File model tidak ditemukan di: {MODEL_PATH}")

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
feature_cols = artifact["features"]
model_name = artifact.get("model_name", type(model).__name__)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model_name,
        "data_available": DATA_PATH.exists()
    }


@app.get("/forecast")
def forecast_sales(
    days: int = Query(default=7, ge=1, le=30, description="Jumlah hari prediksi ke depan (1-30 hari)")
):
    if not DATA_PATH.exists():
        raise HTTPException(status_code=500, detail="File data historis tidak ditemukan.")

    history = pd.read_csv(DATA_PATH, parse_dates=["date"])
    if history.empty:
        raise HTTPException(status_code=400, detail="Data historis kosong.")

    last_date = history["date"].max()
    menus = history[["menu_name", "category"]].drop_duplicates().to_dict("records")

    predictions = []

    # Recursive forecasting hari demi hari
    for step in range(1, days + 1):
        target_date = last_date + timedelta(days=step)
        for item in menus:
            m_name = item["menu_name"]
            m_cat = item["category"]
            m_hist = history[history["menu_name"] == m_name].sort_values("date")

            if len(m_hist) < 7:
                raise HTTPException(
                    status_code=400,
                    detail=f"Data historis menu '{m_name}' kurang dari 7 hari."
                )

            row = {
                "day_of_week": target_date.dayofweek,
                "is_weekend": int(target_date.dayofweek >= 5),
                "day_of_month": target_date.day,
                "month": target_date.month,
                "lag_1": float(m_hist["qty_sold"].iloc[-1]),
                "lag_7": float(m_hist["qty_sold"].iloc[-7]),
                "rolling_mean_7": float(m_hist["qty_sold"].tail(7).mean()),
            }

            # One-hot encoding sesuai urutan kolom saat training
            for col in feature_cols:
                if col not in row:
                    row[col] = 1 if col in (f"menu_name_{m_name}", f"category_{m_cat}") else 0

            X_pred = pd.DataFrame([row])[feature_cols]
            pred_qty = max(1, int(round(float(model.predict(X_pred)[0]))))

            predictions.append({
                "date": target_date.strftime("%Y-%m-%d"),
                "menu_name": m_name,
                "category": m_cat,
                "predicted_qty": pred_qty
            })

            # Tambahkan hasil prediksi ke history sementara untuk fitur lag hari berikutnya
            history = pd.concat([history, pd.DataFrame([{
                "date": target_date,
                "menu_name": m_name,
                "category": m_cat,
                "qty_sold": pred_qty
            }])], ignore_index=True)

    # Susun ranking menu dari paling laku ke paling tidak laku
    pred_df = pd.DataFrame(predictions)
    ranking = (
        pred_df.groupby(["menu_name", "category"])["predicted_qty"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"predicted_qty": "total_predicted_qty"})
        .to_dict("records")
    )

    return {
        "model_used": model_name,
        "forecast_horizon_days": days,
        "menu_ranking": ranking,
        "daily_forecast": predictions
    }