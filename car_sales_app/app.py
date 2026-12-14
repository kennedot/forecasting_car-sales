from pathlib import Path
import sqlite3
import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Car Sales Forecast")
model = xgb.Booster()
model.load_model(str(ROOT / "model/model.json"))
FEATURES = [f"lag_{i}" for i in range(1, 7)]

class SalesInput(BaseModel):
    sales: list[float] = Field(min_length=6, max_length=6)

@app.get("/")
def home():
    return FileResponse(ROOT / "frontend/index.html")

@app.post("/predict")
def predict(data: SalesInput):
    values = np.asarray(data.sales, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise HTTPException(422, "Sales must be finite and nonnegative.")
    matrix = xgb.DMatrix(values[::-1].reshape(1, 6), feature_names=FEATURES)
    forecast = round(max(0.0, float(model.predict(matrix)[0])), 2)
    with sqlite3.connect(ROOT / "predictions.db") as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP, inputs TEXT, forecast REAL)")
        conn.execute("INSERT INTO predictions (inputs, forecast) VALUES (?, ?)", (str(data.sales), forecast))
    return {"prediction": forecast}
