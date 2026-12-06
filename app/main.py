"""Backend FastAPI de AndesAlerta 3km (Hackathon IA PUCP 2026).

Ejecución local:
    .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.predictor import DownscalingPredictor
from app.risk_engine import (
    compute_hillshade,
    compute_risk_fields,
    generate_bulletin,
    point_detail,
    summarize_forecast,
)

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(
    title="AndesAlerta 3km · Downscaling Climático Cordillera Blanca",
    version="1.0.0",
    description="API de alerta temprana municipal a 3 km sobre la Cordillera Blanca usando el ensamble ganador de Kaggle (0.50491 LB).",
)

_lock = threading.Lock()
_state: dict[str, Any] = {
    "predictor": None,
    "forecast": None,
    "hillshade": None,
    "last_refresh_ts": 0.0,
}


def _ensure_loaded(force_refresh: bool = False) -> tuple[DownscalingPredictor, dict[str, Any]]:
    with _lock:
        if _state["predictor"] is None:
            pred = DownscalingPredictor()
            _state["predictor"] = pred
            _state["hillshade"] = compute_hillshade(pred.dem)
        pred: DownscalingPredictor = _state["predictor"]

        if _state["forecast"] is None or force_refresh:
            _state["forecast"] = pred.get_or_run_forecast(
                forecast_hours=48,
                past_hours=6,
                cache_max_age_h=3.0,
                force_refresh=force_refresh,
            )
            _state["last_refresh_ts"] = time.time()
        return pred, _state["forecast"]


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="Frontend no encontrado en app/static/index.html")
    return FileResponse(str(idx))


@app.get("/api/status")
def api_status():
    pred, fc = _ensure_loaded()
    return {
        "app_name": "AndesAlerta 3km",
        "model_version": pred.cfg["version"],
        "kaggle_public_lb": 0.50491,
        "val_score_jun": pred.cfg["val_score_jun_ref"],
        "models_size_mb": round(pred.total_mb, 2),
        "dl_models": sum(len(v) for v in pred.cfg["models"].values()),
        "trees": len(pred.cfg["trees"]),
        "device": fc["device"],
        "inference_latency_s": round(fc["latency_s"], 2),
        "gfs_source": fc.get("gfs_source", "cache"),
        "gfs_cache_age_h": fc.get("gfs_cache_age_h", 0.0),
        "forecast_hours": int(len(fc["times"])),
        "grid_shape": [70, 35],
    }


@app.get("/api/forecast")
def api_forecast(profile: str = Query("municipal", description="municipal | agricultura | rutas")):
    pred, fc = _ensure_loaded()
    summary = summarize_forecast(
        fc["Y"], fc["uncertainty"], fc["gfs_interp"], fc["times"],
        pred.dem, pred.wrf_lats, pred.wrf_lons, profile_id=profile,
    )
    summary["meta"] = {
        "model_version": pred.cfg["version"],
        "device": fc["device"],
        "latency_s": round(fc["latency_s"], 2),
        "gfs_source": fc.get("gfs_source", "cache"),
        "gfs_cache_age_h": fc.get("gfs_cache_age_h", 0.0),
        "wrf_lats": [round(float(x), 4) for x in pred.wrf_lats],
        "wrf_lons": [round(float(x), 4) for x in pred.wrf_lons],
        "hillshade": np.round(_state["hillshade"], 3).tolist(),
        "dem": np.round(pred.dem, 0).tolist(),
    }
    return summary


@app.get("/api/grid")
def api_grid(
    hour_idx: int = Query(0, ge=0),
    var: str = Query("T", description="T | RH | WSPD | RISK | UNCERT | GFS_T | DIFF_T"),
    profile: str = Query("municipal"),
):
    pred, fc = _ensure_loaded()
    N = len(fc["times"])
    h = int(np.clip(hour_idx, 0, N - 1))
    Y_h = fc["Y"][h]
    U_h, V_h = Y_h[..., 2], Y_h[..., 3]

    var_up = var.upper()
    if var_up == "T":
        grid = Y_h[..., 1] - 273.15
        unit, vmin, vmax = "°C", -8.0, 22.0
    elif var_up == "GFS_T":
        grid = fc["gfs_interp"][h, ..., 1] - 273.15
        unit, vmin, vmax = "°C", -8.0, 22.0
    elif var_up == "DIFF_T":
        grid = (Y_h[..., 1] - fc["gfs_interp"][h, ..., 1])
        unit, vmin, vmax = "Δ°C (3km−GFS)", -6.0, 6.0
    elif var_up == "RH":
        grid = Y_h[..., 0]
        unit, vmin, vmax = "%", 10.0, 100.0
    elif var_up == "WSPD":
        grid = np.hypot(U_h, V_h) * 3.6
        unit, vmin, vmax = "km/h", 0.0, 45.0
    elif var_up == "UNCERT":
        grid = fc["uncertainty"][h, ..., 1]
        unit, vmin, vmax = "±°C (std ensamble)", 0.0, 1.5
    elif var_up == "RISK":
        risks = compute_risk_fields(fc["Y"][h:h + 1], profile_id=profile)
        grid = risks["composite"][0]
        unit, vmin, vmax = "Índice 0–100", 0.0, 100.0
    else:
        raise HTTPException(status_code=400, detail=f"Variable no soportada: {var}")

    return {
        "hour_idx": h,
        "var": var_up,
        "unit": unit,
        "vmin": vmin,
        "vmax": vmax,
        "values": np.round(grid, 2).tolist(),
        "u_ms": np.round(U_h, 2).tolist(),
        "v_ms": np.round(V_h, 2).tolist(),
    }


@app.get("/api/point")
def api_point(
    row: int | None = Query(None, ge=0, le=69),
    col: int | None = Query(None, ge=0, le=34),
    lat: float | None = Query(None),
    lon: float | None = Query(None),
    profile: str = Query("municipal"),
    label: str | None = Query(None),
):
    pred, fc = _ensure_loaded()
    if row is None or col is None:
        if lat is None or lon is None:
            raise HTTPException(status_code=400, detail="Indica (row, col) o (lat, lon).")
        row = int(np.argmin(np.abs(pred.wrf_lats - lat)))
        col = int(np.argmin(np.abs(pred.wrf_lons - lon)))
    return point_detail(
        row, col, fc["Y"], fc["uncertainty"], fc["gfs_interp"], fc["times"],
        pred.dem, pred.wrf_lats, pred.wrf_lons, profile_id=profile, label=label,
    )


@app.get("/api/bulletin")
def api_bulletin(profile: str = Query("municipal")):
    pred, fc = _ensure_loaded()
    summary = summarize_forecast(
        fc["Y"], fc["uncertainty"], fc["gfs_interp"], fc["times"],
        pred.dem, pred.wrf_lats, pred.wrf_lons, profile_id=profile,
    )
    return generate_bulletin(summary, pred.cfg["version"])


@app.post("/api/refresh")
def api_refresh():
    """Refresca GFS respetando cuota Open-Meteo (cooldown mínimo de 30 min)."""
    _, fc = _ensure_loaded(force_refresh=False)
    age_h = fc.get("gfs_cache_age_h", 0.0)
    if age_h < 0.5:
        return {"refreshed": False, "message": f"Caché GFS reciente ({age_h:.2f} h). Se reutiliza para cuidar cuota Open-Meteo."}
    _, fc_new = _ensure_loaded(force_refresh=True)
    return {"refreshed": True, "gfs_source": fc_new.get("gfs_source"), "latency_s": round(fc_new["latency_s"], 2)}
