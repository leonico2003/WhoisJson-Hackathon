"""Motor de riesgo territorial modular para AndesAlerta 3km (Cordillera Blanca / Áncash).

Traduce las grillas de 3 km (70×35) de [RH, T, U, V] e incertidumbre en:
- Índices de riesgo configurables por perfil (Municipalidades/COEL, Agricultura, Rutas/Alta Montaña).
- Alertas y series horarias por distrito / paso crítico real de Áncash.
- Resumen por piso altitudinal (<2500m, 2500-4500m, >4500m).
- Boletín operativo municipal en texto (WhatsApp/COEL) y HTML imprimible.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np

# Localidades y pasos críticos reales dentro de static.npz (lat -10.26..-8.40, lon -78.03..-77.10)
LOCALITIES = [
    {"id": "huaraz",        "name": "Huaraz",               "zone": "Callejón de Huaylas", "kind": "capital",  "lat": -9.528,  "lon": -77.528},
    {"id": "carhuaz",       "name": "Carhuaz",              "zone": "Callejón de Huaylas", "kind": "distrito", "lat": -9.282,  "lon": -77.645},
    {"id": "yungay",        "name": "Yungay",               "zone": "Callejón de Huaylas", "kind": "distrito", "lat": -9.139,  "lon": -77.745},
    {"id": "caraz",         "name": "Caraz",                "zone": "Callejón de Huaylas", "kind": "distrito", "lat": -9.047,  "lon": -77.810},
    {"id": "recuay",        "name": "Recuay",               "zone": "Callejón de Huaylas", "kind": "distrito", "lat": -9.723,  "lon": -77.456},
    {"id": "catac",         "name": "Cátac",                "zone": "Alto Santa",          "kind": "distrito", "lat": -9.805,  "lon": -77.431},
    {"id": "chavin",        "name": "Chavín de Huántar",    "zone": "Conchucos",           "kind": "distrito", "lat": -9.586,  "lon": -77.177},
    {"id": "huari",         "name": "Huari",                "zone": "Conchucos",           "kind": "distrito", "lat": -9.347,  "lon": -77.172},
    {"id": "chacas",        "name": "Chacas",               "zone": "Conchucos",           "kind": "distrito", "lat": -9.159,  "lon": -77.367},
    {"id": "san_luis",      "name": "San Luis",             "zone": "Conchucos",           "kind": "distrito", "lat": -9.089,  "lon": -77.326},
    {"id": "pomabamba",     "name": "Pomabamba",            "zone": "Conchucos Norte",     "kind": "distrito", "lat": -8.818,  "lon": -77.460},
    {"id": "sihuas",        "name": "Sihuas",               "zone": "Conchucos Norte",     "kind": "distrito", "lat": -8.556,  "lon": -77.626},
    {"id": "punta_olimpica","name": "Paso Punta Olímpica",  "zone": "Ruta AN-107",         "kind": "paso",     "lat": -9.134,  "lon": -77.508},
    {"id": "llanganuco",    "name": "Qda. Llanganuco",      "zone": "Parque Huascarán",    "kind": "paso",     "lat": -9.074,  "lon": -77.648},
    {"id": "cahuish",       "name": "Túnel Cahuish",        "zone": "Ruta AN-110",         "kind": "paso",     "lat": -9.687,  "lon": -77.253},
]

# Perfiles modulares configurables (D-04 / D-18)
PROFILES: dict[str, dict[str, Any]] = {
    "municipal": {
        "id": "municipal",
        "label": "Municipalidades / COEL",
        "subtitle": "Gestión del riesgo territorial, heladas urbanas/rurales, ráfagas e incendios",
        "frost_warn_c": 2.0,
        "frost_crit_c": 0.0,
        "wind_warn_ms": 8.0,
        "wind_crit_ms": 12.0,
        "dry_rh_warn": 35.0,
        "dry_rh_crit": 25.0,
        "weights": {"frost": 0.45, "wind": 0.35, "dry": 0.20},
        "actions": {
            "frost": "Activar kits de abrigo en caseríos >3,500 m y emitir aviso COEL para madrugada (02–06h).",
            "wind": "Asegurar techos livianos, paneles y coordinar patrullaje en carreteras AN-107 / AN-110 (14–18h).",
            "dry": "Restringir quemas agrícolas y mantener brigadas en alerta preventiva por baja humedad.",
            "normal": "Condiciones dentro de rango operativo; mantener monitoreo rutinario cada 6 horas.",
        },
    },
    "agricultura": {
        "id": "agricultura",
        "label": "Agricultura / Heladas",
        "subtitle": "Protección de cultivos andinos (papa, maíz, quinua) y estrés hídrico en valles",
        "frost_warn_c": 3.5,
        "frost_crit_c": 1.0,
        "wind_warn_ms": 9.0,
        "wind_crit_ms": 13.0,
        "dry_rh_warn": 40.0,
        "dry_rh_crit": 28.0,
        "weights": {"frost": 0.65, "wind": 0.15, "dry": 0.20},
        "actions": {
            "frost": "Programar riego ligero al atardecer, cobertura térmica o humareda controlada antes de las 04h.",
            "wind": "Posponer fumigación foliar en franja vespertina (13–18h) para evitar deriva.",
            "dry": "Ajustar turno de riego por alta demanda evaporativa (humedad baja).",
            "normal": "Ventana favorable para labores agrícolas y aplicaciones foliares.",
        },
    },
    "rutas": {
        "id": "rutas",
        "label": "Rutas / Alta Montaña",
        "subtitle": "Tránsito seguro en pasos cordilleranos, turismo de montaña y viento en crestas",
        "frost_warn_c": 0.5,
        "frost_crit_c": -2.0,
        "wind_warn_ms": 7.0,
        "wind_crit_ms": 11.0,
        "dry_rh_warn": 30.0,
        "dry_rh_crit": 20.0,
        "weights": {"frost": 0.40, "wind": 0.50, "dry": 0.10},
        "actions": {
            "frost": "Riesgo de hielo en calzada en Punta Olímpica / Cahuish; recomendar tránsito después de 08h.",
            "wind": "Viento fuerte en abras y crestas (>30–40 km/h); restringir ascenso en glaciares y vehículos altos.",
            "dry": "Aire muy seco en altura; reforzar hidratación en expediciones y control de fogatas.",
            "normal": "Condiciones estables para tránsito interprovincial y salidas de montaña.",
        },
    },
}


def utc_to_lima_dt(t_utc: str) -> datetime:
    return datetime.strptime(str(t_utc), "%Y%m%d%H") - timedelta(hours=5)


def format_lima(t_utc: str) -> str:
    dt = utc_to_lima_dt(t_utc)
    days = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
    return f"{days[dt.weekday()]} {dt.strftime('%d/%m %H:00')}"


def compute_hillshade(dem: np.ndarray, azimuth_deg: float = 315.0, altitude_deg: float = 45.0) -> np.ndarray:
    """Calcula relieve sombreado normalizado [0, 1] para Canvas 2D (fila 0 = Sur)."""
    dy, dx = np.gradient(dem / 3000.0)
    slope = np.pi / 2.0 - np.arctan(np.hypot(dx, dy) * 3.5)
    aspect = np.arctan2(-dx, dy)
    az = np.deg2rad(azimuth_deg)
    alt = np.deg2rad(altitude_deg)
    shaded = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    return np.clip((shaded + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)


def map_localities(wrf_lats: np.ndarray, wrf_lons: np.ndarray, dem: np.ndarray) -> list[dict[str, Any]]:
    mapped = []
    for loc in LOCALITIES:
        r = int(np.argmin(np.abs(wrf_lats - loc["lat"])))
        c = int(np.argmin(np.abs(wrf_lons - loc["lon"])))
        mapped.append({
            **loc,
            "row": r,
            "col": c,
            "grid_lat": round(float(wrf_lats[r]), 4),
            "grid_lon": round(float(wrf_lons[c]), 4),
            "elev_m": round(float(dem[r, c]), 0),
        })
    return mapped


def compute_risk_fields(Y: np.ndarray, profile_id: str = "municipal") -> dict[str, np.ndarray]:
    """Devuelve sub-índices [0..100] de helada, viento, sequedad e índice compuesto."""
    prof = PROFILES.get(profile_id, PROFILES["municipal"])
    rh = Y[..., 0]
    t_c = Y[..., 1] - 273.15
    wspd = np.hypot(Y[..., 2], Y[..., 3])

    # Escala lineal suave [0..100] basada en umbrales del perfil
    frost_span = max(prof["frost_warn_c"] - prof["frost_crit_c"], 1.0)
    r_frost = np.clip((prof["frost_warn_c"] - t_c) / frost_span * 60.0 + 40.0 * (t_c < prof["frost_crit_c"]), 0.0, 100.0)
    r_frost = np.where(t_c > prof["frost_warn_c"] + 2.0, 0.0, r_frost)

    wind_span = max(prof["wind_crit_ms"] - prof["wind_warn_ms"], 1.0)
    r_wind = np.clip((wspd - (prof["wind_warn_ms"] - 2.0)) / (wind_span + 2.0) * 100.0, 0.0, 100.0)

    dry_span = max(prof["dry_rh_warn"] - prof["dry_rh_crit"], 1.0)
    r_dry = np.clip((prof["dry_rh_warn"] - rh) / dry_span * 70.0 + 30.0 * (rh < prof["dry_rh_crit"]), 0.0, 100.0)
    r_dry = np.where(rh > prof["dry_rh_warn"] + 5.0, 0.0, r_dry)

    w = prof["weights"]
    # Combinación ponderada + piso por el máximo peligro individual para no ocultar alertas críticas
    r_comp = np.clip(
        0.55 * (w["frost"] * r_frost + w["wind"] * r_wind + w["dry"] * r_dry)
        + 0.45 * np.maximum.reduce([r_frost, r_wind, r_dry]),
        0.0, 100.0,
    )
    return {
        "frost": r_frost.astype(np.float32),
        "wind": r_wind.astype(np.float32),
        "dry": r_dry.astype(np.float32),
        "composite": r_comp.astype(np.float32),
    }


def risk_level(score: float) -> str:
    if score >= 75:
        return "ALTO"
    if score >= 45:
        return "MODERADO"
    if score >= 20:
        return "BAJO"
    return "NORMAL"


def wind_dir_label(u: float, v: float) -> str:
    # Dirección meteorológica (de dónde viene el viento)
    deg = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    dirs = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"]
    return dirs[int((deg + 22.5) // 45) % 8]


def summarize_forecast(
    Y: np.ndarray,
    uncertainty: np.ndarray,
    gfs_interp: np.ndarray,
    times: np.ndarray,
    dem: np.ndarray,
    wrf_lats: np.ndarray,
    wrf_lons: np.ndarray,
    profile_id: str = "municipal",
) -> dict[str, Any]:
    prof = PROFILES.get(profile_id, PROFILES["municipal"])
    risks = compute_risk_fields(Y, profile_id)
    T_c = Y[..., 1] - 273.15
    RH = Y[..., 0]
    WSPD = np.hypot(Y[..., 2], Y[..., 3])
    GFS_T_c = gfs_interp[..., 1] - 273.15

    # KPIs territoriales 48h
    tmin_grid = T_c.min(axis=0)
    wmax_grid = WSPD.max(axis=0)
    rhmin_grid = RH.min(axis=0)
    rmax_grid = risks["composite"].max(axis=0)

    frost_pct = float((tmin_grid < prof["frost_crit_c"]).mean() * 100.0)
    gfs_frost_pct = float((GFS_T_c.min(axis=0) < prof["frost_crit_c"]).mean() * 100.0)
    wind_pct = float((wmax_grid >= prof["wind_warn_ms"]).mean() * 100.0)
    dry_pct = float((rhmin_grid <= prof["dry_rh_crit"]).mean() * 100.0)

    # Horas críticas (picos globales de frío y viento)
    coldest_h = int(T_c.mean(axis=(1, 2)).argmin())
    windiest_h = int(WSPD.mean(axis=(1, 2)).argmax())

    # Bandas altitudinales
    bands = []
    for name, mask in [
        ("Valles (<2,500 m)", dem < 2500),
        ("Vertiente / Puna (2,500–4,500 m)", (dem >= 2500) & (dem <= 4500)),
        ("Alta Cordillera (>4,500 m)", dem > 4500),
    ]:
        bands.append({
            "band": name,
            "cells_pct": round(float(mask.mean() * 100.0), 1),
            "tmin_c": round(float(T_c[:, mask].min()), 1),
            "tmax_c": round(float(T_c[:, mask].max()), 1),
            "rh_min": round(float(RH[:, mask].min()), 1),
            "wspd_max_kmh": round(float(WSPD[:, mask].max() * 3.6), 1),
            "frost_area_pct": round(float((tmin_grid[mask] < prof["frost_crit_c"]).mean() * 100.0), 1),
        })

    # Ranking de localidades reales
    locs = map_localities(wrf_lats, wrf_lons, dem)
    loc_summaries = []
    for loc in locs:
        r, c = loc["row"], loc["col"]
        t_ser = T_c[:, r, c]
        rh_ser = RH[:, r, c]
        w_ser = WSPD[:, r, c]
        rc_ser = risks["composite"][:, r, c]
        rf_ser = risks["frost"][:, r, c]
        rw_ser = risks["wind"][:, r, c]
        rd_ser = risks["dry"][:, r, c]

        max_score = float(rc_ser.max())
        peak_idx = int(rc_ser.argmax())
        drivers = [("Helada", float(rf_ser.max())), ("Ráfagas", float(rw_ser.max())), ("Sequedad", float(rd_ser.max()))]
        main_driver, main_val = max(drivers, key=lambda x: x[1])
        action_key = "normal" if main_val < 30 else ("frost" if main_driver == "Helada" else ("wind" if main_driver == "Ráfagas" else "dry"))

        loc_summaries.append({
            **loc,
            "tmin_c": round(float(t_ser.min()), 1),
            "tmin_time_lima": format_lima(times[int(t_ser.argmin())]),
            "tmax_c": round(float(t_ser.max()), 1),
            "rh_min": round(float(rh_ser.min()), 1),
            "wspd_max_kmh": round(float(w_ser.max() * 3.6), 1),
            "wspd_peak_time_lima": format_lima(times[int(w_ser.argmax())]),
            "risk_score": round(max_score, 1),
            "risk_level": risk_level(max_score),
            "main_hazard": main_driver if main_val >= 30 else "Estable",
            "peak_time_lima": format_lima(times[peak_idx]),
            "t_uncert_c": round(float(uncertainty[:, r, c, 1].mean()), 2),
            "recommendation": prof["actions"][action_key],
        })
    loc_summaries.sort(key=lambda x: -x["risk_score"])

    times_meta = [
        {
            "idx": i,
            "utc": str(t),
            "lima_label": format_lima(t),
            "lima_hour": utc_to_lima_dt(t).hour,
            "is_frost_window": utc_to_lima_dt(t).hour in (2, 3, 4, 5, 6, 7),
            "is_wind_window": utc_to_lima_dt(t).hour in (14, 15, 16, 17, 18, 19),
        }
        for i, t in enumerate(times)
    ]

    return {
        "profile": prof,
        "profiles": [{"id": k, "label": v["label"], "subtitle": v["subtitle"]} for k, v in PROFILES.items()],
        "times": times_meta,
        "critical_hours": {
            "coldest_idx": coldest_h,
            "coldest_lima": format_lima(times[coldest_h]),
            "windiest_idx": windiest_h,
            "windiest_lima": format_lima(times[windiest_h]),
        },
        "kpis": {
            "tmin_domain_c": round(float(tmin_grid.min()), 1),
            "frost_area_pct": round(frost_pct, 1),
            "gfs_frost_area_pct": round(gfs_frost_pct, 1),
            "wmax_domain_kmh": round(float(wmax_grid.max() * 3.6), 1),
            "wind_area_pct": round(wind_pct, 1),
            "dry_area_pct": round(dry_pct, 1),
            "max_risk_score": round(float(rmax_grid.max()), 1),
            "global_risk_level": risk_level(float(np.percentile(rmax_grid, 95))),
        },
        "elevation_bands": bands,
        "localities": loc_summaries,
    }


def point_detail(
    row: int,
    col: int,
    Y: np.ndarray,
    uncertainty: np.ndarray,
    gfs_interp: np.ndarray,
    times: np.ndarray,
    dem: np.ndarray,
    wrf_lats: np.ndarray,
    wrf_lons: np.ndarray,
    profile_id: str = "municipal",
    label: str | None = None,
) -> dict[str, Any]:
    row = int(np.clip(row, 0, Y.shape[1] - 1))
    col = int(np.clip(col, 0, Y.shape[2] - 1))
    risks = compute_risk_fields(Y, profile_id)
    prof = PROFILES.get(profile_id, PROFILES["municipal"])

    t_c = Y[:, row, col, 1] - 273.15
    gfs_t_c = gfs_interp[:, row, col, 1] - 273.15
    rh = Y[:, row, col, 0]
    u = Y[:, row, col, 2]
    v = Y[:, row, col, 3]
    wspd_kmh = np.hypot(u, v) * 3.6
    t_std = uncertainty[:, row, col, 1]
    rc = risks["composite"][:, row, col]

    series = []
    for i, t in enumerate(times):
        series.append({
            "idx": i,
            "lima_label": format_lima(t),
            "lima_hour": utc_to_lima_dt(t).hour,
            "t_c": round(float(t_c[i]), 2),
            "gfs_t_c": round(float(gfs_t_c[i]), 2),
            "t_std": round(float(t_std[i]), 2),
            "rh": round(float(rh[i]), 1),
            "wspd_kmh": round(float(wspd_kmh[i]), 1),
            "wind_dir": wind_dir_label(float(u[i]), float(v[i])),
            "risk": round(float(rc[i]), 1),
        })

    drivers = [
        ("frost", float(risks["frost"][:, row, col].max())),
        ("wind", float(risks["wind"][:, row, col].max())),
        ("dry", float(risks["dry"][:, row, col].max())),
    ]
    top_k, top_v = max(drivers, key=lambda x: x[1])
    rec = prof["actions"][top_k if top_v >= 30 else "normal"]

    return {
        "label": label or f"Celda ({row}, {col})",
        "row": row,
        "col": col,
        "lat": round(float(wrf_lats[row]), 4),
        "lon": round(float(wrf_lons[col]), 4),
        "elev_m": round(float(dem[row, col]), 0),
        "risk_max": round(float(rc.max()), 1),
        "risk_level": risk_level(float(rc.max())),
        "tmin_c": round(float(t_c.min()), 1),
        "tmax_c": round(float(t_c.max()), 1),
        "wmax_kmh": round(float(wspd_kmh.max()), 1),
        "rh_min": round(float(rh.min()), 1),
        "recommendation": rec,
        "series": series,
    }


def generate_bulletin(summary: dict[str, Any], model_version: str) -> dict[str, str]:
    prof = summary["profile"]
    kpis = summary["kpis"]
    crit = summary["critical_hours"]
    t0 = summary["times"][0]["lima_label"]
    t1 = summary["times"][-1]["lima_label"]
    top_locs = summary["localities"][:5]

    lines_wa = [
        f"🏔️ *BOLETÍN ANDESALERTA 3KM · {prof['label'].upper()}*",
        f"📅 Periodo: {t0} → {t1} (hora Lima)",
        f"🚨 Nivel territorial: *{kpis['global_risk_level']}* (Score {kpis['max_risk_score']}/100)",
        "",
        "📊 *Resumen 48h (resolución 3 km):*",
        f"• Helada (<{prof['frost_crit_c']}°C): {kpis['frost_area_pct']}% del área (mín. {kpis['tmin_domain_c']}°C · pico {crit['coldest_lima']})",
        f"• Viento pico: {kpis['wmax_domain_kmh']} km/h (pico {crit['windiest_lima']})",
        f"• Aire seco (<{prof['dry_rh_crit']}% RH): {kpis['dry_area_pct']}% del área",
        "",
        "📍 *Localidades / pasos prioritarios:*",
    ]
    for loc in top_locs:
        lines_wa.append(
            f"• *{loc['name']}* ({int(loc['elev_m'])} m): [{loc['risk_level']}] "
            f"Tmin {loc['tmin_c']}°C | Vmáx {loc['wspd_max_kmh']} km/h | {loc['main_hazard']}"
        )
    lines_wa.append("")
    lines_wa.append(f"✅ *Acción sugerida:* {top_locs[0]['recommendation']}")
    lines_wa.append(f"_Modelo: {model_version} · Downscaling IA 3 km (Cordillera Blanca)_")

    wa_text = "\n".join(lines_wa)
    return {"whatsapp_text": wa_text, "period": f"{t0} → {t1}"}
