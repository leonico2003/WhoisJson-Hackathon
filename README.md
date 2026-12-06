# AndesAlerta 3km · Downscaling Climático en la Cordillera Blanca

**Hackathon IA PUCP 2026 (DSC PUCP × IA-PUCP)** · Sistema de alerta temprana municipal a **3 km de resolución** (`70×35`) a partir de pronósticos globales **GFS (`~27 km`, `17×13`)** y topografía **DEM**, usando exactamente el mismo ensamble ganador en Kaggle (**Public LB: `0.50491`**).

> **Video pitch:** `[Link al video pitch]`  
> **Integrantes (`[Nombre del equipo]`):** `[Integrante 1]`, `[Integrante 2]`, `[Integrante 3]`, `[Integrante 4]`

---

## ¿Qué hace y para quién?

**AndesAlerta 3km** está diseñado para **municipalidades, oficinas de Gestión del Riesgo de Desastres (COEL / COER Áncash)**, agencias agrarias y gestores de rutas cordilleranas en el Callejón de Huaylas y Conchucos (`lat -10.26° a -8.40°`, `lon -78.03° a -77.10°`, `115 m a 5,782 m`).

Transforma las salidas de 3 km de `[RH, T, U, V]` e incertidumbre del ensamble en:
- **Mapa interactivo 3 km con relieve DEM sombreado y vectores de viento** (`7` capas: Temperatura `°C`, Humedad `%`, Viento `km/h`, Mapa de Riesgo, Incertidumbre `±std` entre familias, `GFS 27 km` y diferencia `Δ 3 km − GFS`).
- **Selector modular de 3 perfiles operativos:** `Municipalidades / COEL`, `Agricultura / Heladas` y `Rutas / Alta Montaña`.
- **Alertas y series 48 h (hora de Lima)** para `15` localidades y pasos reales (**Huaraz, Carhuaz, Yungay, Caraz, Recuay, Cátac, Chavín, Huari, Chacas, San Luis, Pomabamba, Sihuas, Punta Olímpica, Llanganuco, Cahuish**) más resumen por piso altitudinal (`<2,500 m`, `2,500–4,500 m`, `>4,500 m`).
- **Boletín Operativo COEL** listo para copiar por WhatsApp o imprimir.

---

## Modelo y resultados

- **Ensamble consolidado (`Exp-21-22C-fp16-100pct`):** `33` redes neuronales (`CompactResUNetV3`, `CBAMResUNet`, `FNO-ConvNeXt`, `ConvGRU-ResUNet`, `ConvGRU-Recency`, `ConvGRU-hl25`, `Joint-4V FNO` y `Joint-4V ConvGRU` — `22.95 M` parámetros guardados en `fp16` sin pérdida), `6` modelos `LightGBM` (incluidos **3 Especialistas por Elevación** en `RH` + *stacking* OOF en `U, V`) y un banco compacto de **Análogos Meteorológicos `k-NN v2`** (`K=25`, `logit(RH)`).
- **Métricas verificadas:**
  - **Kaggle Public Leaderboard:** **`0.50491`** (`submission.csv`, `100%` de `train.npz`).
  - **Validación temporal estricta (`16–30 jun 2024`):** **`0.3994`** (`RefTest = 0.4833` · `RH=0.5015, T=0.5843, U=0.2933, V=0.2186`).
  - **Tamaño total en `models/`:** **`81.66 MB`** (`43` archivos, `< 100 MB` directo en GitHub).
  - **Inferencia en producto (48 h):** **`6.64 s`** en GPU (`NVIDIA GeForce GTX 1660 SUPER`), con caché de GFS (`3 h`) y caché de predicción (`< 20 ms` por interacción).

*(Detalle completo en [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md).)*

---

## Instalación y ejecución rápida

### 1. Entorno y dependencias
```bash
python -m venv .venv
source .venv/bin/activate      # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Descargar la data oficial (necesario `data/static.npz` para el producto y `train/test` para re-entrenar)
```bash
kaggle competitions download -c hackathon-ia-pucp-2026
unzip hackathon-ia-pucp-2026.zip -d data/
```

### 3. Ejecutar el producto web (`AndesAlerta 3km` — FastAPI + Frontend)
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Abre en tu navegador **`http://127.0.0.1:8000`** (documentación de la API en `/docs`).

### 4. (Opcional) Ejecutar el script CLI de alerta de heladas
```bash
python app/ejemplo_producto.py --horas 24
```
Genera el mapa de heladas en `app/salidas/alerta_heladas.png` usando exactamente el mismo motor `app/predictor.py` y los pesos de `models/`.

### 5. (Opcional) Reproducir entrenamiento y `submission.csv` desde cero
```bash
jupyter nbconvert --to notebook --execute --inplace train/submission_notebook.ipynb
```
Usa únicamente la data oficial en `data/`, con semillas fijas y rutas relativas (compatible con Kaggle/Colab y GPU local).

---

## Estructura del repositorio

```text
├── README.md                      ← documentación del producto final
├── REPORTE_PRODUCTO.md            ← reporte técnico y de impacto (6 preguntas)
├── requirements.txt               ← dependencias con versiones explícitas
├── train/
│   ├── starter_notebook.ipynb     ← starter base de la competencia
│   └── submission_notebook.ipynb  ← notebook final reproducible (0.50491 LB)
├── models/                        ← 43 archivos (81.66 MB totales < 100 MB)
│   ├── bundle_config.json         ← manifiesto y pesos del ensamble
│   ├── stats.pt                   ← normalización, climatologías y sesgo píxel
│   ├── analog_rh.pt               ← banco compacto de análogos k-NN (uint8/fp16)
│   ├── *.pt                       ← 33 checkpoints neuronales state_dict() en fp16
│   └── *.txt                      ← 6 modelos LightGBM (incl. elev_spec_RH_b0..2)
├── data/                          ← data oficial de Kaggle (excluida de Git)
└── app/                           ← producto AndesAlerta 3km
    ├── gfs_forecast.py            ← cliente Open-Meteo GFS con caché obligatoria
    ├── predictor.py               ← inferencia exacta compartida (100% paridad)
    ├── risk_engine.py             ← perfiles, localidades de Áncash y boletín COEL
    ├── main.py                    ← servidor FastAPI + API REST
    ├── static/                    ← frontend web autocontenido (Canvas 2D DEM)
    └── ejemplo_producto.py        ← CLI conectado a predictor.py
```

---

## Referencia científica

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
