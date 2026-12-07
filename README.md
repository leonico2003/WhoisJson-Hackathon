# AndesAlerta 3km · Downscaling Climático en la Cordillera Blanca

**Hackathon IA PUCP 2026.** Pronósticos horarios de RH, T, U y V a 3 km sobre la Cordillera Blanca. El producto promedia a partes iguales Exp-21-22C de Hiroshi y el conjunto FiLM/CNN/ridge de Joaquín. El notebook y la app comparten la función de inferencia.

> **Equipo:** leonico2003, Joaquín (Joaquin1285) y Hiroshi Julio Kameya Inafuku (HiroshiBy02).
> El enlace al video de presentación está pendiente.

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

Hiroshi aporta 33 redes fp16, seis modelos LightGBM y un predictor de humedad por análogos. Joaquín aporta ocho CNN-192, ocho CNN-192 con modulación global por hora y una ridge con corrección horaria. El peso exterior es 0,5 para cada familia. La dispersión mostrada en la interfaz corresponde a las familias neuronales de Hiroshi.

El equipo reportó 0,50491 y 0,50429 públicos, respectivamente, para las dos entradas individuales. La mezcla obtuvo 0,51211 en el leaderboard público. La comprobación con los pesos disponibles cubrió 646.800 IDs en una RTX 4060. El RMSE respecto al ZIP de referencia fue 0,000340 puntos de RH, 0,000152 K y 0,000190 / 0,000179 m/s en U/V.

Los pesos de ambos modelos están en `models/` ([detalle](models/README.md)). El banco de análogos se reconstruye en cada máquina (paso 3 de la instalación) porque contiene filas de la data oficial, que las reglas no permiten redistribuir. [Reglas](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/rules)

## Instalación y ejecución rápida

### 1. Entorno y dependencias
```bash
python -m venv .venv
source .venv/bin/activate      # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Descargar la data oficial en `data/`
```bash
kaggle competitions download -c hackathon-ia-pucp-2026
unzip hackathon-ia-pucp-2026.zip -d data/
```

### 3. Reconstruir el banco de análogos
```bash
python -m train.preparar_analogos --data data --modelos models
```
Se hace una sola vez. Crea `models/analog_rh.pt`, que usa el predictor de humedad. No está en el repositorio porque contiene filas de la data oficial.

### 4. Ejecutar el producto web (`AndesAlerta 3km` — FastAPI + Frontend)
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Abre en tu navegador **`http://127.0.0.1:8000`** (documentación de la API en `/docs`).

### 5. (Opcional) Ejecutar el script CLI de alerta de heladas
```bash
python app/ejemplo_producto.py --horas 24
```
Genera el mapa de heladas en `app/salidas/alerta_heladas.png` usando exactamente el mismo motor `app/predictor.py` y los pesos de `models/`.

### 6. Regenerar el submission o reentrenar

Con los pesos de `models/`, este comando genera `submission.csv` y `submission.zip` en la carpeta de salida. Sin GPU, agrega `--device cpu`.

```bash
python -m train.verificar_mezcla --data data --modelos models --salida runs/verificacion
```

Para entrenar ambos modelos desde cero con la data oficial (requiere PyTorch con CUDA):

```bash
python -m train.correr_entrega --data data
```

Este comando ejecuta `train/submission_notebook.ipynb` y guarda `registro.log`, `estado.json`, el notebook ejecutado, `models/`, `paridad.json` y `submission.csv/.zip` en una carpeta nueva de `runs/`. El resultado es equivalente al de los pesos guardados, pero no idéntico, porque el entrenamiento en GPU no es determinista. Para servir una corrida concreta, configura `MODELS_DIR` con su carpeta de pesos y `DATA_DIR` con los datos oficiales antes de iniciar la app.

`gpu.cmd` es el atajo que se usó en la máquina de Joaquín y apunta a rutas de esa máquina.

## Estructura del repositorio

```text
├── README.md                      ← documentación del producto final
├── REPORTE_PRODUCTO.md            ← reporte técnico y de impacto (6 preguntas)
├── requirements.txt               ← dependencias con versiones explícitas
├── train/
│   ├── starter_notebook.ipynb     ← starter base de la competencia
│   └── submission_notebook.ipynb  ← entrenamiento y envío 50/50
├── models/                        ← pesos y manifiestos de ambos componentes
│   ├── bundle_config.json         ← manifiesto y pesos del ensamble
│   ├── stats.pt                   ← normalización, climatologías y sesgo píxel
│   ├── analog_rh.pt               ← banco local de análogos, regenerado con los datos oficiales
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
