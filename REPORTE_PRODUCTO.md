# Reporte del producto · AndesAlerta 3km (`[Nombre del equipo]`)

**Integrantes:** `[Integrante 1]`, `[Integrante 2]`, `[Integrante 3]`, `[Integrante 4]`  
**Producto:** Se ejecuta en local (`http://127.0.0.1:8000`, ver [README.md](README.md))  
**Video pitch:** `[Link al video pitch]`

---

## 1. ¿Qué modelo o arquitectura usaron?

Implementamos un **ensamble heterogéneo de 4 paradigmas** (*Hybrid DL + Gradient Boosted Elevation Specialists + k-NN Analogs*) entrenado exclusivamente con la data oficial (`train.npz`, `2,935` horas) y validación temporal estricta en las últimas 2 semanas de junio (`ttr >= 2024061600`) más *Blocked Temporal CV* con embargo de ±48 h. Combina 33 redes neuronales (4 familias: `CompactResUNetV3`, `CBAMResUNet`, `FNO-ConvNeXt` espectral y `ConvGRU-ResUNet` recurrente espaciotemporal, incluyendo variantes con decaimiento temporal `hl=25d/120d` y modelos conjuntos 4-variables `Joint-4V FNO` y `Joint-4V ConvGRU` que acoplan `[RH, T, U, V]`), más 6 modelos `LightGBM` (incluidos **3 Especialistas por Elevación** `<2,500 m`, `2,500–4,500 m`, `>4,500 m`) y un módulo de **Análogos Meteorológicos `k-NN` (`K=25`, ventana `±1h UTC` y tendencia `3h`)** combinado en espacio `logit(RH)`.

Entradas causales sin fuga (`t-6h, t-3h, t-2h, t-1h, t`), topografía derivada de `static.npz` (DEM, pendientes `∇DEM`, laplaciano, rugosidad `std3`, elevación relativa), variables termodinámicas (`VPD`, `e_a`, `|V|`), derivadas sinópticas GFS (`div, vort, ∇T`) y ancla física (`GFS_interp` en `RH, T`; climatología ponderada por recencia en `U, V`). La función de pérdida pondera `MSE` normalizado por la climatología más pérdida de gradientes espaciales (`0.05·∇`), y todos los pesos neuronales se almacenan en `fp16` sin poda (`state_dict()` únicamente).

| Métrica / Especificación | Valor medido |
|---|---|
| **Arquitectura** | Ensamble híbrido: 33 redes `fp16` (`ResUNet`, `CBAM`, `FNO`, `ConvGRU`, `Joint-4V`) + 6 `LightGBM` (`Elev-Spec`) + `Analog k-NN v2` |
| **Parámetros / tamaño de los pesos** | `22,951,500` (`22.95 M`) parámetros neuronales + 6 árboles (`81.66 MB` totales en `models/`, `< 100 MB` en GitHub) |
| **Score en el leaderboard público** | **`0.50491`** (`hackathon-ia-pucp-2026`, `ref: 59425198`) |
| **Score en validación local (`16–30 jun`)** | **`0.3994`** (`RefTest = 0.4833`: `RH=0.5015`, `T=0.5843`, `U=0.2933`, `V=0.2186`) |
| **Tiempo de inferencia y hardware** | **`6.64 s`** para **48 h** de pronóstico completo (`48×70×35×4`) en GPU `NVIDIA GeForce GTX 1660 SUPER` (interacción en caché `< 20 ms`) |

## 2. ¿Para quién es y qué problema le resuelve?

Está diseñado principalmente para **municipalidades distritales/provinciales y oficinas de Gestión del Riesgo de Desastres (COEL / COER Áncash)** en el Callejón de Huaylas y la zona de Conchucos, con un diseño modular que permite cambiar el perfil operativo a **Agricultura / Heladas** y **Rutas / Alta Montaña**. Hoy estas oficinas solo reciben boletines generales de escala gruesa (~27 km de GFS o avisos regionales amplios), con los cuales un valle estrecho o un paso cordillerano aparecen promediados con picos vecinos y se pierden diferencias locales de `3 a 8 °C` o ráfagas canalizadas.

Con **AndesAlerta 3km**, el equipo municipal identifica **en qué distritos reales, a qué piso altitudinal y a qué hora exacta (hora de Lima)** habrá helada severa (`02–06h`), vientos fuertes en carreteras (`14–18h`) o aire seco con riesgo de incendio, activando entregas de kits de abrigo, avisos agrícolas preventivos o restricciones viales en rutas como AN-107 (Punta Olímpica) y AN-110 (Túnel Cahuish) con hasta 48 h de anticipación.

## 3. ¿Cuál es la propuesta de valor del producto?

**AndesAlerta 3km** convierte el pronóstico atmosférico de alta resolución (`3 km`) en **alertas distritales accionables y boletines COEL listos para difundir en menos de 10 segundos**, revelando microclimas y heladas locales que el GFS global (`27 km`) oculta por su baja resolución topográfica.

## 4. ¿Por qué tu producto es diferente a algo usual?

A diferencia de una app de clima tradicional (que solo interpola una grilla gruesa por coordenadas o muestra un ícono por ciudad), AndesAlerta 3km: (1) usa **el mismo modelo de *downscaling* calibrado a 3 km de Kaggle (`0.50491`)** respetando cañones, laderas y cumbres de `115 m a 5,782 m`; (2) incluye un **comparador directo `GFS 27 km vs. Modelo 3 km` (`ΔT`)** que explica visualmente la ganancia topográfica; (3) expone un **mapa de incertidumbre real (`±std` entre familias neuronales)** para medir confianza del pronóstico; y (4) adapta dinámicamente los umbrales de peligro según el perfil seleccionado y redacta el **Boletín Operativo COEL** listo para copiar a WhatsApp o imprimir.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **Ingesta eficiente con caché (`app/gfs_forecast.py`):** descarga de Open-Meteo el pronóstico GFS más reciente (`48 h` adelante + `6 h` pasadas para los *lags* causales) y lo guarda en caché (`3 h`) para proteger la cuota gratuita de la API.
2. **Inferencia exacta (`app/predictor.py`):** carga una sola vez los `43` artefactos desde `models/` + `data/static.npz` (**sin depender de `train.npz`**) y calcula en `6.64 s` la grilla `48×70×35×4`, la línea base GFS interpolada y la dispersión (`std`) entre familias.
3. **Motor de riesgo y dashboard web (`app/risk_engine.py` + `app/main.py` + `app/static/`):** evalúa índices de helada, ráfaga y sequedad según el perfil activo, agrega los pronósticos sobre `15` localidades/pasos reales y `3` pisos altitudinales (`<2,500 m`, `2,500–4,500 m`, `>4,500 m`), sirve una interfaz web interactiva (Canvas 2D con relieve sombreado DEM, vectores de viento, gráfico 48h `3 km vs GFS` y boletín COEL) y alimenta también el CLI `app/ejemplo_producto.py`.

## 6. Limitaciones y próximos pasos

- **Limitaciones medidas:** Nuestro análisis residual sobre validación (`Exp-21/22C`) muestra dos brechas principales: (a) el error de humedad relativa crece en cumbres **`>4,500 m`** (`RMSE = 10.17%`) y durante la madrugada (`06h Lima`), y (b) el ensamble amortigua ~18–19% de la desviación estándar extrema de ráfagas vespertinas (`18h Lima`, `std_p/std_y ≈ 0.81`). Además, la corrida de Open-Meteo `16–30 jun` vs `jul–ago` confirma fuerte cambio estacional hacia meses secos, y el GFS no modela eventos convectivos locales de escala sub-horaria sin estaciones locales de contraste.
- **Próximos pasos:** Integrar estaciones meteorológicas reales del SENAMHI para calibración en tiempo real (*nowcasting* y corrección de sesgo *in situ*), añadir alertas automáticas por webhook/WhatsApp Business API para los COEL de Áncash, e incorporar polígonos oficiales de distritos e infraestructura vial/agrícola (INEI / MTC) sobre el mapa de 3 km.
