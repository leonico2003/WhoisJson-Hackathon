# EDA orientado a modelado · 7 dic 2026

Reproducible con `python -m harness.eda.eda --data data --salida harness/eda` (números en
[`../eda/resultados.json`](../eda/resultados.json)). Ajuste: horas < 16 jun. Validación: 16–30 jun, horas
múltiplo de 3 (112 mapas). La descripción básica de archivos, rangos y huecos ya está en
[`docs/research/PROJECT_CONTEXT.md`](../../docs/research/PROJECT_CONTEXT.md); aquí solo lo que decide el modelado.

## 1. El test es otra estación

| Media de dominio | Feb | Mar | Abr | May | Jun | **Jul (test)** | **Ago (test)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| GFS RH % | 80,4 | 81,8 | 82,1 | 79,5 | 73,7 | **70,2** | **70,2** |
| GFS T K | 289,5 | 289,3 | 288,8 | 288,0 | 287,1 | **286,8** | **287,2** |
| WRF RH % | 77,1 | 81,2 | 80,9 | 71,7 | 61,1 | ? | ? |

- La RH del WRF cayó 20 puntos de abril a junio y el GFS sigue bajando en julio: el test está **fuera** del
  rango de la mayor parte del entrenamiento. La climatología horaria de feb–jun está sesgada hacia lo húmedo.
- En el espacio PCA del GFS, el 20 % de las horas de test cae fuera del rango 1–99 % de train en la PC2
  (junio: 4 %) y el 16 % en la PC6 (junio: 3 %). Hay extrapolación real.
- El denominador oficial de RH en test (25,36) es mucho mayor que en la validación de junio (16,85), lo que
  confirma que la climatología del entrenamiento falla en jul–ago.

## 2. Dónde está la varianza

| | RH | T | U | V |
|---|---:|---:|---:|---:|
| Varianza temporal explicada por la climatología horaria | 24 % | 74 % | 31 % | 37 % |
| Varianza de anomalías en 10 EOF | 86 % | 80 % | 65 % | **49 %** |
| Varianza de anomalías en 50 EOF | 94 % | 90 % | 83 % | **74 %** |

- RH y T son de **rango bajo** (pocas estructuras grandes). U y, sobre todo, V son de **rango alto**: el
  viento está dominado por detalle de pequeña escala forzado por el relieve.

## 3. Techo lineal y ventana temporal

Ridge global (todas las celdas GFS → todas las celdas WRF, sobre climatología + anomalías):

| Ventana GFS | Score | RH | T | U | V |
|---|---:|---:|---:|---:|---:|
| t | 0,3376 | 0,571 | 0,462 | 0,758 | 0,859 |
| t−2…t (actual) | 0,3437 | 0,565 | 0,448 | 0,752 | 0,860 |
| t−2…t+2 | 0,3488 | 0,557 | 0,448 | 0,746 | **0,853** |
| **t−3…t+3** | **0,3506** | **0,555** | **0,442** | 0,747 | 0,854 |
| t−6…t+6 c/3 h | 0,3457 | 0,555 | 0,448 | 0,756 | 0,859 |
| t−12…t+12 c/3 h | 0,3332 | 0,567 | 0,454 | 0,771 | 0,875 |

(columnas por variable = cociente RMSE / climatología; menor es mejor)

- Mirar **horas futuras del GFS mejora las 4 variables** (+0,007 sobre la ventana causal actual). Las redes
  de ambas familias usan `t−2, t−1, t`. Es legítimo: test X trae las 792 horas y el pronóstico del producto
  también trae horas futuras.
- El GFS horario **no** es interpolación lineal de nodos cada 3 h (error relativo 0,37–0,54), así que las
  horas intermedias aportan información.
- Las redes del equipo están en ~0,41–0,49 en estos cortes: lo no lineal suma más de +0,1 sobre el ridge.
  El problema pide modelos no lineales con el relieve, no estadística lineal más fina.

## 4. Estructura del residuo (ridge t−3…t+3)

| | RH | T | U | V |
|---|---:|---:|---:|---:|
| Energía en sesgo fijo por píxel | 21 % | 9 % | 5 % | 11 % |
| Energía en la media de dominio por hora | 28 % | 15 % | 3 % | 4 % |
| Energía en los 10 EOF principales | 60 % | 46 % | 31 % | 36 % |
| Autocorrelación espacial a 3 / 12 / 24 km | 0,89 / 0,56 / 0,33 | 0,83 / 0,45 / 0,23 | 0,83 / 0,28 / 0,08 | 0,85 / 0,33 / 0,07 |
| Autocorr. temporal (media de dominio) a 3 h / 24 h | 0,76 / 0,51 | 0,43 / 0,50 | 0,41 / 0,12 | 0,43 / 0,31 |

- **RH y T:** casi la mitad del error de RH es sesgo de gran escala (fijo por píxel o común a todo el dominio)
  que persiste días. Es la huella del cambio de estación. Lo arregla adaptar el nivel, no más resolución.
- **U y V:** el error es de pequeña escala (decorrelación a ~12 km) y poco persistente. Lo arregla más
  capacidad espacial con el relieve (U-Net, derivadas del DEM, más ancho) y promediar modelos.
- RMSE de U/V a las 00 UTC es la mitad que en otras horas (0,89 vs ~1,7 m/s): probablemente reinicio del
  WRF a esa hora. Conviene pesos de mezcla por hora.

## 5. Qué familias de modelos tienen sentido

| Propuesta | Veredicto | Motivo |
|---|---|---|
| INLA / SPDE Matérn, kriging de residuos | No para la métrica | Corrigen residuos a partir de residuos **observados** cerca; en test no hay ningún WRF observado. Útil solo para describir incertidumbre. |
| GNN (GraphSAGE / GAT) | No prioritario | La grilla es regular 70×35: una convolución ya es un GNN de vecindad fija. Sin estaciones irregulares no hay ventaja. |
| Clusters de terreno / regímenes | Como rasgo | Útil como entrada o como compuerta de mezcla, no como modelo aparte. |
| MoE | Sí, en versión liviana | Mezcla con pesos por variable y por hora (00 UTC distinta), aprendidos fuera de muestra. |
| Modelos fundacionales (Aurora, ClimaX, Prithvi WxC) | No | Piden niveles de presión y campos globales; aquí hay 4 variables de superficie en 17×13 y el cierre es mañana. |
| LightGBM por píxel | Como diversidad | Ya está en la familia de Hiroshi (RH, U, V). |
| CNN / U-Net residual con DEM | **Sí, es el núcleo** | Lo no lineal suma > +0,1 sobre el ridge; el viento exige detalle espacial. |

## 6. Plan derivado (por impacto/costo con cierre el 8 dic)

1. **Ventana t−3…t+3** en las redes de ambas familias y reentrenar las semillas (evidencia: §3).
2. **Pesos de mezcla por variable y hora** entre familias, con predicciones de los cortes A/B/C/S (§4).
3. **Adaptación a la estación para RH/T:** ponderar más junio en el entrenamiento final o un ajuste fino corto
   solo con junio; validar con el corte que entrena hasta el 1 jun y valida 16–30 jun (§1, §4).
4. **Viento:** U-Net con derivadas del DEM (pendiente, orientación) y más ancho; más semillas (§2, §4).
