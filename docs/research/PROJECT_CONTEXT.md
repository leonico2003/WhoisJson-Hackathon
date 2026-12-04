# Diagnóstico del dataset · Hackathon IA PUCP 2026

**Decisión del 27 de noviembre de 2026.** La primera comparación será entre la CNN oficial y una CNN compacta que corrige las anomalías GFS sobre una climatología WRF horaria. En desarrollo, esta última referencia ya alcanza 0,2478 por aritmética, antes de añadir una red. El viento V apenas mejora respecto a climatología. El [plan experimental](../EXPERIMENTAL_PLAN.md) reserva la segunda mitad de junio para una evaluación independiente.

La comparación posterior y el resultado de la reserva están en el [estado del proyecto](../PROJECT_STATUS.md#resultados-y-decisiones).

## Qué contienen los archivos locales

Inspección completa de cabeceras, finitud, ejes y tiempos de los NPZ. El README y el starter definen unidades y semántica. Los objetivos son simulaciones WRF para la Cordillera Blanca y alrededores. La evaluación mide concordancia con esa simulación.

| Archivo | Contenido observado | Cobertura y uso |
|---|---|---|
| `train.npz` | `X` float32 (2935,17,13,4), `Y` float32 (2935,70,35,4), `times` Unicode de 10 caracteres (2935,) | 18 feb 00–30 jun 23 UTC de 2024. 13 interrupciones interiores, 281 horas ausentes, 121 horas ausentes en la mayor. |
| `test.npz` | `X` float32 (792,17,13,4), `times` Unicode (792,) | 2 jul 00–4 ago 23 UTC. Una interrupción de 24 horas. Uso limitado a auditoría del contrato e inferencia final. |
| `static.npz` | `dem` float32 (70,35), `wrf_lats` (70,), `wrf_lons` (35,), `gfs_lats` (17,), `gfs_lons` (13,), ejes float32. `vars` Unicode (4,) | DEM entre 115,27 y 5781,83 m. El relieve está en la orientación de Y. |
| `sample_submission.csv` | `id,RH,T,U,V`, 646 800 IDs distintos | 264 horas × 2450 celdas. Todas las horas de test con hora UTC divisible por tres. |

Los timestamps están ordenados, son únicos dentro de cada archivo y usan `YYYYMMDDHH`. Los NPZ contienen horas válidas sin metadatos de inicialización, plazo de pronóstico o identificador de evento. Las particiones se definen por fecha. Los campos numéricos inspeccionados son finitos y los archivos carecen de máscara explícita. La finitud por sí sola no certifica la calidad meteorológica.

| Canal en disco y en el CSV | Unidades | Mín.–máx. X train | Mín.–máx. Y train |
|---|---|---:|---:|
| 0 · RH | % | 10–100 | 0–100 |
| 1 · T | K | 263,55–308,85 | 259,14–302,42 |
| 2 · U | m/s | −8,09–9,03 | −19,81–26,89 |
| 3 · V | m/s | −6,99–10,59 | −17,61–17,47 |

Conservar los canales firmados de viento. Invertir el orden de las filas al remapear un campo conserva el signo de V. La base de componentes y la proyección nativa de WRF requerirían los metadatos de producción para justificar una rotación adicional. Un recorte de RH a [0,100] se puede validar como posprocesado por separado.

## Geometría y ventanas

| Eje | GFS · primer y último centro | WRF · primer y último centro |
|---|---|---|
| Latitud (°) | −7,25 → −11,25 | −10,2642 → −8,4031 |
| Longitud (°) | −79 → −76 | −78,0330 → −77,1036 |

El dominio WRF está contenido en el GFS. Los 2450 centros se interpolan dentro de los límites. El paso GFS es 0,25° y el paso WRF ronda 0,027° por eje. Una ampliación de la imagen completa desplazaría los valles. El encoder puede aprovechar la información atmosférica fuera del dominio WRF antes de remapear las características. Las derivadas del DEM requieren distancias en metros. El archivo estático solo contiene elevación fina, por lo que un DEM suavizado sería una aproximación explícita a otra escala.

El código de `windows` en el starter busca cada retardo por timestamp y sustituye cada hora ausente por X(t). En el producto de la plantilla inicial, `make_windows` usaba posiciones de fila y podía saltar al día anterior a un hueco. El entrenador y el producto actuales usan el mismo operador de búsqueda por timestamp dentro de cada bloque. [Starter](../../train/starter_notebook.ipynb) · [Ventanas compartidas](../../app/windowing.py)

## Referencias numéricas sin entrenamiento de red

Medias horarias por píxel calculadas con las **2239 horas anteriores al 1 de junio**. Evaluación en los ocho horarios de Kaggle del 1 al 15 de junio, 120 mapas y 294 000 puntos por variable. RMSE en unidades físicas. La referencia corregida suma a la climatología WRF la anomalía GFS de la hora actual, interpolada bilinealmente. La [formulación](MATHEMATICAL_FORMULATION.md) define los términos.

| Predicción | RH (puntos %) | T (K) | U (m/s) | V (m/s) | Score local ↑ |
|---|---:|---:|---:|---:|---:|
| Climatología WRF horaria | 28,920 | 1,961 | 2,197 | 1,748 | 0,0000 |
| GFS bilineal | 17,372 | 3,580 | 2,501 | 2,380 | −0,2315 |
| Climatología WRF + anomalía GFS bilineal | 15,249 | 1,265 | 1,913 | 1,688 | **0,2478** |

El GFS bruto aporta señal de RH, pero su RMSE de temperatura supera al de la climatología en 1,62 K. Corregir el ciclo diario recupera buena parte de esa diferencia. La referencia corregida reduce el RMSE de V solo un 3,4 % frente a climatología, por lo que las primeras ablaciones de terreno se diseñaron para medir también su contribución a U y V. El ≈0,40 de la plantilla es una cifra orientativa de los organizadores en otro protocolo. [Evaluación posterior en reserva](../PROJECT_STATUS.md#resultados-y-decisiones)

## Recursos, reglas y procedencia

- GPU detectada por `nvidia-smi`: NVIDIA GeForce RTX 4070 Laptop, 8188 MiB totales, controlador 617.42. Antes del primer entrenamiento se medirá el pico real de VRAM y se probará PyTorch con CUDA. `python` y `py` no estaban en el PATH de esta sesión. Kaggle T4 y Colab son alternativas contempladas en el starter.
- El README restringe entrenamiento y submission a los archivos de la competencia. Open-Meteo corresponde al producto. La entrega pide `train/submission_notebook.ipynb` reproducible, pesos finales y uso de esos mismos pesos en la app. Bases completas, licencia de redistribución, cuotas y partición pública/privada no se pudieron verificar en los archivos ni en la página consultada. [README oficial](../../README.md) · [Competencia](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026) · [Reglas de Kaggle](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/rules)
- Para el producto, los mapas servirán para apoyar decisiones en la región. La incertidumbre frente a observaciones de superficie requiere una evaluación propia antes de atribuir precisión operativa a una alerta.

### Huellas SHA-256 del 27 de noviembre

| Archivo | SHA-256 |
|---|---|
| train.npz | `f5120b7a7cf5661e8e4143a726f2d22d13905d11d878afb60c8ff5cd02444844` |
| test.npz | `97894492e5caae72e45b09f0d4d8bd87e03c12e5029f33d276b353870aa5c0bd` |
| static.npz | `0e181ff372a9a33fdbbcede81da6ddd2da8208f15b94594d78d3f10464852165` |
| sample_submission.csv | `507d20c815b09f253b43696dc611312355672f1552d2b313e940b32f7f0ca6a7` |
