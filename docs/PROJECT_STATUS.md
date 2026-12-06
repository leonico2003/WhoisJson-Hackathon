# Estado del proyecto

## Estado al 6 de diciembre de 2026

El notebook ejecuta la CNN residual compacta en la fase predeterminada `final`. La fase opcional `final_multisemilla` ajusta dos familias de CNN con las semillas 0, 17 y 42, y promedia sus predicciones con una regresión ridge sobre 48 componentes principales de GFS. Cada CNN aporta 1/9 y el ridge 1/3. Se conservó la configuración de semilla 0 por su menor coste y su resultado en la reserva histórica. La elección para Kaggle sigue abierta. [Reproducción, coste y precisión](DECISION_LOG.md#promedio-de-semillas-entrenamiento-final-y-paridad)

| Bloque de 2024 | Mapas puntuados | Dos CNN, semilla 0 + PCA48 | Seis CNN + PCA48 |
|---|---:|---:|---:|
| 16–31 de mayo · desarrollo | 119 | 0,35140 | 0,35281 |
| 1–15 de junio · desarrollo | 120 | 0,41468 | 0,41973 |
| 1–7 de marzo · épocas fijas | 54 | 0,28692 | 0,28840 |
| 16–30 de junio · reserva histórica | 112 | 0,35877 | 0,35797 |

El multisemilla mejoró en tres periodos y perdió 0,00081 en la reserva histórica. Marzo usó 288 horas previas de ajuste. Los dos cortes de desarrollo reutilizan checkpoints seleccionados en el mismo bloque y el de reserva ya tenía resultados conocidos. [RMSE por variable y sensibilidad al retirar días completos](../proposals/seed_ensemble/README.md)

- **Embeddings espaciales.** El PCA48 mejoró el promedio de dos CNN en los seis pares de desarrollo y en el 16–30 de abril a épocas fijas (0,20022 frente a 0,18441). Los armónicos pasaron de 48 a 240 características y quedaron como variante experimental. [Método y reproducción](DECISION_LOG.md#embeddings-meteorológicos-y-ensambles)
- **Calibración y variables físicas.** Los pesos de ridge por variable aprendidos en marzo perdieron los seis pares de mayo y junio. El déficit de presión de vapor y el abrigo a barlovento redujeron el error del viento, con una mejora media menor a 0,0001 en el score y aumentos del error en RH y T. Se conservaron pesos fijos y PCA48 como control. [Comparación](DECISION_LOG.md#optimización-de-variables-y-comprobaciones-temporales--6-de-diciembre-de-2026) · [Ablaciones físicas](../proposals/terrain_ridge/README.md)
- **Tendencias de una y dos horas.** Mejoraron los seis pares de desarrollo. En la comprobación del 1–15 de abril el score bajó de 0,14473 a 0,14335. La variante quedó experimental. [Reproducción](../proposals/temporal_embedding/README.md)

## Datos, métrica y entrenamiento

- Se auditaron los NPZ y la plantilla oficiales. Hay 2935 horas etiquetadas para ajuste y 792 horas de test para inferencia. GFS entra en una grilla de 17×13 (~27 km) y WRF sale en una de 70×35 (~3 km). Las variables en orden son RH (%), T (K), U y V (m/s). La fila 0 de GFS es el norte y la de WRF/DEM es el sur. El remapeo bilineal usa las coordenadas de los centros y conserva los signos de U/V. [Datos y geometría](research/PROJECT_CONTEXT.md)
- El score local es uno menos la media de los cuatro cocientes de RMSE del modelo respecto a la climatología WRF horaria. Se puntúan las horas UTC divisibles por tres. El exportador usa los 264 instantes y las 2450 celdas por instante de la plantilla, con sus IDs y orden originales. [Formulación](research/MATHEMATICAL_FORMULATION.md) · [Exportador](../train/cnn.py)
- El ajuste precede cronológicamente a cada evaluación. Normalización y climatologías se calculan solo con ajuste. Las ventanas usan `t−2`, `t−1` y `t` por timestamp UTC dentro del bloque. Si falta un retardo, se usa el mapa de `t`. El test de julio–agosto se utiliza para inferencia y auditoría del CSV. [Plan experimental](EXPERIMENTAL_PLAN.md) · [Ventanas compartidas](../app/windowing.py)
- La CNN compacta usa 32 canales internos, hora UTC codificada como seno/coseno, DEM y ocho mapas espaciales aprendidos. Predice una corrección sobre la climatología WRF más la anomalía GFS remapeada. Su configuración individual fija 54 132 parámetros, semilla 0, lote 32, AdamW, MSE normalizado y 18 épocas con el calendario OneCycle de 25. Los ajustes finales usan las 2935 horas disponibles. Los checkpoints conservan los pesos y las constantes de inferencia. [Arquitecturas](research/MODEL_ARCHITECTURES.md) · [Notebook](../train/submission_notebook.ipynb)

## Resultados y decisiones

Los scores de desarrollo corresponden a la mejor época de cada corrida y se promedian sobre las semillas 0, 17 y 42. Los dos cortes de desarrollo son 16–31 de mayo (1880 horas previas de ajuste, 119 mapas puntuados) y 1–15 de junio (2239 horas, 120 mapas). En la reserva de 16–30 de junio se fijaron las épocas antes de puntuar 112 mapas con 2599 horas previas de ajuste.

| Modelo | Desarrollo mayo | Desarrollo junio | Reserva junio · semilla 0 |
|---|---:|---:|---:|
| CNN compacta corregida | **0,31478** | **0,37913** | 0,32682 |
| CNN oficial adaptada | 0,31019 | 0,36575 | **0,33693** |

La compacta ganó los seis pares de desarrollo. Su margen cambió de signo al excluir días en dos semillas de mayo. En la reserva, la oficial obtuvo menor RMSE en RH, U y V, y la compacta obtuvo menor RMSE en T. La comparación de reserva quedó registrada después de fijar la configuración. Las métricas evalúan concordancia con WRF en el dominio del reto. [Resultados por semilla y variable](DECISION_LOG.md)

| Experimento | Resultado y decisión |
|---|---|
| E00 · referencias sin red | En junio, climatología WRF 0,0000, GFS bilineal −0,2315 y climatología + anomalía GFS 0,2478. |
| E01 / E03 · CNN y bases | En junio, semilla 0, la compacta corregida obtuvo 0,3766 frente a 0,3530 con climatología, 0,3174 con GFS bruto y 0,2702 con salida directa centrada. Se conservó la base corregida. |
| E02 · U-Net residual | Ganó 3 de 6 pares. Mejoró la media de ambos cortes y el signo varió entre semillas. Quedó como variante reproducible. |
| Dos o cuatro cabezas | Ganaron 2 de 6 y 1 de 6 pares, respectivamente. Se conservó una cabeza. |
| Pendientes del DEM y pérdida de viento | En junio, control 0,37913, pendientes 0,37467, pérdida de viento 0,38055 y ambas 0,37489. La mejora de la pérdida sola varió por semilla. Se conservó DEM con MSE y peso auxiliar 0. |
| RMSE normalizado | Ganó 3 de 6 pares. Se mantuvo MSE normalizado. |
| Viento proyectado sobre pendiente | Ganó 4 de 6 pares. La media cayó en mayo y el error medio de V subió en ambos cortes. El canal quedó experimental. |
| Historial temporal | Las diferencias explícitas de GFS mejoraron la referencia lineal en ambos cortes. La CNN con siete mapas ganó 1 de 6 pares. La entrega usa tres mapas. |
| Calibración escalar y ridge por celda | Ambas mejoraron la referencia sin red en mayo y junio. Ridge + CNN ganó 2 de 6 pares en desarrollo. En 1–15 de mayo con épocas fijas obtuvo 0,19950 frente a 0,19183 de la compacta. Quedó como variante reproducible. |
| Promedio fijo de CNN oficial y compacta | Superó a ambos componentes en los seis pares exploratorios y obtuvo 0,21124 en 1–15 de mayo con épocas fijas. Su posible adopción depende de las bases sobre ensambles. |

La revisión bibliográfica reúne 58 fichas y una bitácora de 421 resultados. El diseño AndesNet conserva hipótesis pendientes, entre ellas ConvLSTM, un encoder topográfico propio, pérdidas de gradiente y fusión adaptativa. [Registro experimental](DECISION_LOG.md) · [Propuestas reproducibles](../proposals/) · [Revisión bibliográfica](research/LITERATURE_REVIEW.md) · [Protocolo de búsqueda](research/SCOPING_PROTOCOL.md) · [Diseño AndesNet](research/ANDESNET_ARCHITECTURE.md)

## Reproducción y entrega

| Componente | Estado al 6 de diciembre |
|---|---|
| Código y pruebas | Entrenador PyTorch con fases `dev`, `holdout` y `final`, y módulo de entrenamiento para los ensambles. Notebook y producto comparten ventanas e inferencia. Pasaron las 24 pruebas de dimensiones, remapeo, pérdidas, calibración, checkpoints y formato del CSV. |
| Corridas locales | Hay un checkpoint de la compacta, uno del control de semilla 0 y dos corridas multisemilla independientes (CLI y notebook). Cada salida documentada tiene `model.pt`, `submission.csv` y `results.json`. Los registros contienen fechas, versiones, configuración y hashes. El campo automático de commit quedó vacío. [Inventario y huellas](../models/README.md) |
| Validación de los CSV | Los cuatro archivos coinciden con la plantilla en las columnas `id,RH,T,U,V` y en los 646 800 IDs únicos en el mismo orden. Las predicciones son finitas. En CUDA, la app reproduce cada CSV multisemilla con su checkpoint. Los CSV de las dos corridas multisemilla difieren entre sí en 2846 filas, con diferencia absoluta máxima de 0,001. |
| Notebook y entorno | Se ejecutaron localmente las celdas de `final_multisemilla`. El archivo versionado conserva las salidas de la compacta del 27 de noviembre. Queda por ejecutar el notebook de principio a fin en Kaggle o Colab con la variante elegida. El entorno registrado fue Python 3.12.10, NumPy 2.5.5, pandas 3.1.1, PyTorch 2.11.0+cu128 y CUDA 12.8 en RTX 4070 Laptop. `requirements.txt` declara versiones mínimas. |
| Producto | CLI de temperatura mínima y zonas con T < 0 °C. Admite el checkpoint compacto o el del ensamble mediante `--pesos`. Se verificó el cálculo de alerta con entradas locales. La mediana para un lote de 24 ventanas preparadas fue 8,09 ms con el multisemilla y 2,93 ms con el ensamble de semilla 0 en RTX 4070 Laptop, con pesos cargados. Quedan pendientes la descarga real de Open-Meteo, el PNG con Matplotlib y la validación con observaciones. [Reporte](../REPORTE_PRODUCTO.md) |
| Repositorio y pesos | `b7d781e` (`Avance 1`) es el último commit local revisado y la referencia local `origin/main` apunta al mismo commit. Los avances posteriores están en el árbol de trabajo. Falta elegir y distribuir un checkpoint o añadir su enlace. Los datos de competencia, salidas de corridas, entorno y cachés están excluidos de Git. |
| Entrega | Confirmar las reglas sobre ensambles, elegir la corrida, registrar el envío y el score de Kaggle, completar integrantes y enlace al pitch, y cerrar la demo con el público acordado. |

Desde la raíz se puede reproducir la configuración fijada y probar el producto con pesos, además de ejecutar las pruebas existentes. La carpeta `runs/entrega` debe ser nueva. [Instalación y datos](../README.md) · [Reporte del producto](../REPORTE_PRODUCTO.md)

```bash
python -m unittest -v train.test_cnn proposals.residual_unet.test_model proposals.grouped_heads.test_model proposals.spatial_ridge.test_model proposals.weather_embedding.test_model proposals.calibrated_ensemble.test_calibration proposals.terrain_ridge.test_model proposals.temporal_embedding.test_model
python -m train.cnn --phase final --epochs 18 --schedule-epochs 25 --output runs/entrega
python -m app.ejemplo_producto --pesos runs/entrega/model.pt
```
