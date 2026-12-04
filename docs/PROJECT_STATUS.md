# Estado del proyecto · 4 de diciembre de 2026

La configuración seleccionada en desarrollo y fijada en el notebook es la **CNN residual compacta de una cabeza**. La corrida de entrega local generó `model.pt` y un `submission.csv` de **646 800 filas**. El producto puede cargar ese checkpoint para elaborar mapas de temperatura mínima y posibles heladas. Quedan pendientes la publicación de los pesos de entrega, el registro del resultado en Kaggle y el cierre de la demo.

## Datos, métrica y entrenamiento

- Se auditaron los NPZ y la plantilla oficiales. Hay 2935 horas etiquetadas para ajuste y 792 horas de test para inferencia. GFS entra en una grilla de 17×13 (~27 km) y WRF sale en una de 70×35 (~3 km). Las variables en orden son RH (%), T (K), U y V (m/s). La fila 0 de GFS es el norte y la de WRF/DEM es el sur. El remapeo bilineal usa las coordenadas de los centros y conserva los signos de U/V. [Datos y geometría](research/PROJECT_CONTEXT.md)
- El score local es uno menos la media de los cuatro cocientes de RMSE del modelo respecto a la climatología WRF horaria. Se puntúan las horas UTC divisibles por tres. El exportador usa los 264 instantes y las 2450 celdas por instante de la plantilla, con sus IDs y orden originales. [Formulación](research/MATHEMATICAL_FORMULATION.md) · [Exportador](../train/cnn.py)
- El ajuste precede cronológicamente a cada evaluación. Normalización y climatologías se calculan solo con ajuste. Las ventanas usan `t−2`, `t−1` y `t` por timestamp UTC dentro del bloque. Si falta un retardo, se usa el mapa de `t`. El test de julio–agosto se utiliza para inferencia y auditoría del CSV. [Plan experimental](EXPERIMENTAL_PLAN.md) · [Ventanas compartidas](../app/windowing.py)
- La CNN usa 32 canales internos, hora UTC codificada como seno/coseno, DEM y ocho mapas espaciales aprendidos. Predice una corrección sobre la climatología WRF más la anomalía GFS remapeada. La entrega fija 54 132 parámetros, semilla 0, lote 32, AdamW, MSE normalizado y 18 épocas con el calendario OneCycle de 25. El ajuste final usa las 2935 horas disponibles. El checkpoint conserva los pesos y las constantes necesarias para inferencia. [Arquitecturas](research/MODEL_ARCHITECTURES.md) · [Notebook](../train/submission_notebook.ipynb)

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

La revisión bibliográfica y el protocolo de búsqueda documentan hipótesis pendientes, entre ellas ConvLSTM, un encoder topográfico propio, pérdidas de gradiente y fusión adaptativa. [Registro experimental](DECISION_LOG.md) · [Propuestas reproducibles](../proposals/) · [Revisión bibliográfica](research/LITERATURE_REVIEW.md) · [Protocolo de búsqueda](research/SCOPING_PROTOCOL.md) · [Diseño AndesNet](research/ANDESNET_ARCHITECTURE.md)

## Reproducción y entrega

| Componente | Estado al 4 de diciembre |
|---|---|
| Código y pruebas | Entrenador PyTorch con fases `dev`, `holdout` y `final`. Notebook y producto comparten ventanas e inferencia. Pasaron las 15 pruebas existentes de dimensiones, remapeo, pérdidas, checkpoints y formato del CSV. |
| Corrida local de entrega | `runs/cnn-20261127-134849-593122/selected/` contiene `model.pt` (1 277 176 bytes), `submission.csv` y `results.json`. El registro identifica 2935 horas de ajuste, versiones, configuración y hashes. El campo de commit automático de esta corrida quedó vacío. |
| Validación del CSV | Se comprobó el orden de los 646 800 IDs únicos, las cinco columnas y la finitud. Se volvió a cargar el checkpoint mediante la app con las primeras 32 horas de entrada. Las 26 950 filas puntuables coincidieron a tres decimales en CUDA. La diferencia máxima tras redondeo en CPU fue 0,001. |
| Notebook y entorno | El notebook conserva la salida de la ejecución local del 27 de noviembre. Las huellas del entrenador y del modelo cambiaron con las ablaciones posteriores. La revisión recargó el checkpoint con el código actual. Queda por ejecutar el notebook actual de principio a fin en Kaggle o Colab. El entorno registrado fue Python 3.12.10, NumPy 2.5.5, pandas 3.1.1, PyTorch 2.11.0+cu128 y CUDA 12.8 en RTX 4070 Laptop. `requirements.txt` usa versiones mínimas. |
| Producto | CLI de mapas de mínima y zonas con T < 0 °C. Con `--pesos` usa la CNN y sin ese argumento usa el cálculo de la plantilla. Se verificó el cálculo de alerta con entradas locales. La inferencia de 24 ventanas preparadas tomó 1,78 ms de mediana con el modelo cargado en RTX 4070 Laptop, sin incluir descarga, preparación ni renderizado. La generación del PNG quedó pendiente porque el intérprete local carece de Matplotlib. También quedan pendientes la descarga real de Open-Meteo y la validación con observaciones. |
| Repositorio y pesos | La referencia local `origin/main` y `main` apuntaban a `0831842` al inicio de la revisión. Los avances estaban en el árbol de trabajo. `models/` conserva su guía. Falta colocar allí el checkpoint elegido o dejar el enlace de distribución. `data/`, `runs/`, `.venv/`, cachés, CSV y configuraciones de credenciales están cubiertos por `.gitignore`. |
| Entregables del equipo | Completar integrantes y enlace al pitch en el README y en el reporte, acordar el público definitivo del producto y cerrar la demo. El repositorio carece de constancia de envío o score público propio en Kaggle. Las condiciones completas del reto, incluidas las relativas a ensambles, siguen pendientes de confirmación. |

Desde la raíz se puede reproducir la configuración fijada y probar el producto con pesos, además de ejecutar las pruebas existentes. La carpeta `runs/entrega` debe ser nueva. [Instalación y datos](../README.md) · [Reporte del producto](../REPORTE_PRODUCTO.md)

```bash
python -m unittest -v train.test_cnn proposals.residual_unet.test_model proposals.grouped_heads.test_model proposals.spatial_ridge.test_model
python -m train.cnn --phase final --epochs 18 --schedule-epochs 25 --output runs/entrega
python -m app.ejemplo_producto --pesos runs/entrega/model.pt
```
