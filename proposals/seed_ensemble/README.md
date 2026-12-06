# Promedio de inicializaciones de las dos CNN

Se entrenan una CNN compacta y una CNN oficial con cada una de las semillas 0, 17 y 42. Para cada semilla se construye el ensamble de control con las dos CNN y un ridge de 48 componentes principales, a partes iguales. Se promedian en unidades físicas los tres mapas de los controles, usando la misma regresión en los tres. Cada CNN aporta 1/9 y el ridge aporta 1/3. El coste por mapa pasa de dos a seis inferencias convolucionales y se puede reutilizar la predicción de ridge.

La comparación principal usa el ensamble anterior de semilla 0 sobre los mismos mapas. Se registra también la media de los tres scores individuales. Por la convexidad del RMSE, el score al promediar predicciones alcanza como mínimo la media de los scores cuando todos comparten etiquetas y denominadores. El contraste con la semilla 0 y con la mejor semilla del bloque permite medir si hay una ventaja práctica.

En desarrollo se emplean los checkpoints de mayo y junio que seleccionaron su época en su bloque respectivo. Para marzo y la segunda mitad de junio se fijaron antes de puntuar 18 épocas para la compacta y 21 para la oficial, con calendario de 25. Cada ajuste usa solo fechas anteriores al inicio de su evaluación. El 1–7 de marzo aporta la comprobación nueva y el 16–30 de junio es una reserva histórica que el proyecto ya había analizado. El test de julio y agosto queda fuera de esta comparación.

## Scores locales

| Bloque de 2024 | Horas de ajuste | Mapas puntuados | Control semilla 0 | Media de tres scores | Score del promedio de predicciones | Menor mejora frente a semilla 0 al excluir un día |
|---|---:|---:|---:|---:|---:|---:|
| 16–31 mayo, desarrollo | 1880 | 119 | 0,35140 | 0,34865 | 0,35281 | +0,00100 |
| 1–15 junio, desarrollo | 2239 | 120 | 0,41468 | 0,41486 | 0,41973 | +0,00462 |
| 1–7 marzo, confirmación | 288 | 54 | 0,28692 | 0,28667 | 0,28840 | +0,00093 |
| 16–30 junio, reserva histórica | 2599 | 112 | 0,35877 | 0,35456 | 0,35797 | −0,00138 |

| RMSE del promedio de predicciones | RH (pp) | T (K) | U (m/s) | V (m/s) |
|---|---:|---:|---:|---:|
| 16–31 mayo | 9,0475 | 0,8346 | 1,5881 | 1,3872 |
| 1–15 junio | 9,1565 | 0,8915 | 1,5936 | 1,4416 |
| 1–7 marzo | 7,1218 | 0,8116 | 1,6109 | 1,4265 |
| 16–30 junio | 9,4085 | 0,8969 | 1,6500 | 1,5596 |

En marzo, el promedio mejoró sobre la semilla 0 en T, U y V. El RMSE de RH pasó de 7,0844 a 7,1218 pp. El corto historial previo de 288 horas condiciona la interpretación de ese bloque.

En la reserva histórica el promedio superó las semillas 17 y 42. Quedó 0,00081 por debajo de la semilla 0 y esa diferencia conservó su signo al retirar cualquier día (−0,00138 a −0,00016). La mayor pérdida relativa provino de V, cuyo RMSE pasó de 1,5537 a 1,5596 m/s. El balance frente a la configuración anterior es favorable en tres de los cuatro periodos.

## Reproducción

Desde la raíz, usar un directorio nuevo. Los checkpoints históricos de desarrollo se reutilizan tras verificar fechas y huellas de los datos y pesos. Si faltan, el comparador entrena las CNN.

```bash
python -m proposals.seed_ensemble.compare --device cuda --output runs/repro-seed-ensemble
```

El JSON registra los RMSE en unidades físicas y normalizados por variable, scores de cada semilla, score de la predicción media, sensibilidad al excluir días completos, fechas, hashes y entorno de ejecución. [Comparador](compare.py) · Resultados locales (`runs/seed-ensemble-v1/comparison.json`)
