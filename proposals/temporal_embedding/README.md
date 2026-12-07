# Tendencias temporales en la regresión sobre GFS

La regresión añade 96 predictores a los 48 componentes principales del modelo meteorológico anterior. Para cada retardo de una y dos horas se proyecta la diferencia entre los campos GFS actuales y pasados sobre la misma base espacial que usan las anomalías instantáneas. Las diferencias emplean campos en unidades físicas, se dividen por la escala de cada canal y después por la RMS de cada cambio proyectado. Se estiman la climatología, las escalas, la proyección y los coeficientes ridge con horas anteriores al bloque de evaluación. La penalización sigue siendo 0,05 sobre error cuadrático medio.

La grilla GFS contiene 17×13 centros. La corrección regresada para cada canal y celda WRF se suma a la climatología WRF horaria más la anomalía GFS actual remapeada por coordenadas. Se conservan los tres mapas en la entrada del producto y la salida de 70×35 con canales RH/T/U/V. El modelo comparte el operador de ventanas del entrenador y del producto. Una hora ausente aporta una diferencia de cero porque se sustituye por la observación actual.

| Score local | 16–31 mayo | 1–15 junio |
|---|---:|---:|
| Ridge con 48 modos | 0,29456 | 0,36800 |
| Ridge con 48 modos y dos tendencias | 0,29704 | 0,36957 |
| Dos CNN + ridge con 48 modos | 0,34865 | 0,41486 |
| Dos CNN + ridge con 48 modos y dos tendencias | 0,35126 | 0,41726 |

Los ensambles promedian en unidades físicas la CNN compacta, la CNN oficial adaptada y una regresión a partes iguales. Los scores reportados son medias de tres semillas emparejadas para las CNN (0, 17 y 42). El ridge es determinista y se ajusta una vez por partición. El cambio mejoró los seis pares y el score conservó ventaja al retirar un día en cada comparación. La menor ventaja al excluir un día fue 0,00221 en mayo y 0,00217 en junio.

| RMSE del ensamble | RH (pp) | T (K) | U (m/s) | V (m/s) |
|---|---:|---:|---:|---:|
| Mayo, 48 modos | 9,115 | 0,841 | 1,596 | 1,396 |
| Mayo, con tendencias | 9,029 | 0,838 | 1,591 | 1,394 |
| Junio, 48 modos | 9,315 | 0,899 | 1,604 | 1,451 |
| Junio, con tendencias | 9,291 | 0,892 | 1,600 | 1,446 |

Desde la raíz, usar un directorio de salida nuevo para cada comparación.

```bash
python -m proposals.temporal_embedding.compare --output runs/repro-temporal-dev --device cuda
python -m unittest -v proposals.temporal_embedding.test_model
```

La opción `--period INICIO FIN` evalúa otro tramo contiguo con timestamps UTC `YYYYMMDDHH` y fin exclusivo. En un corte adicional se fijan 18 épocas para la compacta y 21 para la oficial, con calendario de 25 y semilla configurable mediante `--seeds`. El JSON registra las fechas, las huellas de los checkpoints, datos y fuentes, el score total, los RMSE por variable y los scores al excluir días. Corrida de desarrollo local (`runs/temporal-embedding-dev-v1/comparison.json`)
