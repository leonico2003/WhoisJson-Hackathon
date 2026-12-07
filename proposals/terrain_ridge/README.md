# VPD y abrigo a barlovento en el ensamble PCA48

Se entrenó una regresión por celda para corregir los residuos de la regresión PCA48. La corrección usa los campos GFS remapeados de la hora actual y la rapidez horizontal como control. Cada predictor se centra por hora UTC y celda con los datos de ajuste. La penalización ridge de 0,25 se aplica tras escalar cada característica por su RMS regional. El ensamble combina la predicción corregida con las dos CNN a pesos iguales.

- El déficit de presión de vapor se calcula en la malla GFS con temperatura en °C, presión de saturación sobre agua líquida y humedad relativa en porcentaje, antes del remapeo. Las unidades son kPa. [Ecuación y convención](../../docs/research/LITERATURE_REVIEW.md)
- Para el abrigo se calcula la máxima pendiente positiva hacia terreno vecino en cada uno de ocho sectores del DEM y hasta 15 km de distancia. La componente U/V remapeada elige el sector de procedencia. El predictor es la pendiente por la rapidez en m/s, con valor cero por debajo de 1 m/s. En los bordes se usan los vecinos disponibles y un sector vacío toma valor cero. [Referencia para la dependencia direccional del abrigo](https://doi.org/10.1175/JHM-D-16-0054.1)

| Tercer miembro | Score ensamble 16–31 mayo | Score ensamble 1–15 junio |
|---|---:|---:|
| PCA48 del ensamble anterior | 0,348651 | 0,414856 |
| PCA48 + corrector local | 0,348621 | 0,414860 |
| Corrector local con VPD | 0,348688 | 0,414868 |
| Corrector local con abrigo | 0,348660 | 0,414917 |
| Corrector local con ambos derivados | 0,348728 | 0,414924 |

Fechas de 2024, medias de las semillas 0, 17 y 42 de las CNN. Las dos referencias lineales y sus derivados son deterministas. El ensayo combinado empeoró frente al ensamble anterior en una semilla de cada bloque. En ambos bloques la diferencia mínima frente al control al retirar un día fue negativa. En junio el RMSE medio con ambos derivados pasó de 1,6045 a 1,6018 m/s en U, y de 1,4505 a 1,4475 m/s en V. En RH pasó de 9,315 a 9,322 puntos porcentuales, y en T de 0,8993 a 0,9040 K. El análisis por canal sugiere como hipótesis usar solo las componentes corregidas de viento. La recombinación retrospectiva da 0,349139 en mayo y 0,415587 en junio.

Para repetir la evaluación se requieren los checkpoints y JSON de desarrollo de `proposals.weather_embedding.compare` para las tres semillas en `runs/weather-embedding-dev-v2-s{semilla}/`. Se comprueba la identidad de las fechas y los datos de ajuste y se contrasta el score del control reproducido en cada semilla. Los archivos usados para ajustar son `train.npz` y `static.npz`. El directorio de salida debe ser nuevo. [Comandos para generar los controles](../../docs/DECISION_LOG.md#optimización-de-variables-y-comprobaciones-temporales--6-de-diciembre-de-2026)

```bash
python -m unittest proposals.terrain_ridge.test_model
python -m proposals.terrain_ridge.compare --device cuda --output runs/terrain-ridge-repro
```
