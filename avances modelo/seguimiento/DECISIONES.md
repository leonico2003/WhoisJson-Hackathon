# Decisiones de los experimentos

## D-006 · 2026-12-07 · resultado experimental

Se probó la ampliación de ventana solicitada en CNN-192 de Joaquín. Los cuatro ajustes usaron semilla 0, 18 épocas y pesos EMA. Se construyeron ventanas independientes para ajuste y evaluación en cada corte. Con los denominadores de la competencia, la ventana centrada cambió el score en −0,00376 en H1 (238 mapas) y +0,00129 en H2 (256 mapas). Se conserva el control causal. RH mejoró en ambos cortes y V empeoró en ambos. El uso de la ventana centrada solo para RH requiere confirmación independiente antes de modificar la entrega.

Para reproducir la prueba en una carpeta nueva se ejecuta `python -m "avances modelo.experimentos.gpu_sweep.ventana_cnn192" --data data --salida runs/ventana-cnn192-h1-h2-s0`. El script guarda las predicciones por hora de cada variante y los RMSE en unidades físicas. [Registro](experimentos.csv)

## D-007 · 2026-12-07 · resultado experimental

Se reconstruyeron Hiroshi y Joaquín con etiquetas anteriores al corte y se mantuvo la mezcla exterior 50/50. La variante cambia las ocho CNN-192 ordinarias de Joaquín, que pesan en conjunto 1/6 del pronóstico. Se mantuvieron sus ocho CNN globales, la ridge y los mismos campos de Hiroshi en las tres comparaciones. Para trasladar la receta de Hiroshi a cada fecha se usaron tres bloques internos de días con embargo de 48 horas, los últimos 61 días calendario para el sesgo por celda y las tres semillas entrenadas por separado.

| Ventana de CNN-192 | H1 (238 mapas) | H2 (256 mapas) | Media de cortes | Cambio medio |
|---|---:|---:|---:|---:|
| Causal | 0,460266 | 0,480530 | 0,470398 | — |
| Centrada, cuatro variables | 0,460103 | 0,481747 | 0,470925 | +0,000527 |
| Centrada solo para RH | 0,460259 | 0,481039 | 0,470649 | +0,000251 |

En H2, la ventana centrada redujo el RMSE de las cuatro variables. En H1 solo mejoró U. Al retirar sucesivamente bloques de siete días, la diferencia de la variante de cuatro variables siguió siendo negativa en H1 y positiva en H2. La prueba respalda medir esa variante en un tercer período antes de promoverla. El score público registrado sigue siendo 0,51211.

Para reproducir la medición se ejecuta `python -m "avances modelo.experimentos.gpu_sweep.mezcla_ventana" --data data --salida runs/mezcla-ventana-h1-h2-v1`. Cada subcarpeta contiene las predicciones, las horas puntuadas y `resultados.json`. Usar una carpeta nueva al cambiar datos o receta. [Registro](experimentos.csv)

## D-008 · 2026-12-07 · resultado experimental

Se probó una CNN residual de viento sobre la mezcla causal de Hiroshi y Joaquín. La CNN usa U/V de la mezcla, U/V y rapidez del GFS, el DEM y la hora. Predice una corrección paralela y otra perpendicular al viento GFS y las convierte a U/V. La ablación agrega cuatro rasgos de abrigo a barlovento y sotavento a 6 y 15 km. Ambas variantes promedian las mismas tres semillas con 20 épocas cada una.

El primer ajuste usa los 119 mapas de la primera mitad de H1 para evaluar sus 119 mapas posteriores, del 13 al 27 de mayo. El segundo usa los 238 mapas de H1 para evaluar los 256 de H2, del 28 de mayo al 30 de junio. Las predicciones de la mezcla se reconstruyeron con las salidas históricas fuera de muestra de D-007 y se verificaron contra sus puntuaciones archivadas.

| Variante | H1 tardío | H2 | Cambio H2 |
|---|---:|---:|---:|
| Mezcla causal | 0,415288 | 0,480530 | — |
| CNN residual | 0,422029 | 0,468688 | −0,011842 |
| CNN residual con relieve direccional | 0,423786 | 0,465399 | −0,015131 |

Se mantiene la mezcla causal. En H2 ambas variantes aumentaron el RMSE de U y V y perdieron en los tramos de +2 a +15 y de +16 a +35 días desde el corte de los modelos base. El relieve direccional aportó en H1 tardío y perdió esa ventaja en H2. Los resultados son locales.

Se reproduce con `python -m "avances modelo.experimentos.gpu_sweep.especialista_viento" --salida runs/especialista-viento-h1-h2-v1`, usando una carpeta de salida nueva y las predicciones históricas de D-007. [Registro](experimentos.csv)

## D-009 · 2026-12-07 · resultado exploratorio

Se evaluó sumar un 25 % de U y V del GFS remapeado por interpolación bilineal a un 75 % del viento de la mezcla, solo a las 00 UTC. El ajuste se aplicó con peso fijo tanto a la mezcla causal como a la mezcla centrada de D-007. Había 30 mapas de esa hora en H1 y 32 en H2. La mezcla causal con el ajuste ganó +0,000356 y +0,000691 en los dos cortes. La mezcla centrada con el ajuste ganó +0,000198 y +0,001925 frente al control causal. La confirmación requiere un tercer período. El informe local está en `runs/ajuste-gfs-00utc-h1-h2/resultados.json`.

También se comprobó un filtro temporal de anomalías con pesos 10 %, 80 % y 10 % sobre las horas t−3, t y t+3. Las climatologías se estimaron con las fechas de ajuste respectivas. Cuando faltó un vecino se conservó la predicción original. En H2 perdió 0,003074 aplicado a las cuatro variables y 0,001503 aplicado a RH y T. [Registro](experimentos.csv)

## D-010 · 2026-12-07 · especialista topográfico de temperatura

Prueba solicitada por el usuario. Se estimó el residual térmico de GFS con el desnivel respecto al DEM suavizado a escala de 27 km y la hora UTC. La segunda variante ponderó vecinos por distancia, elevación y orientación. Con un peso fijo de 10 % para la temperatura, la primera perdió 0,007291 en H1 y 0,006159 en H2. La segunda perdió 0,003735 y 0,002648. El peso convexo que minimiza retrospectivamente el RMSE térmico fue cero en ambos cortes y variantes. Se conserva la mezcla vigente. Resultado experimental local.

Reproducción con las predicciones de D-007 y el comando `python -m "avances modelo.experimentos.gpu_sweep.temperatura_topografica" --salida runs/temperatura-topografica-h1-h2`.

## D-011 · 2026-12-07 · salida polar en CNN-192

Experimento solicitado por el usuario. Se entrenó con semilla 0 y 18 épocas en H1 y H2. La CNN polar aumenta el RMSE de U y V en ambos cortes. Sustituir un miembro produjo cambios de score de -0,000095 y -0,000003. Se conserva la mezcla de referencia. Reproducción con `python -m "avances modelo.experimentos.gpu_sweep.viento_polar" --salida runs/viento-polar-s0-ema`.

## D-012 · 2026-12-07 · ponderación adaptativa del viento GFS

Prueba solicitada por el usuario. Con ocho pesos por hora UTC y contracción hacia la regla fija, el score ganó 0,000256 en H1 tardío y 0,000394 en H2 frente a esa regla. Con tres grupos adicionales de rapidez por hora, las ganancias fueron 0,000447 y 0,000042. La variante horaria queda como candidata para validación independiente. Ajuste con H1 temprano para H1 tardío y H1 completo para H2. Reproducción con `python -m "avances modelo.experimentos.gpu_sweep.peso_gfs_viento" --salida runs/peso-gfs-viento-h1-h2`.

## D-013 · 2026-12-07 · corrección de sesgo de viento por hora y relieve

Se estimaron por separado los sesgos aditivos de U y V tras la ponderación GFS de D-012. Se probaron ocho correcciones horarias y ocho por cada uno de tres terciles de variabilidad de elevación en ventanas de 9 × 9 celdas. La corrección por relieve se acercó a la horaria con igual ponderación. Cada ajuste usó únicamente mapas anteriores a la evaluación. La corrección horaria cambió el score en +0,000105 y −0,000246. La corrección con relieve cambió el score en +0,000890 y −0,000780. Se mantiene D-012 como candidata. Reproducción con `python -m "avances modelo.experimentos.gpu_sweep.sesgo_viento_relieve" --salida runs/sesgo-viento-relieve-h1-h2`.

## D-014 · 2026-12-07 · especialista de detalle local del viento

Experimento solicitado por el usuario. Una CNN de 32 canales con ventana GFS causal y rasgos topográficos estima U y V respecto del promedio de cada tesela de 9 × 9 celdas. El promedio de tres semillas entrenadas durante 12 épocas aporta un 10 % del detalle a D-012. Ganó 0,000287 en H1 tardío y perdió 0,000097 en H2 frente al peso horario sin especialista. El CSV experimental de 646800 filas se generó localmente sobre la mezcla causal reconstruida, con el especialista entrenado en las 2935 horas y el peso GFS calibrado en los 494 mapas históricos de H1 y H2.

La mezcla causal se reconstruyó con el conjunto Joaquín original, los pesos Hiroshi y el banco de análogos oficial. El script de reproducción es `python -m "avances modelo.experimentos.gpu_sweep.detalle_viento" --base runs/detalle-viento-base-causal/submission.csv --salida runs/detalle-viento-local-v1`.

## D-015 · 2026-12-07 · humedad media por mapa en la CNN-192

Prueba solicitada por el usuario. Se añadió a la MSE normalizada un término de peso 0,25 para el error cuadrático en la media espacial de RH de cada mapa. Semilla 0 y 18 épocas. En la mezcla causal completa, sustituir el miembro cambió el score en +0,000007 (H1) y −0,000055 (H2). En los 184 mapas del 31 de marzo al 22 de abril, la CNN sola redujo el RMSE de humedad media de 2,880 a 2,449 puntos pero aumentó el RMSE de RH por celda de 7,760 a 7,848 y perdió 0,011994 de score. Se conserva el control. Reproducción con `python -m "avances modelo.experimentos.gpu_sweep.humedad_media" --salida runs/humedad-media-cnn192-s0`.

## D-016 · 2026-12-07 · diagnóstico y ponderación del viento

Se conserva la mezcla 50/50. Las tres variantes mejoraron H1 tardío y empeoraron H2. El experimento solicitado por el usuario utilizó los mapas causales de D-007. Se ajustaron los pesos con 119 mapas de H1 temprano para evaluar H1 tardío y con los 238 mapas de H1 para evaluar H2. En ambas evaluaciones se verificó la igualdad exacta de RH y T con el control.

| Variante | H1 tardío (119 mapas) | H2 (256 mapas) |
|---|---:|---:|
| Control | 0,415288 | 0,480530 |
| Pesos constantes por componente | 0,415773 | 0,479570 |
| Pesos por componente y relieve | 0,416767 | 0,479849 |
| Relieve con pérdida auxiliar de gradiente y rapidez | 0,416721 | 0,479821 |

Los predictores de los pesos espaciales fueron elevación, pendiente, derivadas hacia el este y el norte, rugosidad y altura relativa a la media de 9 × 9 celdas. La variante auxiliar añadió al error cuadrático normalizado un término de peso 0,25 para las diferencias entre celdas vecinas y otro de 0,25 para la rapidez. Estos coeficientes se fijaron antes de evaluar. El ajuste solo afecta la mezcla de los miembros.

En viento fuerte (rapidez observada superior o igual al percentil 90 del bloque de ajuste, aproximadamente 6 m/s), la mezcla subestimó la rapidez en 2,71 m/s en H1 tardío y 2,11 m/s en H2. Entre las dos familias individuales, Joaquín tuvo menor RMSE de ambas componentes en viento fuerte en H1 tardío y Hiroshi en H2. La dirección se evaluó con rapidez observada de al menos 1 m/s y pronóstico de rapidez positiva. El contraste espacial usa pendientes, altos y bajos locales y el borde exterior de la grilla. El archivo oficial solo proporciona DEM y coordenadas como rasgos geográficos.

Se reproduce con `python -m "avances modelo.experimentos.gpu_sweep.diagnostico_mezcla_viento" --salida runs/diagnostico-mezcla-viento-h1-h2` desde la raíz con las predicciones de D-007 disponibles.
