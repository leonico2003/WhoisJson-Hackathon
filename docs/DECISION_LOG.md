# Registro de decisiones

El [estado del proyecto](PROJECT_STATUS.md) reúne la configuración de entrega, los resultados y los pendientes al 4 de diciembre de 2026.

| ID | Estado | Decisión / hipótesis | Evidencia pendiente |
|---|---|---|---|
| D01 | Acordado en conversación | Priorizar métrica y después prototipo | Métrica oficial |
| D02 | Acordado en conversación | Codex en VS Code, repositorio clonado y GPU local | Entorno y acceso |
| D03 | Propuesto | Remapeo geográfico antes de baseline | Coordenadas y cobertura |
| D04 | Propuesto | Comparar directa y residual | Ablación E02/E03 |
| D05 | Propuesto | Encoder topográfico especializado | E05 |
| D06 | Propuesto | Pérdidas de gradiente y viento | E06/E07 |
| D07 | Hipótesis | Fusión adaptativa AndesNet | E08 y comparación de capacidad |
| D08 | Condicional | ConvLSTM | Secuencias y reglas |
| D09 | Pendiente | Métrica, split, normalización, hiperparámetros | Auditoría oficial |

Añadir fecha, responsable, commit, evidencia, alternativas y resultado cuando se tome una decisión. No convertir hipótesis en hechos sin validación. La documentación oficial prevalece.

## Revisión del 27 de noviembre de 2026

Responsable de la auditoría: Codex. Plantilla y notebook examinados en el commit `0831842`. Las filas D01–D09 anteriores conservan las hipótesis recibidas. Las resoluciones siguientes registran su estado tras inspeccionar los archivos locales y las fuentes primarias.

| ID | Estado actual | Decisión, alternativa y fundamento | Evidencia o siguiente comprobación |
|---|---|---|---|
| D01 / D09 | Adoptada | Puntuar con la media de cuatro RMSE relativos a la climatología horaria, en unidades físicas. Priorizar las horas cada tres horas que aparecen en la plantilla. Reportar todas las horas como diagnóstico del starter. | Fórmula auditada y casos límite de score verificados. [Formulación](research/MATHEMATICAL_FORMULATION.md) |
| D02 | Hardware confirmado | RTX 4070 Laptop con 8188 MiB. El primer ensayo utilizará minibatch 32 y medirá consumo y duración antes de ampliar la red. | `nvidia-smi` respondió. Python del proyecto y ejecución de PyTorch/CUDA por comprobar. |
| D03 | Adoptada | Ejes GFS y WRF opuestos en latitud y extensiones diferentes. Codificar el GFS completo y remapear por centros reales. | Rampas de latitud/longitud reconstruidas sobre los 2450 puntos. Queda comprobar el operador PyTorch de la nueva implementación. |
| D04 | Comparación definida | Evaluar salida directa, anomalía WRF, residual GFS y residual sobre GFS corregido. El residual GFS bruto solo parte de −0,2315 en desarrollo, frente a 0,2478 con corrección horaria. | E00 calculado sin red. La comparación neuronal usará idéntico ancho y escala. [Resultados](research/PROJECT_CONTEXT.md) |
| D05 / D06 | Condicional | Primero DEM por concatenación y errores desglosados de U/V. Pendientes, encoder de relieve, cabeza de viento y pérdidas auxiliares entran de forma independiente. | El RMSE de V de la base corregida es 1,688 m/s frente a 1,748 de climatología. Hay evidencia bibliográfica para experimentar, y la decisión depende de los cuatro canales. [Bibliografía](research/LITERATURE_REVIEW.md) |
| D07 / D08 | Diferidas | La compuerta necesita complementariedad demostrada. ConvLSTM necesita superar al apilado temporal con el mismo historial y tratamiento de huecos. | Existen secuencias parciales. Se contaron 281 horas ausentes en train. Una ponencia y un artículo locales justifican el control recurrente, sin fijarlo como arquitectura final. |
| D10 | Adoptada | Separar ajuste, desarrollo y reserva por tiempo antes de calcular climatologías y normalización. Entrenar con todas las horas válidas de cada ajuste. Fijar decisiones en desarrollo y evaluar la reserva una vez. | 2239 / 360 / 336 horas antes, durante y después del bloque de desarrollo. [Plan de validación](EXPERIMENTAL_PLAN.md) |
| D11 | Discrepancia registrada | El producto arma ventanas por filas consecutivas. El notebook busca el instante requerido y usa X(t) para un retardo ausente. Unificar la lógica en la implementación. | Caso sintético con una hora ausente comprobado por timestamps. Pendiente el test de paridad del modelo entre notebook y app. |
| D12 | Contrato verificado | Usar cada ID de la plantilla con sus índices cero-basados y conservar sus ceros iniciales y orden. Exportar en las mismas unidades. | 646 800 IDs, 264 instantes y cuatro columnas de valores finitos. Un tensor centinela recuperó las cuatro componentes recorriendo los IDs en orden inverso. |
| D13 | Primera candidata | CNN determinista de 32 canales y 54 132 parámetros con corrección de anomalía GFS. Comparar primero con la CNN oficial de ancho 64 y con los controles compactos. | Especificación y presupuesto disponibles. El rendimiento de redes, los tiempos y la mejora sobre la CNN oficial aún no se han medido. [Arquitectura](research/ANDESNET_ARCHITECTURE.md) |
| D14 | Alcance documentado | Entrenar y generar submission con los NPZ oficiales. Revisar licencia y condiciones completas antes de decisiones que dependan de ellas. | La plantilla establece la restricción de datos. No se obtuvo el texto completo de las bases ni de la licencia desde las fuentes consultadas. |

La comparación E00 se calculó en CPU con acumulación en doble precisión. Los scores corresponden exclusivamente a desarrollo. Las pruebas aritméticas de pérdida verificaron error cero y la invariancia del MSE normalizado ante cambios coherentes de unidades. La reserva de junio no se utilizó para comparar predicciones. No se ejecutaron entrenamientos ni envíos a Kaggle.

## Implementación de E01 y E03 · 27 de noviembre de 2026

El código de entrenamiento y el producto comparten el modelo, el remapeo y la selección de retardos en UTC. El checkpoint conserva los pesos y las constantes de ajuste. Se validaron dimensiones, remapeo en CPU y CUDA, pérdida, equivalencia al recargar pesos e indexación de los 646 800 IDs oficiales. El primer test de exportación detectó que el redondeo a tres decimales en float32 alteraba algunos valores del tensor centinela. El exportador ahora convierte a float64 antes de redondear y las cinco pruebas pasan.

Resultados en las 120 horas de desarrollo con la semilla 0. Se usaron 25 épocas, lote 32, AdamW, OneCycleLR y MSE de anomalías estandarizadas. La CNN oficial adaptada al mismo corte conserva la inicialización del starter. Las cuatro bases de ancho 32 usan salida inicial cero para empezar en su referencia respectiva.

| Modelo | Parámetros | Mejor época | Score cada 3 h | Score horario | RMSE RH | RMSE T | RMSE U | RMSE V |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Oficial, climatología | 143 956 | 18 | 0,3716 | 0,3717 | 10,605 | 1,013 | 1,687 | 1,508 |
| Compacta, climatología | 54 132 | 18 | 0,3530 | 0,3550 | 10,509 | 1,087 | 1,741 | 1,536 |
| Compacta, climatología + anomalía GFS | 54 132 | 18 | **0,3766** | 0,3735 | 10,157 | 0,980 | 1,697 | 1,522 |
| Compacta, residual GFS bruto | 54 132 | 25 | 0,3174 | 0,3233 | 10,689 | 1,205 | 1,828 | 1,599 |
| Compacta, directa centrada | 54 132 | 22 | 0,2702 | 0,2883 | 11,495 | 1,357 | 1,897 | 1,690 |

La base corregida aporta 0,0236 frente a climatología con ancho 32 fijo. Frente a la CNN oficial, el margen inicial es 0,0050. RH y T mejoran, y U y V empeoran ligeramente. La compacta corregida tardó 0,40 s por época (mediana) y alcanzó 74,9 MiB de memoria asignada por PyTorch. La oficial tardó 0,88 s y alcanzó 138,6 MiB. Entorno local: RTX 4070 Laptop, Python 3.12.10, PyTorch 2.11.0+cu128 y CUDA 12.8. Los JSON y pesos de cada corrida están bajo `runs/`. El historial incluye las fechas, las huellas de datos y código y las métricas acumuladas por día.

| Semilla | Score CNN oficial | Score compacta corregida | Diferencia | Rango de diferencia al excluir un día |
|---|---:|---:|---:|---:|
| 0 | 0,37159 | 0,37660 | +0,00501 | +0,00265 a +0,00825 |
| 17 | 0,36856 | 0,37668 | +0,00812 | +0,00453 a +0,00994 |
| 42 | 0,35710 | 0,38411 | +0,02701 | +0,02306 a +0,03076 |

Se seleccionó la compacta corregida en desarrollo. Se fijaron la semilla 0, el MSE normalizado y las medianas de la mejor época, 18 para la compacta y 21 para la oficial. Ambas conservan el calendario OneCycle de 25 épocas observado en desarrollo y se detienen en la época fijada. Se mantienen las salidas en unidades físicas sin recorte. El resultado de la reserva se registra como medida independiente de esta decisión.

En la reserva del 16 al 30 de junio, ambos modelos se reajustaron con las 2599 horas anteriores al corte. El score se calculó una vez sobre 112 mapas de la cadencia de Kaggle.

| Modelo | Score cada 3 h | RMSE RH | RMSE T | RMSE U | RMSE V |
|---|---:|---:|---:|---:|---:|
| Oficial, climatología | **0,33693** | 9,762 | 0,973 | 1,696 | 1,569 |
| Compacta, climatología + anomalía GFS | 0,32682 | 10,007 | 0,962 | 1,712 | 1,614 |

La ventaja de desarrollo se invirtió en la reserva, con una diferencia de −0,01011 para la compacta. La compacta redujo el error de temperatura y la oficial logró menor error en RH, U y V. La configuración seleccionada en desarrollo se conserva en el notebook de la compacta. La CNN oficial sigue siendo la referencia con mejor resultado en el bloque temporal independiente.

El notebook se ejecutó de principio a fin en la RTX 4070 con las 2935 horas de ajuste. La corrida `runs/cnn-20261127-134849-593122/selected/` generó el checkpoint y el CSV de 646 800 filas. Se comprobó el orden completo de IDs, la finitud de las cuatro columnas y la equivalencia del CSV con la inferencia de la app para las primeras 32 horas de entrada, dentro de la precisión de escritura. Los resultados son locales.

## E02 · U-Net residual pequeña · 28 de noviembre de 2026

Se sustituyó el decodificador de la compacta por una [U-Net de una reducción](../proposals/residual_unet/README.md). La interpolación bilineal con extremos alineados permite bajar de 70×35 a 35×17 y volver sin desplazar el borde de la grilla en la prueba de rampas. Se conservaron la base corregida, el encoder GFS, el DEM, los mapas estáticos y el MSE normalizado. Cada semilla usó 25 épocas y lote 32. Ambos modelos se entrenaron de nuevo para cada corte, con ajuste solo en las fechas anteriores.

| Desarrollo UTC | Semilla | CNN compacta | U-Net | Diferencia | Diferencia al excluir un día |
|---|---:|---:|---:|---:|---:|
| 16–31 mayo | 0 | 0,32028 | 0,31894 | −0,00134 | −0,00219 a +0,00005 |
| 16–31 mayo | 17 | 0,31193 | 0,32436 | +0,01243 | +0,01127 a +0,01330 |
| 16–31 mayo | 42 | 0,31213 | 0,31899 | +0,00686 | +0,00550 a +0,00801 |
| 1–15 junio | 0 | 0,37660 | 0,38261 | +0,00601 | +0,00508 a +0,00717 |
| 1–15 junio | 17 | 0,37668 | 0,37628 | −0,00040 | −0,00175 a +0,00101 |
| 1–15 junio | 42 | 0,38411 | 0,38152 | −0,00259 | −0,00414 a −0,00061 |

Cada score corresponde al mejor checkpoint en el propio bloque de desarrollo. En mayo hubo 1880 horas de ajuste y 119 mapas puntuados, y en junio 2239 y 120. En promedio la U-Net ganó 0,00598 en mayo y 0,00100 en junio. En junio redujo los RMSE medios de RH y T, mientras U pasó de 1,692 a 1,698 m/s y V de 1,519 a 1,524 m/s. La U-Net tiene 91 060 parámetros frente a 54 132, y en junio la mediana fue de 0,70 s por época frente a 0,39 s en la RTX 4070 Laptop.

**Decisión.** Mantener la U-Net como candidata reproducible de desarrollo. Ganó tres de las seis comparaciones emparejadas. El protocolo de selección conserva la compacta para la entrega cuando la diferencia cambia de signo entre semillas.

Las nueve pruebas pasaron. Al recargar el checkpoint de mayo de la U-Net con semilla 0, una primera verificación en CUDA con opciones por defecto difirió en 0,00000188 de score. Con las opciones del entrenamiento (cuDNN determinista y TF32 desactivado), el score se reprodujo exactamente. Las doce corridas con sus fechas, hashes, configuraciones, RMSE por canal y checkpoints están en `runs/residual_unet/e02-v1/`. El commit base local era `0831842` con cambios de trabajo. Git no devolvió el commit al proceso de entrenamiento y ese campo del JSON quedó nulo.

## Cabezas compartidas y especializadas · 28 de noviembre de 2026

Se entrenaron las tres configuraciones de la [propuesta de cabezas especializadas](../proposals/grouped_heads/README.md) en la RTX 4070. Mismo tronco, base corregida, DEM, MSE normalizado, 25 épocas y lote 32. Las diferencias entre las 18 corridas corresponden al corte, la semilla y la arquitectura. La proyección agrupada asigna los últimos 32 filtros a una, dos o cuatro cabezas. Los modelos tienen 54 132, 54 068 y 54 036 parámetros respectivamente.

| Desarrollo | Semilla | Una cabeza | Dos cabezas | Cuatro cabezas |
|---|---:|---:|---:|---:|
| 16–31 mayo | 0 | 0,32028 | 0,30532 | 0,30529 |
| | 17 | 0,31193 | 0,30378 | 0,30901 |
| | 42 | 0,31213 | 0,31124 | 0,30417 |
| 1–15 junio | 0 | 0,37660 | 0,37859 | 0,37715 |
| | 17 | 0,37668 | 0,38068 | 0,37385 |
| | 42 | 0,38411 | 0,38377 | 0,38011 |

| Desarrollo | Cabezas | Score medio ↑ | RMSE RH (%) | RMSE T (K) | RMSE U (m/s) | RMSE V (m/s) |
|---|---:|---:|---:|---:|---:|---:|
| Mayo | 1 | 0,31478 | 9,511 | 0,902 | 1,677 | 1,458 |
| Mayo | 2 | 0,30678 | 9,786 | 0,899 | 1,697 | 1,475 |
| Mayo | 4 | 0,30616 | 9,707 | 0,915 | 1,699 | 1,468 |
| Junio | 1 | 0,37913 | 9,960 | 0,981 | 1,692 | 1,519 |
| Junio | 2 | 0,38102 | 9,791 | 0,977 | 1,696 | 1,516 |
| Junio | 4 | 0,37704 | 9,883 | 0,989 | 1,710 | 1,517 |

**Decisión.** Conservar la compacta de una cabeza para la entrega. Dos cabezas superaron el control en dos de seis comparaciones y cuatro cabezas en una de seis. Al excluir cada día por turno con el checkpoint fijado, las ventajas de dos cabezas en junio con semillas 0 y 17 persistieron. La diferencia cambió de signo para la semilla 42 en ambos bloques. En junio, la mejora media de dos cabezas se concentró en RH/T y las componentes de viento cambiaron en sentidos opuestos. Estos resultados de desarrollo corresponden a la selección de la mejor época de cada corrida.

Pasaron las 11 pruebas de modelos, datos y exportación. Los checkpoints reales de mayo con semilla 0 reprodujeron el score de ambas variantes al recargarse en CUDA. Las fechas, los hashes, el entorno, las pérdidas, el coste y los pesos por semilla están en `runs/grouped_heads/dev-v1/`.

## CNN oficial frente a compacta en mayo · 28 de noviembre de 2026

Se completaron las tres corridas de la CNN oficial adaptada al protocolo local, con ancho 64, base de climatología WRF e inicialización del starter. Cada corrida usó 25 épocas, lote 32, AdamW, OneCycleLR y MSE normalizado. Se ajustó con 1880 horas anteriores al 16 de mayo UTC y se seleccionó el checkpoint por el score de los 119 instantes a cadencia de tres horas del 16 al 31 de mayo. Los controles compactos proceden de `runs/grouped_heads/dev-v1/`. Se verificó que ambos modelos compartían fechas, hashes de datos y código, y denominadores climatológicos por día. El score se reconstruyó a partir de las sumas de errores cuadrados por día.

| Semilla | Oficial | Compacta | Compacta − oficial | Diferencia al excluir un día |
|---|---:|---:|---:|---:|
| 0 | 0,30851 | 0,32028 | +0,01176 | +0,00911 a +0,01369 |
| 17 | 0,31114 | 0,31193 | +0,00080 | −0,00087 a +0,00232 |
| 42 | 0,31091 | 0,31213 | +0,00122 | −0,00336 a +0,00466 |
| Media | 0,31019 | 0,31478 | +0,00459 | |

| Modelo | RMSE RH (puntos porcentuales) | RMSE T (K) | RMSE U (m/s) | RMSE V (m/s) |
|---|---:|---:|---:|---:|
| Oficial, media de tres semillas | 9,80829 | 0,94712 | 1,64798 | 1,44240 |
| Compacta, media de tres semillas | 9,51101 | 0,90249 | 1,67728 | 1,45840 |

La compacta ganó las seis comparaciones de desarrollo entre mayo y la primera mitad de junio. La ventaja media fue +0,00459 en mayo y +0,01338 en junio. Al excluir días con los checkpoints fijados, se invirtió el signo para dos semillas de mayo. En mayo bajó el error de RH y T en las tres semillas y subió el de U en las tres. El resultado de la reserva previamente evaluada favorece a la oficial por 0,01011. Se conserva la compacta seleccionada en desarrollo para la entrega y la oficial como referencia para las siguientes ablaciones.

Las 11 pruebas de modelos, datos y exportación pasaron. Los pesos y resultados completos están en `runs/starter-may-v1/`. La corrida registró los hashes y el entorno de ejecución. Git rechazó la consulta automática al commit por el propietario del repositorio bajo el usuario del sandbox, por lo que el campo quedó nulo. La consulta explícita de Git confirmó `0831842` como commit base con cambios de trabajo.

Para reproducir desde la raíz con un directorio de salida nuevo:

```python
from pathlib import Path
from train.cnn import Config, DEV_START, locate_data, run

data = locate_data()
output = Path("runs/starter-may-repro")
output.mkdir(exist_ok=False)
for seed in (0, 17, 42):
    config = Config(width=64, base="clim", seed=seed, zero_head=False)
    run(data, output / f"2024051600-starter-s{seed}", config,
        target_device="cuda", dev_interval=("2024051600", DEV_START))
```

## Pérdida RMSE normalizada por variable

**28 de noviembre de 2026.** Se conserva la compacta con MSE normalizado para la entrega. La candidata con RMSE ganó tres de seis pares. El score medio pasó de 0,31478 a 0,31596 en mayo y de 0,37913 a 0,37828 en junio. La reserva y el test quedaron fuera de este experimento. [Diseño y reproducción](../proposals/normalized_rmse/README.md)

Se entrenaron las seis candidatas en la RTX 4070 Laptop, con 25 épocas, lote 32 y escala por canal ajustada en las fechas anteriores a cada bloque. Se repitieron los seis controles MSE con la misma versión del entrenador después de detectar que el control histórico de mayo con semilla 0 presentaba una diferencia de aproximadamente 3 × 10⁻¹⁰ en el mejor score. Ambas ramas comparten la semilla de inicialización y el generador de las permutaciones de entrenamiento. Se comprobó la igualdad de fechas, constantes del checkpoint y denominadores por día. Cada fila corresponde a la mejor época de cada modelo en desarrollo.

| Bloque | Semilla | Época MSE / RMSE | Score MSE | Score RMSE | Diferencia | Diferencia al excluir un día |
|---|---:|---:|---:|---:|---:|---:|
| Mayo | 0 | 21 / 20 | 0,32028 | 0,31641 | −0,00386 | −0,00446 a −0,00287 |
| Mayo | 17 | 24 / 24 | 0,31193 | 0,31870 | +0,00677 | +0,00576 a +0,00731 |
| Mayo | 42 | 23 / 23 | 0,31213 | 0,31278 | +0,00065 | −0,00021 a +0,00132 |
| Junio | 0 | 18 / 14 | 0,37660 | 0,37882 | +0,00222 | +0,00055 a +0,00294 |
| Junio | 17 | 18 / 18 | 0,37668 | 0,37425 | −0,00243 | −0,00382 a −0,00096 |
| Junio | 42 | 16 / 16 | 0,38411 | 0,38176 | −0,00235 | −0,00288 a −0,00121 |

Cambio medio del error físico con la nueva pérdida (RMSE candidata menos RMSE control). Un valor negativo representa menos error.

| Bloque | RH (puntos porcentuales) | T (K) | U (m/s) | V (m/s) |
|---|---:|---:|---:|---:|
| Mayo | −0,12704 | −0,00882 | −0,00196 | +0,01408 |
| Junio | −0,10763 | −0,00370 | −0,00061 | +0,01626 |

La media del error de V aumentó en ambos bloques. La ventaja de mayo con semilla 42 cambió de signo al excluir días. Pasaron las 12 pruebas de modelos, pérdida, remapeo y exportación. Al recargar los seis checkpoints candidatos en CUDA se reprodujeron sus scores. Las configuraciones, huellas y pesos están en `runs/normalized_rmse/dev-v1/` y `runs/normalized_rmse/mse-controls-v1/`. El informe por par (`runs/normalized_rmse/dev-v1/comparison.json`) incluye los cuatro RMSE, sus cocientes y las diferencias al omitir cada día.

## Diagnóstico exploratorio de mezcla y calibración · 28 de noviembre de 2026

Se usaron exclusivamente train.npz, static.npz y checkpoints entrenados con esos archivos. Se promediaron en unidades físicas, con pesos fijos 0,5 y 0,5, las predicciones de la oficial adaptada y de la compacta MSE para cada corte y semilla. Los checkpoints habían seleccionado época en ese mismo bloque. Score a cadencia de tres horas.

| Desarrollo | Semilla | Oficial | Compacta | Promedio |
|---|---:|---:|---:|---:|
| Mayo | 0 | 0,30851 | 0,32028 | 0,33987 |
| Mayo | 17 | 0,31114 | 0,31193 | 0,33258 |
| Mayo | 42 | 0,31091 | 0,31213 | 0,33374 |
| Junio | 0 | 0,37159 | 0,37660 | 0,39877 |
| Junio | 17 | 0,36856 | 0,37668 | 0,39754 |
| Junio | 42 | 0,35710 | 0,38411 | 0,39967 |

Como comparación sin red se ajustó una ganancia escalar por canal, igual a la suma de productos entre anomalía GFS remapeada y anomalía WRF, dividida por la suma de cuadrados de la primera, sobre todas las horas y celdas anteriores al corte. Ambas anomalías usan climatologías por hora y celda del ajuste. La base reconstruida suma la anomalía GFS escalada a la climatología WRF. En orden RH/T/U/V, las ganancias fueron 0,953/0,687/1,122/0,777 en mayo y 1,067/0,695/1,102/0,771 en junio. Los scores con ganancia unitaria y ajustada fueron 0,15387 y 0,15892 en mayo, y 0,24780 y 0,25961 en junio. La calibración mejoró el RMSE de T y V en ambos cortes, mientras U empeoró ligeramente. La utilidad dentro de una red sigue abierta.

Se propone validar el promedio fijo en otro corte cronológico y contrastarlo con promedios de semillas de una sola arquitectura. La adopción para entrega depende también de las bases del reto sobre ensambles.

## Diferencias temporales de GFS · 28 de noviembre de 2026

En una referencia lineal por variable se comparó la anomalía GFS calibrada con la misma anomalía más las diferencias GFS entre la hora actual y cada uno de los dos retardos. Se usaron las ventanas del modelo y se ajustaron los coeficientes solo con las horas anteriores a cada corte. Los scores de control y candidata fueron 0,15892 y 0,16033 en mayo, y 0,25961 y 0,26159 en junio. Bajaron los cocientes de RMSE de RH, U y V en ambos cortes y subió ligeramente el de T. La CNN ya recibe las tres horas, por lo que este resultado mide el valor del historial para la referencia lineal. La utilidad de hacer explícitas las diferencias dentro de la CNN queda pendiente de una ablación.

## Canal de viento sobre la pendiente · 28 de noviembre de 2026

Se entrenó la compacta MSE con un canal adicional en WRF igual a U dz/dx + V dz/dy, calculado con el viento GFS actual remapeado en m/s y las pendientes métricas del DEM oficial. El canal entra en unidades físicas. Se pasaron de 41 a 42 entradas del decodificador (+288 parámetros). La ampliación cambia también la inicialización de la primera convolución fina. Se reutilizaron los controles MSE con las mismas fechas, semillas, datos y constantes de ajuste. Lote 32, 25 épocas y selección por score de desarrollo cada tres horas.

| Desarrollo | Semilla | Época candidata | Score control | Score candidata | Diferencia |
|---|---:|---:|---:|---:|---:|
| Mayo | 0 | 16 | 0,32028 | 0,30755 | −0,01273 |
| Mayo | 17 | 21 | 0,31193 | 0,31386 | +0,00193 |
| Mayo | 42 | 22 | 0,31213 | 0,31705 | +0,00493 |
| Junio | 0 | 14 | 0,37660 | 0,37796 | +0,00136 |
| Junio | 17 | 17 | 0,37668 | 0,37971 | +0,00303 |
| Junio | 42 | 18 | 0,38411 | 0,38035 | −0,00376 |

La candidata ganó cuatro pares. En mayo la media cayó 0,00196 y en junio subió 0,00021. El RMSE medio de V pasó de 1,45840 a 1,47008 m/s en mayo y de 1,51932 a 1,52127 m/s en junio. El de U pasó de 1,67728 a 1,67441 y de 1,69186 a 1,69507 m/s, respectivamente. La ventaja de junio con semilla 0 cambió de signo al excluir días. Se conserva la compacta de una cabeza con MSE para la entrega.

Pasaron las 13 pruebas y los seis checkpoints reprodujeron el score guardado con tolerancia absoluta de 1e-7. El informe completo está en comparison.json (`runs/upslope_wind/dev-v1/comparison.json`). Para repetir desde la raíz usar `python -m proposals.upslope_wind.compare --device cuda --output runs/upslope_wind/repro` con un directorio nuevo. La CLI admite `--upslope-wind` y el notebook incluye la variante en desarrollo.

## Ventana de siete mapas GFS · 29 de noviembre de 2026

Se entrenó la CNN compacta con MSE usando mapas consecutivos desde t−6 hasta t. Cada retardo se buscó por fecha UTC dentro de su partición. Los retardos ausentes se sustituyeron por el mapa de t. Se usaron las semillas 0, 17 y 42, lote 32 y 25 épocas, con selección por el score cada tres horas. El encoder pasó de 14 a 30 canales de entrada, incluidos los dos de hora UTC, y el modelo pasó de 54 132 a 58 740 parámetros. Cambiar la forma de la primera capa también altera la inicialización con una misma semilla. Los controles de tres mapas proceden de `runs/normalized_rmse/mse-controls-v1/`. Se verificaron fechas, datos, constantes de ajuste y denominadores de la métrica.

| Bloque de 2024 | Semilla | Tres mapas | Siete mapas | Diferencia |
|---|---:|---:|---:|---:|
| 16–31 de mayo | 0 | 0,32028 | 0,31156 | −0,00872 |
| 16–31 de mayo | 17 | 0,31193 | 0,32402 | +0,01209 |
| 16–31 de mayo | 42 | 0,31213 | 0,30674 | −0,00539 |
| 1–15 de junio | 0 | 0,37660 | 0,36863 | −0,00797 |
| 1–15 de junio | 17 | 0,37668 | 0,37037 | −0,00632 |
| 1–15 de junio | 42 | 0,38411 | 0,37512 | −0,00899 |

Con siete mapas, el score medio cayó 0,00067 en mayo y 0,00776 en junio. El RMSE medio de U pasó de 1,67728 a 1,67875 m/s en mayo y de 1,69186 a 1,71961 m/s en junio. El de V pasó de 1,45840 a 1,47121 m/s en mayo y de 1,51932 a 1,53728 m/s en junio. La comparación mantuvo el signo de cada par al excluir cualquier día. Se conserva la ventana de tres mapas para la entrega.

Las ventanas completas fueron 1819/1880 y 2172/2239 en ajuste, 347/359 y 354/360 en desarrollo horario, y 115/119 y 118/120 en la cadencia puntuada, para mayo y junio respectivamente. Pasaron las 14 pruebas y la recarga de cada checkpoint en CUDA reprodujo el score con tolerancia absoluta de 1e-7. Los seis entrenamientos, pesos y el desglose por día quedaron en el directorio de la ablación (`runs/seven_maps/dev-v1/comparison.json`).

Para reproducir una corrida de junio desde la raíz usar `python -m train.cnn --window-size 7 --seed 0 --device cuda --output runs/repro-seven-junio-s0`. Para reproducir los dos cortes, ejecutar en Python:

```python
from pathlib import Path
from train.cnn import Config, DEV_START, HOLDOUT_START, locate_data, run

root = Path("runs/seven_maps/reproduccion")
root.mkdir(parents=True, exist_ok=False)
data = locate_data()
for start, end in (("2024051600", DEV_START), (DEV_START, HOLDOUT_START)):
    for seed in (0, 17, 42):
        run(data, root / f"{start}-seven-s{seed}", Config(seed=seed, window_size=7),
            target_device="cuda", dev_interval=(start, end))
```

## Regresión ridge por celda y CNN residual · 30 de noviembre de 2026

Se ajustó una matriz de cuatro entradas y cuatro salidas por celda sobre las anomalías horarias, con regularización hacia una regresión regional. La CNN de tres mapas aprende el residuo sobre esa referencia. Se fijaron las penalizaciones regional/local en 0,01/0,25 antes de entrenar. La CNN mantiene la inicialización, el número de parámetros entrenados por gradiente, el MSE y el presupuesto del control compacto. [Arquitectura, fundamento bibliográfico y reproducción](../proposals/spatial_ridge/README.md)

Se compararon las mejores épocas de 25 en los dos cortes de desarrollo. Coinciden las semillas, las fechas de ajuste y evaluación, las huellas de los NPZ, las constantes de preprocesamiento compartidas y los denominadores diarios. Las configuraciones, versiones, huellas del código y pesos se conservan en `runs/spatial_ridge/dev-v1/`. Los controles proceden de `runs/normalized_rmse/mse-controls-v1/`.

| Bloque | Semilla | Score compacta | Score híbrida | Diferencia |
|---|---:|---:|---:|---:|
| 16–31 mayo | 0 | 0,32028 | 0,31745 | −0,00283 |
| | 17 | 0,31193 | 0,32499 | +0,01306 |
| | 42 | 0,31213 | 0,31819 | +0,00606 |
| 1–15 junio | 0 | 0,37660 | 0,37246 | −0,00414 |
| | 17 | 0,37668 | 0,37426 | −0,00243 |
| | 42 | 0,38411 | 0,37651 | −0,00760 |

Sin la corrección neuronal, el score de la referencia pasó de 0,15387 a 0,24711 en mayo y de 0,24780 a 0,34538 en junio al introducir ridge. Con la CNN entrenada, la diferencia media fue +0,00543 en mayo y −0,00472 en junio. En junio, los RMSE medios de la compacta y la híbrida fueron respectivamente 9,960 y 10,251 puntos porcentuales en RH, 0,981 y 0,989 K en T, 1,692 y 1,710 m/s en U, y 1,519 y 1,513 m/s en V. Cada diferencia emparejada de score conservó su signo al excluir cualquier día de ese bloque.

**Comprobación en otro periodo.** Se entrenó con las 1520 horas anteriores al 1 de mayo y se evaluaron los 120 mapas a intervalos de tres horas del 1 al 15 de mayo. Se fijaron de antemano la semilla 0, un calendario de 25 épocas, la parada en la época 18 para las dos compactas y en la 21 para la oficial. Se midieron los checkpoints finales y un promedio en unidades físicas con pesos iguales.

| Predicción | Score local | RMSE RH (pp) | RMSE T (K) | RMSE U (m/s) | RMSE V (m/s) |
|---|---:|---:|---:|---:|---:|
| Compacta | 0,19183 | 9,338 | 0,956 | 1,712 | 1,563 |
| Híbrida ridge + CNN | 0,19950 | 9,299 | 0,927 | 1,731 | 1,536 |
| CNN oficial | 0,19119 | 9,468 | 0,951 | 1,719 | 1,550 |
| Promedio de compacta y oficial | 0,21124 | 9,147 | 0,915 | 1,683 | 1,532 |

**Decisión.** Mantener la compacta para la entrega y conservar la híbrida como candidata reproducible. Mejorar la referencia lineal resultó valioso en ambos bloques, pero el modelo completo ganó dos de seis pares en desarrollo. El promedio fijo también superó a ambos componentes en el bloque adicional. Su adopción para el reto depende de las bases sobre ensambles.

Pasaron las 15 pruebas de modelo, remapeo, pérdidas, checkpoints y submission. Los seis checkpoints híbridos reprodujeron sus scores en CUDA con tolerancia absoluta de 1e−7. Se exportó un CSV temporal con las 646 800 filas de la plantilla y se comprobó la paridad con la app al redondear las 26 950 filas puntuables de las primeras 32 horas de entrada. El test solo se usó para verificar la exportación y la reserva de junio quedó fuera de estas corridas. Resultados del bloque adicional (`runs/spatial_ridge/fixed-may-v1/comparison.json`)

## Revisión previa a la subida · 4 de diciembre de 2026

Codex revisó el árbol de trabajo sobre `0831842` y consolidó la evidencia del modelo compacto seleccionado en desarrollo. Pasaron las nueve pruebas del entrenador y las seis de las propuestas. Se verificaron los hashes de los datos de la corrida final del 27 de noviembre, las columnas y el orden de los 646 800 IDs del CSV. El código actual de la app recargó ese checkpoint y reprodujo a tres decimales las 26 950 filas de las primeras 32 horas de entrada en CUDA. El error máximo tras redondear en CPU fue 0,001. El entrenador y el módulo del modelo tienen huellas de código distintas a las de la corrida histórica por los cambios posteriores.

El cálculo de umbral de helada devolvió las dimensiones previstas. El intento de generar el PNG se detuvo en `ModuleNotFoundError: matplotlib` con el intérprete local. La inferencia de 24 ventanas preparadas tomó una mediana de 1,78 ms en la RTX 4070 Laptop, con el checkpoint cargado, calentamiento y 20 repeticiones. Quedan por comprobar la descarga real de Open-Meteo, el renderizado con las dependencias completas y la ejecución del notebook actual en Kaggle o Colab. [Estado y entregables](PROJECT_STATUS.md) · [Reporte del producto](../REPORTE_PRODUCTO.md)

## Plan de investigación y ablaciones · 5 de diciembre de 2026

Se verificaron las dimensiones, los ejes y el orden de canales de los NPZ. Los JSON de la reserva confirmaron los scores de 0,32682 y 0,33693 para la compacta y la oficial adaptada. Las 15 pruebas existentes pasaron. El CSV local de entrega coincidió con la plantilla en las cinco columnas y en la secuencia de 646 800 IDs únicos, con predicciones finitas.

Se priorizó probar la altura relativa como primer canal nuevo y conservar ambas CNN como referencias. El plan propone un radio inicial de 15 km para esa ablación. La reserva de junio tiene resultados conocidos y se conserva como comprobación histórica. La página de reglas de Kaggle fue inaccesible desde la consulta pública, por lo que sigue pendiente confirmar la admisibilidad del promedio fijo. Las dos tablas bibliográficas existen en el entorno local y `*.csv` las excluye de Git. [Próximos pasos](EXPERIMENTAL_PLAN.md#próximos-pasos--5-de-diciembre-de-2026) · [Reglas de Kaggle](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/rules)

## Embeddings meteorológicos y ensambles

El 5 de diciembre se probó una regresión ridge que usa los patrones espaciales de GFS para corregir el residuo de la base climatológica con anomalía bilineal. Se estimaron en cada ajuste 48 componentes principales de los cuatro campos de anomalías GFS de la hora actual, escalados por canal. Se blanquearon los 48 modos y se compararon dos representaciones. La primera conserva los 48 modos. La segunda añade sus interacciones con los ciclos de 24 y 12 horas hasta obtener 240 características. Ambas predicen las cuatro salidas en cada celda, con penalización ridge de 0,05 sobre el error cuadrático medio. [Literatura](research/LITERATURE_REVIEW.md) · [Implementación](../proposals/weather_embedding/model.py)

| Score local ↑ | 16–31 mayo | 1–15 junio | 16–30 abril |
|---|---:|---:|---:|
| CNN compacta | 0,31478 | 0,37913 | 0,16204 |
| CNN oficial adaptada | 0,31019 | 0,36575 | 0,16209 |
| Promedio de dos CNN | 0,33540 | 0,39866 | 0,18441 |
| Ridge con 48 modos | 0,29456 | 0,36800 | 0,13680 |
| Ridge con 240 características | 0,25167 | 0,32834 | 0,05424 |
| Dos CNN + ridge con 48 modos | **0,34865** | **0,41486** | **0,20022** |
| Dos CNN + ridge con 240 características | 0,34895 | 0,41649 | 0,19913 |

Mayo y junio muestran medias de tres semillas emparejadas (0, 17, 42) y las CNN usan sus checkpoints seleccionados en el propio bloque. El ridge es determinista y cada ensamble asigna el mismo peso a sus miembros en unidades físicas. Antes de evaluar abril se fijó el candidato de 48 modos, con la compacta a 18 épocas y la oficial a 21. En abril se usaron 1262 horas anteriores al 16 para ajustar y 87 mapas posteriores para evaluar, con semilla 0. Este bloque es anterior en el calendario a los de desarrollo. Todos los ajustes, incluidas las climatologías y la PCA, usan solo fechas anteriores a su evaluación.

El tercer miembro de 48 modos mejoró el promedio de dos CNN en los seis pares de desarrollo. La ventaja conservó su signo al retirar cualquier día de cada comparación y en la comprobación de abril. En abril los RMSE del promedio doble y triple fueron 7,494 y 7,318 pp de RH, 0,794 y 0,776 K de T, 1,437 y 1,413 m/s de U, y 1,256 y 1,236 m/s de V. En desarrollo, la variante con armónicos consiguió una media ligeramente mayor en el ensamble, aunque rindió peor como modelo individual. Se conserva la selección previa a abril.

El reajuste local usa las 2935 horas etiquetadas. El checkpoint conjunto y el CSV se guardan en `runs/weather-embedding-final-v2/`. En la primera verificación, la precisión por defecto de cuDNN en una sesión nueva produjo discrepancias de hasta 0,008 frente al CSV. Se fijaron convoluciones FP32 deterministas para el ensamble en inferencia. El test oficial solo interviene en la exportación y su comprobación. Para adoptar esta variante en la entrega competitiva sigue pendiente verificar la regla de ensambles e integrarla como configuración de entrega en el notebook.

Para reproducir desde la raíz con directorios de salida nuevos, usar estas órdenes. Repetir el primer comando con semillas 17 y 42 y una salida distinta. El comparador recupera los controles locales del mismo corte y dataset o los entrena cuando faltan. Los JSON conservan los scores por variable, la sensibilidad diaria, las fechas, las versiones y las huellas de los datos y del código.

```bash
python -m proposals.weather_embedding.compare --device cuda --seed 0 --output runs/repro-embedding-dev-0
python -m proposals.weather_embedding.compare --device cuda --confirm --output runs/repro-embedding-abril
python -m proposals.weather_embedding.final --device cuda --output runs/repro-embedding-final
python -m app.ejemplo_producto --pesos runs/repro-embedding-final/model.pt --dispositivo cuda
```

## Optimización de variables y comprobaciones temporales · 6 de diciembre de 2026

El control combina ridge sobre 48 componentes principales de GFS y dos CNN. En desarrollo cada cifra es la media de tres scores, uno por semilla de las CNN. La métrica se calcula sobre RH/T/U/V a intervalos de tres horas. Para los experimentos de entradas se mantuvieron las mismas CNN, los pesos por tercios y las ventanas causales. [Literatura](research/LITERATURE_REVIEW.md) · [Protocolo](EXPERIMENTAL_PLAN.md)

| Variante del ensamble | 16–31 mayo | 1–15 junio | 1–15 abril, comprobación |
|---|---:|---:|---:|
| Control de 48 componentes | 0,348651 | 0,414856 | 0,144732 |
| Peso global de ridge aprendido en marzo | 0,348648 | 0,414732 | — |
| Peso de ridge por variable aprendido en marzo | 0,347884 | 0,414198 | — |
| Corrector local sobre ridge con campos GFS y rapidez | 0,348621 | 0,414860 | — |
| Corrector local + déficit de presión de vapor | 0,348688 | 0,414868 | — |
| Corrector local + abrigo a barlovento | 0,348660 | 0,414917 | — |
| Corrector local + ambos derivados | 0,348728 | 0,414924 | — |
| Ridge con tendencias a una y dos horas | **0,351256** | **0,417260** | 0,143347 |

**Calibración.** Se entrenaron ambas CNN a épocas fijas (18 y 21) y el ridge con fechas anteriores a cada bloque de marzo. Los días 8–15 aportaron 64 mapas para calibración y los días 16–31 otros 88. Se minimizó el promedio de RMSE relativos con una penalización cuadrática de 0,02 hacia un peso de 1/3. Las dos CNN compartieron el peso restante. El ajuste produjo un peso único de 0,321 y pesos de 0,255/0,278/0,354/0,387 por canal RH/T/U/V. Al aplicarlos congelados en mayo y junio, los pesos por variable perdieron los seis pares frente al promedio fijo. Los artefactos incluyen los términos de ajuste y las correlaciones de los errores. [Código de calibración](../proposals/calibrated_ensemble/compare.py) · Corrida local (`runs/calibrated-weather-v2/comparison.json`)

**Variables físicas.** Se calculó VPD a partir de T y RH en GFS, antes del remapeo. El índice de abrigo combina viento remapeado y obstáculos del DEM hasta 15 km a barlovento. Ambos derivados redujeron el error de viento, pero incrementaron los errores de RH y T. El aumento medio de score frente al control fue inferior a 0,0001 en ambos bloques y cambió de signo según la semilla. [Ablaciones físicas y reproducción](../proposals/terrain_ridge/README.md)

**Tendencias.** Se proyectaron las diferencias de los cuatro campos GFS con respecto a una y dos horas antes sobre los mismos 48 modos espaciales. Las 144 características usan constantes estimadas en el ajuste de cada bloque. Las tendencias ganaron seis de seis pares de desarrollo y conservaron su ventaja al retirar cualquier día. Antes de puntuar abril se fijaron pesos iguales, semilla 0 y épocas 18/21. Sobre 120 mapas con 903 horas de ajuste, el score bajó 0,00139 y subieron los cuatro RMSE. También bajó al restringir el cálculo a las 118 ventanas con historial completo. Se conserva como variante experimental. [Método y reproducción](../proposals/temporal_embedding/README.md) · Comprobación local (`runs/temporal-embedding-confirm-v1/comparison.json`)

Para reproducir la calibración y las ablaciones físicas desde un clon, generar primero los controles de desarrollo. Los comandos requieren los datos oficiales y directorios de salida nuevos.

```bash
python -m proposals.weather_embedding.compare --device cuda --seed 0 --output runs/weather-embedding-dev-v2-s0
python -m proposals.weather_embedding.compare --device cuda --seed 17 --output runs/weather-embedding-dev-v2-s17
python -m proposals.weather_embedding.compare --device cuda --seed 42 --output runs/weather-embedding-dev-v2-s42
python -m proposals.calibrated_ensemble.compare --device cuda --output runs/repro-calibracion
python -m proposals.terrain_ridge.compare --device cuda --output runs/repro-variables-fisicas
```

### Promedio de semillas, entrenamiento final y paridad

Se fijaron seis CNN (compacta y oficial por cada semilla 0, 17 y 42) y un único ridge de 48 componentes de la hora actual. Cada CNN aporta 1/9 de la predicción y la regresión aporta 1/3. El control operativo anterior usaba las dos CNN de semilla 0 y el mismo tipo de regresión. Las columnas de la tabla son scores locales calculados sobre las mismas horas en cada fila.

| Bloque | Mapas | Control semilla 0 | Media de scores de tres controles | Score al promediar predicciones |
|---|---:|---:|---:|---:|
| 16–31 mayo, desarrollo | 119 | 0,35140 | 0,34865 | 0,35281 |
| 1–15 junio, desarrollo | 120 | 0,41468 | 0,41486 | 0,41973 |
| 1–7 marzo, comprobación prefijada | 54 | 0,28692 | 0,28667 | 0,28840 |
| 16–30 junio, reserva histórica | 112 | 0,35877 | 0,35456 | 0,35797 |

La nueva combinación mejora al control operativo en tres periodos. En la reserva histórica gana el control de semilla 0. El signo de las cuatro diferencias se mantiene al retirar cualquier día completo de su bloque. Marzo tiene solo 288 horas anteriores para el ajuste y la reserva de junio ya había intervenido en diagnósticos históricos. Por ello se conserva tanto el ensamble multisemilla como el candidato de menor coste. [Resultados por canal y semilla](../proposals/seed_ensemble/README.md)

**Entrenamiento e inferencia.** Con las 2935 horas oficiales se ejecutaron dos entrenamientos independientes, uno por CLI y otro ejecutando localmente en orden las celdas del notebook en fase `final_multisemilla`. Los pesos y CSV de ambas corridas quedaron en `runs/weather-seed-average-final-v1/` y `runs/cnn-20261206-130912-372268/multisemilla/`. En CUDA, la app reprodujo exactamente los cuatro valores a tres decimales de los 646 800 IDs de cada CSV con los pesos de su respectiva corrida. Entre reentrenamientos, 2846 filas difirieron en al menos una columna tras el redondeo, con diferencia absoluta máxima de 0,001. Los pesos ridge coincidieron y las CNN tuvieron diferencias de hasta 0,0000055 entre tensores. Para reproducir un envío concreto hay que distribuir el checkpoint de esa misma corrida.

El checkpoint conjunto ocupa 11 835 347 bytes. En la RTX 4070 Laptop, con un lote de 24 ventanas ya preparadas, cinco calentamientos y 30 mediciones sincronizadas, la mediana fue 8,09 ms frente a 2,93 ms para el ensamble anterior. El cronometraje cubre la inferencia con pesos cargados. Pasaron 24 pruebas de dimensiones, unidades, remapeo, entrenamiento, calibración, checkpoints y formato de envío. La comprobación del notebook fue local, sin kernel de Kaggle o Colab. El score de la competición sigue pendiente de envío.

```bash
python -m proposals.weather_embedding.final --average-seeds --device cuda --output runs/repro-final-semillas
python -m app.ejemplo_producto --pesos runs/repro-final-semillas/model.pt --dispositivo cuda
```

### Verificación de los avances para el repositorio

Se volvieron a ejecutar las 24 pruebas y se verificaron los cuatro CSV locales documentados. Las columnas `id,RH,T,U,V`, el orden y la unicidad de los 646 800 IDs coinciden con la plantilla, y las predicciones son finitas. Se repitió en CUDA la inferencia de los dos checkpoints multisemilla mediante el cargador y predictor de la app. Cada salida coincidió con su CSV y la diferencia entre los dos reentrenamientos se confirmó en 2846 filas con un máximo de 0,001. Las rutas y huellas SHA-256 identifican los pares exactos de pesos y CSV. [Inventario de corridas](../models/README.md)

Se prepararon para versionar las 58 fichas bibliográficas y los 421 registros de búsqueda mediante dos excepciones específicas en `.gitignore`. Se retiraron los parámetros de acceso de una URL temporal. Los datos oficiales y las salidas de las corridas siguen excluidos. Quedó pendiente la confirmación de la regla de ensambles en la página oficial, así como la elección de la corrida que se presentará en Kaggle. [Protocolo bibliográfico](research/SCOPING_PROTOCOL.md) · [Reglas de Kaggle](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/rules)



## 6 de diciembre de 2026 · Integración de los dos conjuntos

Mezcla fija 50/50 de Exp-21-22C y final-1206-1510. El segundo mejoró de 0,45955 a 0,46116 en la media H1/H2 sobre el conjunto anterior. La mezcla exterior carece de una comparación H2 emparejada. Se adoptó su proporción antes de evaluar un envío público.

En la RTX 4060 se contrastó la salida de la app con cada envío individual y con su mezcla guardada. Se corrigieron los signos de la derivada de viento y del laplaciano del DEM en inferencia, se compartieron los rasgos de entrenamiento y se restituyó la precisión del GFS en el banco de análogos. Se garantizó el mismo tamaño de lote para la CNN de Joaquín al proporcionar historia previa. El componente de Joaquín coincide al milésimo en todas las filas. En el conjunto final los RMSE de paridad son [0,000340, 0,000152, 0,000190, 0,000179] para RH/T/U/V y los máximos absolutos [0,002, 0,001, 0,032, 0,026]. Son diferencias frente a archivos de predicciones, sin etiquetas del test.
