# Plan de implementación, entrenamiento y validación

## Prioridades para mejorar el ensamble · 6 de diciembre de 2026

Las tres comparaciones de esta sección ya se ejecutaron. Las tendencias mejoraron los dos bloques de desarrollo y retrocedieron en la comprobación de abril. El contraste posterior usó tres semillas por familia de CNN, conservando un tercio del peso para la regresión de 48 componentes. [Resultados por experimento y decisión](DECISION_LOG.md#optimización-de-variables-y-comprobaciones-temporales--6-de-diciembre-de-2026) · [Comparación de semillas](../proposals/seed_ensemble/README.md)

El promedio de CNN compacta, CNN oficial y ridge con 48 componentes sirvió como control. Añadir la regresión al promedio de dos CNN aportó +0,01325 en mayo, +0,01620 en junio y +0,01581 en abril. La tabla conserva el diseño de las comparaciones posteriores. La variante con armónicos únicamente en V sigue como hipótesis exploratoria. [Resultados de los tres miembros](DECISION_LOG.md#embeddings-meteorológicos-y-ensambles)

| Experimento, en orden | Cambio y control | Qué medir para decidir |
|---|---|---|
| 1. Peso del ridge por variable | Mantener las dos CNN a partes iguales dentro de su promedio. Para cada salida combinar ese promedio y ridge con un peso entre 0 y 1, penalizando la distancia respecto al peso actual de 1/3. Generar predicciones de calibración en bloques sucesivos: en cada uno entrenar los miembros solo con fechas anteriores y fijar sus épocas antes de predecir. | Comparar pesos iguales, un peso global y cuatro pesos. Guardar pesos, correlaciones entre errores y cambios en los cuatro RMSE. Aplicar los pesos congelados al siguiente bloque. |
| 2. Embedding temporal | Conservar los 48 modos de la hora actual. Añadir sus diferencias a una y dos horas, usando la misma PCA del ajuste, las ventanas por timestamp y la sustitución de huecos del entrenador. Comparar por separado con añadir armónicos únicamente a V. | Diagnosticar por hora, variable y presencia de huecos. Medir el aporte marginal al promedio con las mismas CNN. Las diferencias de GFS ya ayudaron a la referencia lineal y su aporte al ensamble sigue abierto. |
| 3. Relieve y viento | Comprobar primero si U/V tienen sesgo repetido por sector y posición en el valle. En ese caso incorporar un índice de abrigo a barlovento calculado con el DEM y la dirección GFS. Prefijar radio y sectores antes de evaluar. Usar valor neutro en calma. | Medir U y V por sector y rapidez, además del score total. Contrastar con el mismo modelo sin el canal. La proyección local sobre pendiente ya empeoró V en ambos bloques. [Estudio de abrigo](https://doi.org/10.1175/JHM-D-16-0054.1) |

**Diagnóstico exploratorio.** En el ensamble de 48 modos el RMSE de V relativo a climatología fue 0,810 en mayo, 0,830 en junio y 0,902 en abril. Con los armónicos bajó en los tres bloques, mientras que RH empeoró en los tres. Como el score promedia cuatro cocientes independientes, se puede calcular exactamente el score de conservar RH/T/U y usar solo V del ensamble con armónicos. A partir de los JSON existentes se obtiene 0,34985 en mayo, 0,41559 en junio y 0,20029 en abril. La regla se eligió después de observar esos periodos. Estos números miden el tamaño de la oportunidad y requieren una prueba en otras fechas.

**Protocolo.** Antes de ejecutar, reservar dentro del histórico un intervalo etiquetado sin evaluación previa para estas decisiones, verificar su cobertura y usar únicamente fechas anteriores para entrenamiento y calibración. Mantener el test para inferencia. En desarrollo, comparar las mismas semillas y reconstruir el score a cadencia de tres horas desde las sumas de error de cada bloque. Promover un candidato si mejora el control en ambos bloques de desarrollo, la diferencia positiva sobrevive al retirar días completos y se confirma a configuración fija en el intervalo reservado. Con evidencia ambigua, conservar el ensamble de 48 modos. Registrar tamaño de la mejora, coste y RMSE por variable.

**Lecturas aplicables.** La comparación de ponderaciones multimodelo motiva incluir siempre el promedio uniforme como control. El trabajo de Hofer et al. en la Cordillera Blanca motiva estudiar si el historial aporta información después de descontar el ciclo horario. El trabajo sobre abrigo topográfico evalúa rapidez de viento en estaciones, por lo que la transferencia a componentes U/V de WRF debe medirse localmente. [Pesos en ensambles meteorológicos](https://doi.org/10.1175/2009MWR2893.1) · [Periodicidad en la Cordillera Blanca](https://gmd.copernicus.org/articles/8/579/2015/) · [Viento y terreno](https://doi.org/10.1175/JHM-D-16-0054.1)

## Próximos pasos · 5 de diciembre de 2026

La CNN compacta de 54 132 parámetros lideró en desarrollo (0,31478 en mayo y 0,37913 en junio), mientras que la oficial adaptada obtuvo 0,33693 frente a 0,32682 de la compacta en la reserva de junio con semilla 0. Allí la compacta tuvo menor RMSE en T y la oficial en RH, U y V. El RMSE de V aún fue el 85,0 % del climatológico con la compacta y el 82,6 % con la oficial. El resultado justifica conservar ambas referencias y revisar en qué días y regímenes pierden precisión. [Estado del proyecto](PROJECT_STATUS.md#resultados-y-decisiones) · [Corridas y decisiones](DECISION_LOG.md)

### Literatura

- Priorizar estudios primarios sobre temperatura nocturna en valles de la Cordillera Blanca, emulación horaria de WRF con GFS y corrección de U/V dependiente del relieve. Buscar primero en Google Scholar, Crossref u OpenAlex y seguir las citas hacia el artículo original. Usar, por ejemplo, `("Cordillera Blanca" OR "Santa basin") AND ("cold-air pooling" OR "temperature inversion" OR "valley wind")`, `GFS AND WRF AND hourly AND downscaling AND (Andes OR mountain)` y `("near-surface wind" OR "wind components") AND downscaling AND ("terrain shelter" OR "topographic exposure")`.
- Deduplicar por DOI y guardar consulta, fecha, región, resolución, variable, fuente de entrada y de referencia, partición temporal y una ablación que se pueda trasladar al reto. Priorizar comparaciones con cortes cronológicos y distinguir entre etiquetas WRF y observaciones. Carhuancho et al. fundamentan la hipótesis recurrente y Hofer et al. orientan el control de periodicidad. GeoDS aporta una definición direccional de exposición basada en terreno vecino y la evalúa para precipitación. Un estudio reciente de sesgos de viento justifica examinar terreno y hora, con mediciones a alturas de aerogenerador. [Carhuancho et al.](https://doi.org/10.1016/j.aiig.2025.100143) · [Hofer et al.](https://gmd.copernicus.org/articles/8/579/2015/) · [GeoDS](https://gmd.copernicus.org/articles/19/1075/2026/) · [Pogumirskis et al.](https://wes.copernicus.org/articles/11/4407/2026/)
- La revisión del 6 de diciembre dejó preparadas la matriz de 58 fichas y la bitácora de 421 resultados para versionarlas. Los dos archivos bibliográficos tienen excepciones específicas en `.gitignore`. [Protocolo de búsqueda](research/SCOPING_PROTOCOL.md) · [Reglas de exclusión](../.gitignore)

### Arquitectura

| Prioridad | Comparación | Decisión que informa |
|---|---|---|
| Entrega | Reproducir en Kaggle o Colab el notebook actual de la compacta, cargar los pesos resultantes en la app y revisar el CSV y el mapa de la demo. | Mantener como candidata la configuración fijada mientras se completa la reproducción. El checkpoint y el CSV locales ya existen. El README indica cierre el 8 de diciembre a las 23:59, hora de Lima. |
| Mayor señal medida | Evaluar el promedio fijo 50/50 en unidades físicas contra ambas CNN, con las épocas fijadas previamente y los mismos bloques. Ganó los seis pares exploratorios y obtuvo 0,21124 en el bloque adicional del 1 al 15 de mayo. | Confirmar primero con las bases u organizadores si el ensamble es admisible. Si se admite y se adopta, reproducir ambos componentes y el promedio en el notebook y en el producto, y medir su coste. |
| Variables e hipótesis nuevas | Usar ridge como referencia estadística barata y la CNN compacta de una cabeza como control neuronal para las nuevas entradas. Mantener la U-Net pequeña como variante. | La referencia ridge mejoró antes de la CNN, pero el híbrido ganó dos de seis pares de desarrollo. La U-Net ganó tres de seis. Posponer ampliar el decodificador y probar ConvLSTM hasta aislar una señal física o temporal que lo justifique. |

Para un ensayo temporal barato, comparar la ventana actual con exactamente la misma ventana más dos indicadores binarios de retardo observado. Generarlos al resolver los timestamps dentro de cada bloque. Los siete mapas ganaron un solo par de seis, mientras que las diferencias temporales explícitas ayudaron en el modelo lineal. Separar el diagnóstico de huecos de la decisión sobre aumentar memoria temporal. [Ventanas compartidas](../app/windowing.py) · [Ablaciones](DECISION_LOG.md)

Para la altura relativa, comenzar con la CNN compacta. Una columna estática por píxel queda absorbida por el término base del modelo lineal local. Si se usa ridge para esta hipótesis, compartir coeficientes entre píxeles y comparar la interacción de altura relativa con hora o anomalía GFS. Para VPD y abrigo, la referencia lineal puede evaluar señales que varían en el tiempo.

### Integración de variables

| Orden | Entrada y punto de integración | Hipótesis y verificación |
|---|---|---|
| 1 | **Altura relativa** en m, DEM menos la media dentro de un radio métrico. Prefijar 15 km para la primera prueba, aproximadamente cinco celdas, y calcular la media con celdas válidas. Añadir un mapa WRF junto al DEM actual en el decodificador. | Medir RMSE y sesgo de T en el cuartil de menor altura relativa y por hora UTC, en especial antes del amanecer. Probar interacción horaria en una segunda ablación si aparece señal. Verificar bordes y que un DEM plano produzca cero. [Temperatura horaria en terreno complejo](https://doi.org/10.1002/joc.8796) |
| 2 | **Déficit de presión de vapor (VPD)** en kPa, derivado de T y RH físicas de GFS antes del remapeo. Empezar con un canal de la hora actual en el encoder y guardar su escala de ajuste por separado. | Medir RH por régimen seco y cercano a saturación, además del RMSE de T. Fijar la convención de saturación bajo cero y probar finitud y VPD cero a RH de 100 %. [Estimación de VPD](https://www.nature.com/articles/s41597-025-04544-5) · [Convención y cálculo](research/LITERATURE_REVIEW.md) |
| 3 | **Abrigo topográfico direccional**. Precalcular el relieve a barlovento por sectores del DEM y elegir el sector con U/V de la hora actual remapeados a WRF. Fijar radio, sectores y umbral de calma con el ajuste. | Medir U y V por separado, más sesgo por sector y rapidez. Probar dirección con vientos cardinales, terreno plano, calma y bordes. La pendiente proyectada ya ensayada elevó el RMSE medio de V en ambos cortes. [Abrigo y viento en estaciones](https://doi.org/10.1175/JHM-D-16-0054.1) · [Ablación local](DECISION_LOG.md#canal-de-viento-sobre-la-pendiente--28-de-noviembre-de-2026) |
| 4 | **Exposición solar potencial**, calculada con fecha UTC completa, coordenadas y normal al DEM. Incorporar en WRF y fijar cero de noche. | Considerarla si persiste sesgo de T por hora y orientación. Requiere propagar la fecha completa por entrenamiento e inferencia, que hoy entregan al modelo la hora UTC. El índice representa geometría solar bajo cielo despejado. [TopoSCALE](https://gmd.copernicus.org/articles/7/387/2014/) · [Inferencia compartida](../app/downscaling.py) |

El entrenamiento y el envío usan los archivos oficiales según el README. Los derivados anteriores se calculan con GFS, DEM, coordenadas y timestamps disponibles tanto en entrenamiento como en inferencia. El producto puede usar observaciones u otras fuentes para contextualizar la demo o contrastar heladas en una evaluación independiente. Las etiquetas del reto son simulaciones WRF y la validación con estaciones sigue pendiente. [Regla de datos](../README.md#3-construye-tu-producto-app) · [Reporte del producto](../REPORTE_PRODUCTO.md)

**Criterio para avanzar.** Empezar con una corrida emparejada por variable y bloque de desarrollo. Repetir con semillas 0, 17 y 42 solo la candidata con señal en ambos bloques. Usar 16–31 de mayo y 1–15 de junio, el mismo presupuesto, la misma cadencia de tres horas, ventanas por partición y normalización ajustada con fechas anteriores a cada corte. Exigir mejora media del score en ambos bloques, mayoría de pares favorables y comprobar si el signo depende de un día. Reportar los cuatro RMSE y los diagnósticos específicos de la tabla. La reserva de junio ya se consultó y sirve como comprobación histórica. Cuando haya un bloque etiquetado posterior sin consultar, fijar la configuración antes de puntuarlo. Julio y agosto del test quedan para inferencia y verificación del contrato de envío.

**Contrato de implementación.** Mantener las entradas y salidas públicas de cuatro canales en orden RH (%), T (K), U y V (m/s). GFS entra en 17×13 con latitud descendente. WRF y el DEM usan 70×35 con latitud ascendente. Agregar los derivados dentro del preprocesamiento compartido de `app/downscaling.py` y en la preparación de ventanas cuando corresponda. Guardar definición, opciones y escalas en el checkpoint con valores predeterminados compatibles con los pesos anteriores. Reutilizar las pruebas de remapeo, pérdida y exportación. Verificar paridad tras recargar el checkpoint en la app y respetar los 646 800 IDs y su orden. [Datos y geometría](research/PROJECT_CONTEXT.md) · [Métrica](research/MATHEMATICAL_FORMULATION.md)

## Protocolo inicial y experimentos ejecutados

El [estado del proyecto](PROJECT_STATUS.md) resume las etapas ejecutadas, las configuraciones reproducibles y las verificaciones pendientes. Las tablas siguientes conservan el protocolo que guió los experimentos.

**Prioridad.** Superar la CNN oficial y las referencias sin red en el score de cuatro variables, con evidencia en fechas posteriores a las de ajuste. Al 27 de noviembre de 2026 se completaron E00, E01 y la comparación de las cuatro bases de E03. La CNN compacta con anomalía GFS se seleccionó en desarrollo. [Resultados de las corridas](DECISION_LOG.md) · [Datos y resultados E00](research/PROJECT_CONTEXT.md) · [Score y pérdidas](research/MATHEMATICAL_FORMULATION.md) · [Arquitectura](research/ANDESNET_ARCHITECTURE.md)

## Particiones que se congelan antes del primer entrenamiento

| Bloque UTC de 2024 | Horas disponibles | Horas en cadencia Kaggle | Uso |
|---|---:|---:|---|
| Antes del 1 jun 00 | 2239 | 748 | Ajuste inicial. La última muestra disponible es 30 may 23. Usar todas las horas válidas para aprender. |
| 1 jun 00 a 15 jun 23 | 360 | 120 | Desarrollo. Comparar configuraciones y seleccionar época por el score cada tres horas. |
| 16 jun 00 a 30 jun 23 | 336 | 112 | Reserva temporal correspondiente al corte del starter. Evaluar una vez, tras congelar candidato y referencia. |
| Test, 2 jul–4 ago | 792 | 264 | Inferencia con decisiones congeladas y exportación por ID de la plantilla. |

1. Crear índices a partir del reloj UTC. Formar las ventanas dentro de cada partición. Para cada retardo de una o dos horas ausente, sustituirlo por el campo actual. Esta regla preserva el número de horas a predecir e impide compartir entradas entre bloques. Guardar índices y máscaras. El starter original construye ventanas antes de separar junio.
2. Ajustar normalización de X, climatologías horarias de X e Y y escalas de anomalías solo con el tramo de ajuste de esa corrida. Para cada bloque de evaluación, recalcular el RMSE de su climatología de referencia sobre las mismas filas que el candidato. Mantener la métrica horaria del starter como columna secundaria y la de cadencia Kaggle como primaria.
3. Comparar en desarrollo con la misma semilla, datos, minibatches y presupuesto. Informar el cambio en score total, los cuatro cocientes y el error por día. Para los finalistas repetir con semillas 0, 17 y 42, comparar diferencias emparejadas y sensibilidad al quitar días completos. Si la mejora cambia de signo entre semillas o depende de un día, conservar la opción más simple. Los píxeles vecinos y las horas consecutivas comparten información.
4. Fijar arquitectura, pérdidas, posprocesado y duración (mediana de las mejores épocas de desarrollo). Reajustar candidato y referencia con todos los datos anteriores al 16 jun y evaluar la reserva una vez. Comparar con los mismos denominadores y publicar el resultado aun si la mejora desaparece. Un resultado débil se registra como limitación. Seleccionar la configuración en desarrollo evita convertir la reserva en una segunda búsqueda.
5. Para la entrega, reajustar la configuración seleccionada y sus estadísticas con las 2935 horas de train y la duración fijada. Las fechas de julio/agosto y el ranking público quedan fuera de toda selección. La generalización demostrable se limita a nuevas fechas del mismo dominio.

## Secuencia de trabajo

| Etapa | Experimento controlado | Criterio para avanzar |
|---|---|---|
| E00 · completada | Climatología WRF, GFS bilineal y climatología WRF + anomalía GFS. Verificación del contrato de IDs y del remapeo. | Se obtuvieron 0,0000, −0,2315 y 0,2478 en desarrollo. Reproducirlos con tolerancia de 0,0001 en el notebook final. |
| E01 · infraestructura y CNN oficial | Reutilizar el evaluador, remapeo, CNN de ancho 64, mapa estático, DEM y reconstrucción por climatología. Añadir selección por cadencia Kaggle y ventanas por partición. | Registrar el resultado propio con el protocolo declarado y una exportación de prueba que reconstruya los IDs de la plantilla. |
| E03 · bases residuales y control directo | Con la CNN compacta de ancho 32 probar primero climatología WRF y luego climatología + anomalía GFS. Comparar también residual de GFS bruto y salida directa centrada. Mismos canales, inicialización de la corrección, escala y pérdida. | Identificar el efecto de la base usando los controles de ancho 32. Comparar el ganador con E01. |
| [Pérdida principal · completada](../proposals/normalized_rmse/README.md) | Con la base corregida se compararon MSE y media de RMSE normalizados por variable. | RMSE ganó tres de seis pares de desarrollo. Se conserva MSE para la entrega. |
| E06a, E05 · relieve | Añadir primero dos pendientes métricas del DEM. Medir por separado el efecto de los mapas aprendidos y de una rama estática con número de parámetros comparable. | Contrastar U y V en laderas y alturas, además del score global. |
| E02 · capacidad espacial | Probar una U-Net de una reducción frente a la CNN con la misma base e inputs. Igualar en lo posible parámetros o tiempo de GPU y registrar la diferencia. | Promover si supera la CNN compacta en desarrollo y se sostiene entre semillas. |
| E06b, E07 · errores espaciales y de viento | Si los diagnósticos lo justifican, probar por separado una cabeza de viento, pérdida de gradientes y pérdida de rapidez/dirección. Comparar siempre contra peso auxiliar cero. | Retener solo mejoras en la métrica primaria. Revisar errores en calma y sesgo por altitud. |
| E04, E08, E09 · condicionales | Antes de ConvLSTM comparar tres horas apiladas contra la hora actual y una ventana más larga. Para mezcla o ensamble medir complementariedad en desarrollo y comprobar las bases de la competencia. | Ante tiempo limitado, cerrar la entrega con la mejor red ya validada. |

Los identificadores E02–E09 conservan la relación con el plan inicial. La prueba más barata que aísla la base residual ahora precede a U-Net. Para explicar errores calcular RMSE, MAE y sesgo por variable, además de cortes por hora, altitud y pendiente, y rapidez/dirección para viento. Formar los intervalos de terreno con el DEM fijo y aplicar los mismos cortes a todos los modelos.

## Presupuesto y reproducibilidad

### Ablaciones E06a y E07 en la CNN compacta corregida

Entrenar un diseño factorial con y sin pendientes, y con peso auxiliar de viento 0 o 0,1. Usar las semillas 0, 17 y 42, 25 épocas, batch 32, la base corregida y el mismo score de desarrollo que en E03. Las derivadas este y norte del DEM en m/m codifican la magnitud y la orientación de la pendiente. Las distancias se obtienen de los ejes WRF en radianes con radio terrestre de 6371 km y corrección por el coseno de la latitud para el eje este. El checkpoint guarda los dos mapas junto con el DEM.

La pérdida suma al MSE normalizado un término auxiliar de rapidez y dirección. El primero es el MAE de rapidez dividido entre la norma de las dos escalas de ajuste del viento. El segundo promedia uno menos el coseno del ángulo en puntos con rapidez observada de al menos 1 m/s. El piso de 0,1 m/s en el denominador estabiliza la derivada cerca de una predicción nula. Umbral y peso son decisiones experimentales locales. El score oficial selecciona la época. [Fundamento en Wind-Topo y Ding et al.](research/LITERATURE_REVIEW.md)

Desde la raíz, para reproducir la variante combinada con semilla 17 y obtener los errores en el cuartil de mayor pendiente:

```bash
python -m train.cnn --device cuda --slopes --wind-weight 0.1 --seed 17 --output runs/repro-terrain-wind-s17
python -m train.wind_diagnostics runs/repro-terrain-wind-s17
```

Omitir `--slopes` o usar `--wind-weight 0` reproduce cada control. Comparar cada variante contra el control de la misma semilla. La reserva de la segunda mitad de junio ya se consultó en E03. Cualquier medición posterior en ella será una comprobación en fechas conocidas.

Primera corrida posterior al diagnóstico: PyTorch, semilla 0, AdamW con LR máximo 0,002, weight decay 0,0001, OneCycleLR y 25 épocas como el starter. Usar batch 32 y un pase corto de dos épocas para comprobar la infraestructura antes de cronometrar la corrida completa. Medir segundos por época y pico de VRAM en la RTX 4070 Laptop. Si no cabe el lote, usar 16 y acumular dos pasos, adecuando OneCycle al número de actualizaciones. Comparar modelos con el mismo presupuesto efectivo. Reservar las repeticiones de tres semillas para la referencia y el mejor candidato. El primer cronometraje determinará cuántas ablaciones caben antes del cierre.

Guardar por ejecución el commit, hashes de datos, índices, configuración, versiones reales de Python/PyTorch/CUDA, semillas de Python/NumPy/PyTorch, precisión y ajustes de determinismo, época, checkpoint, tiempo, VRAM, parámetros y scores por canal. Verificar PyTorch/CUDA en el entorno elegido. El producto debe cargar los mismos pesos, normalización, climatologías, orden de canales, grilla y reglas de ventanas del notebook. Guardar las constantes de inferencia como buffers o artefactos versionados por corrida y comprobar paridad tras la recarga. El estado del optimizador es prescindible en la entrega.

## Pruebas de aceptación

| Comprobación | Ejecutado en el diagnóstico | Pendiente para el notebook |
|---|---|---|
| Datos y dimensiones | Leídos los tres NPZ, incluidos tipos, ejes, orden, finitud, timestamps y huecos. | Contratos de entrada/salida para lote 1 y lote múltiple, normalización reversible, ausencia de fechas compartidas y prueba de hueco artificial. |
| Remapeo | Los 2450 centros caen dentro de GFS. La interpolación bilineal de rampas de latitud y longitud reconstruyó ambos ejes WRF con error < 0,000001°. | Repetir la prueba con el operador PyTorch en CPU/GPU y la rama multiescala. Comprobar esquinas y signos de U/V. |
| Score y pérdida | Score perfecto 1, climatología 0 y −0,25 al duplicar el RMSE de un solo canal respecto a climatología y dejar los demás iguales. | Comparar evaluador por lotes con cálculo completo, gradientes finitos, inversión de unidades, invariancia al cambiar unidades y cero corrección que recupere cada base física. |
| Submission | Se verificaron todas las filas, unicidad, índices, columnas, valores finitos y cobertura de 2450 celdas por hora en el CSV oficial. | Crear un tensor centinela que codifique tiempo, fila, columna y canal. Exportar por ID en orden de plantilla, releer y contrastar valores, incluso con IDs de entrada barajados. Exigir las mismas comprobaciones al CSV final. |

### Reproducir los tres scores sin entrenar

Ejecutar desde la raíz en un intérprete con las dependencias del repositorio. El ejemplo reutiliza la interpolación geográfica del producto, cuyas coordenadas GFS se comprueban contra el archivo estático. Procesar todo el bloque antes de calcular las raíces.

```python
import sys
import numpy as np

sys.path.insert(0, "app")
from ejemplo_producto import GFS_LATS, GFS_LONS, _interpolar_a_wrf

with np.load("data/train.npz") as tr, np.load("data/static.npz") as st:
    x, y, times = tr["X"], tr["Y"], tr["times"]
    np.testing.assert_allclose(st["gfs_lats"], GFS_LATS)
    np.testing.assert_allclose(st["gfs_lons"], GFS_LONS)
    lat, lon = st["wrf_lats"], st["wrf_lons"]

hours = np.array([int(t[-2:]) for t in times])
fit = times < "2024060100"
dev = (~fit) & (times < "2024061600") & (hours % 3 == 0)
assert fit.sum() == 2239 and dev.sum() == 120

def hourly_mean(field):
    return np.stack([field[fit & (hours == h)].mean(0, dtype=np.float64)
                     for h in range(24)])

def rmse(pred):
    return np.sqrt(np.mean((pred.astype(np.float64) - y[dev]) ** 2, axis=(0, 1, 2)))

clim = hourly_mean(y)[hours[dev]]
bilinear = _interpolar_a_wrf(x[dev], lat, lon)
anomaly = x[dev] - hourly_mean(x)[hours[dev]]
corrected = clim + _interpolar_a_wrf(anomaly, lat, lon)
denom = rmse(clim)
for name, pred in [("climatología", clim), ("bilineal", bilinear), ("corregida", corrected)]:
    errors = rmse(pred)
    print(name, errors.round(3), round(1 - (errors / denom).mean(), 4))
```

La entrega se cierra al ejecutar de principio a fin `train/submission_notebook.ipynb`, releer el CSV, recargar los pesos y reproducir un mismo lote desde el producto. Registrar la evaluación independiente y distinguirla del score público real cuando exista. [Entregables oficiales](../README.md)
