# Plan de implementación, entrenamiento y validación

El [estado del 4 de diciembre](PROJECT_STATUS.md) resume las etapas ejecutadas, la configuración fijada y las verificaciones pendientes. Las tablas siguientes conservan el protocolo que guió los experimentos.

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
