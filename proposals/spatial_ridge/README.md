# CNN residual con regresión ridge por celda

La arquitectura `spatial_ridge` aprende dos escalas de corrección. Una regresión estima la respuesta habitual de cada celda WRF a las anomalías actuales de GFS. La CNN estima cuánto ajustar esa predicción según el relieve, la hora UTC y los tres mapas meteorológicos más recientes. Ambas ramas se guardan en un mismo checkpoint.

## Fundamento

En los controles del proyecto, calibrar una ganancia por variable ya mejoró la referencia lineal en mayo y junio. Hofer y colaboradores encontraron que la capacidad de los predictores de temperatura en la Cordillera Blanca variaba entre estaciones del año y destacaron la importancia de controlar la periodicidad. Serifi y colaboradores evaluaron redes que aprenden el error de una referencia y encontraron diferencias según la variable. A partir de esos precedentes probamos si una referencia multivariable local ayuda a una CNN de capacidad fija. El ajuste ridge y sus penalizaciones son elecciones del experimento. [Resultados previos](../../docs/DECISION_LOG.md) · [Hofer et al., 2015](https://gmd.copernicus.org/articles/8/579/2015/) · [Serifi et al., 2021](https://doi.org/10.3389/fclim.2021.656479)

## Recorrido de una predicción

1. Restar a cada campo GFS actual su climatología de esa hora UTC y remapear las cuatro anomalías a WRF por latitud y longitud.
2. En cada celda, multiplicar el vector de anomalías por su matriz de 4 × 4. Por ejemplo, el pronóstico local de U puede depender de ambas componentes de viento. Sumar la climatología horaria WRF.
3. Sumar la corrección de la CNN compacta, expresada en unidades físicas mediante las escalas del ajuste. El encoder opera en 17 × 13 y el decodificador combina sus características remapeadas con el DEM y los ocho mapas aprendidos en 70 × 35. La salida inicial de la CNN es cero.

La regresión usa las horas anteriores al corte. Los predictores se dividen por su raíz cuadrática media sobre todas las horas y celdas de ajuste. Para cada celda se acumulan en float64 los productos medios entre predictores ($G_p$) y entre predictores y anomalías WRF ($C_p$). Se resuelven dos sistemas lineales:

$$
(\bar G + 0.01 I) W_{regional}=\bar C,\qquad
(G_p + 0.25 I) W_p=C_p+0.25 W_{regional}.
$$

La barra indica una media espacial. La segunda penalización acerca las estimaciones locales a la regional cuando el historial aporta poca información. Las matrices se convierten a unidades físicas y se congelan durante el entrenamiento de la CNN. Hay 54 132 parámetros entrenados por gradiente y 39 200 coeficientes de regresión ajustados previamente. La ubicación de cada coeficiente corresponde a una celda de esta grilla fija.

## Reproducción

Desde la raíz del repositorio, el siguiente comando entrena una semilla en el bloque de desarrollo de junio. El checkpoint se carga desde la app con `--pesos`. La fase `dev` del notebook también incluye la arquitectura.

```powershell
.\.venv\python.exe -m train.cnn --architecture spatial_ridge --seed 0 --device cuda --output runs/spatial_ridge/repro-junio
```

Para reproducir los seis entrenamientos de desarrollo con la configuración registrada, ejecutar desde Python en la raíz:

```python
from pathlib import Path
from train.cnn import Config, DEV_START, HOLDOUT_START, locate_data, run

root = Path("runs/spatial_ridge/repro-dev")
for start, end in (("2024051600", DEV_START), (DEV_START, HOLDOUT_START)):
    for seed in (0, 17, 42):
        run(locate_data(), root / f"{start}-s{seed}", Config(architecture="spatial_ridge", seed=seed),
            target_device="cuda", dev_interval=(start, end))
```

El siguiente comando reproduce la comprobación adicional de mayo con épocas y semilla fijadas. Cada ejecución necesita un directorio nuevo. Los scores por semilla y la decisión para la entrega figuran en el [registro de resultados](../../docs/DECISION_LOG.md#regresión-ridge-por-celda-y-cnn-residual--30-de-noviembre-de-2026).

```powershell
.\.venv\python.exe -m proposals.spatial_ridge.confirm --device cuda --output runs/spatial_ridge/repro-mayo-fijo
```
