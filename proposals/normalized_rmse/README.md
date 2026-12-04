# CNN compacta con RMSE normalizado por variable

**Evaluación completada el 28 de noviembre de 2026.** La media de cuatro RMSE normalizados mejoró el score en tres de los seis pares. Se conserva MSE para la entrega. [Resultados por semilla y variable](../../docs/DECISION_LOG.md#pérdida-rmse-normalizada-por-variable)

## Reproducción

Desde la raíz, ejecutar una corrida de junio con `python -m train.cnn --loss rmse --device cuda --seed 0 --output runs/repro-rmse-junio-s0`. La fase de desarrollo del notebook incluye la entrada `corrected-rmse`. Para reproducir los seis entrenamientos desde Python:

```python
from pathlib import Path
from train.cnn import Config, DEV_START, HOLDOUT_START, locate_data, run

data = locate_data()
root = Path("runs/normalized_rmse/reproduccion")
root.mkdir(parents=True, exist_ok=False)
for start, end in (("2024051600", DEV_START), (DEV_START, HOLDOUT_START)):
    for seed in (0, 17, 42):
        run(data, root / f"{start}-rmse-s{seed}", Config(seed=seed, loss="rmse"),
            target_device="cuda", dev_interval=(start, end))
```

El comando `python -m proposals.normalized_rmse.compare --candidates runs/normalized_rmse/reproduccion` comprueba fechas, configuraciones, datos, constantes y denominadores y emite el desglose en JSON. Los controles de esta evaluación están en `runs/normalized_rmse/mse-controls-v1`. Para regenerarlos, repetir el bucle con otra raíz, `Config(seed=seed)` y subdirectorios `f"{start}-cnn-s{seed}"`, y pasar esa raíz con `--controls`. También se pueden contrastar los [controles históricos](../grouped_heads/README.md) con `--controls runs/grouped_heads/dev-v1`.

## Por qué esta comparación

La compacta con MSE superó a la CNN oficial en las seis comparaciones de desarrollo. Su margen medio fue +0,00459 en mayo y +0,01338 en junio. En mayo ganó sobre todo en humedad y temperatura, y el RMSE medio de ambas componentes de viento aumentó. Además, la oficial ganó por 0,01011 en la reserva temporal. Ampliar el contexto con una U-Net y especializar las salidas tampoco dio una ventaja consistente entre semillas. Por eso conviene aislar una decisión que todavía no se ha medido y afecta directamente a las cuatro variables. [Registro de experimentos](../../docs/DECISION_LOG.md)

Serifi et al. aportan el antecedente de aprender el error de una referencia meteorológica. Aquí la referencia elegida combina el ciclo diario de WRF con la anomalía instantánea de GFS. La motivación específica para cambiar la pérdida proviene de la métrica del reto, que promedia cuatro cocientes de RMSE. [Serifi et al.](https://doi.org/10.3389/fclim.2021.656479) · [Formulación del proyecto](../../docs/research/MATHEMATICAL_FORMULATION.md)

## Modelo y recorrido de la señal

~~~mermaid
flowchart TD
    A["GFS de las tres últimas horas y hora UTC<br/>14 canales en 17 × 13"] --> B["Encoder de 32 canales<br/>dos convoluciones 3 × 3 con GELU"]
    B --> C["Remapeo bilineal por coordenadas<br/>32 canales en 70 × 35"]
    C --> D["Concatenación de 41 canales"]
    Z["Elevación normalizada y ocho mapas aprendidos"] --> D
    D --> E["Dos convoluciones 3 × 3 con GELU<br/>y salida conjunta 1 × 1 de cuatro canales"]
    E --> F["Predicción WRF = base + corrección escalada"]
    X["Climatología WRF por hora<br/>+ anomalía GFS interpolada"] --> F
    F --> G["Error normalizado por variable"]
    Y["WRF de entrenamiento"] --> G
    G --> H["Control MSE<br/>promediar los cuatro errores cuadráticos medios"]
    G --> I["Candidata RMSE<br/>sacar cuatro raíces y promediarlas"]
~~~

La red tiene **54 132 parámetros**. Para cada hora y celda produce RH, T, U y V en unidades físicas. La última capa empieza en cero y la primera predicción recupera la base corregida. Ambas versiones de la pérdida se aplican a esa misma salida durante el entrenamiento. El pronóstico de la app requiere únicamente la ruta hasta la predicción WRF. [Arquitectura y unidades](../../docs/research/MODEL_ARCHITECTURES.md) · [Implementación del modelo](../../app/downscaling.py)

## Qué cambia matemáticamente

Sea $s_c$ el RMSE de la climatología horaria WRF para la variable $c$, calculado solo en las horas del ajuste. Para un minibatch con $N$ pares hora-celda, se calcula primero el error cuadrático medio adimensional de cada variable:

$$
q_c=\frac{1}{N}\sum_{i=1}^N\left(\frac{\widehat Y_{ic}-Y_{ic}}{s_c}\right)^2.
$$

| Control actual | Candidata |
|---|---|
| $L_{\rm MSE}=\frac14\sum_c q_c$ | $L_{\rm RMSE}=\frac14\sum_c\sqrt{q_c+10^{-8}}$ |

La raíz cambia el peso marginal de cada variable en ese lote. En el control, $\partial L/\partial q_c=1/4$. En la candidata vale $1/(8\sqrt{q_c+10^{-8}})$. Por ejemplo, con RMSE normalizados de 0,8 y 0,4, una misma reducción pequeña del **error cuadrático** cuenta aproximadamente el doble en la segunda variable. Así puede cambiar el equilibrio entre canales, incluso si el viento sigue siendo el más difícil. La dirección del cambio en U y V es una pregunta experimental.

El término $10^{-8}$ estabiliza el gradiente cerca de cero. El entrenamiento usa escalas del ajuste y raíces por minibatch. Para seleccionar la época se acumulan errores cuadrados sobre **todo** el bloque, se saca una raíz por variable y se divide por el RMSE de la climatología en ese mismo bloque. Ambas operaciones de agregación pueden ordenar dos modelos de manera distinta. [Evaluador y pérdida actual](../../train/cnn.py)

## Experimento emparejado

| Desarrollo de 2024 (UTC) | Horas anteriores de ajuste | Mapas evaluados cada 3 h | Score medio del control MSE |
|---|---:|---:|---:|
| 16–31 de mayo | 1 880 | 119 | 0,31478 |
| 1–15 de junio | 2 239 | 120 | 0,37913 |

1. Entrenar **seis candidatas**, con semillas 0, 17 y 42 en cada bloque. Usar la compacta corregida, cabeza inicializada en cero, DEM, ocho mapas, lote 32, 25 épocas, AdamW, tasa máxima 0,002, decaimiento 0,0001 y OneCycleLR. Fijar el peso auxiliar de viento en cero. Construir las ventanas por partición y ajustar las estadísticas con todas las horas anteriores al corte.
2. Emparejar cada candidata con la compacta MSE de la misma fecha y semilla en las corridas de cabezas compartidas. Verificar índices, hashes de datos, escalas, denominadores, opciones deterministas, inicialización y orden de lotes. Si cambia una condición que afecte la comparación, volver a ejecutar el control correspondiente. La CNN oficial sirve de referencia externa a esta ablación. [Controles existentes](../../proposals/grouped_heads/README.md)
3. Seleccionar en cada corrida la época con mayor score a cadencia de tres horas. Registrar la diferencia emparejada $\Delta S=S_{\rm RMSE}-S_{\rm MSE}$, los cuatro RMSE en unidades físicas, los cuatro cocientes relativos y la mejor época. Con cada checkpoint fijado, recalcular $\Delta S$ excluyendo un día por turno. Informar también la media de las tres semillas para cada bloque.
4. **Criterio propuesto antes del entrenamiento.** Adoptar la pérdida candidata si las seis diferencias son positivas y la ventaja persiste al excluir cualquier día de cada bloque. Si cambia el signo o hay empate, conservar MSE y documentar en qué variable, fecha o semilla apareció la diferencia. La reserva del 16–30 de junio ya se consultó y el test de julio–agosto se destina a inferencia. [Protocolo temporal](../../docs/EXPERIMENTAL_PLAN.md)

## Especificación y pruebas de aceptación

El entrenador ofrece MSE como valor predeterminado. Para RMSE, reduce los tres primeros ejes del tensor de errores cuadrados normalizados (lote × latitud × longitud × variable), suma el épsilon, saca la raíz y promedia los cuatro canales. Cada corrida guarda el nombre de la pérdida y el épsilon utilizado en `results.json`. El checkpoint de inferencia contiene las constantes y los pesos necesarios.

Antes de las seis corridas, contrastar el cálculo con cuatro errores conocidos en un lote sintético, comprobar gradientes finitos con predicción perfecta y repetir tras cambiar coherentemente las unidades de una variable y su escala. Con error exactamente cero, la candidata vale $10^{-4}$ y el gradiente respecto a la predicción vale cero. Verificar que el control reproduce la pérdida actual y que ambas opciones producen un escalar incluso en un lote de un solo instante. Ejecutar las pruebas existentes de dimensiones, remapeo, recarga y exportación. La decisión final se registrará junto con los seis pares de resultados y sus diferencias por canal.
