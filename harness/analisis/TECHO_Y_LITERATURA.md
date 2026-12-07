# Por qué cuesta pasar de ~0,5–0,6 y qué propone la literatura

## De dónde sale el techo

1. **Información de entrada limitada.** Solo hay 4 variables de superficie del GFS en 17×13 celdas. Los
   emuladores de modelos regionales que logran errores bajos usan decenas de predictores (niveles de presión,
   geopotencial, humedad específica, flujos) y la topografía a resolución completa. Aquí el GFS no ve la
   estructura vertical que controla vientos de valle, inversiones o nubosidad orográfica.
2. **El WRF tiene dinámica propia que el GFS no determina.** El WRF se reinicia cada día a las 00 UTC
   (salto de RH de 15,6 puntos entre 23 y 00 UTC contra ~8 en horas vecinas; la desviación de las anomalías
   de V baja de 2,27 a 0,62 m/s a las 00 UTC). Después el detalle fino crece hora a hora (spin-up). Esa parte
   es variabilidad interna: depende del estado del WRF y de procesos de pequeña escala, no del GFS. Para RMSE,
   lo óptimo es predecir su media condicional, y esa parte del error queda como piso.
3. **El viento es de alta dimensión.** Con 50 EOF solo se explica el 74 % de la varianza de las anomalías de V
   (94 % en RH). Un modelo con poca data (2935 horas, ~120 días de corridas) no puede aprender todos esos
   modos de forma estable.
4. **Cambio de estación.** Se entrena con feb–jun y el test es jul–ago (más seco y frío). Parte del error
   de RH y T es sesgo de nivel que persiste días.
5. **Poca data independiente.** Son ~120 corridas diarias del WRF. Cada corrida aporta horas muy
   correlacionadas, así que el número efectivo de ejemplos es mucho menor que 2935.

Por eso un score de 0,6 (error al 40 % del de la climatología en promedio) exige sobre todo bajar U y V, que
hoy están en cocientes de ~0,62 y ~0,75.

## Qué hace la literatura en problemas parecidos

| Trabajo | Idea | Qué podemos tomar |
|---|---|---|
| Vandal et al., 2017 (DeepSD, KDD) | CNN de super-resolución por etapas con topografía | Ya cubierto por las CNN con DEM |
| Baño-Medina et al., 2020 (GMD) | Comparación sistemática de CNN para downscaling (perfect prognosis) | CNN simples bien regularizadas compiten con modelos grandes con poca data |
| Doury et al., 2023 (Climate Dynamics) | Emulador de modelo regional: U-Net con campos grandes + forzantes y contexto temporal | Más contexto temporal y forzantes globales; entrenar con la salida del modelo regional |
| Mardani et al., 2023–2025 (CorrDiff) | ERA5 25 km → WRF 2 km: U-Net de regresión para la media + difusión para el residuo | Para RMSE importa la U-Net de regresión; la difusión mejora el realismo, no el RMSE |
| Carhuancho et al., 2025 (AIIG, referencia del reto) | CNN ligera como alternativa al WRF en los Andes | Línea base del dominio |
| Caruana et al., 2004; Lakshminarayanan et al., 2017 | Selección voraz de conjuntos; deep ensembles | Ya lo usamos; más diversidad entre familias rinde (+0,007 con la mezcla 50/50) |

## Palancas en orden de impacto esperado

1. **Ventana con horas futuras (t−3…t+3).** En validación (en curso) — ver `seguimiento/experimentos.csv`.
2. **Más peso a las semanas recientes** para el cambio de estación (configuraciones `*_r30/_r60/_r45`).
3. **Modelo por corrida diaria:** entra la secuencia GFS del día y salen los 8 campos puntuados a la vez
   (U-Net temporal o ConvGRU sobre la corrida). Aprovecha el reinicio a las 00 UTC y la coherencia temporal
   dentro de la corrida. Es la apuesta más grande que no se probó.
4. **Mezcla por variable y hora** (MoE liviano): pesos distintos para cada variable y para las 00 UTC.
5. **Más semillas y familias** en el conjunto final.

Las opciones con difusión, GAN o modelos fundacionales mejoran el realismo visual o necesitan predictores que
no tenemos; no bajan el RMSE con esta data.
