# AndesNet y la primera arquitectura candidata

**Propuesta para la primera ronda.** Conservar del starter el contexto en la grilla GFS, el remapeo de características por coordenadas y la hora UTC. Probar una CNN compacta que corrige la referencia «climatología WRF + anomalía GFS» en una única pasada. La elección definitiva se hará con el score normalizado de cuatro canales. [Diagnóstico y referencias medidas](PROJECT_CONTEXT.md) · [Definición de las salidas](MATHEMATICAL_FORMULATION.md)

## Diseño implementable en PyTorch

| Paso | Operación propuesta | Salida interna |
|---|---|---|
| 1. Contexto | Reunir X(t−2), X(t−1), X(t) por timestamp dentro del bloque. Estandarizar con medias y desviaciones de ajuste. Apilar 12 canales y añadir seno y coseno de la hora UTC. | B × 14 × 17 × 13 |
| 2. Encoder GFS | Dos convoluciones 3×3 con padding 1, 32 canales y GELU, sobre todo el dominio GFS. | B × 32 × 17 × 13 |
| 3. Georreferencia | Usar la cuadrícula del starter y `grid_sample(mode="bilinear", align_corners=True)`. Normalizar longitud y latitud con el primer y último centro GFS en orden de disco. | B × 32 × 70 × 35 |
| 4. Relieve | Concatenar el DEM normalizado y los ocho mapas estáticos aprendidos del starter. Los mapas dependen de esta grilla fija. Medir en una ablación su aporte sobre DEM solo. | B × 41 × 70 × 35 |
| 5. Corrección local | Dos convoluciones 3×3 de 32 canales con GELU y salida lineal 1×1 de cuatro canales. Inicializar la última capa a cero en las comparaciones entre bases para verificar la predicción inicial. | B × 4 × 70 × 35 |
| 6. Reconstrucción | Escalar la corrección por la desviación de anomalías WRF del ajuste y sumarla a la base física elegida. Devolver RH, T, U, V en orden de disco. | B × 70 × 35 × 4 |

Con sesgos en todas las convoluciones, esta especificación tiene **54 132 parámetros** incluidos los 19 600 valores de los mapas estáticos. El coste principal son las activaciones en la grilla fina. Empezar con minibatch 32, mantener arrays en CPU y mover un lote a la vez. Conservar precisión FP32 para reconstrucción y métrica. Medir memoria antes de decidir si usar precisión mixta en convoluciones o lote 16 con acumulación de dos pasos.

## Contraste con la propuesta original

| Componente de AndesNet | Evidencia del problema | Decisión |
|---|---|---|
| Remapeo antes del encoder | El dominio fino ocupa parte de la grilla gruesa. Codificar allí primero pierde contexto de los alrededores. | Codificar en GFS completo, remapear características y calcular por separado la base física del campo actual. |
| U-Net profunda y fusión multiescala | Una grilla de 70×35 y horas autocorrelacionadas ofrecen poca evidencia para aumentar la capacidad desde el inicio. | Ensayar una U-Net de una reducción únicamente si la corrección compacta se queda corta. Usar 32→64 canales, pooling a 35×17 y retorno al tamaño exacto del skip 70×35. Comprobar borde oriental y alineación con una rampa. |
| Encoder topográfico separado | El DEM oficial sí está disponible. Faltan la orografía nativa del GFS y observaciones independientes. | Comenzar con concatenación. Probar pendientes este/norte en m/m, luego un encoder pequeño frente a igual capacidad sin esa rama. |
| Cabezas termodinámica y viento | Los RMSE de U y V cuentan por separado. En desarrollo, V retiene casi todo el error climatológico. | Primero una cabeza común. Probar dos cabezas (RH,T) y (U,V) con tronco compartido si persisten errores por elevación o dirección. |
| Residual, rama directa y compuerta por píxel | La climatología es una referencia fuerte para T y viento. Dos ramas pueden aprender la misma corrección. | Comparar las cuatro bases con una sola red. Ensayar mezcla por variable solo si las predicciones muestran errores complementarios en desarrollo. |
| Recurrencia o difusión | Hay huecos de hasta 121 horas, un único ciclo parcial del año y una entrega determinista. | Tres horas apiladas como referencia. Probar duración de ventana antes de ConvLSTM. La difusión queda fuera del presupuesto inicial. |

Los mapas estáticos pueden aprender sesgos persistentes por ubicación, útiles para este dominio fijo. La validación temporal comprueba si persisten en otras fechas. Generalizar a una cordillera distinta requeriría datos y evaluación espacial adicionales. [Sustento y límites de transferencia](LITERATURE_REVIEW.md)
