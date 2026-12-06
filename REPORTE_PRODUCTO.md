# Reporte del producto · Mapas de heladas en la Cordillera Blanca

> Estado al 6 de diciembre de 2026. Los datos del equipo y el enlace al pitch quedan pendientes.

- **Integrantes** · Pendiente de completar por el equipo.
- **Producto** · Prototipo local. [Instrucciones](README.md#3-construye-tu-producto-app)
- **Video pitch** · Pendiente de enlace.

---

## 1. ¿Qué modelo o arquitectura usaron?

La CNN residual compacta es el modelo predeterminado. Usa tres mapas horarios GFS, la hora UTC y el relieve para corregir una base de climatología horaria WRF más la anomalía GFS remapeada. La app también admite el candidato de seis CNN y una regresión ridge con 48 componentes principales. Cada familia de CNN se ajustó con tres semillas. Los ajustes usaron fechas anteriores al bloque evaluado. [Protocolo y resultados](docs/PROJECT_STATUS.md)

| Indicador | Resultado |
|---|---|
| Arquitectura | CNN residual de una cabeza y ancho 32. El candidato promedia tres compactas, tres CNN oficiales adaptadas y una regresión ridge. Ambos producen RH, T, U y V a ~3 km. |
| Parámetros / tamaño de los pesos | Compacta de 54 132 parámetros y checkpoint de 1 277 176 bytes. El checkpoint multisemilla ocupa 11 835 347 bytes. Los archivos incluyen constantes de inferencia. |
| Score en el leaderboard público | Pendiente de registro. |
| Score en validación local | Multisemilla de 0,41973 en el 1–15 de junio y 0,35797 en la reserva histórica. El ensamble de semilla 0 obtuvo 0,41468 y 0,35877, respectivamente. La compacta obtuvo 0,37913 en el primer bloque (media de tres semillas) y 0,32682 en la reserva (semilla 0). |
| Tiempo de inferencia de 24 horas | Medianas de 8,09 ms para el multisemilla y 2,93 ms para el ensamble de semilla 0 en RTX 4070 Laptop, con cinco calentamientos y 30 mediciones. La compacta obtuvo 1,78 ms en una medición anterior de 20 repeticiones. Todos los tiempos corresponden a pesos cargados y ventanas preparadas. |

## 2. ¿Para quién es y qué problema le resuelve?

El usuario propuesto para la demo es un productor agrícola de la Cordillera Blanca que necesita decidir dónde revisar el riesgo de heladas durante las próximas horas. El mapa permite priorizar zonas y consultar la hora estimada de la mínima en el punto más frío. Queda por confirmar este público con el equipo y validar el uso en campo.

## 3. ¿Cuál es la propuesta de valor del producto?

El prototipo muestra la temperatura mínima prevista y las zonas que cruzarían 0 °C en una malla de ~3 km. Así permite comparar zonas dentro del dominio y priorizar verificaciones locales antes del periodo más frío.

## 4. ¿Por qué tu producto es diferente a algo usual?

La demo presenta un mapa continuo sobre el relieve de la Cordillera Blanca, con la temperatura mínima y el umbral de helada en paneles separados. La estimación incorpora el ciclo horario local de WRF y el relieve en la reconstrucción a ~3 km.

## 5. ¿Cómo usa el producto la salida de tu modelo?

La aplicación obtiene GFS de Open-Meteo y puede reutilizar su caché. Con `--pesos` carga el checkpoint de la corrida de entrega y predice RH, T, U y V. Convierte T a grados Celsius, calcula la mínima por celda y marca los puntos donde baja de 0 °C. La CLI muestra el periodo y, si detecta posibles heladas, la ubicación y hora de la mínima del punto más frío en hora de Lima. El flujo está implementado para guardar un mapa PNG. [Código del producto](app/ejemplo_producto.py)

## 6. Limitaciones y próximos pasos

El candidato multisemilla mejoró al ensamble de semilla 0 en tres de cuatro bloques locales. El control de semilla 0 obtuvo el mejor score de ambos en la reserva histórica. El score mide concordancia con simulaciones WRF y la utilidad de las alertas requiere validación con observaciones locales. La app reprodujo las 646 800 filas de cada corrida multisemilla usando su checkpoint respectivo y el cálculo de zonas bajo 0 °C se comprobó con entradas locales. Quedan pendientes la descarga real, la generación del PNG con Matplotlib, la elección y distribución de los pesos y el cierre de la demo. [Estado de entrega](docs/PROJECT_STATUS.md#reproducción-y-entrega)
