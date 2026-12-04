# Reporte del producto · Mapas de heladas en la Cordillera Blanca

> Estado al 4 de diciembre de 2026. Los datos del equipo y el enlace al pitch quedan pendientes.

- **Integrantes** · Pendiente de completar por el equipo.
- **Producto** · Prototipo local. [Instrucciones](README.md#cnn-del-equipo)
- **Video pitch** · Pendiente de enlace.

---

## 1. ¿Qué modelo o arquitectura usaron?

Usamos una CNN residual compacta con tres mapas horarios GFS, la hora UTC y el relieve. El modelo remapea por coordenadas y corrige una base de climatología horaria WRF más la anomalía GFS. Se entrenó con MSE normalizado y se validó en bloques cronológicos de mayo y junio, ajustando con fechas anteriores a cada bloque. [Protocolo y resultados](docs/PROJECT_STATUS.md#resultados-y-decisiones)

| Indicador | Resultado |
|---|---|
| Arquitectura | CNN residual de una cabeza, ancho 32, salidas RH, T, U y V a ~3 km. |
| Parámetros / tamaño de los pesos | 54 132 parámetros. El checkpoint local ocupa 1 277 176 bytes e incluye constantes de inferencia. |
| Score en el leaderboard público | Pendiente de registro. |
| Score en validación local | Media de 0,31478 en desarrollo de mayo y 0,37913 en desarrollo de junio, con tres semillas. Reserva de junio 0,32682 para la compacta y 0,33693 para la CNN oficial adaptada. |
| Tiempo de inferencia de 24 horas | Mediana de 1,78 ms en RTX 4070 Laptop, 20 repeticiones con el modelo cargado y calentado y un lote preparado de 24 ventanas. Descarga, preparación de ventanas y renderizado quedan fuera de esa medición. |

## 2. ¿Para quién es y qué problema le resuelve?

El usuario propuesto para la demo es un productor agrícola de la Cordillera Blanca que necesita decidir dónde revisar el riesgo de heladas durante las próximas horas. El mapa permite priorizar zonas y consultar la hora estimada de la mínima en el punto más frío. Queda por confirmar este público con el equipo y validar el uso en campo.

## 3. ¿Cuál es la propuesta de valor del producto?

El prototipo muestra la temperatura mínima prevista y las zonas que cruzarían 0 °C en una malla de ~3 km. Así permite comparar zonas dentro del dominio y priorizar verificaciones locales antes del periodo más frío.

## 4. ¿Por qué tu producto es diferente a algo usual?

La demo presenta un mapa continuo sobre el relieve de la Cordillera Blanca, con la temperatura mínima y el umbral de helada en paneles separados. La estimación incorpora el ciclo horario local de WRF y el relieve en la reconstrucción a ~3 km.

## 5. ¿Cómo usa el producto la salida de tu modelo?

La aplicación obtiene GFS de Open-Meteo y puede reutilizar su caché. Con `--pesos` carga el checkpoint de la corrida de entrega y predice RH, T, U y V. Convierte T a grados Celsius, calcula la mínima por celda y marca los puntos donde baja de 0 °C. La CLI muestra el periodo y, si detecta posibles heladas, la ubicación y hora de la mínima del punto más frío en hora de Lima. El flujo está implementado para guardar un mapa PNG. [Código del producto](app/ejemplo_producto.py)

## 6. Limitaciones y próximos pasos

La ventaja de la compacta en desarrollo se invirtió en la reserva de junio. El score compara contra simulaciones WRF y la utilidad de las alertas requiere validación con observaciones locales. En esta revisión se comprobó la inferencia desde el checkpoint y el cálculo de zonas bajo 0 °C con entradas locales. Quedan pendientes la prueba con descarga real, la generación del PNG en un entorno con Matplotlib, la distribución de los pesos y el cierre de la demo. [Estado de entrega](docs/PROJECT_STATUS.md#reproducción-y-entrega)
