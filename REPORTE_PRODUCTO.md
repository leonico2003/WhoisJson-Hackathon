# Reporte del producto · AndesAlerta 3km

**Integrantes:** leonico2003, Joaquín (Joaquin1285) y Hiroshi Julio Kameya Inafuku (HiroshiBy02).  
**Producto:** Se ejecuta en local (`http://127.0.0.1:8000`, ver [README.md](README.md))  
El enlace al video de presentación está pendiente.

---

## 1. ¿Qué modelo o arquitectura usaron?

La salida es el promedio fijo de dos componentes entrenados con los archivos oficiales. Exp-21-22C combina 33 redes neuronales, seis modelos LightGBM y análogos de humedad. El segundo componente combina ocho CNN-192, ocho CNN-192 con rama global condicionada por la hora y una ridge global con climatología reciente y corrección del viento. Los pesos interiores de esas tres configuraciones son iguales.

| Medida | Resultado |
|---|---|
| Público de las entradas individuales, según el equipo | Hiroshi 0,50491 y Joaquín 0,50429 |
| Validación H1 / H2 de Joaquín, horizonte de 2 a 35 días | 0,45368 / 0,46865 |
| Comprobación de la mezcla con pesos recargados | 646.800 filas, RMSE frente al CSV de referencia inferior a 0,00034 por canal |
| Público y privado de la mezcla | Pendientes |

## 2. ¿Para quién es y qué problema le resuelve?

Está diseñado principalmente para **municipalidades distritales/provinciales y oficinas de Gestión del Riesgo de Desastres (COEL / COER Áncash)** en el Callejón de Huaylas y la zona de Conchucos, con un diseño modular que permite cambiar el perfil operativo a **Agricultura / Heladas** y **Rutas / Alta Montaña**. Hoy estas oficinas solo reciben boletines generales de escala gruesa (~27 km de GFS o avisos regionales amplios), con los cuales un valle estrecho o un paso cordillerano aparecen promediados con picos vecinos y se pierden diferencias locales de `3 a 8 °C` o ráfagas canalizadas.

Con **AndesAlerta 3km**, el equipo municipal identifica **en qué distritos reales, a qué piso altitudinal y a qué hora exacta (hora de Lima)** habrá helada severa (`02–06h`), vientos fuertes en carreteras (`14–18h`) o aire seco con riesgo de incendio, activando entregas de kits de abrigo, avisos agrícolas preventivos o restricciones viales en rutas como AN-107 (Punta Olímpica) y AN-110 (Túnel Cahuish) con hasta 48 h de anticipación.

## 3. ¿Cuál es la propuesta de valor del producto?

**AndesAlerta 3km** convierte el pronóstico atmosférico de alta resolución (`3 km`) en **alertas distritales accionables y boletines COEL listos para difundir en menos de 10 segundos**, revelando microclimas y heladas locales que el GFS global (`27 km`) oculta por su baja resolución topográfica.

## 4. ¿Por qué tu producto es diferente a algo usual?

A diferencia de una app de clima tradicional (que solo interpola una grilla gruesa por coordenadas o muestra un ícono por ciudad), AndesAlerta 3km: (1) usa **la mezcla del notebook de entrega a 3 km** respetando cañones, laderas y cumbres de `115 m a 5,782 m`; (2) incluye un **comparador directo `GFS 27 km vs. Modelo 3 km` (`ΔT`)** que explica visualmente la ganancia topográfica; (3) expone un **mapa de dispersión (`±std` entre familias neuronales de Hiroshi)** para medir confianza del pronóstico; y (4) adapta dinámicamente los umbrales de peligro según el perfil seleccionado y redacta el **Boletín Operativo COEL** listo para copiar a WhatsApp o imprimir.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **Ingesta eficiente con caché (`app/gfs_forecast.py`):** descarga de Open-Meteo el pronóstico GFS más reciente (`48 h` adelante + `6 h` pasadas para los *lags* causales) y lo guarda en caché (`3 h`) para proteger la cuota gratuita de la API.
2. **Inferencia.** El predictor carga ambos conjuntos y el DEM local, y entrega RH, T, U y V horarios al producto. La capa de dispersión resume las familias neuronales de Hiroshi.
3. **Motor de riesgo y dashboard web (`app/risk_engine.py` + `app/main.py` + `app/static/`):** evalúa índices de helada, ráfaga y sequedad según el perfil activo, agrega los pronósticos sobre `15` localidades/pasos reales y `3` pisos altitudinales (`<2,500 m`, `2,500–4,500 m`, `>4,500 m`), sirve una interfaz web interactiva (Canvas 2D con relieve sombreado DEM, vectores de viento, gráfico 48h `3 km vs GFS` y boletín COEL) y alimenta también el CLI `app/ejemplo_producto.py`.

## 6. Limitaciones y próximos pasos

- **Limitaciones medidas:** Nuestro análisis residual sobre validación (`Exp-21/22C`) muestra dos brechas principales: (a) el error de humedad relativa crece en cumbres **`>4,500 m`** (`RMSE = 10.17%`) y durante la madrugada (`06h Lima`), y (b) el ensamble amortigua ~18–19% de la desviación estándar extrema de ráfagas vespertinas (`18h Lima`, `std_p/std_y ≈ 0.81`). Además, la corrida de Open-Meteo `16–30 jun` vs `jul–ago` confirma fuerte cambio estacional hacia meses secos, y el GFS no modela eventos convectivos locales de escala sub-horaria sin estaciones locales de contraste.
- **Próximos pasos:** Integrar estaciones meteorológicas reales del SENAMHI para calibración en tiempo real (*nowcasting* y corrección de sesgo *in situ*), añadir alertas automáticas por webhook/WhatsApp Business API para los COEL de Áncash, e incorporar polígonos oficiales de distritos e infraestructura vial/agrícola (INEI / MTC) sobre el mapa de 3 km.
