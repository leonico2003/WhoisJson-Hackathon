# Protocolo de búsqueda para el downscaling meteorológico

**Pregunta.** ¿Qué métodos supervisados convierten campos atmosféricos gruesos en mapas finos de temperatura, humedad o viento, y qué componentes se pueden evaluar en la Cordillera Blanca con GFS, WRF, timestamps y el DEM oficial?

## Instrucciones

1. **Delimita el alcance.** Incluye estudios empíricos de reducción de escala espacial o emulación de un modelo regional con predictores meteorológicos gruesos y un objetivo fino. Prioriza RH, T y U/V, mapas WRF, resolución kilométrica y terreno complejo. Retén precipitación, estaciones o métodos de otra región cuando aporten un mecanismo transferible. Registra como contexto las ponencias y analogías de otras disciplinas. Excluye trabajos de pronóstico sin cambio de escala, estudios sin evaluación empírica pertinente y duplicados.
2. **Busca por bloques.** Ejecuta cada consulta por separado en Google Scholar y en Scopus o Web of Science si hay acceso. Usa operadores de título, resumen y palabras clave donde estén disponibles. Repite en inglés y español. Empieza desde 2015 hasta la fecha de búsqueda y recupera trabajos anteriores si aparecen en las referencias. Para cada consulta guarda plataforma, cadena exacta, filtros, fecha, total mostrado y total exportado. Registra las plataformas realmente usadas.

   ~~~text
   ("statistical downscaling" OR "regional climate model emulation") AND (WRF OR GFS OR ERA5) AND ("deep learning" OR CNN)
   ("wind downscaling" OR "vector wind") AND ("complex terrain" OR orography OR mountains) AND ("deep learning" OR CNN)
   (downscaling AND ("relative humidity" OR "dew point" OR temperature)) AND (multitask OR multivariate OR residual OR "bias correction")
   (downscaling OR "model emulation") AND (ConvLSTM OR "temporal context" OR "lagged inputs") AND (weather OR WRF)
   ("reducción de escala" OR downscaling) AND (Andes OR "Cordillera Blanca") AND (WRF OR GFS)
   ~~~

3. **Amplía y depura.** Recorre referencias y citas de Carhuancho et al., JADNet y Wind-Topo. Identifica el DOI, normaliza títulos y reúne el preprint y el artículo publicado como versiones de un mismo estudio. Conserva la procedencia de cada hallazgo. Al cribar título y resumen, pasa las dudas a texto completo. Guarda un motivo por exclusión y documenta los textos pendientes. Si participa un segundo revisor, registra desacuerdos y su resolución.
4. **Extrae la evidencia.** Para cada trabajo registra región, período, variables, resoluciones, cadencia, predictores, referencia fina, arquitectura, tratamiento temporal, transformaciones, baseline, particiones y métricas. Para los resultados numéricos registra unidad, comparación y sección o tabla de origen. Marca «no reportado» o «pendiente de extracción» según corresponda. Separa la observación del artículo de la hipótesis para el reto.
5. **Evalúa transferencia y cierra el reporte.** Identifica qué insumos tendría cada método al predecir. En los experimentos del reto, calcula variables derivadas y ajusta estadísticas únicamente con los archivos oficiales y el bloque de entrenamiento correspondiente. Las fuentes bibliográficas informan el diseño. Reporta conteos por etapa, brechas de evidencia y diferencias de dominio, etiquetas y métricas. Usa PRISMA-ScR como guía de reporte. [PRISMA-ScR](https://www.prisma-statement.org/scoping)

## Primera ronda exploratoria, 27–29 de noviembre de 2026

La matriz reúne 17 registros cribados por pertinencia. Se incluyeron 14 estudios, se conservaron dos fuentes como contexto y se excluyó del corpus empírico una guía metodológica. Dieciséis registros proceden de la revisión dirigida del repositorio del 27 y 28 de noviembre de 2026. La comprobación web del 29 de noviembre recuperó fuentes primarias sobre downscaling conjunto, viento en montaña y emulación regional, además de la guía de reporte. La revisión histórica carece de conteos de resultados brutos y duplicados por base, por lo que el flujo sistemático completo queda pendiente de ejecutar con las consultas anteriores. [Matriz CSV](SCOPING_REVIEW.csv) · [Revisión narrativa](LITERATURE_REVIEW.md)

Los antecedentes más directamente relacionados son la emulación WRF de los Andes y el downscaling multivariable de JADNet. Los estudios de viento en montaña orientan la extracción de interacciones con el relieve. Para especialización por salida y contexto temporal, registra si la comparación mantiene constantes los predictores, el presupuesto y el corte temporal. [Carhuancho et al.](https://doi.org/10.1016/j.aiig.2025.100143) · [JADNet](https://doi.org/10.1029/2026JH001275) · [Wind-Topo](https://doi.org/10.1002/qj.4265)

## Ampliación del 29 de noviembre de 2026

La pregunta ampliada es qué modelos estadísticos, transformaciones físicas y características del relieve ayudan a estimar RH, T, U y V finos a partir de los campos gruesos. Interesan tanto comparaciones de modelos como estudios que identifiquen cuándo una variable contiene información predictiva. Se dio prioridad a 2023–2026, incluyendo antecedentes anteriores cuando aportaban mediciones andinas o una prueba directa de un método. Los años de la matriz corresponden al volumen cuando se conoce, también cuando la primera publicación electrónica fue anterior.

**Criterios de la ampliación.** Se incluyeron estudios primarios con evaluación de reducción de escala, interpolación, calibración de campos o construcción y contraste de indicadores meteorológicos. También se admitió el posprocesado sin cambio de escala cuando contrasta un método aplicable a las entradas o salidas del reto. Se clasificaron como contexto los estudios de procesos, las descripciones de redes de observación, los métodos de interpretación y los resúmenes de congreso cuyo aporte principal es formular o evaluar hipótesis. Se conservaron las decisiones de la ronda inicial.

**Ejecución.** Se hicieron 22 consultas temáticas en el buscador web, con términos en inglés y español. La verificación de títulos, fechas y versiones se hizo en páginas de las revistas, repositorios de los autores o resúmenes institucionales. Las búsquedas puntuales de verificación bibliográfica no se contabilizan como descubrimiento. Se consideraron la proximidad a la Cordillera Blanca, la coincidencia de variable y escala y la posibilidad de trasladar el método. Una fuente puede ser pertinente aunque utilice estaciones o satélites, siempre que la ficha identifique qué parte se puede reproducir con los archivos oficiales.

**Trazabilidad.** Las consultas devolvieron 421 apariciones con enlace, correspondientes a 378 URL distintas por igualdad exacta. Una publicación puede aparecer bajo varias URL. Se añadieron 41 fichas únicas, 33 incluidas y ocho de contexto. Entre las nuevas hay 25 de 2023–2026. El acumulado queda en 58 fichas, con 47 incluidas, diez de contexto y una guía de reporte excluida del corpus empírico. La columna «consulta» permite ir desde una ficha hasta la búsqueda que la originó. [Matriz bibliográfica](SCOPING_REVIEW.csv) · [Resultados devueltos por consulta](SCOPING_SEARCH_LOG.csv)

| Consulta | Cadena ejecutada | Apariciones con URL | ID nuevos en la matriz |
|---|---|---:|---|
| Q01 | 2024 2025 2026 statistical downscaling air temperature complex terrain regression kriging random forest temperature lapse rate ERA5 mountain hourly | 22 | 27, 28, 29, 30 |
| Q02 | 2024 2025 dew point relative humidity downscaling complex terrain statistical humidity CHELSA downscaling relative humidity dewpoint mountains | 19 | 34 |
| Q03 | 2024 2025 statistical downscaling surface wind complex terrain linear model analog ensembles random forest wind components ERA5 | 23 | 35, 38 |
| Q04 | 2023 2024 2025 Peru Andes air temperature lapse rates PISCOt minimum maximum air temperature topographic predictors Cordillera Blanca wind valleys | 21 | 20, 21 |
| Q05 | 2024 2025 statistical downscaling analog regression temperature humidity wind VALUE statistical downscaling intercomparison methods Europe | 21 | 46, 47, 48 |
| Q06 | 2023 2024 2025 bias adjustment multivariate temperature humidity dew point relative humidity downscaling quantile mapping physical consistency | 18 | 49, 50, 51 |
| Q07 | 2023 2024 2025 cold air pooling topographic position valley depth solar radiation near surface air temperature mountains statistical model | 18 | 37 |
| Q08 | 2024 2025 2026 surface wind temperature statistical postprocessing numerical weather prediction gradient boosting EMOS random forests predictor importance wind direction | 20 | 40, 41, 44, 45 |
| Q09 | Cordillera Blanca Peru observed diurnal valley wind temperature humidity local circulation glacier wind humidity daily cycle field study | 20 | 22, 23 |
| Q10 | mountain hourly relative humidity dew point downscaling MicroMet Liston Elder TopoSCALE REDCAPP downscaling mountain meteorology shortwave potential radiation validation | 18 | 36 |
| Q11 | statistical downscaling hourly near surface air temperature mountains generalized additive model cold air pooling topographic position solar radiation validation | 20 | 31, 32, 33 |
| Q12 | 2024 2025 2026 vapor pressure deficit dew point temperature high resolution downscaling air humidity elevation statistical gridded dataset mountainous humidity random forest | 14 | 52, 53, 54 |
| Q13 | 2023 2024 2025 statistical downscaling near surface wind direction vector analogs terrain sheltering exposure indices wind field downscaling Winstral Ryan MicroMet | 17 | 39 |
| Q14 | 2024 2025 2026 statistical models high resolution air temperature Andes Peru downscaling humidity SENAMHI RAIN4PE frost predictor Andes temperature hourly valley breeze Peruvian Andes | 14 | 24 |
| Q15 | conditional permutation importance correlated predictor variables Strobl random forests spatial cross-validation Roberts 2017 structured data feature importance geoscience Meyer 2022 area of applicability | 23 | 55, 56 |
| Q16 | GAM analog model output statistics vector wind components terrain rotation bivariate EMOS wind vectors statistical postprocessing Schuhen wind vectors | 19 | 42, 43 |
| Q17 | Cordillera Blanca Peru ciclos viento valle montaña temperatura humedad gradiente térmico heladas radiación nocturna Andes Perú factores meteorológicos heladas Huancayo humedad Saavedra | 20 | 25, 26 |
| Q18 | 2024 2025 2026 hourly statistical downscaling surface wind temperature benchmark generalized additive models ERA5 weather analogs hourly diurnal topography humidity many countries GAM downscaling | 22 | — |
| Q19 | Hofer statistical downscaling air temperature Cordillera Blanca Peru empirical statistical downscaling glaciated mountain environments predictand GCM regression validation Artesonraju | 17 | 18, 19 |
| Q20 | generalized additive model downscaling surface wind components southern France Salameh Vrac Bernard hourly GAM wind u v statistical | 16 | 57 |
| Q21 | high resolution hourly temperature mountains generalized additive model hourly lapse rates generalized additive models complex terrain cold air pooling original temperature mapping | 21 | — |
| Q22 | Andes Peru statistical downscaling analogues analog method temperature precipitation Peruvian Andes "analog" Peru statistical downscaling Peruvian Altiplano | 18 | 58 |

**Lectura del registro.** De las 421 apariciones, 41 originaron fichas nuevas y 62 coincidieron por título o URL con una ficha. Se identificaron 20 entradas de enciclopedia y 17 noticias. Las otras 281 quedaron sin ficha vinculada. Esta última cifra reúne resultados sin extracción individual y posibles versiones adicionales. Una URL repetida exacta se identifica en una columna independiente de esas decisiones. Se retiraron los parámetros de firma temporal de una URL antes de preparar la bitácora para publicación. Los conteos describen las respuestas visibles del buscador, cuyo orden puede cambiar. El motor no entregó un total universal de publicaciones elegibles.

**Cómo repetir y ampliar.**

1. Ejecutar el mismo día cada cadena, registrar motor, filtros y resultados visibles y guardar el DOI o la URL de cada candidato. Para actualizar la franja reciente, añadir los nuevos años y repetir también las búsquedas regionales sin filtro de fecha. En bases bibliográficas usar bloques booleanos y campos de título/resumen/palabras clave, por ejemplo `(downscaling OR postprocessing) AND (humidity OR "dew point" OR "vapor pressure deficit") AND (hourly OR mountains OR Andes)`.
2. Complementar en español con `("reducción de escala" OR regionalización OR "corrección de sesgo") AND (Andes OR Perú OR "Cordillera Blanca") AND (temperatura OR humedad OR viento OR heladas)`. Para la rama estadística alternar *regresión penalizada*, *modelos aditivos*, *análogos*, *kriging*, *bosques aleatorios* y *ajuste por cuantiles*. Para terreno alternar *fondo de valle*, *abrigo del viento*, *gradiente térmico* y *radiación potencial*. Esas variantes son instrucciones para otra ejecución.
3. Unificar versiones por DOI y comprobar manualmente título, autores, año y carácter de artículo o resumen. Etiquetar por variable, región, escala temporal, tipo de referencia y método. Dar preferencia a las comparaciones que comparten observaciones, particiones y métricas. Conservar un motivo explícito cuando se descarte un texto evaluado.
4. Extraer en columnas diferentes el diseño publicado y la adaptación propuesta. Indicar si el predictor existe al generar el mapa, si usa etiquetas en tiempo real y qué observaciones necesitaría. Para cifras de rendimiento exigir tabla o sección de origen, unidad, referencia y corte. Al comparar con la CNN oficial usar únicamente métricas generadas en el protocolo local.

**Cobertura y límites.** La ampliación es una revisión de alcance dirigida, con un solo proceso de selección. Parte de la extracción llega hasta el resumen o los pasajes accesibles, como indica cada ficha. La consulta web puede favorecer artículos anglófonos y de acceso abierto. Scopus, Web of Science y una segunda extracción independiente quedan como vías de replicación. Las conclusiones son hipótesis de diseño para un conjunto corto de pares GFS/WRF. [Síntesis para el reto](LITERATURE_REVIEW.md)
