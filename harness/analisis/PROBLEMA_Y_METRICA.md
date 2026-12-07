# Problema, métrica y plan para subir el score

## El problema

Downscaling estadístico: a partir del GFS (17×13 celdas, ~27 km) predecir el campo WRF (70×35, ~3 km) de
4 variables (RH %, T K, U m/s, V m/s) sobre la Cordillera Blanca, hora a hora.

| Conjunto | Forma | Periodo |
|---|---|---|
| train X | (2935, 17, 13, 4) | 18 feb – 30 jun 2024, horario |
| train Y | (2935, 70, 35, 4) | idem |
| test X | (792, 17, 13, 4) | 2 jul – 4 ago 2024 (33 días × 24 h, contiguo) |
| static | DEM 70×35 + coordenadas | |

- GFS fila 0 = norte; WRF/DEM fila 0 = sur. `times` en UTC.
- La submission tiene 264 instantes (horas UTC múltiplo de 3) × 2450 celdas = 646 800 filas.
- Hay **desplazamiento de estación**: se entrena en feb–jun (fin de lluvias → inicio de seca) y se evalúa en
  jul–ago (plena seca, noches más frías y secas, vientos distintos). Este es el principal riesgo de
  generalización y explica por qué la validación local (~0,45–0,49) difiere del público (~0,50–0,51).

## La métrica

`score = 1 − mean_v( RMSE_v(modelo) / RMSE_v(climatología) )`, v ∈ {RH, T, U, V}.

Los denominadores oficiales (RMSE de la climatología horaria en test) que usa el equipo son
`[25.360, 2.0652, 2.6776, 2.0876]`. Consecuencias:

1. Las 4 variables pesan igual **en términos relativos**: bajar 1 % el RMSE de U vale lo mismo que bajar 1 % el
   de T. Hay que atacar la variable con peor cociente, no la de mayor RMSE absoluto.
2. Con 0,51211 el cociente medio es 0,488. Subir +0,01 exige ~2 % de mejora relativa en el error promedio.
3. Es RMSE: el óptimo es la media condicional. Promediar modelos diversos y encoger hacia la climatología
   cuando hay incertidumbre siempre ayuda; los picos/detalles nítidos se castigan si están mal ubicados.
4. Solo se puntúan horas múltiplo de 3, pero test X trae las 792 horas: hay contexto temporal (pasado **y
   futuro**) disponible gratis para cada instante puntuado.

## Dónde estamos

| Entrada | Público |
|---|---|
| Hiroshi Exp-21-22C (33 redes fp16 + LightGBM + análogos RH) | 0,50491 |
| Joaquín FiLM/CNN-192 ×16 + ridge_th | 0,50429 |
| **Mezcla 50/50 (rama `modelo_final`)** | **0,51211** |

La mezcla de dos familias diversas sumó ~+0,007. Eso indica que el error está dominado por varianza de modelo
y que más diversidad / mejores pesos todavía pueden rendir.

## Palancas, ordenadas por costo/beneficio esperado

Todas se validan con cortes temporales (A, B, C, S, H1, H2) antes de subir.

### P1 · Pesos de mezcla por variable (barato)
Hoy es 0,5/0,5 para las 4 variables. Con predicciones out-of-fold de ambas familias en los mismos cortes se
ajusta un peso por variable (y opcionalmente por hora del día). Ganancia típica: +0,002 a +0,005.

### P2 · Post-proceso temporal (barato, sin reentrenar)
Predecir las 792 horas del test (no solo las 264 puntuadas) y aplicar un filtro temporal corto por celda
(p. ej. pesos [w, 1−2w, w] en t−1, t, t+1, o ±3 h) ajustado en validación. WRF es suave en el tiempo y los
errores de redes independientes por hora no lo son. Ganancia esperada: pequeña a moderada; costo casi nulo.

### P3 · Encogimiento hacia la climatología por variable/hora (barato)
`pred' = clim_h + a_{v,h} · (pred − clim_h)` con `a` ajustado out-of-fold. Corrige exceso de confianza en
la estación nueva, sobre todo en viento.

### P4 · Ventana temporal no causal (medio)
Las redes ven `t−2, t−1, t`. Dar `t−3…t+3` (o `t−1, t, t+1` como `cnn64c`) aprovecha que el GFS es
3-horario interpolado: la hora t+1/t+3 informa mucho sobre t. Es legítimo (solo usa X del test) y
compatible con el producto (el pronóstico GFS trae horas futuras). Revisar resultado de `cnn64c` y extender.

### P5 · Ajuste a la estación (medio)
- Ponderar más las semanas de junio (más parecidas a jul–ago) en el último tramo del entrenamiento final
  o hacer un fine-tuning corto solo con junio.
- Rasgos de régimen sinóptico: media/desvío del GFS de las últimas 24–72 h (no la fecha del año, que no
  extrapola fuera de feb–jun).

### P6 · Tercera familia diversa (alto)
Agregar al conjunto un modelo con sesgo inductivo distinto (U-Net residual con ventana no causal, o GBDT por
píxel con rasgos de terreno + GFS local) y mezclar con pesos OOF. La lección de la mezcla 50/50 es que la
diversidad paga.

### P7 · Pseudo-etiquetado / adaptación al test (alto riesgo)
Normalizar con estadísticas de test X o autoentrenar con predicciones propias. Solo si P1–P6 se agotan y con
validación que simule el salto de estación (corte S o ajuste < 1 jun / valida jun).

## Riesgos

- Sobreajuste al público: el público es parte del test; no elegir pesos por el público (REGLAS.md §1).
- No determinismo GPU: el notebook reproduce "equivalente, no idéntico". Guardar pesos de lo que se sube.
- Tiempo: cierre mar 8 dic 23:59 (Lima). Priorizar P1–P3 (horas) antes que P4–P6 (reentrenos).
