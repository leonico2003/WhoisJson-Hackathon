# Estado · 8 dic 2026, madrugada

- **Etapa:** subir la métrica ([REGLAS.md §1](REGLAS.md), ciclo en [LOOP.md](LOOP.md)).
- **Público vigente:** 0,51211 (mezcla 50/50 Hiroshi + Joaquín).
- **Mejor candidato local:** `runs/envios/v1_hiroshi_alumno` (Hiroshi 0,5 + alumno 0,5), estimado ≈ 0,514.
- **Cierre:** mar 8 dic 2026, 23:59 (Lima).

## Qué funcionó (validación A/B/C/S)
| Cambio | Efecto local | Decisión |
|---|---|---|
| Ventana GFS t−3…t+3 | +0,0016 (gcnn192), +0,0032 (cnn192) | adoptado |
| Auto-entrenamiento con pseudo-etiquetas del test (solo horas puntuadas) | +0,0046 (C), +0,0031 (B, todas las horas) | adoptado |

## Qué no funcionó
Peso a semanas recientes (τ = 30 d), ponderación por parecido al test, memoria GFS de varios días, stacker
LightGBM del residuo, suavizado espacial del viento.

## En curso
Alumnos v2 (más semillas + gcnn192_w5), séptima tanda (U-Net, rama global más ancha, ridge_th), Optuna.
