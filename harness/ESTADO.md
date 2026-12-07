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

## Interrupción 03:2x
El sistema se quedó sin memoria con tres trabajos a la vez (gcnn256_w7 + Optuna en cola, validación de
auto-entrenamiento en 2 rondas y reentrenamiento de Hiroshi con pseudo-etiquetas) y se detuvieron.
Para retomarlos: correr el de Hiroshi **solo** (`python -m harness.herramientas.hiroshi_alumno --maestro
runs/familias/familias.npz --campo mezcla --salida runs/hiroshi_alumno/v2`) y después el resto.

## Candidatos listos (runs/envios/, sin enviar)
| Envío | Composición | Estimado Kaggle |
|---|---|---|
| v4_hiroshi_alumnos8_ridge | Hiroshi 0,5 + alumnos gcnn192_w7 (8) + cnn192_w7 (8) + gcnn192_w5 (4) + ridge_th, 0,125 c/u | ≈ 0,516 |
| v3_hiroshi_alumno_ridge | Hiroshi 0,5 + alumno v1 0,375 + ridge_th 0,125 | ≈ 0,515 |
| v1_hiroshi_alumno | Hiroshi 0,5 + alumno v1 0,5 | ≈ 0,514 |

## Cierre de la tanda 07-dic (mañana)
- Hiroshi reentrenado con pseudo-etiquetas (runs/hiroshi_alumno/v3): corregido el bloque fuera de muestra
  que dejaba T corrida +4.4 K en la primera corrida.
- Optuna (4 estudios) mejora una semilla sola (+0.010 en B y C) pero no el promedio de 3 semillas ni el
  conjunto: descartado. Para una próxima búsqueda, el objetivo tiene que ser el promedio de varias semillas.
- Recomendado para Kaggle: **v5_hiroshiAlumno_alumnos8_ridge** (est. ≈ 0,518); respaldo v4 (≈ 0,516).
  Ambos validados contra sample_submission (harness/herramientas/validar_envio.py).

## Para retomar después de reiniciar
- Envío en curso: v5 (anotar el score público en harness/seguimiento/envios.csv).
- Plan priorizado: harness/analisis/SIGUIENTES_PASOS.md (primero: predicciones de Hiroshi en los cortes
  para mezclar por variable; después ventana larga / modelo por día de corrida).
- No queda nada corriendo. Artefactos locales (no versionados) en runs/: alumno/, hiroshi_alumno/v3,
  ridge_th_final, envios/, busqueda/.
