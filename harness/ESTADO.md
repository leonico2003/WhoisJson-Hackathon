# Estado · 7 dic 2026, tarde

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

## Cierre de la tarde 07-dic (cola de ruido terminada)
- Ruido fuerte (0,25 y 0,40) empeora; 0,15 mejora gcnn192_w7, gcnn192_w5 y cnn192_w7 (+0,0035 a +0,0040).
  Conjunto fuera de muestra 0,48132 → 0,48377 (est. mezcla con Hiroshi 0,5164). Ver E-RUI-04…10, E-CON-05, D-010.
- Alumnos con pseudo-etiquetas y ruido listos en runs/alumno/v3_ruido (3 configuraciones × 8 semillas).
- **v6_hiroshiAlumno_alumnosRuido_ridge** armado y validado (est. ≈ 0,519, unas milésimas sobre v5). No se
  sube: no llega al umbral acordado (local ≥ 0,55) y v5 mostró que mejoras de este tamaño casi no se ven en
  el público (+0,0004 contra +0,006 estimado). Queda como candidato si el grupo quiere usar un envío.
- Segunda ronda de pseudo-etiquetas con ruido: C +0,0011, B −0,0005 → descartada (E-ST-05). Con ruido, la
  primera ronda suma menos que antes (+0,002 frente a +0,0046): el ruido y las pseudo-etiquetas regularizan lo
  mismo. Promediar maestro y alumno da +0,001 más en ambos cortes; demasiado chico para verse en el público.

## Red por día de corrida (07-dic, noche)
- Codificador compartido por hora GFS del día + mezcla aprendida (proposals/dia_corrida, D-011): dcnn256_d24 0,4706,
  mejor miembro; conjunto 0,48832 (est. mezcla 0,5187). Ancho satura en 256.
- **v7_hiroshiAlumno_alumnosDia_ridge** armado y validado (runs/envios). Recomendado si se usa un envío; respaldo v6.
- No queda nada corriendo.
