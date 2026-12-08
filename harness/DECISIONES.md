# Decisiones

Formato: `D-xxx · fecha · estado` (propuesta / aprobada / descartada) — contexto, decisión, evidencia, aprobó.

## D-001 · 2026-12-07 · aprobada
Contexto: se necesitaba un lugar común para reglas, estado y seguimiento. Decisión: carpeta `harness/` en el
repo. Aprobó: Alejandro.

## D-002 · 2026-12-07 · aprobada
Contexto: tres ramas remotas. `modelo_final` contiene a `main` y a `intento_de_algoritmo`. Decisión: `main`
avanza por fast-forward hasta `modelo_final` (5986494), sin conflictos, y se publica. Las otras ramas se
conservan como referencia. Aprobó: Alejandro.

## D-003 · 2026-12-07 · aprobada
Contexto: había archivos de integración (`AGENTS.md`, `INTEGRACION.md`), una ruta de otra máquina en
`gpu.cmd` y entradas de `.gitignore` sin uso. Decisión: retirarlos con un commit nuevo; `gpu.cmd` usa la
carpeta del repo por defecto. No se reescribe historia. Aprobó: Alejandro.

## D-004 · 2026-12-07 · aprobada
Contexto: etapa de métrica. Decisión: antes de elegir familia de modelos (grafos, INLA, MoE, fundacionales),
hacer un EDA orientado a modelado (`analisis/EDA.md`) que diga dónde está el error restante. Aprobó: Alejandro.

## D-005 · 2026-12-07 · propuesta
Contexto: EDA (`analisis/EDA.md`). En el test no hay WRF observado, la grilla es regular y el cierre es el 8 dic.
Decisión: descartar INLA/SPDE, GNN y modelos fundacionales para la métrica; seguir con CNN/U-Net con relieve.
Prioridad: (1) ventana t−3…t+3, (2) pesos de mezcla por variable y hora, (3) adaptación estacional de RH/T,
(4) capacidad espacial para U/V. Evidencia: ridge t−3…t+3 0,3506 frente a 0,3437 con t−2…t en 16–30 jun;
la mitad del error de RH es sesgo de gran escala; el error de U/V se decorrela a ~12 km. Aprobó: pendiente.

## D-006 · 2026-12-08 · aprobada
Contexto: se necesita un estimado de Kaggle por corrida. Decisión: calibrar con el conjunto vigente de Joaquín
(0,4751 local, 0,50429 público) y la mezcla (0,51211); ver `LOOP.md`. Aprobó: Alejandro.

## D-007 · 2026-12-08 · aprobada
Contexto: tanda de ventanas (A, B, C, S × 3 semillas). Decisión: adoptar t−3…t+3 en las redes de Joaquín:
gcnn192 0,4608 → 0,4624; cnn192 0,4577 → 0,4609. Ponderar por parecido al test empeora (ridge 0,346 → 0,279) y la
memoria de varios días no ayuda; se descartan. Aprobó: Alejandro (ciclo autónomo hasta 7:40).

## D-008 · 2026-12-08 · aprobada
Contexto: validación del auto-entrenamiento con pseudo-etiquetas (maestro gcnn192_w7 de 3 semillas, alumno con
ajuste + bloque validado pseudo-etiquetado). Corte C: 0,4724 → 0,4762 (+0,0038); corte B: 0,4561 → 0,4592
(+0,0031); mejoran las 4 variables en ambos. Decisión: adoptar. En el test, el maestro es la mezcla vigente
(0,51211) en las 264 horas puntuadas. Aprobó: Alejandro (ciclo autónomo).

## D-009 · 2026-12-08 · descartada
Stacker LightGBM del residuo (calibración local). Mejora 16 may–15 jun (+0,005) pero empeora 16–30 jun con
cualquier factor y empeora RH en ambos. La corrección aprendida no se traslada a la estación siguiente.

## D-010 · 2026-12-07 · aprobada
Contexto: ruido gaussiano en las entradas al entrenar (A, B, C, S × 3 semillas). 0,15 mejora gcnn192_w7
(+0,0037), gcnn192_w5 (+0,0040) y cnn192_w7 (+0,0035); 0,25 y 0,40 empeoran; sin ventana no cambia. El conjunto
pasa de 0,48132 a 0,48377 fuera de muestra. Decisión: los alumnos con pseudo-etiquetas pasan a las versiones con
ruido 0,15 y se arma v6 (misma composición que v5). Estimado ≈ 0,519 en la escala de v5 (que dio 0,51251
público), es decir, unas milésimas de mejora: no alcanza el umbral acordado para gastar envío (local ≥ 0,55).
Queda como candidato preparado. Aprobó: Alejandro (ciclo autónomo).

## D-011 · 2026-12-07 · aprobada
Contexto: red por día de corrida (proposals/dia_corrida). Una misma capa codifica cada hora GFS del día
(00–23 UTC) más la ventana t−3…t+3, y una mezcla aprendida suma los cuadros. Dentro de la arquitectura, el día
completo suma +0,008 (0,4585 → 0,4669); con ancho 256 llega a 0,4706, el mejor miembro individual (+0,0045 sobre
gcnn192_w7_n15), y mejora los cuatro cortes. A diferencia de apilar horas como canales, crecer el contexto no
multiplica los parámetros de entrada, por eso no sobreajusta. 320 y ruido 0,25 empeoran. Conjunto fuera de
muestra 0,48377 → 0,48832. Decisión: alumnos con pseudo-etiquetas de dcnn256_d24, hgcnn192_d24 y dcnn192_d24 y
envío v7 con pesos del conjunto (est. ≈ 0,5187, unas +0,003–0,004 sobre v5 en la misma escala). No llega al umbral
de 0,55; es el candidato con más cambio de fondo si el grupo usa un envío. Aprobó: Alejandro.
