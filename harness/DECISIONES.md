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

Las decisiones D-006 a D-016 se encuentran en [avances del modelo](../avances%20modelo/seguimiento/DECISIONES.md).
