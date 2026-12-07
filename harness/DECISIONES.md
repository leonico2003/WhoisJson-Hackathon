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
