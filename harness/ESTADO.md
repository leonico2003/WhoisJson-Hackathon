# Estado · 7 dic 2026

- **Etapa:** subir la métrica ([REGLAS.md §1](REGLAS.md)).
- **Score público vigente:** 0,51211 (mezcla 50/50 Hiroshi + Joaquín, en `main`).
- **Cierre Kaggle y entregables:** mar 8 dic 2026, 23:59 (Lima).

## Repositorio

| Rama | Estado |
|---|---|
| `main` | Incluye todo `modelo_final` + limpieza + este harness. Es la referencia. |
| `modelo_final` | Contenida en `main`. |
| `intento_de_algoritmo` | Contenida en `main`. |

## Hecho
- `main` integrada con `modelo_final` (sin conflictos) y publicada.
- EDA orientado a modelado: [analisis/EDA.md](analisis/EDA.md).

## Siguiente
1. Ventana t−3…t+3 en ambas familias (D-005).
2. Pesos de mezcla por variable y hora con predicciones fuera de muestra.
3. Adaptación a la estación para RH/T.
4. Capacidad espacial para U/V.
