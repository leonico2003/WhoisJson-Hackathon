# Estado · 7 dic 2026

- **Etapa:** subir la métrica ([REGLAS.md §1](../../harness/REGLAS.md)).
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
- EDA orientado a modelado: [EDA](../../harness/analisis/EDA.md).
- En `exp/ventana-cnn192` terminó la prueba de ventana centrada de CNN-192, semilla 0. En la media H1/H2 obtuvo 0,43356 frente a 0,43479 del control. RH mejoró en ambos cortes. [Experimentos](experimentos.csv)
- En la mezcla 50/50 completa, ampliar la ventana de las ocho CNN-192 dio 0,47093 de media frente a 0,47040 del control. Ganó en H2 y perdió en H1. Limitar el cambio a RH dio 0,47065. [D-007](DECISIONES.md)
- La CNN residual de viento con relieve direccional ganó 0,00850 en la segunda mitad de H1 y perdió 0,01513 en H2 frente a la mezcla causal. La variante sin relieve direccional también perdió en H2. [D-008](DECISIONES.md)
- Mezclar el viento con 25 % de GFS interpolado a las 00 UTC ganó 0,00036 en H1 y 0,00069 en H2 sobre la mezcla causal. [D-009](DECISIONES.md)

## Siguiente
1. Para adoptar la ventana ampliada de CNN-192 en la mezcla, contrastarla en un tercer período de evaluación que no se solape con H1/H2 (D-007). La ventana de las redes de Hiroshi sigue pendiente de estudio.
2. Pesos de mezcla por variable y hora con predicciones fuera de muestra.
3. Adaptación a la estación para RH/T.
4. Capacidad espacial para U/V.

## Resultado del especialista térmico

El especialista basado en desnivel, hora y similitud topográfica empeoró la mezcla causal en H1 y H2. Se mantiene la temperatura de Hiroshi y Joaquín. [D-010](DECISIONES.md)
La CNN-192 polar de Joaquín perdió frente al control directo U/V en H1 y H2 con semilla 0. [D-011](DECISIONES.md)
El peso GFS aprendido por hora superó al control fijo en H1 tardío y H2. El aporte adicional de la rapidez cambió de signo entre períodos. [D-012](DECISIONES.md)
La corrección aditiva por hora y relieve ganó en H1 tardío y perdió en H2 frente al peso GFS horario. [D-013](DECISIONES.md)
El especialista de detalle local al 10 % ganó 0,000287 en H1 tardío y perdió 0,000097 en H2. CSV experimental en runs/detalle-viento-local-v1/submission.csv. [D-014](DECISIONES.md)
La pérdida auxiliar de RH media en CNN-192 no aportó una mejora estable a la mezcla. [D-015](DECISIONES.md)
El diagnóstico de viento confirmó que la mezcla subestima la rapidez con vientos fuertes en ambos cortes. Los pesos por componente y relieve ganaron 0,001479 en H1 tardío y perdieron 0,000681 en H2. Se conserva el 50/50. [D-016](DECISIONES.md)
