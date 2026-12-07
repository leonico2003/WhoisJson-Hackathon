# Ciclo de mejora de la métrica (7–8 dic)

Cada vuelta: (1) correr experimentos en cola en la GPU, (2) evaluar en los cortes A, B, C, S con
`harness/herramientas/estimar.py`, (3) decidir con la regla de abajo, (4) registrar en
`seguimiento/experimentos.csv` y `DECISIONES.md`, (5) encolar lo siguiente.

**Regla de decisión.** Se adopta un cambio si mejora el total y al menos 3 de 4 cortes, o si entra al
conjunto voraz con peso. Se descarta si pierde en la mayoría de cortes.

**Estimado de Kaggle (D-006).** Calibración: conjunto vigente de Joaquín 0,4751 local → 0,50429 público;
mezcla 50/50 con Hiroshi 0,51211.
`público Joaquín ≈ 0,50429 + Δ` y `público mezcla ≈ 0,51211 + Δ/2`, con Δ = total nuevo − total de referencia.
Es un estimado: el público es una parte del test y el cambio de estación puede mover la relación.

**Cola.** tanda de ventanas → auto-entrenamiento (validación) → semanas recientes → U-Net/anchos
→ Optuna. En paralelo: predicciones fuera de muestra + stacker LightGBM.
