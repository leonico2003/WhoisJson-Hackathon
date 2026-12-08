# Diagnóstico del viento y pruebas de mezcla · 7 dic 2026

La mezcla causal 50/50 de Hiroshi y Joaquín mantiene el mejor resultado entre las variantes evaluadas en el período más reciente, H2. Las alternativas mejoraron H1 tardío y perdieron en H2. [Decisión D-016](../seguimiento/DECISIONES.md#d-016--2026-12-07--diagnóstico-y-ponderación-del-viento)

## Datos y validación

Se usaron las predicciones históricas de D-007 en las horas puntuadas, con observaciones WRF para medir el error. Los pesos de calibración se ajustaron exclusivamente con mapas anteriores a los evaluados.

| Evaluación | Ajuste de pesos | Evaluación |
|---|---|---|
| H1 tardío | 119 mapas de H1 temprano, hasta el 12 de mayo de 2024 | 119 mapas, del 13 al 27 de mayo |
| H2 | 238 mapas de H1, hasta el 27 de mayo | 256 mapas, del 28 de mayo al 30 de junio |

Las predicciones de las familias se generaron con modelos base ajustados antes de su respectivo corte histórico. H1 temprano y H1 tardío comparten el mismo corte de modelos base. Se mantuvieron RH y T iguales al control y se comprobó esa igualdad en cada variante.

La métrica es `1 − media(RMSE / denominador)`, con denominadores de RH, T, U y V de 25,360, 2,0652, 2,6776 y 2,0876 respectivamente. El viento representa el 62,7 % de la suma de errores normalizados en H1 tardío y el 61,9 % en H2.

## Dónde falla el viento

| Medida de la mezcla 50/50 | H1 tardío | H2 |
|---|---:|---:|
| RMSE de U / V, m/s | 1,805 / 1,652 | 1,579 / 1,455 |
| Error angular medio, grados | 32,6 | 27,5 |
| Sesgo de rapidez en viento fuerte, m/s | −2,71 | −2,11 |
| RMSE U / V en el cuarto de mayor pendiente, m/s | 2,054 / 1,841 | 1,785 / 1,513 |
| RMSE U / V en el resto, m/s | 1,714 / 1,584 | 1,504 / 1,436 |

El viento fuerte comprende las celdas cuya rapidez observada supera o iguala el percentil 90 de la rapidez del bloque de ajuste, 5,95 m/s para H1 tardío y 5,99 m/s para H2. Un sesgo negativo indica que la rapidez pronosticada es menor que la observada en promedio. La dirección se calcula para observaciones de al menos 1 m/s y predicciones de rapidez positiva. En H2 el error angular medio fue 13,9° para viento fuerte y 29,6° para viento intermedio.

Las diferencias espaciales entre celdas vecinas del pronóstico presentan menor amplitud RMS que las observadas. En H2 son entre el 60 % y el 71 % de la amplitud observada según componente y dirección espacial. Este indicador describe suavizado, pero por sí solo no determina si aumentar el detalle reducirá el RMSE.

Entre los modelos individuales, Joaquín tuvo menor RMSE en U y V con viento fuerte durante H1 tardío. Hiroshi tuvo menor RMSE de ambas componentes en H2. La mezcla obtuvo menor RMSE global de U y V que cada modelo individual en ambos períodos.

El informe también separa pendientes, altos y bajos locales, borde exterior e interior de la grilla. El borde exterior no permite identificar artefactos en límites internos de teselas. El archivo estático aporta elevación y coordenadas, por lo que no se calculó un corte por costa ni distancia al mar.

## Pruebas de calibración

| Variante | H1 tardío | Cambio frente al control | H2 | Cambio frente al control |
|---|---:|---:|---:|---:|
| Control 50/50 | 0,415288 | — | 0,480530 | — |
| Pesos separados para U y V | 0,415773 | +0,000485 | 0,479570 | −0,000959 |
| Pesos por componente y relieve | 0,416767 | +0,001479 | 0,479849 | −0,000681 |
| Relieve con pérdida de gradiente y rapidez | 0,416721 | +0,001433 | 0,479821 | −0,000708 |

Los pesos constantes de Hiroshi para U y V fueron 0,387 y 0,353 al evaluar H1 tardío, y 0,326 y 0,355 al evaluar H2. El peso restante corresponde a Joaquín.

La calibración espacial utiliza elevación, pendiente, derivadas este y norte, rugosidad y altura relativa a una media de 9 × 9 celdas. La pérdida auxiliar combina el error cuadrático normalizado con términos de gradiente espacial y rapidez, cada uno con coeficiente 0,25. Estos términos se aplicaron al ajuste de los pesos del ensamble. Los modelos originales no se reentrenaron con esa pérdida. Los coeficientes se fijaron antes de evaluar.

Los resultados son retrospectivos y cubren dos períodos. La diferencia entre períodos limita la confianza para trasladar estas variantes al test de julio y agosto. Se conserva la mezcla 50/50 y se registra la pérdida auxiliar como prueba de calibración.

## Reproducción

Con los archivos oficiales en `data/`, las predicciones de D-007 en `runs/mezcla-ventana-h1-h2-v1/` y el entorno del proyecto instalado, ejecutar desde la raíz:

```powershell
.\.venv\python.exe -m "avances modelo.experimentos.gpu_sweep.diagnostico_mezcla_viento" --salida runs/diagnostico-mezcla-viento-h1-h2
```

El diagnóstico guarda métricas y desgloses en `runs/diagnostico-mezcla-viento-h1-h2/resultados.json`. El argumento `--device cpu` permite ejecutar el cálculo sin CUDA. [Script](../experimentos/gpu_sweep/diagnostico_mezcla_viento.py) · [Resultados agregados](resultados_diagnostico_viento.json)
