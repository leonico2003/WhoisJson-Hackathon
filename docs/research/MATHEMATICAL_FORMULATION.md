# Formulación de la métrica, las referencias y la pérdida

## Score que decide el checkpoint

Sea $F$ el tramo de ajuste y $E$ el conjunto de horas evaluadas. Para cada píxel $p$, canal $c$ y hora UTC $h$, calcular $C^Y_{hpc}$ como la media de $Y_{tpc}$ sobre las horas $t$ de $F$ con $h(t)=h$. Verificar que las 24 horas estén representadas. Para una predicción $P$ en unidades originales,

$$
R_c(P;E)=\sqrt{\frac{1}{2450\,|E|}\sum_{t\in E}\sum_p(P_{tpc}-Y_{tpc})^2},\qquad
S(P;E)=1-\frac14\sum_{c\in\{RH,T,U,V\}}\frac{R_c(P;E)}{R_c(C^Y;E)}.
$$

Cada denominador usa la climatología del ajuste **evaluada sobre las mismas etiquetas, píxeles y horas de E** que la predicción. Es fijo entre candidatos de la misma comparación, generalmente distinto entre particiones. Comprobar que sea positivo. Acumular sumas de cuadrados y recuentos antes de sacar las raíces. Promediar scores de minibatches o RMSE por mapa cambiaría la ponderación. Climatología da 0, perfección da 1 y se admiten scores negativos. Una reducción del 10 % del RMSE climatológico en cualquier canal suma 0,025 al score si los otros tres se mantienen.

El starter evalúa todas las horas disponibles a partir de 2024061600. En el plan se conserva ese cálculo como diagnóstico de comparabilidad. Para selección se usa la misma fórmula restringida a 00, 03, …, 21 UTC, como los IDs oficiales. La climatología y los denominadores privados del leaderboard son desconocidos. [Notebook y evaluador local](../../train/starter_notebook.ipynb)

## Cuatro salidas comparables

Sea $I$ la interpolación bilineal por coordenadas de GFS a WRF y $C^X_h$ la climatología GFS sobre $F$ por hora, celda y canal. Una misma red puede reconstruir $\hat Y=B+s_c f_\theta(X_{t-2:t},h,Z)$, con elevación $Z$, escala positiva $s_c$ fija de ajuste y salida del tamaño de WRF. Las bases candidatas en unidades físicas son:

| Base $B$ | Interpretación |
|---|---|
| Media del canal WRF en $F$ | Predicción directa estandarizada. Centrar un canal por una constante solo cambia su parametrización. |
| $C^Y_h$ | Anomalía WRF sobre el ciclo diurno local. Es el punto de partida oficial. |
| $I(X_t)$ | Corrección de GFS bruto. Somete a la red al sesgo sistemático entre modelos. |
| $C^Y_h+I(X_t-C^X_h)$ | Anomalía meteorológica de GFS sobre el ciclo WRF. Cuando la corrección aprendida vale cero recupera el score de 0,2478 medido en desarrollo. |

Para aislar el efecto de la base, mantener las mismas entradas, escala $s_c$, capacidad, splits y pérdida. Para implementar la suma, transformar todos los términos al mismo espacio físico o aplicar a todos la misma transformación afín. El clip final de RH, si se adopta, se aplica después de reconstruir unidades.

## Objetivo para optimización

Comenzar con el MSE de anomalías normalizadas del starter. Sea $d_c=R_c(C^Y;F)$ la escala estimada **solo en el ajuste**. Usar las mismas horas elegibles para los cuatro $d_c$ y registrar su máscara. La ablación de pérdida, calculada tras reconstruir $\hat Y$, compara dos aproximaciones:

$$
L_{\rm MSE}=\frac14\sum_c\frac{\mathrm{MSE}_{B,c}}{d_c^2},\qquad
L_{\rm RMSE}=\frac14\sum_c\sqrt{\frac{\mathrm{MSE}_{B,c}}{d_c^2}+\epsilon}.
$$

Aquí el subíndice $B$ de MSE indica el minibatch. La primera opción es esencialmente la del starter si se usan las mismas horas y la desviación de las anomalías coincide con $d_c$. La segunda aproxima la media de cocientes de RMSE, con $\epsilon=10^{-8}$ adimensional propuesto. Evaluar el score exacto sobre todo el bloque sin ese término. Un MSE único en unidades físicas daría a los canales de mayor escala numérica una influencia excesiva. Los denominadores de validación solo se usan para puntuar.

## Hipótesis auxiliares

- Para gradientes, comparar diferencias finitas predichas y observadas en este y norte, con espaciado métrico y escalas por canal fijadas en ajuste. Ensayar primero las pendientes del DEM como entradas manteniendo la pérdida base.
- Para viento, mantener U y V en m/s. Una pérdida candidata penaliza el error absoluto en rapidez y añade $1-\cos(\hat{\mathbf v},\mathbf v)$ con denominador estable y exclusión de calmas observadas. Fijar umbral, unidades y ponderación en desarrollo. La métrica computa dos RMSE de componentes. Un mejor ángulo puede empeorar el score.
- Fijar ambos pesos auxiliares en cero en las comparaciones principales. La mezcla adaptativa $\alpha\hat Y_r+(1-\alpha)\hat Y_d$ queda como hipótesis posterior. Dos ramas capaces de aprender campos equivalentes hacen que $\alpha$ carezca de interpretación única. Conservación del promedio GFS, divergencia nula y otras restricciones fuertes necesitarían evidencia adicional sobre las simulaciones.
