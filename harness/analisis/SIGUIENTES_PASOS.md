# Siguientes pasos para subir la métrica (después del 07-dic)

Punto de partida: v5 enviado (Hiroshi y Joaquín reentrenados con pseudo-etiquetas + ridge_th; est. ≈ 0,518).
Cocientes del conjunto de Joaquín en validación: RH 0,366 · T 0,420 · U 0,590 · V 0,707. El viento es más
de la mitad del error que queda, y casi todo es escala chica (< 25 km).

Ordenadas por ganancia esperada / costo. Cada una se valida en los cortes A B C S antes de tocar un envío.

## 1. Mezcla entre familias por variable (y por hora) — esperado +0,003 a +0,008
Hoy la mezcla es 0,5/0,5 fija. Las dos familias difieren mucho (0,10–0,18 en escala oficial), así que hay
espacio para pesos por variable, incluso por hora UTC. Falta lo que lo impide: predicciones de la familia de
Hiroshi en los cortes. Paso concreto: correr el notebook de Hiroshi con train cortado en el corte C
(< 16 jun) y en el B (< 1 jun) — `hiroshi_alumno.py` ya sabe inyectar y recortar series; agregar un modo
"corte" que entrene con fit y prediga el bloque. ~30 min por corte, solo en la GPU.

## 2. Modelo por día de corrida (WRF reinicia a las 00 UTC) — esperado incierto, potencial mayor
El WRF de cada día es función del GFS de ese día desde su arranque. Las redes actuales ven una ventana de
±3 h. Una red espacio-temporal que reciba las 24 h del día de GFS (test.npz trae todas las horas) y
prediga las 8 horas puntuadas del día a la vez, con la hora desde el arranque como entrada, puede capturar
el spin-up y la memoria dentro del día. Con modelos lineales no rindió; con redes no se probó.
Prueba barata primero: ventana ±6 h y ±12 h en gcnn192 (W13, W25) en el corte C.

## 3. Segunda ronda de pseudo-etiquetas con el mejor maestro — esperado +0,002 a +0,003
Maestro = v5 (mejor que la mezcla original). Reentrenar alumnos de ambas familias. La validación de dos
rondas quedó cortada por memoria; correrla sola primero (`proposals/self_training/validar.py --rondas 2`).

## 4. Búsqueda de hiperparámetros con el objetivo correcto
Optuna con 1 semilla eligió redes anchas y cortas que ganan solas pero pierden al promediar semillas. Rehacer
con objetivo = score del promedio de 3 semillas en B y C (3× más caro; acotar a ancho 192–256, épocas 14–22).

## 5. Pérdida alineada con la métrica
La métrica es la media de RMSE/oficial por variable, no un MSE global. Entrenar con pérdida
Σ_v sqrt(MSE_v)/OFICIAL_v (por lote) en vez de MSE ponderado. Barato de probar en gcnn192_w7, corte C.

## Lo que no conviene (ya medido o no aplica a la métrica)
Peso a semanas recientes, stacker LightGBM del residuo, suavizado del viento, U-Net, modelos generativos
(mejoran el espectro pero no el RMSE), kriging/INLA (necesitan WRF observado en test).

## Regla de recursos
Un trabajo pesado a la vez (el notebook de Hiroshi ocupa ~4,5 GB; exp.py/busqueda ~3,8 GB). Con dos o tres
en paralelo el sistema se quedó sin memoria y cortó las corridas.

## Actualización 07-dic: techo medido
- v5 en público 0,51251 (+0,0004 sobre 0,51211, contra +0,006 estimado): la validación local ya no anticipa
  el público para mejoras chicas.
- Cota de mezcla con 23 modelos ajustada en el mismo corte: +0,010. Los errores de familias muy distintas
  (redes, ridge, LightGBM) se correlacionan 0,76–0,86.
- ~25 % del ECM es un patrón diario por píxel: conocerlo llevaría el score fuera de muestra de 0,496 a 0,560,
  pero no se predice desde el GFS del día (todas las variantes empeoran). Viene de lo que el WRF arrastra en su
  arranque y no está en las 4 variables de entrada (suelo, nubes).
- Conclusión: con solo RH, T, U, V del GFS como entrada, 0,55 local no es alcanzable; el margen real es
  ~+0,01. Descartados hoy: contexto del día de corrida, familia tabular, pérdida alineada, Optuna.
