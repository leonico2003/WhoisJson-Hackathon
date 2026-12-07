# Pesos de la mezcla 50/50

El predictor lee la familia de Hiroshi del directorio actual y los 17 checkpoints de Joaquín de `joaquin/`. El notebook entrena ambos y guarda estos mismos nombres en el directorio de la corrida. Los manifiestos son `bundle_config.json` y `joaquin/conjunto.json`.

Los 17 checkpoints de Joaquín (fp16, 53 MB en total) están incluidos en `joaquin/`.

El banco de análogos contiene filas derivadas del entrenamiento oficial. Cada participante lo reconstruye una vez con sus propios datos, desde la raíz:

```cmd
python -m train.preparar_analogos --data data --modelos models
```

La inferencia posterior utiliza ese banco local. Los campos GFS del banco conservan precisión float32 para reproducir las distancias del entrenamiento y la humedad se almacena en uint8. [Reglas de uso de datos](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/rules)
