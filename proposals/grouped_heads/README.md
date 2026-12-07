# CNN residual con cabezas especializadas

La propuesta compara una cabeza común de 32 canales, dos cabezas de 16 canales para RH/T y U/V, y cuatro cabezas de 8 canales en el orden RH, T, U, V. Cada filtro de la última convolución oculta 3×3 recibe las 32 características del tronco compartido. La proyección final agrupada 1×1 asigna los filtros de cada rama exclusivamente a sus salidas. Así, el gradiente de un canal solo actualiza los filtros ocultos de su grupo y el tronco compartido. Las tres salidas residuales parten de una corrección cero.

Desde la raíz, con PyTorch y los datos oficiales, el siguiente comando entrena las tres variantes con las semillas 0, 17 y 42 en los bloques del 16–31 de mayo y del 1–15 de junio. Cada ejecución necesita un directorio de salida nuevo.

```bash
python -m proposals.grouped_heads.compare --device cuda --output runs/grouped_heads/reproduccion
```

Para una sola corrida se puede usar `python -m train.cnn --architecture two_heads --output runs/grouped_heads/dos-cabezas` o elegir `four_heads`. El notebook incluye ambas en la fase `dev`. Las fechas evaluadas, la configuración y las métricas quedan en el `results.json` junto al `model.pt` que admite la app. [Registro de resultados](../../docs/DECISION_LOG.md)
