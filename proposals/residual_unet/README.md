# U-Net residual para la Cordillera Blanca (E02)

`model.py` implementa el decodificador de la propuesta. El modelo compartido de `app/downscaling.py` prepara tres horas GFS, codifica en la grilla completa de 17×13 y remapea por coordenadas. En la grilla WRF se concatenan las características meteorológicas, el DEM y ocho mapas estáticos aprendidos.

El decodificador conserva una rama a 70×35 con 32 canales. La segunda rama reduce a 35×17, procesa el contexto con 64 canales y vuelve a 70×35. Ambas interpolaciones bilineales usan los mismos centros extremos para respetar el borde oriental. La red concatena las dos ramas y predice cuatro correcciones en el orden RH, T, U, V. La capa de salida empieza en cero, por lo que la primera predicción recupera la climatología WRF horaria más la anomalía GFS remapeada.

## Reproducir desde la raíz del repositorio

Para entrenar una semilla en desarrollo con PyTorch y los datos oficiales en `data/`:

```bash
python -m train.cnn --architecture residual_unet --device cuda --seed 0 --output runs/residual_unet/dev-s0
```

Para ejecutar la comparación completa con la CNN compacta usando un directorio de salida nuevo:

```bash
python -m proposals.residual_unet.compare --device cuda --output runs/residual_unet/reproduccion
python -m unittest -v train.test_cnn proposals.residual_unet.test_model
```

En Windows, el intérprete incluido en el entorno local de este proyecto se invoca con `.\.venv\python.exe`. Cada corrida escribe `model.pt` y `results.json`. La app admite esos checkpoints con `--pesos`. En el notebook de submission, la fase `dev` incluye la propuesta.

## Protocolo

El primer bloque de validación empieza el 16 de mayo de 2024 y termina antes del 1 de junio. El segundo abarca del 1 al 15 de junio inclusive. Cada corrida ajusta sus estadísticas con las horas anteriores a su propio bloque y construye ventanas separadas. Las dos redes comparten entradas, base corregida, MSE normalizado, optimizador, lote 32, 25 épocas y semillas 0, 17 y 42. El criterio por corrida es el mejor score local a cadencia de tres horas. Los bloques se usan para desarrollo.

La U-Net tiene 91 060 parámetros frente a los 54 132 de la compacta. La comparación iguala las actualizaciones de entrenamiento, con mayor capacidad y coste por paso para la U-Net. Los resultados se registran en [el registro de decisiones](../../docs/DECISION_LOG.md).
