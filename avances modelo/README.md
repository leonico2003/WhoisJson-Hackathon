# Avances del modelo

Aquí se reúnen los experimentos de la rama `exp/ventana-cnn192`, sus decisiones y sus artefactos. Los comandos se ejecutan desde la raíz del repositorio con el entorno de Python del proyecto.

| Carpeta | Contenido |
|---|---|
| [`experimentos/gpu_sweep/`](experimentos/gpu_sweep/) | Ventanas de CNN y ridge, especialistas de viento y temperatura, ajuste de humedad y diagnóstico del ensamble |
| [`experimentos/convlstm/`](experimentos/convlstm/) | Encoder recurrente y experimentos de sustitución y ampliación |
| [`experimentos/full_ensemble/`](experimentos/full_ensemble/) | Componentes espaciales, estadísticos y generativos del ensamble |
| [`documentacion/`](documentacion/) | [Diagnóstico del viento](documentacion/DIAGNOSTICO_VIENTO.md), resultados agregados y diagrama del ensamble |
| [`pesos/`](pesos/) | Archivos de pesos de los ensambles completo y de tres miembros |
| [`seguimiento/`](seguimiento/) | [Estado](seguimiento/ESTADO.md), [decisiones D-006 a D-016](seguimiento/DECISIONES.md) y [registro experimental](seguimiento/experimentos.csv) |

Para consultar los parámetros del diagnóstico de viento:

```powershell
.\.venv\python.exe -m "avances modelo.experimentos.gpu_sweep.diagnostico_mezcla_viento" --help
```

Los datos oficiales se leen desde `data/`. Las predicciones históricas, los registros de ejecución y las entregas experimentales se guardan en `runs/`. El código de entrenamiento y las funciones compartidas se importan desde el proyecto base.

La ejecución integral de ConvLSTM y la carga del ensamble completo requieren integrar sus arquitecturas con el constructor y el cargador del proyecto. El ensamble de tres miembros se carga mediante la arquitectura `weather_average`.
