# Pesos del modelo

El checkpoint elegido para el envío debe ser el mismo que carga el producto mediante `--pesos`. Los `model.pt` generados por el proyecto guardan los pesos y las constantes de inferencia. El estado del optimizador queda fuera. Coloca aquí el checkpoint elegido o agrega el enlace público de distribución si supera el límite de GitHub.

## Corridas locales verificadas al 6 de diciembre de 2026

Cada carpeta contiene `model.pt`, `submission.csv` y `results.json`. `runs/` se conserva localmente. El enlace de distribución está pendiente de la elección de la corrida. [Comandos de reproducción](../README.md#cnn-del-equipo) · [Candidato multisemilla](../README.md#candidato-multisemilla)

| Modelo | Carpeta local | Tamaño de `model.pt` |
|---|---|---:|
| CNN compacta | `runs/cnn-20261127-134849-593122/selected/` | 1 277 176 bytes |
| Dos CNN de semilla 0 + PCA48 | `runs/weather-embedding-final-v2/` | 6 010 939 bytes |
| Seis CNN + PCA48, CLI | `runs/weather-seed-average-final-v1/` | 11 835 347 bytes |
| Seis CNN + PCA48, notebook local | `runs/cnn-20261206-130912-372268/multisemilla/` | 11 835 347 bytes |

### Huellas SHA-256

| Modelo | `model.pt` | `submission.csv` |
|---|---|---|
| CNN compacta | `98f45097d7d678f43d01b0da51fbfa453d90bfbdec8745a583d3000697ea915d` | `867a0530ae332a9c7bcac9ec8526eb907345e08c8b0214f10b2085e1cb42fd2f` |
| Dos CNN de semilla 0 + PCA48 | `ffb29b626cda8e27fa02f7b29bf9477f3e22325880b27c4adf81a034e3143385` | `5d477b112845df1e1f6b188cf0b66b71fae5c4de4a5080a5f580d10a062218c1` |
| Seis CNN + PCA48, CLI | `4ff4df46c635342d580538afa180f0a6bbfdc27f82580b06ba4aac1d77b48b6c` | `9d2cd2380839a719b793654356489e856defac0d1d7d023b4b1fc230b551e494` |
| Seis CNN + PCA48, notebook local | `038860047a53606bbd7701d56135d6a60b778e63b9f13f0ba8499e5fd3662019` | `38aa82e96b1c0784ccdf2687e4d72ffae7cde1d5f432fa01716ab02e32e2a4d8` |

La app reprodujo las 646 800 filas de cada CSV multisemilla en CUDA con su checkpoint correspondiente. Los dos reentrenamientos difieren en 2846 filas, con diferencia máxima de 0,001 a tres decimales. [Verificación de reproducibilidad](../docs/DECISION_LOG.md#promedio-de-semillas-entrenamiento-final-y-paridad)
