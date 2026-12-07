# Reglas de trabajo

Si algo de aquí choca con las bases oficiales del reto, prevalecen las bases.

## 1 · Etapa actual: subir la métrica

- Objetivo único: mejorar el score de Kaggle sin romper la reproducibilidad del notebook de entrega.
  Producto, README y pitch quedan congelados salvo acuerdo del equipo.
- Línea base: **0,51211** público (mezcla 50/50 Hiroshi + Joaquín).
- Toda propuesta se valida primero con cortes temporales (A, B, C, S, H1, H2 de `proposals/gpu_sweep/exp.py`
  o equivalentes). Nunca split aleatorio. `test.npz` solo para predecir.
- Una idea pasa a envío si mejora la mayoría de cortes, no solo uno.
- Los pesos de mezcla se fijan con predicciones fuera de muestra, no mirando el leaderboard público.
- Cada experimento va a `seguimiento/experimentos.csv` y cada envío a `seguimiento/envios.csv`.
- Los envíos se acuerdan en el grupo (hay límite diario). Para la entrega final se marcan dos: la mejor en
  validación local y la mejor pública, si son distintas.

## 2 · Higiene del repositorio

- En el repo solo va lo que forma parte del proyecto: código, notebooks, pesos, documentación y este harness.
- Nada de archivos de configuración personales de editores o herramientas, notas privadas, prompts ni rutas
  de máquinas concretas.
- Commits con autor y correo reales del integrante, en español, breves y con el estilo de `git log`.
- Notebooks sin metadatos de extensiones; salidas guardadas solo si la entrega las exige.
- No se reescribe historia publicada. Solo commits nuevos.

## 3 · Datos

- La data oficial va en `data/` (ignorada por Git): `bash harness/herramientas/descargar_data.sh`.
- Nunca se commitea data ni derivados con filas de la data (por ejemplo, el banco de análogos).
- Solo data oficial para entrenar y para el envío. Open-Meteo solo para el producto.

## 4 · Decisiones y estado

- Toda decisión no trivial (qué probar, descartar, mezclar o enviar) se anota en `DECISIONES.md` con fecha,
  contexto, decisión, evidencia y quién la aprobó.
- `ESTADO.md` se actualiza al cerrar cada sesión de trabajo.
- Salidas de corridas en `runs/` (ignorada).

## 5 · Git

- `main` reproduce el mejor envío vigente.
- Experimentos en ramas `exp/<tema>`; se integran a `main` cuando ganan en validación.
- Push a `main` solo de trabajo revisado por otro integrante o acordado en el grupo.
