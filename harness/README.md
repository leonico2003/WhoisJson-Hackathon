# Harness · cómo trabajamos

Reglas, estado, decisiones y seguimiento del equipo. Se actualiza con cada commit que cambie el modelo o
el envío, para que quien haga `git pull` sepa en qué vamos.

| Ruta | Para qué |
|---|---|
| [`REGLAS.md`](REGLAS.md) | Reglas de trabajo de la etapa actual |
| [`ESTADO.md`](ESTADO.md) | Score vigente, rama de referencia y pendientes |
| [`DECISIONES.md`](DECISIONES.md) | Registro de decisiones (`D-xxx`) |
| [`seguimiento/experimentos.csv`](seguimiento/experimentos.csv) | Registro de la rama base |
| [`seguimiento/envios.csv`](seguimiento/envios.csv) | Cada envío a Kaggle |
| [`analisis/`](analisis/) | Problema, métrica, [EDA](analisis/EDA.md) y plan de mejora |
| [`avances modelo/`](../avances%20modelo/README.md) | Experimentos de la rama de desarrollo, resultados, documentación y pesos |
| [`eda/eda.py`](eda/eda.py) | EDA reproducible: `python -m harness.eda.eda --data data --salida harness/eda` |
| [`herramientas/descargar_data.sh`](herramientas/descargar_data.sh) | Baja la data oficial a `data/` |

Al empezar: leer `REGLAS.md` y `ESTADO.md`. Al terminar: actualizar `ESTADO.md`, `DECISIONES.md` y
`seguimiento/`.
