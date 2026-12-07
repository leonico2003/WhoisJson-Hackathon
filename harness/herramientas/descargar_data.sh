#!/usr/bin/env bash
# Descarga la data oficial de Kaggle en data/. Desde la raíz del repositorio:
#     bash harness/herramientas/descargar_data.sh
# Requiere el CLI de Kaggle (pip install kaggle), credenciales en ~/.kaggle y haber aceptado las reglas.
# Si ya bajaste el ZIP o la carpeta a mano, copia los cuatro archivos a data/.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p data
kaggle competitions download -c hackathon-ia-pucp-2026 -p data
python -c "import zipfile; zipfile.ZipFile('data/hackathon-ia-pucp-2026.zip').extractall('data')"
rm -f data/hackathon-ia-pucp-2026.zip
ls -la data
