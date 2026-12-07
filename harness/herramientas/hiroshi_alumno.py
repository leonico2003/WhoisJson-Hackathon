"""Reentrena la familia de Hiroshi (celdas 0-10 del notebook) con train + horas de test pseudo-etiquetadas.

    python -m harness.herramientas.hiroshi_alumno --maestro runs/familias/familias.npz --campo mezcla \
        --salida runs/hiroshi_alumno/v1

Inserta una celda después de la carga de datos que agrega a Xtr/Ytr/ttr las horas del maestro, ordenadas
por tiempo. Escribe el notebook ejecutado, registro.log, models/ y hiroshi.csv en la carpeta de salida.
"""
import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

INYECCION = '''# Auto-entrenamiento: horas de test con pseudo-etiquetas del maestro
_m = np.load(os.environ["MAESTRO"])
_mt, _my = _m["times"].astype(str), _m[os.environ.get("CAMPO", "mezcla")].astype(np.float32)
_pos = {t: i for i, t in enumerate(tte)}
_idx = np.array([_pos[t] for t in _mt])
Xtr = np.concatenate([Xtr, Xte[_idx]])
Ytr = np.concatenate([Ytr, _my])
ttr = np.concatenate([ttr, _mt])
_ord = np.argsort(ttr)
Xtr, Ytr, ttr = Xtr[_ord], Ytr[_ord], ttr[_ord]
print(f"Con pseudo-etiquetas: X={Xtr.shape} ({ttr[0]} -> {ttr[-1]})")
'''


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--maestro", type=Path, required=True)
    p.add_argument("--campo", default="mezcla")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--salida", type=Path, required=True)
    a = p.parse_args()
    raiz = Path(__file__).resolve().parents[2]
    nb = nbformat.read(raiz / "train/submission_notebook.ipynb", as_version=4)
    cells = nb.cells[:11]
    cells.insert(3, nbformat.v4.new_code_cell(INYECCION))
    nb.cells = cells
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs = []
            # El último bloque fuera de muestra debe cubrir las horas agregadas; si no, su predicción queda en 0
            # y contamina pix_bias_mj y el apilado de U, V.
            c.source = c.source.replace('"2024-05-11 00:00", "2024-06-30 23:00"', '"2024-05-11 00:00", "2024-08-31 23:00"')
    os.environ.update(REPO_DIR=str(raiz), DATA_DIR=str(a.data.resolve()), SALIDA_ENTREGA=str(a.salida.resolve()),
                      MAESTRO=str(a.maestro.resolve()), CAMPO=a.campo, PYTHONUNBUFFERED="1")
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    log = (a.salida.parent / (a.salida.name + "_registro.log")).open("w", encoding="utf-8", buffering=1)

    class Cliente(NotebookClient):
        def process_message(self, msg, cell, cell_index):
            if msg["msg_type"] == "stream":
                log.write(msg["content"]["text"])
            return super().process_message(msg, cell, cell_index)

    try:
        Cliente(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(raiz)}}).execute()
        log.write("\nNOTEBOOK COMPLETADO\n")
    finally:
        nbformat.write(nb, a.salida.parent / (a.salida.name + "_ejecutado.ipynb"))
        log.close()


if __name__ == "__main__":
    main()
