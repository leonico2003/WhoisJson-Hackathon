"""Corre la familia de Hiroshi (notebook) sobre un corte de validación: ajusta con train antes del corte y
predice el bloque como si fuera el test. Sirve para mezclar familias con pesos validados.

    python -m harness.herramientas.hiroshi_corte --corte C --salida runs/hiroshi_corte/C

Cortes (iguales a exp.py): B = ajuste < 1 jun, bloque 1–30 jun; C = ajuste < 16 jun, bloque 16–30 jun.
Guarda pred.npy (horas del bloque, 70, 35, 4), times.npy y el registro de la ejecución.
"""
import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

CORTES = {"B": "2024060100", "C": "2024061600"}

INYECCION = '''# Corte de validacion: el bloque de train desde el corte hace de test
_corte = os.environ["CORTE_DESDE"]
_bloque = ttr >= _corte
Xte, tte = Xtr[_bloque], ttr[_bloque]
Xtr, Ytr, ttr = Xtr[~_bloque], Ytr[~_bloque], ttr[~_bloque]
print(f"Corte {_corte}: ajuste {Xtr.shape[0]} horas ({ttr[0]} -> {ttr[-1]}), bloque {Xte.shape[0]} horas")
'''

FINAL = '''# Combinacion final sobre el bloque (sin escribir el submission)
rh_tree_te = 0.55 * pred_elev_rh_te + 0.45 * pred_lgbm_dir_rh_te
P_rh_te = from_logit_rh(0.76 * to_logit_rh(pth_dl_te[..., 0]) + 0.08 * to_logit_rh(rh_tree_te) + 0.16 * to_logit_rh(analog_rh_te))
P_t_te = pth_dl_te[..., 1] + 0.10 * pix_bias_mj[None, ..., 1]
P_uv_te = pwd_dl_te + 0.18 * res_corr_uv_te
P_uv_te[..., 0] = P_uv_te[..., 0] + 0.08 * pix_bias_mj[None, ..., 2]
P_te = np.stack([np.clip(P_rh_te, 0.0, 100.0), P_t_te, P_uv_te[..., 0], P_uv_te[..., 1]], axis=-1)
np.save(salida / "pred.npy", P_te.astype(np.float32))
np.save(salida / "times.npy", tte)
print("CORTE COMPLETADO", P_te.shape)
'''


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corte", choices=CORTES, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--salida", type=Path, required=True)
    a = p.parse_args()
    raiz = Path(__file__).resolve().parents[2]
    nb = nbformat.read(raiz / "train/submission_notebook.ipynb", as_version=4)
    cells = nb.cells[:10]
    cells.insert(3, nbformat.v4.new_code_cell(INYECCION))
    cells.append(nbformat.v4.new_code_cell(FINAL))
    nb.cells = cells
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs = []
    os.environ.update(REPO_DIR=str(raiz), DATA_DIR=str(a.data.resolve()), SALIDA_ENTREGA=str(a.salida.resolve()),
                      CORTE_DESDE=CORTES[a.corte], PYTHONUNBUFFERED="1")
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    log = (a.salida.parent / (a.salida.name + "_registro.log")).open("w", encoding="utf-8", buffering=1)

    class Cliente(NotebookClient):
        def process_message(self, msg, cell, cell_index):
            if msg["msg_type"] == "stream":
                log.write(msg["content"]["text"])
            return super().process_message(msg, cell, cell_index)

    try:
        Cliente(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(raiz)}}).execute()
    finally:
        nbformat.write(nb, a.salida.parent / (a.salida.name + "_ejecutado.ipynb"))
        log.close()


if __name__ == "__main__":
    main()
