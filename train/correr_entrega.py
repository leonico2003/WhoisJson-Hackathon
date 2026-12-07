"""Ejecuta el notebook con el intérprete CUDA actual y conserva su salida y el registro."""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import nbformat
import torch
from nbclient import NotebookClient


def ejecutar(data, carpeta, notebook=None):
    raiz = Path(__file__).resolve().parents[1]
    data, carpeta = data.resolve(), carpeta.resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("Este comando requiere un intérprete con PyTorch CUDA.")
    for archivo in ("train.npz", "test.npz", "static.npz", "sample_submission.csv"):
        if not (data / archivo).is_file():
            raise FileNotFoundError(data / archivo)
    carpeta.mkdir(parents=True, exist_ok=False)
    plantilla = notebook or raiz / "train/submission_notebook.ipynb"
    nb = nbformat.read(plantilla, as_version=4)
    copia = carpeta / "submission_notebook.ipynb"
    estado = carpeta / "estado.json"
    def marcar(fase, detalle=""):
        temp = estado.with_suffix(".tmp")
        temp.write_text(json.dumps({"estado": fase, "detalle": detalle}, ensure_ascii=False), encoding="utf-8")
        temp.replace(estado)

    os.environ.update(REPO_DIR=str(raiz), DATA_DIR=str(data), SALIDA_ENTREGA=str(carpeta), PYTHONUNBUFFERED="1")
    print(f"GPU: {torch.cuda.get_device_name(0)}\nResultados: {carpeta}", flush=True)
    marcar("ejecutando")
    with (carpeta / "registro.log").open("w", encoding="utf-8", buffering=1) as log:
        class Cliente(NotebookClient):
            def process_message(self, msg, cell, cell_index):
                if msg["msg_type"] == "stream":
                    texto = msg["content"]["text"]
                    print(texto, end="", flush=True)
                    log.write(texto)
                return super().process_message(msg, cell, cell_index)
        try:
            Cliente(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(raiz)}}).execute()
            nbformat.write(nb, copia)
            marcar("completado")
        except BaseException as exc:
            nbformat.write(nb, copia)
            marcar("fallido", str(exc))
            raise
    print(f"Notebook ejecutado: {copia}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    salida = args.salida or Path("runs") / datetime.now().strftime("entrega-%Y%m%d-%H%M%S")
    ejecutar(args.data, salida)
