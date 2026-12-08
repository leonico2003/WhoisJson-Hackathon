"""Comparación GPU en ambos cortes. Repetir el comando retoma las etapas guardadas."""
import argparse
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def run(script, args, log):
    command = [sys.executable, "-B", "-u", str(ROOT / script), *args]
    print(f"Ejecutando {script} {' '.join(args)}", flush=True)
    with (ROOT / log).open("a", encoding="utf-8", buffering=1) as stream:
        with subprocess.Popen(command, cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace") as child:
            for line in child.stdout:
                stream.write(line)
                print(line, end="", flush=True)
            if child.wait() != 0:
                raise SystemExit(f"Etapa interrumpida. Revisa {ROOT / log}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reanudar", action="store_true", help="Retomar desde las etapas terminadas (por defecto)")
    parser.parse_args()
    with (ROOT / "control.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Ya hay otra ejecución de validar.py en curso")
        for fold in ["C", "B"]:
            report = ROOT / f"resultado_{fold}.json"
            if report.exists():
                continue
            hiroshi = ROOT / f"hiroshi_{fold}"
            if not all((hiroshi / n).is_file() for n in ["pred.npy", "times.npy"]):
                run("hiroshi.py", [fold], f"hiroshi_{fold}_ejecucion.log")
            run("comparar.py", ["entrenar", fold], f"redes_{fold}.log")
            run("comparar.py", ["evaluar", fold], f"comparacion_{fold}.log")
        for fold in ["B", "C"]:
            s = json.loads((ROOT / f"resultado_{fold}.json").read_text(encoding="utf-8"))
            base = s["por_modelo"]["mezcla_control"]["score"]
            noise = s["por_modelo"]["mezcla_con_ruido"]["score"]
            print(f"{fold} | {s['horas']} horas | control {base:.6f} | ruido {noise:.6f} | delta {noise-base:+.6f}")

if __name__ == "__main__":
    main()

