"""Reutiliza conjuntos de semillas completos del mismo corte en la inferencia del notebook."""
from pathlib import Path
from textwrap import indent
from zipfile import BadZipFile, ZipFile

def complete_group(fold_dir, name, seeds):
    candidates = sorted((fold_dir / "reintentos").glob("*/models"), reverse=True)
    for folder in [*candidates, fold_dir / "models"]:
        paths = [folder / f"{name}_s{s}.pt" for s in seeds]
        if not all(p.is_file() for p in paths):
            continue
        try:
            for p in paths:
                with ZipFile(p) as z:
                    if z.testzip() is not None:
                        raise BadZipFile(str(p))
        except (OSError, BadZipFile):
            continue
        print(f"Recuperadas {len(paths)} semillas de {name}", flush=True)
        return folder
    return None

def with_resume(source):
    # Se conserva la inferencia original, que siempre recarga el checkpoint fp16.
    # Se recuperan familias completas para preservar el orden de lotes entre semillas.
    loop = "    for seed in seeds:\n"
    start = "        ema = copy.deepcopy(model) if use_ema else None\n"
    end = "        files.append(ckpt_file.name)\n"
    if any(source.count(s) != 1 for s in (loop, start, end)):
        raise ValueError("Cambió la estructura del notebook de Hiroshi")
    source = source.replace(loop, "    cached = cached_group(key_name, seeds)\n" + loop)
    begin, finish = source.index(start), source.index(end)
    train = indent(source[begin:finish], "    ")
    return (source[:begin] + "        if cached is None:\n" + train
            + "        else:\n"
            + "            eval_m = model\n"
            + '            ckpt_file = cached / f"{key_name}_s{seed}.pt"\n' + source[finish:])

