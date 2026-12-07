"""Despeja el error y el sesgo de una variable en el público a partir de dos envíos sonda.

    python -m harness.herramientas.sonda --variable RH --delta 4 --base 0.51251 --mas 0.5xxxx --menos 0.5xxxx

Las sondas son el envío base con la variable desplazada en +delta y -delta. Con S = 1 - media(R_v/O_v):
R_± = R + 4·O·(S_base - S_±) y R_±² = R² ± 2·delta·b + delta². Se despeja R (error del envío base en esa
variable) y b (sesgo medio predicho - real). El recorte de RH a [0, 100] en las sondas sesga apenas la cuenta.
"""
import argparse

OFICIAL = {"RH": 25.360, "T": 2.0652, "U": 2.6776, "V": 2.0876}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variable", choices=OFICIAL, required=True)
    p.add_argument("--delta", type=float, required=True)
    p.add_argument("--base", type=float, required=True)
    p.add_argument("--mas", type=float, required=True)
    p.add_argument("--menos", type=float, required=True)
    a = p.parse_args()
    o, d = OFICIAL[a.variable], a.delta
    da, dc = 4 * o * (a.base - a.mas), 4 * o * (a.base - a.menos)
    r = (2 * d * d - da * da - dc * dc) / (2 * (da + dc))
    b = ((r + da) ** 2 - (r + dc) ** 2) / (4 * d)
    mejora = (r - (max(r * r - b * b, 0.0)) ** 0.5) / o / 4
    print(f"{a.variable}: RMSE publico {r:.3f} (cociente {r / o:.3f}) | sesgo medio {b:+.3f}")
    print(f"restar el sesgo subiria el score en ~{mejora:.5f}")


if __name__ == "__main__":
    main()
