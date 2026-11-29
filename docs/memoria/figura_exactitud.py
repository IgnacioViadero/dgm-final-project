"""Figura de exactitud sobre los 90 problemas de test.

    python figura_exactitud.py

Las cifras de ARCA fase 1 salen de `eval/plot_numeric.py` (las mismas que
usa la figura del cuaderno de experimentos) y las del proyecto, de
`reports/numeric_hf_t0_600_stats.json` y `reports/numeric_ep_t0.json`.
La fila del sistema con router no esta en `reports/`: se escribe aqui con
el valor comunicado por quien ejecuto esa corrida.
"""

import json
import pathlib

from estilo_figuras import COLOR, TENUE, TINTA, aplica_estilo, guarda

RAIZ = pathlib.Path(__file__).resolve().parents[2]
REPORTS = RAIZ / "reports"
N_TEST = 90

GRIS = ["#c9c9c9", "#9a9a9a", "#6b6b6b"]


def cifras_del_repo():
    """Aciertos sobre los 90 de test que si estan medidos en `reports/`."""
    stats = json.loads((REPORTS / "numeric_hf_t0_600_stats.json").read_text())
    ep = json.loads((REPORTS / "numeric_ep_t0.json").read_text())
    return {
        "monolitico_17": stats["counts"]["test"]["monolithic"]["total"]["hits"],
        "especialistas_17": stats["counts"]["test"]["specialists"]["total"]["hits"],
        "especialistas_27": round(ep["summary"]["specialists"]["accuracy"] * N_TEST),
    }


def main():
    medidas = cifras_del_repo()
    # (etiqueta, aciertos, color). De abajo arriba en el eje.
    filas = [
        ("ARCA fase 1 · base · 0,6B", 4, GRIS[0]),
        ("ARCA fase 1 · SFT · 0,6B", 13, GRIS[1]),
        ("ARCA fase 1 · GRPO · 0,6B", 23, GRIS[2]),
        ("C1  Monolítico · 1,7B", medidas["monolitico_17"], COLOR[5]),
        ("C2  Especialistas · 1,7B", medidas["especialistas_17"], COLOR[0]),
        ("C3  Sistema con router · 1,7B", 89, COLOR[2]),
        ("C4  Especialistas · 27B", medidas["especialistas_27"], COLOR[1]),
    ]

    aplica_estilo()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.3, 1.30))
    etiquetas = [f[0] for f in filas][::-1]
    valores = [f[1] for f in filas][::-1]
    colores = [f[2] for f in filas][::-1]
    posiciones = range(len(filas))

    ax.barh(list(posiciones), valores, color=colores, height=0.68)
    for y, v in zip(posiciones, valores):
        ax.text(v + 1.2, y, f"{v}/{N_TEST}", va="center", ha="left",
                fontsize=8.5, color=TINTA)

    ax.axvline(N_TEST, color=TENUE, lw=0.8, ls=":")
    ax.set_yticks(list(posiciones))
    ax.set_yticklabels(etiquetas, fontsize=8.5)
    ax.set_xlim(0, N_TEST + 9)
    ax.set_xlabel("problemas resueltos correctamente (de 90)")
    ax.set_xticks([0, 23, 45, 68, 90])

    destino = pathlib.Path(__file__).parent / "figuras" / "exactitud_90.png"
    print(guarda(fig, str(destino)))


if __name__ == "__main__":
    main()
