"""Estilo comun de las figuras de la memoria.

    from estilo_figuras import aplica_estilo, COLOR, TINTA, TENUE, guarda

    aplica_estilo()
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.plot(x, y, color=COLOR[0])
    guarda(fig, "figuras/mi_figura.png")

Para que todas las figuras del documento se vean como una sola serie hace
falta fijar en UN sitio tres cosas, no solo los colores:

PALETA
    Okabe-Ito, que es segura para daltonismo. El orden es fijo: la serie
    i-esima usa siempre `COLOR[i]`, de modo que el mismo concepto lleva el
    mismo color en todas las figuras. Las lineas de referencia y los ejes
    van en gris (`TENUE`) y el texto en gris muy oscuro (`TINTA`), no en
    negro puro: con negro, los ejes compiten con los datos.

CUERPO DE LETRA
    9 pt. La regla es que el texto de la figura salga parecido al del
    documento DESPUES de escalarla. Con figuras a `0.85\\textwidth` sobre
    un cuerpo de 11 pt, de 8 a 10 pt en la figura es lo que cuadra; si la
    figura se inserta mas pequena, hay que subirlo, no bajarlo.

RESOLUCION
    150 ppp para figuras de linea y 200 ppp si llevan nubes de puntos
    densas, que es donde se nota el remuestreo. Por encima de 200 solo
    crece el fichero.

El backend se fija a Agg porque estos guiones se ejecutan sin pantalla.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Okabe-Ito. Orden fijo: una tonalidad por serie, la misma en todo el documento.
COLOR = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
         "#E69F00", "#56B4E9", "#F0E442", "#000000"]
TINTA = "#222222"   # texto y marcas de los ejes
TENUE = "#888888"   # lineas de los ejes, rejilla y lineas de referencia

PPP_LINEA = 150
PPP_PUNTOS = 200


def aplica_estilo(cuerpo=9):
    """Fija los rcParams comunes. Se llama una vez por guion."""
    plt.rcParams.update({
        "font.size": cuerpo,
        "axes.edgecolor": TENUE,
        "axes.labelcolor": TINTA,
        "xtick.color": TINTA,
        "ytick.color": TINTA,
        "text.color": TINTA,
        # Sin marco por arriba ni por la derecha: dos lineas menos que no
        # dicen nada.
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
        "figure.constrained_layout.use": True,
        "savefig.bbox": "tight",
    })
    return plt.rcParams


def guarda(fig, destino, ppp=PPP_LINEA):
    """Guarda la figura y devuelve la ruta, para poder imprimirla."""
    fig.savefig(destino, dpi=ppp)
    plt.close(fig)
    return destino


if __name__ == "__main__":
    # Figura de muestra: la que cita sec_introduccion.tex.
    import numpy as np

    aplica_estilo()
    x = np.linspace(0, 10, 200)
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.axhline(0, color=TENUE, lw=1)
    for i, k in enumerate((1.0, 0.6, 0.3)):
        ax.plot(x, np.sin(k * x), color=COLOR[i], lw=1.6, label="serie %d" % (i + 1))
    ax.set_xlabel("x")
    ax.set_ylabel("valor")
    ax.legend(loc="upper right")
    print(guarda(fig, "figuras/ejemplo.png"))
