"""Revision estatica de la memoria, sin compilar LaTeX.

    python revisa_tex.py .            # el directorio de la memoria
    python revisa_tex.py . --solo-errores

No sustituye a `pdflatex`: lo que hace es cazar antes de compilar los
fallos que en el registro de LaTeX salen como un error en la linea 1 de
un fichero que no es el culpable, y de paso las desviaciones de la guia
de estilo, que ninguna compilacion detecta.

Comprueba, como ERRORES:

1. Llaves desemparejadas, por fichero.
2. `\\begin` y `\\end` que no se corresponden, con la linea del que sobra.
3. `\\label` repetidas.
4. `\\ref`, `\\eqref` y `\\pageref` a etiquetas que no existen.
5. Claves citadas que no estan en ningun `.bib`.
6. Ficheros de `\\includegraphics` que no estan en `figuras/`.

Y como AVISOS de estilo, que no impiden compilar:

7. Entradas `.bib` que nunca se citan (plainnat no las imprime, pero
   estorban al releer la bibliografia).
8. Guiones largos o medios usados como puntuacion, comillas inglesas,
   primera persona y punto decimal en cifras.
9. Anchos de figura, para ver de un golpe si hay alguna fuera de norma.

Codigo de salida: 1 si hay errores, 0 si solo hay avisos.
"""

import argparse
import pathlib
import re
import sys
from collections import Counter

# Una linea de LaTeX puede llevar % escapado (\%), que no abre comentario.
COMENTARIO = re.compile(r"(?<!\\)%.*$")
ANCHO_NORMA = 0.85


def sin_comentarios(texto):
    """El fichero linea a linea, ya sin comentarios, 1-indexado."""
    return [(i, COMENTARIO.sub("", l)) for i, l in enumerate(texto.splitlines(), 1)]


def claves(cuerpo):
    """Las claves de un \\cite{a,b}, descartando parametros de macro (#1)."""
    return [c.strip() for c in cuerpo.split(",")
            if c.strip() and "#" not in c]


def revisa(raiz, solo_errores=False):
    raiz = pathlib.Path(raiz)
    tex = sorted(raiz.glob("*.tex"))
    if not tex:
        print("no hay ficheros .tex en %s" % raiz)
        return 1

    errores, avisos = [], []
    etiquetas, referencias, citadas = {}, [], {}
    anchos = []

    for f in tex:
        lineas = sin_comentarios(f.read_text(encoding="utf-8"))

        # 1. llaves. Se descuentan las escapadas, \{ y \}.
        abre = cierra = 0
        for _, l in lineas:
            limpia = re.sub(r"\\[{}]", "", l)
            abre += limpia.count("{")
            cierra += limpia.count("}")
        if abre != cierra:
            errores.append("%s: llaves desemparejadas, %d abiertas y %d cerradas"
                           % (f.name, abre, cierra))

        # 2. entornos
        pila = []
        for n, l in lineas:
            for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", l):
                verbo, entorno = m.group(1), m.group(2)
                if verbo == "begin":
                    pila.append((entorno, n))
                elif not pila:
                    errores.append("%s:%d: \\end{%s} sin \\begin"
                                   % (f.name, n, entorno))
                else:
                    abierto, linea_abierto = pila.pop()
                    if abierto != entorno:
                        errores.append(
                            "%s:%d: \\end{%s} cierra un \\begin{%s} de la linea %d"
                            % (f.name, n, entorno, abierto, linea_abierto))
        for entorno, n in pila:
            errores.append("%s:%d: \\begin{%s} sin cerrar" % (f.name, n, entorno))

        for n, l in lineas:
            # 3. etiquetas
            for m in re.finditer(r"\\label\{([^}]+)\}", l):
                clave = m.group(1)
                if clave in etiquetas:
                    errores.append("%s:%d: \\label{%s} repetida, ya estaba en %s"
                                   % (f.name, n, clave, etiquetas[clave]))
                else:
                    etiquetas[clave] = "%s:%d" % (f.name, n)
            # 4. referencias
            for m in re.finditer(r"\\(?:eq|page)?ref\{([^}]+)\}", l):
                referencias.append((m.group(1), "%s:%d" % (f.name, n)))
            # 5. citas, incluidas las de la bibliografia de datos
            for m in re.finditer(
                    r"\\(?:cite[tp]?|citedatos|citepdatos|citetdatos|refdatos)"
                    r"(?:\[[^\]]*\])*\{([^}]+)\}", l):
                for c in claves(m.group(1)):
                    citadas.setdefault(c, "%s:%d" % (f.name, n))
            # 6 y 9. figuras
            for m in re.finditer(
                    r"\\includegraphics(?:\[([^\]]*)\])?\{([^}]+)\}", l):
                opciones, nombre = m.group(1) or "", m.group(2)
                anchos.append((f.name, n, nombre, opciones.strip()))

    # 4. referencias colgadas
    for clave, donde in referencias:
        if clave not in etiquetas and "#" not in clave:
            errores.append("%s: \\ref{%s} no apunta a ninguna \\label"
                           % (donde, clave))

    # 5 y 7. bibliografia
    entradas = {}
    for b in sorted(raiz.glob("*.bib")):
        texto = b.read_text(encoding="utf-8")
        for m in re.finditer(r"^\s*@\w+\s*\{\s*([^,\s]+)", texto, re.M):
            entradas[m.group(1)] = b.name
    for clave, donde in sorted(citadas.items()):
        if clave not in entradas:
            errores.append("%s: se cita %s y no esta en ningun .bib"
                           % (donde, clave))
    for clave, fichero in sorted(entradas.items()):
        if clave not in citadas:
            avisos.append("%s: la entrada %s no se cita en ninguna parte"
                          % (fichero, clave))

    # 6. ficheros de figura
    for fichero, n, nombre, _ in anchos:
        base = raiz / "figuras" / nombre
        if not (base.exists() or
                any(base.with_suffix(e).exists()
                    for e in (".png", ".pdf", ".jpg", ".jpeg", ".eps"))):
            errores.append("%s:%d: la figura %s no esta en figuras/"
                           % (fichero, n, nombre))

    # 8. estilo
    reglas = [
        (re.compile(r"—"), "guion largo usado como puntuacion"),
        (re.compile(r"(?<![0-9$-])–(?![0-9])"), "guion medio usado como puntuacion"),
        (re.compile(r'"'), "comilla inglesa recta; van comillas latinas"),
        (re.compile(r"``|''"), "comillas inglesas de LaTeX; van comillas latinas"),
        (re.compile(r"\b(hemos|nuestro|nuestra|nuestros|nuestras|"
                    r"creemos|proponemos|observamos|usamos)\b", re.I),
         "primera persona; la memoria va en impersonal"),
        # 2.730 es separador de millares y es correcto, asi que solo se
        # queja de lo que no puede ser un grupo de millares: parte
        # decimal que no tiene tres cifras, o parte entera 0.
        (re.compile(r"(?<![\w.$\\/])(?:0\.\d+|\d+\.\d{1,2}|\d+\.\d{4,})(?![\w.])"),
         "punto decimal en una cifra; va coma decimal"),
    ]
    for f in tex:
        dentro_verbatim = False
        for n, l in sin_comentarios(f.read_text(encoding="utf-8")):
            if re.search(r"\\begin\{(verbatim|lstlisting)\}", l):
                dentro_verbatim = True
            if re.search(r"\\end\{(verbatim|lstlisting)\}", l):
                dentro_verbatim = False
                continue
            if dentro_verbatim:
                continue
            # Las rutas y los identificadores en \texttt{} llevan puntos y
            # guiones con toda la razon: se sacan antes de mirar.
            # Las ordenes de configuracion llevan numeros con punto que
            # son valores de LaTeX, no cifras del texto.
            prosa = re.sub(r"\\(?:re)?newcommand\*?\s*(?:\{[^}]*\}|\\\w+)"
                           r"(?:\[[^\]]*\])*\s*\{[^}]*\}", "", l)
            prosa = re.sub(r"\\(?:setlength|setcounter|setstretch|definecolor|"
                           r"captionsetup|setlist|vspace|hspace)\*?\s*"
                           r"(?:\{[^}]*\}|\[[^\]]*\])+", "", prosa)
            prosa = re.sub(r"\\(?:texttt|url|verb|path)\{[^}]*\}", "", prosa)
            prosa = re.sub(r"\$[^$]*\$", "", prosa)
            # Los corchetes de opciones son sintaxis, no prosa: ahi viven
            # los width=0.85 y los [numbers,sort&compress].
            prosa = re.sub(r"\[[^\]]*\]", "", prosa)
            for patron, queja in reglas:
                if patron.search(prosa):
                    avisos.append("%s:%d: %s" % (f.name, n, queja))

    # --- informe --------------------------------------------------------
    print("ficheros revisados: %d .tex, %d .bib" % (len(tex), len(list(raiz.glob("*.bib")))))
    print("etiquetas: %d | referencias: %d | claves citadas: %d | figuras: %d"
          % (len(etiquetas), len(referencias), len(citadas), len(anchos)))

    print("\nANCHOS DE FIGURA")
    for fichero, n, nombre, opciones in anchos:
        m = re.search(r"width\s*=\s*([0-9.]*)\s*\\textwidth", opciones)
        if m:
            valor = float(m.group(1)) if m.group(1) else 1.0
            marca = "ok" if valor <= ANCHO_NORMA + 1e-9 else "POR ENCIMA DE LA NORMA"
        else:
            valor, marca = None, "sin width en \\textwidth"
        print("  %-24s %s:%d  %s  [%s]"
              % (nombre, fichero, n, opciones or "(sin opciones)", marca))

    print("\nERRORES: %d" % len(errores))
    for e in errores:
        print("  " + e)

    if not solo_errores:
        print("\nAVISOS: %d" % len(avisos))
        for a, cuantas in Counter(avisos).items():
            print("  " + a + (" (x%d)" % cuantas if cuantas > 1 else ""))

    return 1 if errores else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("directorio", nargs="?", default=".",
                   help="directorio con main.tex (por omision, el actual)")
    p.add_argument("--solo-errores", action="store_true",
                   help="no imprimir los avisos de estilo")
    a = p.parse_args()
    sys.exit(revisa(a.directorio, a.solo_errores))
