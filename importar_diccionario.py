# -*- coding: utf-8 -*-
"""Carga el vocabulario del diccionario de fotos al corpus, como propuestas.

Cada foto muestra un instante de una sena: sirve de nombre y de referencia
visual para el anotador, pero el movimiento que lee el motor solo se obtiene
grabando el video.  Las palabras quedan en estado "propuesta" hasta que un
anotador sordo les adjunte su video.
"""

import os
import sys

import almacen_corpus as corpus

EXTENSIONES = (".jpg", ".jpeg", ".png")


def imagenes(raiz):
    for carpeta, _, archivos in os.walk(raiz):
        for archivo in sorted(archivos):
            if os.path.splitext(archivo)[1].lower() in EXTENSIONES:
                ruta = os.path.join(carpeta, archivo)
                yield {
                    "glosa": os.path.splitext(archivo)[0],
                    "categoria": os.path.basename(carpeta),
                    "referencia": os.path.relpath(ruta, raiz),
                }


def main():
    raiz = sys.argv[1] if len(sys.argv) > 1 else corpus.RAIZ_IMAGENES
    if not os.path.isdir(raiz):
        raise SystemExit("No existe la carpeta del diccionario: %s" % raiz)
    items = sorted(imagenes(raiz), key=lambda i: (i["categoria"], i["glosa"]))
    nuevos, repetidos = corpus.importar_vocabulario(items)
    print("Carpeta: %s" % raiz)
    print("  %d imagenes revisadas" % len(items))
    print("  %d palabras nuevas, %d ya estaban" % (nuevos, repetidos))
    por_categoria = {}
    for item in items:
        por_categoria[item["categoria"]] = por_categoria.get(item["categoria"], 0) + 1
    for categoria, cuenta in sorted(por_categoria.items()):
        print("  %-32s %3d" % (categoria, cuenta))
    print("Total en el corpus: %d palabras" % len(corpus.listado()))


if __name__ == "__main__":
    main()
