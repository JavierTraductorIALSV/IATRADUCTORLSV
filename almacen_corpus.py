# -*- coding: utf-8 -*-
"""Corpus de senas: vocabulario y anotaciones de los anotadores sordos.

Un solo indice JSON en datos/corpus/corpus.json mas los videos en
datos/corpus/videos/.  El anotador puede registrar una palabra que no exista
en el vocabulario: entra como propuesta hasta que alguien la valide.
"""

import json
import os
import re
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
RUTA_DATOS = os.path.join(AQUI, "datos", "corpus")
RUTA_INDICE = os.path.join(RUTA_DATOS, "corpus.json")
RUTA_VIDEOS = os.path.join(RUTA_DATOS, "videos")
RUTA_DICCIONARIO = os.path.join(AQUI, "datos", "etiquetas", "diccionario_señas.json")
# fotos de cada sena: dan el vocabulario y la referencia visual, no el movimiento
RAIZ_IMAGENES = os.path.join(
    os.path.expanduser("~"), "Documents", "youtube javier",
    "DICCIONARIO DE LENGUA DE SEÑAS VENEZOLANA")

ESTADOS = ("propuesta", "anotada", "validada")


def cargar():
    if not os.path.isfile(RUTA_INDICE):
        return {"version": 1, "senas": []}
    with open(RUTA_INDICE, encoding="utf-8") as f:
        return json.load(f)


def guardar(datos):
    os.makedirs(RUTA_DATOS, exist_ok=True)
    temporal = RUTA_INDICE + ".tmp"
    with open(temporal, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=1)
    os.replace(temporal, RUTA_INDICE)      # el indice nunca queda a medias


def normalizar(texto):
    return re.sub(r"\s+", " ", (texto or "").strip()).upper()


def ahora():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def diccionario():
    if not os.path.isfile(RUTA_DICCIONARIO):
        return {}
    with open(RUTA_DICCIONARIO, encoding="utf-8") as f:
        return json.load(f)


def vocabulario(consulta="", limite=40):
    """Palabras del diccionario historico mas las del corpus, filtradas."""
    palabras = {}
    for glosa in diccionario():
        palabras[normalizar(glosa)] = {"glosa": glosa, "origen": "diccionario"}
    for sena in cargar()["senas"]:
        palabras[sena["glosa"]] = {"glosa": sena["glosa"],
                                   "espanol": sena.get("espanol", ""),
                                   "origen": "corpus",
                                   "estado": sena["estado"]}
    consulta = normalizar(consulta)
    lista = [v for g, v in sorted(palabras.items())
             if not consulta or consulta in g]
    return lista[:limite]


def crear_sena(glosa, espanol="", categoria="", notas="", origen="anotador"):
    """Registra una palabra nueva (sena desconocida) como propuesta."""
    glosa = normalizar(glosa)
    if not glosa:
        raise ValueError("falta la palabra de la sena")
    datos = cargar()
    for sena in datos["senas"]:
        if sena["glosa"] == glosa:
            return sena, False
    sena = {"glosa": glosa, "espanol": (espanol or "").strip(),
            "categoria": (categoria or "").strip(), "notas": (notas or "").strip(),
            "estado": "propuesta", "origen": origen, "creada": ahora(), "videos": []}
    datos["senas"].append(sena)
    guardar(datos)
    return sena, True


def guardar_video(contenido, extension):
    """Escribe el video con nombre propio; el nombre del celular no se usa."""
    os.makedirs(RUTA_VIDEOS, exist_ok=True)
    ident = time.strftime("%Y%m%d_%H%M%S") + "_%03d" % (int(time.time() * 1000) % 1000)
    ruta = os.path.join(RUTA_VIDEOS, ident + extension)
    with open(ruta, "wb") as f:
        f.write(contenido)
    return ident, ruta


def anotar(glosa, video, lectura, correcto=True, espanol="", notas="",
           espejado=False):
    """Adjunta una lectura a una palabra; si no existe, se crea como propuesta."""
    glosa = normalizar(glosa)
    if not glosa:
        raise ValueError("falta la palabra de la sena")
    if not video.get("ruta") or not os.path.isfile(video["ruta"]):
        raise ValueError("falta el video de la sena")
    datos = cargar()
    sena = next((s for s in datos["senas"] if s["glosa"] == glosa), None)
    if sena is None:
        sena = {"glosa": glosa, "espanol": "", "categoria": "",
                "notas": (notas or "").strip(), "estado": "propuesta",
                "origen": "anotador", "creada": ahora(), "videos": []}
        datos["senas"].append(sena)
    if (espanol or "").strip() and not sena.get("espanol"):
        sena["espanol"] = espanol.strip()
    sena["videos"].append({
        "id": video["id"],
        "archivo": os.path.relpath(video["ruta"], AQUI).replace("\\", "/"),
        "fecha": ahora(),
        "espejado": bool(espejado),
        "correcto": ("si" if correcto is True else
                     "no" if correcto is False else str(correcto)),
        "notas": (notas or "").strip(),
        "esquema": lectura.get("esquema", ""),
        "estructura": lectura.get("estructura", ""),
        "transcripcion": lectura.get("texto", ""),
    })
    if sena["estado"] == "propuesta":
        sena["estado"] = "anotada"
    guardar(datos)
    return sena


def listado():
    """Version compacta para la interfaz."""
    return [{"glosa": s["glosa"], "espanol": s.get("espanol", ""),
             "categoria": s.get("categoria", ""), "estado": s["estado"],
             "referencia": bool(s.get("referencia")),
             "videos": len(s["videos"]),
             "correctos": sum(1 for v in s["videos"] if v["correcto"] == "si")}
            for s in cargar()["senas"]]


def importar_vocabulario(items):
    """Alta masiva e idempotente: items = [{glosa, categoria, referencia}]."""
    datos = cargar()
    indice = {s["glosa"]: s for s in datos["senas"]}
    nuevos = repetidos = 0
    for item in items:
        glosa = normalizar(item.get("glosa"))
        if not glosa:
            continue
        sena = indice.get(glosa)
        if sena is None:
            sena = {"glosa": glosa, "espanol": (item.get("espanol") or "").strip(),
                    "categoria": (item.get("categoria") or "").strip(),
                    "notas": "", "estado": "propuesta",
                    "origen": "diccionario_imagenes", "creada": ahora(),
                    "referencia": item.get("referencia") or "", "videos": []}
            datos["senas"].append(sena)
            indice[glosa] = sena
            nuevos += 1
            continue
        repetidos += 1
        if not sena.get("referencia") and item.get("referencia"):
            sena["referencia"] = item["referencia"]
        if not sena.get("categoria") and item.get("categoria"):
            sena["categoria"] = item["categoria"]
    guardar(datos)
    return nuevos, repetidos


def ruta_referencia(glosa):
    """Foto de referencia de una sena; nunca sale de la carpeta del diccionario."""
    sena = next((s for s in cargar()["senas"] if s["glosa"] == normalizar(glosa)),
                None)
    if not sena or not sena.get("referencia"):
        return None
    raiz = os.path.normcase(os.path.abspath(RAIZ_IMAGENES))
    destino = os.path.normcase(os.path.abspath(
        os.path.join(RAIZ_IMAGENES, sena["referencia"])))
    if os.path.dirname(destino) != raiz and not destino.startswith(raiz + os.sep):
        return None
    return destino if os.path.isfile(destino) else None
