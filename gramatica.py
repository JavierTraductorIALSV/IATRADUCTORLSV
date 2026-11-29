# -*- coding: utf-8 -*-
"""Arma la oracion en espanol a partir de las glosas reconocidas.

La LSV no copia el orden del espanol: el tiempo va primero, la negacion
suele cerrar la frase y el objeto puede ir antes del verbo.  Estas reglas
reordenan solo lo que el corpus sabe clasificar (la categoria de cada
sena) y conjugan los verbos de accion regulares; no inventan palabras.
"""

import json
import os
import re

AQUI = os.path.dirname(os.path.abspath(__file__))
RUTA_INDICE = os.path.join(AQUI, "datos", "corpus", "corpus.json")

VARIANTE = re.compile(r"\s*(\(\d+\)|\d+)\s*$")
SEPARADOR_ES = re.compile(r"[,;]")

NEGACIONES = {"NO", "NUNCA", "NADIE", "NADA", "TAMPOCO", "NINGUNO", "NINGUNA"}

INTERROGATIVAS = {"COMO", "CÓMO", "QUE", "QUÉ", "DONDE", "DÓNDE",
                  "CUANDO", "CUÁNDO", "QUIEN", "QUIÉN", "CUANTO", "CUÁNTO",
                  "POR QUE", "POR QUÉ", "CUAL", "CUÁL"}

CATEGORIAS = {
    "VERBOS ACCIÓN": "verbo",
    "DIRECCIONALIDAD": "fijo",
    "ADJETIVOS": "adjetivo",
    "PRONOMBRE": "pronombre",
    "LINEA DE TIEMPO": "tiempo",
    "TIEMPOS": "tiempo",
    "MESES": "tiempo",
    "DIAS DE LA SEMANA": "tiempo",
    "CANTIDAD": "cantidad",
    "NORMAS DE CORTESIA": "expresion",
}

PRONOMBRES = {"YO": "1s", "TU": "2s", "TÚ": "2s", "ÉL_ELLA": "3s",
              "ÉL": "3s", "ELLA": "3s", "USTED": "3s", "NOSOTROS": "1p",
              "USTEDES": "3p", "ELLOS": "3p", "ELLAS": "3p"}

PASADO = {"AYER", "ANTEAYER", "PASADO", "ANTES", "HACE"}
FUTURO = {"MAÑANA", "FUTURO", "DESPUES", "DESPUÉS", "LUEGO"}

TERMINACIONES = {
    "presente": {
        "ar": {"1s": "o", "2s": "as", "3s": "a", "1p": "amos", "3p": "an"},
        "er": {"1s": "o", "2s": "es", "3s": "e", "1p": "emos", "3p": "en"},
        "ir": {"1s": "o", "2s": "es", "3s": "e", "1p": "imos", "3p": "en"},
    },
    "pasado": {
        "ar": {"1s": "é", "2s": "aste", "3s": "ó", "1p": "amos", "3p": "aron"},
        "er": {"1s": "í", "2s": "iste", "3s": "ió", "1p": "imos", "3p": "ieron"},
        "ir": {"1s": "í", "2s": "iste", "3s": "ió", "1p": "imos", "3p": "ieron"},
    },
}

IRREGULARES = {
    "SER": {"1s": "soy", "2s": "eres", "3s": "es", "1p": "somos", "3p": "son"},
    "ESTAR": {"1s": "estoy", "2s": "estás", "3s": "está", "1p": "estamos",
              "3p": "están"},
    "IR": {"1s": "voy", "2s": "vas", "3s": "va", "1p": "vamos", "3p": "van"},
    "HACER": {"1s": "hago", "2s": "haces", "3s": "hace", "1p": "hacemos",
              "3p": "hacen"},
    "TENER": {"1s": "tengo", "2s": "tienes", "3s": "tiene", "1p": "tenemos",
              "3p": "tienen"},
    "PODER": {"1s": "puedo", "2s": "puedes", "3s": "puede", "1p": "podemos",
              "3p": "pueden"},
    "QUERER": {"1s": "quiero", "2s": "quieres", "3s": "quiere", "1p": "queremos",
               "3p": "quieren"},
    "SABER": {"1s": "sé", "2s": "sabes", "3s": "sabe", "1p": "sabemos",
              "3p": "saben"},
}

_CACHE = {"mtime": None, "senas": {}}


def _senas():
    """Indice glosa -> sena, releido solo cuando cambia el corpus."""
    if not os.path.isfile(RUTA_INDICE):
        return {}
    mtime = os.path.getmtime(RUTA_INDICE)
    if _CACHE["mtime"] != mtime:
        with open(RUTA_INDICE, encoding="utf-8") as archivo:
            datos = json.load(archivo)
        _CACHE["senas"] = {s["glosa"]: s for s in datos.get("senas", [])}
        _CACHE["mtime"] = mtime
    return _CACHE["senas"]


def limpiar(glosa):
    return VARIANTE.sub("", (glosa or "").strip()).strip()


def palabra(sena, glosa):
    espanol = (sena.get("espanol") or "").strip()
    if espanol:
        primera = SEPARADOR_ES.split(espanol)[0].strip()
        if primera:
            return primera
    return limpiar(glosa)


def clase(sena, texto):
    if (sena.get("glosa") or "").upper() in NEGACIONES or \
            texto.upper() in NEGACIONES:
        return "negacion"
    categoria = (sena.get("categoria") or "").strip().upper()
    if categoria in CATEGORIAS:
        return CATEGORIAS[categoria]
    if categoria.startswith("NUMERO"):
        return "numero"
    if (sena.get("glosa") or "").upper() in IRREGULARES:
        return "verbo"
    return "sustantivo"


def _termina_en(glosa, terminacion):
    return glosa.upper().endswith(terminacion)


def conjugar(glosa, persona, tiempo):
    base = glosa.upper()
    if base in IRREGULARES and tiempo == "presente":
        return IRREGULARES[base][persona]
    if not (_termina_en(base, "AR") or _termina_en(base, "ER")
            or _termina_en(base, "IR")):
        return None
    terminacion = base[-2:].lower()
    if tiempo == "futuro":
        verbo_ir = IRREGULARES["IR"][persona]
        return "%s a %s" % (verbo_ir, base.lower())
    finales = TERMINACIONES[tiempo][terminacion]
    return base[:-2].lower() + finales[persona]


def _acomoda(resto):
    """Adjetivo antes del sustantivo (MALO AVION) pasa detras (AVION MALO)."""
    cambiado = True
    while cambiado:
        cambiado = False
        for i in range(len(resto) - 1):
            if resto[i]["clase"] == "adjetivo" and \
                    resto[i + 1]["clase"] == "sustantivo":
                resto[i], resto[i + 1] = resto[i + 1], resto[i]
                cambiado = True
    return resto


def armar(glosas, pregunta=False):
    """Devuelve la oracion en espanol, o None si hay menos de dos senas."""
    if len(glosas) < 2:
        return None
    indice = _senas()
    tokens = []
    for glosa in glosas:
        sena = indice.get(glosa, {"glosa": glosa, "espanol": "",
                                  "categoria": ""})
        texto = palabra(sena, glosa)
        tokens.append({"glosa": limpiar(glosa), "texto": texto,
                       "clase": clase(sena, texto), "sena": sena})

    grupos = {k: [] for k in ("tiempo", "negacion", "pronombre", "verbo",
                              "fijo", "interrogativa", "resto")}
    for token in tokens:
        if token["clase"] == "negacion":
            grupos["negacion"].append(token)
        elif token["glosa"].upper() in INTERROGATIVAS:
            grupos["interrogativa"].append(token)
            pregunta = True
        elif token["clase"] in grupos:
            grupos[token["clase"]].append(token)
        else:
            grupos["resto"].append(token)
    grupos["resto"] = _acomoda(grupos["resto"])

    persona = "3s"
    if grupos["pronombre"]:
        persona = PRONOMBRES.get(grupos["pronombre"][0]["glosa"].upper(), "3s")

    # "yo gusto avion" no existe en espanol: gustar lleva pronombre aparte
    cliticos = {"1s": "me", "2s": "te", "3s": "le", "1p": "nos", "3p": "les"}
    gustar = any(t["glosa"].upper() == "GUSTAR" for t in grupos["verbo"])
    if gustar:
        grupos["pronombre"] = []

    tiempos = {t["glosa"].upper() for t in grupos["tiempo"]}
    if tiempos & PASADO:
        tiempo = "pasado"
    elif tiempos & FUTURO:
        tiempo = "futuro"
    else:
        tiempo = "presente"

    orden = []
    orden += grupos["interrogativa"]
    orden += grupos["tiempo"]
    orden += grupos["pronombre"]
    orden += grupos["negacion"]
    for token in grupos["verbo"]:
        if token["glosa"].upper() == "GUSTAR":
            orden.append({"texto": cliticos[persona] + " gusta"})
            continue
        conjugado = conjugar(token["glosa"], persona, tiempo)
        orden.append({"texto": conjugado or token["texto"]})
    orden += grupos["fijo"]
    orden += grupos["resto"]

    palabras = [t["texto"].lower() for t in orden if t["texto"]]
    if not palabras:
        return None
    frase = " ".join(palabras)
    frase = frase[:1].upper() + frase[1:]
    return ("¿%s?" % frase) if pregunta else (frase + ".")
