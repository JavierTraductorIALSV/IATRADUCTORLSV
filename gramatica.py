# -*- coding: utf-8 -*-
"""Arma la oracion en espanol a partir de las glosas reconocidas.

La LSV no copia el orden del espanol: el tiempo va primero, la negacion
suele cerrar la frase y el objeto puede ir antes del verbo.  Estas reglas
reordenan solo lo que el corpus sabe clasificar (la categoria de cada
sena) y conjugan los verbos de accion regulares; no inventan palabras.
La pareja sustantivo + adjetivo se vuelve oracion de estado con el
articulo y la copula que le corresponden: AVION SUCIO -> el avion esta
sucio.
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

# el genero no viene en el corpus: se deduce de la terminacion, y estas
# palabras de uso frecuente van a mano porque engañan a la regla
MASCULINOS = {"AVION": "el", "AVIÓN": "el", "DIA": "el", "DÍA": "el",
              "MES": "el", "AÑO": "el"}
FEMENINOS = {"NOCHE": "la", "TARDE": "la", "CLASE": "la", "CALLE": "la",
             "NUBE": "la", "MANO": "la"}
PLURALES = {"DIAS": ("los", "días"), "DÍAS": ("los", "días"),
            "AVIONES": ("los", "aviones")}
TERMINACIONES_FEMENINAS = ("a", "ción", "sión", "dad", "tad", "tud", "umbre")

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


def _articulo(texto):
    """Articulo definido que le corresponde al sustantivo observado."""
    limpio = (texto or "").strip()
    clave = limpio.upper()
    if clave in MASCULINOS:
        return MASCULINOS[clave], limpio
    if clave in FEMENINOS:
        return FEMENINOS[clave], limpio
    if clave in PLURALES:
        articulo, palabra_llana = PLURALES[clave]
        return articulo, palabra_llana
    if clave.endswith("S") and len(clave) > 3:
        return ("las" if clave[:-1].lower().endswith("a") else "los"), limpio
    if clave.lower().endswith(TERMINACIONES_FEMENINAS):
        return "la", limpio
    return "el", limpio


def _concordar(adjetivo, plural):
    if not plural or adjetivo.lower().endswith("s"):
        return adjetivo
    if adjetivo.lower()[-1] in "aeiouáéíóú":
        return adjetivo + "s"
    return adjetivo


def _con_predicado(resto, tiempo="presente", negacion=False):
    """Sustantivo seguido de adjetivo se vuelve oracion de estado:
    AVION SUCIO -> el avion esta sucio."""
    copulas = {"presente": ("está", "están"),
               "pasado": ("estuvo", "estuvieron"),
               "futuro": ("estará", "estarán")}[tiempo]
    salida = []
    i = 0
    while i < len(resto):
        token = resto[i]
        siguiente = resto[i + 1] if i + 1 < len(resto) else None
        if (token["clase"] == "sustantivo" and siguiente is not None and
                siguiente["clase"] == "adjetivo"):
            articulo, sustantivo = _articulo(token["texto"])
            plural = articulo in ("los", "las")
            salida.append({"texto": articulo + " " + sustantivo})
            copula = copulas[1 if plural else 0]
            salida.append({"texto": ("no " + copula) if negacion else copula})
            salida.append({"texto": _concordar(siguiente["texto"], plural)})
            i += 2
            continue
        salida.append(token)
        i += 1
    return salida


def _hay_predicado(resto):
    return any(a["clase"] == "sustantivo" and b["clase"] == "adjetivo"
               for a, b in zip(resto, resto[1:]))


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
    # sin verbo explicito, "AVION SUCIO" es una oracion de estado y la
    # negacion va dentro del predicado: el avion NO esta sucio
    predicado = not grupos["verbo"] and _hay_predicado(grupos["resto"])
    if not predicado:
        orden += grupos["negacion"]
    for token in grupos["verbo"]:
        if token["glosa"].upper() == "GUSTAR":
            orden.append({"texto": cliticos[persona] + " gusta"})
            continue
        conjugado = conjugar(token["glosa"], persona, tiempo)
        orden.append({"texto": conjugado or token["texto"]})
    orden += grupos["fijo"]
    if predicado:
        orden += _con_predicado(grupos["resto"], tiempo,
                                negacion=bool(grupos["negacion"]))
    else:
        orden += grupos["resto"]

    palabras = [t["texto"].lower() for t in orden if t["texto"]]
    if not palabras:
        return None
    frase = " ".join(palabras)
    frase = frase[:1].upper() + frase[1:]
    return ("¿%s?" % frase) if pregunta else (frase + ".")
