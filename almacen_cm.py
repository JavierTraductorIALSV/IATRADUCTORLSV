# -*- coding: utf-8 -*-
"""Configuraciones manuales (CM) que el usuario numera a su manera.

El catalogo base de 114 CM no se toca: estas entradas se suman, y cuando su
etiqueta coincide con una del catalogo la entrada propia aparece primero en
los candidatos de la lectura.
"""

import json
import os
import tempfile

import motor_fonologico as motor

AQUI = os.path.dirname(os.path.abspath(__file__))
RUTA = os.path.join(AQUI, "datos", "cm_usuario.json")


def cargar():
    if not os.path.isfile(RUTA):
        return {"version": 1, "configuraciones": []}
    with open(RUTA, encoding="utf-8") as archivo:
        datos = json.load(archivo)
    datos.setdefault("version", 1)
    datos.setdefault("configuraciones", [])
    return datos


def guardar(datos):
    carpeta = os.path.dirname(RUTA)
    os.makedirs(carpeta, exist_ok=True)
    descriptor, temporal = tempfile.mkstemp(dir=carpeta, suffix=".tmp")
    with os.fdopen(descriptor, "w", encoding="utf-8") as archivo:
        json.dump(datos, archivo, ensure_ascii=False, indent=1)
    os.replace(temporal, RUTA)


def listar():
    return sorted(cargar()["configuraciones"],
                  key=lambda cm: int(cm.get("n") or 0))


def registrar(n, etiqueta, glosa=""):
    """Agrega o corrige una CM con el numero que indique el usuario."""
    try:
        numero = int(str(n).strip())
    except (TypeError, ValueError):
        raise ValueError("el numero de la CM debe ser un entero")
    if numero < 1:
        raise ValueError("el numero de la CM debe ser mayor que cero")
    if not str(etiqueta).strip():
        raise ValueError("falta la etiqueta de la CM, por ejemplo 4+/a+")
    try:
        rasgos = motor.parsear_etiqueta(str(etiqueta))
        canonica = motor.pintar_etiqueta(rasgos)
    except (ValueError, IndexError, KeyError):
        raise ValueError("no se entiende la etiqueta %r" % etiqueta)
    datos = cargar()
    entrada = {"n": numero, "etiqueta": canonica,
               "glosa": str(glosa or "").strip().upper()}
    previas = [cm for cm in datos["configuraciones"]
               if int(cm.get("n") or 0) != numero]
    nuevo = len(previas) == len(datos["configuraciones"])
    datos["configuraciones"] = previas + [entrada]
    guardar(datos)
    return entrada, nuevo


def borrar(n):
    try:
        numero = int(str(n).strip())
    except (TypeError, ValueError):
        raise ValueError("numero invalido")
    datos = cargar()
    antes = len(datos["configuraciones"])
    datos["configuraciones"] = [cm for cm in datos["configuraciones"]
                                if int(cm.get("n") or 0) != numero]
    if len(datos["configuraciones"]) == antes:
        return False
    guardar(datos)
    return True