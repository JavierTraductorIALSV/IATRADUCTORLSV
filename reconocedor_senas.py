# -*- coding: utf-8 -*-
"""Reconoce una sena comparando la trayectoria de las manos con las que ya
estan anotadas en el corpus.

La lectura fonologica describe *como* se articula una sena; esto en cambio
decide *cual* sena es, que es lo que necesita el traductor.  Cada video
anotado deja una plantilla y una sena en vivo se compara con todas (DTW).

Uso:
    python reconocedor_senas.py --reconstruir
    python reconocedor_senas.py --probar "C:\\ruta\\video.mp4"
"""

import argparse
import json
import os
import sys

import numpy as np

import motor_fonologico as motor

AQUI = os.path.dirname(os.path.abspath(__file__))
RUTA = os.path.join(AQUI, "datos", "plantillas.json")
RUTA_CORPUS = os.path.join(AQUI, "datos", "corpus", "corpus.json")

MANO = 45          # 21 puntos x 2 + desplazamiento de muneca x 2 + presencia
COL_DETECTADA = MANO * 2
CUADROS_MAX = 48   # el DTW se hace sobre una secuencia remuestreada
UMBRAL = 0.09      # distancia maxima para dar una sena por reconocida
MARGEN = 1.50      # la mejor debe ser al menos 50 % mejor que la segunda
PENAL_ESPERA = 0.30
# una camara inclinada gira toda la escena; con copias giradas de la plantilla
# el DTW encuentra la misma sena sin que el usuario tenga que enderezar el
# telefono.  +-20 grados cubre hasta +-30 de inclinacion real.
GIROS_PLANTILLA = (-20, 0, 20)

_CACHE = {"mtime": None, "plantillas": []}


def _rellenar(puntos, visto):
    """Interpola los cuadros en que MediaPipe perdio la mano.

    Una mano que se apoya en el cuerpo se pierde unos cuadros y vuelve en el
    mismo sitio; sin rellenar, ese hueco partiria la sena en dos.
    """
    n = len(puntos)
    if not visto.any():
        return puntos
    indice = np.flatnonzero(visto)
    relleno = puntos.copy()
    origen = puntos.reshape(n, -1)
    destino = relleno.reshape(n, -1)
    for c in range(origen.shape[1]):
        destino[:, c] = np.interp(np.arange(n), indice, origen[indice, c])
    return relleno


def fila_de_manos(manos, inicio, detectada, presentes=None):
    """manos: {"Left": puntos(21,3), "Right": puntos(21,3)} en pixeles.

    Deja cada mano relativa a su muneca y al tamano de la palma (invariante a
    la distancia y al encuadre), mas el desplazamiento de la muneca desde el
    primer cuadro de la secuencia (para que cuente el movimiento).

    ``presentes`` dice que manos se vieron de verdad en este cuadro: las que
    no, solo llevan puntos interpolados para que la forma no salte, pero su
    bandera queda en cero y el comparador no las cuenta.
    """
    fila = np.zeros(MANO * 2 + 1, dtype=np.float32)
    for lado, pts in manos.items():
        pts = np.asarray(pts, dtype=float)[:, :2]
        if pts.shape[0] < 21:
            continue
        presente = True if presentes is None else bool(presentes.get(lado))
        palma = float(np.linalg.norm(pts[0] - pts[9])) or 1e-6
        base = pts[0].copy()
        k = 0 if lado in ("Left", "A") else MANO
        fila[k:k + 42] = ((pts - base) / palma).reshape(-1)
        if lado not in inicio and presente:
            inicio[lado] = base
        if lado in inicio:
            fila[k + 42:k + 44] = (base - inicio[lado]) / palma
        fila[k + 44] = 1.0 if presente else 0.0
    fila[COL_DETECTADA] = 1.0 if detectada else 0.0
    return fila


def emparejar(manos, previas):
    """Da a cada mano el costal de la mano mas cercana del cuadro anterior.

    MediaPipe cambia la etiqueta Left/Right cuando la palma gira; si se sigue
    la etiqueta, la misma mano salta de costal y aparece una mano fantasma.
    El nombre del costal no significa nada: solo mantiene la continuidad.
    """
    libres = ["A", "B"]
    resultado = {}
    usadas = set()
    pares = sorted((float(np.linalg.norm(pts[0] - previas[costal][0])), mano, costal)
                   for mano, pts in manos.items()
                   for costal in previas)
    for _, mano, costal in pares:
        if mano in usadas or costal in resultado:
            continue
        resultado[costal] = manos[mano]
        usadas.add(mano)
    for mano, pts in manos.items():
        if mano in usadas:
            continue
        costal = next((c for c in libres if c not in resultado), None)
        if costal is None:
            break
        resultado[costal] = pts
    return resultado


def _cerca(visto, margen=2):
    """Marca como presente los cuadros pegados a una deteccion: el detector
    parpadea un cuadro y eso no debe contar como que la mano desaparecio."""
    salida = visto.copy()
    for paso in range(1, margen + 1):
        salida[paso:] |= visto[:-paso]
        salida[:-paso] |= visto[paso:]
    return salida


def secuencia(registros):
    """Vector por cuadro a partir de los registros del motor (o de la camara)."""
    n = len(registros)
    puntos = {costal: np.zeros((n, 21, 2), dtype=float)
              for costal in ("A", "B")}
    visto = {costal: np.zeros(n, dtype=bool) for costal in ("A", "B")}
    previas = {}
    for i, reg in enumerate(registros):
        manos = {m["mano"]: np.asarray(m["puntos"], dtype=float)[:, :2]
                 for m in reg["manos"]
                 if np.asarray(m["puntos"]).shape[0] >= 21}
        if manos and not set(manos) <= {"A", "B"}:
            manos = emparejar(manos, previas)
        if manos:
            previas = manos
        for costal, pts in manos.items():
            puntos[costal][i] = pts
            visto[costal][i] = True
    presentes = {costal: _cerca(visto[costal]) for costal in visto}
    relleno = {costal: _rellenar(puntos[costal], visto[costal])
               for costal in puntos if visto[costal].any()}
    inicio = {}
    filas = np.zeros((n, MANO * 2 + 1), dtype=np.float32)
    for i in range(n):
        manos = {costal: relleno[costal][i] for costal in relleno}
        filas[i] = fila_de_manos(manos, inicio,
                                 bool(visto["A"][i] or visto["B"][i]),
                                 {costal: presentes[costal][i]
                                  for costal in presentes})
    return filas


def _recortar(filas):
    detectadas = np.flatnonzero(filas[:, COL_DETECTADA] > 0)
    if not len(detectadas):
        return filas[:0]
    return filas[detectadas[0]:detectadas[-1] + 1]


def _sin_huecos(filas):
    """Quita los cuadros sin mano: el DTW compara solo lo que se vio."""
    return filas[filas[:, COL_DETECTADA] > 0]


def _remuestrear(filas):
    if len(filas) <= CUADROS_MAX:
        return filas
    indice = np.linspace(0, len(filas) - 1, CUADROS_MAX).round().astype(int)
    return filas[indice]


def _costos(q, p):
    n, m = len(q), len(p)
    d = np.zeros((n, m), dtype=np.float32)
    cuenta = np.zeros((n, m), dtype=np.float32)
    for k in (0, MANO):
        qa = q[:, k + 44:k + 45]
        pa = p[:, k + 44:k + 45].T
        ambos = qa * pa
        uno = qa + pa - 2 * ambos
        dif = ((q[:, None, k:k + 44] - p[None, :, k:k + 44]) ** 2).sum(axis=2)
        d += dif * ambos + PENAL_ESPERA * MANO * uno
        cuenta += MANO * (ambos + uno)
    return d / np.maximum(cuenta, 1e-6)


def _dtw(q, p):
    costos = _costos(q, p)
    n, m = costos.shape
    acumulado = np.full(m + 1, np.inf, dtype=np.float64)
    acumulado[0] = 0.0
    for i in range(1, n + 1):
        previo = acumulado.copy()
        acumulado[0] = np.inf
        for j in range(1, m + 1):
            acumulado[j] = costos[i - 1, j - 1] + min(previo[j], acumulado[j - 1],
                                                      previo[j - 1])
    return float(acumulado[m]) / (n + m)


def _leer_crudo():
    if not os.path.isfile(RUTA):
        return {"version": 1, "plantillas": []}
    with open(RUTA, encoding="utf-8") as archivo:
        return json.load(archivo)


def _guardar_crudo(datos):
    os.makedirs(os.path.dirname(RUTA), exist_ok=True)
    temporal = RUTA + ".tmp"
    with open(temporal, "w", encoding="utf-8") as archivo:
        json.dump(datos, archivo, ensure_ascii=False)
    os.replace(temporal, RUTA)


def cargar():
    if not os.path.isfile(RUTA):
        return []
    mtime = os.path.getmtime(RUTA)
    if _CACHE["mtime"] == mtime:
        return _CACHE["plantillas"]
    plantillas = []
    for t in _leer_crudo().get("plantillas", []):
        filas = np.array(t.get("filas") or [], dtype=np.float32)
        if filas.ndim != 2 or filas.shape[1] != MANO * 2 + 1 or len(filas) < 4:
            continue
        filas = _sin_huecos(_recortar(filas))
        for grados in GIROS_PLANTILLA:
            plantillas.append({"id": t.get("id", ""), "glosa": t["glosa"],
                               "espanol": t.get("espanol", ""),
                               "filas": _girar(filas, grados)})
    _CACHE.update(mtime=mtime, plantillas=plantillas)
    return plantillas


def _tramo(registros):
    """Recorta el video al tramo de la sena: desde el primer movimiento hasta
    un poco despues del ultimo.  La plantilla debe empezar donde empieza la
    sena en vivo, no donde la mano entra al cuadro."""
    tiempos = [reg.get("t", float(i)) for i, reg in enumerate(registros)]
    primero = ultimo = None
    for i in range(1, len(registros)):
        dt = tiempos[i] - tiempos[i - 1]
        if dt <= 0:
            continue
        rapidez = 0.0
        for previo in registros[i - 1]["manos"]:
            for actual in registros[i]["manos"]:
                if previo["mano"] != actual["mano"]:
                    continue
                rapidez = max(rapidez,
                              float(np.linalg.norm(actual["wrist"] - previo["wrist"]))
                              / max(previo["palma"], 1e-6) / dt)
        if rapidez > 0.9:
            if primero is None:
                primero = i
            ultimo = i
    if primero is None:
        return registros
    desde = tiempos[primero] - 0.30
    hasta = tiempos[ultimo] + 0.45
    return [reg for i, reg in enumerate(registros)
            if desde <= tiempos[i] <= hasta]


def guardar(ident, glosa, espanol, registros):
    """Deja las plantillas de un video anotado; si ya existian, las reemplaza.

    El video se corta con el mismo criterio que la camara en vivo, asi una
    grabacion con dos repeticiones deja dos plantillas y cada una se puede
    reconocer cuando se signa una sola vez.
    """
    import traductor_vivo                       # evita el import circular

    tramos = traductor_vivo.partir_en_senas(registros)
    plantillas = []
    for tramo in tramos:
        cuadros = [{"manos": [{"mano": lado, "puntos": puntos}
                              for lado, puntos in m.items()]}
                   for _, m in tramo]
        filas = _sin_huecos(_recortar(secuencia(cuadros)))
        if len(filas) >= 8:
            plantillas.append(_remuestrear(filas))
    if not plantillas:
        filas = _sin_huecos(_recortar(secuencia(_tramo(registros))))
        if len(filas) < 8:
            raise ValueError("el video no tiene manos suficientes para una plantilla")
        plantillas.append(_remuestrear(filas))
    datos = _leer_crudo()
    datos.setdefault("version", 1)
    previas = ident + "#"
    datos["plantillas"] = [t for t in datos.get("plantillas", [])
                           if t.get("id") != ident
                           and not str(t.get("id", "")).startswith(previas)]
    for j, filas in enumerate(plantillas):
        datos["plantillas"].append({
            "id": ident if len(plantillas) == 1 else "%s#%d" % (ident, j + 1),
            "glosa": glosa, "espanol": espanol or "",
            "filas": np.round(filas, 4).tolist()})
    _guardar_crudo(datos)
    _CACHE["mtime"] = None
    return sum(len(filas) for filas in plantillas)


def borrar_plantillas(ids):
    """Quita las plantillas de esos videos anotados, con sus tramos id#n."""
    datos = _leer_crudo()
    plantillas = datos.get("plantillas", [])
    fuera = set()
    for ident in ids:
        ident = str(ident or "")
        if not ident:
            continue
        fuera.add(ident)
        fuera.update(t.get("id", "") for t in plantillas
                     if str(t.get("id", "")).startswith(ident + "#"))
    quedan = [t for t in plantillas if t.get("id", "") not in fuera]
    if len(quedan) == len(plantillas):
        return 0
    datos["plantillas"] = quedan
    _guardar_crudo(datos)
    _CACHE["mtime"] = None
    return len(plantillas) - len(quedan)


def renombrar_glosa(vieja, nueva, espanol=None):
    """Sigue a la palabra cuando se edita su glosa en el corpus."""
    datos = _leer_crudo()
    cambiadas = 0
    for t in datos.get("plantillas", []):
        if t.get("glosa") != vieja:
            continue
        t["glosa"] = nueva
        if espanol is not None:
            t["espanol"] = espanol
        cambiadas += 1
    if cambiadas:
        _guardar_crudo(datos)
        _CACHE["mtime"] = None
    return cambiadas


def _girar(filas, grados):
    """Gira la sena en el plano de la imagen, como una camara inclinada.

    Cada mano va referida a su muneca y el desplazamiento al primer cuadro,
    asi que girar esos dos bloques equivale a girar la escena entera.
    """
    if not grados:
        return filas
    angulo = np.deg2rad(grados)
    giro = np.array([[np.cos(angulo), -np.sin(angulo)],
                     [np.sin(angulo), np.cos(angulo)]], dtype=np.float32)
    otra = filas.copy()
    for k in (0, MANO):
        forma = otra[:, k:k + 42].reshape(len(otra), 21, 2)
        otra[:, k:k + 42] = (forma @ giro.T).reshape(len(otra), 42)
        otra[:, k + 42:k + 44] = otra[:, k + 42:k + 44] @ giro.T
    return otra


def _intercambiar(filas):
    otra = filas.copy()
    otra[:, :MANO] = filas[:, MANO:MANO * 2]
    otra[:, MANO:MANO * 2] = filas[:, :MANO]
    return otra


def _espejar(filas):
    """Refleja la sena como la entrega una camara frontal espejada.

    El telefono puede espejar el cuadro (o la persona signa con la otra
    mano): la misma sena llega con las x invertidas.  Se compara tambien
    contra esa version para no depender de como llego la imagen.
    """
    otra = filas.copy()
    for k in (0, MANO):
        otra[:, k:k + 42:2] *= -1      # x de cada punto de la mano
        otra[:, k + 42] *= -1          # x del desplazamiento de la muneca
    return otra


def reconocer(filas):
    """Devuelve la sena mas parecida o None si ninguna se le acerca."""
    plantillas = cargar()
    filas = _remuestrear(_sin_huecos(_recortar(filas)))
    if not plantillas or len(filas) < 4:
        return None
    espejo = _espejar(filas)
    versiones = (filas, _intercambiar(filas), espejo, _intercambiar(espejo))
    por_glosa = {}
    for plantilla in plantillas:
        plantilla_filas = _remuestrear(plantilla["filas"])
        distancia = min(_dtw(version, plantilla_filas) for version in versiones)
        actual = por_glosa.get(plantilla["glosa"])
        if actual is None or distancia < actual[0]:
            por_glosa[plantilla["glosa"]] = (distancia, plantilla)
    orden = sorted(por_glosa.values(), key=lambda t: t[0])
    distancia, mejor = orden[0]
    if distancia > UMBRAL:
        return None
    if len(orden) > 1 and distancia * MARGEN > orden[1][0]:
        return None
    return {"glosa": mejor["glosa"], "espanol": mejor["espanol"],
            "confianza": round(max(0.0, 1.0 - distancia / UMBRAL), 2)}


def reconstruir(forzar=False):
    with open(RUTA_CORPUS, encoding="utf-8") as archivo:
        corpus = json.load(archivo)
    hechas = {t.get("id") for t in _leer_crudo().get("plantillas", [])}
    total = 0
    for sena in corpus.get("senas", []):
        for video in sena.get("videos", []):
            if video.get("correcto") == "no":
                continue
            ruta = video.get("archivo", "")
            if not ruta or not os.path.isfile(os.path.join(AQUI, ruta)):
                continue
            if video["id"] in hechas and not forzar:
                continue
            try:
                registros, _fps = motor.leer_cuadros(
                    os.path.join(AQUI, ruta), 1, 0, True, True, 0.5, False)
                if not registros:
                    raise ValueError("sin cuadros")
                guardar(video["id"], sena["glosa"], sena.get("espanol", ""),
                        registros)
                total += 1
                print("  plantilla %-18s %s" % (sena["glosa"], video["id"]))
            except Exception as error:
                print("  no se pudo con %s: %r" % (video["id"], error))
    print("%d plantilla(s) guardadas en %s" % (total, RUTA))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(
        description="Plantillas de senas y comparacion por trayectoria (DTW).")
    p.add_argument("--reconstruir", action="store_true",
                   help="crea las plantillas que falten a partir del corpus")
    p.add_argument("--forzar", action="store_true",
                   help="rehace todas las plantillas")
    p.add_argument("--probar", metavar="VIDEO",
                   help="reconoce un video contra las plantillas")
    a = p.parse_args()
    if a.reconstruir:
        reconstruir(a.forzar)
    if a.probar:
        registros, _fps = motor.leer_cuadros(a.probar, 1, 0, True, True, 0.5,
                                             False)
        filas = secuencia(_tramo(registros))
        resultado = reconocer(filas)
        print("reconocido: %s" % (resultado or "ninguna sena conocida"))
    if not a.reconstruir and not a.probar:
        p.print_help()


if __name__ == "__main__":
    main()