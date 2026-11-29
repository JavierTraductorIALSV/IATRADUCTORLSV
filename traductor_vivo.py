# -*- coding: utf-8 -*-
"""Traductor en vivo: mantiene la camara encendida, separa cada sena por el
movimiento de las manos y la traduce con las plantillas del corpus.

No se guarda ningun cuadro: la imagen solo se usa para ubicar las manos y
decidir que sena se articulo.
"""

import threading

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

import emociones
import gramatica
import motor_fonologico as motor
import reconocedor_senas as reconocedor

UMBRAL_MOVIMIENTO = 0.30  # palmas recorridas en la ventana para llamarlo movimiento
VENTANA_MOV = 0.45        # segundos de la ventana
PAUSA_FIN = 0.70          # quietud con la mano a la vista
DURACION_MIN = 0.40       # una seña no dura menos que esto
DURACION_MAX = 6.0        # BUENOS DIAS sola ya dura 4.3 s de movimiento
PRECARGA = 0.30           # cuadros que se guardan antes del primer movimiento
SIN_MANOS_FIN = 0.60      # se baja la mano y sale el subtitulo; las senas
                          # compuestas ya van partidas en dos plantillas
PAUSA_FRASE = 8.0         # con la mano abajo: separa una oracion de la otra
MAX_GLOSAS = 12           # senas que se guardan para armar la oracion


def _palma(puntos):
    return float(np.linalg.norm(puntos[0] - puntos[9])) or 1e-6


_ESTATICO = None
_ESTATICO_LOCK = threading.Lock()


def manos_estaticas(rgb):
    """Manos de un cuadro suelto, para mostrar los puntos al anotar.

    Va aparte del traductor porque este consume cuadros en modo video con
    su propia marca de tiempo; mezclar ambos desordenaria el seguimiento.
    """
    global _ESTATICO
    with _ESTATICO_LOCK:
        if _ESTATICO is None:
            _ESTATICO = mp_vision.HandLandmarker.create_from_options(
                mp_vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(
                        model_asset_path=motor.MODELO_MANOS),
                    running_mode=mp_vision.RunningMode.IMAGE, num_hands=2,
                    min_hand_detection_confidence=0.5,
                    min_tracking_confidence=0.5))
        imagen = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=np.ascontiguousarray(rgb))
        resultado = _ESTATICO.detect(imagen)
    return [[[round(float(p.x), 4), round(float(p.y), 4)] for p in lm]
            for lm in resultado.hand_landmarks]


class Segmentador:
    """Corta la corriente de manos en senas.

    Lo usan la camara en vivo y la anotacion: asi una plantilla abarca
    exactamente el mismo tramo que se vera al signar.
    """

    def __init__(self):
        self.historial = []
        self.segmento = None
        self.ultimo_mov = 0.0
        self.ultima_mano = None

    def _movimiento(self, manos, t):
        """Desplazamiento de la muneca en la ventana: un temblor no cuenta
        como movimiento, una fase lenta de la sena si."""
        referencia = None
        for momento, vistas in self.historial:
            if momento <= t - VENTANA_MOV:
                referencia = (momento, vistas)
            else:
                break
        if referencia is None:
            referencia = self.historial[0] if self.historial else (t, {})
        t0, antes = referencia
        if t - t0 < 0.2:
            return False
        desplazamientos = [float(np.linalg.norm(manos[lado][0] - antes[lado][0]))
                           / _palma(antes[lado])
                           for lado in manos if lado in antes]
        if not desplazamientos:
            return False
        escala = (t - t0) / VENTANA_MOV
        return max(desplazamientos) > UMBRAL_MOVIMIENTO * escala

    def agregar(self, t, manos):
        """Suma un cuadro y devuelve la sena cerrada, o None."""
        self.historial.append((t, manos))
        self.historial = [f for f in self.historial if f[0] >= t - 0.9]
        moviendo = bool(manos) and self._movimiento(manos, t)

        if manos:
            self.ultima_mano = t

        cerrada = None
        if self.segmento is None:
            if moviendo:
                self.segmento = [f for f in self.historial
                                 if f[0] >= t - PRECARGA]
                self.ultimo_mov = t
        else:
            self.segmento.append((t, manos))
            if moviendo:
                self.ultimo_mov = t
            cerrar = False
            if manos:
                cerrar = t - self.ultimo_mov >= PAUSA_FIN
            elif self.ultima_mano is not None:
                # una mano que se apoya o pasa detras del cuerpo desaparece
                # unos cuadros; la espera corta no debe partir la sena
                cerrar = t - self.ultima_mano >= SIN_MANOS_FIN
            if (cerrar
                    or t - self.segmento[0][0] > DURACION_MAX + 1.0):
                cerrada = self.segmento
                self.segmento = None
        return cerrada

    def estado(self, t, manos):
        sin_manos = (not manos and (self.ultima_mano is None
                                    or t - self.ultima_mano > 0.3))
        if sin_manos:
            return "sin_manos"
        if self.segmento is not None:
            return "leyendo"
        return "mirando"


def _valida(cuadros):
    if len(cuadros) < 4:
        return False
    duracion = cuadros[-1][0] - cuadros[0][0]
    con_mano = sum(1 for _, m in cuadros if m)
    return duracion >= DURACION_MIN and con_mano >= 0.35 * len(cuadros)


def partir_en_senas(registros, fps=15.0):
    """Parte un video anotado con el mismo criterio de la camara en vivo."""
    cortador = Segmentador()
    senas = []
    ultimo_t = 0.0
    for reg in registros:
        manos = {m["mano"]: np.asarray(m["puntos"], dtype=float)[:, :2]
                 for m in reg["manos"]}
        ultimo_t = reg["t"]
        cerrada = cortador.agregar(ultimo_t, manos)
        if cerrada and _valida(cerrada):
            senas.append(cerrada)
    # el video termina de golpe: se le da la misma espera que a la camara
    for paso in range(1, int(SIN_MANOS_FIN * fps) + 5):
        cerrada = cortador.agregar(ultimo_t + paso / fps, {})
        if cerrada and _valida(cerrada):
            senas.append(cerrada)
    return senas


class TraductorVivo:
    def __init__(self):
        self.detector = None
        self.reiniciar()

    def reiniciar(self):
        self.cerrar()
        self.detector = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=motor.MODELO_MANOS),
                running_mode=mp_vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=0.5,
                min_tracking_confidence=0.5))
        self.ultimo_ms = -1
        self.ultimas = {}
        self.cortador = Segmentador()
        self.ultima_glosa = None
        self.glosas = []
        self.ultima_sena_t = 0.0
        self.cara = emociones.LectorEmociones()
        self.emocion = {"emocion": "sin_cara", "pregunta": False,
                        "fuerza": 0.0}
        self.contador = 0

    def cerrar(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None
        if getattr(self, "cara", None) is not None:
            self.cara.cerrar()
            self.cara = None

    def _detectar(self, rgb, t, ancho, alto):
        ms = int(round(t * 1000))
        if ms <= self.ultimo_ms:
            ms = self.ultimo_ms + 1
        self.ultimo_ms = ms
        imagen = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=np.ascontiguousarray(rgb))
        resultado = self.detector.detect_for_video(imagen, ms)
        manos = {}
        for k, lm in enumerate(resultado.hand_landmarks):
            lado = "Right"
            if resultado.handedness and resultado.handedness[k]:
                lado = resultado.handedness[k][0].category_name
            puntos = np.array([[p.x * ancho, p.y * alto] for p in lm])
            if lado in manos and _palma(manos[lado]) > _palma(puntos):
                continue
            manos[lado] = puntos
        if manos:
            manos = reconocedor.emparejar(manos, self.ultimas)
            self.ultimas = manos
        return manos

    def cuadro(self, rgb, t, ancho, alto):
        self.contador += 1
        if self.contador % 2:      # la cara se lee un cuadro de cada dos
            lectura = self.cara.analizar(rgb, t)
            self.emocion = lectura
        manos = self._detectar(rgb, t, ancho, alto)
        cuadros = self.cortador.agregar(t, manos)
        estado = self.cortador.estado(t, manos)
        # la frase no se borra mientras una sena larga se esta leyendo ni en el
        # mismo cuadro en que otra termina: si no, la primera glosa se pierde
        # antes de poder unirla con la segunda
        if (self.glosas and not cuadros and estado != "leyendo"
                and t - self.ultima_sena_t > PAUSA_FRASE):
            self.glosas = []
        sena = None
        if cuadros:
            sena = self._cerrar_segmento(cuadros)
        frase = None
        if sena is not None:
            # una pausa larga dentro de una misma sena la parte en dos tramos;
            # repetir el subtitulo dejaria "malo malo" en la frase
            if sena["glosa"] == self.ultima_glosa:
                sena = None
            else:
                self.ultima_glosa = sena["glosa"]
                self.glosas.append(sena["glosa"])
                self.glosas = self.glosas[-MAX_GLOSAS:]
                self.ultima_sena_t = t
                if len(self.glosas) >= 2:
                    frase = gramatica.armar(
                        self.glosas, pregunta=self.emocion.get("pregunta", False))
        return {"estado": estado, "sena": sena,
                "frase": frase, "glosas": list(self.glosas),
                "emocion": self.emocion,
                "manos": [np.round(pts[:, :2] / np.array([ancho, alto]), 4).tolist()
                          for pts in manos.values()]}

    def _cerrar_segmento(self, cuadros):
        if not _valida(cuadros):
            return None
        registros = [{"manos": [{"mano": lado, "puntos": puntos}
                                for lado, puntos in m.items()]}
                     for _, m in cuadros]
        try:
            return reconocedor.reconocer(reconocedor.secuencia(registros))
        except Exception as error:
            print("  no se pudo reconocer la sena en vivo: %r" % (error,))
            return None