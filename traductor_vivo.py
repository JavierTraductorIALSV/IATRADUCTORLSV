# -*- coding: utf-8 -*-
"""Traductor en vivo: mantiene la camara encendida, separa cada sena por el
movimiento de las manos y la traduce con las plantillas del corpus.

No se guarda ningun cuadro: la imagen solo se usa para ubicar las manos y
decidir que sena se articulo.
"""

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

import motor_fonologico as motor
import reconocedor_senas as reconocedor

UMBRAL_MOVIMIENTO = 0.30  # palmas recorridas en la ventana para llamarlo movimiento
VENTANA_MOV = 0.45        # segundos de la ventana
PAUSA_FIN = 1.80          # quietud larga con la mano a la vista
DURACION_MIN = 0.40
DURACION_MAX = 6.0        # BUENOS DIAS sola ya dura 4.3 s de movimiento
PRECARGA = 0.30           # cuadros que se guardan antes del primer movimiento
SIN_MANOS_FIN = 1.60      # un parpadeo del detector no parte una sena compuesta


def _palma(puntos):
    return float(np.linalg.norm(puntos[0] - puntos[9])) or 1e-6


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
        self.historial = []
        self.segmento = None
        self.ultimo_mov = 0.0
        self.ultima_mano = None

    def cerrar(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None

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

    def cuadro(self, rgb, t, ancho, alto):
        manos = self._detectar(rgb, t, ancho, alto)
        self.historial.append((t, manos))
        self.historial = [f for f in self.historial if f[0] >= t - 0.9]
        moviendo = bool(manos) and self._movimiento(manos, t)

        if manos:
            self.ultima_mano = t

        sena = None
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
                # unos cuadros; cerrar enseguida partiria la sena en dos
                cerrar = t - self.ultima_mano >= SIN_MANOS_FIN
            if (cerrar
                    or t - self.segmento[0][0] > DURACION_MAX + 1.0):
                sena = self._cerrar_segmento()
                self.segmento = None

        sin_manos = (not manos and (self.ultima_mano is None
                                    or t - self.ultima_mano > 0.3))
        if sin_manos:
            estado = "sin_manos"
        elif self.segmento is not None:
            estado = "leyendo"
        else:
            estado = "mirando"
        return {"estado": estado, "sena": sena,
                "manos": [np.round(pts[:, :2] / np.array([ancho, alto]), 4).tolist()
                          for pts in manos.values()]}

    def _cerrar_segmento(self):
        cuadros = self.segmento or []
        if len(cuadros) < 4:
            return None
        duracion = cuadros[-1][0] - cuadros[0][0]
        con_mano = sum(1 for _, m in cuadros if m)
        if duracion < DURACION_MIN or con_mano < 0.35 * len(cuadros):
            return None
        registros = [{"manos": [{"mano": lado, "puntos": puntos}
                                for lado, puntos in m.items()]}
                     for _, m in cuadros]
        try:
            return reconocedor.reconocer(reconocedor.secuencia(registros))
        except Exception as error:
            print("  no se pudo reconocer la sena en vivo: %r" % (error,))
            return None