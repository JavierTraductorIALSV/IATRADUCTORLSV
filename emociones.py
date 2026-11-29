# -*- coding: utf-8 -*-
"""Emocion de la cara con MediaPipe FaceLandmarker (blendshapes).

No guarda imagenes: el cuadro solo se usa para leer la expresion, dar el
contexto de la sena y decidir la puntuacion (cejas arriba = pregunta).
"""

import os
from collections import deque

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

AQUI = os.path.dirname(os.path.abspath(__file__))
MODELO_CARA = os.path.join(AQUI, "modelos", "face_landmarker.task")

SUAVE = 0.5              # mezcla entre la lectura nueva y la anterior
ALEGRE = 0.35
ENOJO = 0.45
TRISTE = 0.25
# las cejas dependen de la cara y la camara: se miden contra la propia linea
# base de la sesion y se exige que la subida sea reciente, no una cara fija
SUBE_CEJAS = 0.25
VUELVE_CEJAS = 0.12
VENTANA_CEJAS = 1.5


class LectorEmociones:
    def __init__(self):
        self.detector = None
        self.ultimo_ms = -1
        self.suave = {}
        self.base_cejas = []
        self.base = None
        self.hist_cejas = deque()
        self.lectura = {"emocion": "sin_cara", "pregunta": False,
                        "fuerza": 0.0}

    def _crear(self):
        if self.detector is not None:
            return
        if not os.path.isfile(MODELO_CARA):
            raise FileNotFoundError(MODELO_CARA)
        self.detector = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=MODELO_CARA),
                running_mode=mp_vision.RunningMode.VIDEO, num_faces=1,
                output_face_blendshapes=True,
                min_face_detection_confidence=0.5,
                min_tracking_confidence=0.5))

    def cerrar(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None

    def _puntaje(self, resultado, nombre):
        for categoria in resultado.face_blendshapes[0]:
            if categoria.category_name == nombre:
                return float(categoria.score)
        return 0.0

    def analizar(self, rgb, t):
        try:
            self._crear()
        except Exception:
            self.lectura = {"emocion": "sin_cara", "pregunta": False,
                            "fuerza": 0.0}
            return self.lectura
        ms = int(round(t * 1000))
        if ms <= self.ultimo_ms:
            ms = self.ultimo_ms + 1
        self.ultimo_ms = ms
        imagen = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=np.ascontiguousarray(rgb))
        resultado = self.detector.detect_for_video(imagen, ms)
        if not resultado.face_blendshapes:
            self.lectura = {"emocion": "sin_cara", "pregunta": False,
                            "fuerza": 0.0}
            return self.lectura

        nuevos = {
            "sonrisa": (self._puntaje(resultado, "mouthSmileLeft")
                        + self._puntaje(resultado, "mouthSmileRight")) / 2.0,
            "ceño": (self._puntaje(resultado, "browDownLeft")
                     + self._puntaje(resultado, "browDownRight")) / 2.0,
            "cejas": self._puntaje(resultado, "browInnerUp"),
            "boca": self._puntaje(resultado, "jawOpen"),
            "tristeza": (self._puntaje(resultado, "mouthFrownLeft")
                         + self._puntaje(resultado, "mouthFrownRight")) / 2.0,
        }
        for clave, valor in nuevos.items():
            antes = self.suave.get(clave, valor)
            self.suave[clave] = SUAVE * valor + (1.0 - SUAVE) * antes
        s = self.suave

        if self.base is None:
            self.base_cejas.append(s["cejas"])
            if len(self.base_cejas) >= 30:
                self.base = float(np.median(self.base_cejas))
        self.hist_cejas.append((t, s["cejas"]))
        while self.hist_cejas and self.hist_cejas[0][0] < t - VENTANA_CEJAS:
            self.hist_cejas.popleft()
        subida = self.base is not None and s["cejas"] > self.base + SUBE_CEJAS
        volvio = (self.base is not None and
                  any(v < self.base + VUELVE_CEJAS for _, v in self.hist_cejas))
        alzada = subida and volvio
        pregunta = alzada and s["boca"] <= 0.35
        sorpresa = alzada and s["boca"] > 0.35

        if s["sonrisa"] > ALEGRE and s["sonrisa"] > s["ceño"]:
            emocion, fuerza = "alegre", s["sonrisa"]
        elif s["ceño"] > ENOJO and s["sonrisa"] < 0.2:
            emocion, fuerza = "enojo", s["ceño"]
        elif s["tristeza"] > TRISTE and s["sonrisa"] < 0.15:
            emocion, fuerza = "triste", s["tristeza"]
        elif sorpresa:
            emocion, fuerza = "sorpresa", s["cejas"]
        else:
            emocion, fuerza = "neutro", max(s.values())

        # en la LSV las cejas alzadas marcan la pregunta de si/no
        self.lectura = {"emocion": emocion, "pregunta": bool(pregunta),
                        "fuerza": round(float(fuerza), 2)}
        return self.lectura
