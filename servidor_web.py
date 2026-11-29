# -*- coding: utf-8 -*-
"""App web de SenasVe, servida por HTTPS en la red local.

Tres pestanas: lector fonologico, anotacion de senas y traductor en vivo.
El motor corre en este PC; el celular (misma red Wi-Fi) es la interfaz.

La primera vez hay que generar el certificado (el navegador no presta la
camara ni el microfono por HTTP simple).  Si falta, el programa imprime el
comando exacto al arrancar.
"""

import io
import json
import mimetypes
import os
import re
import socket
import ssl
import tempfile
import threading
import time
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import almacen_cm
import almacen_corpus as corpus
import motor_fonologico as motor
import reconocedor_senas
import traductor_vivo

import cv2
import numpy as np

PUERTO = 8443
MAX_BYTES = 300 * 1024 * 1024
EXTENSIONES = (".mp4", ".avi", ".mov", ".mkv", ".webm")

AQUI = os.path.dirname(os.path.abspath(__file__))
CERTIFICADO = os.path.join(AQUI, "certs", "servidor.pem")
CLAVE = os.path.join(AQUI, "certs", "servidor-clave.pem")
CA_PUBLICA = os.path.join(AQUI, "certs", "ca.crt")
EXTENSIONES_CERT = os.path.join(AQUI, "certs", "servidor.ext")
PAGINA = os.path.join(AQUI, "web", "app.html")
CATALOGO_CM = os.path.join(AQUI, "datos", "oviedo_cm_114.json")
FOTOS_CM = os.path.join(AQUI, "datos", "cm_fotos")

# archivos que hacen instalable la app en el celular (PWA)
ESTATICOS = {
    "/manifest.json": (os.path.join(AQUI, "web", "manifest.json"),
                       "application/manifest+json; charset=utf-8"),
    "/sw.js": (os.path.join(AQUI, "web", "sw.js"),
               "text/javascript; charset=utf-8"),
    "/icono-192.png": (os.path.join(AQUI, "web", "icono-192.png"), "image/png"),
    "/icono-512.png": (os.path.join(AQUI, "web", "icono-512.png"), "image/png"),
    "/icono-1024.png": (os.path.join(AQUI, "web", "icono-1024.png"), "image/png"),
    "/apple-touch-icon.png": (os.path.join(AQUI, "web", "apple-touch-icon.png"),
                              "image/png"),
    "/iaet.png": (os.path.join(AQUI, "web", "iaet.png"), "image/png"),
    "/ca.crt": (CA_PUBLICA, "application/x-x509-ca-cert"),
}

OCUPADO = threading.Lock()      # el motor no es seguro entre hilos
VIVO = None                     # sesion de camara en vivo (una a la vez)
VIVO_LOCK = threading.Lock()


class ErrorCliente(Exception):
    def __init__(self, estado, mensaje):
        super().__init__(mensaje)
        self.estado = estado
        self.mensaje = mensaje


def leer_linea(texto, etiqueta):
    for linea in texto.splitlines():
        if linea.startswith(etiqueta):
            return linea.split(":", 1)[1].strip()
    return ""


def avisos_de_lectura(texto):
    """Por que la lectura puede quedar incompleta, dicho para el anotador."""
    if "No se detecto ninguna mano" in texto:
        return ["No se vio ninguna mano. Revisa que la seña entre completa en "
                "el cuadro y que haya buena luz."]
    avisos = []
    ubicaciones = re.findall(r"^\s+locacion\s*:\s*(\S+)\s*$", texto, re.M)
    if ubicaciones and all(ubicacion == "?" for ubicacion in ubicaciones):
        avisos.append("No se distingue el tronco, asi que la ubicacion de la "
                      "mano no se puede leer. Graba de la cintura hacia "
                      "arriba, con los hombros y la cadera a la vista.")
    vistos = re.search(r"Manos detectadas:\s*(.+)", texto)
    total = re.search(r"(\d+) cuadros,\s*[\d.]+ fps", texto)
    if vistos and total:
        con_mano = sum(int(n) for n in
                       re.findall(r"\((\d+) cuadros\)", vistos.group(1)))
        cuadros = int(total.group(1))
        if cuadros and min(con_mano, cuadros) / cuadros < 0.8:
            avisos.append("La mano se sale del encuadre: se vio en %d de %d "
                          "cuadros. Mantenla entera dentro del recuadro "
                          "durante toda la sena."
                          % (min(con_mano, cuadros), cuadros))
    return avisos


def analizar(ruta, espejado, nombre="video"):
    """Corre el motor y devuelve su lectura como datos, no como impresion."""
    salida = io.StringIO()
    with OCUPADO, redirect_stdout(salida):
        registros, fps = motor.transcribir(ruta, sin_espejo=not espejado)
    # el motor imprime la ruta interna del PC; en pantalla y en el corpus va el
    # nombre real del video, no un archivo temporal
    texto = salida.getvalue().replace("Video: " + ruta, "Video: " + nombre, 1)
    return {"texto": texto,
            "esquema": leer_linea(texto, "esquema articulatorio"),
            "estructura": leer_linea(texto, "estructura segmental"),
            "avisos": avisos_de_lectura(texto)}, registros, fps


def ip_local():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


class Manejador(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, formato, *args):
        print("  %s  %s" % (time.strftime("%H:%M:%S"), formato % args))

    def responder(self, estado, cuerpo, tipo="application/json; charset=utf-8"):
        if isinstance(cuerpo, str):
            cuerpo = cuerpo.encode("utf-8")
        self.send_response(estado)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(cuerpo)

    def responder_json(self, datos, estado=200):
        self.responder(estado, json.dumps(datos, ensure_ascii=False))

    def do_GET(self):
        partes = urlparse(self.path)
        estatico = ESTATICOS.get(partes.path)
        if estatico:
            ruta, tipo = estatico
            if not os.path.isfile(ruta):
                self.responder_json({"error": "falta " + partes.path}, 404)
                return
            with open(ruta, "rb") as archivo:
                self.responder(200, archivo.read(), tipo)
            return
        if partes.path in ("/", "/index.html"):
            if not os.path.isfile(PAGINA):
                self.responder(500, "falta web/app.html",
                               "text/plain; charset=utf-8")
                return
            with open(PAGINA, encoding="utf-8") as f:
                self.responder(200, f.read(), "text/html; charset=utf-8")
            return
        if partes.path == "/vocabulario":
            consulta = parse_qs(partes.query)
            try:
                limite = int(consulta.get("limite", ["40"])[0] or 40)
            except ValueError:
                limite = 40
            self.responder_json({"palabras": corpus.vocabulario(
                consulta.get("q", [""])[0], limite=max(1, min(limite, 500)))})
            return
        if partes.path == "/corpus":
            self.responder_json({"senas": corpus.listado()})
            return
        if partes.path == "/sena-detalle":
            ficha = corpus.detalle(parse_qs(partes.query).get("id", [""])[0])
            if ficha is None:
                self.responder_json({"error": "esa palabra no esta en el corpus"},
                                    404)
                return
            self.responder_json(ficha)
            return
        if partes.path == "/cm":
            self.responder_json({"configuraciones": almacen_cm.listar(),
                                 "base": 114})
            return
        if partes.path == "/plantillas":
            plantillas = reconocedor_senas.cargar()
            self.responder_json({"total": len(plantillas),
                                 "glosas": sorted({p["glosa"]
                                                   for p in plantillas})})
            return
        if partes.path == "/cm-catalogo":
            self.catalogo_cm()
            return
        if partes.path == "/cm-foto":
            self.foto_cm(parse_qs(partes.query))
            return
        if partes.path == "/referencia":
            ruta = corpus.ruta_referencia(
                parse_qs(partes.query).get("id", [""])[0])
            if not ruta:
                self.responder_json({"error": "esa sena no tiene foto"}, 404)
                return
            with open(ruta, "rb") as archivo:
                self.responder(200, archivo.read(),
                               mimetypes.guess_type(ruta.lower())[0]
                               or "application/octet-stream")
            return
        self.responder_json({"error": "no existe"}, 404)

    def ruta_foto_cm(self, numero):
        if not isinstance(numero, int) or not 1 <= numero <= 999:
            return None
        for extension in (".gif", ".jpg", ".jpeg", ".png"):
            ruta = os.path.join(FOTOS_CM, "%d%s" % (numero, extension))
            if os.path.isfile(ruta):
                return ruta
        return None

    def catalogo_cm(self):
        with open(CATALOGO_CM, encoding="utf-8") as archivo:
            bruto = json.load(archivo)
        filas = [{"n": cm["n"], "etiqueta": cm["etiqueta"],
                  "glosa": cm["glosa"],
                  "foto": self.ruta_foto_cm(cm["n"]) is not None}
                 for cm in bruto["configuraciones"]]
        self.responder_json({"configuraciones": filas,
                             "fotos": sum(1 for fila in filas if fila["foto"])})

    def foto_cm(self, parametros):
        crudo = parametros.get("n", [""])[0]
        if not crudo.isdigit():
            self.responder_json({"error": "numero de CM invalido"}, 400)
            return
        ruta = self.ruta_foto_cm(int(crudo))
        if not ruta:
            self.responder_json({"error": "esa CM no tiene imagen"}, 404)
            return
        with open(ruta, "rb") as archivo:
            cuerpo = archivo.read()
        # las imagenes no cambian: el telefono puede guardarlas un dia
        self.send_response(200)
        self.send_header("Content-Type",
                         mimetypes.guess_type(ruta.lower())[0]
                         or "application/octet-stream")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "max-age=86400")
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_POST(self):
        partes = urlparse(self.path)
        try:
            if partes.path == "/leer":
                self.leer(parse_qs(partes.query))
            elif partes.path == "/anotar":
                self.anotar(parse_qs(partes.query))
            elif partes.path == "/glosa":
                self.crear_glosa(parse_qs(partes.query))
            elif partes.path == "/sena-editar":
                self.editar_sena(parse_qs(partes.query))
            elif partes.path == "/sena-borrar":
                self.borrar_sena(parse_qs(partes.query))
            elif partes.path == "/video-borrar":
                self.borrar_video(parse_qs(partes.query))
            elif partes.path == "/cm":
                self.crear_cm(parse_qs(partes.query))
            elif partes.path == "/cm-borrar":
                self.borrar_cm(parse_qs(partes.query))
            elif partes.path == "/cm-ejemplo":
                self.cambiar_ejemplo_cm(parse_qs(partes.query))
            elif partes.path == "/vivo":
                self.vivo(parse_qs(partes.query))
            elif partes.path == "/puntos":
                self.puntos(parse_qs(partes.query))
            else:
                raise ErrorCliente(404, "no existe")
        except ErrorCliente as error:
            self.responder_json({"error": error.mensaje}, error.estado)
        except ValueError as error:
            self.responder_json({"error": str(error)}, 400)
        except Exception as error:      # un video roto no debe tumbar el servidor
            self.responder_json({"error": "el motor no pudo leer este video: %r"
                                 % (error,)}, 500)

    def recibir_video(self, parametros):
        nombre = os.path.basename(parametros.get("nombre", ["video.mp4"])[0])
        extension = os.path.splitext(nombre)[1].lower()
        if extension not in EXTENSIONES:
            raise ErrorCliente(415, "formato no admitido: %s"
                               % (extension or "(sin extension)"))
        largo = int(self.headers.get("Content-Length") or 0)
        if largo <= 0:
            raise ErrorCliente(400, "el video llego vacio")
        if largo > MAX_BYTES:
            raise ErrorCliente(413, "video demasiado pesado (maximo 300 MB)")
        return self.rfile.read(largo), extension, nombre

    @staticmethod
    def espejado(parametros):
        return parametros.get("espejado", ["0"])[0] == "1"

    def leer(self, parametros):
        contenido, extension, nombre = self.recibir_video(parametros)
        inicio = time.time()
        descriptor, ruta = tempfile.mkstemp(suffix=extension, prefix="lectura_")
        try:
            with os.fdopen(descriptor, "wb") as archivo:
                archivo.write(contenido)
            lectura, _registros, _fps = analizar(ruta, self.espejado(parametros),
                                                 nombre)
        finally:
            os.remove(ruta)
        lectura["segundos"] = round(time.time() - inicio, 1)
        self.responder_json(lectura)

    def anotar(self, parametros):
        glosa = parametros.get("glosa", [""])[0]
        if not corpus.normalizar(glosa):
            raise ErrorCliente(400, "falta la palabra (glosa) de la sena")
        contenido, extension, nombre = self.recibir_video(parametros)
        espejado = self.espejado(parametros)
        with OCUPADO:
            ident, ruta = corpus.guardar_video(contenido, extension)
        try:
            lectura, _registros, _fps = analizar(ruta, espejado, nombre)
            with OCUPADO:
                sena = corpus.anotar(
                    glosa, {"id": ident, "ruta": ruta}, lectura,
                    correcto=parametros.get("correcto", ["si"])[0],
                    espanol=parametros.get("espanol", [""])[0],
                    notas=parametros.get("notas", [""])[0],
                    espejado=espejado)
        except Exception:
            os.remove(ruta)     # si no se pudo anotar, el video huerfano sobra
            raise
        if parametros.get("correcto", ["si"])[0] != "no":
            # la misma lectura deja la plantilla para el traductor en vivo;
            # las manos se leen sin el filtro de reposo del motor para que la
            # plantilla vea exactamente lo que vera la camara
            try:
                with OCUPADO, redirect_stdout(io.StringIO()):
                    plantilla, _ = motor.leer_cuadros(ruta, 1, 0, True, True,
                                                      0.5, False)
                reconocedor_senas.guardar(ident, sena["glosa"],
                                          sena.get("espanol", ""), plantilla)
            except Exception as error:
                print("  aviso: «%s» quedo anotada pero sin plantilla en vivo: %r"
                      % (sena["glosa"], error))
        self.responder_json({"glosa": sena["glosa"], "estado": sena["estado"],
                             "espanol": sena["espanol"],
                             "videos": len(sena["videos"]), "lectura": lectura})

    def crear_glosa(self, parametros):
        with OCUPADO:
            sena, nuevo = corpus.crear_sena(
                parametros.get("glosa", [""])[0],
                espanol=parametros.get("espanol", [""])[0],
                categoria=parametros.get("categoria", [""])[0],
                notas=parametros.get("notas", [""])[0])
        self.responder_json({"glosa": sena["glosa"], "estado": sena["estado"],
                             "espanol": sena["espanol"], "nuevo": nuevo})

    def editar_sena(self, parametros):
        with OCUPADO:
            vieja, nueva, espanol = corpus.editar_sena(
                parametros.get("id", [""])[0],
                nueva_glosa=parametros.get("glosa", [""])[0],
                espanol=parametros.get("espanol", [None])[0],
                categoria=parametros.get("categoria", [None])[0],
                notas=parametros.get("notas", [None])[0])
            plantillas = (reconocedor_senas.renombrar_glosa(vieja, nueva, espanol)
                          if nueva != vieja else 0)
        self.responder_json({"glosa": nueva, "antes": vieja,
                             "plantillas": plantillas})

    def borrar_sena(self, parametros):
        with OCUPADO:
            sena = corpus.borrar_sena(parametros.get("id", [""])[0])
            ids = [v.get("id", "") for v in sena["videos"]]
            plantillas = reconocedor_senas.borrar_plantillas(ids) if ids else 0
        for video in sena["videos"]:
            corpus.borrar_archivo_video(video.get("archivo", ""))
        self.responder_json({"glosa": sena["glosa"], "videos": len(sena["videos"]),
                             "plantillas": plantillas})

    def borrar_video(self, parametros):
        with OCUPADO:
            video = corpus.borrar_video(parametros.get("id", [""])[0],
                                        parametros.get("video", [""])[0])
            plantillas = reconocedor_senas.borrar_plantillas([video.get("id", "")])
        corpus.borrar_archivo_video(video.get("archivo", ""))
        self.responder_json({"borrado": True, "id": video.get("id"),
                             "plantillas": plantillas})

    def crear_cm(self, parametros):
        with OCUPADO:
            entrada, nuevo = almacen_cm.registrar(
                parametros.get("n", [""])[0],
                parametros.get("etiqueta", [""])[0],
                parametros.get("glosa", [""])[0])
        self.responder_json({"cm": entrada, "nuevo": nuevo})

    def borrar_cm(self, parametros):
        with OCUPADO:
            borrada = almacen_cm.borrar(parametros.get("n", [""])[0])
        if not borrada:
            raise ErrorCliente(404, "esa CM no esta registrada")
        self.responder_json({"borrada": True})

    def cambiar_ejemplo_cm(self, parametros):
        with OCUPADO:
            entrada = almacen_cm.cambiar_ejemplo(
                parametros.get("n", [""])[0],
                parametros.get("glosa", [""])[0])
        self.responder_json({"cm": entrada})

    def vivo(self, parametros):
        largo = int(self.headers.get("Content-Length") or 0)
        if largo <= 0:
            raise ErrorCliente(400, "no llego ningun cuadro")
        if largo > 2 * 1024 * 1024:
            raise ErrorCliente(413, "cuadro demasiado grande")
        try:
            t = float(parametros.get("t", ["0"])[0])
        except ValueError:
            raise ErrorCliente(400, "tiempo invalido")
        cuerpo = self.rfile.read(largo)
        imagen = cv2.imdecode(np.frombuffer(cuerpo, np.uint8), cv2.IMREAD_COLOR)
        if imagen is None:
            raise ErrorCliente(400, "el cuadro no se pudo decodificar")
        global VIVO
        try:
            with VIVO_LOCK:
                if VIVO is None:
                    VIVO = traductor_vivo.TraductorVivo()
                elif parametros.get("iniciar", ["0"])[0] == "1":
                    VIVO.reiniciar()
                resultado = VIVO.cuadro(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB),
                                        max(0.0, t), imagen.shape[1],
                                        imagen.shape[0])
        except Exception as error:
            raise ErrorCliente(500, "el traductor en vivo fallo: %r" % (error,))
        self.responder_json(resultado)

    def puntos(self, parametros):
        largo = int(self.headers.get("Content-Length") or 0)
        if largo <= 0:
            raise ErrorCliente(400, "no llego ningun cuadro")
        if largo > 2 * 1024 * 1024:
            raise ErrorCliente(413, "cuadro demasiado grande")
        imagen = cv2.imdecode(np.frombuffer(self.rfile.read(largo), np.uint8),
                              cv2.IMREAD_COLOR)
        if imagen is None:
            raise ErrorCliente(400, "el cuadro no se pudo decodificar")
        try:
            manos = traductor_vivo.manos_estaticas(
                cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB))
        except Exception as error:
            raise ErrorCliente(500, "no se pudieron ubicar las manos: %r"
                               % (error,))
        self.responder_json({"manos": manos})


def main():
    if not os.path.isfile(PAGINA):
        raise SystemExit("Falta la pagina: %s" % PAGINA)
    ip = ip_local()
    if not (os.path.isfile(CERTIFICADO) and os.path.isfile(CLAVE)
            and os.path.isfile(CA_PUBLICA)):
        raise SystemExit(
            "Faltan los certificados. Generelos una sola vez con:\n\n"
            "  \"C:\\Program Files\\Python311\\python.exe\" -X utf8 "
            "generar_certificado.py\n\n"
            "y luego instale certs\\ca.crt en el celular (la app lo explica).")

    if os.path.isfile(EXTENSIONES_CERT):
        with open(EXTENSIONES_CERT, encoding="ascii", errors="replace") as archivo:
            if "IP:" + ip not in archivo.read():
                print("AVISO: el certificado se genero para otra IP (%s)." % ip)
                print("El celular rechazara el sitio hasta que corra:")
                print("  python -X utf8 generar_certificado.py")
                print("(reutiliza la misma CA: no hay que reinstalarla en el telefono)")

    contexto = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    contexto.load_cert_chain(CERTIFICADO, CLAVE)

    servidor = ThreadingHTTPServer(("0.0.0.0", PUERTO), Manejador)
    servidor.socket = contexto.wrap_socket(servidor.socket, server_side=True)

    print("SenasVe escuchando en:")
    print("  https://%s:%d   <- abrela en el celular (misma red Wi-Fi)"
          % (ip, PUERTO))
    print("  https://127.0.0.1:%d  <- en este mismo PC" % PUERTO)
    print("Si el celular dice que la conexion no es privada, falta instalar")
    print("certs\\ca.crt una sola vez (la pagina lo explica abajo).")
    print("Ctrl+C para detener.")
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nDetenido.")


if __name__ == "__main__":
    main()
