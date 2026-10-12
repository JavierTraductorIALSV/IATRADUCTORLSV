# -*- coding: utf-8 -*-
"""Servidor web local de SenasVe: el celular sube un video y recibe la lectura.

El motor corre en este PC; el navegador del celular (misma red Wi-Fi) es la
interfaz.  Sin dependencias nuevas: biblioteca estandar mas el motor.
"""

import html
import io
import os
import socket
import tempfile
import threading
import time
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import motor_fonologico as motor

PUERTO = 8000
MAX_BYTES = 300 * 1024 * 1024
EXTENSIONES = (".mp4", ".avi", ".mov", ".mkv", ".webm")
ANALIZANDO = threading.Lock()      # el motor no es seguro entre hilos

ESTILOS = """
 body{font-family:sans-serif;margin:0;padding:24px;background:#141414;color:#eee}
 h1{font-size:1.25em}
 input[type=file]{margin:14px 0;max-width:100%;color:#eee}
 button{font-size:1.1em;padding:12px 30px;border:0;border-radius:8px;
        background:#2a7;color:#fff}
 button:disabled{background:#555}
 pre{white-space:pre-wrap;background:#1e1e1e;padding:12px;border-radius:8px;
     font-size:.85em}
 a{color:#7cf}
"""

PAGINA = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SenasVe - lector fonologico</title>
<style>""" + ESTILOS + """</style>
</head>
<body>
<h1>SenasVe &mdash; lector fonologico de LSV</h1>
<p>Graba o elige el video de una sena y recibiras su transcripcion del sistema
de Oviedo. El analisis corre en el PC y tarda alrededor de un minuto.</p>
<input id="v" type="file" accept="video/*">
<p><label><input id="esp" type="checkbox"> video espejado (camara frontal)</label></p>
<button id="b">Analizar</button>
<p id="estado"></p>
<script>
const b = document.getElementById('b'), v = document.getElementById('v'),
      esp = document.getElementById('esp'), estado = document.getElementById('estado');
b.onclick = async () => {
  const f = v.files[0];
  if (!f) { estado.textContent = 'Elige o graba un video primero.'; return; }
  b.disabled = true;
  const t0 = Date.now();
  const reloj = setInterval(() => {
    estado.textContent = 'Subiendo y analizando... ' +
                         Math.round((Date.now() - t0) / 1000) + ' s';
  }, 1000);
  try {
    const r = await fetch('/analizar?nombre=' + encodeURIComponent(f.name) +
                          '&espejado=' + (esp.checked ? 1 : 0),
                          {method: 'POST', body: f});
    clearInterval(reloj);
    document.open(); document.write(await r.text()); document.close();
  } catch (e) {
    clearInterval(reloj); b.disabled = false;
    estado.textContent = 'Se perdio la conexion con el PC: ' + e;
  }
};
</script>
</body>
</html>
"""

RESULTADO = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SenasVe - resultado</title>
<style>""" + ESTILOS + """</style>
</head>
<body>
<h1>Transcripcion ({{SEG}} s)</h1>
<pre>{{TEXTO}}</pre>
<p><a href="/">Analizar otro video</a></p>
</body>
</html>
"""


def analizar(ruta, espejado):
    salida = io.StringIO()
    with ANALIZANDO, redirect_stdout(salida):
        motor.transcribir(ruta, sin_espejo=not espejado)
    return salida.getvalue()


def ip_local():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))     # no envia nada: solo revela la ruta de salida
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class Manejador(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, formato, *args):
        print("  %s  %s" % (self.address_string(), formato % args))

    def enviar(self, codigo, tipo, cuerpo):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        if urlparse(self.path).path != "/":
            self.enviar(404, "text/plain; charset=utf-8", b"no existe")
            return
        self.enviar(200, "text/html; charset=utf-8", PAGINA.encode("utf-8"))

    def do_POST(self):
        partes = urlparse(self.path)
        if partes.path != "/analizar":
            self.enviar(404, "text/plain; charset=utf-8", b"no existe")
            return
        params = parse_qs(partes.query)
        nombre = os.path.basename(params.get("nombre", ["video.mp4"])[0]) or "video"
        ext = os.path.splitext(nombre)[1].lower()
        if ext not in EXTENSIONES:
            self.enviar(415, "text/plain; charset=utf-8",
                        ("formato no admitido: %s" % (ext or "(sin extension)"))
                        .encode("utf-8"))
            return
        largo = int(self.headers.get("Content-Length") or 0)
        if largo <= 0:
            self.enviar(400, "text/plain; charset=utf-8", b"el video llego vacio")
            return
        if largo > MAX_BYTES:
            self.enviar(413, "text/plain; charset=utf-8",
                        b"video demasiado pesado (maximo 300 MB)")
            return
        cuerpo = self.rfile.read(largo)
        # el nombre lo pone el celular y no es de fiar: el archivo se guarda con
        # un nombre propio y solo se conserva la extension ya validada
        fd, ruta = tempfile.mkstemp(suffix=ext, prefix="subida_")
        with os.fdopen(fd, "wb") as f:
            f.write(cuerpo)
        espejado = params.get("espejado", ["0"])[0] == "1"
        inicio = time.time()
        try:
            texto = analizar(ruta, espejado)
            texto = texto.replace(ruta, nombre, 1)   # sin la ruta temporal del PC
        except Exception as error:      # un video roto no debe tumbar el servidor
            texto = "el motor no pudo leer este video: %r" % (error,)
        finally:
            os.remove(ruta)
        pagina = (RESULTADO
                  .replace("{{TEXTO}}", html.escape(texto))
                  .replace("{{SEG}}", "%.0f" % (time.time() - inicio)))
        self.enviar(200, "text/html; charset=utf-8", pagina.encode("utf-8"))


if __name__ == "__main__":
    servidor = ThreadingHTTPServer(("0.0.0.0", PUERTO), Manejador)
    print("SenasVe escuchando en:")
    print("  http://%s:%d   <- abrela en el celular (misma red Wi-Fi)"
          % (ip_local(), PUERTO))
    print("  http://127.0.0.1:%d  <- en este mismo PC" % PUERTO)
    print("Si Windows pregunta por el firewall, permite el acceso en redes privadas.")
    print("Ctrl+C para detener.")
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nDetenido.")
