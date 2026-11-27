# -*- coding: utf-8 -*-
"""Genera una CA propia y el certificado del servidor, para HTTPS confiable.

Un certificado autofirmado suelto no alcanza: el telefono lo rechaza y con eso
se caen la camara, el service worker y el boton Instalar.  Con una CA propia,
el telefono la instala una sola vez y desde entonces trata el sitio como seguro.

Se vuelve a correr cuando cambie la IP del PC.  Necesita openssl en el PATH
(viene con Git for Windows).
"""

import os
import socket
import subprocess
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
CARPETA = os.path.join(AQUI, "certs")


def ip_local():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def correr(*argumentos):
    print("  openssl " + " ".join(argumentos))
    subprocess.run(("openssl",) + argumentos, cwd=CARPETA, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)


def main():
    ip = ip_local()
    os.makedirs(CARPETA, exist_ok=True)
    print("Generando certificados para la IP %s" % ip)

    ca_publica = os.path.join(CARPETA, "ca.pem")
    ca_clave = os.path.join(CARPETA, "ca-clave.pem")
    if "--nueva-ca" in sys.argv or not (os.path.isfile(ca_publica)
                                        and os.path.isfile(ca_clave)):
        print("CA nueva: habra que instalarla otra vez en cada telefono.")
        correr("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650",
               "-keyout", "ca-clave.pem", "-out", "ca.pem",
               "-subj", "/CN=SenasVe",
               "-addext", "basicConstraints=critical,CA:TRUE",
               "-addext", "keyUsage=critical,keyCertSign,cRLSign")
        # DER: es el formato que el instalador de certificados espera
        correr("x509", "-in", "ca.pem", "-outform", "der", "-out", "ca.crt")
    else:
        print("Se reutiliza la CA existente: el telefono no hay que reinstalarla.")

    correr("req", "-newkey", "rsa:2048", "-nodes",
           "-keyout", "servidor-clave.pem", "-out", "servidor.csr",
           "-subj", "/CN=senasve.local")

    extensiones = os.path.join(CARPETA, "servidor.ext")
    with open(extensiones, "w", encoding="ascii") as archivo:
        archivo.write("basicConstraints=critical,CA:FALSE\n"
                      "keyUsage=critical,digitalSignature,keyEncipherment\n"
                      "extendedKeyUsage=serverAuth\n"
                      "subjectAltName=IP:%s,IP:127.0.0.1,DNS:localhost,"
                      "DNS:senasve.local\n" % ip)

    correr("x509", "-req", "-in", "servidor.csr", "-CA", "ca.pem",
           "-CAkey", "ca-clave.pem", "-CAcreateserial", "-days", "3650",
           "-out", "servidor.pem", "-extfile", "servidor.ext")

    print("\nListo. Certificado del servidor: certs/servidor.pem")
    print("Para instalar en el telefono: abra la app y descargue /ca.crt, o")
    print("  copie %s" % os.path.join(CARPETA, "ca.crt"))
    print("Android: Ajustes > Seguridad > Cifrado y credenciales >")
    print("  Instalar certificado > Certificado de CA > el archivo ca.crt")
    print("iPhone: instale el perfil y luego active la confianza en")
    print("  Ajustes > General > Informacion > Ajustes de confianza")


if __name__ == "__main__":
    main()
