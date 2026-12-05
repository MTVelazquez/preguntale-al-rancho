# -*- coding: utf-8 -*-
"""
Pregúntale al rancho desde la terminal.

Uso:  .venv/bin/python -m rancho "¿cuánto costó la calefacción de AICU en marzo?"
      .venv/bin/python -m rancho --hoy 2026-08-15 "¿qué lote tuvo el NDVI más alto la semana pasada?"
      .venv/bin/python -m rancho --solo-ruta "¿cuál fue la temperatura promedio ayer?"
Sin pregunta entra en modo conversación (una pregunta por línea, línea vacía para salir).
El campo abierto es el rancho ficticio de granja/rancho_ficticio.py: datos simulados, sin archivos privados.
"""
import argparse
import json
import sys

from . import ruta, sistema

NOMBRE = {ruta.INVERNADERO: "Invernadero", ruta.CAMPO: "Campo abierto"}


def _txt(x):
    return json.dumps(x, ensure_ascii=False) if isinstance(x, (dict, list)) else str(x)


def una(texto, hoy, dominio, solo_ruta):
    if solo_ruta:
        r = sistema.enrutador().decidir(texto, hoy, hoy, por_omision=True)
        print("%s (por %s, %.1f ms)" % (NOMBRE.get(r["dominio"], r["aclaracion"]), r["por"], r["ms"]))
        return
    o = sistema.responder(texto, hoy, dominio)
    if o["dominio"] is None:
        print(o["abstencion"])
        return
    print("%s (decidido por %s)" % (NOMBRE[o["dominio"]], o["ruta"]["por"]))
    if o["abstencion"]:
        print("  Me abstengo: %s" % o["abstencion"])
        return
    print("  Respuesta: %s" % _txt(o["respuesta_final"]))
    print("  Lectura: %s. Contexto: %d tokens (B = %s). Cálculo: %s%s" % (
        o["lectura"]["estado"], o["contexto"]["tokens"], o["contexto"]["B"], o["calculo"] or "sin dato",
        ". Campo: %s" % o["campo"] if o["campo"] else ""))


def main():
    ap = argparse.ArgumentParser(prog="python -m rancho")
    ap.add_argument("pregunta", nargs="?")
    ap.add_argument("--hoy", default=None, help="fecha de consulta AAAA-MM-DD")
    ap.add_argument("--dominio", choices=[ruta.INVERNADERO, ruta.CAMPO], default=None)
    ap.add_argument("--solo-ruta", action="store_true", help="solo dice a qué parte del rancho va la pregunta")
    a = ap.parse_args()
    if a.pregunta:
        return una(a.pregunta, a.hoy, a.dominio, a.solo_ruta)
    print("Pregúntale al rancho. Línea vacía para salir.")
    for linea in sys.stdin:
        if not linea.strip():
            break
        una(linea.strip(), a.hoy, a.dominio, a.solo_ruta)


if __name__ == "__main__":
    main()
