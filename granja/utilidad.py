# -*- coding: utf-8 -*-
"""
Utilidad por cobertura del dominio granja: cuánto aporta cada opción del árbol a una pregunta.

Es determinista y solo usa el marco de la pregunta (entidad, variable, ventana, estadística y estación). Nunca
mira los valores ni la respuesta.

Para una parte con L datos (hojas) de su variable dentro de su ventana:
  una hoja dentro de la ventana vale 1/L;
  el resumen de un mes cuyos datos caen todos dentro de la ventana vale n/L (n = datos del mes), si el resumen
  trae la estadística pedida (ADEC_MES);
  una hoja cuyo mes ya queda cubierto por su resumen es redundante y vale W_RED/L.
Las piezas de una cobertura exacta suman 1. Las etiquetas y los encabezados valen 0: entran por precedencia.
Un valor suelto (una escena, un día, una captura) y la fecha del máximo solo salen de las hojas. Una pregunta
por estación solo sale de las capturas de esa estación.

La utilidad de una opción es el máximo sobre las partes de la pregunta, escalada a entero con SCALE. Son las
mismas constantes de ctxopt.utility (SCALE, W_RED, W_REL).

`rel` es opcional: {variable: [variables relacionadas]}. Sus datos en la misma ventana valen W_REL de lo que
valdrían para la variable pedida (contexto explicativo). Por omisión no hay relaciones: el grafo de dependencias
es de granja/grafo.py y quien lo tenga lo pasa aquí.
"""
import numpy as np

from ctxopt.utility import SCALE, W_RED, W_REL

from .arbol import R_MES, R_VAL
from .catalogo import VAR, VAR_INDEX, kinds

# ¿el resumen del mes trae la estadística pedida?
ADEC_MES = {"valor": 0.0, "fecha_max": 0.0, "media": 1.0, "suma": 1.0, "max": 1.0, "min": 1.0, "cuenta": 1.0,
            "moda": 1.0}


def cobertura(arbol, p, var=None, kind=None):
    """Vector real (una entrada por opción) con la fracción de la parte p que aporta cada opción."""
    var, kind = var or p.var, kind or p.kind
    u = np.zeros(arbol.N)
    if var not in VAR or p.ent not in arbol.ent_index:
        return u
    m = (arbol.opt_ent == arbol.ent_index[p.ent]) & (arbol.opt_var == VAR_INDEX[var])
    dentro = (arbol.opt_d0 >= p.d0) & (arbol.opt_d1 <= p.d1)
    hoja = m & (arbol.opt_res == R_VAL) & dentro
    est = getattr(p, "est", "")
    if est:
        hoja &= arbol.opt_est == arbol.est_index.get(est, -9)
    L = int(hoja.sum())
    if L == 0:
        return u
    mes_sirve = (not est) and kind in kinds(var) and ADEC_MES.get(kind, 0.0) > 0
    padre_dentro = (arbol.opt_pd0 >= p.d0) & (arbol.opt_pd1 <= p.d1)
    u[hoja] = np.where(padre_dentro[hoja] & mes_sirve, W_RED, 1.0) / L
    if mes_sirve:
        mes = m & (arbol.opt_res == R_MES) & dentro
        u[mes] = arbol.opt_n[mes] / L
    return u


def utilidad(arbol, q, rel=None, w_rel=W_REL, scale=SCALE):
    """Vector entero de utilidades, una por opción del árbol."""
    u = np.zeros(arbol.N)
    for p in q.parts:
        if p.kind == "modelo":
            continue                              # la salida de un modelo no está en el árbol: va como cálculo
        u = np.maximum(u, cobertura(arbol, p))
        for r in (rel or {}).get(p.var, []):
            u = np.maximum(u, w_rel * cobertura(arbol, p, var=r, kind="media"))
    return np.rint(u * scale).astype(np.int64)
