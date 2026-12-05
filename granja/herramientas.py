# -*- coding: utf-8 -*-
"""
Opciones de cálculo del dominio granja: mandar el resultado en lugar de los datos (como ctxopt/tools.py).

1. Agregados exactos. El Ejecutor calcula cada parte de la pregunta con las hojas del árbol a precisión completa
   (valor, promedio, máximo, mínimo, total, fecha del máximo, conteo, categoría más frecuente) y combina las
   partes según la operación: diferencia (primera menos segunda), cociente o lote con el mayor o menor valor.
   Es un camino distinto del de las referencias (preguntas.Referencia usa pandas sobre las tablas de origen).

2. Opciones que se ofrecen a la DP, con la misma forma que tools.calc_options:
     nodo   una línea de cálculo en el mes o en la variable que contiene los datos de la parte. Sustituye a los
            datos de abajo (cierra el subárbol). Vale SCALE: determina su parte.
     raíz   la línea completa (encabezado de la granja y el resultado con la descripción de la pregunta) y la
            resumida (encabezado corto y códigos de variable). No cierran. Valen SCALE y SCALE - 1 por cada
            parte que determinan, así que la DP usa la resumida solo cuando la completa no cabe.
   Un valor suelto no tiene línea de nodo: la hoja ya es el dato.

3. `resultado_mostrado` devuelve lo que determinan las líneas elegidas con el mismo redondeo que muestran
   (ctxopt.tools._num, el que usa ctxopt.verify). Es el `tool_answer` de seleccion.select.

4. Salidas de modelos entrenados. Se leen de data/granja/modelos_salidas.csv (columnas modelo, lote, fecha,
   horizonte_dias, valor, unidad, texto) y granja/catalogo_modelos.json ({"modelos": {nombre: ficha}}; de la
   ficha se usan "confiabilidad" y "ciega" si vienen). Los escribe granja/modelos_externos.py.
   Una parte de tipo "modelo" es Parte(lote, "modelo:<nombre>", d, d, "modelo", h=horizonte), con d = índice de
   día de la fecha del renglón, o -1 si el modelo da una sola salida por lote (la fecha es entonces la respuesta
   o no importa). No está en el árbol: entra como líneas de la raíz. La completa trae el valor, el texto del
   modelo, su confiabilidad medida y si la cifra es ciega. La resumida trae el valor y si es ciega. La completa
   se ofrece también con el encabezado corto, para que la confiabilidad quepa en el primer nivel de presupuesto.

5. Verificación de campo. Una parte de tipo "verif" pregunta por el estado de verificación de una variable en un
   lote y una fecha: Parte(lote o "clima", variable, d, d, "verif"). El Ejecutor se lo pide al verificador
   (granja/verificacion.py) y la línea de verificación entra como línea de la raíz: completa con el encabezado
   largo, completa con el corto y resumida (solo el estado). El resultado mostrado es el estado.
   La línea empieza con el código del estado, como una línea de cálculo trae el valor pedido, y sigue con la
   línea de verificación tal cual: "Cálculo: estado de verificación = sin_campo. Verificación: sin verificación
   de campo. ...". Se cambió después de la primera medición con el modelo: con solo la etiqueta en palabras el
   modelo confundía sin_campo con los otros estados (docs/diseno_granja.md, sección 14).
   El Ejecutor también guarda la verificación de cualquier otra parte (`verificacion(p)`), que no gasta tokens.
"""
import csv
import json
import os
import re

import numpy as np

from ctxopt.tools import _num
from ctxopt.utility import SCALE, W_RED

from . import grupo as G
from .arbol import CLIMA, K_HOJA, K_MES
from .catalogo import CUENTA, RAIZ, VAR, ventana_texto

RAIZ_CORTA = "# Rancho Los Álamos (ficticio)"
PREFIJOS = ("Cálculo",)                        # así empiezan las líneas de herramienta: van al final del contexto
MODELOS_CSV = os.path.join(RAIZ, "data", "granja", "modelos_salidas.csv")
MODELOS_JSON = os.path.join(RAIZ, "granja", "catalogo_modelos.json")
COLUMNAS_MODELOS = ("modelo", "lote", "fecha", "horizonte_dias", "valor", "unidad", "texto")

FRASE = {"valor": "valor", "media": "promedio", "max": "máximo", "min": "mínimo", "suma": "total",
         "fecha_max": "fecha del valor máximo", "moda": "categoría más frecuente"}
OPS = ("value", "diff", "ratio", "argmax", "argmin")


def frase(p):
    if p.kind == "cuenta":
        return "número de %s" % CUENTA.get(p.var, "capturas con sí")
    return FRASE[p.kind]


def formato_valor(p, x):
    """Valor de una parte como se muestra en la línea de cálculo."""
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    if p.kind == "cuenta":
        return "%d" % round(x)
    unit = VAR[p.var].unit
    return _num(x) if unit in ("índice", "fracción") else "%s %s" % (_num(x), unit)


def _mostrado(p, x):
    """El mismo valor como dato: número con el redondeo de la línea, o texto."""
    if x is None or isinstance(x, str):
        return x
    return float(round(x)) if p.kind == "cuenta" else float(_num(x))


# ----------------------------------------------------------------------
# salidas de modelos (las escribe otro módulo; aquí solo se leen)
# ----------------------------------------------------------------------
def leer_modelos(ruta_csv=None, ruta_json=None):
    """Devuelve (filas, catálogo): lista de dict con las columnas de COLUMNAS_MODELOS y {modelo: ficha}.
    Si el CSV no existe, (None, {}). `valor` queda como número si se puede leer como número y si no como texto."""
    ruta_csv, ruta_json = ruta_csv or MODELOS_CSV, ruta_json or MODELOS_JSON
    cat = {}
    if os.path.exists(ruta_json):
        with open(ruta_json, encoding="utf8") as f:
            raw = json.load(f)
        if isinstance(raw, dict) and isinstance(raw.get("modelos"), (list, dict)):
            raw = raw["modelos"]
        if isinstance(raw, list):
            cat = {str(r["modelo"]): r for r in raw if isinstance(r, dict) and "modelo" in r}
        elif isinstance(raw, dict):
            cat = {str(k): v for k, v in raw.items() if isinstance(v, dict)}
    if not os.path.exists(ruta_csv):
        return None, cat
    filas = []
    with open(ruta_csv, encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            if not set(COLUMNAS_MODELOS[:2]) <= set(r):
                raise ValueError("modelos_salidas.csv sin las columnas %s" % (COLUMNAS_MODELOS,))
            x = (r.get("valor") or "").strip()
            try:
                valor = float(x)
            except ValueError:
                valor = x or None
            h = (r.get("horizonte_dias") or "").strip()
            filas.append({"modelo": r["modelo"].strip(), "lote": r["lote"].strip(),
                          "fecha": (r.get("fecha") or "").strip()[:10], "horizonte_dias": int(float(h)) if h else None,
                          "valor": valor, "unidad": (r.get("unidad") or "").strip(),
                          "texto": (r.get("texto") or "").strip()})
    return filas, cat


def modelos_disponibles(ruta_csv=None):
    return os.path.exists(ruta_csv or MODELOS_CSV)


# ----------------------------------------------------------------------
class Ejecutor:
    """Calcula el valor exacto de cada parte con las hojas del árbol (y las salidas de modelos si se dan)."""

    def __init__(self, arbol, modelos=None, fichas=None, verificador=None, sector=None):
        self.tr = arbol
        self.sector = sector or {}       # {lote: sector}: para los conjuntos de un sector (partes de grupo)
        self.modelos = modelos or []
        self.fichas = fichas or {}       # {modelo: ficha de catalogo_modelos.json}
        self.verificador = verificador   # granja.verificacion.Verificador, o una función sin argumentos que lo da
        self._verif = {}                 # parte -> Verificacion
        self._por_modelo = {}
        for r in self.modelos:
            self._por_modelo.setdefault((r["modelo"], r["lote"]), []).append(r)
        self.ultima = (None, None)       # (valores por parte, combinado) de la última pregunta
        self.cuales = []                 # parte que determina cada opción ofrecida (-1: línea de la raíz)
        self.grupos = G.Calculo(self)    # partes de toda la granja (granja/grupo.py)
        self._grupo = {}

    def grupo(self, p):
        """Cálculo de una parte de grupo (granja/grupo.py, Calculo.calcula), guardado por parte."""
        if p not in self._grupo:
            self._grupo[p] = self.grupos.calcula(p)
        return self._grupo[p]

    def hojas(self, p):
        tr = self.tr
        h = tr.hojas(p.ent, p.var)
        d = tr.d0[h]
        m = (d >= p.d0) & (d <= p.d1)
        if getattr(p, "est", ""):
            m &= tr.est[h] == tr.est_index.get(p.est, -9)
        return h[m]

    def fila_modelo(self, p):
        """Renglón de modelos_salidas que responde la parte (único), o None."""
        nombre = p.var.split(":", 1)[1]
        fecha = self.tr.day_str[p.d0] if p.d0 >= 0 else None      # sin fecha: la única salida del lote
        h = getattr(p, "h", None)
        hits = [r for r in self._por_modelo.get((nombre, p.ent), []) if (fecha is None or r["fecha"] == fecha)
                and (h is None or r["horizonte_dias"] == h)]
        return hits[0] if len(hits) == 1 else None

    def verificacion(self, p):
        """Verificación de campo de una parte (granja.verificacion.Verificacion), o None si no hay verificador."""
        V = self.verificador
        if V is None or G.es_grupo(p.ent):
            return None                  # una parte de grupo no se verifica entera: sus unidades sí
        if not hasattr(V, "verificar_parte"):
            V = self.verificador = V()
        key = (p.ent, p.var, p.d0, p.d1, getattr(p, "est", ""))
        if key not in self._verif:
            self._verif[key] = V.verificar_parte(p)
        return self._verif[key]

    def parte(self, p):
        if G.es_grupo(p.ent):
            return self.grupo(p)["valor"]
        if G.es_modelo(p.var) and p.kind not in ("modelo", "verif"):
            return self.grupos.valor_modelo(p, p.ent)          # salida de un modelo en una ventana
        if p.kind == "verif":
            r = self.verificacion(p)
            return None if r is None else r.estado
        if p.kind == "modelo":
            r = self.fila_modelo(p)
            return None if r is None else r["valor"]
        tr, v = self.tr, VAR[p.var]
        h = self.hojas(p)
        if not len(h):
            return None
        x = tr.val[h]
        k = p.kind
        if k == "valor":
            if len(h) != 1:
                return None
            return float(x[0]) if v.tipo == "num" else v.cats[int(x[0])]
        if k == "moda":
            c = np.bincount(x.astype(int), minlength=len(v.cats))
            return v.cats[int(np.argmax(c))]
        if k == "cuenta":
            return float((x > 0).sum())
        if k == "fecha_max":
            return tr.day_str[tr.d0[h[int(np.argmax(x))]]]
        return float({"media": np.mean, "max": np.max, "min": np.min, "suma": np.sum}[k](x))

    def respuesta(self, op, parts):
        """(valores por parte, combinado). combinado: diferencia, cociente o lote ganador; None en value."""
        vals = [self.parte(p) for p in parts]
        comb = None
        if op == "varias":
            from .marco import etiquetas
            comb = dict(zip(etiquetas(parts, self.tr.day_str), vals)) if all(x is not None for x in vals) else None
            return vals, comb
        if op in ("argmax", "argmin") and self.de_la_granja(parts):
            # un ranking de todos los lotes con la variable compara los que tienen dato (al menos dos). En un día sin
            # escena se usa la escena más cercana, con la regla de los resúmenes de la granja (granja/grupo.py)
            dia = self.dia_ranking(parts)
            if dia is not None:
                from .preguntas import Parte
                vals = [self.parte(Parte(p.ent, p.var, dia, dia, p.kind)) for p in parts]
            ok = [(p, x) for p, x in zip(parts, vals) if isinstance(x, float)]
            if len(ok) >= 2:
                xs = [x for _, x in ok]
                comb = ok[int(np.argmax(xs) if op == "argmax" else np.argmin(xs))][0].ent
            return vals, comb
        if op in ("diff", "ratio", "argmax", "argmin") and all(isinstance(x, float) for x in vals):
            if op == "diff":
                comb = vals[0] - vals[1]
            elif op == "ratio":
                comb = vals[0] / vals[1] if vals[1] else None
            else:
                comb = parts[int(np.argmax(vals) if op == "argmax" else np.argmin(vals))].ent
        return vals, comb


    def dia_extremo(self, p):
        """Fecha del máximo o del mínimo de una parte de un lote o del clima en una ventana (texto), o None."""
        if G.es_grupo(p.ent) or G.es_modelo(p.var) or p.kind not in ("max", "min") or p.d0 == p.d1:
            return None
        h = self.hojas(p)
        if not len(h):
            return None
        x = self.tr.val[h]
        return self.tr.day_str[self.tr.d0[h[int(np.argmax(x) if p.kind == "max" else np.argmin(x))]]]

    def dia_ranking(self, parts):
        """Escena que usa un ranking de toda la granja en un día de satélite, o None si no hace falta."""
        p = parts[0]
        if p.kind != "valor" or p.d0 != p.d1 or p.var not in VAR or VAR[p.var].grupo not in G.SATELITE:
            return None
        if sum(len(self.hojas(q)) == 1 for q in parts) >= (len(parts) + 1) // 2:
            return None                                # ese día ya tiene escena en la mitad o más
        return self.grupos.escena(p, [(q.ent, "") for q in parts])

    def de_la_granja(self, parts):
        """¿El ranking es de todos los lotes que tienen la variable?"""
        ents = {p.ent for p in parts}
        return len(ents) > 1 and ents == set(self.grupos.con_dato(parts[0].var))


# ----------------------------------------------------------------------
# texto de las líneas
# ----------------------------------------------------------------------
def _donde(p, corto=False):
    if p.ent == CLIMA:
        return "" if corto else "en la granja"
    if getattr(p, "est", ""):
        return "en la estación %s del lote %s" % (p.est, p.ent)
    return "del lote %s" % p.ent


def _cuando(tr, p):
    if p.kind == "valor" and p.d0 == p.d1:
        return "en %s del %s" % ({"s2": "la escena", "s1": "la pasada", "clima": "el día", "riego": "el riego",
                                  "encuesta": "la captura"}[VAR[p.var].grupo], tr.day_str[p.d0])
    return ventana_texto(tr.day_str, p.d0, p.d1)


def _de(nombre):
    return "del " + nombre[3:] if nombre.startswith("el ") else "de " + nombre


def _que(p, corto):
    """Estadística y variable: "promedio del NDVI (ndvi)" en la línea completa, "promedio de ndvi" en la corta."""
    v = VAR[p.var]
    if p.kind == "cuenta":
        return frase(p) if p.var in CUENTA else "número de capturas con %s" % v.name
    return "%s de %s" % (frase(p), v.name) if corto else "%s %s (%s)" % (frase(p), _de(v.nombre), v.name)


def _var(p, corto):
    v = VAR[p.var]
    return "de %s" % v.name if corto else "%s (%s)" % (_de(v.nombre), v.name)


def _junta(*xs):
    return " ".join(x for x in xs if x)


def _lista(xs, y="y"):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else "%s %s %s" % (", ".join(xs[:-1]), y, xs[-1])


def linea_raiz(tr, op, parts, vals, comb, corto=False, fila=None, ficha=None, verif=None, ej=None):
    """Línea de cálculo de la raíz (una sola línea), completa o resumida. None si no hay resultado.
    fila y ficha: renglón de modelos_salidas y ficha del catálogo cuando la parte es la salida de un modelo.
    verif: la Verificacion cuando la parte pregunta por el estado de campo. ej: el Ejecutor (partes de grupo y
    ranking de toda la granja)."""
    p = parts[0]
    if ej is not None and op == "varias":
        return linea_varias(tr, parts, vals, comb, corto, ej)
    if ej is not None and any(G.es_grupo(q.ent) for q in parts):
        return linea_grupo(tr, op, parts, vals, comb, corto, ej)
    if ej is not None and op in ("argmax", "argmin") and ej.de_la_granja(parts):
        return linea_ranking_granja(tr, op, parts, vals, comb, corto, ej)
    if G.es_modelo(p.var) and p.kind not in ("modelo", "verif"):
        return linea_modelo_ventana(tr, p, vals[0], corto)
    if p.kind == "verif":
        if verif is None:
            return None
        cabeza = "Cálculo: estado de verificación = %s." % verif.estado
        return cabeza if corto else "%s %s" % (cabeza, verif.linea)
    if p.kind == "modelo":
        return _linea_modelo(tr, p, vals[0], corto, fila or {}, ficha or {})
    if op == "value":
        if vals[0] is None:
            return None
        dia = ej.dia_extremo(p) if ej is not None else None
        return _junta("Cálculo: %s" % _que(p, corto), _donde(p, corto), _cuando(tr, p)) + \
            " = %s%s%s" % (formato_valor(p, vals[0]), ", no otro día" if p.kind == "fecha_max" else "",
                           ", el %s" % dia if dia else "")
    if comb is None:
        return None
    if op == "diff":
        q = parts[1]
        if p.ent == q.ent and (p.d0 != p.d1 or q.d0 != q.d1):
            # cambio entre dos periodos (sección 18): dice si subió o bajó
            return _junta("Cálculo: cambio %s" % _de("el " + _que(p, corto)), _donde(p, corto)) + \
                " entre %s y %s (final menos inicial) = %s, %s" % (
                    _cuando(tr, q).replace("durante ", ""), _cuando(tr, p).replace("durante ", ""),
                    formato_valor(p, comb), direccion(comb))
        if p.ent != q.ent:
            return _junta("Cálculo: %s" % _que(p, corto), _cuando(tr, p)) + \
                ", lote %s menos lote %s = %s" % (p.ent, q.ent, formato_valor(p, comb))
        return _junta("Cálculo: cambio %s" % _var(p, corto), _donde(p, corto)) + \
            " de %s del %s a la del %s (final menos inicial) = %s" % (
                {"s2": "la escena", "s1": "la pasada"}.get(VAR[p.var].grupo, "la fecha"), tr.day_str[q.d0],
                tr.day_str[p.d0], formato_valor(p, comb))
    if op == "ratio":
        q = parts[1]
        return _junta("Cálculo: %s entre %s" % (_que(p, corto), _que(q, corto)), _donde(p, corto),
                      _cuando(tr, p)) + " = %s" % _num(comb)
    otros = [x.ent for x in parts if x.ent != comb]
    entre = "" if corto else "entre %s" % _lista([x.ent for x in parts])
    gana = vals[[x.ent for x in parts].index(comb)]
    return _junta("Cálculo: lote con el %s %s" % ("mayor" if op == "argmax" else "menor", _que(p, corto)),
                  _cuando(tr, p), entre) + \
        " = %s con %s, no %s" % (comb, formato_valor(p, gana), " ni ".join(otros))


def direccion(x):
    return "subió" if x > 0 else "bajó" if x < 0 else "no cambió"


def linea_varias(tr, parts, vals, comb, corto, ej):
    """Una pregunta de varias partes: una sola línea que nombra todas (sección 18)."""
    if comb is None:
        return None
    ds = []
    for q, x, lab in zip(parts, vals, comb):
        if G.es_grupo(q.ent):
            d, v = _desc_grupo(tr, q, ej.grupo(q), corto)
        else:
            l_ = linea_raiz(tr, "value", [q], [x], None, corto, ej=ej)
            d, v = l_[len("Cálculo: "):].split(" = ", 1)
        ds.append((d, "%s %s" % (lab, v)))
    return "Cálculo: %s = %s" % ("; ".join(d for d, _ in ds), "; ".join(v for _, v in ds))


# ----------------------------------------------------------------------
# toda la granja: partes de grupo (granja/grupo.py)
# ----------------------------------------------------------------------
AGG_FRASE = {"media": "promedio", "max": "máximo", "min": "mínimo", "suma": "total"}


def _que_grupo(p, corto):
    """Lo que se calcula en cada unidad, con artículo: «el promedio del NDVI (ndvi)», «la salida del modelo X»."""
    if p.kind == "verif":
        n = "el modelo %s" % G.nombre_modelo(p.var) if G.es_modelo(p.var) else ("el %s" % p.var if corto else
                                                                                "%s (%s)" % (VAR[p.var].nombre, p.var))
        return "el estado de verificación %s" % _de(n)
    if G.es_modelo(p.var):
        n = "del modelo %s" % G.nombre_modelo(p.var)
        if p.kind == "modelo":
            return "la salida %s" % n
        if p.kind == "cuenta":
            return "el número de salidas %s" % n
        return "el %s de la salida %s" % (FRASE[p.kind], n)
    return "el " + _que(p, corto)


def _sin_art(x):
    return x[3:] if x.startswith(("el ", "la ")) else x


def _con_algo(p):
    """Lo que debe tener una unidad para contar en «cuántas»: «al menos una captura con acame»."""
    if G.es_modelo(p.var):
        n = G.nombre_modelo(p.var)
        return {"alerta": "al menos una alerta del NDVI (modelo alerta)",
                "riego_radar": "al menos un riego detectado por el radar (modelo riego_radar)"}.get(
            n, "al menos una salida del modelo %s" % n)
    v = VAR[p.var]
    if v.tipo == "bool":
        return "al menos una captura con %s" % v.name
    if p.var in CUENTA:
        return "al menos un %s" % CUENTA[p.var].rstrip("s")
    return "%s mayor que cero" % _que(p, True)


def _cuando_grupo(tr, p, c):
    """Ventana de una parte de grupo, con la escena o la emisión que se usó."""
    S = tr.day_str
    if c.get("dia") is not None:
        cual = "la escena" if VAR[p.var].grupo == "s2" else "la pasada"
        cerca = "" if c["dia"] == p.d0 else " (la más cercana al %s)" % S[p.d0]
        return "en %s del %s%s" % (cual, S[c["dia"]], cerca)
    if c.get("emision"):
        ult = "" if c["emision"] == S[p.d0] else " (la última hasta el %s)" % S[p.d0]
        return "en la emisión del %s%s" % (c["emision"], ult)
    if p.d0 < 0:
        return ""
    if p.kind == "verif" and p.d0 == 0 and p.d1 == len(S) - 1:
        return "en todo el registro"
    if p.d0 == p.d1:
        if G.es_modelo(p.var):
            return "el día %s" % S[p.d0]
        return "en %s del %s" % ({"s2": "la escena", "s1": "la pasada", "clima": "el día", "riego": "el riego",
                                  "encuesta": "la captura"}[VAR[p.var].grupo], S[p.d0])
    return ventana_texto(S, p.d0, p.d1)


def _unidad_valor(p, x, corto=False):
    if isinstance(x, str) or x is None:
        return "-" if x is None else x
    if p.kind == "cuenta" or G.lee(p.ent)[0] == "cuantos":
        return "%d" % round(x)
    unidad = "" if G.es_modelo(p.var) or p.kind == "verif" else VAR[p.var].unit
    return G.valor_txt(x, "" if corto else unidad)


def _desc_grupo(tr, p, c, corto):
    """(descripción sin el valor, valor como texto) de una parte de grupo."""
    agg, conj = G.lee(p.ent)
    U = G.frase_unidades(conj, len(c["unidades"]), c.get("fecha_alertas") or "")
    que, cuando = _que_grupo(p, corto), _cuando_grupo(tr, p, c)
    x = c["valor"]
    if agg in AGG_FRASE:
        d = _junta("%s entre %s %s" % (AGG_FRASE[agg], U, _de(que)), cuando)
        v = _unidad_valor(p, x, corto)
        if agg in ("max", "min") and c.get("donde") and not corto:
            v += ", en %s" % G.nombre_unidad(c["donde"])
        return d, v
    if agg == "cuantos":
        cuales = {"estaciones": "estaciones", "lotes": "lotes", "centrales": "lotes con estaciones"}.get(
            conj, "lotes del sector %s" % conj)
        if conj == "alerta":
            return _junta("número de %s" % U), "%d" % round(x)
        return _junta("número de %s con %s" % (cuales, _con_algo(p)), cuando) + \
            " (de %d con dato)" % c["con_dato"], "%d" % round(x)
    if agg == "moda":
        return _junta("categoría más frecuente entre %s %s" % (U, _de(que)), cuando), str(x)
    if agg == "tabla":
        por = "estación" if conj == "estaciones" else "lote"
        v = ", ".join("%s %s" % (k, _unidad_valor(p, y, True)) for k, y in x.items())
        return _junta(_sin_art(que), cuando, "por %s, entre %s" % (por, U)), v
    if agg == "rango":
        return "fecha que da el modelo %s entre %s" % (G.nombre_modelo(p.var), U), \
            "primera %s, última %s, %d %s con fecha" % (x["primera"], x["ultima"], x["lotes"],
                                                       "lote" if x["lotes"] == 1 else "lotes")
    if agg == "estados":
        return _junta(_sin_art(que), cuando, "por lote, entre %s" % U), ", ".join("%s %d" % (k, v) for k, v in x.items())
    raise ValueError(agg)


def linea_grupo(tr, op, parts, vals, comb, corto, ej):
    """Línea de cálculo de una pregunta de toda la granja (una sola línea que empieza con «Cálculo:»)."""
    cs = [ej.grupo(q) for q in parts]
    if op == "varias":
        if comb is None:
            return None
        ds = [_desc_grupo(tr, q, c, corto) for q, c in zip(parts, cs)]
        return "Cálculo: %s = %s" % ("; ".join(d for d, _ in ds), ", ".join(
            "%s %s" % (q.var, v) for q, (_, v) in zip(parts, ds)))
    if op == "diff":
        if comb is None:
            return None
        p, q = parts
        agg, conj = G.lee(p.ent)
        U = G.frase_unidades(conj, len(cs[0]["unidades"]))
        a, b = _cuando_grupo(tr, q, cs[1]), _cuando_grupo(tr, p, cs[0])
        return "Cálculo: cambio del %s entre %s %s entre %s y %s (final menos inicial) = %s, %s" % (
            AGG_FRASE.get(agg, agg), U, _de(_que_grupo(p, corto)), re.sub(r"^(?:en |durante )", "", a),
            re.sub(r"^(?:en |durante )", "", b), _unidad_valor(p, comb, corto), direccion(comb))
    if vals[0] is None:
        return None
    d, v = _desc_grupo(tr, parts[0], cs[0], corto)
    return "Cálculo: %s = %s" % (d, v)


def linea_ranking_granja(tr, op, parts, vals, comb, corto, ej=None):
    """Ranking de todos los lotes con la variable: la línea no los enumera, dice cuántos y quién sigue."""
    if comb is None:
        return None
    p = parts[0]
    dia = ej.dia_ranking(parts) if ej is not None else None
    if dia is not None:
        vals = ej.ultima[0]
    ok = sorted([(x, q.ent) for q, x in zip(parts, vals) if isinstance(x, float)], reverse=(op == "argmax"))
    sin = [q.ent for q, x in zip(parts, vals) if not isinstance(x, float)]
    v = lambda x: formato_valor(p, x)                                            # noqa: E731
    empate = [e for x, e in ok if x == ok[0][0] and e != comb]
    sigue = ", empata con %s" % _lista(empate) if empate else \
        ", le sigue %s con %s" % (ok[1][1], v(ok[1][0])) if len(ok) > 1 else ""
    sin_t = " (sin dato: %s)" % _lista(sin) if sin and not corto else ""
    cuando = _cuando(tr, p)
    if dia is not None:
        cuando = "en la %s del %s (la más cercana al %s)" % ("escena" if VAR[p.var].grupo == "s2" else "pasada",
                                                             tr.day_str[dia], tr.day_str[p.d0])
    return _junta("Cálculo: lote con el %s %s" % ("mayor" if op == "argmax" else "menor", _que(p, corto)),
                  cuando, "entre los %d lotes con dato%s" % (len(ok), sin_t)) + " = %s con %s%s" % (
        comb, v(ok[0][0]), sigue)


def linea_modelo_ventana(tr, p, x, corto):
    """Salida de un modelo en una ventana de un lote: «número de salidas del modelo riego_radar del lote A2...»."""
    if x is None:
        return None
    return _junta("Cálculo: %s" % _que_grupo(p, corto)[3:], "del lote %s" % p.ent, ventana_texto(tr.day_str, p.d0, p.d1)) \
        + " = %s" % ("%d" % round(x) if p.kind == "cuenta" else _num(x))


def valor_modelo(x, unidad=""):
    """Salida de un modelo como se muestra: texto tal cual, o número con el redondeo de _num y su unidad (si la
    unidad es una sola palabra; las descripciones largas no se repiten)."""
    if isinstance(x, str):
        return x
    num = "%d" % x if float(x).is_integer() and abs(x) < 1e6 else _num(x)
    return _junta(num, unidad if " " not in unidad else "")


def _linea_modelo(tr, p, x, corto, r, ficha):
    if x is None:
        return None
    nombre = p.var.split(":", 1)[1]
    fecha = ", fecha %s" % tr.day_str[p.d0] if p.d0 >= 0 else ""
    h = ", a %d días" % p.h if getattr(p, "h", None) is not None else ""
    ciega = "" if "ciega" not in ficha else "cifra ciega" if ficha["ciega"] else "cifra no ciega"
    linea = "Cálculo: modelo %s, lote %s%s%s = %s" % (nombre, p.ent, fecha, h, valor_modelo(x, r.get("unidad", "")))
    if corto:
        return linea + (" (%s)" % ciega if ciega else "")
    notas = [r.get("texto", "").strip().rstrip("."),
             "Confiabilidad: %s" % str(ficha["confiabilidad"]).strip().rstrip(".") if ficha.get("confiabilidad")
             else "",
             ciega.capitalize()]
    return ". ".join([linea] + [n for n in notas if n]) + ("." if any(notas) else "")


def ancla(tr, p, h):
    """Nodo más chico que contiene los datos de la parte: la hoja, su mes o la variable."""
    if len(h) == 1 and p.kind == "valor":
        return int(h[0])
    padres = np.unique(tr.parent[h])
    return int(padres[0]) if len(padres) == 1 else tr.nodo_var(p.ent, p.var)


def opciones_calculo(tr, op, parts, ejecutor, contador):
    """
    Opciones de cálculo de una pregunta: lista de (nodo global, texto, costo, utilidad, cierra).
    Deja en ejecutor.ultima los valores y en ejecutor.cuales la parte que determina cada opción (-1: raíz).
    """
    vals, comb = ejecutor.respuesta(op, parts)
    ejecutor.ultima = (vals, comb)
    cuales = ejecutor.cuales = []
    out = []
    for k, (p, x) in enumerate(zip(parts, vals)):
        if x is None or p.kind in ("modelo", "verif") or G.es_grupo(p.ent) or G.es_modelo(p.var):
            continue                                   # no están en el árbol: solo tienen línea de raíz
        h = ejecutor.hojas(p)
        i = ancla(tr, p, h)
        if tr.kind[i] == K_HOJA:
            continue                                   # un valor suelto: la hoja ya es el dato
        head = tr.opt_text[tr.opt_ptr[i]]
        a, b = tr.day_str[p.d0], tr.day_str[p.d1]
        est = " en la estación %s" % p.est if getattr(p, "est", "") else ""
        if tr.kind[i] == K_MES:
            todo = len(h) == tr.skip[i] - i - 1 and not est
            win = "" if todo else (" del día %s" % a if p.d0 == p.d1 else " del %s al %s" % (a, b)) + est
            text = "%s cálculo%s: %s = %s" % (head, win, frase(p), formato_valor(p, x))
        else:
            text = "%s; cálculo del %s al %s%s: %s = %s" % (head, a, b, est, frase(p), formato_valor(p, x))
        out.append((i, text, int(contador.count(text + "\n")), SCALE, True))
        cuales.append(k)
    cubre = len(parts) if op in ("diff", "ratio", "argmax", "argmin", "varias") else 1
    modelo, verif = parts[0].kind == "modelo", parts[0].kind == "verif"
    fila = ejecutor.fila_modelo(parts[0]) if modelo else None
    ficha = ejecutor.fichas.get(parts[0].var.split(":", 1)[1]) if modelo else None
    ver = ejecutor.verificacion(parts[0]) if verif else None
    # (encabezado corto, línea corta, utilidad por parte). En un modelo y en una verificación la línea completa
    # se ofrece también con el encabezado corto: así su confiabilidad o su evidencia cabe en el primer nivel.
    # La verificación resumida solo trae el estado y pierde la evidencia: vale menos que la completa aunque se le
    # sumen todos los datos de la parte, que con la herramienta son redundantes (W_RED).
    formas = [(False, False, SCALE), (True, False, SCALE - 1), (True, True, SCALE - 2)] if modelo else \
        [(False, False, SCALE), (True, False, SCALE - 1), (True, True, SCALE - 2 - 2 * int(W_RED * SCALE))] \
        if verif else [(False, False, SCALE), (True, True, SCALE - 1)]
    for cab_corta, corto, u in formas:
        linea = linea_raiz(tr, op, parts, vals, comb, corto, fila, ficha, ver, ej=ejecutor)
        if linea:
            text = (RAIZ_CORTA if cab_corta else tr.opt_text[0]) + "\n" + linea
            out.append((0, text, int(contador.count(text + "\n")), u * cubre, False))
            cuales.append(-1)
    return out


def resultado_mostrado(op, parts, vals, comb, elegidas):
    """
    Respuesta que determinan las líneas de cálculo elegidas, con el redondeo que muestran: un número, una fecha,
    un lote o una categoría. elegidas: partes cuyas líneas eligió la selección (-1 es la raíz, que trae la
    respuesta completa). Una diferencia, un cociente o un ranking necesitan la raíz. None si no determinan nada.
    """
    raiz = -1 in elegidas
    p = parts[0]
    if op == "varias":
        if not raiz or comb is None:
            return None
        return {lab: (G.mostrado_parte(q, x) if G.es_grupo(q.ent) else _mostrado(q, x))
                for (lab, x), q in zip(comb.items(), parts)}
    if G.es_grupo(p.ent):
        if not raiz:
            return None
        if op == "diff":
            return None if comb is None else float(_num(comb))
        return G.mostrado_parte(p, vals[0])
    if op == "diff":
        return _mostrado(p, comb) if raiz else None
    if op == "ratio":
        return (None if comb is None else float(_num(comb))) if raiz else None
    if op in ("argmax", "argmin"):
        if not raiz or comb is None:
            return None
        x = vals[[q.ent for q in parts].index(comb)]
        if not isinstance(x, float):
            return {"lote": comb, "valor": None}
        return {"lote": comb, "valor": _mostrado(p, x)}         # el lote con su valor (sección 18)
    return _mostrado(p, vals[0]) if raiz or 0 in elegidas else None
