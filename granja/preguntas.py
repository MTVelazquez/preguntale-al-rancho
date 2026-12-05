# -*- coding: utf-8 -*-
"""
Preguntas canónicas del dominio granja: familias, marco, texto en español y referencia exacta.

Marco de una pregunta: una operación (`op`) y sus partes. Una parte es (entidad, variable, ventana [d0, d1] en
índices de día del calendario, estadística y, en la encuesta, estación). Entidad: "clima" o el nombre del lote.
Estadísticas (`kind`): valor, media, max, min, suma, fecha_max, cuenta (registros con valor mayor que cero: días
con lluvia, riegos, capturas con "sí") y moda (categoría más frecuente).
Operaciones: value (una parte), diff (primera parte menos segunda), ratio (primera entre segunda), argmax y
argmin (lote con el mayor o menor valor entre las partes).

Familias (unas 10 preguntas cada una por semilla):
  indice       un índice de Sentinel-2 de un lote en una escena o en un periodo
  radar        la retrodispersión de Sentinel-1 de un lote en una pasada o en un periodo
  ranking      qué lote de un sector (o de los lotes con estaciones) tuvo el mayor o menor valor
  comparacion  diferencia entre dos lotes en la misma escena o periodo
  cambio       cambio de un lote entre dos fechas
  clima        lluvia, ET0, grados-día, temperaturas y radiación del periodo; cociente lluvia entre ET0
  riego        lámina regada, número de riegos y riego más grande de un lote según la bitácora
  campo        lo que anotó la encuesta de campo en un lote o en una estación
Con data/granja/modelos_salidas.csv se suman las de modelos (FAMILIAS_MODELO, ver MODELOS):
  etapa_corte  fecha de V6, de VT y de corte que da el modelo
  pronostico   NDVI y NDMI pronosticados a 7 días
  agua_modelo  días de cada periodo de estrés, coeficiente Ks y ETc del balance de agua
Con un verificador (granja/verificacion.py) se suma la de verificación (FAMILIAS_VERIF, ver ReferenciaVerif):
  verificacion ¿el campo confirma lo que dice el satélite de una variable en un lote y una fecha? La respuesta
               es el estado: confirmado, contradicho, no_verificable_por_satelite o sin_campo.
Quitada (QUITADAS): forraje por m³ de agua.

La referencia (clase Referencia) se calcula con pandas sobre las tablas de origen (`crudos` de datos.py), con su
propio filtro de escenas válidas y fechas como texto. No usa el árbol ni las herramientas. La encuesta se lee
del formulario original (códigos de texto) y las herramientas la leen de la tabla conjunta (códigos numéricos).

Semillas: SEMILLA_DISENO para construir y medir. SEMILLA_CIEGA no se corre hasta congelar el código:
`conjunto(crudos, "ciega")` falla si no se pide con abrir_ciega=True. La ciega excluye los marcos de diseño.

Tolerancias (fijadas antes de correr el LLM, sección 12 de docs/diseno_granja.md): ver `tolerancia`.
"""
import json
import math
import os
import random
from collections import namedtuple
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .catalogo import ALIAS_PRODUCTO, FOTOS_JSON, FRAC_MIN, VAR, de_grupo, meses_calendario, ventana_texto
from .grafo import ALIAS as ALIAS_MODELO
from .grafo import GRAFO_BASE

CLIMA = "clima"
SEMILLA_DISENO = 2611
SEMILLA_CIEGA = 2612
FAMILIAS = ["indice", "radar", "ranking", "comparacion", "cambio", "clima", "riego", "campo"]
FAMILIAS_MODELO = ["etapa_corte", "pronostico", "agua_modelo"]      # necesitan data/granja/modelos_salidas.csv
FAMILIAS_VERIF = ["verificacion"]                                   # necesita los casos de granja/verificacion.py
PENDIENTES = {}
QUITADAS = {
    "forraje_m3": "forraje por m³ de agua por sector: no tiene referencia exacta. El rendimiento es por sector y "
                  "los riegos medidos no cubren todo el ciclo.",
}
REL = 0.02
S2 = [v.name for v in de_grupo("s2")]
S1 = [v.name for v in de_grupo("s1")]
BOOLS = [v.name for v in de_grupo("encuesta") if v.tipo == "bool"]
FORMATO = {
    "num": '{"respuesta": <número>}',
    "fecha": '{"respuesta": "AAAA-MM-DD"}',
    "lote": '{"respuesta": "<nombre del lote>"}',
    "cat": '{"respuesta": "<categoría>"}',
    "estado": '{"respuesta": "<estado>"}',
    # toda la granja (granja/grupo.py)
    "tabla": '{"respuesta": {"<lote o estación>": <valor>, ...}}',
    "rango": '{"respuesta": {"primera": "AAAA-MM-DD", "ultima": "AAAA-MM-DD", "lotes": <número de lotes>}}',
    "estados": '{"respuesta": {"<estado>": <número de lotes>, ...}}',
    "varias": '{"respuesta": {"<variable>": <valor>, ...}}',
}
DICT = ("tabla", "rango", "estados", "varias")


@dataclass(frozen=True)
class Parte:
    ent: str                 # "clima" o el lote
    var: str                 # nombre del catálogo, o "modelo:<nombre>"
    d0: int                  # ventana en índices de día (inclusive); -1 si la salida de un modelo no trae fecha
    d1: int
    kind: str                # valor, media, max, min, suma, fecha_max, cuenta, moda, modelo, verif
    est: str = ""            # estación de la encuesta ("" = todo el lote)
    h: int = None            # horizonte en días (solo salidas de modelos)


@dataclass
class Pregunta:
    qid: str
    familia: str
    op: str
    parts: list
    text: str
    kind: str                # num | fecha | lote | cat | estado
    answer: object
    tol: float = None
    accept: list = None      # fechas aceptadas (fecha_max)
    meta: dict = field(default_factory=dict)

    @property
    def fmt(self):
        return FORMATO[self.kind]

    def marco(self):
        """Marco sin respuesta (se puede guardar en git: no trae valores)."""
        return {"qid": self.qid, "familia": self.familia, "op": self.op, "kind": self.kind,
                "parts": [p.__dict__ for p in self.parts]}

    def to_json(self):
        """Con texto, respuesta y tolerancia: solo para results/granja/privado/."""
        return dict(self.marco(), text=self.text, answer=self.answer, tol=self.tol, accept=self.accept)


def clave(op, parts):
    return (op,) + tuple((p.ent, p.var, p.d0, p.d1, p.kind, p.est, p.h) for p in parts)


def tolerancia(op, parts, x):
    """Tolerancia de una respuesta numérica. Se fijó antes de correr el LLM (docs/diseno_granja.md, sección 12)."""
    p = parts[0]
    if op == "ratio":
        return REL * abs(x)
    if p.kind == "cuenta":
        return 0.5
    return max(REL * abs(x), 2 * 10.0 ** (-VAR[p.var].dec))


# ----------------------------------------------------------------------
# referencias exactas con pandas, sobre las tablas de origen
# ----------------------------------------------------------------------
class Referencia:
    def __init__(self, crudos):
        cl = crudos["clima"]
        self.fecha = [x.strftime("%Y-%m-%d") for x in pd.date_range(cl.fecha.min(), cl.fecha.max(), freq="D")]
        self.idx = {s: i for i, s in enumerate(self.fecha)}
        s2 = crudos["s2"]
        descartada = s2.bandera.astype(str).str.lower().isin(["true", "1"])
        self.s2 = s2[(~descartada) & (s2.frac_valida >= FRAC_MIN)]
        self.lotes = sorted(s2.id.unique())
        self.sector = s2.drop_duplicates("id").set_index("id").sector.to_dict()
        self.s1, self.clima = crudos["s1"], cl
        self.riegos = crudos["riegos"][crudos["riegos"].lote_medido.isin(self.lotes)]
        self.vis = crudos["visitas"]
        reg = crudos.get("registros")
        self.reg = None if reg is None else reg.assign(fecha=reg.fecha_obs.astype(str).str[:10])
        self._series = {}

    def _toda(self, ent, var, est):
        v = VAR[var]
        if v.grupo == "s2":
            s = self.s2[self.s2.id == ent].set_index("fecha")[var]
        elif v.grupo == "s1":
            s = self.s1[self.s1.id == ent].set_index("fecha")[var]
        elif v.grupo == "clima":
            s = self.clima.set_index("fecha")[v.col]
        elif v.grupo == "riego":
            s = self.riegos[self.riegos.lote_medido == ent].set_index("fecha")[v.col]
        else:
            formulario = self.reg is not None and v.col in self.reg.columns
            t = self.reg if formulario else self.vis
            t = t[t.lote == ent]
            if est:
                t = t[t.estacion == est]
            s = t.set_index("fecha")[v.col].dropna()
            if v.tipo != "num":
                s = s.map(dict(zip(v.cods, v.cats))) if formulario else s.astype(int).map(dict(enumerate(v.cats)))
        return s.dropna().sort_index(kind="stable")

    def serie(self, p):
        """Datos de la parte dentro de su ventana: Serie de pandas con la fecha (texto) como índice."""
        key = (p.ent, p.var, p.est)
        if key not in self._series:
            self._series[key] = self._toda(*key)
        s = self._series[key]
        return s[(s.index >= self.fecha[p.d0]) & (s.index <= self.fecha[p.d1])]

    def n(self, p):
        return len(self.serie(p))

    def dias_con_dato(self, ent, var, est=""):
        p = Parte(ent, var, 0, len(self.fecha) - 1, "valor", est)
        return sorted({self.idx[f] for f in self.serie(p).index})

    def parte(self, p):
        s = self.serie(p)
        if s.empty:
            return None
        v, k = VAR[p.var], p.kind
        if k == "valor":
            if len(s) != 1:
                return None
            return float(s.iloc[0]) if v.tipo == "num" else s.iloc[0]
        if k == "moda":
            c = s.value_counts()
            return c.index[0] if len(c) == 1 or c.iloc[0] > c.iloc[1] else None
        if k == "cuenta":
            return float((s == "sí").sum()) if v.tipo == "bool" else float((s > 0).sum())
        if k == "fecha_max":
            return s.idxmax()
        return float({"media": s.mean, "max": s.max, "min": s.min, "suma": s.sum}[k]())

    def empates(self, p):
        s = self.serie(p)
        return sorted(set(s.index[s == s.max()]))


# ----------------------------------------------------------------------
# texto canónico
# ----------------------------------------------------------------------
STAT = {"media": "el valor promedio", "max": "el valor máximo", "min": "el valor mínimo",
        "suma": "el total acumulado"}
CAPTA = {"s2": "la escena", "s1": "la pasada", "clima": "el día", "riego": "el riego", "encuesta": "la captura"}


def _de(nombre):
    return "del " + nombre[3:] if nombre.startswith("el ") else "de " + nombre


def _cantidad(p):
    """Lo que se pide de la variable, con artículo: "el NDVI", "el valor promedio del NDVI"."""
    v = VAR[p.var]
    return v.nombre if p.kind == "valor" else "%s %s" % (STAT[p.kind], _de(v.nombre))


def _donde(p):
    if p.ent == CLIMA:
        return "en la granja"
    if VAR[p.var].grupo == "encuesta":
        if p.est:
            return "en la encuesta de campo de la estación %s del lote %s" % (p.est, p.ent)
        return "en la encuesta de campo del lote %s" % p.ent
    return "del lote %s" % p.ent


def _cuando(day_str, p):
    g = VAR[p.var].grupo
    if p.kind == "valor" and g in ("s2", "s1"):
        return "en %s del %s" % (CAPTA[g], day_str[p.d0])
    if p.d0 == p.d1:
        return "el día %s" % day_str[p.d0]
    return ventana_texto(day_str, p.d0, p.d1)


def _lista(xs):
    xs = list(xs)
    return "%s y %s" % (", ".join(xs[:-1]), xs[-1])


def texto_canonico(op, parts, day_str, sector=None):
    """Texto canónico en español. sector: {lote: sector}, para nombrar el sector en los rankings."""
    p = parts[0]
    if p.kind == "verif":
        return texto_verificacion(p, day_str)
    if p.kind == "modelo":
        nombre = p.var.split(":", 1)[1]
        fecha = day_str[p.d0] if p.d0 >= 0 else ""
        if nombre in MODELOS:
            return MODELOS[nombre].texto.format(lote=p.ent, fecha=fecha)
        return "Según el modelo %s, ¿cuál es el resultado para el lote %s%s%s?" % (
            nombre, p.ent, " con fecha %s" % fecha if fecha else "", " a %d días" % p.h if p.h is not None else "")
    v = VAR[p.var]
    cuando = _cuando(day_str, p)
    if op == "value":
        if p.kind == "cuenta":
            if p.var == "lluvia":
                return "¿Cuántos días con lluvia hubo en la granja %s?" % cuando
            if p.var == "riego_mm":
                return "¿Cuántos riegos recibió el lote %s %s según la bitácora?" % (p.ent, cuando)
            return "¿En cuántas capturas de la encuesta de campo del lote %s se anotó %s %s?" % (
                p.ent, v.nombre, cuando)
        if p.kind == "moda":
            return "¿Cuál fue %s más frecuente %s %s?" % (v.nombre, _donde(p), cuando)
        if p.kind == "fecha_max":
            return "¿En qué fecha tuvo su valor máximo %s %s %s?" % (v.nombre, _donde(p), cuando)
        if p.kind == "valor" and v.tipo == "bool":
            return "¿Se anotó %s %s %s? Responde sí o no." % (v.nombre, _donde(p), cuando)
        return "¿Cuál fue %s %s %s?" % (_cantidad(p), _donde(p), cuando)
    q = parts[1]
    if op == "diff" and p.ent == q.ent:
        return "¿Cuánto cambió %s %s de %s del %s a la del %s (valor final menos valor inicial)?" % (
            v.nombre, _donde(p), CAPTA[v.grupo], day_str[q.d0], day_str[p.d0])
    if op == "diff":
        return "¿Cuál fue la diferencia %s entre el lote %s y el lote %s %s (lote %s menos lote %s)?" % (
            _de(_cantidad(p)), p.ent, q.ent, cuando, p.ent, q.ent)
    if op == "ratio":
        return "¿Cuál fue el cociente entre %s y %s %s %s?" % (_cantidad(p), _cantidad(q), _donde(p), cuando)
    ents = [x.ent for x in parts]
    secs = {(sector or {}).get(e) for e in ents}
    todo = sector and len(secs) == 1 and sorted(ents) == sorted(e for e, s in sector.items() if s in secs)
    quien = "¿Qué lote del sector %s" % secs.pop() if todo else "¿Cuál de los lotes %s" % _lista(ents)
    mm = "mayor" if op == "argmax" else "menor"
    que = "el valor" if p.kind == "valor" else STAT[p.kind]
    return "%s tuvo %s %s %s?" % (quien, que.replace("el valor", "el %s valor" % mm), _de(v.nombre), cuando)


# ----------------------------------------------------------------------
# generador
# ----------------------------------------------------------------------
class _Gen:
    """Muestreo de marcos. Solo mira qué datos existen (fechas, lotes), nunca la respuesta."""

    def __init__(self, R, rng):
        self.R, self.rng = R, rng
        self.meses = meses_calendario(R.fecha)
        self.nd = len(R.fecha)
        self.lotes = R.lotes
        self.sectores = {}
        for lote in R.lotes:
            self.sectores.setdefault(R.sector[lote], []).append(lote)
        self.centrales = sorted(set(R.vis.lote) & set(R.lotes))
        self.regados = sorted(set(R.riegos.lote_medido))
        f = sorted(R.riegos.fecha)
        self.riego_meses = [m for m in self.meses if f and m[0] >= f[0][:7] and m[0] <= f[-1][:7]]

    def ventana(self, tipo):
        rng = self.rng
        if tipo == "mes":
            m = rng.choice(self.meses)
            return m[1], m[2]
        if tipo == "meses":
            k = min(rng.choice([2, 3]), len(self.meses))
            i = rng.randrange(len(self.meses) - k + 1)
            return self.meses[i][1], self.meses[i + k - 1][2]
        L = rng.randint(12, 40)
        a = rng.randrange(0, self.nd - L)
        return a, a + L - 1

    def ventana_riego(self, tipo):
        ms = self.riego_meses
        if tipo == "todo":
            return ms[0][1], ms[-1][2]
        if tipo == "mes":
            m = self.rng.choice(ms)
            return m[1], m[2]
        a = self.rng.randint(ms[0][1], ms[-1][2] - 8)
        return a, min(ms[-1][2], a + self.rng.randint(7, 20))

    def fecha(self, ent, var, est=""):
        ds = self.R.dias_con_dato(ent, var, est)
        return self.rng.choice(ds) if ds else None

    def fecha_comun(self, ents, var):
        ds = set(self.R.dias_con_dato(ents[0], var))
        for e in ents[1:]:
            ds &= set(self.R.dias_con_dato(e, var))
        return self.rng.choice(sorted(ds)) if ds else None

    def grupo(self, cual):
        if cual == "centrales" and len(self.centrales) > 1:
            return list(self.centrales)
        return list(self.sectores[self.rng.choice(sorted(self.sectores))])


def _sat(G, vars_, kind, tipo):
    """Una parte de satélite (óptico o radar) de un lote."""
    lote, var = G.rng.choice(G.lotes), G.rng.choice(vars_)
    if kind == "valor":
        d = G.fecha(lote, var)
        return None if d is None else ("value", [Parte(lote, var, d, d, "valor")])
    a, b = G.ventana(tipo)
    return "value", [Parte(lote, var, a, b, kind)]


def _ranking(G, op, vars_, kind, tipo, cual):
    ents, var = G.grupo(cual), G.rng.choice(vars_)
    if kind == "valor":
        d = G.fecha_comun(ents, var)
        return None if d is None else (op, [Parte(e, var, d, d, "valor") for e in ents])
    a, b = G.ventana(tipo)
    return op, [Parte(e, var, a, b, kind) for e in ents]


def _comparacion(G, vars_, kind, tipo):
    rng = G.rng
    a_ = rng.choice(G.lotes)
    pool = G.sectores[G.R.sector[a_]] if rng.random() < 0.5 else G.lotes
    b_ = rng.choice([x for x in pool if x != a_] or [x for x in G.lotes if x != a_])
    var = rng.choice(vars_)
    if kind == "valor":
        d = G.fecha_comun([a_, b_], var)
        return None if d is None else ("diff", [Parte(a_, var, d, d, "valor"), Parte(b_, var, d, d, "valor")])
    a, b = G.ventana(tipo)
    return "diff", [Parte(a_, var, a, b, kind), Parte(b_, var, a, b, kind)]


def _cambio(G, vars_):
    lote, var = G.rng.choice(G.lotes), G.rng.choice(vars_)
    ds = G.R.dias_con_dato(lote, var)
    if len(ds) < 2:
        return None
    d1 = G.rng.choice(ds)
    cerca = [d for d in ds if 10 <= d - d1 <= 60]
    if not cerca:
        return None
    d2 = G.rng.choice(cerca)
    return "diff", [Parte(lote, var, d2, d2, "valor"), Parte(lote, var, d1, d1, "valor")]


def _clima(G, var, kind, tipo):
    if kind == "valor":
        d = G.fecha(CLIMA, var)
        return None if d is None else ("value", [Parte(CLIMA, var, d, d, "valor")])
    a, b = G.ventana(tipo)
    if kind == "ratio":
        return "ratio", [Parte(CLIMA, "lluvia", a, b, "suma"), Parte(CLIMA, "et0", a, b, "suma")]
    return "value", [Parte(CLIMA, var, a, b, kind)]


def _riego(G, kind, tipo):
    if not G.regados or not G.riego_meses:
        return None
    a, b = G.ventana_riego(tipo)
    return "value", [Parte(G.rng.choice(G.regados), "riego_mm", a, b, kind)]


def _campo(G, var, kind, nivel):
    """nivel: est (una estación un día), dia (el lote un día) o mes (el lote un mes)."""
    rng = G.rng
    if not G.centrales:
        return None
    lote = rng.choice(G.centrales)
    if var == "bool":
        var = rng.choice(BOOLS)
    if nivel == "est":
        ests = sorted(set(G.R.vis[G.R.vis.lote == lote].estacion))
        est = rng.choice(ests)
        d = G.fecha(lote, var, est)
        return None if d is None else ("value", [Parte(lote, var, d, d, kind, est)])
    d = G.fecha(lote, var)
    if d is None:
        return None
    if nivel == "dia":
        return "value", [Parte(lote, var, d, d, kind)]
    m = [x for x in G.meses if x[1] <= d <= x[2]][0]
    return "value", [Parte(lote, var, m[1], m[2], kind)]


PLANES = {
    "indice": [
        lambda G: _sat(G, S2, "valor", None), lambda G: _sat(G, S2, "media", "mes"),
        lambda G: _sat(G, S2, "valor", None), lambda G: _sat(G, S2, "max", "mes"),
        lambda G: _sat(G, S2, "media", "meses"), lambda G: _sat(G, S2, "valor", None),
        lambda G: _sat(G, S2, "min", "mes"), lambda G: _sat(G, S2, "fecha_max", "meses"),
        lambda G: _sat(G, S2, "media", "rango"), lambda G: _sat(G, S2, "media", "mes")],
    "radar": [
        lambda G: _sat(G, S1, "valor", None), lambda G: _sat(G, S1, "media", "mes"),
        lambda G: _sat(G, S1, "valor", None), lambda G: _sat(G, S1, "max", "mes"),
        lambda G: _sat(G, S1, "media", "meses"), lambda G: _sat(G, S1, "min", "mes"),
        lambda G: _sat(G, S1, "valor", None), lambda G: _sat(G, S1, "media", "rango"),
        lambda G: _sat(G, S1, "fecha_max", "meses"), lambda G: _sat(G, S1, "media", "mes")],
    "ranking": [
        lambda G: _ranking(G, "argmax", S2, "media", "mes", "sector"),
        lambda G: _ranking(G, "argmin", S2, "media", "mes", "sector"),
        lambda G: _ranking(G, "argmax", S2, "valor", None, "sector"),
        lambda G: _ranking(G, "argmax", S2, "max", "mes", "centrales"),
        lambda G: _ranking(G, "argmax", S2, "media", "meses", "sector"),
        lambda G: _ranking(G, "argmin", S2, "valor", None, "centrales"),
        lambda G: _ranking(G, "argmax", S1, "media", "mes", "sector"),
        lambda G: _ranking(G, "argmin", S2, "min", "mes", "sector"),
        lambda G: _ranking(G, "argmax", S2, "media", "mes", "centrales"),
        lambda G: _ranking(G, "argmax", S2, "media", "rango", "sector")],
    "comparacion": [
        lambda G: _comparacion(G, S2, "media", "mes"), lambda G: _comparacion(G, S2, "valor", None),
        lambda G: _comparacion(G, S2, "media", "meses"), lambda G: _comparacion(G, S2, "max", "mes"),
        lambda G: _comparacion(G, S2, "valor", None), lambda G: _comparacion(G, S1, "media", "mes"),
        lambda G: _comparacion(G, S2, "min", "mes"), lambda G: _comparacion(G, S2, "media", "rango"),
        lambda G: _comparacion(G, S1, "valor", None), lambda G: _comparacion(G, S2, "media", "mes")],
    "cambio": [lambda G: _cambio(G, S2)] * 4 + [lambda G: _cambio(G, S1)] + [lambda G: _cambio(G, S2)] * 4 + [
        lambda G: _cambio(G, S1)],
    "clima": [
        lambda G: _clima(G, "lluvia", "suma", "mes"), lambda G: _clima(G, "et0", "suma", "meses"),
        lambda G: _clima(G, "gdd", "suma", "rango"), lambda G: _clima(G, "tmax", "max", "mes"),
        lambda G: _clima(G, "tmin", "min", "mes"), lambda G: _clima(G, "radiacion", "media", "mes"),
        lambda G: _clima(G, "lluvia", "fecha_max", "mes"), lambda G: _clima(G, "lluvia", "cuenta", "mes"),
        lambda G: _clima(G, None, "ratio", "mes"), lambda G: _clima(G, "tmax", "media", "rango")],
    "riego": [
        lambda G: _riego(G, "suma", "todo"), lambda G: _riego(G, "cuenta", "todo"),
        lambda G: _riego(G, "max", "todo"), lambda G: _riego(G, "suma", "mes"),
        lambda G: _riego(G, "media", "todo"), lambda G: _riego(G, "fecha_max", "todo"),
        lambda G: _riego(G, "suma", "todo"), lambda G: _riego(G, "cuenta", "mes"),
        lambda G: _riego(G, "suma", "rango"), lambda G: _riego(G, "max", "mes")],
    "campo": [
        lambda G: _campo(G, "altura_cm", "media", "dia"), lambda G: _campo(G, "etapa", "valor", "est"),
        lambda G: _campo(G, "bool", "cuenta", "mes"), lambda G: _campo(G, "suelo", "moda", "dia"),
        lambda G: _campo(G, "altura_cm", "valor", "est"), lambda G: _campo(G, "altura_cm", "max", "mes"),
        lambda G: _campo(G, "bool", "cuenta", "dia"), lambda G: _campo(G, "etapa", "moda", "dia"),
        lambda G: _campo(G, "n_hojas", "media", "dia"), lambda G: _campo(G, "bool", "cuenta", "mes")],
}
MINIMO = {"valor": 1, "fecha_max": 3}        # datos que debe tener la ventana de cada parte (2 en lo demás)


def hacer(R, qid, familia, op, parts):
    """Pregunta con su referencia, o None si el marco no tiene respuesta única y estable."""
    if any(R.n(p) < MINIMO.get(p.kind, 2) for p in parts):
        return None
    vals = [R.parte(p) for p in parts]
    if any(x is None for x in vals):
        return None
    p, accept = parts[0], None
    if op == "value":
        ans = vals[0]
        kind = "cat" if isinstance(ans, str) else "num"
        if p.kind == "fecha_max":
            accept, kind = R.empates(p), "fecha"
            if len(accept) != 1:
                return None
    elif op == "diff":
        ans, kind = vals[0] - vals[1], "num"
    elif op == "ratio":
        if not vals[1]:
            return None
        ans, kind = vals[0] / vals[1], "num"
    else:
        orden = sorted(vals, reverse=(op == "argmax"))
        if abs(orden[0] - orden[1]) <= max(0.01 * abs(orden[0]), 2 * 10.0 ** (-VAR[p.var].dec)):
            return None                           # el primero y el segundo quedan demasiado cerca
        ans, kind = parts[vals.index(orden[0])].ent, "lote"
    tol = tolerancia(op, parts, ans) if kind == "num" else None
    return Pregunta(qid, familia, op, list(parts), texto_canonico(op, parts, R.fecha, R.sector), kind, ans, tol,
                    accept)


def generar(crudos, semilla=SEMILLA_DISENO, por_familia=10, excluir=(), prefijo="gd", familias=None):
    """Preguntas de una semilla. excluir: claves de marcos que no deben repetirse (las de otra semilla)."""
    R = Referencia(crudos)
    out = []
    for fam in familias or FAMILIAS:
        rng = random.Random("%s:%s" % (semilla, fam))
        G, plan = _Gen(R, rng), PLANES[fam]
        vistas, qs, fallos, giro = set(excluir), [], 0, 0
        while len(qs) < por_familia and fallos < 4000:
            cand = plan[(len(qs) + giro) % len(plan)](G)
            q = None
            if cand is not None and clave(*cand) not in vistas:
                q = hacer(R, "%s_%s_%02d" % (prefijo, fam, len(qs)), fam, *cand)
            if q is None:
                fallos += 1
                giro += fallos % 40 == 0          # una plantilla que no sale deja pasar a la siguiente
                continue
            vistas.add(clave(*cand))
            qs.append(q)
        out += qs
    return out


def conjunto(crudos, cual="diseno", por_familia=10, abrir_ciega=False):
    """Conjunto de diseño o ciego. El ciego no se genera sin abrir_ciega=True."""
    if cual == "diseno":
        return generar(crudos, SEMILLA_DISENO, por_familia, prefijo="gd")
    if cual != "ciega":
        raise ValueError(cual)
    if not abrir_ciega:
        raise RuntimeError("la semilla ciega se corre una sola vez, con el código congelado (abrir_ciega=True)")
    hechas = {clave(q.op, q.parts) for q in generar(crudos, SEMILLA_DISENO, por_familia, prefijo="gd")}
    return generar(crudos, SEMILLA_CIEGA, por_familia, excluir=hechas, prefijo="gc")


# ----------------------------------------------------------------------
# preguntas sobre salidas de modelos
# ----------------------------------------------------------------------
# Solo los modelos con tabla de origen conocida tienen pregunta canónica: la referencia se lee de esa tabla con
# pandas y la herramienta lee la exportación (data/granja/modelos_salidas.csv), así que son dos caminos.
# origen: ruta bajo GRANJA_DIR/resultados, o "data:<archivo>" bajo data/granja. llave: columna de fecha del origen
# (None = una salida por lote; la pregunta no lleva fecha). dec: decimales para la tolerancia (None = la
# respuesta es una fecha; 0 = conteo exacto).
ModeloQ = namedtuple("ModeloQ", "familia texto origen llave col dec")
_CORTE, _ETAPAS = "corte/corte_por_lote.csv", "etapas/calendario_etapas_2026.csv"
_BALANCE = "balance_hidrico/balance_diario_centrales.csv"
_PRON = "data:pronostico_2026.csv"
MODELOS = {
    "corte": ModeloQ("etapa_corte", "¿En qué fecha estima el modelo de grados-día el corte del lote {lote}?",
                     _CORTE, None, "corte_predicho", None),
    "corte_visto": ModeloQ("etapa_corte", "¿En qué fecha vio el satélite el corte del lote {lote}, según el modelo "
                           "de corte?", _CORTE, None, "corte_estimado", None),
    "etapa_v6": ModeloQ("etapa_corte", "¿En qué fecha llega el lote {lote} a la etapa V6, según el modelo de "
                        "etapas?", _ETAPAS, None, "V6", None),
    "etapa_vt": ModeloQ("etapa_corte", "¿En qué fecha llega el lote {lote} a la etapa VT, según el modelo de "
                        "etapas?", _ETAPAS, None, "VT", None),
    "pronostico_ndvi_7d": ModeloQ("pronostico", "¿Qué NDVI medio pronosticó el modelo para el lote {lote} en los 7 "
                                  "días siguientes al {fecha}?", _PRON, "fecha", "pronostico", 3),
    "pronostico_ndmi_7d": ModeloQ("pronostico", "¿Qué NDMI medio pronosticó el modelo para el lote {lote} en los 7 "
                                  "días siguientes al {fecha}?", _PRON, "fecha", "pronostico", 3),
    "estres": ModeloQ("agua_modelo", "¿Cuántos días duró el periodo de estrés hídrico que el balance de agua marca "
                      "en el lote {lote} a partir del {fecha}?", "balance_hidrico/ventanas_de_estres.csv", "inicio",
                      "dias", 0),
    "balance_ks": ModeloQ("agua_modelo", "¿Cuál fue el coeficiente de estrés hídrico Ks del lote {lote} el día "
                          "{fecha}, según el balance de agua?", _BALANCE, "fecha", "ks", 2),
    "balance_etc": ModeloQ("agua_modelo", "¿Cuál fue la evapotranspiración del cultivo (ETc ajustada) del lote "
                           "{lote} el día {fecha}, según el balance de agua?", _BALANCE, "fecha", "etc_ajustada", 2),
}


def tolerancia_modelo(x, dec):
    return 0.5 if dec == 0 else max(REL * abs(x), 2 * 10.0 ** (-dec))


def _origen(nombre, granja_dir, datos_dir):
    """Tabla de origen de un modelo como DataFrame (lote, fecha, ref), todo texto. None si no está."""
    m = MODELOS[nombre]
    ruta = os.path.join(datos_dir, m.origen[5:]) if m.origen.startswith("data:") else \
        os.path.join(granja_dir, "resultados", m.origen)
    if not os.path.exists(ruta):
        return None
    t = pd.read_csv(ruta, dtype=str, keep_default_na=False)
    if "modelo" in t.columns:
        t = t[t.modelo == nombre]
    fecha = t[m.llave].str[:10] if m.llave else ""
    out = pd.DataFrame({"lote": t.lote, "fecha": fecha, "ref": t[m.col]})
    return out[out.ref != ""]


def generar_modelos(crudos, modelos_csv, granja_dir, datos_dir, semilla=SEMILLA_DISENO, por_familia=10,
                    excluir=(), prefijo="gd"):
    """
    Preguntas sobre salidas de modelos (familias de FAMILIAS_MODELO). La referencia es el valor de la tabla de
    origen del modelo. Mide que el sistema entregue la salida del modelo, no el acierto del modelo.
    Sin modelos_salidas.csv devuelve lista vacía. Un modelo sin tabla de origen o sin exportar se queda fuera.
    """
    if not os.path.exists(modelos_csv):
        return []
    R = Referencia(crudos)
    exp = pd.read_csv(modelos_csv, dtype=str, keep_default_na=False, usecols=["modelo", "lote", "fecha"])
    exp["fecha"] = exp.fecha.str[:10]
    por_fam = {}
    for nombre, m in sorted(MODELOS.items()):
        t = _origen(nombre, granja_dir, datos_dir)
        e = exp[exp.modelo == nombre]
        if t is None or e.empty:
            continue
        t = t[t.lote.isin(R.lotes)]
        if m.llave:
            t = t[t.fecha.isin(R.idx)].merge(e[["lote", "fecha"]].drop_duplicates(), on=["lote", "fecha"])
            t = t[~t.duplicated(["lote", "fecha"], keep=False)]
        else:
            unico = e.groupby("lote").size()
            t = t[t.lote.isin(unico[unico == 1].index) & ~t.duplicated("lote", keep=False)]
        if len(t):
            por_fam.setdefault(m.familia, []).append((nombre, t.sort_values(["lote", "fecha"]).to_dict("records")))
    out = []
    for fam in FAMILIAS_MODELO:
        modelos = por_fam.get(fam, [])
        rng = random.Random("%s:%s" % (semilla, fam))
        vistas, qs, fallos = set(excluir), [], 0
        while modelos and len(qs) < por_familia and fallos < 2000:
            nombre, filas = modelos[(len(qs) + fallos) % len(modelos)]
            m, r = MODELOS[nombre], rng.choice(filas)
            d = R.idx[r["fecha"]] if m.llave else -1
            h = 7 if nombre.endswith("_7d") else None
            p = Parte(r["lote"], "modelo:" + nombre, d, d, "modelo", "", h)
            if clave("value", [p]) in vistas:
                fallos += 1
                continue
            vistas.add(clave("value", [p]))
            if m.dec is None:
                ans, kind, tol, accept = r["ref"][:10], "fecha", None, [r["ref"][:10]]
            else:
                ans, kind, accept = float(r["ref"]), "num", None
                tol = tolerancia_modelo(ans, m.dec)
            qs.append(Pregunta("%s_%s_%02d" % (prefijo, fam, len(qs)), fam, "value", [p],
                               texto_canonico("value", [p], R.fecha), kind, ans, tol, accept))
        out += qs
    return out


# ----------------------------------------------------------------------
# familia verificacion: ¿el campo confirma lo que dice el satélite?
# ----------------------------------------------------------------------
# La respuesta es el estado. La herramienta es la línea de verificación de granja/verificacion.py. La referencia
# (ReferenciaVerif) vuelve a aplicar las reglas de la sección 13 del diseño con pandas sobre las tablas de origen
# y no usa ese módulo: son dos caminos. Las constantes de las reglas se escriben aquí otra vez a propósito y una
# prueba comprueba que son las mismas.
CONFIRMADO, CONTRADICHO = "confirmado", "contradicho"
NO_VERIFICABLE, SIN_CAMPO = "no_verificable_por_satelite", "sin_campo"
ESTADOS = (CONFIRMADO, CONTRADICHO, NO_VERIFICABLE, SIN_CAMPO)
V_DIAS_PRINCIPAL, V_DIAS_DEBIL, V_K_SIGMA = 3, 7, 2.0
V_CAMPO, V_PRODUCTO = "cobertura", "ndvi"          # la única pareja con relación calibrada
V_RECTA = ("resultados", "conjunto", "cobertura_calibrada.json")
PIDE_ESTADO = "Responde con el estado: %s o %s." % (", ".join(ESTADOS[:-1]), ESTADOS[-1])
# Reparto de la familia: (estado, ruta de la variable, quién da el dato). Un lugar sin casos reales se salta, así
# que `contradicho` solo sale si los datos lo traen.
PLAN_VERIF = [
    (CONFIRMADO, "por_valor", "producto"),             # NDVI con foto cenital cerca
    (NO_VERIFICABLE, "satelite_no_lo_ve", "producto"),
    (SIN_CAMPO, "solo_producto", "producto"),
    (SIN_CAMPO, "sin_pareja", "producto"),
    (CONTRADICHO, "por_valor", "producto"),
    (CONFIRMADO, "por_valor", "campo"),                # cobertura de la foto contra el NDVI
    (NO_VERIFICABLE, "satelite_no_lo_ve", "campo"),
    (SIN_CAMPO, "por_valor", "producto"),              # NDVI sin foto cenital cerca
    (SIN_CAMPO, "sin_pareja", "modelo"),
    (NO_VERIFICABLE, "satelite_no_lo_ve", "modelo"),
    (SIN_CAMPO, "solo_producto", "campo"),
]


def texto_verificacion(p, day_str):
    """Texto canónico de una pregunta de verificación (una parte de tipo "verif")."""
    fecha = day_str[p.d0]
    if p.var.startswith("modelo:"):
        que = "¿El campo confirma lo que da el modelo %s para el lote %s con fecha %s?" % (
            p.var.split(":", 1)[1], p.ent, fecha)
    else:
        v = VAR[p.var]
        if v.grupo == "encuesta":
            que = "¿El satélite confirma lo que anotó el campo sobre %s en el lote %s el día %s?" % (
                v.nombre, p.ent, fecha)
        elif p.ent == CLIMA:
            que = "¿El campo confirma lo que dicen los datos de clima sobre %s en la granja el día %s?" % (
                v.nombre, fecha)
        elif v.grupo == "riego":
            que = "¿El campo confirma lo que dice la bitácora sobre %s del lote %s el día %s?" % (
                v.nombre, p.ent, fecha)
        else:
            que = "¿El campo confirma lo que dice el satélite sobre %s del lote %s en %s del %s?" % (
                v.nombre, p.ent, CAPTA[v.grupo], fecha)
    return "%s %s" % (que, PIDE_ESTADO)


def _si(x):
    return x if isinstance(x, (bool, np.bool_)) else str(x).strip().lower() in ("true", "1", "sí", "si")


def _parejas_json(x, out):
    """Parejas (campo, producto, confirma) de un JSON, en cualquier nivel."""
    if isinstance(x, list):
        for y in x:
            _parejas_json(y, out)
    elif isinstance(x, dict):
        if {"campo", "producto", "confirma"} <= set(x):
            out.append((str(x["campo"]), str(x["producto"]), bool(_si(x["confirma"]))))
        else:
            for y in x.values():
                _parejas_json(y, out)


class ReferenciaVerif:
    """
    Estado de verificación de una parte, con pandas sobre las tablas de origen.

    crudos       tablas de origen (las de datos.leer_crudos)
    granja_dir   de ahí se lee la recta calibrada de la cobertura, si no se pasa `recta`
    fotos_json   parejas del estudio de fotos (por omisión results/granja/veredictos_fotos.json)
    recta        (intercepto, pendiente, error medio absoluto), o None
    """

    def __init__(self, crudos, granja_dir=None, fotos_json=None, recta=None):
        self.R = R = Referencia(crudos)
        vis = crudos["visitas"]
        self.campo_col = VAR[V_CAMPO].col
        cols = ["lote", "estacion", "fecha", self.campo_col, V_PRODUCTO]
        if set(cols) <= set(vis.columns):
            cap = vis[vis.lote.isin(R.lotes)][cols].dropna(subset=[self.campo_col, V_PRODUCTO])
        else:
            cap = pd.DataFrame(columns=cols)
        self.cap = cap.assign(dia=pd.to_datetime(cap.fecha))
        esc = R.s2[["id", "fecha", V_PRODUCTO]].dropna(subset=[V_PRODUCTO])
        self.escenas = {k: g.fecha for k, g in esc.groupby("id")}
        pares = []
        val = crudos.get("validacion")
        if val is not None:
            pares += [(str(c), str(p), bool(_si(x))) for c, p, x in zip(val.campo, val.producto, val.confirma)]
        ruta = fotos_json or FOTOS_JSON
        if os.path.exists(ruta):
            with open(ruta, encoding="utf8") as f:
                _parejas_json(json.load(f), pares)
        self.pares = pd.DataFrame(pares, columns=["campo", "producto", "confirma"])
        self.pares_modelo = pd.DataFrame([(v["producto"], bool(v["confirma"])) for v in GRAFO_BASE["verificaciones"]],
                                         columns=["producto", "confirma"])
        if recta is None and granja_dir is not None and os.path.exists(os.path.join(granja_dir, *V_RECTA)):
            with open(os.path.join(granja_dir, *V_RECTA), encoding="utf8") as f:
                d = json.load(f)
            recta = (d["fc_calibrada"]["intercepto"], d["fc_calibrada"]["pendiente_ndvi"], d["error_calibrada"])
        self.recta = None if recta is None else tuple(float(x) for x in recta)
        campo = {V_CAMPO, self.campo_col}
        self.activa = self.recta is not None and bool(
            self.pares[self.pares.campo.isin(campo) & (self.pares.producto == V_PRODUCTO)].confirma.any())
        self._ruta, self._estado = {}, {}

    @property
    def tolerancia(self):
        """K desviaciones estándar del error de la pareja: K · √(π/2) · error medio absoluto."""
        return V_K_SIGMA * math.sqrt(math.pi / 2) * self.recta[2]

    @staticmethod
    def rol(var):
        if var.startswith("modelo:"):
            return "modelo"
        return "campo" if VAR[var].grupo == "encuesta" else "producto"

    def ruta(self, var):
        """por_valor, solo_producto, satelite_no_lo_ve o sin_pareja. Sale de las parejas, sin mirar fechas."""
        if var not in self._ruta:
            self._ruta[var] = self._calcula_ruta(var)
        return self._ruta[var]

    def _calcula_ruta(self, var):
        if var.startswith("modelo:"):
            nombre = var.split(":", 1)[1]
            nodo = ALIAS_MODELO.get(nombre, nombre)
            if nodo == V_CAMPO and self.activa:
                return "por_valor"                         # la cobertura calibrada es su NDVI
            t = self.pares_modelo[self.pares_modelo.producto == nodo]
        else:
            v = VAR[var]
            nombres = {v.name, v.col} | set(ALIAS_PRODUCTO.get(v.name, ()))
            lado = "campo" if v.grupo == "encuesta" else "producto"
            # las parejas del formulario contra la foto son campo contra campo: no cuentan
            t = self.pares[self.pares[lado].isin(nombres) & ~self.pares.producto.str.startswith("foto")]
        if t.empty:
            return "sin_pareja"
        if not t.confirma.any():
            return "satelite_no_lo_ve"
        return "por_valor" if self.activa and var in (V_CAMPO, V_PRODUCTO) else "solo_producto"

    def _comparables(self, p):
        """Capturas con foto cenital y NDVI de su estación a V_DIAS_DEBIL días o menos de una escena válida."""
        c = self.cap[self.cap.lote == p.ent]
        if p.est:
            c = c[c.estacion == p.est]
        esc = self.escenas.get(p.ent)
        if esc is None:
            return c.iloc[0:0]
        if p.d0 >= 0:
            a, b = self.R.fecha[p.d0], self.R.fecha[p.d1]
            if self.rol(p.var) == "campo":
                c = c[(c.fecha >= a) & (c.fecha <= b)]         # el dato es de campo: sus capturas son las de la ventana
            else:
                esc = esc[(esc >= a) & (esc <= b)]             # el dato es del satélite: sus escenas son las de la ventana
        elif self.rol(p.var) != "campo":
            return c.iloc[0:0]                                 # un dato sin fecha no se empata en el tiempo
        if c.empty or esc.empty:
            return c.iloc[0:0]
        d = pd.to_datetime(esc).to_numpy()
        dias = np.abs((c.dia.to_numpy()[:, None] - d[None, :]) / np.timedelta64(1, "D")).min(axis=1)
        c = c.assign(dias=dias)
        return c[c.dias <= V_DIAS_DEBIL]

    def estado(self, p):
        """(estado, nivel) de una parte: nivel es valor, producto o ninguno."""
        key = (p.ent, p.var, p.d0, p.d1, p.est)
        if key not in self._estado:
            self._estado[key] = self._calcula_estado(p)
        return self._estado[key]

    def _calcula_estado(self, p):
        ruta = self.ruta(p.var)
        if ruta == "sin_pareja":
            return SIN_CAMPO, "ninguno"
        if ruta == "satelite_no_lo_ve":
            return NO_VERIFICABLE, "ninguno"
        if ruta == "solo_producto":
            return SIN_CAMPO, "producto"
        c = self._comparables(p)
        if c.empty:
            return SIN_CAMPO, "producto"
        c = c[c.dias <= (V_DIAS_PRINCIPAL if (c.dias <= V_DIAS_PRINCIPAL).any() else V_DIAS_DEBIL)]
        a, b, _ = self.recta
        c = c.assign(sat=(a + b * c[V_PRODUCTO]).clip(0.0, 1.0))
        est = c.groupby("estacion")[["sat", self.campo_col]].mean()        # cada estación pesa lo mismo
        dif = float(est.sat.mean() - est[self.campo_col].mean())
        return (CONFIRMADO if abs(dif) <= self.tolerancia else CONTRADICHO), "valor"

    def combinado(self, parts):
        """Estado de una respuesta con varias partes (regla 7 de la sección 13.1)."""
        es = [self.estado(p)[0] for p in parts]
        if CONTRADICHO in es:
            return CONTRADICHO
        if all(e == CONFIRMADO for e in es):
            return CONFIRMADO
        if all(e == NO_VERIFICABLE for e in es):
            return NO_VERIFICABLE
        return SIN_CAMPO


def generar_verificacion(casos, ref, semilla=SEMILLA_DISENO, por_familia=10, excluir=(), prefijo="gd"):
    """
    Preguntas de la familia verificacion.

    casos   lista de (lote o None, variable, fecha) con datos: la de Verificador.casos()
    ref     ReferenciaVerif: de ahí sale la respuesta

    El reparto sigue PLAN_VERIF. A diferencia de las demás familias, aquí el generador sí mira el estado de
    referencia: sin eso casi todas las preguntas darían `sin_campo`. Dentro de cada lugar del plan elige al azar
    (con la semilla) la variable y luego el caso. No repite casi el mismo caso: en una semilla no hay dos
    preguntas con la misma variable y el mismo estado, ni dos con el mismo lote y la misma fecha.
    """
    R = ref.R
    rng = random.Random("%s:%s" % (semilla, "verificacion"))
    por_var = {}
    for lote, var, fecha in casos:
        if fecha in R.idx:
            por_var.setdefault(var, []).append((lote or CLIMA, fecha))
    grupos = {}
    for var in sorted(por_var):
        grupos.setdefault((ref.ruta(var), ref.rol(var)), []).append(var)
    vistas, qs = set(excluir), []
    var_estado, lote_fecha = set(), set()
    sin_salida = 0
    k = 0
    while len(qs) < por_familia and sin_salida < len(PLAN_VERIF):
        estado, ruta, rol = PLAN_VERIF[k % len(PLAN_VERIF)]
        k += 1
        elegido = None
        variables = [v for v in grupos.get((ruta, rol), []) if (v, estado) not in var_estado]
        rng.shuffle(variables)
        for var in variables:
            cand = sorted(set(por_var[var]))
            rng.shuffle(cand)
            for lote, fecha in cand:
                p = Parte(lote, var, R.idx[fecha], R.idx[fecha], "verif")
                if (lote, fecha) in lote_fecha or clave("value", [p]) in vistas:
                    continue
                if ref.estado(p)[0] == estado:
                    elegido = p
                    break
            if elegido is not None:
                break
        if elegido is None:
            sin_salida += 1
            continue
        sin_salida = 0
        vistas.add(clave("value", [elegido]))
        var_estado.add((elegido.var, estado))
        lote_fecha.add((elegido.ent, R.fecha[elegido.d0]))
        qs.append(Pregunta("%s_verificacion_%02d" % (prefijo, len(qs)), "verificacion", "value", [elegido],
                           texto_verificacion(elegido, R.fecha), "estado", estado, None, None,
                           {"ruta": ruta, "rol": rol, "nivel": ref.estado(elegido)[1]}))
    return qs


# ----------------------------------------------------------------------
# calificación
# ----------------------------------------------------------------------
def _igual(a, b, tol):
    if isinstance(b, dict):
        if not isinstance(a, dict):
            return False
        aa = {str(k).strip().lower(): v for k, v in a.items()}
        bb = {str(k).lower(): v for k, v in b.items()}
        tt = {str(k).lower(): v for k, v in tol.items()} if isinstance(tol, dict) else {}
        return set(aa) == set(bb) and all(_igual(aa[k], bb[k], tt.get(k, tol if not isinstance(tol, dict) else None))
                                          for k in bb)
    if isinstance(b, str):
        return str(a).strip().lower() == b.lower()
    return abs(float(a) - float(b)) <= (tol or 0.0) + 1e-9


def calificar(q, pred):
    """Devuelve (correcta, completitud). Misma regla que ctxopt.queries.grade. Una respuesta de varias llaves
    (tabla, rango, estados, varias) es correcta si trae las mismas llaves y cada valor es correcto (q.tol es un
    dict con la tolerancia de cada llave)."""
    if pred is None:
        return False, 0.0
    if q.kind == "lote" and isinstance(pred, dict):
        pred = pred.get("lote")                   # un ranking entrega el lote con su valor (sección 18)
        if pred is None:
            return False, 0.0
    try:
        if q.kind in DICT:
            if not isinstance(pred, dict):
                return False, 0.0
            p = {str(k).strip().lower(): v for k, v in pred.items()}
            a = {str(k).lower(): v for k, v in q.answer.items()}
            tol = {str(k).lower(): v for k, v in (q.tol or {}).items()}
            ok = set(p) == set(a) and all(_igual(p[k], a[k], tol.get(k)) for k in a)
            return bool(ok), float(ok)
        if q.kind == "num":
            ok = abs(float(pred) - q.answer) <= q.tol + 1e-9
        elif q.kind == "fecha":
            ok = str(pred).strip() in (q.accept or [q.answer])
        else:
            ok = str(pred).strip().lower() == str(q.answer).lower()
        return bool(ok), float(ok)
    except (TypeError, ValueError, AttributeError):
        return False, 0.0
