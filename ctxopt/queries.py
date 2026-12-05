# -*- coding: utf-8 -*-
"""
Preguntas fijas con respuesta de referencia exacta, calculada con pandas/numpy
directamente sobre los CSV (sin pasar por el arbol ni por el texto del contexto).

Cada pregunta tiene una o varias partes (Part). Una parte dice que dato se pide:
compartimento, variable, ventana de dias [d0, d1] y tipo de estadistica. La operacion
op combina las partes: value (una parte), ratio (parte 0 / parte 1), argmax y argmin
(compartimento de la parte con mayor o menor valor).

generate()      10 familias del Midterm 1 (conjunto de estres, sin cambios).
generate_econ() 5 familias ancladas a la ganancia neta del reto (conjunto principal,
                criterio en docs/criterio_preguntas.md), con referencias de OracleEcon.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import economics as E
from .data import ALL_COMPS, COMPARTMENTS, EXTERIOR, VAR

PART_KINDS = ["day_max", "day_min", "day_mean", "hours_above", "time_max",
              "week_mean", "week_sum", "argmax_day", "last", "period_max", "period_min",
              "period_sum", "period_mean", "hours_outside", "hours_below"]
OPS = ["value", "ratio", "argmax", "argmin"]
FAMILIES = ["costo", "produccion", "eficiencia", "horas_rango", "ranking"]


@dataclass
class Part:
    comp: str
    var: str
    d0: int
    d1: int
    kind: str
    thr: float = None
    key: str = None          # nombre del campo en respuestas de varias partes
    thr2: float = None       # limite superior del rango (hours_outside)


@dataclass
class Query:
    qid: str
    qtype: str
    text: str
    parts: list
    kind: str               # num | time | date | comp | multi
    answer: object          # valor de referencia
    accept: object = None   # conjunto aceptable (horas, fechas) o tolerancias
    tol: object = None
    meta: dict = field(default_factory=dict)
    op: str = "value"
    family: str = None       # familia del conjunto principal (None en el de estres)

    @property
    def fmt(self):
        if self.kind == "multi":
            return "{" + ", ".join('"%s": <número>' % k for k in self.answer) + "}"
        return FORMAT[self.kind]

    @property
    def keys(self):
        return list(self.answer) if self.kind == "multi" else None

    def to_json(self):
        d = {"qid": self.qid, "qtype": self.qtype, "text": self.text, "kind": self.kind,
             "answer": self.answer, "accept": self.accept, "tol": self.tol,
             "parts": [{k: v for k, v in p.__dict__.items() if k != "thr2" or v is not None} for p in self.parts]}
        if self.family:
            d.update(op=self.op, family=self.family)
        return d


FORMAT = {
    "num": '{"respuesta": <número>}',
    "time": '{"respuesta": "HH:MM"}',
    "date": '{"respuesta": "AAAA-MM-DD"}',
    "comp": '{"respuesta": "<nombre del compartimento>"}',
}


# ----------------------------------------------------------------------
# referencias exactas
# ----------------------------------------------------------------------
class Oracle:
    """Calcula estadisticas exactas desde el Dataset."""

    def __init__(self, ds):
        self.ds = ds
        self.nd = len(ds.days)
        self.day_str = [d.strftime("%Y-%m-%d") for d in ds.days]
        self._five = {}

    def five(self, comp, var):
        k = (comp, var)
        if k not in self._five:
            # precision nominal del sensor (la del CSV; el clima exterior trae ruido de punto flotante)
            a = self.ds.five[comp][var].values.astype(float).reshape(self.nd, 288)
            self._five[k] = np.round(a, VAR[var].dec)
        return self._five[k]

    def daily(self, comp, var):
        v = VAR[var]
        if v.freq == "dia":
            return self.ds.daily[comp][var].values.astype(float)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return np.nanmean(self.five(comp, var), axis=1)

    def stat(self, p):
        a = self.five(p.comp, p.var)[p.d0:p.d1 + 1].ravel() if VAR[p.var].freq == "5min" else None
        if p.kind == "day_max":
            return float(np.nanmax(a))
        if p.kind == "day_min":
            return float(np.nanmin(a))
        if p.kind == "day_mean":
            return float(np.nanmean(a)) if a is not None else float(self.daily(p.comp, p.var)[p.d0])
        if p.kind == "hours_above":
            return float((a > p.thr).sum() * 5 / 60)
        if p.kind == "time_max":
            m = np.nanmax(a)
            idx = np.flatnonzero(a == m)
            return ["%02d:%02d" % (i * 5 // 60, i * 5 % 60) for i in idx]
        if p.kind == "week_mean":
            return float(np.nanmean(a))
        if p.kind == "week_sum":
            return float(np.nansum(self.daily(p.comp, p.var)[p.d0:p.d1 + 1]))
        if p.kind == "argmax_day":
            d = self.daily(p.comp, p.var)[p.d0:p.d1 + 1]
            return d
        if p.kind in ("period_max", "period_min"):   # maximo o minimo de un periodo de varios dias
            a = self.five(p.comp, p.var)[p.d0:p.d1 + 1] if VAR[p.var].freq == "5min" else \
                self.daily(p.comp, p.var)[p.d0:p.d1 + 1]
            return float(np.nanmax(a) if p.kind == "period_max" else np.nanmin(a))
        if p.kind == "last":                     # ultimo valor registrado en la ventana
            i = self.last_index(p)
            return float("nan") if i is None else float(self._last_series(p)[i])
        raise ValueError(p.kind)

    def _last_series(self, p):
        if VAR[p.var].freq == "5min":
            return self.five(p.comp, p.var)[p.d0:p.d1 + 1].ravel()
        return self.daily(p.comp, p.var)[p.d0:p.d1 + 1]

    def last_index(self, p):
        """Posicion del ultimo valor finito de la ventana (en pasos de 5 min o de un dia) o None."""
        ok = np.flatnonzero(np.isfinite(self._last_series(p)))
        return int(ok[-1]) if len(ok) else None

    def last_when(self, p):
        """Fecha y hora del ultimo valor registrado ("AAAA-MM-DD HH:MM", o solo la fecha si es diaria)."""
        i = self.last_index(p)
        if i is None:
            return None
        if VAR[p.var].freq == "5min":
            d, k = divmod(i, 288)
            return "%s %02d:%02d" % (self.day_str[p.d0 + d], k * 5 // 60, k * 5 % 60)
        return self.day_str[p.d0 + i]


def num_tol(var, x, rel):
    step = 10.0 ** (-VAR[var].dec)
    return max(step, rel * abs(x))


# ----------------------------------------------------------------------
# generador determinista
# ----------------------------------------------------------------------
def _comp_phrase(comp):
    return "en el exterior" if comp == EXTERIOR else "en el compartimento %s" % comp


def generate(ds, per_type=6, seed=2038):
    rng = np.random.RandomState(seed)
    O = Oracle(ds)
    nd = O.nd
    S = O.day_str
    weeks_full = [i for i in range(nd - 6) if ds.days[i].weekday() == 0]
    out = []

    def pick_day():
        return int(rng.randint(7, nd - 7))

    def pick_comp():
        return COMPARTMENTS[rng.randint(len(COMPARTMENTS))]

    def add(qtype, text, parts, kind, answer, accept=None, tol=None, **meta):
        q = Query("%s_%02d" % (qtype, sum(1 for x in out if x.qtype == qtype) + 1),
                  qtype, text, parts, kind, answer, accept, tol, meta)
        out.append(q)

    # 1) maximo / minimo de un dia
    pool = [("Tair", "day_max"), ("CO2air", "day_max"), ("PipeLow", "day_max"), ("Rhair", "day_min")]
    for k in range(per_type):
        var, kind = pool[k % len(pool)]
        comp, d = pick_comp(), pick_day()
        p = Part(comp, var, d, d, kind)
        ref = O.stat(p)
        word = "máximo" if kind == "day_max" else "mínimo"
        add("max_dia", "¿Cuál fue el valor %s de %s (%s) %s el día %s?" % (
            word, VAR[var].desc, var, _comp_phrase(comp), S[d]), [p], "num", ref, tol=num_tol(var, ref, 0.01))

    # 2) promedio semanal
    pool = ["Tair", "CO2air", "Rhair", "HumDef"]
    for k in range(per_type):
        var, comp = pool[k % len(pool)], pick_comp()
        w = weeks_full[rng.randint(1, len(weeks_full) - 1)]
        p = Part(comp, var, w, w + 6, "week_mean")
        ref = O.stat(p)
        add("media_semana", "¿Cuál fue el promedio de %s (%s) %s durante la semana del %s al %s?" % (
            VAR[var].desc, var, _comp_phrase(comp), S[w], S[w + 6]), [p], "num", ref, tol=num_tol(var, ref, 0.01))

    # 3) horas por encima de un umbral
    pool = [("Rhair", 5.0), ("Tair", 0.5), ("CO2air", 50.0)]
    for k in range(per_type):
        var, step = pool[k % len(pool)]
        while True:
            comp, d = pick_comp(), pick_day()
            a = O.five(comp, var)[d]
            thr = round(np.nanpercentile(a, 55 + 10 * rng.rand()) / step) * step
            p = Part(comp, var, d, d, "hours_above", thr=float(thr))
            ref = O.stat(p)
            if 3 <= ref <= 21:
                break
        thr_s = ("%d" % thr) if VAR[var].dec == 0 or float(thr).is_integer() else ("%.1f" % thr)
        add("horas_umbral", "¿Cuántas horas estuvo %s (%s) por encima de %s %s %s el día %s?" % (
            VAR[var].desc, var, thr_s, VAR[var].unit, _comp_phrase(comp), S[d]), [p], "num", ref,
            tol=max(0.5, 0.1 * ref))

    # 4) hora del maximo
    pool = [("Tair", None), ("Iglob", EXTERIOR), ("Tout", EXTERIOR)]
    for k in range(per_type):
        var, fixed = pool[k % len(pool)]
        while True:
            comp, d = (fixed or pick_comp()), pick_day()
            p = Part(comp, var, d, d, "time_max")
            times = O.stat(p)
            if len(times) <= 6:        # maximo bien definido
                break
        add("hora_max", "¿A qué hora se registró el valor máximo de %s (%s) %s el día %s?" % (
            VAR[var].desc, var, _comp_phrase(comp), S[d]), [p], "time", times[0], accept=times, tol=60)

    # 5) dia de la semana con el mayor valor
    pool = ["Heat_cons", "ElecHigh", "Irr", "Tair"]
    for k in range(per_type):
        var = pool[k % len(pool)]
        while True:
            comp = pick_comp()
            w = weeks_full[rng.randint(1, len(weeks_full) - 1)]
            p = Part(comp, var, w, w + 6, "argmax_day")
            vals = O.stat(p)
            if np.isfinite(vals).all() and np.nanmax(vals) > 0:
                break
        dec = VAR[var].dec + (1 if VAR[var].freq == "5min" else 0)
        top = np.nanmax(vals)
        acc = [S[w + i] for i in range(7) if vals[i] >= top - 0.5 * 10.0 ** (-dec)]
        what = ("el mayor promedio diario de %s (%s)" if VAR[var].freq == "5min" else "el mayor valor de %s (%s)") % (
            VAR[var].desc, var)
        add("dia_max_semana", "En la semana del %s al %s, ¿qué día tuvo %s %s?" % (
            S[w], S[w + 6], what, _comp_phrase(comp)), [p], "date", acc[0], accept=acc)

    # 6) comparar dos compartimentos
    pool = ["Tair", "CO2air", "Rhair"]
    for k in range(per_type):
        var = pool[k % len(pool)]
        while True:
            c1, c2 = [COMPARTMENTS[i] for i in rng.choice(len(COMPARTMENTS), 2, replace=False)]
            d = pick_day()
            m1 = O.stat(Part(c1, var, d, d, "day_mean"))
            m2 = O.stat(Part(c2, var, d, d, "day_mean"))
            if abs(m1 - m2) >= max(2 * 10.0 ** (-VAR[var].dec), 0.005 * abs(m1)):
                break
        parts = [Part(c1, var, d, d, "day_mean"), Part(c2, var, d, d, "day_mean")]
        add("comparar", "El día %s, ¿qué compartimento tuvo el mayor promedio diario de %s (%s): %s o %s?" % (
            S[d], VAR[var].desc, var, c1, c2), parts, "comp", c1 if m1 > m2 else c2, means=[m1, m2])

    # 7) perfil de un dia (tres partes)
    for k in range(per_type):
        comp, d = pick_comp(), pick_day()
        parts = [Part(comp, v, d, d, "day_mean", key=v) for v in ["Tair", "Rhair", "CO2air"]]
        ref = {p.key: O.stat(p) for p in parts}
        add("perfil_dia", "Para el compartimento %s el día %s, da el promedio diario de la temperatura del aire "
                          "(Tair), de la humedad relativa del aire (Rhair) y de la concentración de CO2 (CO2air)." % (
            comp, S[d]), parts, "multi", ref, tol={k_: num_tol(k_, v_, 0.01) for k_, v_ in ref.items()})

    # 8) suma semanal de un consumo
    pool = ["Irr", "Heat_cons", "Drain", "ElecHigh"]
    for k in range(per_type):
        var, comp = pool[k % len(pool)], pick_comp()
        w = weeks_full[rng.randint(1, len(weeks_full) - 1)]
        p = Part(comp, var, w, w + 6, "week_sum")
        ref = O.stat(p)
        add("suma_semana", "¿Cuánto sumó %s (%s) %s durante la semana del %s al %s? (en %s)" % (
            VAR[var].desc, var, _comp_phrase(comp), S[w], S[w + 6], VAR[var].unit.replace(" por día", "")),
            [p], "num", ref, tol=num_tol(var, ref, 0.02))
    # 9) maximo de un dia en los seis compartimentos (seis partes)
    pool = ["Tair", "CO2air", "Tair"]
    for k in range(per_type):
        var, d = pool[k % len(pool)], pick_day()
        parts = [Part(c, var, d, d, "day_max", key=c) for c in COMPARTMENTS]
        ref = {p.key: O.stat(p) for p in parts}
        add("max_comps", "El día %s, ¿cuál fue el valor máximo de %s (%s) en cada uno de los seis compartimentos "
                         "(%s)?" % (S[d], VAR[var].desc, var, ", ".join(COMPARTMENTS)), parts, "multi", ref,
            tol={k_: num_tol(var, v_, 0.01) for k_, v_ in ref.items()})

    # 10) resumen semanal de un compartimento (cinco partes)
    spec = [("Tair", "week_mean"), ("Rhair", "week_mean"), ("CO2air", "week_mean"),
            ("Heat_cons", "week_sum"), ("Irr", "week_sum")]
    for k in range(per_type):
        comp = pick_comp()
        w = weeks_full[rng.randint(1, len(weeks_full) - 1)]
        parts = [Part(comp, v, w, w + 6, kd, key=v) for v, kd in spec]
        ref = {p.key: O.stat(p) for p in parts}
        add("resumen_semana", "Para el compartimento %s en la semana del %s al %s, da el promedio semanal de la "
                              "temperatura del aire (Tair), de la humedad relativa (Rhair) y del CO2 (CO2air), y la "
                              "suma semanal del consumo de calefacción (Heat_cons) y del agua de riego (Irr)." % (
            comp, S[w], S[w + 6]), parts, "multi", ref,
            tol={p.key: num_tol(p.var, ref[p.key], 0.02 if p.kind == "week_sum" else 0.01) for p in parts})
    return out


# ----------------------------------------------------------------------
# referencias economicas (conjunto principal)
# ----------------------------------------------------------------------
class OracleEcon(Oracle):
    """
    Referencias del conjunto principal calculadas con pandas desde las columnas crudas
    (Resources, Production corregida, CropParameters, TomQuality) y las tarifas de
    economics.py. No usa las columnas derivadas de data.py: las pruebas comparan ambos caminos.
    """

    def __init__(self, ds):
        assert ds.econ, "OracleEcon necesita data.load(..., econ=True)"
        super().__init__(ds)
        self.days = ds.days
        self._ser = {}
        prices = pd.DataFrame(E.PRICE_TABLE, columns=["date", "p10", "p6"])
        prices["date"] = pd.to_datetime(prices["date"]).astype("datetime64[ns]")
        self.prices = prices

    def _harvest(self, comp):
        """Ingreso por cosecha: precio del periodo y Brix del ultimo analisis (merge_asof)."""
        aux = self.ds.aux[comp]
        h = aux["production"].fillna(0.0).reset_index()
        h.columns = ["date", "ProdA", "ProdB"]
        h["date"] = h["date"].astype("datetime64[ns]")
        h = h[(h["ProdA"] + h["ProdB"]) > 0].sort_values("date")
        h = pd.merge_asof(h, self.prices, on="date", direction="backward")
        q = aux["tss"].rename("brix").rename_axis("date").reset_index().sort_values("date")
        q["date"] = q["date"].astype("datetime64[ns]")
        h = pd.merge_asof(h, q, on="date", direction="backward")
        h["brix"] = h["brix"].fillna(q["brix"].iloc[0])
        f = (h["brix"].clip(E.BRIX_LO, E.BRIX_HI) - E.BRIX_LO) / (E.BRIX_HI - E.BRIX_LO)
        h["price"] = h["p6"] + (h["p10"] - h["p6"]) * f
        h["income"] = h["ProdA"] * h["price"] + h["ProdB"] * h["price"] * E.CLASS_B
        return h.set_index("date")

    def series(self, comp, var):
        """Serie diaria (pd.Series indexada por dia) de una variable diaria o derivada."""
        k = (comp, var)
        if k in self._ser:
            return self._ser[k]
        raw = self.ds.daily[comp]
        D = self.days
        if var in ("ProdA", "ProdB"):
            s = self._harvest(comp)[var].reindex(D, fill_value=0.0)
        elif var == "ProdTot":
            s = self.series(comp, "ProdA") + self.series(comp, "ProdB")
        elif var == "ElecTot":
            s = raw["ElecHigh"] + raw["ElecLow"]
        elif var == "CostHeat":
            s = raw["Heat_cons"] * E.HEAT
        elif var == "CostElec":
            s = raw["ElecHigh"] * E.ELEC_PEAK + raw["ElecLow"] * E.ELEC_OFFPEAK
        elif var == "CostCO2":
            cum = raw["CO2_cons"].fillna(0.0).cumsum()
            cost = E.CO2_LOW * cum.clip(upper=E.CO2_TIER) + E.CO2_HIGH * (cum - E.CO2_TIER).clip(lower=0.0)
            s = cost.diff().fillna(cost.iloc[0])
        elif var == "CostLabor":
            st = self.ds.aux[comp]["stems"].rename("stems").rename_axis("date").reset_index()
            st["date"] = st["date"].astype("datetime64[ns]")
            d = pd.merge_asof(pd.DataFrame({"date": D.astype("datetime64[ns]")}), st, on="date",
                              direction="backward")
            s = E.LABOR * d.set_index("date")["stems"].fillna(st["stems"].iloc[0])
        elif var == "Income":
            s = self._harvest(comp)["income"].reindex(D, fill_value=0.0)
        elif var == "Profit":
            s = self.series(comp, "Income") - sum(self.series(comp, c) for c in
                                                  ("CostHeat", "CostElec", "CostCO2", "CostLabor"))
            s = s.copy()
            s.iloc[0] -= E.PLANT * self.ds.aux[comp]["plants"]
        elif var in ("TairFuera", "RhFuera"):
            base = {v: k_ for k_, v in E.BAND_VAR.items()}[var]
            lo, hi = E.BANDS[base]
            s = pd.Series(self.hours_per_day(comp, base, "hours_outside", lo, hi), index=D)
        else:
            s = raw[var]
        s = pd.Series(np.asarray(s, dtype=float), index=D)
        self._ser[k] = s
        return s

    def hours_per_day(self, comp, var, kind, thr, thr2=None):
        a = self.five(comp, var)
        if kind == "hours_outside":
            m = (a < thr) | (a > thr2)
        elif kind == "hours_below":
            m = a < thr
        else:
            m = a > thr
        return np.where(np.isfinite(a).any(axis=1), m.sum(axis=1) * 5.0 / 60.0, np.nan)

    def stat(self, p):
        if p.kind in ("period_sum", "period_mean"):
            w = self.series(p.comp, p.var).iloc[p.d0:p.d1 + 1]
            return float(w.sum() if p.kind == "period_sum" else w.mean())
        if p.kind in ("period_max", "period_min") and VAR[p.var].freq == "dia":
            w = self.series(p.comp, p.var).iloc[p.d0:p.d1 + 1]
            return float(w.max() if p.kind == "period_max" else w.min())
        if p.kind in ("hours_outside", "hours_below") or (p.kind == "hours_above" and p.d1 > p.d0):
            return float(np.nansum(self.hours_per_day(p.comp, p.var, p.kind, p.thr, p.thr2)[p.d0:p.d1 + 1]))
        return super().stat(p)

    def answer(self, op, parts):
        vals = [self.stat(p) for p in parts]
        if op == "value":
            return vals[0]
        if op == "ratio":
            return vals[0] / vals[1]
        k = int(np.argmax(vals) if op == "argmax" else np.argmin(vals))
        return parts[k].comp
    


def period_tol(var, x, rel=0.02):
    return max(rel * abs(x), 2 * 10.0 ** (-VAR[var].dec))


# ventanas canonicas
MONTHS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
          "octubre", "noviembre", "diciembre"]


def windows(ds):
    """Ventanas del conjunto principal: dias, semanas completas (lunes a domingo), meses y temporada."""
    D = ds.days
    nd = len(D)
    weeks = [i for i in range(nd - 6) if D[i].weekday() == 0]
    months = []
    for (y, m), idx in pd.Series(range(nd), index=D).groupby([D.year, D.month]):
        months.append((int(y), int(m), int(idx.iloc[0]), int(idx.iloc[-1])))
    return weeks, months, (0, nd - 1)


def window_text(ds, d0, d1):
    """Frase canonica de una ventana."""
    D = ds.days
    S = [d.strftime("%Y-%m-%d") for d in D]
    nd = len(D)
    if d0 == d1:
        return "el día %s" % S[d0]
    if d0 == 0 and d1 == nd - 1:
        return "durante toda la temporada (del %s al %s)" % (S[0], S[-1])
    a, b = D[d0], D[d1]
    if a.weekday() == 0 and d1 - d0 == 6:
        return "durante la semana del %s al %s" % (S[d0], S[d1])
    if a.day == 1 and a.month == b.month and (d1 == nd - 1 or D[d1 + 1].month != b.month):
        return "durante el mes de %s de %d" % (MONTHS[a.month - 1], a.year)
    return "del %s al %s" % (S[d0], S[d1])


COST_NOUN = {"CostHeat": "la calefacción", "CostElec": "la electricidad de iluminación", "CostCO2": "el CO2",
             "CostLabor": "la mano de obra"}
PROD_NOUN = {"ProdA": "tomate clase A", "ProdB": "tomate clase B", "ProdTot": "tomate en total (clase A más clase B)"}
RANK_NOUN = {
    "Profit": "la mayor ganancia neta", "Income": "el mayor ingreso por venta de tomate",
    "ProdA": "la mayor cosecha de tomate clase A", "ProdTot": "la mayor cosecha total de tomate (clase A más clase B)",
    "CostHeat": "el menor costo de calefacción", "CostElec": "el menor costo de electricidad de iluminación",
    "CostCO2": "el menor costo de CO2", "ElecTot": "el menor consumo de electricidad de iluminación",
}
HOURS_NOUN = {"Tair": "la temperatura del aire", "Rhair": "la humedad relativa del aire"}
CONS_TEXT = {   # consumo (no costo): frase y unidad
    "Heat_cons": ("el consumo de energía de calefacción", "MJ/m2"),
    "ElecTot": ("el consumo total de electricidad de iluminación (horas pico más valle)", "kWh/m2"),
    "ElecHigh": ("el consumo de electricidad de iluminación en horas pico (07:00 a 23:00)", "kWh/m2"),
    "ElecLow": ("el consumo de electricidad de iluminación en horas valle (23:00 a 07:00)", "kWh/m2"),
    "CO2_cons": ("el consumo de CO2", "kg/m2"),
}


def canonical_text(ds, op, parts):
    """Texto canonico de un marco (op, partes) del conjunto principal."""
    p = parts[0]
    win = window_text(ds, p.d0, p.d1)
    comp = "en el compartimento %s" % p.comp
    if op in ("argmax", "argmin"):
        return "¿Qué compartimento tuvo %s %s?" % (RANK_NOUN[p.var], win)
    if op == "ratio":
        den = "MJ de calefacción" if parts[1].var == "Heat_cons" else "kWh de electricidad de iluminación"
        unit = "kg/MJ" if parts[1].var == "Heat_cons" else "kg/kWh"
        return ("¿Cuántos kg de tomate (clase A más clase B) se cosecharon por cada %s %s %s? Responde en %s."
                % (den, comp, win, unit))
    if p.kind == "hours_outside":
        u = "°C" if p.var == "Tair" else "%"
        return "¿Cuántas horas estuvo %s fuera del rango de %g a %g %s %s %s?" % (
            HOURS_NOUN[p.var], p.thr, p.thr2, u, comp, win)
    if p.kind in ("hours_above", "hours_below"):
        u = "°C" if p.var == "Tair" else "%"
        rel = "por encima de" if p.kind == "hours_above" else "por debajo de"
        return "¿Cuántas horas estuvo %s %s %g %s %s %s?" % (HOURS_NOUN[p.var], rel, p.thr, u, comp, win)
    if p.kind == "period_mean":
        if p.var in COST_NOUN:
            return ("¿Cuál fue el costo promedio diario de %s %s %s? Responde en €/m2 por día." % (
                COST_NOUN[p.var], comp, win)).replace(" de el ", " del ")
        phrase, unit = CONS_TEXT[p.var]
        return "¿Cuál fue en promedio por día %s %s %s? Responde en %s por día." % (phrase, comp, win, unit)
    if p.var in CONS_TEXT:
        phrase, unit = CONS_TEXT[p.var]
        return "¿Cuánto fue %s %s %s? Responde en %s." % (phrase, comp, win, unit)
    if p.var in COST_NOUN:
        return "¿Cuánto costó %s %s %s? Responde en €/m2." % (COST_NOUN[p.var], comp, win)
    if p.var in PROD_NOUN:
        return "¿Cuántos kg/m2 de %s se cosecharon %s %s?" % (PROD_NOUN[p.var], comp, win)
    if p.var == "Income":
        return "¿Cuál fue el ingreso por venta de tomate del compartimento %s %s? Responde en €/m2." % (p.comp, win)
    if p.var == "Profit":
        return "¿Cuál fue la ganancia neta del compartimento %s %s? Responde en €/m2." % (p.comp, win)
    raise ValueError((op, p))


def make_query(O, qid, family, op, parts, text=None):
    """Query del conjunto principal con referencia y tolerancia de OracleEcon."""
    ans = O.answer(op, parts)
    p = parts[0]
    if op in ("argmax", "argmin"):
        vals = [O.stat(x) for x in parts]
        return Query(qid, family, text or canonical_text(O.ds, op, parts), parts, "comp", ans,
                     meta={"values": dict(zip([x.comp for x in parts], vals))}, op=op, family=family)
    if op == "ratio":
        tol = 0.02 * abs(ans)
    elif p.kind in HOUR_KINDS_ECON:
        tol = max(0.5, 0.1 * abs(ans))
    else:
        tol = period_tol(p.var, ans)
    return Query(qid, family, text or canonical_text(O.ds, op, parts), parts, "num", ans, tol=tol, op=op,
                 family=family)


HOUR_KINDS_ECON = ("hours_outside", "hours_below", "hours_above")


def generate_econ(ds, per_family=8, seed=2039):
    """Conjunto principal: 5 familias x per_family preguntas, semilla fija."""
    rng = np.random.RandomState(seed)
    O = OracleEcon(ds)
    weeks, months, season = windows(ds)
    nd = len(ds.days)
    full_months = [m for m in months if m[3] - m[2] >= 27]            # sin el diciembre parcial
    harvest_months = [m for m in full_months if (m[0], m[1]) >= (2020, 3)]   # marzo a mayo: cosecha todo el mes
    out = []
    comp_cycle = list(rng.permutation(COMPARTMENTS)) * 10

    def comp_at(k):
        return comp_cycle[k]

    def add(family, op, parts):
        qid = "%s_%02d" % (family, sum(1 for x in out if x.family == family) + 1)
        out.append(make_query(O, qid, family, op, parts))

    def win(kind, pool_weeks=None):
        if kind == "week":
            w = (pool_weeks or weeks)[rng.randint(len(pool_weeks or weeks))]
            return w, w + 6
        if kind == "month":
            m = full_months[rng.randint(len(full_months))]
            return m[2], m[3]
        if kind == "hmonth":
            m = harvest_months[rng.randint(len(harvest_months))]
            return m[2], m[3]
        return season

    # 1) costo de un recurso en un periodo
    cvars = ["CostHeat", "CostElec", "CostCO2", "CostLabor"]
    cwins = ["week", "month", "season", "week", "month", "week", "season", "month"]
    for k in range(per_family):
        d0, d1 = win(cwins[k % len(cwins)])
        add("costo", "value", [Part(comp_at(k), cvars[k % 4], d0, d1, "period_sum")])

    # 2) produccion e ingreso (semanas con cosecha; la ganancia neta solo en la temporada)
    hweeks = [w for w in weeks if ds.days[w] >= pd.Timestamp("2020-02-24")]
    spec = [("ProdA", "week"), ("ProdA", "hmonth"), ("ProdTot", "hmonth"), ("ProdB", "season"),
            ("Income", "hmonth"), ("Income", "season"), ("Profit", "season"), ("Income", "week")]
    for k in range(per_family):
        var, wk = spec[k % len(spec)]
        comp = comp_at(k + 3)
        if var == "ProdB":
            withb = [c for c in COMPARTMENTS if O.series(c, "ProdB").sum() > 0.3]
            comp = withb[k % len(withb)]
        d0, d1 = win(wk, hweeks)
        add("produccion", "value", [Part(comp, var, d0, d1, "period_sum")])

    # 3) eficiencia: kg de tomate por MJ de calefaccion o por kWh de iluminacion
    for k in range(per_family):
        den = "Heat_cons" if k % 2 == 0 else "ElecTot"
        d0, d1 = season if k % 4 in (2, 3) else win("hmonth")
        comp = comp_at(k + 1)
        add("eficiencia", "ratio", [Part(comp, "ProdTot", d0, d1, "period_sum"),
                                    Part(comp, den, d0, d1, "period_sum")])

    # 4) horas fuera del rango agronomico (dia o semana)
    for k in range(per_family):
        var = "Tair" if k % 2 == 0 else "Rhair"
        lo, hi = E.BANDS[var]
        while True:
            comp = COMPARTMENTS[rng.randint(len(COMPARTMENTS))]
            if k % 8 in (5, 6, 7):
                d0, d1 = win("week")
                p = Part(comp, var, d0, d1, "hours_outside", thr=lo, thr2=hi)
                if 3 <= O.stat(p) <= 100:
                    break
            else:
                d0 = d1 = int(rng.randint(7, nd - 7))
                p = Part(comp, var, d0, d1, "hours_outside", thr=lo, thr2=hi)
                if 1 <= O.stat(p) <= 20:
                    break
        add("horas_rango", "value", [p])

    # 5) ranking entre compartimentos (primer lugar gana por al menos 1 %)
    spec = [("Profit", "season", "argmax"), ("CostElec", "month", "argmin"), ("Income", "season", "argmax"),
            ("CostHeat", "month", "argmin"), ("ProdTot", "hmonth", "argmax"), ("ElecTot", "season", "argmin"),
            ("ProdA", "hmonth", "argmax"), ("CostCO2", "month", "argmin")]
    for k in range(per_family):
        var, wk, op = spec[k % len(spec)]
        for _ in range(50):
            d0, d1 = win(wk)
            parts = [Part(c, var, d0, d1, "period_sum") for c in COMPARTMENTS]
            v = np.sort([O.stat(p) for p in parts])
            first, second = (v[-1], v[-2]) if op == "argmax" else (v[0], v[1])
            if abs(first - second) >= 0.01 * abs(first):
                break
        else:
            raise RuntimeError("sin ventana con margen para %s" % var)
        add("ranking", op, parts)
    return out


def split_of(qid):
    """Particion de validacion: desarrollo si el numero de la pregunta es par, prueba si es impar."""
    return "dev" if int(qid.rsplit("_", 1)[1]) % 2 == 0 else "test"


# ----------------------------------------------------------------------
# calificacion
# ----------------------------------------------------------------------
def _minutes(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def grade(q, pred):
    """Devuelve (correcta: bool, completitud: float en [0,1])."""
    if pred is None:
        return False, 0.0
    try:
        if q.kind == "num":
            ok = abs(float(pred) - q.answer) <= q.tol + 1e-9
            return ok, float(ok)
        if q.kind == "time":
            pm = _minutes(str(pred))
            ok = min(abs(pm - _minutes(t)) for t in q.accept) <= q.tol
            return ok, float(ok)
        if q.kind == "date":
            ok = str(pred) in q.accept
            return ok, float(ok)
        if q.kind == "comp":
            ok = str(pred).strip().lower() == q.answer.lower()
            return ok, float(ok)
        if q.kind == "multi":
            hits = []
            for k, ref in q.answer.items():
                v = pred.get(k) if isinstance(pred, dict) else None
                hits.append(v is not None and abs(float(v) - ref) <= q.tol[k] + 1e-9)
            return all(hits), float(np.mean(hits))
    except (TypeError, ValueError, AttributeError):
        return False, 0.0
    raise ValueError(q.kind)
