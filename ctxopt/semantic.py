# -*- coding: utf-8 -*-
"""
Marcos semanticos y conjunto de validacion (docs/criterio_preguntas.md, seccion 6).

Un marco es (op, partes). Su forma canonica es una cadena legible, la misma que se
guarda en los archivos de datos, por ejemplo
  value|AICU|CostHeat|2020-03-09|2020-03-15|period_sum
  ratio|IUACAAS|ProdTot/Heat_cons|2020-04-01|2020-04-30|period_sum
  argmax|*|Profit|2019-12-16|2020-05-29|period_sum
  value|AICU|Tair|2020-04-24|2020-04-24|hours_outside|17|27
  multi|AICU:Tair:day_mean+AICU:Rhair:day_mean|2020-03-10|2020-03-10   (conjunto de estres)
Dos marcos significan lo mismo si y solo si sus cadenas son iguales.

Archivos (revisables a mano, en data/semantic/):
  canonical.csv   qid, split, frame, text de las 40 preguntas canonicas (generado)
  paraphrases.csv qid, pid, category, today, text (escrito por un agente que no ve el analizador)
  contrast.csv    pair_id, axis, split, frame_a, frame_b, today, text_a, text_b
"""
import csv
import os

import numpy as np
import pandas as pd

from .data import COMPARTMENTS
from .queries import OracleEcon, Part, canonical_text, make_query, windows

SEM_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "semantic")
CATEGORIES = ["sinonimo", "abreviatura", "fecha_formato", "fecha_relativa", "orden", "typo", "mixta"]
AXES = ["costo_vs_consumo", "pico_vs_total", "promedio_vs_suma", "comp_cambiado", "rango_vs_umbral"]


def _g(x):
    return "%g" % x


def frame_key(op, parts, day_str):
    p = parts[0]
    a, b = day_str[p.d0], day_str[p.d1]
    if op == "multi":       # el orden de las partes no importa: se ordenan por compartimento y variable
        from .data import ALL_COMPS, ALL_VARS
        vi = {v.name: i for i, v in enumerate(ALL_VARS)}
        ps = sorted(parts, key=lambda x: (ALL_COMPS.index(x.comp), vi[x.var], x.kind))
        return "multi|%s|%s|%s" % ("+".join("%s:%s:%s" % (x.comp, x.var, x.kind) for x in ps), a, b)
    if op == "ratio":
        return "ratio|%s|%s/%s|%s|%s|%s" % (p.comp, p.var, parts[1].var, a, b, p.kind)
    if op in ("argmax", "argmin"):
        comps = sorted(x.comp for x in parts)
        who = "*" if comps == sorted(COMPARTMENTS) else "+".join(comps)
        return "%s|%s|%s|%s|%s|%s" % (op, who, p.var, a, b, p.kind)
    k = "value|%s|%s|%s|%s|%s" % (p.comp, p.var, a, b, p.kind)
    if p.thr is not None:
        k += "|" + _g(p.thr)
    if p.thr2 is not None:
        k += "|" + _g(p.thr2)
    return k


def parse_frame_key(key, day_str):
    """Cadena -> (op, partes)."""
    f = key.split("|")
    idx = {d: i for i, d in enumerate(day_str)}
    if f[0] == "multi":
        specs = [x.split(":") for x in f[1].split("+")]
        d0, d1 = idx[f[2]], idx[f[3]]
        same_comp = len({c for c, _, _ in specs}) == 1
        return "multi", [Part(c, v, d0, d1, k, key=v if same_comp else c) for c, v, k in specs]
    op, who, var, a, b, kind = f[:6]
    d0, d1 = idx[a], idx[b]
    if op == "ratio":
        num, den = var.split("/")
        return op, [Part(who, num, d0, d1, kind), Part(who, den, d0, d1, kind)]
    if op in ("argmax", "argmin"):
        comps = COMPARTMENTS if who == "*" else who.split("+")
        return op, [Part(c, var, d0, d1, kind) for c in comps]
    thr = float(f[6]) if len(f) > 6 else None
    thr2 = float(f[7]) if len(f) > 7 else None
    return op, [Part(who, var, d0, d1, kind, thr=thr, thr2=thr2)]


def normalize_frame(op, parts):
    """Forma canonica de marcos equivalentes: para una variable diaria, la suma o el promedio de una
    semana (week_sum, week_mean) son period_sum y period_mean, y el promedio de un solo dia es el
    valor del dia (period_sum)."""
    from .data import VAR
    out = []
    for p in parts:
        k = p.kind
        if VAR[p.var].freq == "dia":
            k = {"week_sum": "period_sum", "week_mean": "period_mean"}.get(k, k)
            if p.d0 == p.d1 and k in ("day_mean", "period_mean"):
                k = "period_sum"
        out.append(Part(p.comp, p.var, p.d0, p.d1, k, thr=p.thr, key=p.key, thr2=p.thr2))
    return op, out


def normalize_key(key, day_str):
    if key is None:
        return None
    op, parts = parse_frame_key(key, day_str)
    return frame_key(*normalize_frame(op, parts), day_str)


def query_op(q):
    """Operacion de una pregunta; las de estres (Midterm 1) no la traen explicita."""
    if q.family is not None:
        return q.op
    if q.kind == "multi":
        return "multi"
    if q.kind == "comp":
        return "argmax"
    return "value"


def query_key(q, day_str):
    return frame_key(query_op(q), q.parts, day_str)


# ----------------------------------------------------------------------
# pares contrastivos: marcos (los textos los escribe el agente de paraFrasis)
# ----------------------------------------------------------------------
CONSUMPTION_OF = {"CostHeat": "Heat_cons", "CostElec": "ElecTot", "CostCO2": "CO2_cons"}


def contrast_specs(ds, seed=2040):
    """Lista de (pair_id, axis, op, parts_a, parts_b). Las respuestas de referencia de a y b difieren."""
    rng = np.random.RandomState(seed)
    O = OracleEcon(ds)
    weeks, months, season = windows(ds)
    full_months = [m for m in months if m[3] - m[2] >= 27]
    nd = len(ds.days)
    out = []

    def win(k):
        kind = ["week", "month", "season", "week", "month"][k % 5]
        if kind == "week":
            w = weeks[rng.randint(1, len(weeks) - 1)]
            return w, w + 6
        if kind == "month":
            m = full_months[rng.randint(len(full_months))]
            return m[2], m[3]
        return season

    def comp():
        return COMPARTMENTS[rng.randint(len(COMPARTMENTS))]

    def add(axis, op, pa, pb):
        """Agrega el par si las respuestas difieren mas que el doble de la tolerancia."""
        qa, qb = make_query(O, "a", axis, op, pa), make_query(O, "b", axis, op, pb)
        if qa.kind == "num":
            if abs(qa.answer - qb.answer) <= 2 * max(qa.tol, qb.tol):
                return False
        elif qa.answer == qb.answer:
            return False
        out.append(("C%02d" % (len(out) + 1), axis, op, pa, pb))
        return True

    k = 0
    while k < 10:                                          # costo contra consumo
        var = ["CostHeat", "CostElec", "CostCO2"][k % 3]
        c, (d0, d1) = comp(), win(k)
        k += add("costo_vs_consumo", "value", [Part(c, var, d0, d1, "period_sum")],
                 [Part(c, CONSUMPTION_OF[var], d0, d1, "period_sum")])
    k = 0
    while k < 10:                                          # horas pico contra total
        c, (d0, d1) = comp(), win(k)
        a, b = ("ElecTot", "ElecHigh") if k % 2 == 0 else ("ElecHigh", "ElecTot")
        k += add("pico_vs_total", "value", [Part(c, a, d0, d1, "period_sum")], [Part(c, b, d0, d1, "period_sum")])
    k = 0
    while k < 10:                                          # promedio contra suma
        var = ["CostHeat", "CostElec", "CostLabor", "CostCO2", "Heat_cons", "ElecTot"][k % 6]
        c = comp()
        d0, d1 = win(k if k % 5 != 2 else k + 1)          # semanas y meses
        a, b = ("period_sum", "period_mean") if k % 2 == 0 else ("period_mean", "period_sum")
        k += add("promedio_vs_suma", "value", [Part(c, var, d0, d1, a)], [Part(c, var, d0, d1, b)])
    swaps = [("Automatoes", "TheAutomators"), ("TheAutomators", "Automatoes"), ("Automatoes", "TheAutomators")]
    templates = [("CostHeat", "period_sum"), ("Income", "period_sum"), ("ProdA", "period_sum"),
                 ("CostElec", "period_sum"), ("Tair", "hours_outside"), ("ratio", None), ("Profit", "period_sum"),
                 ("Rhair", "hours_outside"), ("CostLabor", "period_sum"), ("ProdTot", "period_sum")]
    k = 0
    while k < 10:                                          # compartimento cambiado
        ca, cb = swaps[k] if k < len(swaps) else tuple(rng.choice(COMPARTMENTS, 2, replace=False))
        var, kind = templates[k]
        if kind == "hours_outside":
            d0 = d1 = int(rng.randint(7, nd - 7))
            from .economics import BANDS
            lo, hi = BANDS[var]
            pa = [Part(ca, var, d0, d1, kind, thr=lo, thr2=hi)]
            pb = [Part(cb, var, d0, d1, kind, thr=lo, thr2=hi)]
            k += add("comp_cambiado", "value", pa, pb)
            continue
        m = [x for x in full_months if (x[0], x[1]) >= (2020, 3)][(k + rng.randint(3)) % 3]
        d0, d1 = (m[2], m[3]) if var != "Profit" else season
        if var == "ratio":
            k += add("comp_cambiado", "ratio", [Part(ca, "ProdTot", d0, d1, "period_sum"),
                                                Part(ca, "Heat_cons", d0, d1, "period_sum")],
                     [Part(cb, "ProdTot", d0, d1, "period_sum"), Part(cb, "Heat_cons", d0, d1, "period_sum")])
            continue
        k += add("comp_cambiado", "value", [Part(ca, var, d0, d1, kind)], [Part(cb, var, d0, d1, kind)])
    k = 0
    while k < 6:                                           # rango contra umbral (un dia)
        var = "Tair" if k % 2 == 0 else "Rhair"
        from .economics import BANDS
        lo, hi = BANDS[var]
        c, d = comp(), int(rng.randint(7, nd - 7))
        pa = [Part(c, var, d, d, "hours_outside", thr=lo, thr2=hi)]
        above = O.stat(Part(c, var, d, d, "hours_above", thr=hi))
        below = O.stat(Part(c, var, d, d, "hours_below", thr=lo))
        if min(above, below) < 0.5 or O.stat(pa[0]) > 20:
            continue
        kind_b, thr_b = ("hours_above", hi) if k % 3 != 2 else ("hours_below", lo)
        k += add("rango_vs_umbral", "value", pa, [Part(c, var, d, d, kind_b, thr=thr_b)])
    return out


def split_of_pair(pair_id):
    return "dev" if int(pair_id[1:]) % 2 == 0 else "test"


# ----------------------------------------------------------------------
# archivos
# ----------------------------------------------------------------------
def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def load_paraphrases(path=None):
    rows = read_csv(path or os.path.join(SEM_DIR, "paraphrases.csv"))
    for r in rows:
        r["today"] = r.get("today") or None
    return rows


def load_contrast(path=None):
    rows = read_csv(path or os.path.join(SEM_DIR, "contrast.csv"))
    for r in rows:
        r["today"] = r.get("today") or None
    return rows


def contrast_queries(ds, row, O=None):
    """Dos Query (a, b) de un par contrastivo, con referencia de OracleEcon y el texto del archivo."""
    O = O or OracleEcon(ds)
    S = [d.strftime("%Y-%m-%d") for d in ds.days]
    out = []
    for side in "ab":
        op, parts = parse_frame_key(row["frame_" + side], S)
        out.append(make_query(O, "%s%s" % (row["pair_id"], side), "contraste", op, parts,
                              text=row.get("text_" + side) or canonical_text(ds, op, parts)))
    return out


def today_index(ds, today):
    if not today:
        return None
    return int((pd.Timestamp(today) - ds.start).days)
