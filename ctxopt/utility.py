# -*- coding: utf-8 -*-
"""
Modelo de utilidad u(v, q): cuanto aporta la opcion v (nodo + resolucion) a la
pregunta q. Es determinista y solo usa la estructura de la pregunta (compartimento,
variable, ventana y tipo de estadistica), nunca la respuesta.

  u(v, q) = max_partes  rel_comp * rel_var * traslape_temporal * adecuacion(tipo, resolucion)

rel_var vale 1 para la variable pedida y W_REL para variables agronomicamente
relacionadas (grafo REL), que sirven de contexto explicativo.

Tipos del conjunto principal (Midterm 2), sobre ventanas de cualquier largo L:
  period_sum, period_mean   suma o promedio diario de una variable en [d0, d1];
  hours_outside/below/above horas fuera de un rango o de un umbral en [d0, d1].
Para estos tipos la adecuacion se reparte por cobertura: una opcion vale la fraccion
de la ventana que aporta (largo de su ventana / L), y las piezas de una cobertura exacta
suman 1. Una pieza es esencial si ninguna opcion mas gruesa contenida en la ventana la
cubre (la temporada cubre a sus semanas; una semana completa cubre a sus dias); las
piezas redundantes valen W_RED de su fraccion. Un resumen que contiene estrictamente a la
ventana vale 0. Para hours_outside con el rango agronomico de la variable, la variable
derivada de horas fuera de rango (TairFuera, RhFuera) se trata como una suma por periodo.
"""
import numpy as np

from .data import ALL_COMPS, ALL_VARS, EXTERIOR, EXTERIOR_VARS
from .economics import BAND_VAR, BANDS
from .tree import R_HOUR, R_RAW, R_SEASON, R_SUM, R_VAL, R_WEEK, VAR_INDEX

W_REL = 0.1
W_RED = 0.25
SCALE = 1000
PERIOD_KINDS = ("period_sum", "period_mean")
EXTREME_KINDS = ("period_max", "period_min")   # maximo o minimo de un periodo: cada pieza trae su extremo
HOUR_KINDS = ("hours_outside", "hours_below", "hours_above")
# valor de un dia como pieza de una suma o promedio, y conteo de horas a partir de un dia
DAY_PIECE = {R_VAL: 1.00, R_SUM: 1.00, R_HOUR: 0.90, R_RAW: 1.00}
DAY_COUNT = {R_RAW: 1.00, R_HOUR: 0.50, R_SUM: 0.15}
DAY_EXTREME = {R_VAL: 1.00, R_SUM: 1.00, R_HOUR: 0.40, R_RAW: 1.00}   # la media horaria recorta el extremo

# adecuacion de cada resolucion para cada tipo de estadistica pedida. Las etiquetas
# (encabezados y "semana del ... al ...") valen 0: entran solo por precedencia. Un
# resumen de una ventana que contiene estrictamente a la pedida (la semana para una
# pregunta de un dia) no determina la respuesta y tambien vale 0.
ADEQ = {
    "day_max":     {R_WEEK: 0.00, R_SUM: 1.00, R_HOUR: 0.40, R_RAW: 1.00, R_VAL: 1.00},
    "day_min":     {R_WEEK: 0.00, R_SUM: 1.00, R_HOUR: 0.40, R_RAW: 1.00, R_VAL: 1.00},
    "day_mean":    {R_WEEK: 0.00, R_SUM: 1.00, R_HOUR: 0.90, R_RAW: 1.00, R_VAL: 1.00},
    "hours_above": {R_WEEK: 0.00, R_SUM: 0.15, R_HOUR: 0.50, R_RAW: 1.00, R_VAL: 0.00},
    "time_max":    {R_WEEK: 0.00, R_SUM: 0.10, R_HOUR: 0.70, R_RAW: 1.00, R_VAL: 0.00},
    "week_mean":   {R_WEEK: 1.00, R_SUM: 0.25, R_HOUR: 0.20, R_RAW: 0.20, R_VAL: 0.25},
    "week_sum":    {R_WEEK: 1.00, R_SUM: 0.25, R_HOUR: 0.20, R_RAW: 0.20, R_VAL: 0.25},
    "argmax_day":  {R_WEEK: 0.00, R_SUM: 1.00, R_HOUR: 0.80, R_RAW: 0.90, R_VAL: 1.00},
    # ultimo valor registrado: esta en la linea de 5 min (o en el valor diario); la ultima media horaria
    # y el resumen solo lo aproximan
    "last":        {R_WEEK: 0.00, R_SUM: 0.10, R_HOUR: 0.30, R_RAW: 1.00, R_VAL: 1.00},
}

# grafo de dependencias agronomicas (variable -> variables que la explican)
REL = {
    "Tair": ["PipeLow", "PipeGrow", "VentLee", "EnScr", "Tout", "Iglob"],
    "Rhair": ["HumDef", "VentLee", "Tair", "Rhout"],
    "HumDef": ["Rhair", "Tair", "VentLee"],
    "CO2air": ["VentLee", "CO2_cons"],
    "PipeLow": ["Tair", "Heat_cons", "Tout"],
    "PipeGrow": ["Tair", "Heat_cons", "Tout"],
    "Tot_PAR": ["AssimLight", "Iglob"],
    "Heat_cons": ["PipeLow", "PipeGrow", "Tout"],
    "ElecHigh": ["AssimLight", "ElecLow"],
    "ElecLow": ["AssimLight", "ElecHigh"],
    "Irr": ["Drain", "EC_drain_PC"],
    "Drain": ["Irr", "EC_drain_PC"],
    "CO2_cons": ["CO2air", "VentLee"],
    "Tout": ["Iglob", "Windsp"],
    "Iglob": ["Tout", "Tot_PAR"],
    "Rhout": ["Tout"],
    # arbol economico (las variables del Midterm 1 conservan sus listas)
    "ProdB": ["ProdA"],
    "ProdTot": ["ProdA", "ProdB"],
    "ElecTot": ["ElecHigh", "ElecLow"],
    "CostHeat": ["Heat_cons"],
    "CostElec": ["ElecHigh", "ElecLow"],
    "CostCO2": ["CO2_cons"],
    "Income": ["ProdA", "ProdB"],
    "Profit": ["Income", "CostHeat", "CostElec", "CostCO2", "CostLabor"],
}


def is_new_kind(p):
    return p.kind in PERIOD_KINDS or p.kind in EXTREME_KINDS or p.kind in ("hours_outside", "hours_below") or (
        p.kind == "hours_above" and p.d1 > p.d0)


def _coverage(tree, p, pieces=DAY_PIECE):
    """Adecuacion por cobertura de la ventana de p: (rol periodo, rol conteo de horas)."""
    res = tree.opt_res
    d0, d1 = tree.opt_d0, tree.opt_d1
    L = p.d1 - p.d0 + 1
    season = p.d0 == 0 and p.d1 == tree.nd - 1
    inside = (d0 >= p.d0) & (d1 <= p.d1)
    parent_inside = (tree.opt_pd0 >= p.d0) & (tree.opt_pd1 <= p.d1)
    share = (d1 - d0 + 1) / L
    per = np.zeros(tree.N)
    if season:
        per[res == R_SEASON] = 1.0
    wk = (res == R_WEEK) & inside
    per[wk] = share[wk] * (W_RED if season else 1.0)
    for r, a in pieces.items():
        m = (res == r) & inside
        per[m] = share[m] * a * np.where(parent_inside[m], W_RED, 1.0)
    cnt = np.zeros(tree.N)
    for r, a in DAY_COUNT.items():
        m = (res == r) & inside
        cnt[m] = share[m] * a
    return per, cnt


def _part_utility_new(tree, p, w_rel, rc):
    per, cnt = _coverage(tree, p, DAY_EXTREME if p.kind in EXTREME_KINDS else DAY_PIECE)
    if p.kind in PERIOD_KINDS or p.kind in EXTREME_KINDS:
        views = [(p.var, per, 1.0)] + [(r, per, w_rel) for r in REL.get(p.var, [])]
    else:
        views = [(p.var, cnt, 1.0)] + [(r, cnt, w_rel) for r in REL.get(p.var, [])]
        if p.kind == "hours_outside" and BANDS.get(p.var) == (p.thr, p.thr2):
            views.append((BAND_VAR[p.var], per, 1.0))
    u = np.zeros(tree.N)
    for var, ad, w in views:
        if var not in VAR_INDEX:
            continue
        m = tree.opt_var == VAR_INDEX[var]
        u[m] = np.maximum(u[m], w * ad[m])
    return rc * u


def utility(tree, q, w_rel=W_REL, scale=SCALE):
    """Vector entero de utilidades, una por opcion del arbol."""
    u = np.zeros(tree.N, dtype=float)
    res = tree.opt_res
    d0, d1 = tree.opt_d0.astype(float), tree.opt_d1.astype(float)
    length = d1 - d0 + 1
    ext = ALL_COMPS.index(EXTERIOR)
    for p in q.parts:
        pc = ALL_COMPS.index(p.comp)
        is_ext_var = np.isin(tree.opt_var, [VAR_INDEX[v] for v in EXTERIOR_VARS])
        rc = (tree.opt_comp == pc) | (is_ext_var & (tree.opt_comp == ext))
        if is_new_kind(p):
            u = np.maximum(u, _part_utility_new(tree, p, w_rel, rc))
            continue
        wv = np.zeros(len(ALL_VARS) + 1)        # ultimo = encabezados sin variable
        for r in REL.get(p.var, []):
            wv[VAR_INDEX[r]] = w_rel
        wv[VAR_INDEX[p.var]] = 1.0
        rv = wv[np.where(tree.opt_var >= 0, tree.opt_var, len(ALL_VARS))]
        ov = np.clip(np.minimum(d1, p.d1) - np.maximum(d0, p.d0) + 1, 0, None) / length
        ad = np.zeros(tree.N)
        for r, a in ADEQ[p.kind].items():
            ad[res == r] = a
        u = np.maximum(u, rc * rv * ov * ad)
    return np.rint(u * scale).astype(np.int64)
