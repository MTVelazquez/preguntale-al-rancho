#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests.py  Pruebas automaticas de ctxopt.
Uso:  python3 tests/tests.py     (o  python3 -m pytest -q tests/tests.py)
Las pruebas con datos reales buscan el AGC 2019 en $AGC_DIR o en data/agc2019 y se
omiten si no esta. Las de CP-SAT necesitan ortools y se omiten sin el. Al final se imprime un resumen.
"""
import os
import random
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ctxopt import baselines, knapsack, llm, queries  # noqa: E402
from ctxopt.knapsack import Instance  # noqa: E402

DATA = os.environ.get("AGC_DIR", os.path.join(ROOT, "data", "agc2019"))


class Skip(Exception):
    pass


# ---------------------------------------------------------------------------
# instancias sinteticas
# ---------------------------------------------------------------------------
def random_instance(rng, n, kmax=3, cmax=10, umax=20, p_zero=0.3):
    parent = [-1] + [rng.randrange(0, i) for i in range(1, n)]
    # reetiquetar en preorden
    children = [[] for _ in range(n)]
    for i in range(1, n):
        children[parent[i]].append(i)
    order, stack = [], [0]
    while stack:
        v = stack.pop()
        order.append(v)
        stack.extend(reversed(children[v]))
    new = {v: k for k, v in enumerate(order)}
    par = [-1] * n
    for v in range(1, n):
        par[new[v]] = new[parent[v]]
    ptr, oc, ou = [0], [], []
    for i in range(n):
        k = rng.randint(1, kmax)
        opts = sorted((rng.randint(1, cmax), 0 if rng.random() < p_zero else rng.randint(1, umax)) for _ in range(k))
        for c, u in opts:
            oc.append(c)
            ou.append(u)
        ptr.append(len(oc))
    return Instance(par, ptr, oc, ou, list(range(len(oc))))


def check_feasible(inst, local, B):
    nodes = {}
    for o in local:
        i = int(np.searchsorted(inst.opt_ptr, o, side="right") - 1)
        assert i not in nodes, "dos opciones en el mismo nodo"
        nodes[i] = o
    for i in nodes:
        assert i == 0 or inst.parent[i] in nodes, "precedencia violada"
    assert sum(inst.opt_cost[o] for o in local) <= B, "presupuesto excedido"


class FakeTree:
    """Arbol minimo con la interfaz que usa reduce_instance."""

    def __init__(self, inst):
        self.n = inst.n
        self.N = inst.N
        self.parent = inst.parent
        self.opt_ptr = inst.opt_ptr
        self.opt_cost = inst.opt_cost
        self.opt_node = np.repeat(np.arange(inst.n), np.diff(inst.opt_ptr))
        self._u = inst.opt_util

    def options_of(self, i):
        return range(self.opt_ptr[i], self.opt_ptr[i + 1])


# ---------------------------------------------------------------------------
# DP
# ---------------------------------------------------------------------------
def test_dp_matches_brute_force():
    rng = random.Random(1)
    for t in range(600):
        inst = random_instance(rng, rng.randint(1, 8))
        B = rng.randint(0, 40)
        r = knapsack.solve(inst, B)
        bu, bc = knapsack.brute_force(inst, B)
        assert (r["util"], r["cost"]) == (bu, bc), (t, r["util"], r["cost"], bu, bc)
        check_feasible(inst, r["local"], B)


def test_dp_feasible_on_large_instances():
    rng = random.Random(2)
    for t in range(20):
        inst = random_instance(rng, 400, cmax=60, umax=100)
        B = rng.randint(50, 2000)
        r = knapsack.solve(inst, B)
        check_feasible(inst, r["local"], B)
        assert r["peak_rows"] <= inst.height + 3


def test_dp_curve_matches_resolving():
    rng = random.Random(3)
    for t in range(15):
        inst = random_instance(rng, 60, cmax=30, umax=50)
        B = 300
        r = knapsack.solve(inst, B, curve=True)
        cu, cc = r["curve_util"], r["curve_cost"]
        assert np.all(np.diff(cu) >= 0), "U*(b) debe ser no decreciente"
        for b in rng.sample(range(B + 1), 12):
            rb = knapsack.solve(inst, b)
            assert (rb["util"], rb["cost"]) == (int(cu[b]), int(cc[b])), (b, rb["util"], cu[b])


def test_dp_deterministic_and_relabel_invariant():
    rng = random.Random(4)
    for t in range(30):
        inst = random_instance(rng, 30, cmax=15, umax=30)
        B = rng.randint(20, 150)
        sols = {tuple(knapsack.solve(inst, B)["local"]) for _ in range(5)}
        assert len(sols) == 1, "la DP debe dar la misma seleccion siempre"
        # mismo arbol con otro orden de hermanos -> mismo optimo (U, C)
        r0 = knapsack.solve(inst, B)
        children = [[] for _ in range(inst.n)]
        for i in range(1, inst.n):
            children[inst.parent[i]].append(i)
        for ch in children:
            rng.shuffle(ch)
        order, stack = [], [0]
        while stack:
            v = stack.pop()
            order.append(v)
            stack.extend(reversed(children[v]))
        new = {v: k for k, v in enumerate(order)}
        par = [-1] * inst.n
        ptr, oc, ou = [0], [], []
        for v in order:
            if v:
                par[new[v]] = new[inst.parent[v]]
            for o in range(inst.opt_ptr[v], inst.opt_ptr[v + 1]):
                oc.append(inst.opt_cost[o])
                ou.append(inst.opt_util[o])
            ptr.append(len(oc))
        r1 = knapsack.solve(Instance(par, ptr, oc, ou, list(range(len(oc)))), B)
        assert (r0["util"], r0["cost"]) == (r1["util"], r1["cost"])


def test_reduction_is_exact():
    rng = random.Random(5)
    for t in range(200):
        inst = random_instance(rng, rng.randint(2, 40), cmax=12, umax=15, p_zero=0.5)
        B = rng.randint(0, 80)
        full = knapsack.solve(inst, B)
        red, _ = knapsack.reduce_instance(FakeTree(inst), inst.opt_util, B)
        r = knapsack.solve(red, B)
        assert (r["util"], r["cost"]) == (full["util"], full["cost"]), (t, r["util"], full["util"])


# ---------------------------------------------------------------------------
# greedy
# ---------------------------------------------------------------------------
def test_greedy_feasible_and_never_better_than_dp():
    rng = random.Random(6)
    gaps = []
    for t in range(300):
        inst = random_instance(rng, rng.randint(1, 30), cmax=20, umax=30)
        B = rng.randint(0, 120)
        g = baselines.greedy(inst, B)
        d = knapsack.solve(inst, B)
        check_feasible(inst, g["local"], B)
        assert g["util"] <= d["util"]
        if d["util"]:
            gaps.append(g["util"] / d["util"])
    assert min(gaps) < 1.0, "en instancias aleatorias el greedy debe fallar alguna vez"


def test_greedy_arbitrarily_bad_case():
    # raiz (c=1) con una hoja barata (razon marginal 4/2) y una cara (188/100)
    B = 100
    inst = Instance([-1, 0, 0], [0, 1, 2, 3], [1, 1, 99], [0, 4, 188], [0, 1, 2])
    g, d = baselines.greedy(inst, B), knapsack.solve(inst, B)
    assert g["util"] == 4 and d["util"] == 188


# ---------------------------------------------------------------------------
# DP contra un solver exacto independiente (OR-Tools CP-SAT)
# ---------------------------------------------------------------------------
def cp_sat(inst, B, time_limit=30.0):
    """
    Óptimo exacto con programación entera (CP-SAT), escrito aparte de la DP con las mismas reglas:
    a lo más una opción por nodo, un nodo solo entra si entra su padre, una opción que cierra (la de
    herramienta) no deja entrar a sus hijos, y el costo no pasa de B. Mismo objetivo lexicográfico que la
    DP: v = u(B+1) - c, primero la mayor utilidad y, entre empates, el menor costo.
    """
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        raise Skip("sin ortools (pip install ortools)")
    m = cp_model.CpModel()
    x = [m.NewBoolVar("x%d" % o) for o in range(inst.N)]
    y = [m.NewBoolVar("y%d" % i) for i in range(inst.n)]
    for i in range(inst.n):
        m.Add(sum(x[o] for o in range(inst.opt_ptr[i], inst.opt_ptr[i + 1])) == y[i])
    for i in range(1, inst.n):
        p = int(inst.parent[i])
        m.AddImplication(y[i], y[p])
        for o in range(inst.opt_ptr[p], inst.opt_ptr[p + 1]):
            if inst.opt_close[o]:
                m.AddImplication(x[o], y[i].Not())
    m.Add(sum(int(inst.opt_cost[o]) * x[o] for o in range(inst.N)) <= B)
    m.Maximize(sum((int(inst.opt_util[o]) * (B + 1) - int(inst.opt_cost[o])) * x[o] for o in range(inst.N)))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = 8
    assert s.Solve(m) == cp_model.OPTIMAL, "CP-SAT no probó el óptimo en %.0f s" % time_limit
    chosen = [o for o in range(inst.N) if s.Value(x[o])]
    return int(sum(inst.opt_util[o] for o in chosen)), int(sum(inst.opt_cost[o] for o in chosen))


def test_dp_matches_cp_sat_on_random_instances():
    """Árboles de 20 a 150 nodos, donde la fuerza bruta ya no alcanza. Un tercio con opciones que cierran."""
    rng = random.Random(13)
    for t in range(60):
        inst = random_instance(rng, rng.randint(20, 150), cmax=30, umax=50)
        if t % 3 == 0:
            inst.opt_close = np.array([rng.random() < 0.3 for _ in range(inst.N)])
        B = rng.randint(0, 600)
        r = knapsack.solve(inst, B)
        assert (r["util"], r["cost"]) == cp_sat(inst, B), (t, r["util"], r["cost"])


def test_dp_matches_cp_sat_on_real_queries():
    """Las 60 preguntas del invernadero, con la instancia reducida que resuelve el sistema, en 4 presupuestos."""
    from ctxopt.utility import utility
    _, tr, qs = real()
    for q in qs:
        u = utility(tr, q)
        for B in (128, 256, 1024, 2048):
            inst, _ = knapsack.reduce_instance(tr, u, B)
            r = knapsack.solve(inst, B)
            assert (r["util"], r["cost"]) == cp_sat(inst, B), (q.qid, B)


# ---------------------------------------------------------------------------
# lectura de respuestas y calificacion
# ---------------------------------------------------------------------------
def test_parse_answer():
    assert llm.parse_answer('{"respuesta": 23.4}', "num") == 23.4
    assert llm.parse_answer('{"respuesta": "23,4 °C"}', "num") == 23.4
    assert llm.parse_answer('```json\n{"respuesta": "9:05"}\n```', "time") == "09:05"
    assert llm.parse_answer('{"respuesta": "2020-03-12"}', "date") == "2020-03-12"
    assert llm.parse_answer('{"respuesta": "compartimento digilog"}', "comp") == "Digilog"
    assert llm.parse_answer('{"respuesta": null}', "num") is None
    assert llm.parse_answer('{"Tair": 20.1, "Rhair": "80", "CO2air": 700}', "multi") == \
        {"Tair": 20.1, "Rhair": 80.0, "CO2air": 700.0}
    assert llm.parse_answer('{"TAIR": 20.1, "RHair": 80}', "multi") == {"Tair": 20.1, "Rhair": 80.0}


def test_grade():
    q = queries.Query("x", "max_dia", "", [], "num", 20.0, tol=0.2)
    assert queries.grade(q, 20.15)[0] and not queries.grade(q, 20.3)[0]
    q = queries.Query("t", "hora_max", "", [], "time", "13:05", accept=["13:05", "13:10"], tol=60)
    assert queries.grade(q, "14:05")[0] and not queries.grade(q, "14:20")[0]
    q = queries.Query("m", "perfil_dia", "", [], "multi", {"Tair": 20.0, "Rhair": 80.0, "CO2air": 700.0},
                      tol={"Tair": 0.2, "Rhair": 0.8, "CO2air": 7.0})
    ok, comp = queries.grade(q, {"Tair": 20.1, "Rhair": 85.0})
    assert not ok and abs(comp - 1 / 3) < 1e-9


# ---------------------------------------------------------------------------
# datos reales
# ---------------------------------------------------------------------------
_CACHE = {}


def real():
    if "tree" in _CACHE:
        return _CACHE["ds"], _CACHE["tree"], _CACHE["qs"]
    if not os.path.isdir(DATA):
        raise Skip("sin datos AGC 2019 en %s" % DATA)
    from ctxopt import data, tokens, tree
    ds = data.load(DATA)
    tr = tree.TelemetryTree(ds, tokens.TokenCounter(), cache_dir=os.path.join(ROOT, "results", "cache"))
    qs = queries.generate(ds)
    _CACHE.update(ds=ds, tree=tr, qs=qs)
    return ds, tr, qs


def test_excel_time_conversion():
    from ctxopt import data
    t = data.excel_to_ts([43815.0, 43815.00347, 43815.99653])
    assert [str(x) for x in t] == ["2019-12-16 00:00:00", "2019-12-16 00:05:00", "2019-12-16 23:55:00"]


def test_tree_preorder_invariants():
    ds, tr, _ = real()
    assert np.all(tr.parent[1:] < np.arange(1, tr.n))
    for i in np.random.RandomState(0).choice(tr.n, 300, replace=False):
        sub = np.arange(i + 1, tr.skip[i])
        # todo nodo del rango tiene a i como ancestro
        for j in sub[:50]:
            a = j
            while a > i:
                a = tr.parent[a]
            assert a == i
    assert tr.n == len(tr.parent) and tr.opt_ptr[-1] == tr.N


def test_token_costs_are_additive():
    from ctxopt import tokens
    ds, tr, qs = real()
    tc = tokens.TokenCounter()
    rels = []
    for q in qs[::4]:
        opts = baselines.uniform(tr, q)
        text = tr.render(opts)
        real_ = tc.count(text + "\n")
        rels.append(abs(tr.cost_of(opts) - real_) / real_)
    assert max(rels) < 0.01, max(rels)


def test_reader_on_full_context_is_exact():
    """El lector exacto sobre el volcado completo debe acertar todas las preguntas:
    valida a la vez las referencias de pandas, el renderizado y el parser."""
    from ctxopt.reader import Reader
    ds, tr, qs = real()
    rd = Reader(tr.day_str)
    bad = []
    for q in qs:
        opts = baselines.full(tr, q)
        pred = rd.answer(q, tr.render(opts))
        if not queries.grade(q, pred)[0]:
            bad.append((q.qid, pred, q.answer))
    assert not bad, bad


def test_reference_answer_by_hand():
    ds, tr, qs = real()
    q = next(q for q in qs if q.qtype == "max_dia")
    p = q.parts[0]
    day = ds.days[p.d0]
    vals = [x for t, x in ds.five[p.comp][p.var].items() if t.normalize() == day and x == x]
    ref = max(vals) if p.kind == "day_max" else min(vals)
    assert abs(ref - q.answer) < 1e-9


def test_dp_dominates_greedy_on_real_queries():
    from ctxopt import pipeline
    ds, tr, qs = real()
    for B in (128, 512):
        for q in qs:
            d = pipeline.select("dp", tr, q, B)
            g = pipeline.select("greedy", tr, q, B)
            assert d["util"] >= g["util"], (q.qid, B, d["util"], g["util"])
            assert d["tokens"] <= B and g["tokens"] <= B


def test_utility_ignores_values():
    """La utilidad solo depende de la estructura, no de los valores medidos."""
    from ctxopt.utility import utility
    ds, tr, qs = real()
    u0 = [utility(tr, q) for q in qs[:8]]
    saved = tr.opt_text
    tr.opt_text = ["" for _ in saved]
    try:
        u1 = [utility(tr, q) for q in qs[:8]]
    finally:
        tr.opt_text = saved
    assert all(np.array_equal(a, b) for a, b in zip(u0, u1))


# ---------------------------------------------------------------------------
# conjunto principal (arbol economico) y validacion semantica
# ---------------------------------------------------------------------------
def real_econ():
    if "etree" in _CACHE:
        return _CACHE["eds"], _CACHE["etree"], _CACHE["eqs"]
    if not os.path.isdir(DATA):
        raise Skip("sin datos AGC 2019 en %s" % DATA)
    from ctxopt import data, tokens, tree
    ds = data.load(DATA, econ=True)
    tr = tree.TelemetryTree(ds, tokens.TokenCounter(), cache_dir=os.path.join(ROOT, "results", "cache"))
    qs = queries.generate_econ(ds)
    _CACHE.update(eds=ds, etree=tr, eqs=qs)
    return ds, tr, qs


def econ_and_contrast_queries():
    from ctxopt import semantic
    ds, tr, qs = real_econ()
    O = queries.OracleEcon(ds)
    out = list(qs)
    for pid, axis, op, pa, pb in semantic.contrast_specs(ds):
        out.append(queries.make_query(O, pid + "a", "contraste", op, pa))
        out.append(queries.make_query(O, pid + "b", "contraste", op, pb))
    return out


def test_economics_rules():
    from ctxopt import economics as E
    assert abs(E.co2_cost_cum(12.0) - 0.96) < 1e-12
    assert abs(E.co2_cost_cum(13.0) - (0.96 + 0.2)) < 1e-12
    assert abs(E.price_per_kg(4.0, 2.0, 8.0) - 3.0) < 1e-12          # Brix 8: punto medio
    assert E.price_per_kg(4.0, 2.0, 11.0) == 4.0 and E.price_per_kg(4.0, 2.0, 5.0) == 2.0
    a = np.array([[16.9, 17.0, 27.0, 27.1] + [20.0] * 284, [np.nan] * 288])
    h = E.hours_outside(a, 17.0, 27.0)
    assert abs(h[0] - 2 * 5 / 60) < 1e-12 and np.isnan(h[1])


def test_econ_data_fixes():
    ds, _, _ = real_econ()
    ref = ds.daily["Reference"]
    assert ref.loc["2020-02-14", "ProdA"] == 0.32                    # fila 43510 corregida a 43875
    assert ds.aux["Reference"]["tss"].iloc[0] == 7.9                  # TomQuality leido por posicion
    assert str(ds.aux["Reference"]["tss"].index[0].date()) == "2020-02-19"
    assert (ref["ProdA"] >= 0).all() and not ref[["ProdA", "ProdB", "Income", "Profit"]].isna().any().any()


def test_econ_derived_matches_oracle():
    """Columnas derivadas (numpy, data.py) contra OracleEcon (pandas, queries.py)."""
    from ctxopt import data
    ds, _, _ = real_econ()
    O = queries.OracleEcon(ds)
    for c in data.COMPARTMENTS:
        for v in ["ProdTot", "ElecTot", "CostHeat", "CostElec", "CostCO2", "CostLabor", "Income", "Profit",
                  "TairFuera", "RhFuera"]:
            d = np.abs(ds.daily[c][v].values - O.series(c, v).values)
            assert np.nanmax(d) < 1e-9, (c, v, np.nanmax(d))
    # el tramo caro del CO2 se activa en TheAutomators (mas de 12 kg/m2 en la temporada)
    assert ds.daily["TheAutomators"]["CO2_cons"].sum() > 12
    s = O.series("TheAutomators", "CostCO2").sum()
    assert abs(s - E_cost(ds.daily["TheAutomators"]["CO2_cons"].sum())) < 1e-9


def E_cost(kg):
    from ctxopt import economics as E
    return float(E.co2_cost_cum(kg))


def test_base_tree_and_stress_set_unchanged():
    """El arbol del Midterm 1 y las 60 preguntas de estres no cambian: mismo hash de contexto de la
    DP que en results/selection.csv."""
    import csv
    from ctxopt import pipeline
    from ctxopt.tree import R_SEASON
    path = os.path.join(ROOT, "results", "selection.csv")
    if not os.path.exists(path):
        raise Skip("sin results/selection.csv")
    ds, tr, qs = real()
    assert not (tr.opt_res == R_SEASON).any() and tr.N == 49647
    ref = {(r["qid"], int(r["B"])): r["hash"] for r in csv.DictReader(open(path)) if r["method"] == "dp"}
    for q in qs:
        for B in (256, 1024):
            if (q.qid, B) in ref:
                assert pipeline.select("dp", tr, q, B)["hash"] == ref[(q.qid, B)], (q.qid, B)


def test_econ_tree_season_options():
    from ctxopt.tree import R_HDR, R_SEASON, RES_NAMES
    ds, tr, _ = real_econ()
    vn = np.flatnonzero(tr.kind == 2)
    for i in vn[::7]:
        res = sorted(tr.opt_res[o] for o in tr.options_of(i))
        assert res == [R_HDR, R_SEASON], (i, [RES_NAMES[r] for r in res])
    assert tr.describe()["options_by_res"]["temporada"] == len(vn)


def test_reader_on_full_context_is_exact_econ():
    """Lector exacto sobre el volcado completo: 40 canonicas y los dos lados de los 46 pares."""
    from ctxopt.reader import Reader
    ds, tr, _ = real_econ()
    rd = Reader(tr.day_str)
    bad = []
    for q in econ_and_contrast_queries():
        pred = rd.answer(q, tr.render(baselines.full(tr, q)))
        if not queries.grade(q, pred)[0]:
            bad.append((q.qid, pred, q.answer))
    assert not bad, bad


def test_dp_context_sufficient_econ():
    from ctxopt import pipeline
    from ctxopt.reader import Reader
    ds, tr, _ = real_econ()
    rd = Reader(tr.day_str)
    for q in econ_and_contrast_queries():
        r = pipeline.select("dp", tr, q, 3072)
        assert r["tokens"] <= 3072
        assert queries.grade(q, rd.answer(q, r["text"]))[0], q.qid


def test_utility_coverage_new_kinds():
    from ctxopt.queries import Part, Query
    from ctxopt.tree import R_SEASON, R_VAL, R_WEEK, VAR_INDEX
    from ctxopt.utility import SCALE, W_RED, utility
    ds, tr, _ = real_econ()
    S = tr.day_str
    vi = VAR_INDEX["CostHeat"]
    mine = (tr.opt_var == vi) & (tr.opt_comp == 1)

    def u(p):
        return utility(tr, Query("x", "x", "", [p], "num", None, op="value", family="t"))
    w = S.index("2020-03-09")
    uw = u(Part("AICU", "CostHeat", w, w + 6, "period_sum"))
    wk = np.flatnonzero(mine & (tr.opt_res == R_WEEK) & (tr.opt_d0 == w))
    assert uw[wk[0]] == SCALE                                        # la semana pedida es la cobertura exacta
    days = np.flatnonzero(mine & (tr.opt_res == R_VAL) & (tr.opt_d0 >= w) & (tr.opt_d1 <= w + 6))
    assert len(days) == 7 and all(uw[o] == round(SCALE * W_RED / 7) for o in days)
    assert uw[np.flatnonzero(mine & (tr.opt_res == R_WEEK) & (tr.opt_d0 == w + 7))[0]] == 0
    # marzo: las piezas esenciales (semanas completas y dias sueltos) suman ~1
    a, b = S.index("2020-03-01"), S.index("2020-03-31")
    um = u(Part("AICU", "CostHeat", a, b, "period_sum"))
    ess = sum(um[o] for o in np.flatnonzero(mine & (tr.opt_res == R_WEEK)))
    ess += sum(um[o] for o in np.flatnonzero(mine & (tr.opt_res == R_VAL)) if
               not (tr.opt_pd0[o] >= a and tr.opt_pd1[o] <= b))
    assert abs(ess - SCALE) <= 10, ess
    # temporada: el resumen de temporada vale 1
    us = u(Part("AICU", "CostHeat", 0, tr.nd - 1, "period_sum"))
    assert us[np.flatnonzero(mine & (tr.opt_res == R_SEASON))[0]] == SCALE
    # horas fuera del rango agronomico: la variable derivada cuenta; con otro rango no
    band = (tr.opt_var == VAR_INDEX["TairFuera"]) & (tr.opt_comp == 1)
    d = S.index("2020-03-10")
    assert u(Part("AICU", "Tair", d, d, "hours_outside", thr=17.0, thr2=27.0))[band].max() == SCALE
    assert u(Part("AICU", "Tair", d, d, "hours_outside", thr=18.0, thr2=27.0))[band].max() == 0
    assert u(Part("AICU", "Tair", d, d, "hours_above", thr=27.0))[band].max() == 0


def test_frame_key_roundtrip():
    from ctxopt import semantic
    ds, tr, qs = real_econ()
    for q in econ_and_contrast_queries():
        k = semantic.query_key(q, tr.day_str)
        op, parts = semantic.parse_frame_key(k, tr.day_str)
        assert semantic.frame_key(op, parts, tr.day_str) == k
        assert op == q.op and [(p.comp, p.var, p.d0, p.d1, p.kind, p.thr, p.thr2) for p in parts] == \
            [(p.comp, p.var, p.d0, p.d1, p.kind, p.thr, p.thr2) for p in q.parts]


def test_contrast_pairs_change_the_answer():
    from ctxopt import semantic
    ds, tr, _ = real_econ()
    specs = semantic.contrast_specs(ds)
    assert len(specs) == 46 and {s[1] for s in specs} == set(semantic.AXES)
    qq = econ_and_contrast_queries()[40:]
    for qa, qb in zip(qq[::2], qq[1::2]):
        if qa.kind == "num":
            assert abs(qa.answer - qb.answer) > 2 * max(qa.tol, qb.tol), qa.qid
        else:
            assert qa.answer != qb.answer


def test_parser_on_canonical_texts():
    from ctxopt import nlparse, queries as Q, semantic
    ds, tr, _ = real_econ()
    P = nlparse.RuleParser(tr.day_str)
    for q in econ_and_contrast_queries():
        text = q.text if q.family != "contraste" else Q.canonical_text(ds, q.op, q.parts)
        assert P.parse_key(text) == semantic.query_key(q, tr.day_str), (q.qid, P.why, text)


# casos escritos a mano para las pruebas (no salen de data/semantic/)
PARSER_CASES = [
    ("cuanto pagamos de calefaccion en AICU la semana del 9 de marzo", None,
     "value|AICU|CostHeat|2020-03-09|2020-03-15|period_sum"),
    ("Gasto en luz de Digilog del 2 al 8 de marzo de 2020", None,
     "value|Digilog|CostElec|2020-03-02|2020-03-08|period_sum"),
    ("consumo de calefaccion (MJ) de IUACAAS en 02/2020", None,
     "value|IUACAAS|Heat_cons|2020-02-01|2020-02-29|period_sum"),
    ("kWh en horas pico que uso Reference entre el 6/1/20 y el 12/1/20", None,
     "value|Reference|ElecHigh|2020-01-06|2020-01-12|period_sum"),
    ("costo promedio diario del CO2 en Automatoes en marzo", None,
     "value|Automatoes|CostCO2|2020-03-01|2020-03-31|period_mean"),
    ("costo del co2 de the automators el mes pasado", "2020-04-10",
     "value|TheAutomators|CostCO2|2020-03-01|2020-03-31|period_sum"),
    ("cuanto costo la mano de obra en AICU la semana pasada", "2020-03-18",
     "value|AICU|CostLabor|2020-03-09|2020-03-15|period_sum"),
    ("horas con HR fuera de 60-90 % en AICU ayer", "2020-04-25",
     "value|AICU|Rhair|2020-04-24|2020-04-24|hours_outside|60|90"),
    ("horas de temp. por debajo de 17 o por encima de 27 grados en Digilog el martes pasado", "2020-03-13",
     "value|Digilog|Tair|2020-03-10|2020-03-10|hours_outside|17|27"),
    ("horas con la temperatura arriba de 27 en Digilog hace 3 dias", "2020-03-13",
     "value|Digilog|Tair|2020-03-10|2020-03-10|hours_above|27"),
    ("kilos de tomate de primera cosechados por Digilog en la semana 11 de 2020", None,
     "value|Digilog|ProdA|2020-03-09|2020-03-15|period_sum"),
    ("cosecha total (A+B) de AICU en abr-2020", None, "value|AICU|ProdTot|2020-04-01|2020-04-30|period_sum"),
    ("kg/m2 de tomate de segunda que cosecho Automatoes en todo el ciclo", None,
     "value|Automatoes|ProdB|2019-12-16|2020-05-29|period_sum"),
    ("utilidad neta de Referencia en toda la temporada", None,
     "value|Reference|Profit|2019-12-16|2020-05-29|period_sum"),
    ("ventas de tomate de IUACAAS en lo que va de la temporada", "2020-05-30",
     "value|IUACAAS|Income|2019-12-16|2020-05-29|period_sum"),
    ("kg por kWh de iluminacion en Automatoes en abril 2020", None,
     "ratio|Automatoes|ProdTot/ElecTot|2020-04-01|2020-04-30|period_sum"),
    ("eficiencia de la calefaccion en kg/MJ de IUACAAS en toda la temporada", None,
     "ratio|IUACAAS|ProdTot/Heat_cons|2019-12-16|2020-05-29|period_sum"),
    ("que equipo tuvo la mayor ganancia neta en la temporada", None,
     "argmax|*|Profit|2019-12-16|2020-05-29|period_sum"),
    ("quien gasto menos en calefaccion en enero de 2020", None,
     "argmin|*|CostHeat|2020-01-01|2020-01-31|period_sum"),
    ("cuanto costo la calefaccion en Automatoes el 10 de marzo", None,
     "value|Automatoes|CostHeat|2020-03-10|2020-03-10|period_sum"),
    ("cuanto cosot la calefacion en Digilgo la semana del 9 de marzo", None,
     "value|Digilog|CostHeat|2020-03-09|2020-03-15|period_sum"),
    ("costo de calefaccion del 30 de marzo al 5 de abril en AICU", None,
     "value|AICU|CostHeat|2020-03-30|2020-04-05|period_sum"),
    # redacciones generales agregadas el 2026-10-21 (escritas a mano, no tomadas de ningun conjunto de evaluacion)
    ("¿Cuántas horas superó la temperatura los 24 °C en Digilog el 2020-03-02?", None,
     "value|Digilog|Tair|2020-03-02|2020-03-02|hours_above|24"),
    ("¿Cuántas horas no estuvo la humedad entre 60 y 90 % en AICU el 2020-03-04?", None,
     "value|AICU|Rhair|2020-03-04|2020-03-04|hours_outside|60|90"),
    ("¿Por cuántas horas se salió la temperatura de AICU del rango de 17 a 27 °C el 2020-03-04?", None,
     "value|AICU|Tair|2020-03-04|2020-03-04|hours_outside|17|27"),
    ("El 2020-03-03, ¿AICU o Digilog tuvo más humedad en promedio?", None,
     "argmax|AICU+Digilog|Rhair|2020-03-03|2020-03-03|day_mean"),
    ("Nivel medio de dióxido de carbono en el aire de Digilog el 2020-03-03", None,
     "value|Digilog|CO2air|2020-03-03|2020-03-03|day_mean"),
    ("¿A qué h fue la temp. exterior máx. el 2020-03-15?", None, "value|Exterior|Tout|2020-03-15|2020-03-15|time_max"),
    ("Dame, compartimento por compartimento, la T máx. del aire del 2020-04-02", None,
     "multi|Reference:Tair:day_max+AICU:Tair:day_max+Automatoes:Tair:day_max+Digilog:Tair:day_max+"
     "IUACAAS:Tair:day_max+TheAutomators:Tair:day_max|2020-04-02|2020-04-02"),
    ("¿Qué compartimento tuvo el mayro ingreso en toda la temporada?", None,
     "argmax|*|Income|2019-12-16|2020-05-29|period_sum"),
    ("¿Cuántos kWh de iluminación en horas pico se usaron en total en AICU del 2 al 8 de marzo?", None,
     "value|AICU|ElecHigh|2020-03-02|2020-03-08|period_sum"),
    # fechas (convenciones de docs/criterio_preguntas.md, seccion 4)
    ("costo de calefaccion en AICU del lunes 2 al domingo 8 de marzo de 2020", None,
     "value|AICU|CostHeat|2020-03-02|2020-03-08|period_sum"),
    ("costo de calefaccion en AICU la semana que terminó ayer", "2020-03-16",
     "value|AICU|CostHeat|2020-03-09|2020-03-15|period_sum"),
    ("costo de calefaccion en AICU en 2020-03", None, "value|AICU|CostHeat|2020-03-01|2020-03-31|period_sum"),
    ("costo de calefaccion en AICU en la semana 2020-W12", None, "value|AICU|CostHeat|2020-03-16|2020-03-22|period_sum"),
    ("costo de calefaccion en AICU este mes", "2020-03-12", "value|AICU|CostHeat|2020-03-01|2020-03-12|period_sum"),
    ("costo de calefaccion en AICU en lo que va de la temporada", "2020-03-12",
     "value|AICU|CostHeat|2019-12-16|2020-03-12|period_sum"),
    ("costo de calefaccion en AICU desde el inicio de la temporada hasta ayer", "2020-03-12",
     "value|AICU|CostHeat|2019-12-16|2020-03-11|period_sum"),
    ("¿Costo de MO en comp. Ref., mar. 2020?", None, "value|Reference|CostLabor|2020-03-01|2020-03-31|period_sum"),
    # agregados el 2026-10-23, antes del cuarto retenido: "hoy" como dia, "Prod." y un codigo explicito
    ("¿cuántas horas estuvo hoy la temperatura fuera de 17 a 27 en AICU?", "2020-04-10",
     "value|AICU|Tair|2020-04-10|2020-04-10|hours_outside|17|27"),
    ("¿cuánto costó la calefacción de AICU hasta hoy?", "2020-04-10",
     "value|AICU|CostHeat|2019-12-16|2020-04-10|period_sum"),
    ("¿Prod. de cl. B de Digilog en marzo de 2020?", None, "value|Digilog|ProdB|2020-03-01|2020-03-31|period_sum"),
    ("¿Qué temperatura máxima alcanzó la tubería de calefacción de riel (PipeLow) de AICU el 2020-03-10?", None,
     "value|AICU|PipeLow|2020-03-10|2020-03-10|day_max"),
]


def test_parser_handmade_cases():
    from ctxopt import nlparse
    ds, tr, _ = real_econ()
    P = nlparse.RuleParser(tr.day_str)
    bad = [(t, today, P.parse_key(t, today), want) for t, today, want in PARSER_CASES
           if P.parse_key(t, today) != want]
    assert not bad, bad


def test_parser_abstains_when_ambiguous():
    from ctxopt import nlparse
    ds, tr, _ = real_econ()
    P = nlparse.RuleParser(tr.day_str)
    assert P.parse_key("costo de calefaccion en Automatos en marzo") is None       # Automatoes o Automators
    # sin compartimento: los seis, y lo dice (antes se abstenia; la app debe entender preguntas abiertas)
    assert P.parse_key("costo de calefaccion en marzo").startswith("multi|Reference:CostHeat:period_sum+AICU:")
    assert P.assumed == ["sin compartimento: los seis"]
    assert P.parse_key("costo de calefaccion en AICU la semana pasada") is None    # relativa sin fecha de hoy
    assert P.parse_key("costo de electricidad en horas pico de AICU en marzo") is None   # fuera de alcance
    assert nlparse.osa("aicu", "aiuc") == 1 and nlparse.osa("automatoes", "automators") == 1


def test_parser_defaults_and_new_kinds():
    """Preguntas abiertas: ultimo valor, fecha y compartimento supuestos (y dichos), maximo de un periodo,
    ventanas que terminan hoy, fechas con el mes primero y lo que el AGC 2019 no mide."""
    from ctxopt import nlparse
    ds, tr, _ = real_econ()
    P = nlparse.RuleParser(tr.day_str)
    six = lambda var, kind, d: "multi|" + "+".join("%s:%s:%s" % (c, var, kind) for c in nlparse.COMPARTMENTS) + "|%s|%s" % (d, d)  # noqa: E731
    cases = [
        ("¿Cuál es la última temperatura registrada?", "2020-04-10", six("Tair", "last", "2020-04-10"),
         ["sin fecha: hoy (2020-04-10)", "sin compartimento: los seis"]),
        ("¿A cuánto está la temperatura en AICU?", "2020-04-10", "value|AICU|Tair|2020-04-10|2020-04-10|last",
         ["sin fecha: hoy (2020-04-10)"]),
        ("¿Qué compartimento tiene la temperatura más alta ahorita?", "2020-04-10",
         "argmax|*|Tair|2020-04-10|2020-04-10|last", ["sin fecha: hoy (2020-04-10)"]),
        ("¿Cuál fue la temperatura máxima en la última semana en AICU?", "2020-04-10",
         "value|AICU|Tair|2020-04-04|2020-04-10|period_max", []),
        ("humedad mínima de los últimos 3 días en Digilog", "2020-04-10",
         "value|Digilog|Rhair|2020-04-08|2020-04-10|period_min", []),
        ("¿Cómo va la ganancia de AICU?", "2020-04-10", "value|AICU|Profit|2019-12-16|2020-04-10|period_sum",
         ["sin fecha: lo que va de la temporada (2019-12-16 al 2020-04-10)"]),
        ("temperatura de hoy en AICU", "2020-04-10", "value|AICU|Tair|2020-04-10|2020-04-10|day_mean",
         ["sin estadística: el promedio del día"]),
        ("costo de calefaccion de AICU de diciembre 16 de 2019 a mayo 29 de 2020", None,
         "value|AICU|CostHeat|2019-12-16|2020-05-29|period_sum", []),
        ("Desde el primero del mes hasta hoy, ¿cuál compartimento ha pagado menos por el CO2?", "2020-04-10",
         "argmin|*|CostCO2|2020-04-01|2020-04-10|period_sum", []),
    ]
    for text, today, want, assumed in cases:
        assert P.parse_key(text, today) == want, (text, P.parse_key(text, today), P.why)
        assert P.assumed == assumed, (text, P.assumed)
    assert P.parse_key("¿Cuánto llovió ayer?", "2020-04-10") is None and P.why == "lluvia"
    assert P.parse_key("la ultima semana en AICU temperatura maxima") == P.parse_key(
        "temperatura maxima de AICU la ultima semana")          # sin fecha de hoy no hay ventana relativa
    assert P.parse_key("costo de calefaccion de AICU el 12 de abril de 2020") is not None


def test_new_kinds_match_reference():
    """Ultimo valor y maximo o minimo de un periodo: la referencia de pandas, el ejecutor de la herramienta y el
    lector exacto sobre los datos completos dan lo mismo, en variables de 5 min y diarias."""
    from ctxopt import queries as Q, tools
    from ctxopt.queries import Part
    ds, tr, _ = real_econ()
    O, ex = Q.OracleEcon(ds), tools.Executor(tr)
    cases = [Part("AICU", "Tair", 100, 100, "last"), Part("Digilog", "CO2air", 165, 165, "last"),
             Part("AICU", "Tair", 100, 106, "period_max"), Part("Reference", "Rhair", 137, 165, "period_min"),
             Part("IUACAAS", "CostHeat", 100, 106, "period_max"), Part("Exterior", "Tout", 0, 165, "period_max"),
             Part("AICU", "Heat_cons", 60, 89, "period_min")]
    for p in cases:
        ref, got = O.stat(p), ex.part(p)
        assert got is not None and abs(got - ref) <= Q.num_tol(p.var, ref, 0.01), (p, ref, got)
    when = O.last_when(Part("AICU", "Tair", 165, 165, "last"))
    assert when.startswith(tr.day_str[165]) and ex.last_time(Part("AICU", "Tair", 165, 165, "last")) == when[-5:]


def test_root_calc_line_covers_all_parts():
    """Utilidad por cobertura: la linea de calculo de la raiz vale SCALE por cada parte que responde (todo el
    ranking o cociente, o cada valor de una pregunta de varias partes); la de un nodo, SCALE."""
    from ctxopt import tools, tokens
    from ctxopt.queries import Part
    from ctxopt.utility import SCALE
    ds, tr, _ = real_econ()
    ex, tc = tools.Executor(tr), tokens.TokenCounter()
    cs = ["AICU", "Digilog", "Reference"]
    rank = [Part(c, "CostHeat", 100, 106, "period_sum") for c in cs]
    opts = tools.calc_options(tr, "argmin", rank, ex, tc)
    # la raíz ofrece la línea completa y, desde v10, la resumida: un punto menos por parte y menos tokens
    assert [u for i, _, _, u, _ in opts if i == 0] == [SCALE * 3, (SCALE - 1) * 3]
    assert all(u == SCALE and cl for i, _, _, u, cl in opts if i != 0)
    one = tools.calc_options(tr, "value", rank[:1], ex, tc)
    assert [u for i, _, _, u, _ in one if i == 0] == [SCALE, SCALE - 1]
    for o in (opts, one):
        full, short = [(t, c) for i, t, c, _, _ in o if i == 0]
        assert short[1] < full[1] and short[0].split("\n")[0] == tools.ROOT_SHORT and len(short[0].split("\n")) == 2
        assert short[0].split(" = ")[-1].split(",")[0] == full[0].split(" = ")[-1].split(",")[0]     # mismo resultado


def test_llm_parser_time_question_constraint():
    """Preguntar la hora restringe el tipo de Qwen3 a la hora del maximo (v9); contar horas no la activa."""
    from ctxopt import llmparse, nlparse
    t = lambda x: nlparse.correct_typos(nlparse.normalize(x))  # noqa: E731
    for q in ["Exterior, 24 de diciembre de 2019: ¿a qué h fue el máx. de temp. ext. (Tout)?",
              "¿A qué hora se alcanzó la temperatura más alta en AICU el 3 de marzo?",
              "¿En qué momento del día tuvo Digilog el CO2 más alto el 2020-04-01?"]:
        assert llmparse.ASKS_TIME.search(t(q)) and not llmparse.ASKS_MIN.search(t(q)), q
    for q in ["¿Cuántas horas estuvo la temperatura por encima de 25 °C en AICU el 2020-04-01?",
              "Consumo de electricidad en horas pico de AICU en marzo",
              "¿Cuál fue la temperatura máxima en AICU el 2020-04-01?"]:
        assert not llmparse.ASKS_TIME.search(t(q)), q
    assert llmparse.ASKS_MIN.search(t("¿A qué hora fue la temperatura mínima en AICU el 2020-04-01?"))


def test_llm_json_to_frame():
    from ctxopt import nlparse
    ds, tr, _ = real_econ()
    S = tr.day_str
    f = nlparse.llm_json_to_frame({"op": "value", "comp": "AICU", "var": "Rhair", "den": None,
                                   "tipo": "hours_outside", "desde": "2020-04-24", "hasta": "2020-04-24",
                                   "lo": 60, "hi": 90}, S)
    from ctxopt.semantic import frame_key
    assert frame_key(f[0], f[1], S) == "value|AICU|Rhair|2020-04-24|2020-04-24|hours_outside|60|90"
    f = nlparse.llm_json_to_frame({"op": "argmax", "comp": "*", "var": "Profit", "desde": "2019-12-01",
                                   "hasta": "2020-06-30"}, S)
    assert frame_key(f[0], f[1], S) == "argmax|*|Profit|2019-12-16|2020-05-29|period_sum"
    assert nlparse.llm_json_to_frame({"op": "value", "comp": "Nadie"}, S) is None
    assert "Fecha de hoy: 2020-03-16" in nlparse.llm_prompt("x", "2020-03-16")


def test_semantic_files_consistent():
    """Los archivos de data/semantic/ coinciden con el generador y tienen la forma pedida."""
    import collections
    from ctxopt import semantic
    ds, tr, qs = real_econ()
    S = tr.day_str
    rows = semantic.read_csv(os.path.join(semantic.SEM_DIR, "canonical.csv"))
    assert [(r["qid"], r["frame"], r["text"]) for r in rows] == [(q.qid, semantic.query_key(q, S), q.text)
                                                                 for q in qs]
    pp = os.path.join(semantic.SEM_DIR, "paraphrases.csv")
    cp = os.path.join(semantic.SEM_DIR, "contrast.csv")
    if not (os.path.exists(pp) and os.path.exists(cp)):
        raise Skip("faltan paraphrases.csv o contrast.csv")
    para = semantic.load_paraphrases()
    per = collections.Counter(p["qid"] for p in para)
    assert set(per) == {q.qid for q in qs} and set(per.values()) == {10}
    assert len({p["pid"] for p in para}) == len(para)
    assert {p["category"] for p in para} <= set(semantic.CATEGORIES)
    assert all(p["today"] for p in para if p["category"] == "fecha_relativa")
    frames = {r["pair_id"]: (r["frame_a"], r["frame_b"]) for r in
              semantic.read_csv(os.path.join(semantic.SEM_DIR, "contrast_frames.csv"))}
    con = semantic.load_contrast()
    assert {r["pair_id"]: (r["frame_a"], r["frame_b"]) for r in con} == frames
    assert all(r["text_a"].strip() and r["text_b"].strip() and r["text_a"] != r["text_b"] for r in con)


# ---------------------------------------------------------------------------
# opcion de herramienta (L3), analizadores y conjunto retenido
# ---------------------------------------------------------------------------
def test_dp_closing_options_match_brute_force():
    rng = random.Random(11)
    for t in range(500):
        inst = random_instance(rng, rng.randint(1, 8))
        inst.opt_close = np.array([rng.random() < 0.3 for _ in range(inst.N)])
        B = rng.randint(0, 40)
        r = knapsack.solve(inst, B)
        assert (r["util"], r["cost"]) == knapsack.brute_force(inst, B), t
        # una opcion que cierra no deja descendientes elegidos
        chosen = {int(np.searchsorted(inst.opt_ptr, o, side="right") - 1): o for o in r["local"]}
        for i, o in chosen.items():
            if inst.opt_close[o]:
                assert not any(i < j < inst.skip[i] for j in chosen), t


def test_greedy_with_closing_options_feasible_and_below_dp():
    """El greedy con herramienta respeta los cierres, el presupuesto y nunca supera a la DP."""
    rng = random.Random(12)
    for t in range(400):
        inst = random_instance(rng, rng.randint(1, 10))
        inst.opt_close = np.array([rng.random() < 0.3 for _ in range(inst.N)])
        B = rng.randint(0, 40)
        g, d = baselines.greedy(inst, B), knapsack.solve(inst, B)
        assert g["cost"] <= B and g["util"] <= d["util"], t
        chosen = {int(np.searchsorted(inst.opt_ptr, o, side="right") - 1): o for o in g["local"]}
        for i, o in chosen.items():
            assert i == 0 or inst.parent[i] in chosen, t                      # precedencia
            if inst.opt_close[o]:
                assert not any(i < j < inst.skip[i] for j in chosen), t       # nada debajo de un cierre


def test_greedy_tool_on_real_queries():
    from ctxopt import pipeline, tools, tokens
    tr, qs = _all_reference_queries()
    ex, tc = tools.Executor(tr), tokens.TokenCounter()
    for q in qs[::5]:
        op = __import__("ctxopt.semantic", fromlist=["x"]).query_op(q)
        d = pipeline.select("dp_tool", tr, q, 2048, tool=(ex, tc), op=op)
        g = pipeline.select("greedy_tool", tr, q, 2048, tool=(ex, tc), op=op)
        assert g["tokens"] <= 2048 and g["util"] <= d["util"], q.qid


def _all_reference_queries():
    from ctxopt import semantic
    ds, tr, _ = real_econ()
    qs = econ_and_contrast_queries()
    return tr, qs + list(real()[2])


def test_tool_executor_matches_references():
    """El calculo de la herramienta (lector exacto sobre los datos completos) contra Oracle/OracleEcon."""
    from ctxopt import semantic, tools
    tr, qs = _all_reference_queries()
    ex = tools.Executor(tr)
    bad = []
    for q in qs:
        op = semantic.query_op(q)
        vals, comb = ex.answer(op, q.parts)
        if op == "multi":
            pred = {p.key: v for p, v in zip(q.parts, vals)}
        elif op == "value":
            pred = vals[0]
        else:
            pred = comb
        if not queries.grade(q, pred)[0]:
            bad.append((q.qid, pred))
        # el valor tal como se escribe en la linea de calculo tambien cumple la tolerancia
        if op == "value" and q.kind == "num":
            shown = float(tools._num(vals[0]))
            if not queries.grade(q, shown)[0]:
                bad.append((q.qid, "formato", shown))
    assert not bad, bad


def test_dp_tool_context():
    from ctxopt import pipeline, semantic, tokens, tools
    tr, qs = _all_reference_queries()
    ex, tc = tools.Executor(tr), tokens.TokenCounter()
    for q in qs[::5]:
        op = semantic.query_op(q)
        for B in (512, 2048):
            r = pipeline.select("dp_tool", tr, q, B, tool=(ex, tc), op=op)
            assert r["tokens"] <= B and r["calc_chosen"] >= 1, (q.qid, B, r["calc_chosen"])
            lines = r["text"].split("\n")
            ci = [i for i, x in enumerate(lines) if x.startswith("Cálculo")]
            assert ci == list(range(len(lines) - len(ci), len(lines))), q.qid      # el resultado va al final
            if B == 2048:
                assert ci, q.qid
                # una eleccion nombra al elegido y descarta a los demas candidatos
                if op in ("argmax", "argmin"):
                    vals, comb = ex.answer(op, q.parts)
                    others = [p.comp for p in q.parts if p.comp != comb]
                    assert lines[ci[-1]].endswith("= %s, no %s" % (comb, " ni ".join(others))), lines[ci[-1]]
                if op == "value" and q.parts[0].kind == "argmax_day":
                    assert lines[ci[-1]].endswith(", no otro día"), lines[ci[-1]]


def test_normalize_frame_equivalences():
    from ctxopt import semantic
    ds, tr, _ = real_econ()
    S = tr.day_str
    w0, w1 = S.index("2020-03-09"), S.index("2020-03-15")
    k = semantic.frame_key("value", [queries.Part("AICU", "Irr", w0, w1, "week_sum")], S)
    assert semantic.normalize_key(k, S) == "value|AICU|Irr|2020-03-09|2020-03-15|period_sum"
    k = semantic.frame_key("value", [queries.Part("AICU", "Tair", w0, w1, "week_mean")], S)
    assert semantic.normalize_key(k, S) == k                     # variable de 5 min: no cambia
    parts = [queries.Part("AICU", v, w0, w0, "day_mean", key=v) for v in ("CO2air", "Tair", "Rhair")]
    assert semantic.frame_key("multi", parts, S) == semantic.frame_key("multi", parts[::-1], S)


def test_rule_parser_on_design_sets():
    """Reglas sobre todo el conjunto de diseno (canonicas, parafrasis y pares; economico y de estres)."""
    from ctxopt import nlparse, semantic
    ds, tr, _ = real_econ()
    S = tr.day_str
    P = nlparse.RuleParser(S)
    N = lambda k: semantic.normalize_key(k, S)  # noqa: E731
    canon = {r["qid"]: r["frame"] for r in semantic.read_csv(os.path.join(semantic.SEM_DIR, "canonical.csv"))}
    stress = {r["qid"]: r for r in semantic.read_csv(os.path.join(semantic.SEM_DIR, "canonical_stress.csv"))}
    items = [(r["text"], None, r["frame"]) for r in stress.values()]
    sp = os.path.join(semantic.SEM_DIR, "stress_paraphrases.csv")
    if os.path.exists(sp):
        items += [(r["text"], r["today"] or None, stress[r["qid"]]["frame"]) for r in semantic.read_csv(sp)]
    items += [(p["text"], p["today"], canon[p["qid"]]) for p in semantic.load_paraphrases()]
    items += [(r["text_" + x], r["today"], r["frame_" + x]) for r in semantic.load_contrast() for x in "ab"]
    bad = [(t, P.parse_key(t, td), N(f)) for t, td, f in items if P.parse_key(t, td) != N(f)]
    assert len(bad) <= 0.01 * len(items), bad[:5]


def test_llmparse_schema_helpers():
    from ctxopt import llmparse, semantic
    ds, tr, _ = real_econ()
    S = tr.day_str
    assert llmparse._numbers("horas fuera de 17 a 27 grados el 2020-03-10 en la semana 11") == [17.0, 27.0]
    assert llmparse._numbers("mas de 650 ppm de co2 el 3 de marzo de 2020") == [650.0]
    P = llmparse.ConstrainedLLMParser.__new__(llmparse.ConstrainedLLMParser)
    d = S.index("2020-04-24")
    op, parts = P._frame("value", ["Rhair"], ["AICU"], "horas_fuera_de_rango", d, d, 60.0, 90.0)
    assert semantic.frame_key(op, parts, S) == "value|AICU|Rhair|2020-04-24|2020-04-24|hours_outside|60|90"
    op, parts = P._frame("multi", ["Tair", "Irr"], ["AICU"], "promedio", d - 3, d + 3, None, None)
    assert [p.kind for p in parts] == ["week_mean", "period_sum"]
    assert set(llmparse.VARS_ES.values()) <= set(__import__("ctxopt.data", fromlist=["VAR"]).VAR)


def test_holdout_files_untouched():
    """Los conjuntos retenidos no cambiaron desde que se escribieron (SHA1SUMS) y tienen la forma pedida."""
    import collections
    import hashlib
    from ctxopt import semantic
    sets = [s for s in ("holdout", "holdout2", "holdout3", "holdout4", "holdout5", "holdout6", "holdout7")
            if os.path.exists(os.path.join(semantic.SEM_DIR, s, "SHA1SUMS"))]
    if not sets:
        raise Skip("sin conjuntos retenidos")
    for s in sets:
        d = os.path.join(semantic.SEM_DIR, s)
        for line in open(os.path.join(d, "SHA1SUMS")):
            h, path = line.split()
            assert hashlib.sha1(open(os.path.join(ROOT, path), "rb").read()).hexdigest() == h, (s, path)
        pe = semantic.read_csv(os.path.join(d, "paraphrases_econ.csv"))
        ps = semantic.read_csv(os.path.join(d, "paraphrases_stress.csv"))
        assert set(collections.Counter(r["qid"] for r in pe).values()) == {10} and len(pe) == 400, s
        assert set(collections.Counter(r["qid"] for r in ps).values()) == {3} and len(ps) == 180, s


def test_trie_best_matches_exhaustive():
    """
    Búsqueda de costo uniforme sobre el trie de candidatos (llmparse.trie_best, v10): elige el mismo candidato que
    sumar las log-probabilidades de cada uno, con menos consultas al modelo. Modelo falso determinista; incluye
    candidatos vacíos, repetidos y uno que es prefijo de otro.
    """
    from ctxopt.llmparse import trie_best
    rng, V = random.Random(3), 12

    def dist(path):
        r = np.random.default_rng(abs(hash(path)) % (2 ** 32))
        x = r.normal(size=V) * 2
        return x - np.log(np.exp(x).sum())
    calls_trie = calls_all = 0
    for _ in range(600):
        n = rng.randint(1, 12)
        seqs = [tuple(rng.randrange(V) for _ in range(rng.randint(0, 5))) for _ in range(n)]
        if n > 2 and rng.random() < 0.3:
            seqs.append(seqs[0] + (rng.randrange(V),))               # el primero es prefijo de este
            seqs.append(seqs[1])                                     # un repetido
        calls = [0]

        def rows(chain, m0):
            calls[0] += 1
            return [dist(chain[:m]) for m in range(m0, len(chain) + 1)]
        j = trie_best(seqs, rows)
        tot = [sum(dist(q[:m])[q[m]] for m in range(len(q))) for q in seqs]
        best = max(range(len(seqs)), key=lambda i: (tot[i], -i))
        assert seqs[j] == seqs[best] and j == seqs.index(seqs[best]), (seqs, j, best)
        calls_trie += calls[0]
        calls_all += len(seqs)
    assert calls_trie < calls_all                                    # comparte prefijos y poda


def test_verifier():
    """Verificador de la respuesta (verify.py, v10): confirma, corrige o deja pasar si no hubo cálculo."""
    from ctxopt import verify
    A = verify.apply
    assert A(56.8, 56.8) == (56.8, verify.IGUAL)
    assert A(56.83, 56.8) == (56.83, verify.IGUAL)                   # mismo número con el redondeo de la línea
    assert A(6.67, 56.8) == (56.8, verify.CORREGIDA)
    assert A(None, 56.8) == (56.8, verify.CORREGIDA)
    assert A("reference", "Reference") == ("reference", verify.IGUAL)
    assert A(None, "Reference") == ("Reference", verify.CORREGIDA)   # "Ref." no se pudo leer como compartimento
    assert A("2020-03-22", "2020-03-16") == ("2020-03-16", verify.CORREGIDA)
    assert A("14:05", "14:05") == ("14:05", verify.IGUAL)
    assert A(12.0, None) == (12.0, verify.SIN_CALCULO)               # la línea no cupo: pasa la del LLM
    assert A({"Tair": 21.3, "Rhair": 70.0}, {"Tair": 21.3, "Rhair": 75.2}) == (
        {"Tair": 21.3, "Rhair": 75.2}, verify.CORREGIDA)
    assert A({"Tair": 21.3, "CO2air": 500.0}, {"Tair": 21.3}) == ({"Tair": 21.3, "CO2air": 500.0}, verify.IGUAL)
    assert A(None, {"Tair": 21.3}) == ({"Tair": 21.3}, verify.CORREGIDA)


def test_tool_answer_matches_references():
    """
    Lo que el verificador toma como resultado de la herramienta (pipeline.select -> tool_answer) es correcto
    contra las referencias exactas, con presupuesto completo, chico y adaptativo; con B grande siempre existe.
    """
    from ctxopt import pipeline, semantic, tokens, tools, verify
    tr, qs = _all_reference_queries()
    ex, tc = tools.Executor(tr), tokens.TokenCounter()
    for q in qs[::3]:
        op = semantic.query_op(q)
        for B, th in ((2048, None), (2048, 0.5), (160, None)):
            r = pipeline.select("dp_tool", tr, q, B, tool=(ex, tc), op=op, theta=th)
            ta = r["tool_answer"]
            if B == 2048:
                assert ta is not None, (q.qid, th)
            if ta is None or (isinstance(ta, dict) and len(ta) < len(q.parts)):
                continue
            final, st = verify.apply(None, ta)
            assert st == verify.CORREGIDA and queries.grade(q, final)[0], (q.qid, B, th, ta, q.answer)


def test_stepped_budget():
    """
    Presupuesto por niveles (pipeline.select_stepped, v10): devuelve el primer nivel en que cabe el resultado
    completo de la herramienta; con las preguntas de referencia basta el primero (128) y la respuesta que
    determina es correcta. Con un primer nivel demasiado chico sube al siguiente.
    """
    from ctxopt import pipeline, semantic, tokens, tools, verify
    tr, qs = _all_reference_queries()
    ex, tc = tools.Executor(tr), tokens.TokenCounter()
    for q in qs[::3]:
        op = semantic.query_op(q)
        s = pipeline.select_stepped(tr, q, (ex, tc), op)
        assert s["tokens"] <= s["B"] and pipeline.tool_answer_complete(s, q.parts), q.qid
        assert s["B"] == 128, (q.qid, s["B"], s["tokens"])
        assert queries.grade(q, verify.apply(None, s["tool_answer"])[0])[0], q.qid
        t = pipeline.select_stepped(tr, q, (ex, tc), op, levels=(16, 128))
        assert t["B"] == 128 and t["level"] == 1, q.qid


def test_text_evidence_is_sound():
    """
    Restricciones por evidencia del texto del analizador Qwen3 (llmparse.text_evidence, v10): en todos los
    textos de diseño (canónicas, paráfrasis y pares contrastivos) ninguna excluye el marco de referencia.
    """
    from ctxopt import data, llmparse, nlparse, semantic
    if not os.path.isdir(DATA):
        raise Skip("sin datos")
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import run_experiments as RE
    ds_e, ds_b = data.load(DATA, econ=True), data.load(DATA)
    S = [str(d)[:10] for d in ds_e.days]
    money = {llmparse.VARS_ES[k] for k in llmparse.MONEY_VARS}
    acted = 0
    for iid, group, fam, cat, text, today, ref in RE.system_items(ds_e, ds_b, "design"):
        op, parts = semantic.parse_frame_key(semantic.normalize_key(semantic.query_key(ref, S), S), S)
        norm = nlparse.normalize(text)
        ev = llmparse.text_evidence(nlparse.correct_typos(norm), norm, text)
        vs = [p.var for p in parts]
        if ev["ratio"]:
            assert op == "ratio", (iid, text)
        elif len(ev["codes"]) >= 2:
            assert op == "multi", (iid, text)
        elif len(ev["named"]) == 1:
            assert op not in ("argmax", "argmin"), (iid, text)
        if ev["codes"] and op != "ratio":
            assert set(ev["codes"]) <= set(vs) if op == "multi" else vs[0] == ev["codes"][0], (iid, text)
        if ev["money"] and op in ("value", "argmax", "argmin") and not ev["codes"]:
            assert vs[0] in money, (iid, text)
        if ev["sense"] and op in ("argmax", "argmin"):
            assert (ev["sense"] == "up") == (op == "argmax"), (iid, text)
        named = set(ev["codes"]) | set(ev["named_vars"])
        if op == "multi" and len(named) >= 2:
            assert set(vs) <= named, (iid, text)
        acted += bool(ev["ratio"] or ev["codes"] or ev["money"] or len(ev["named"]) == 1)
    assert acted > 300


# ---------------------------------------------------------------------------
# v11: resolver un desacuerdo entre los dos analizadores (checks, confidence, consensus)
# ---------------------------------------------------------------------------
# diseño y retenidos 1 a 6 eran los vistos al diseñar v11; el 7 se agregó después de su corrida única (0 rechazos)
SEEN_SETS = ("design", "holdout", "holdout2", "holdout3", "holdout4", "holdout5", "holdout6", "holdout7")


def test_checks_never_reject_reference():
    """
    Requisito de v11: en todos los textos ya vistos (diseño y retenidos 1 a 7) ninguna comprobación de
    ctxopt/checks.py, ni las activas ni las descartadas, rechaza el marco de referencia. La lista de conjuntos
    está escrita a mano: esta prueba no recorre un retenido nuevo.
    """
    from ctxopt import checks, data, semantic
    if not os.path.isdir(DATA):
        raise Skip("sin datos")
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import run_experiments as RE
    ds_e, ds_b = data.load(DATA, econ=True), data.load(DATA)
    S = [str(d)[:10] for d in ds_e.days]
    C = checks.Checker(S, rules=checks.RULES + checks.DISCARDED)
    n = acted = 0
    for which in SEEN_SETS:
        if which != "design" and not os.path.exists(os.path.join(semantic.SEM_DIR, which, "paraphrases_econ.csv")):
            continue
        for iid, group, fam, cat, text, today, ref in RE.system_items(ds_e, ds_b, which):
            key = semantic.normalize_key(semantic.query_key(ref, S), S)
            ev = C.evidence(text, today)
            assert not C.reasons(key, ev), (which, iid, text, key, C.reasons(key, ev))
            n += 1
            acted += any(ev[k] for k in ("asks_date", "asks_time", "asks_comp", "asks_each", "asks_hours", "says_max",
                                         "says_mean"))
    assert n >= 772 and acted > 0.4 * n, (n, acted)


def test_checks_structural_validity():
    """Validez estructural (checks.invalid): marcos del esquema pasan y marcos sin sentido se rechazan."""
    from ctxopt import checks
    from ctxopt.queries import Part
    P = Part
    six = ["Reference", "AICU", "Automatoes", "Digilog", "IUACAAS", "TheAutomators"]
    good = [
        ("value", [P("AICU", "Tair", 10, 10, "day_max")]),
        ("value", [P("AICU", "Tair", 10, 10, "time_max")]),
        ("value", [P("AICU", "Irr", 7, 13, "argmax_day")]),
        ("value", [P("AICU", "Tair", 7, 13, "week_mean")]),
        ("value", [P("AICU", "Tair", 10, 10, "hours_above", thr=25.0)]),
        ("value", [P("AICU", "Rhair", 7, 13, "hours_outside", thr=60.0, thr2=90.0)]),
        ("value", [P("Exterior", "Tout", 10, 10, "time_max")]),
        ("value", [P("AICU", "CostHeat", 0, 165, "period_sum")]),
        ("ratio", [P("AICU", "ProdTot", 0, 165, "period_sum"), P("AICU", "Heat_cons", 0, 165, "period_sum")]),
        ("argmax", [P(c, "Profit", 0, 165, "period_sum") for c in six]),
        ("argmin", [P(c, "Tair", 10, 10, "day_mean") for c in six[:2]]),
        ("multi", [P("AICU", v, 10, 10, "day_mean", key=v) for v in ("Tair", "Rhair", "CO2air")]),
        ("multi", [P(c, "CO2air", 10, 10, "day_max", key=c) for c in six]),
    ]
    for op, parts in good:
        assert checks.invalid(op, parts) == [], (op, parts, checks.invalid(op, parts))
    bad = [
        ("value", [P("AICU", "Tair", 10, 10, "argmax_day")]),               # el día del máximo de un solo día
        ("value", [P("AICU", "Tair", 7, 13, "time_max")]),                  # la hora del máximo de una semana
        ("value", [P("AICU", "Tair", 7, 13, "day_max")]),                   # el máximo del día sin un día
        ("value", [P("AICU", "Tair", 7, 12, "week_mean")]),                 # una semana de seis días
        ("value", [P("AICU", "Tair", 10, 10, "hours_above")]),              # horas sobre un umbral sin umbral
        ("value", [P("AICU", "Tair", 10, 10, "hours_outside", thr=27.0, thr2=17.0)]),
        ("value", [P("AICU", "Tair", 10, 10, "day_max", thr=25.0)]),        # umbral en un tipo que no lo usa
        ("value", [P("AICU", "Irr", 10, 10, "day_max")]),                   # máximo del día de una variable diaria
        ("value", [P("AICU", "Tair", 7, 13, "period_sum")]),                # suma de una variable de 5 minutos
        ("value", [P("AICU", "Tout", 10, 10, "day_max")]),                  # variable exterior en un compartimento
        ("value", [P("Exterior", "Tair", 10, 10, "day_max")]),
        ("ratio", [P("AICU", "CostHeat", 0, 165, "period_sum"), P("AICU", "Heat_cons", 0, 165, "period_sum")]),
        ("ratio", [P("AICU", "ProdTot", 0, 165, "period_sum"), P("Digilog", "Heat_cons", 0, 165, "period_sum")]),
        ("argmax", [P("AICU", "Profit", 0, 165, "period_sum")]),            # ranking de un solo compartimento
        ("argmax", [P(c, "Tair", 10, 10, "time_max") for c in six]),        # ranking de horas del día
        ("multi", [P("AICU", "Tair", 10, 10, "day_mean", key="Tair")]),     # varios datos con uno solo
        ("multi", [P(c, "CO2air", 10, 10, "day_max", key=c) for c in six[:3]]),
    ]
    for op, parts in bad:
        assert checks.invalid(op, parts), (op, parts)


def test_checks_question_evidence():
    """Coherencia con la pregunta (checks.contradictions) en textos escritos para la prueba, no de un retenido."""
    from ctxopt import checks
    ds, tr, _ = real_econ()
    S = tr.day_str
    C = checks.Checker(S)
    cases = [
        # (texto, marco que pasa, marco que se rechaza, regla esperada)
        ("En la semana del 2020-02-03 al 2020-02-09, ¿qué día se regó más en Digilog?",
         "value|Digilog|Irr|2020-02-03|2020-02-09|argmax_day", "value|Digilog|Irr|2020-02-03|2020-02-09|period_sum", "fecha"),
        ("¿A qué hora fue la temperatura más alta en AICU el 2020-03-10?",
         "value|AICU|Tair|2020-03-10|2020-03-10|time_max", "value|AICU|Tair|2020-03-10|2020-03-10|day_max", "hora"),
        ("¿Qué compartimento tuvo la mayor ganancia neta en toda la temporada?",
         "argmax|*|Profit|2019-12-16|2020-05-29|period_sum", "value|AICU|Profit|2019-12-16|2020-05-29|period_sum",
         "compartimento"),
        ("¿Cuántas horas pasó la humedad relativa de 90 % para arriba en IUACAAS el 2020-04-02?",
         "value|IUACAAS|Rhair|2020-04-02|2020-04-02|hours_above|90", "value|IUACAAS|Rhair|2020-04-02|2020-04-02|day_mean",
         "horas"),
        ("Valor máximo de CO2 del aire en Reference el 2020-01-15",
         "value|Reference|CO2air|2020-01-15|2020-01-15|day_max", "value|Reference|CO2air|2020-01-15|2020-01-15|day_mean",
         "maximo"),
        ("Temperatura promedio de Automatoes el 2020-01-15",
         "value|Automatoes|Tair|2020-01-15|2020-01-15|day_mean", "value|Automatoes|Tair|2020-01-15|2020-01-15|day_max",
         "promedio"),
        ("Dame la temperatura y la humedad relativa promedio de AICU el 2020-03-10",
         "multi|AICU:Tair:day_mean+AICU:Rhair:day_mean|2020-03-10|2020-03-10",
         "value|AICU|Tair|2020-03-10|2020-03-10|day_mean", "completa"),
        ("¿Cuánto costó la electricidad en Digilog en marzo de 2020? En euros",
         "value|Digilog|CostElec|2020-03-01|2020-03-31|period_sum", "value|Digilog|ElecTot|2020-03-01|2020-03-31|period_sum",
         "dinero"),
    ]
    for text, good, bad, rule in cases:
        ev = C.evidence(text)
        assert C.reasons(good, ev) == [], (text, C.reasons(good, ev))
        assert rule in [r for r, _ in C.reasons(bad, ev)], (text, rule, C.reasons(bad, ev))
    # la pista de fecha no aplica si la ventana es un solo día, ni la de hora si es una semana
    ev = C.evidence("¿Cuál fue el día 2020-01-28 la temperatura máxima en AICU?")
    assert not ev["asks_date"] and C.reasons("value|AICU|Tair|2020-01-28|2020-01-28|day_max", ev) == []
    assert [r for r, _ in C.reasons("value|AICU|Tair|2020-01-28|2020-01-28|argmax_day", ev)] == ["validez"]
    # un error de dedo no inventa evidencia: "se midió" no es "medio"
    assert not C.evidence("¿Cuál fue el nivel más alto de CO2 que se midió en AICU el 2020-01-15?")["says_mean"]


def test_frame_json_matches_llmparse():
    """confidence.frame_json escribe un marco como lo escribe llmparse: al leerlo de vuelta sale el mismo marco."""
    import json
    import re
    from ctxopt import confidence, llmparse, semantic
    ds, tr, _ = real_econ()
    S = tr.day_str
    idx = {d: i for i, d in enumerate(S)}
    P = object.__new__(llmparse.ConstrainedLLMParser)          # sin modelo: solo _frame y _kind
    P.S = S
    keys = ["value|AICU|CostHeat|2020-03-09|2020-03-15|period_sum", "value|AICU|Tair|2020-03-10|2020-03-10|day_max",
            "value|Exterior|Iglob|2020-03-10|2020-03-10|time_max", "value|AICU|Irr|2020-03-09|2020-03-15|argmax_day",
            "value|AICU|Tair|2020-03-09|2020-03-15|week_mean", "value|AICU|Rhair|2020-03-10|2020-03-10|hours_outside|60|90",
            "value|AICU|Tair|2020-03-10|2020-03-10|hours_above|25.5",
            "ratio|IUACAAS|ProdTot/Heat_cons|2020-04-01|2020-04-30|period_sum",
            "argmax|*|Profit|2019-12-16|2020-05-29|period_sum", "argmin|AICU+Digilog|Tair|2020-03-10|2020-03-10|day_mean",
            "multi|AICU:Tair:day_mean+AICU:Rhair:day_mean+AICU:CO2air:day_mean|2020-03-10|2020-03-10",
            "multi|AICU:Tair:week_mean+AICU:Rhair:week_mean+AICU:Heat_cons:period_sum+AICU:Irr:period_sum|2020-03-09|2020-03-15",
            "multi|Reference:CO2air:day_max+AICU:CO2air:day_max+Automatoes:CO2air:day_max+Digilog:CO2air:day_max"
            "+IUACAAS:CO2air:day_max+TheAutomators:CO2air:day_max|2020-03-10|2020-03-10"]
    for key in keys:
        js = confidence.frame_json(key, S)
        obj = json.loads(js)
        d0, d1 = (idx[x] for x in re.findall(r"\d{4}-\d\d-\d\d", key)[-2:])
        um = obj["umbral"] or [None, None]
        comps = llmparse.COMPARTMENTS if obj["comps"] == ["todos"] else obj["comps"]
        op, parts = P._frame(llmparse.OPS_ES[obj["op"]], [llmparse.VARS_ES[v] for v in obj["vars"]], comps,
                             llmparse.TIPO_CODE[obj["tipo"]], d0, d1, um[0], (um + [None])[1])
        assert semantic.frame_key(*semantic.normalize_frame(op, parts), S) == key, (key, js)
    # los tipos que solo tienen las reglas no existen en el esquema de Qwen3
    assert confidence.frame_json("value|AICU|Tair|2020-03-09|2020-03-15|period_max", S) is None
    assert confidence.frame_json("value|AICU|Tair|2020-03-10|2020-03-10|last", S) is None
    # el orden de aparición en el texto manda en una lista y en una comparación
    js = confidence.frame_json(keys[10], S, var_order=["CO2air", "Tair"])
    assert json.loads(js)["vars"] == ["concentracion_co2", "temperatura_aire", "humedad_relativa"]
    js = confidence.frame_json(keys[9], S, comp_order=["Digilog", "AICU"])
    assert json.loads(js)["comps"] == ["Digilog", "AICU"]


def test_consensus_v11_policy():
    """Política de v11: comprobaciones (by_checks) y, si no deciden, dos votos de tres (by_votes)."""
    from ctxopt import checks, consensus as C
    ds, tr, _ = real_econ()
    K = checks.Checker(tr.day_str)
    text = "En la semana del 2020-02-03 al 2020-02-09, ¿qué día se regó más en Digilog?"
    day, total = "value|Digilog|Irr|2020-02-03|2020-02-09|argmax_day", "value|Digilog|Irr|2020-02-03|2020-02-09|period_sum"
    assert C.by_checks(K, text, None, total, day)[0] == 1            # las reglas contradicen la pregunta: gana Qwen3
    assert C.by_checks(K, text, None, day, total)[0] == 0
    k, det = C.by_checks(K, "¿Cuánto costó la calefacción en AICU en marzo de 2020?", None,
                         "value|AICU|CostHeat|2020-03-01|2020-03-31|period_sum",
                         "value|AICU|CostElec|2020-03-01|2020-03-31|period_sum")
    assert k is None and det == {"contra_reglas": [], "contra_qwen3": []}      # pasan los dos: deciden los votos
    t = C.TAU
    assert C.by_votes(t + 1, 1.0, 1.0) == 1 and C.by_votes(t + 1, 1.0, -1.0) == 1 and C.by_votes(t - 1, 1.0, 1.0) == 1
    assert C.by_votes(t + 1, -1.0, -1.0) == 0 and C.by_votes(t - 1, 1.0, -1.0) == 0 and C.by_votes(None, 1.0, None) == 0
    assert C.by_votes(t + 1) == 1 and C.by_votes(t - 1) == 0 and C.by_votes(None) == 0     # sin modelo más grande
    assert C.combine("a", "b", decide=lambda r, q: C.by_votes(t + 1, 1.0, 1.0)) == ("b", C.DESACUERDO)


def test_consensus_combine():
    """Analizador de consenso (consensus.py, v10): estados y marco elegido."""
    from ctxopt import consensus as C
    assert C.combine("a", "a") == ("a", C.ACUERDO)
    assert C.combine("a", None) == ("a", C.SOLO_REGLAS)
    assert C.combine(None, "b") == ("b", C.SOLO_QWEN)
    assert C.combine(None, None) == (None, C.NINGUNO)
    assert C.combine("a", "b") == ("a", C.DESACUERDO)                # sin juez gana el de reglas
    assert C.combine("a", "b", decide=lambda r, q: 1) == ("b", C.DESACUERDO)


def test_pareto_front_dominance():
    """
    Frontera de Pareto (experiments/pareto_frontier.py): ningún punto de la frontera está dominado por otro punto y
    todo punto fuera de ella sí lo está (por uno de la frontera). Puntos con empates y repetidos; si existe
    results/pareto.json, sus marcas de frontera deben coincidir con las que da la función.
    """
    import json
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import pareto_frontier as pf
    rng = random.Random(7)
    for _ in range(300):
        n = rng.randint(1, 25)
        pts = [(rng.randint(1, 8), rng.randint(0, 5) / 5) for _ in range(n)]
        if n > 2:
            pts.append(pts[rng.randrange(n)])                         # un punto repetido
        F = set(pf.pareto_front(pts))
        for i, p in enumerate(pts):
            dominated = any(pf.dominates(q, p) for q in pts)
            assert dominated == (i not in F), (pts, i)
            if dominated:
                assert any(pf.dominates(pts[j], p) for j in F), (pts, i)
    path = os.path.join(ROOT, "results", "pareto.json")
    if os.path.exists(path):
        for g, G in json.load(open(path, encoding="utf8"))["groups"].items():
            P = G["points"]
            F = set(pf.pareto_front([(p["prompt_tokens"], p["acc"]) for p in P]))
            assert [p["frontier"] for p in P] == [i in F for i in range(len(P))], g


# ---------------------------------------------------------------------------
def main():
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = skips = 0
    t_all = time.time()
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            status = "ok"
        except Skip as e:
            status, skips = "omitida (%s)" % e, skips + 1
        except Exception:
            status, fails = "FALLA", fails + 1
            traceback.print_exc()
        print("%-6s %-55s %6.2f s" % (status, name, time.time() - t0), flush=True)
    print("%d pruebas, %d fallas, %d omitidas, %.1f s" % (len(tests), fails, skips, time.time() - t_all))
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
