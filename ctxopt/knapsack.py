# -*- coding: utf-8 -*-
"""
Mochila sobre arbol con precedencia y eleccion multiple (MCTKP), resuelta con
programacion dinamica en preorden en O(N*B) tiempo.

Instancia: nodos 0..n-1 en preorden (0 = raiz), parent[i] < i. El nodo i tiene
opciones O_i (costo c, utilidad u enteros); elegir el nodo es elegir exactamente
una de sus opciones. Restricciones:
  (precedencia)  si se elige i, se elige parent(i);
  (resolucion)   a lo mas una opcion por nodo;
  (presupuesto)  suma de costos <= B.
Objetivo lexicografico: maximizar la utilidad total y, entre las soluciones de
utilidad maxima, minimizar los tokens. Se implementa con el valor entero
v = u*(B+1) - c, exacto en int64.

Recurrencia (subtree(i) = [i, skip[i]) en preorden):
  F_n[b] = 0
  F_i[b] = max( F_skip[i][b],  max_{o in O_i, c_o <= b}  v_o + F_{i+1}[b - c_o] )
F_0[B] es el optimo. Solo se guardan las filas que todavia se van a leer (a lo mas
altura + 2 filas vivas) y, por nodo, la decision ganadora para cada b.
Desempate determinista: excluir gana empates; entre opciones, gana la de menor
indice local (las opciones se ordenan por costo creciente).

Opciones que cierran su subarbol (opcion de herramienta, tools.py): elegir la opcion o de i
excluye a los descendientes de i, asi que su transicion es v_o + F_skip[i][b - c_o].
"""
import time

import numpy as np


class Instance:
    """Subproblema reducido para una pregunta (indices locales en preorden)."""

    def __init__(self, parent, opt_ptr, opt_cost, opt_util, opt_gid, node_gid=None, opt_close=None):
        self.parent = np.asarray(parent, dtype=np.int64)
        self.opt_ptr = np.asarray(opt_ptr, dtype=np.int64)
        self.opt_cost = np.asarray(opt_cost, dtype=np.int64)
        self.opt_util = np.asarray(opt_util, dtype=np.int64)
        self.opt_gid = np.asarray(opt_gid, dtype=np.int64)
        self.opt_close = (np.zeros(len(self.opt_cost), dtype=bool) if opt_close is None
                          else np.asarray(opt_close, dtype=bool))
        self.node_gid = node_gid
        self.n = len(self.parent)
        self.N = len(self.opt_cost)
        size = np.ones(self.n, dtype=np.int64)
        for i in range(self.n - 1, 0, -1):
            size[self.parent[i]] += size[i]
        self.skip = np.arange(self.n, dtype=np.int64) + size
        self.height = 0
        if self.n:
            depth = np.zeros(self.n, dtype=np.int64)
            for i in range(1, self.n):
                depth[i] = depth[self.parent[i]] + 1
            self.height = int(depth.max())


def reduce_instance(tree, util, B, extra=None):
    """
    Construye la instancia reducida a partir del arbol completo y un vector de
    utilidades enteras por opcion (global). Reducciones exactas:
      1) se quitan los subarboles sin utilidad positiva (solo agregarian costo);
      2) en las hojas se quitan opciones con u = 0;
      3) se quitan opciones dominadas (costo >= y utilidad <= que otra del nodo);
      4) se quitan opciones que no caben ni con el camino mas barato a la raiz.
    extra: {nodo global: [(id negativo, costo, utilidad, cierra), ...]} opciones que dependen de
    la pregunta (opcion de herramienta, tools.py); entran como una opcion mas de su nodo y, si
    cierra, excluyen a sus descendientes.
    """
    n = tree.n
    util = np.asarray(util, dtype=np.int64)
    extra = extra or {}
    # utilidad maxima por nodo y por subarbol
    node_best = np.zeros(n, dtype=np.int64)
    np.maximum.at(node_best, tree.opt_node, util)
    for i, xs in extra.items():
        node_best[i] = max(node_best[i], max(x[2] for x in xs))
    sub_best = node_best.copy()
    for i in range(n - 1, 0, -1):
        p = tree.parent[i]
        if sub_best[i] > sub_best[p]:
            sub_best[p] = sub_best[i]
    # costo minimo de cada nodo y del camino desde la raiz
    min_cost = np.full(n, np.iinfo(np.int64).max)
    np.minimum.at(min_cost, tree.opt_node, tree.opt_cost)
    for i, xs in extra.items():
        min_cost[i] = min(min_cost[i], min(x[1] for x in xs))
    path = np.zeros(n, dtype=np.int64)
    path[0] = min_cost[0]
    for i in range(1, n):
        path[i] = path[tree.parent[i]] + min_cost[i]
    keep = (sub_best > 0) & (path <= B)
    if not keep[0]:
        return Instance([], [0], [], [], []), keep
    idx = np.flatnonzero(keep)
    local = -np.ones(n, dtype=np.int64)
    local[idx] = np.arange(len(idx))
    parent, opt_ptr, oc, ou, og, ocl = [], [0], [], [], [], []
    is_leaf_kept = np.ones(n, dtype=bool)
    kp = tree.parent[idx[1:]]
    is_leaf_kept[kp] = False
    for i in idx:
        parent.append(local[tree.parent[i]] if i > 0 else -1)
        base = path[tree.parent[i]] if i > 0 else 0
        opts = [(int(tree.opt_cost[o]), int(util[o]), int(o), False) for o in tree.options_of(i)]
        opts += [(int(x[1]), int(x[2]), int(x[0]), bool(x[3])) for x in extra.get(int(i), [])]
        opts = [x for x in opts if base + x[0] <= B]
        if is_leaf_kept[i]:
            opts = [x for x in opts if x[1] > 0]
        # dominancia: ordenar por (costo, -utilidad, indice) y quedarse con la frontera; una
        # opcion que cierra el subarbol no domina ni es dominada por las que lo dejan abierto
        opts.sort(key=lambda x: (x[0], -x[1], x[2]))
        front, best_u = [], {False: -1, True: -1}
        for x in opts:
            if x[1] > best_u[x[3]]:
                front.append(x)
                best_u[x[3]] = x[1]
        for c, u, g, cl in front:
            oc.append(c)
            ou.append(u)
            og.append(g)
            ocl.append(cl)
        opt_ptr.append(len(oc))
    return Instance(parent, opt_ptr, oc, ou, og, node_gid=idx, opt_close=ocl), keep


def solve(inst, B, curve=False):
    """
    DP en preorden. Devuelve dict con las opciones globales elegidas, utilidad,
    costo, la curva optima U*(b), C*(b) para b = 0..B (si curve=True) y estadisticas.
    """
    t0 = time.perf_counter()
    n, B1 = inst.n, B + 1
    if n == 0:
        return {"opts": [], "util": 0, "cost": 0, "time_s": 0.0, "n": 0, "N": 0,
                "peak_rows": 0, "decision_bytes": 0, "value_bytes": 0}
    skip, ptr = inst.skip, inst.opt_ptr
    cost, val = inst.opt_cost, inst.opt_util * B1 - inst.opt_cost
    # cuantas veces se leera cada fila k (como F_{i+1} o como F_{skip[i]})
    need = np.zeros(n + 1, dtype=np.int64)
    np.add.at(need, skip, 1)
    np.add.at(need, np.arange(1, n + 1), 1)
    rows = {n: np.zeros(B1, dtype=np.int64)}
    peak = 1
    dec = [None] * n
    dec_bytes = 0
    for i in range(n - 1, -1, -1):
        a = rows[skip[i]]
        nxt = rows[i + 1]
        best = a.copy()
        k = ptr[i + 1] - ptr[i]
        d = np.zeros(B1, dtype=np.uint8)
        for j in range(k):
            o = ptr[i] + j
            c = cost[o]
            if c > B:
                continue
            seg = (a if inst.opt_close[o] else nxt)[:B1 - c] + val[o]
            tgt = best[c:]
            m = seg > tgt          # estricto: los empates se quedan con la opcion previa
            tgt[m] = seg[m]
            d[c:][m] = j + 1
        if k == 1:
            dec[i] = np.packbits(d.astype(bool))
        else:
            dec[i] = d
        dec_bytes += dec[i].nbytes
        for r in (skip[i], i + 1):
            need[r] -= 1
            if need[r] == 0:
                rows.pop(r, None)
        rows[i] = best
        peak = max(peak, len(rows))
    F0 = rows[0]
    # reconstruccion
    chosen, i, b = [], 0, B
    while i < n:
        k = ptr[i + 1] - ptr[i]
        if k == 1:
            bit = (dec[i][b >> 3] >> (7 - (b & 7))) & 1
            j = int(bit)
        else:
            j = int(dec[i][b])
        if j == 0:
            i = skip[i]
        else:
            o = ptr[i] + j - 1
            chosen.append(int(o))
            b -= int(cost[o])
            i = skip[i] if inst.opt_close[o] else i + 1
    F = int(F0[B])
    U = -((-F) // B1)
    C = U * B1 - F
    out = {
        "opts": [int(inst.opt_gid[o]) for o in chosen],
        "local": chosen,
        "util": int(U), "cost": int(C),
        "time_s": time.perf_counter() - t0,
        "n": int(n), "N": int(inst.N), "height": inst.height,
        "peak_rows": int(peak), "value_bytes": int(peak * B1 * 8), "decision_bytes": int(dec_bytes),
    }
    assert U == int(inst.opt_util[chosen].sum()) and C == int(inst.opt_cost[chosen].sum())
    if curve:
        Ub = -((-F0) // B1)
        out["curve_util"] = Ub
        out["curve_cost"] = Ub * B1 - F0
    return out


def min_budget(curve_util, curve_cost, theta):
    """M3: menor b tal que U*(b) >= theta * U*(B). Devuelve (b, U*(b), C*(b))."""
    target = theta * curve_util[-1]
    b = int(np.argmax(curve_util >= target - 1e-9))
    return b, int(curve_util[b]), int(curve_cost[b])


# ----------------------------------------------------------------------
# referencia exacta por fuerza bruta (solo para instancias pequenas)
# ----------------------------------------------------------------------
def brute_force(inst, B):
    import itertools
    n = inst.n
    choices = [range(0, inst.opt_ptr[i + 1] - inst.opt_ptr[i] + 1) for i in range(n)]
    best = (0, 0, ())      # (utilidad, -costo, eleccion)
    for x in itertools.product(*choices):
        ok = True
        c = u = 0
        closed = [False] * n
        for i in range(n):
            if i > 0:
                p = inst.parent[i]
                closed[i] = closed[p] or bool(x[p] and inst.opt_close[inst.opt_ptr[p] + x[p] - 1])
            if x[i]:
                if i > 0 and (not x[inst.parent[i]] or closed[i]):
                    ok = False
                    break
                o = inst.opt_ptr[i] + x[i] - 1
                c += inst.opt_cost[o]
                u += inst.opt_util[o]
                if c > B:
                    ok = False
                    break
        if ok and (u, -c) > best[:2]:
            best = (u, -c, x)
    return int(best[0]), int(-best[1])
