# -*- coding: utf-8 -*-
"""
Metodos de comparacion:
  full     volcado completo sin optimizar: todas las variables de los compartimentos
           de la pregunta, en la ventana de la pregunta, a resolucion nativa (5 min / dia).
  uniform  igual que full pero remuestreado a 1 hora (reduccion uniforme, sin mirar la pregunta).
  greedy   mismas utilidades y restricciones que la DP; elige por razon utilidad/costo
           marginal (incluye el costo de los ancestros que faltan) hasta llenar B.
  rag      RAG top-k por embeddings: fragmentos autocontenidos ordenados por similitud
           coseno con la pregunta, agregados mientras quepan en B.
"""
import time

import numpy as np

from .data import ALL_COMPS, EXTERIOR, VAR
from .tree import R_HDR, R_HOUR, R_RAW, R_VAL, R_WHDR


# ----------------------------------------------------------------------
def scope_options(tree, q, res_5min):
    """Opciones de full/uniform: encabezados + una opcion por dia en la ventana."""
    comps = {ALL_COMPS.index(p.comp) for p in q.parts}
    if any(VAR[p.var].source == "Weather" for p in q.parts):
        comps.add(ALL_COMPS.index(EXTERIOR))
    lo = min(p.d0 for p in q.parts)
    hi = max(p.d1 for p in q.parts)
    o_comp, o_res = tree.opt_comp, tree.opt_res
    in_comp = np.isin(o_comp, list(comps))
    sel = np.zeros(tree.N, dtype=bool)
    sel[0] = True
    hdr = (o_res == R_HDR) & in_comp
    day_ok = (tree.opt_d0 >= lo) & (tree.opt_d1 <= hi) & in_comp
    week_lbl = (o_res == R_WHDR) & in_comp & (tree.opt_d1 >= lo) & (tree.opt_d0 <= hi)
    sel |= hdr | week_lbl
    sel |= day_ok & ((o_res == res_5min) | (o_res == R_VAL))
    return list(np.flatnonzero(sel))


def full(tree, q):
    return scope_options(tree, q, R_RAW)


def uniform(tree, q):
    return scope_options(tree, q, R_HOUR)


# ----------------------------------------------------------------------
def greedy(inst, B):
    """Greedy por razon utilidad/costo marginal con cierre de ancestros."""
    t0 = time.perf_counter()
    n, N = inst.n, inst.N
    if n == 0:
        return {"opts": [], "util": 0, "cost": 0, "time_s": 0.0}
    if inst.opt_close.any():
        return _greedy_close(inst, B, t0)
    ptr, oc, ou = inst.opt_ptr, inst.opt_cost.astype(float), inst.opt_util.astype(float)
    onode = np.repeat(np.arange(n), np.diff(ptr))
    first = ptr[:-1]                               # opcion mas barata (estan ordenadas por costo)
    cur = -np.ones(n, dtype=np.int64)              # opcion elegida por nodo (-1 = ninguna)
    cur_c = np.zeros(n)
    cur_u = np.zeros(n)
    # costo/utilidad de los ancestros todavia no elegidos (sin contar el propio nodo)
    anc_c = np.zeros(n)
    anc_u = np.zeros(n)
    for i in range(1, n):
        p = inst.parent[i]
        anc_c[i] = anc_c[p] + oc[first[p]]
        anc_u[i] = anc_u[p] + ou[first[p]]
    left = float(B)
    while True:
        mc = oc - cur_c[onode] + anc_c[onode]
        mg = ou - cur_u[onode] + anc_u[onode]
        ok = (mg > 0) & (mc <= left)
        if not ok.any():
            break
        ratio = np.where(mc > 0, mg / np.maximum(mc, 1e-12), np.inf)
        ratio[~ok] = -np.inf
        o = int(np.argmax(ratio))                  # empate -> menor indice (determinista)
        i = onode[o]
        # agregar ancestros que faltan (de arriba hacia abajo)
        chain, a = [], inst.parent[i]
        while a >= 0 and cur[a] < 0:
            chain.append(a)
            a = inst.parent[a]
        for a in reversed(chain + [i]):
            oa = o if a == i else first[a]
            left -= oc[oa] - cur_c[a]
            was_new = cur[a] < 0
            cur[a], cur_c[a], cur_u[a] = oa, oc[oa], ou[oa]
            if was_new:                            # los descendientes ya no pagan este ancestro
                s, e = a + 1, inst.skip[a]
                anc_c[s:e] -= oc[first[a]]
                anc_u[s:e] -= ou[first[a]]
    chosen = [int(cur[i]) for i in range(n) if cur[i] >= 0]
    return {"opts": [int(inst.opt_gid[o]) for o in chosen], "local": chosen,
            "util": int(inst.opt_util[chosen].sum()), "cost": int(inst.opt_cost[chosen].sum()),
            "time_s": time.perf_counter() - t0}


def _greedy_close(inst, B, t0):
    """
    El mismo greedy cuando hay opciones que cierran su subarbol (opcion de herramienta, tools.py).
    Elegir una opcion que cierra en el nodo i libera lo ya elegido debajo de i (se reembolsa su
    costo y su utilidad cuenta en contra de la ganancia marginal) y deja ese subarbol cerrado.
    Los ancestros que faltan entran con su opcion abierta mas barata; un nodo cerrado ya no cambia.
    """
    n = inst.n
    ptr, oc, ou = inst.opt_ptr, inst.opt_cost.astype(float), inst.opt_util.astype(float)
    close = inst.opt_close
    onode = np.repeat(np.arange(n), np.diff(ptr))
    first = -np.ones(n, dtype=np.int64)             # opcion abierta mas barata de cada nodo (encabezado)
    for i in range(n):
        for o in range(ptr[i], ptr[i + 1]):
            if not close[o]:
                first[i] = o
                break
    cur = -np.ones(n, dtype=np.int64)
    cur_c, cur_u = np.zeros(n), np.zeros(n)
    frozen = np.zeros(n, dtype=bool)                # dentro de un subarbol cerrado, o el nodo que lo cerro
    reach = np.ones(n, dtype=bool)                  # todos sus ancestros tienen opcion abierta
    anc_c, anc_u = np.zeros(n), np.zeros(n)
    for i in range(1, n):
        p = inst.parent[i]
        reach[i] = reach[p] and first[p] >= 0
        if reach[i]:
            anc_c[i] = anc_c[p] + oc[first[p]]
            anc_u[i] = anc_u[p] + ou[first[p]]
    skip = inst.skip
    left = float(B)
    while True:
        cs = np.concatenate([[0.0], np.cumsum(cur_c)])
        us = np.concatenate([[0.0], np.cumsum(cur_u)])
        sub_c = cs[skip] - cs[:-1]                    # costo y utilidad ya elegidos en el subarbol de cada nodo
        sub_u = us[skip] - us[:-1]
        base_c = np.where(close, sub_c[onode], cur_c[onode])
        base_u = np.where(close, sub_u[onode], cur_u[onode])
        mc = oc - base_c + anc_c[onode]
        mg = ou - base_u + anc_u[onode]
        ok = (mg > 0) & (mc <= left) & reach[onode] & ~frozen[onode]
        if not ok.any():
            break
        ratio = np.where(mc > 0, mg / np.maximum(mc, 1e-12), np.inf)
        ratio[~ok] = -np.inf
        o = int(np.argmax(ratio))                     # empate -> menor indice (determinista)
        i = onode[o]
        chain, a = [], inst.parent[i]
        while a >= 0 and cur[a] < 0:
            chain.append(a)
            a = inst.parent[a]
        if close[o]:                                  # liberar lo elegido debajo de i y cerrar el subarbol
            for d in range(i + 1, skip[i]):
                if cur[d] >= 0:
                    left += cur_c[d]
                    cur[d], cur_c[d], cur_u[d] = -1, 0.0, 0.0
            frozen[i:skip[i]] = True
        for a in reversed(chain + [i]):
            oa = o if a == i else first[a]
            left -= oc[oa] - cur_c[a]
            was_new = cur[a] < 0
            cur[a], cur_c[a], cur_u[a] = oa, oc[oa], ou[oa]
            if was_new:
                s, e = a + 1, skip[a]
                anc_c[s:e] -= oc[first[a]] if first[a] >= 0 else 0.0
                anc_u[s:e] -= ou[first[a]] if first[a] >= 0 else 0.0
    chosen = [int(cur[i]) for i in range(n) if cur[i] >= 0]
    return {"opts": [int(inst.opt_gid[o]) for o in chosen], "local": chosen,
            "util": int(inst.opt_util[chosen].sum()), "cost": int(inst.opt_cost[chosen].sum()),
            "time_s": time.perf_counter() - t0}


# ----------------------------------------------------------------------
class RAG:
    """Indice denso de fragmentos (una opcion = un fragmento autocontenido)."""

    def __init__(self, tree, embed_fn, cache_path=None, text_chars=400, verbose=False):
        import os
        self.tree = tree
        self.ids = np.flatnonzero((tree.opt_res != R_HDR) & (tree.opt_res != R_WHDR))
        if cache_path and os.path.exists(cache_path):
            z = np.load(cache_path)
            assert len(z["ids"]) == len(self.ids)
            self.E = z["E"]
        else:
            texts = ["search_document: " + tree.chunk_text(o)[:text_chars] for o in self.ids]
            t0 = time.time()
            self.E = embed_fn(texts, verbose=verbose)
            self.build_s = time.time() - t0
            if cache_path:
                np.savez(cache_path, ids=self.ids, E=self.E)
        self.E = self.E / np.linalg.norm(self.E, axis=1, keepdims=True)
        self.embed_fn = embed_fn

    def select(self, q, B, qvec=None):
        t0 = time.perf_counter()
        if qvec is None:
            qvec = self.embed_fn(["search_query: " + q.text])[0]
        qvec = qvec / np.linalg.norm(qvec)
        sim = self.E @ qvec
        order = np.lexsort((self.ids, -sim))       # similitud desc, empate -> indice
        left = B - int(self.tree.opt_cost[0])
        chosen = []
        cc = self.tree.chunk_cost
        for k in order:
            o = int(self.ids[k])
            if cc[o] <= left:
                chosen.append(o)
                left -= int(cc[o])
            if left < 8:
                break
        return {"opts": chosen, "cost": self.tree.cost_chunks(chosen), "time_s": time.perf_counter() - t0}
