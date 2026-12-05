# -*- coding: utf-8 -*-
"""
Árbol del dominio granja: granja > entidad (clima o lote) > variable > mes > hoja.

La hoja es el dato a su resolución nativa: una escena de Sentinel-2, una pasada de Sentinel-1, un día de clima,
un riego de la bitácora o una captura de la encuesta de campo. El clima cuelga de la granja. La encuesta y los
riegos cuelgan de su lote, y solo aparecen en los lotes que los tienen.

Opciones (resoluciones) por nodo, igual que en ctxopt/tree.py:
  raíz, entidad y variable: una opción, su encabezado;
  mes: la etiqueta sola ("mes 2026-07") o la etiqueta con el resumen del mes (cuántos datos, media, mínimo y
       máximo; suma si la variable se suma; conteo por categoría si es categórica);
  hoja: el valor.

Los nodos van en preorden, así que el subárbol de i ocupa [i, skip[i]). Los arreglos tienen la misma forma que
los de ctxopt.tree.TelemetryTree (parent, opt_ptr, opt_node, opt_cost, opt_text, opt_res, options_of), y
ctxopt.knapsack.reduce_instance y solve los aceptan sin cambios.

La ventana [d0, d1] de un mes o de una variable es la de sus datos (primer y último día con dato), no la del
calendario: un resumen de mes cubre una ventana pedida exactamente cuando todos sus datos caen dentro.

Solo entran las escenas de Sentinel-2 válidas (columna `valida` de datos.py) y los valores que no son NaN.
"""
import hashlib
import os

import numpy as np

from .catalogo import CUENTA, HOJA, HOJAS, VAR, VAR_INDEX, VARIABLES, de_grupo

K_RAIZ, K_ENT, K_VAR, K_MES, K_HOJA = range(5)
KIND_NAMES = ["raíz", "entidad", "variable", "mes", "hoja"]
R_HDR, R_MLBL, R_MES, R_VAL = range(4)
RES_NAMES = ["encabezado", "etiqueta-mes", "resumen-mes", "valor"]
CLIMA = "clima"
VERSION = "arbol-granja-v1"
TITULO = "Rancho Los Álamos (ficticio), maíz forrajero"


def fmt(x, dec):
    if x is None or not np.isfinite(x):
        return "-"
    s = "%.*f" % (dec, x)
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s


def linea_entidad(ent, sector=None):
    if ent == CLIMA:
        return "## Clima de la granja (común a todos los lotes)"
    return "## Lote %s (sector %s)" % (ent, sector)


def linea_var(var):
    v = VAR[var]
    return "### %s: %s [%s]" % (v.name, v.desc, v.unit)


def texto_valor(v, x):
    """Valor de una hoja como se muestra: número con los decimales de la variable o etiqueta de categoría."""
    if v.tipo == "num":
        return fmt(x, v.dec)
    return v.cats[int(x)]


def resumen_mes(v, vals):
    """Resumen de los valores de un mes (sin la etiqueta)."""
    if v.tipo == "cat":
        c = np.bincount(vals.astype(int), minlength=len(v.cats))
        return ", ".join("%s %d" % (v.cats[k], c[k]) for k in range(len(v.cats)) if c[k])
    if v.tipo == "bool":
        k = int((vals > 0).sum())
        return "sí %d, no %d" % (k, len(vals) - k)
    s = "media %s min %s max %s" % (fmt(vals.mean(), v.dec), fmt(vals.min(), v.dec), fmt(vals.max(), v.dec))
    if v.clase == "aditiva":
        s = "suma %s %s" % (fmt(vals.sum(), v.dec), s)
    if v.name in CUENTA and v.grupo != "riego":          # en los riegos el conteo ya es el número de datos
        s += ", %s %d" % (CUENTA[v.name], int((vals > 0).sum()))
    return s


class ArbolGranja:
    """Árbol completo del dominio (no depende de la pregunta)."""

    def __init__(self, datos, contador, cache_dir=None, titulo=TITULO):
        self.D = datos
        self.day_str = datos.dia_str
        self.nd = datos.nd
        self.titulo = titulo
        self._build()
        self._costs(contador, cache_dir)
        self.tokenizer = contador.path

    # ------------------------------------------------------------------
    def _add_node(self, parent, kind, ent, var, d0, d1, est=-1, val=np.nan):
        self.parent.append(parent)
        self.kind.append(kind)
        self.ent.append(ent)
        self.var.append(var)
        self.d0.append(d0)
        self.d1.append(d1)
        self.est.append(est)
        self.val.append(val)
        self.opt_ptr.append(len(self.opt_text))
        return len(self.parent) - 1

    def _add_opt(self, res, text, n=0):
        self.opt_res.append(res)
        self.opt_text.append(text)
        self.opt_node.append(len(self.parent) - 1)
        self.opt_n.append(n)

    def _add_var(self, parent, ei, var, dias, vals, ests=None):
        """Variable con sus meses y hojas. dias: índices de día en orden. ests: estación por dato (encuesta)."""
        v = VAR[var]
        dias, vals = np.asarray(dias, dtype=np.int64), np.asarray(vals, dtype=float)
        ok = np.isfinite(vals)
        if not ok.any():
            return
        dias, vals = dias[ok], vals[ok]
        ests = None if ests is None else [e for e, k in zip(ests, ok) if k]
        vi = VAR_INDEX[var]
        vn = self._add_node(parent, K_VAR, ei, vi, int(dias[0]), int(dias[-1]))
        self._add_opt(R_HDR, linea_var(var))
        mes = np.array([self.day_str[d][:7] for d in dias])
        cortes = np.flatnonzero(np.r_[True, mes[1:] != mes[:-1], True])
        hojas = []
        for a, b in zip(cortes[:-1], cortes[1:]):
            self._add_node(vn, K_MES, ei, vi, int(dias[a]), int(dias[b - 1]))
            mn = len(self.parent) - 1
            label = "mes %s" % mes[a]
            self._add_opt(R_MLBL, label)
            self._add_opt(R_MES, "%s (%d %s): %s" % (label, b - a, HOJAS[v.grupo] if b - a > 1 else HOJA[v.grupo],
                                                     resumen_mes(v, vals[a:b])), n=int(b - a))
            for k in range(a, b):
                e = -1 if ests is None else self.est_index[ests[k]]
                self._add_node(mn, K_HOJA, ei, vi, int(dias[k]), int(dias[k]), est=e, val=float(vals[k]))
                hojas.append(len(self.parent) - 1)
                donde = "" if ests is None else " %s" % ests[k]
                self._add_opt(R_VAL, "%s %s%s: %s" % (HOJA[v.grupo], self.day_str[dias[k]], donde,
                                                      texto_valor(v, vals[k])), n=1)
        self.leaf_index[(ei, vi)] = np.asarray(hojas, dtype=np.int64)

    def _build(self):
        D = self.D
        idx = D.dia_idx
        self.parent, self.kind, self.ent, self.var, self.d0, self.d1 = [], [], [], [], [], []
        self.est, self.val = [], []
        self.opt_ptr, self.opt_res, self.opt_text, self.opt_node, self.opt_n = [], [], [], [], []
        self.leaf_index = {}
        lotes = list(D.lotes.lote)
        self.ents = [CLIMA] + lotes
        self.ent_index = {e: i for i, e in enumerate(self.ents)}
        self.ests = sorted(D.encuesta.estacion.dropna().unique()) if len(D.encuesta) else []
        self.est_index = {e: i for i, e in enumerate(self.ests)}
        self.est_lote = dict(zip(D.encuesta.estacion, D.encuesta.lote)) if len(D.encuesta) else {}
        nd = self.nd
        root = self._add_node(-1, K_RAIZ, -1, -1, 0, nd - 1)
        self._add_opt(R_HDR, "# %s: %d lotes en %d sectores. Datos del %s al %s." % (
            self.titulo, len(lotes), D.lotes.sector.nunique(), self.day_str[0], self.day_str[-1]))
        en = self._add_node(root, K_ENT, 0, -1, 0, nd - 1)
        self._add_opt(R_HDR, linea_entidad(CLIMA))
        cd = D.clima.fecha.map(idx).values
        for v in de_grupo("clima"):
            self._add_var(en, 0, v.name, cd, D.clima[v.name].values)
        s2 = {k: g for k, g in D.s2[D.s2.valida].groupby("lote", sort=False)}
        s1 = {k: g for k, g in D.s1.groupby("lote", sort=False)}
        rg = {k: g for k, g in D.riegos.groupby("lote", sort=False)}
        enc = {k: g for k, g in D.encuesta.groupby("lote", sort=False)}
        for li, lote in enumerate(lotes, 1):
            en = self._add_node(root, K_ENT, li, -1, 0, nd - 1)
            self._add_opt(R_HDR, linea_entidad(lote, D.sector[lote]))
            for grupo, tabla in (("s2", s2), ("s1", s1), ("riego", rg), ("encuesta", enc)):
                g = tabla.get(lote)
                if g is None or not len(g):
                    continue
                dias = g.fecha.map(idx).values
                ests = list(g.estacion) if grupo == "encuesta" else None
                for v in de_grupo(grupo):
                    col = v.name if v.name in g.columns else v.col
                    self._add_var(en, li, v.name, dias, g[col].values, ests)
        self.opt_ptr.append(len(self.opt_text))
        self.n = len(self.parent)
        self.N = len(self.opt_text)
        for name in ["parent", "d0", "d1", "opt_node", "opt_n"]:
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.int32))
        for name in ["kind", "ent", "var", "est", "opt_res"]:
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.int16))
        self.val = np.asarray(self.val, dtype=float)
        self.opt_ptr = np.asarray(self.opt_ptr, dtype=np.int64)
        size = np.ones(self.n, dtype=np.int64)
        for i in range(self.n - 1, 0, -1):
            size[self.parent[i]] += size[i]
        self.skip = (np.arange(self.n) + size).astype(np.int64)
        self.depth = np.zeros(self.n, dtype=np.int16)
        for i in range(1, self.n):
            self.depth[i] = self.depth[self.parent[i]] + 1
        self.opt_ent = self.ent[self.opt_node]
        self.opt_var = self.var[self.opt_node]
        self.opt_est = self.est[self.opt_node]
        self.opt_d0 = self.d0[self.opt_node]
        self.opt_d1 = self.d1[self.opt_node]
        pn = np.maximum(self.parent[self.opt_node], 0)        # ventana del padre (para una hoja, su mes)
        self.opt_pd0 = self.d0[pn]
        self.opt_pd1 = self.d1[pn]

    def _costs(self, contador, cache_dir):
        h = hashlib.sha1()
        h.update(VERSION.encode())
        h.update(contador.path.encode())
        h.update("\n".join(self.opt_text).encode())
        ruta = os.path.join(cache_dir, "costos_granja_%s.npz" % h.hexdigest()[:16]) if cache_dir else None
        if ruta and os.path.exists(ruta):
            self.opt_cost = np.load(ruta)["opt_cost"]
            return
        self.opt_cost = np.asarray(contador.count_batch([t + "\n" for t in self.opt_text]), dtype=np.int64)
        if ruta:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez(ruta, opt_cost=self.opt_cost)

    # ------------------------------------------------------------------
    def options_of(self, i):
        return range(self.opt_ptr[i], self.opt_ptr[i + 1])

    def hojas(self, ent, var):
        """Nodos hoja de una variable de una entidad, en orden de fecha (arreglo vacío si no hay)."""
        return self.leaf_index.get((self.ent_index.get(ent, -9), VAR_INDEX[var]), np.zeros(0, dtype=np.int64))

    def nodo_ent(self, ent):
        return int(np.flatnonzero((self.kind == K_ENT) & (self.ent == self.ent_index[ent]))[0])

    def nodo_var(self, ent, var):
        k = np.flatnonzero((self.kind == K_VAR) & (self.ent == self.ent_index[ent]) & (self.var == VAR_INDEX[var]))
        return int(k[0]) if len(k) else None

    def render(self, opts):
        """Contexto jerárquico a partir de un conjunto de opciones (una por nodo)."""
        order = sorted(opts, key=lambda o: (self.opt_node[o], o))
        return "\n".join(self.opt_text[o] for o in order)

    def cost_of(self, opts):
        return int(sum(self.opt_cost[o] for o in opts))

    def volcado(self):
        """Opciones del volcado completo del árbol a resolución nativa: encabezados, etiquetas y valores."""
        return np.flatnonzero(np.isin(self.opt_res, [R_HDR, R_MLBL, R_VAL]))

    def describe(self):
        res = np.bincount(self.opt_res, minlength=len(RES_NAMES))
        kinds = np.bincount(self.kind, minlength=len(KIND_NAMES))
        vars_ = sorted({VARIABLES[v].name for v in np.unique(self.var) if v >= 0}, key=VAR_INDEX.get)
        return {"nodes": int(self.n), "options": int(self.N), "days": int(self.nd), "entities": len(self.ents),
                "variables": len(vars_),
                "nodes_by_kind": {KIND_NAMES[k]: int(kinds[k]) for k in range(len(KIND_NAMES))},
                "options_by_res": {RES_NAMES[r]: int(res[r]) for r in range(len(RES_NAMES))},
                "tokens_all_raw": int(self.opt_cost[self.volcado()].sum()),
                "tokens_all_options": int(self.opt_cost.sum())}
