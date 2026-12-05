# -*- coding: utf-8 -*-
"""
Arbol jerarquico de telemetria: invernadero > compartimento > variable > semana > dia.

Cada nodo tiene una o varias opciones de representacion (resolucion):
  raiz, compartimento, variable: una opcion (su encabezado);
  semana: etiqueta sola ("semana del ... al ...") o etiqueta con min/media/max
          (o suma) de los 7 dias;
  dia de una variable de 5 min: resumen (min/media/max), por hora (24 medias) o
          cada 5 min (288 valores);
  dia de una variable diaria: el valor del dia.
En el arbol economico (Dataset.econ) la variable tiene ademas una segunda opcion:
  encabezado con el resumen de la temporada completa (suma o min/media/max).

Los nodos se guardan en preorden canonico (compartimentos, variables, semanas y
dias en orden fijo), de modo que el subarbol de i ocupa los indices [i, skip[i]).
"""
import hashlib
import os

import numpy as np
import pandas as pd

from .data import ALL_COMPS, ALL_VARS, EXTERIOR, HARVEST_VARS, VAR, vars_of, weeks

K_ROOT, K_COMP, K_VAR, K_WEEK, K_DAY = range(5)
R_HDR, R_WEEK, R_SUM, R_HOUR, R_RAW, R_VAL, R_WHDR, R_SEASON = range(8)
RES_NAMES = ["encabezado", "semana", "resumen", "horario", "5min", "valor", "etiqueta-semana", "temporada"]
VAR_INDEX = {v.name: i for i, v in enumerate(ALL_VARS)}
COMP_INDEX = {c: i for i, c in enumerate(ALL_COMPS)}
TREE_VERSION = "tree-v4"
TREE_VERSION_ECON = "tree-v5-econ"


def fmt(x, dec):
    if x is None or not np.isfinite(x):
        return "-"
    s = "%.*f" % (dec, x)
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s


def comp_line(comp):
    if comp == EXTERIOR:
        return "## Exterior (estación meteorológica, común a todos los compartimentos)"
    return "## Compartimento %s" % comp


def var_line(var, unit=None):
    v = VAR[var]
    return "### %s: %s [%s]" % (v.name, v.desc, unit or v.unit)


def chunk_prefix(comp, var, unit=None):
    v = VAR[var]
    return "[%s | %s: %s [%s]] " % (comp, v.name, v.desc, unit or v.unit)


def _nan_stats(a, axis):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmin(a, axis=axis), np.nanmean(a, axis=axis), np.nanmax(a, axis=axis)


def _nanmean(a, axis):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


class TelemetryTree:
    """Arbol completo del conjunto de datos (sin depender de la pregunta)."""

    def __init__(self, ds, counter, cache_dir=None, verbose=False):
        self.ds = ds
        self.days = ds.days
        self.nd = len(self.days)
        self.day_str = [d.strftime("%Y-%m-%d") for d in self.days]
        self._build()
        self._costs(counter, cache_dir, verbose)
        self.tokenizer = counter.path

    # ------------------------------------------------------------------
    def _add_node(self, parent, kind, comp, var, d0, d1):
        self.parent.append(parent)
        self.kind.append(kind)
        self.comp.append(comp)
        self.var.append(var)
        self.d0.append(d0)
        self.d1.append(d1)
        self.opt_ptr.append(len(self.opt_text))
        return len(self.parent) - 1

    def _add_opt(self, res, text):
        self.opt_res.append(res)
        self.opt_text.append(text)
        self.opt_node.append(len(self.parent) - 1)

    def _build(self):
        ds = self.ds
        nd = self.nd
        self.parent, self.kind, self.comp, self.var, self.d0, self.d1 = [], [], [], [], [], []
        self.opt_ptr, self.opt_res, self.opt_text, self.opt_node = [], [], [], []
        day_of = {d: i for i, d in enumerate(self.days)}
        wks = [(m, [day_of[d] for d in dd]) for m, dd in weeks(ds)]
        root = self._add_node(-1, K_ROOT, -1, -1, 0, nd - 1)
        self._add_opt(R_HDR, "# Invernadero AGC 2019 (Wageningen), tomate, 6 compartimentos de 96 m2. "
                             "Datos del %s al %s, hora local." % (self.day_str[0], self.day_str[-1]))
        econ = getattr(ds, "econ", False)
        harvest = HARVEST_VARS if econ else ("ProdA",)
        for ci, comp in enumerate(ALL_COMPS):
            cn = self._add_node(root, K_COMP, ci, -1, 0, nd - 1)
            self._add_opt(R_HDR, comp_line(comp))
            for var in ds.var_names(comp) if hasattr(ds, "var_names") else vars_of(comp):
                v = VAR[var]
                vi = VAR_INDEX[var]
                vn = self._add_node(cn, K_VAR, ci, vi, 0, nd - 1)
                unit = ds.unit(var) if econ else None
                self._add_opt(R_HDR, var_line(var, unit))
                if v.freq == "5min":
                    arr = ds.five[comp][var].values.astype(float).reshape(nd, 288)
                    dmin, dmean, dmax = _nan_stats(arr, 1)
                    hourly = _nanmean(arr.reshape(nd, 24, 12), 2)
                else:
                    vals = ds.daily[comp][var].values.astype(float)
                if econ:
                    self._add_opt(R_SEASON, var_line(var, unit) + "; " + self._season_text(
                        var, arr if v.freq == "5min" else vals, harvest))
                for monday, idx in wks:
                    i0, i1 = idx[0], idx[-1]
                    if v.freq == "5min":
                        block = arr[i0:i1 + 1].ravel()
                        if not np.isfinite(block).any():
                            continue
                        mn, me, mx = _nan_stats(block, 0)
                        wtxt = "min %s media %s max %s" % (fmt(mn, v.dec), fmt(me, v.dec + 1), fmt(mx, v.dec))
                    else:
                        block = vals[i0:i1 + 1]
                        ok = np.isfinite(block)
                        if not ok.any():
                            continue
                        if var in harvest:
                            nh = int((block > 0).sum()) if econ else int(ok.sum())
                            wtxt = "suma %s cosechas %d" % (fmt(np.nansum(block), v.dec), nh)
                        else:
                            mn, me, mx = _nan_stats(block, 0)
                            wtxt = "suma %s media %s min %s max %s" % (
                                fmt(np.nansum(block), v.dec), fmt(me, v.dec + 1), fmt(mn, v.dec), fmt(mx, v.dec))
                    self._add_node(vn, K_WEEK, ci, vi, i0, i1)
                    label = "semana del %s al %s" % (self.day_str[i0], self.day_str[i1])
                    self._add_opt(R_WHDR, label)
                    self._add_opt(R_WEEK, "%s (%d días): %s" % (label, i1 - i0 + 1, wtxt))
                    wn = len(self.parent) - 1
                    for di in idx:
                        ds_ = self.day_str[di]
                        if v.freq == "5min":
                            row = arr[di]
                            if not np.isfinite(row).any():
                                continue
                            self._add_node(wn, K_DAY, ci, vi, di, di)
                            self._add_opt(R_SUM, "día %s resumen: min %s media %s max %s" % (
                                ds_, fmt(dmin[di], v.dec), fmt(dmean[di], v.dec + 1), fmt(dmax[di], v.dec)))
                            self._add_opt(R_HOUR, "día %s por hora: " % ds_ + " ".join(
                                "%02dh=%s" % (h, fmt(hourly[di, h], v.dec)) for h in range(24)))
                            fv = [fmt(x, v.dec) for x in row]
                            self._add_opt(R_RAW, "día %s cada 5 min: " % ds_ + " | ".join(
                                "%02dh: %s" % (h, " ".join(fv[12 * h:12 * h + 12])) for h in range(24)))
                        else:
                            if not np.isfinite(vals[di]):
                                continue
                            self._add_node(wn, K_DAY, ci, vi, di, di)
                            self._add_opt(R_VAL, "día %s: %s" % (ds_, fmt(vals[di], v.dec)))
        self.opt_ptr.append(len(self.opt_text))
        self.n = len(self.parent)
        self.N = len(self.opt_text)
        for name in ["parent", "d0", "d1", "opt_node"]:
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.int32))
        for name in ["kind", "comp", "var", "opt_res"]:
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.int16))
        self.opt_ptr = np.asarray(self.opt_ptr, dtype=np.int64)
        size = np.ones(self.n, dtype=np.int64)
        for i in range(self.n - 1, 0, -1):
            size[self.parent[i]] += size[i]
        self.skip = (np.arange(self.n) + size).astype(np.int64)
        self.depth = np.zeros(self.n, dtype=np.int16)
        for i in range(1, self.n):
            self.depth[i] = self.depth[self.parent[i]] + 1
        self.opt_comp = self.comp[self.opt_node]
        self.opt_var = self.var[self.opt_node]
        self.opt_d0 = self.d0[self.opt_node]
        self.opt_d1 = self.d1[self.opt_node]
        # ventana del padre de cada opcion (para un dia, su semana)
        pn = np.maximum(self.parent[self.opt_node], 0)
        self.opt_pd0 = self.d0[pn]
        self.opt_pd1 = self.d1[pn]

    def _season_text(self, var, a, harvest):
        v = VAR[var]
        head = "temporada del %s al %s (%d días): " % (self.day_str[0], self.day_str[-1], self.nd)
        if v.freq == "5min":
            mn, me, mx = _nan_stats(a.ravel(), 0)
            return head + "min %s media %s max %s" % (fmt(mn, v.dec), fmt(me, v.dec + 1), fmt(mx, v.dec))
        if var in harvest:
            return head + "suma %s cosechas %d" % (fmt(np.nansum(a), v.dec), int((a > 0).sum()))
        mn, me, mx = _nan_stats(a, 0)
        return head + "suma %s media %s min %s max %s" % (
            fmt(np.nansum(a), v.dec), fmt(me, v.dec + 1), fmt(mn, v.dec), fmt(mx, v.dec))

    # ------------------------------------------------------------------
    def chunk_text(self, o):
        """Texto autocontenido de la opcion o (para RAG): prefijo + linea."""
        c, v = self.opt_comp[o], self.opt_var[o]
        if v < 0:
            return self.opt_text[o]
        return chunk_prefix(ALL_COMPS[c], ALL_VARS[v].name) + self.opt_text[o]

    def _costs(self, counter, cache_dir, verbose):
        h = hashlib.sha1()
        h.update((TREE_VERSION_ECON if getattr(self.ds, "econ", False) else TREE_VERSION).encode())
        h.update(counter.path.encode())
        for t in self.opt_text[:: max(1, self.N // 2000)]:
            h.update(t.encode())
        h.update(str(self.N).encode())
        key = h.hexdigest()[:16]
        path = os.path.join(cache_dir, "costs_%s.npz" % key) if cache_dir else None
        if path and os.path.exists(path):
            z = np.load(path)
            self.opt_cost, self.chunk_cost = z["opt_cost"], z["chunk_cost"]
            return
        if verbose:
            print("tokenizando %d opciones..." % self.N, flush=True)
        self.opt_cost = np.asarray(counter.count_batch([t + "\n" for t in self.opt_text]), dtype=np.int64)
        self.chunk_cost = np.asarray(counter.count_batch(
            [self.chunk_text(o) + "\n" for o in range(self.N)]), dtype=np.int64)
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez(path, opt_cost=self.opt_cost, chunk_cost=self.chunk_cost)

    # ------------------------------------------------------------------
    def options_of(self, i):
        return range(self.opt_ptr[i], self.opt_ptr[i + 1])

    def render(self, opts):
        """Contexto jerarquico a partir de un conjunto de opciones (una por nodo)."""
        order = sorted(opts, key=lambda o: (self.opt_node[o], o))
        return "\n".join(self.opt_text[o] for o in order)

    def cost_of(self, opts):
        return int(sum(self.opt_cost[o] for o in opts))

    def render_chunks(self, opts):
        """Contexto de RAG: encabezado global + fragmentos autocontenidos en orden de rango."""
        return "\n".join([self.opt_text[0]] + [self.chunk_text(o) for o in opts])

    def cost_chunks(self, opts):
        return int(self.opt_cost[0] + sum(self.chunk_cost[o] for o in opts))

    def describe(self):
        res = np.bincount(self.opt_res, minlength=8)
        return {"nodes": int(self.n), "options": int(self.N), "days": int(self.nd),
                "options_by_res": {RES_NAMES[r]: int(res[r]) for r in range(8) if r < 7 or res[r]},
                "tokens_all_raw": int(self.opt_cost[np.isin(self.opt_res, [R_HDR, R_WHDR, R_RAW, R_VAL])].sum()),
                "tokens_all_options": int(self.opt_cost.sum())}
