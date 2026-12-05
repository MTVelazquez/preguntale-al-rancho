# -*- coding: utf-8 -*-
"""
Lector exacto (determinista) del contexto.

Lee SOLO el texto del contexto, reconstruye los datos que contiene y responde la
pregunta con la mejor resolucion disponible. Su exactitud mide si el contexto es
suficiente para responder ("suficiencia"), sin la variabilidad de un LLM: separa
el efecto del algoritmo de seleccion del efecto del modelo de lenguaje.

Tipos del conjunto principal: una suma o promedio de un periodo se arma con el resumen
de la temporada (si la ventana es la temporada), las sumas de las semanas completas
dentro de la ventana y los valores diarios del resto; si falta una pieza no responde.
"""
import re
from collections import defaultdict
from datetime import date

import numpy as np

from .economics import BAND_VAR, BANDS

RE_COMP = re.compile(r"^## (?:Compartimento (\S+)|(Exterior))")
RE_VAR = re.compile(r"^### (\w+):")
RE_CHUNK = re.compile(r"^\[(\S+) \| (\w+): .*?\]\] (.*)$")
RE_WEEK = re.compile(r"^semana del (\S+) al (\S+) \(\d+ días\): (.*)$")
RE_SUM = re.compile(r"^día (\d{4}-\d\d-\d\d) resumen: (.*)$")
RE_HOUR = re.compile(r"^día (\d{4}-\d\d-\d\d) por hora: (.*)$")
RE_RAW = re.compile(r"^día (\d{4}-\d\d-\d\d) cada 5 min: (.*)$")
RE_VAL = re.compile(r"^día (\d{4}-\d\d-\d\d): (\S+)$")
RE_SEASON = re.compile(r"; temporada del (\S+) al (\S+) \(\d+ días\): (.*)$")


def _f(s):
    return np.nan if s == "-" else float(s)


def _pairs(s):
    t = s.split()
    return {t[i]: _f(t[i + 1]) for i in range(0, len(t) - 1, 2)}


def parse(text):
    store = defaultdict(lambda: {"week": {}, "sum": {}, "hour": {}, "raw": {}, "val": {}, "season": None})
    comp = var = None
    for line in text.split("\n"):
        m = RE_COMP.match(line)
        if m:
            comp, var = m.group(1) or m.group(2), None
            continue
        m = RE_VAR.match(line)
        if m:
            var = m.group(1)
            ms = RE_SEASON.search(line)
            if ms and comp is not None:
                store[(comp, var)]["season"] = _pairs(ms.group(3))
            continue
        c, v = comp, var
        m = RE_CHUNK.match(line)
        if m:
            c, v, line = m.group(1), m.group(2), m.group(3)
        if c is None or v is None:
            continue
        s = store[(c, v)]
        m = RE_WEEK.match(line)
        if m:
            s["week"][(m.group(1), m.group(2))] = _pairs(m.group(3))
            continue
        m = RE_SUM.match(line)
        if m:
            s["sum"][m.group(1)] = _pairs(m.group(2))
            continue
        m = RE_HOUR.match(line)
        if m:
            hv = dict(re.findall(r"(\d\d)h=(\S+)", m.group(2)))
            s["hour"][m.group(1)] = np.array([_f(hv.get("%02d" % h, "-")) for h in range(24)])
            continue
        m = RE_RAW.match(line)
        if m:
            vals = []
            for blk in m.group(2).split(" | "):
                vals.extend(_f(x) for x in blk.split(": ", 1)[1].split())
            s["raw"][m.group(1)] = np.array(vals)
            continue
        m = RE_VAL.match(line)
        if m:
            s["val"][m.group(1)] = _f(m.group(2))
    return store


def _nan(fn, a):
    a = np.asarray(a, dtype=float)
    return float(fn(a)) if np.isfinite(a).any() else None


class Reader:
    def __init__(self, day_str):
        self.S = day_str
        self.nd = len(day_str)
        d = [date.fromisoformat(x) for x in day_str]
        # semana (lunes a domingo, recortada al periodo) de cada dia: (primer indice, ultimo indice)
        self.week_of = [(max(0, i - x.weekday()), min(self.nd - 1, i - x.weekday() + 6)) for i, x in enumerate(d)]

    def day_stat(self, s, date, kind):
        key = {"day_max": "max", "day_min": "min", "day_mean": "media"}[kind]
        fn = {"day_max": np.nanmax, "day_min": np.nanmin, "day_mean": np.nanmean}[kind]
        if date in s["raw"]:
            return _nan(fn, s["raw"][date])
        if date in s["sum"]:
            return s["sum"][date].get(key)
        if date in s["val"]:
            return s["val"][date]
        if date in s["hour"]:
            return _nan(fn, s["hour"][date])
        return None

    def part(self, store, p):
        from .utility import is_new_kind
        if is_new_kind(p):                       # periodos y horas del conjunto principal
            return self.part_new(store, p)
        s = store.get((p.comp, p.var))
        if s is None:
            return None
        D = self.S[p.d0]
        if p.kind in ("day_max", "day_min", "day_mean"):
            return self.day_stat(s, D, p.kind)
        if p.kind == "last":                     # ultimo valor registrado: solo con los datos de 5 min o el diario
            for d in range(p.d1, p.d0 - 1, -1):
                Dd = self.S[d]
                if Dd in s["raw"] and np.isfinite(s["raw"][Dd]).any():
                    return float(s["raw"][Dd][np.flatnonzero(np.isfinite(s["raw"][Dd]))[-1]])
                if Dd in s["val"] and s["val"][Dd] is not None and np.isfinite(s["val"][Dd]):
                    return s["val"][Dd]
            return None
        if p.kind == "hours_above":
            if D in s["raw"]:
                return float((s["raw"][D] > p.thr).sum() * 5 / 60)
            if D in s["hour"]:
                return float((s["hour"][D] > p.thr).sum())
            if D in s["sum"]:
                st = s["sum"][D]
                if st.get("max", np.inf) <= p.thr:
                    return 0.0
                if st.get("min", -np.inf) > p.thr:
                    return 24.0
            return None
        if p.kind == "time_max":
            if D in s["raw"] and np.isfinite(s["raw"][D]).any():
                i = int(np.nanargmax(s["raw"][D]))
                return "%02d:%02d" % (i * 5 // 60, i * 5 % 60)
            if D in s["hour"] and np.isfinite(s["hour"][D]).any():
                return "%02d:30" % int(np.nanargmax(s["hour"][D]))
            return None
        days = [self.S[d] for d in range(p.d0, p.d1 + 1)]
        wk = s["week"].get((days[0], days[-1]))
        if p.kind == "week_mean":
            if wk and "media" in wk:
                return wk["media"]
            means = [self.day_stat(s, d, "day_mean") for d in days]
            return float(np.mean(means)) if all(m is not None for m in means) else None
        if p.kind == "week_sum":
            if wk and "suma" in wk:
                return wk["suma"]
            vals = [s["val"].get(d) for d in days]
            return float(np.sum(vals)) if all(v is not None for v in vals) else None
        if p.kind == "argmax_day":
            vals = [(self.day_stat(s, d, "day_mean"), d) for d in days]
            vals = [(v, d) for v, d in vals if v is not None and np.isfinite(v)]
            if not vals:
                return None
            best = max(v for v, _ in vals)
            return next(d for v, d in vals if v == best)
        raise ValueError(p.kind)

    # ------------------------------------------------------------------
    # conjunto principal
    # ------------------------------------------------------------------
    def day_piece(self, s, i):
        """Valor de un dia como pieza de una suma (variable diaria) o su media (variable de 5 min)."""
        D = self.S[i]
        if D in s["val"]:
            return s["val"][D]
        return self.day_stat(s, D, "day_mean")

    def period(self, s, a, b, kind):
        L = b - a + 1
        if a == 0 and b == self.nd - 1 and s["season"]:
            key = "suma" if kind == "period_sum" else "media"
            if key in s["season"]:
                return s["season"][key]
            if kind == "period_mean" and "suma" in s["season"]:
                return s["season"]["suma"] / L
        total, i = 0.0, a
        while i <= b:
            w0, w1 = self.week_of[i]
            wk = s["week"].get((self.S[w0], self.S[w1]))
            if w0 >= a and w1 <= b and wk and "suma" in wk:
                total += wk["suma"]
                i = w1 + 1
                continue
            v = self.day_piece(s, i)
            if v is None or not np.isfinite(v):
                return None
            total += v
            i += 1
        return total if kind == "period_sum" else total / L

    def hours(self, store, p):
        band = BAND_VAR.get(p.var)
        if p.kind == "hours_outside" and BANDS.get(p.var) == (p.thr, p.thr2) and (p.comp, band) in store:
            v = self.period(store[(p.comp, band)], p.d0, p.d1, "period_sum")
            if v is not None:
                return v
        s = store.get((p.comp, p.var))
        if s is None:
            return None
        if p.kind == "hours_outside":
            out = lambda x: (x < p.thr) | (x > p.thr2)  # noqa: E731
        elif p.kind == "hours_below":
            out = lambda x: x < p.thr  # noqa: E731
        else:
            out = lambda x: x > p.thr  # noqa: E731
        total = 0.0
        for i in range(p.d0, p.d1 + 1):
            D = self.S[i]
            if D in s["raw"]:
                total += float(out(s["raw"][D]).sum() * 5 / 60)
            elif D in s["hour"]:
                total += float(out(s["hour"][D]).sum())
            else:
                return None
        return total

    def extreme(self, s, a, b, kind):
        """Maximo o minimo de un periodo: del resumen de la temporada o de las semanas completas y de cada dia."""
        key, fn, day = ("max", max, "day_max") if kind == "period_max" else ("min", min, "day_min")
        if a == 0 and b == self.nd - 1 and s["season"] and key in s["season"]:
            return s["season"][key]
        vals, i = [], a
        while i <= b:
            w0, w1 = self.week_of[i]
            wk = s["week"].get((self.S[w0], self.S[w1]))
            if w0 >= a and w1 <= b and wk and key in wk:
                vals.append(wk[key])
                i = w1 + 1
                continue
            D = self.S[i]
            v = s["val"].get(D) if D in s["val"] else self.day_stat(s, D, day)
            if v is None or not np.isfinite(v):
                return None
            vals.append(v)
            i += 1
        return fn(vals)

    def part_new(self, store, p):
        if p.kind in ("period_sum", "period_mean"):
            s = store.get((p.comp, p.var))
            return None if s is None else self.period(s, p.d0, p.d1, p.kind)
        if p.kind in ("period_max", "period_min"):
            s = store.get((p.comp, p.var))
            return None if s is None else self.extreme(s, p.d0, p.d1, p.kind)
        return self.hours(store, p)

    def answer(self, q, text):
        store = parse(text)
        op = getattr(q, "op", "value")
        if getattr(q, "family", None) is not None:
            from .utility import is_new_kind
            vals = [self.part_new(store, p) if is_new_kind(p) else self.part(store, p) for p in q.parts]
            if op == "value":
                return vals[0]
            if any(v is None for v in vals):
                return None
            if op == "ratio":
                return vals[0] / vals[1] if vals[1] else None
            k = int(np.argmax(vals) if op == "argmax" else np.argmin(vals))
            return q.parts[k].comp
        vals = [self.part(store, p) for p in q.parts]
        if q.kind == "multi":
            return {p.key: v for p, v in zip(q.parts, vals) if v is not None}
        if q.kind == "comp":
            if vals[0] is None or vals[1] is None:
                return None
            return q.parts[0].comp if vals[0] > vals[1] else q.parts[1].comp
        return vals[0]
