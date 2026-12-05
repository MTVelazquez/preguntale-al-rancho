# -*- coding: utf-8 -*-
"""
Opcion de herramienta (L3): mandar el calculo en lugar de los datos.

Para cada parte de la pregunta se agrega una opcion mas al nodo mas chico cuya ventana
contiene la de la parte (el dia, la semana o la variable): una linea con el agregado ya
calculado (suma, promedio, maximo, horas sobre un umbral, hora del maximo, dia con el
mayor valor). Las operaciones entre partes (cociente, ranking, comparacion) agregan una
linea a la raiz. La DP elige en cada nodo entre los datos y el calculo, con el mismo
presupuesto y las mismas restricciones; la opcion de calculo vale lo mismo que una
cobertura exacta de la parte (SCALE) y cuesta sus tokens.

El calculo lo hace el lector exacto (reader.py) sobre los datos completos de la variable
en la ventana (5 min o valor diario), es decir, un camino distinto de las referencias de
queries.Oracle; las pruebas comparan ambos.

Cuando el resultado es una eleccion (compartimento con el mayor o menor valor, dia con el
mayor valor), la linea de la raiz nombra al elegido y descarta a los demas candidatos
("= AICU, no Digilog"; "= 2020-03-04, no otro día"): sin eso, el modelo de 1.7B tiende a
responder el ultimo compartimento o el ultimo dia que aparece en los datos (medido con
canonicas de otras semillas, no con el retenido).
"""
import numpy as np

from .data import ALL_COMPS, VAR
from .reader import Reader, parse
from .tree import K_DAY, K_VAR, K_WEEK, R_RAW, R_SEASON, R_VAL, R_WEEK, VAR_INDEX
from .utility import SCALE

KIND_TEXT = {
    "day_max": "máximo", "day_min": "mínimo", "day_mean": "promedio del día", "time_max": "hora del máximo",
    "week_mean": "promedio de la semana", "week_sum": "suma de la semana", "argmax_day": "día con el mayor valor",
    "period_sum": "total", "period_mean": "promedio diario", "last": "último valor registrado",
    "period_max": "máximo del periodo", "period_min": "mínimo del periodo",
}


def _num(x):
    """Unas 3 cifras significativas en notacion fija (error relativo <= 0.5 %, dentro de toda
    tolerancia). Con mas cifras el modelo de 1.7B a veces copia el numero sin el punto decimal y
    con notacion cientifica (1.07e+03) lo copia mal."""
    a = abs(x)
    if a >= 100:
        return "%.0f" % x
    if a >= 10:
        return "%.1f" % x
    if a >= 1:
        return "%.2f" % x
    s = "%.3g" % x
    return s if "e" not in s else "%.6f" % x


class Executor:
    """Calcula el valor exacto de una parte leyendo los datos completos de su variable."""

    def __init__(self, tree):
        self.tr = tree
        self.rd = Reader(tree.day_str)
        self._store = {}

    def scope_store(self, comp, var, d0, d1):
        tr = self.tr
        m = (tr.opt_comp == ALL_COMPS.index(comp)) & (tr.opt_var == VAR_INDEX[var])
        inside = (tr.opt_d0 >= d0) & (tr.opt_d1 <= d1)
        sel = m & ((tr.opt_res == R_SEASON) | ((tr.opt_res == R_WEEK) & inside) |
                   (((tr.opt_res == R_RAW) | (tr.opt_res == R_VAL)) & inside))
        hdr = np.flatnonzero(m & (tr.kind[tr.opt_node] == K_VAR))[:1]
        comp_hdr = tr.opt_ptr[np.flatnonzero((tr.kind == 1) & (tr.comp == ALL_COMPS.index(comp)))[0]]
        opts = [0, int(comp_hdr)] + [int(o) for o in np.flatnonzero(sel)]
        if not (tr.opt_res[opts] == R_SEASON).any():
            opts += [int(o) for o in hdr]
        return parse(tr.render(opts))

    def part(self, p):
        store = self.scope_store(p.comp, p.var, p.d0, p.d1)
        from .utility import is_new_kind
        return self.rd.part_new(store, p) if is_new_kind(p) else self.rd.part(store, p)

    def last_time(self, p):
        """Hora ("HH:MM") del ultimo valor de 5 min registrado en la ventana de p, o None."""
        s = self.scope_store(p.comp, p.var, p.d0, p.d1).get((p.comp, p.var))
        for d in range(p.d1, p.d0 - 1, -1):
            D = self.tr.day_str[d]
            if s and D in s["raw"] and np.isfinite(s["raw"][D]).any():
                k = int(np.flatnonzero(np.isfinite(s["raw"][D]))[-1])
                return "%02d:%02d" % (k * 5 // 60, k * 5 % 60)
        return None

    def answer(self, op, parts):
        vals = [self.part(p) for p in parts]
        if op == "ratio":
            return vals, (vals[0] / vals[1] if vals[0] is not None and vals[1] else None)
        if op in ("argmax", "argmin") and all(v is not None for v in vals):
            k = int(np.argmax(vals) if op == "argmax" else np.argmin(vals))
            return vals, parts[k].comp
        return vals, None


def part_phrase(p):
    v = VAR[p.var]
    if p.kind == "hours_outside":
        return "horas fuera del rango de %g a %g" % (p.thr, p.thr2)
    if p.kind == "hours_above":
        return "horas por encima de %g" % p.thr
    if p.kind == "hours_below":
        return "horas por debajo de %g" % p.thr
    if p.kind == "argmax_day":
        return "día con el mayor %s" % ("promedio diario" if v.freq == "5min" else "valor")
    return KIND_TEXT[p.kind]


def format_value(p, x):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    unit = VAR[p.var].unit.replace(" por día", "").replace(" por cosecha", "")
    if p.kind.startswith("hours"):
        return "%s h" % _num(x)
    if p.kind == "period_mean":
        unit = VAR[p.var].unit
    return "%s %s" % (_num(x), unit)


def anchor_node(tree, p):
    """Nodo mas chico cuya ventana contiene la de la parte (dia, semana o variable)."""
    ci, vi = ALL_COMPS.index(p.comp), VAR_INDEX[p.var]
    m = (tree.comp == ci) & (tree.var == vi)
    if p.d0 == p.d1:
        k = np.flatnonzero(m & (tree.kind == K_DAY) & (tree.d0 == p.d0))
        if len(k):
            return int(k[0])
    k = np.flatnonzero(m & (tree.kind == K_WEEK) & (tree.d0 <= p.d0) & (tree.d1 >= p.d1))
    if len(k):
        return int(k[0])
    return int(np.flatnonzero(m & (tree.kind == K_VAR))[0])


OP_TEXT = {"ratio": "cociente", "argmax": "compartimento con el mayor valor", "argmin": "compartimento con el menor valor"}


def calc_options(tree, op, parts, executor, counter):
    """
    Opciones de calculo de una pregunta: lista de (nodo global, texto, costo, utilidad, cierra).
    El texto de una opcion reemplaza al del nodo (incluye su encabezado o su etiqueta). Las
    opciones de nodo cierran su subarbol (el calculo sustituye a los datos de abajo); la de la
    raiz repite el resultado con la descripcion completa de la pregunta y no cierra.
    Utilidad por cobertura (mejora 1 de la Q5, analizador v8): cada opcion vale las partes de la pregunta que
    determina. La de un nodo determina su parte (SCALE); la de la raiz, todas las partes que responde (el
    ranking, el cociente o la comparacion completos, o cada valor de una pregunta de varias partes), asi que
    vale SCALE por ese numero. Antes valia SCALE y la DP podia empatar con dos lineas parciales.
    """
    vals, combined = executor.answer(op, parts)
    executor.last_answer = (vals, combined)      # para shown_answer (verificador), sin calcular dos veces
    out = []
    root_lines = []
    which = executor.last_which = []             # parte que determina cada opción (-1: la línea de la raíz)
    for p, x in zip(parts, vals):
        if x is None:
            continue
        i = anchor_node(tree, p)
        head = tree.opt_text[tree.opt_ptr[i]]
        k = tree.kind[i]
        if k == K_DAY:
            head = head.split(":")[0].replace(" resumen", "").replace(" por hora", "").replace(" cada 5 min", "")
        elif k == K_WEEK:
            head = head.split(" (")[0]
        a, b = tree.day_str[p.d0], tree.day_str[p.d1]
        win = "" if k == K_DAY or (k == K_WEEK and tree.d0[i] == p.d0 and tree.d1[i] == p.d1) else \
            " del %s al %s" % (a, b)
        sep = "; " if k == K_VAR else " "
        phrase = part_phrase(p)
        if p.kind == "last" and VAR[p.var].freq == "5min":
            hh = executor.last_time(p)
            phrase += " (a las %s)" % hh if hh else ""
        text = "%s%scálculo%s: %s = %s" % (head, sep, win, phrase, format_value(p, x))
        out.append((i, text, int(counter.count(text + "\n")), SCALE, True))
        which.append(parts.index(p))
        root_lines.append("Cálculo%s: %s de %s (%s) en %s %s = %s%s" % (
            " " + p.key if p.key and op == "multi" else "", phrase, VAR[p.var].desc, p.var, p.comp,
            _window(tree, p), format_value(p, x), ", no otro día" if p.kind == "argmax_day" else ""))
    p = parts[0]
    if op == "ratio" and combined is not None:
        root_lines = ["Cálculo: %s (%s) por cada %s de %s (%s) en %s %s = %s" % (
            VAR[p.var].unit.split(" ")[0].split("/")[0], VAR[p.var].desc, "MJ" if parts[1].var == "Heat_cons" else
            "kWh", VAR[parts[1].var].desc, parts[1].var, p.comp, _window(tree, p), _num(combined))]
    elif op in ("argmax", "argmin") and combined is not None:
        root_lines = ["Cálculo: compartimento con el %s %s de %s (%s) %s = %s, no %s" % (
            "mayor" if op == "argmax" else "menor", part_phrase(p), VAR[p.var].desc, p.var, _window(tree, p),
            combined, " ni ".join(q.comp for q in parts if q.comp != combined))]
    elif op in ("ratio", "argmax", "argmin"):
        root_lines = []
    if root_lines:
        text = tree.opt_text[0] + "\n" + "\n".join(root_lines)
        covers = len(parts) if op in ("ratio", "argmax", "argmin") else len(root_lines)
        out.append((0, text, int(counter.count(text + "\n")), SCALE * covers, False))
        which.append(-1)
        # v10: la raíz ofrece el mismo resultado en una segunda resolución, resumida: encabezado corto y una
        # sola línea con los códigos de variable en lugar de las descripciones. Determina las mismas partes y
        # vale un punto menos por parte, así que la DP la usa solo cuando la completa no cabe.
        short = compact_root(tree, op, parts, vals, combined)
        if short:
            text = ROOT_SHORT + "\n" + short
            out.append((0, text, int(counter.count(text + "\n")), (SCALE - 1) * covers, False))
            which.append(-1)
    return out


ROOT_SHORT = "# Invernadero AGC 2019"


def compact_root(tree, op, parts, vals, combined):
    """Línea de cálculo resumida de la raíz (una sola línea), o None si la pregunta no la admite."""
    p = parts[0]
    if any(q.kind == "last" for q in parts):
        return None                              # el último registro lleva su hora; se queda con la línea completa
    if op == "ratio":
        return "Cálculo: %s por cada %s de %s en %s %s = %s" % (
            p.var, "MJ" if parts[1].var == "Heat_cons" else "kWh", parts[1].var, p.comp, _window(tree, p),
            _num(combined))
    if op in ("argmax", "argmin"):
        return "Cálculo: compartimento con el %s %s de %s %s = %s, no %s" % (
            "mayor" if op == "argmax" else "menor", part_phrase(p), p.var, _window(tree, p), combined,
            " ni ".join(q.comp for q in parts if q.comp != combined))
    items = [(q, x) for q, x in zip(parts, vals) if x is not None]
    if op == "multi":
        if len({q.var for q, _ in items}) == 1 and len(items) > 1:       # una variable en varios compartimentos
            return "Cálculo, %s de %s %s: %s" % (part_phrase(p), p.var, _window(tree, p), "; ".join(
                "%s = %s" % (q.key, format_value(q, x)) for q, x in items))
        return "Cálculo, %s %s: %s" % (p.comp, _window(tree, p), "; ".join(
            "%s %s = %s" % (q.key, part_phrase(q), format_value(q, x)) for q, x in items))
    return "Cálculo: %s de %s en %s %s = %s%s" % (part_phrase(p), p.var, p.comp, _window(tree, p),
                                                  format_value(p, vals[0]), ", no otro día" if p.kind == "argmax_day" else "")


def shown_answer(op, parts, vals, combined, chosen):
    """
    Respuesta que determinan las líneas de cálculo elegidas, con el mismo redondeo que muestran: un número, una
    hora o una fecha (texto), un compartimento o, en una pregunta de varias partes, {clave: valor}.
    chosen: partes cuyas líneas eligió la DP (-1 es la línea de la raíz, que trae la respuesta completa).
    Sin la raíz, un valor suelto se lee de la línea de su nodo y una pregunta de varias partes solo de las partes
    elegidas; un cociente o un ranking necesitan la raíz. None si lo elegido no determina nada.
    """
    def shown(x):
        return None if x is None else x if isinstance(x, str) else float(_num(x))
    root = -1 in chosen
    if op == "ratio":
        return shown(combined) if root else None
    if op in ("argmax", "argmin"):
        return combined if root else None
    if op == "multi":
        d = {p.key: shown(x) for k, (p, x) in enumerate(zip(parts, vals)) if x is not None and (root or k in chosen)}
        return d or None
    return shown(vals[0]) if root or 0 in chosen else None


def _window(tree, p):
    a, b = tree.day_str[p.d0], tree.day_str[p.d1]
    return "el día %s" % a if p.d0 == p.d1 else "del %s al %s" % (a, b)
