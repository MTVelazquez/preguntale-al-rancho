# -*- coding: utf-8 -*-
"""
Comprobaciones de un marco (v11). Sirven para resolver un desacuerdo entre los dos analizadores sin entrenar nada:
un marco que no tiene sentido, o que contradice algo que la pregunta dice de forma explícita, pierde.

Hay dos familias y las dos salen del esquema, no de frases concretas:

1. Validez estructural (invalid). Un marco es válido si cada parte respeta el esquema:
     - una variable exterior solo existe en Exterior, y Exterior solo tiene variables exteriores;
     - el tipo existe para la frecuencia de la variable (el máximo del día o las horas sobre un umbral son de
       variables de 5 minutos; la suma de un periodo es de variables diarias);
     - el tipo existe para la ventana (máximo, mínimo, promedio y hora del máximo de un día piden un solo día;
       el día con el máximo y el máximo de un periodo piden más de un día; el promedio semanal, siete días);
     - las horas sobre un umbral traen su umbral, las horas fuera de un rango traen los dos límites en orden,
       y ningún otro tipo trae umbrales;
     - un valor es una parte; un cociente es cosecha entre calor o electricidad del mismo compartimento y la
       misma ventana; un ranking compara al menos dos compartimentos distintos con la misma variable, ventana
       y tipo, y ese tipo es un número; varios datos son al menos dos, sin repetir, de un compartimento con
       varias variables o de una variable en los seis compartimentos.

2. Coherencia con la pregunta (contradictions). La pregunta deja evidencia explícita y el marco debe
   explicarla. Solo va en un sentido: una palabra conocida del texto que el marco no explica cuenta en su
   contra; nunca se castiga a un marco por entender una palabra que estas listas no conocen.
     - Tipo de respuesta. "¿Qué día...?" pide una fecha (si la ventana tiene más de un día); "¿a qué hora...?",
       una hora (si la ventana es un día); "¿qué compartimento...?" o "¿A o B?", un compartimento; "en cada
       compartimento", varios datos; "¿cuántas horas...?" pide horas.
     - Estadística. Si el texto dice máximo (o mayor, más alto), el marco tiene un máximo o un ranking hacia
       arriba; si dice promedio o media, un promedio.
     - Evidencia de v10 (llmparse.text_evidence), aplicada ahora a cualquier marco y no solo al de Qwen3:
       cociente si se pide algo por MJ o por kWh, sin ranking con un solo compartimento nombrado, el código de
       variable escrito, dinero si se piden euros, sentido del ranking y variables de una lista.
     - Lista completa. Si el texto nombra dos o más variables de clima o de recursos, el marco las trae todas.
     - Compartimentos. Los compartimentos que el texto nombra están en el marco.

Requisito (tests.test_checks_never_reject_reference): en todos los textos ya vistos ninguna comprobación rechaza
el marco de referencia. Cada regla se midió por separado en experiments/checks_eval.py. Dos se midieron y se
descartaron porque no rechazaban ningún marco equivocado (DISCARDED): "¿cuánto...?" pide una cantidad, y si el
texto dice mínimo el marco tiene un mínimo.
"""
import re

from .data import COMPARTMENTS, EXTERIOR, EXTERIOR_VARS, VAR
from .llmparse import ASKS_MIN, ASKS_TIME, MONEY_VARS, UP_CUE, VARS_ES, text_evidence
from .nlparse import TEAM_ALIASES, TEAM_RE, Calendar, base_vars, correct_typos, find_thresholds, find_window, normalize
from .semantic import normalize_frame, parse_frame_key

# ----------------------------------------------------------------------
# 1. validez estructural
# ----------------------------------------------------------------------
HOURS = ("hours_above", "hours_below", "hours_outside")
KINDS_5MIN = {"day_max", "day_min", "day_mean", "time_max", "week_mean", "period_mean", "period_max", "period_min",
              "argmax_day", "last"} | set(HOURS)
KINDS_DAY = {"period_sum", "period_mean", "period_max", "period_min", "argmax_day", "last"}
ONE_DAY = {"day_max", "day_min", "day_mean", "time_max"}
MANY_DAYS = {"argmax_day", "period_max", "period_min", "week_mean"}
NOT_A_NUMBER = {"time_max", "argmax_day"}             # la respuesta es una hora o una fecha
RATIO_NUM = {"ProdTot", "ProdA", "ProdB"}
RATIO_DEN = {"Heat_cons", "ElecTot"}


def invalid(op, parts):
    """Lista de razones por las que el marco no respeta el esquema (vacía si es válido)."""
    op, parts = normalize_frame(op, parts)
    out = []
    if not parts:
        return ["sin partes"]
    for p in parts:
        if p.var not in VAR or p.comp not in COMPARTMENTS + [EXTERIOR]:
            out.append("variable o compartimento desconocido")
            continue
        five = VAR[p.var].freq == "5min"
        if (p.var in EXTERIOR_VARS) != (p.comp == EXTERIOR):
            out.append("variable exterior fuera de Exterior, o al revés")
        if p.kind not in (KINDS_5MIN if five else KINDS_DAY):
            out.append("el tipo %s no existe para una variable %s" % (p.kind, "de 5 min" if five else "diaria"))
        if p.d0 > p.d1:
            out.append("ventana al revés")
        if p.kind in ONE_DAY and p.d0 != p.d1:
            out.append("%s pide un solo día" % p.kind)
        if p.kind in MANY_DAYS and p.d0 == p.d1:
            out.append("%s pide más de un día" % p.kind)
        if p.kind == "week_mean" and p.d1 - p.d0 != 6:
            out.append("week_mean pide siete días")
        if p.kind in ("hours_above", "hours_below") and (p.thr is None or p.thr2 is not None):
            out.append("horas sobre un umbral sin su umbral")
        if p.kind == "hours_outside" and (p.thr is None or p.thr2 is None or not p.thr < p.thr2):
            out.append("horas fuera de un rango sin sus dos límites")
        if p.kind not in HOURS and (p.thr is not None or p.thr2 is not None):
            out.append("umbral en un tipo que no lo usa")
    if out:
        return out
    p = parts[0]
    same_window = all(q.d0 == p.d0 and q.d1 == p.d1 for q in parts)
    if op == "value":
        if len(parts) != 1:
            out.append("un valor es una sola parte")
    elif op == "ratio":
        if len(parts) != 2 or not same_window or parts[1].comp != p.comp or p.comp == EXTERIOR or \
                p.var not in RATIO_NUM or parts[1].var not in RATIO_DEN or \
                any(q.kind != "period_sum" for q in parts):
            out.append("un cociente es cosecha entre calor o electricidad, del mismo compartimento y ventana")
    elif op in ("argmax", "argmin"):
        comps = [q.comp for q in parts]
        if len(parts) < 2 or len(set(comps)) != len(comps) or EXTERIOR in comps:
            out.append("un ranking compara al menos dos compartimentos distintos")
        if not same_window or any(q.var != p.var or q.kind != p.kind for q in parts):
            out.append("un ranking compara la misma variable, ventana y tipo")
        if p.kind in NOT_A_NUMBER or p.kind in HOURS and any((q.thr, q.thr2) != (p.thr, p.thr2) for q in parts):
            out.append("un ranking compara números")
    elif op == "multi":
        pairs = [(q.comp, q.var) for q in parts]
        comps, vs = {q.comp for q in parts}, {q.var for q in parts}
        if len(parts) < 2 or len(set(pairs)) != len(pairs) or not same_window:
            out.append("varios datos son al menos dos, sin repetir y de la misma ventana")
        elif not (len(comps) == 1 or (len(vs) == 1 and comps == set(COMPARTMENTS))):
            out.append("varios datos: un compartimento con varias variables o una variable en los seis")
        if any(q.kind in NOT_A_NUMBER for q in parts):
            out.append("varios datos son números")
    else:
        out.append("operación desconocida")
    return out


# ----------------------------------------------------------------------
# 2. coherencia con la pregunta
# ----------------------------------------------------------------------
_PLACE = r"(?:compartimentos?|compartimientos?|equipos?|invernaderos?|comp)"
# "¿qué día...?", "¿en qué fecha...?", "día con el máx.", "día de mayor consumo", "día en que más se regó"
DATE_CUE = re.compile(r"\b(?:que|cual|en que|en cual) (?:fue el |es el |seria el )?dia\b|\b(?:que|cual|en que) (?:fue la )?"
                      r"fecha\b|\bdia (?:con|de|del|en que|en el que|que|donde) (?:el |la |se |hubo )?(?:mayor|maxim\w*|max"
                      r"|mas|pico|tope)\b")
# "¿qué compartimento...?", "¿cuál de los seis equipos...?", "¿quién...?", "compartimento con el mayor..."
COMP_CUE = re.compile(r"\b(?:que|cual|cuales|en que|en cual) (?:fue el |es el |de los |de las )?(?:seis |6 |dos |2 )?"
                      + _PLACE + r"\b|\bquien(?:es)?\b|\b" + _PLACE +
                      r" (?:con|de) (?:el |la |los |las )?(?:mayor|menor|max|maxim[oa]|min|minim[oa]|mas|menos)\b")
# "X o Y": elegir entre dos compartimentos (la misma expresión de las reglas)
A_OR_B = re.compile(r"\b(?:%s)\b,? (?:o|u) (?:el |la |en )?(?:compartimento |equipo |invernadero )?(?:de )?(?:%s)\b"
                    % (TEAM_RE, TEAM_RE))
# "en cada compartimento", "equipo por equipo", "por compartimento" (pero no "por comp. AICU", que nombra uno)
EACH_CUE = re.compile(r"\bcada uno de los (?:\w+ )?" + _PLACE + r"\b|\bcada " + _PLACE + r"\b|\b" + _PLACE + r" por "
                      + _PLACE + r"\b|\bpor " + _PLACE + r"\b(?! (?:de |del |de la )?(?:%s)\b)" % TEAM_RE)
HOW_MUCH = re.compile(r"\bcuant[oa]s?\b")
HOW_MANY_HOURS = re.compile(r"\bcuantas horas\b|\bcuanto tiempo\b|\b(?:numero|cantidad|total) de horas\b")
MEAN_CUE = re.compile(r"\bpromedi\w*|\bmedi[ao]s?\b|\bprom\b")
MIN_CUE = re.compile(r"\bmenor(?:es)?\b|\bmas baj[oa]s?\b|\bminim[oa]s?\b|\bmin\b")      # DOWN_CUE sin "menos"
# "mayor", "menor" o "media" que no hablan de una estadística: comparaciones con un número, "media hora"
NOT_STAT = re.compile(r"\b(?:mayor|menor)(?:es)? (?:a|que|de|o igual)\b|\bmedio ambiente\b|\bmedia (?:hora|noche|tarde|"
                      r"manana)\b|\ba medi[ao]s\b")
MAX_KINDS = {"day_max", "period_max", "argmax_day", "time_max", "hours_above", "hours_outside"}
MIN_KINDS = {"day_min", "period_min", "hours_below", "hours_outside"}
MEAN_KINDS = {"day_mean", "week_mean", "period_mean", "argmax_day"}     # el día del máximo compara promedios diarios
MONEY = {VARS_ES[k] for k in MONEY_VARS}
# reglas activas; cada una se midió por separado (experiments/checks_eval.py)
RULES = ("fecha", "hora", "compartimento", "varios", "horas", "maximo", "promedio", "cociente", "un_compartimento",
         "codigo", "dinero", "sentido", "lista", "completa", "nombrados")
# medidas y descartadas: en los textos vistos no rechazan ningún marco equivocado, así que solo agregan riesgo
DISCARDED = ("cantidad", "minimo")


def answer_type(op, parts):
    """Tipo de la respuesta de un marco: numero, fecha, hora, compartimento o varios."""
    if op in ("argmax", "argmin"):
        return "compartimento"
    if op == "multi":
        return "varios"
    return {"argmax_day": "fecha", "time_max": "hora"}.get(parts[0].kind, "numero")


def question_evidence(text, today, cal):
    """Lo que la pregunta dice de forma explícita (ver el encabezado del módulo)."""
    norm = normalize(text)
    t = correct_typos(norm)
    ev = dict(text_evidence(t, norm, text))
    s = t
    for alias in TEAM_ALIASES:                          # igual que las reglas: sin nombres de equipo
        s = re.sub(r"\b%s\b" % alias, " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    _, _, _, s_nothr = find_thresholds(s)
    win = find_window(s_nothr, cal, today)
    one_day = None if win is None else win[0] == win[1]
    stat = NOT_STAT.sub(" ", s_nothr)

    def says(cue):
        # la palabra debe estar en el texto tal cual y también tras corregir errores de dedo: así un error de
        # dedo no borra la evidencia y la corrección no la inventa ("se midió" se corrige a "medio")
        return cue.search(stat) is not None and cue.search(norm) is not None

    up, down = says(UP_CUE), says(MIN_CUE)
    # el tipo de respuesta se lee en el texto con los nombres de equipo en su lugar: al quitarlos, "el invernadero
    # de Digilog más alto" quedaría como "invernadero de más alto" y parecería un ranking
    which = COMP_CUE.search(t) is not None or (A_OR_B.search(norm) is not None and len(ev["named"]) == 2)
    each = EACH_CUE.search(t) is not None
    ev.update(
        window=win, strong_vars=[v for v in base_vars(t) if v in VAR],
        asks_date=one_day is False and DATE_CUE.search(t) is not None,
        asks_time=one_day is True and ASKS_TIME.search(t) is not None and ASKS_MIN.search(t) is None,
        asks_comp=which and not each,
        asks_each=each and not which,
        asks_amount=HOW_MUCH.search(t) is not None,
        asks_hours=HOW_MANY_HOURS.search(t) is not None,
        says_max=up and not down, says_min=down and not up, says_mean=says(MEAN_CUE))
    return ev


def contradictions(op, parts, ev, rules=RULES):
    """Lista de (regla, razón) en que el marco contradice la evidencia de la pregunta (vacía si es coherente)."""
    op, parts = normalize_frame(op, parts)
    typ = answer_type(op, parts)
    kinds = {p.kind for p in parts}
    vs = [p.var for p in parts]
    comps = {p.comp for p in parts}
    out = []

    def no(rule, why):
        if rule in rules:
            out.append((rule, why))

    # tipo de respuesta
    if ev["asks_date"] and typ != "fecha":
        no("fecha", "la pregunta pide un día y el marco responde %s" % typ)
    if ev["asks_time"] and typ != "hora":
        no("hora", "la pregunta pide una hora y el marco responde %s" % typ)
    if ev["asks_comp"] and typ != "compartimento":
        no("compartimento", "la pregunta pide un compartimento y el marco responde %s" % typ)
    if ev["asks_each"] and typ != "varios":
        no("varios", "la pregunta pide un dato por compartimento y el marco responde %s" % typ)
    if ev["asks_amount"] and not ev["asks_date"] and not ev["asks_time"] and not ev["asks_comp"] and \
            typ not in ("numero", "varios"):
        no("cantidad", "la pregunta pide una cantidad y el marco responde %s" % typ)
    if ev["asks_hours"] and typ == "numero" and not kinds & set(HOURS):
        no("horas", "la pregunta pide horas y el marco no las cuenta")
    # estadística
    if ev["says_max"] and not (kinds & MAX_KINDS or op == "argmax"):
        no("maximo", "el texto dice máximo y el marco no tiene máximo")
    if ev["says_min"] and not (kinds & MIN_KINDS or op == "argmin"):
        no("minimo", "el texto dice mínimo y el marco no tiene mínimo")
    # no se juzga donde el promedio no cambia nada: una variable diaria en un solo día (el promedio es su valor) y
    # un ranking de una variable diaria (ordenar por promedio o por suma de la misma ventana da lo mismo)
    if ev["says_mean"] and not kinds & MEAN_KINDS and not all(
            VAR[p.var].freq == "dia" and (p.d0 == p.d1 or op in ("argmax", "argmin")) for p in parts):
        no("promedio", "el texto dice promedio y el marco no tiene promedio")
    # evidencia de v10, ahora para cualquier marco
    codes = ev["codes"]
    if ev["ratio"] and op != "ratio":
        no("cociente", "la pregunta pide un cociente")
    if len(ev["named"]) == 1 and op in ("argmax", "argmin"):
        no("un_compartimento", "un solo compartimento nombrado no es un ranking")
    if not ev["ratio"] and op != "ratio":
        if len(codes) >= 2 and not (op == "multi" and set(codes) <= set(vs)):
            no("codigo", "el texto escribe varios códigos de variable y el marco no los trae")
        if len(codes) == 1 and (codes[0] not in vs if op == "multi" else vs[0] != codes[0]):
            no("codigo", "el texto escribe el código %s y el marco usa otra variable" % codes[0])
        if ev["money"] and not codes and op != "multi" and vs[0] not in MONEY:
            no("dinero", "la pregunta pide euros y la variable del marco no es dinero")
    if ev["sense"] and op in ("argmax", "argmin") and (ev["sense"] == "up") != (op == "argmax"):
        no("sentido", "el ranking va contra el sentido del texto")
    named_vars = set(codes) | set(ev["named_vars"])
    if op == "multi" and len(set(vs)) >= 2 and len(named_vars) >= 2 and not set(vs) <= named_vars:
        no("lista", "la lista trae una variable que el texto no nombra")
    # lista completa: si el texto nombra dos o más variables de clima o de recursos, el marco las trae todas
    if len(ev["strong_vars"]) >= 2 and len(codes) != 1 and not ev["ratio"] and not named_vars <= set(vs):
        no("completa", "el texto nombra variables que el marco no trae")
    # compartimentos nombrados (una variable exterior no es de ningún compartimento: ahí no se juzga)
    if ev["named"] and comps != {EXTERIOR} and not set(ev["named"]) <= comps:
        no("nombrados", "el texto nombra un compartimento que el marco no trae")
    return out


class Checker:
    """Junta las dos familias para un texto. reasons(key) devuelve la lista de razones en contra de un marco."""

    def __init__(self, day_str, rules=RULES, structural=True):
        self.S, self.cal, self.rules, self.structural = day_str, Calendar(day_str), rules, structural

    def evidence(self, text, today=None):
        return question_evidence(text, today, self.cal)

    def reasons(self, key, ev):
        """key: marco como cadena canónica; ev: self.evidence(text, today)."""
        op, parts = parse_frame_key(key, self.S)
        bad = [("validez", w) for w in invalid(op, parts)] if self.structural else []
        return bad + (contradictions(op, parts, ev, self.rules) if not bad else [])

    def ok(self, key, text, today=None):
        return not self.reasons(key, self.evidence(text, today))
