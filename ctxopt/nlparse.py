# -*- coding: utf-8 -*-
"""
Analizador de lenguaje natural -> marco (op, partes) del conjunto principal.

Reglas deterministas, en este orden:
  1. normalizacion: minusculas, sin acentos, CO2/m2/euros unificados;
  2. compartimentos: alias exactos y, si no, el nombre mas cercano por distancia de
     edicion (Damerau restringida) con ventaja estricta sobre el segundo;
  3. correccion de errores de dedo: palabra desconocida -> unica palabra del vocabulario
     a distancia 1 (2 si tiene 8 letras o mas);
  4. umbrales de horas (rango o un solo umbral), que se quitan del texto antes de leer fechas;
  5. medida (variable) y operacion (valor, cociente, ranking) por patrones con prioridad;
  6. ventana: fechas relativas a `today`, rangos, semanas (incluida la ISO), meses, dias y
     temporada, con las convenciones de docs/criterio_preguntas.md.
Si falta la medida, el compartimento o la ventana, devuelve None (no adivina).

LLMParser hace lo mismo con Qwen3-1.7B (JSON a T = 0); se mide como capa aparte.
"""
import json
import re
import unicodedata
from datetime import date, timedelta

from .data import COMPARTMENTS, EXTERIOR, EXTERIOR_VARS, VAR
from .economics import BANDS
from .queries import Part
from .semantic import frame_key, normalize_frame

MONTHS = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7, "agosto": 8,
          "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
          "ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6, "jul": 7, "ago": 8, "sep": 9, "sept": 9,
          "oct": 10, "nov": 11, "dic": 12}
MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
WEEKDAYS = {"lunes": 0, "martes": 1, "miercoles": 2, "jueves": 3, "viernes": 4, "sabado": 5, "domingo": 6}
NUMWORDS = {"un": 1, "una": 1, "uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7,
            "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12, "catorce": 14, "quince": 15}
NUM_RE = r"(\d+|" + "|".join(NUMWORDS) + r")"

TEAM_ALIASES = {"reference": "Reference", "aicu": "AICU", "automatoes": "Automatoes", "digilog": "Digilog",
                "iuacaas": "IUACAAS", "theautomators": "TheAutomators", "automators": "TheAutomators"}
RE_EXTERIOR = r"\bexterior\b|\bafuera\b|estacion meteorologica|\bintemperie\b"
TEAM_RE = "|".join(list(TEAM_ALIASES) + ["referencia"])

# variables de clima y recursos (conjunto de estres), en orden de prioridad; cada coincidencia
# consume su texto para que "temperatura del tubo de calefaccion de riel" no cuente tambien como
# temperatura del aire o calefaccion
BASE_VARS = [
    ("PipeLow", r"(?:(?:temperatura|\btemp\b\.?)(?: [a-z.]+){0,3} (?:del |de |el )?)?tubo[a-z ]{0,40}riel"
                r"(?: de (?:la )?calefaccion)?|\briel\b|pipelow"),
    ("PipeGrow", r"(?:(?:temperatura|\btemp\b\.?)(?: [a-z.]+){0,3} (?:del |de |el )?)?tubo[a-z ]{0,40}cultivo|pipegrow"),
    ("HumDef", r"deficit (?:de )?humedad|humdef|deficit hidrico|deficit de vapor"),
    ("Iglob", r"radiacion(?: solar)?(?: global)?|\brad\b\.?(?: solar)?(?: global)?|iglob|\bsol\b|irradiancia"),
    ("Rhout", r"humedad(?: relativa)?(?: del aire)? (?:exterior|de afuera|afuera)|rhout"),
    ("Tout", r"temperatura(?: del aire)? (?:exterior|de afuera|afuera)|\btout\b|\btemp\.? (?:exterior|afuera)|"
             r"\bt (?:exterior|de afuera|afuera)\b|"
             r"(?:mas )?(?:caliente|calor|frio) afuera|afuera (?:hizo|estuvo) (?:mas )?(?:caliente|calor|frio)"),
    ("Windsp", r"viento|windsp"),
    ("Rhair", r"humedad(?: relativa)?|humed[oa]s?\b|\bhr\b|\brh\b|rhair"),
    ("CO2air", r"concentracion (?:de )?co2|co2 (?:del|en el|en) aire|\bppm\b|nivel[a-z ]{0,20}co2|co2air|"
               r"co2 ambiental"),
    ("Tair", r"temperatura|\btemp\b|\btair\b|\bt del aire\b|\bt aire\b|"
             r"\bt\b(?=\.?,? (?:y )?(?:la |el )?(?:max|min|prom|media|hr\b|rh\b|humedad|fuera|por (?:encima|debajo|arriba|"
             r"abajo)|arriba|abajo|sobre|bajo|interior|del aire|aire|mayor|menor))|(?<=\bla )t\b"),
    ("Irr", r"riego|\birr\b|regad|\bse rego\b|\brego\b|regaron"),
    ("Drain", r"drenaje|\bdrain\b|drenad|dreno"),
]
WEAK_VARS = [("Heat_cons", r"calefaccion|\bcalor\b|heat_cons"), ("ElecHigh", r"electricidad|\bluz\b|elechigh")]


def base_vars(t, with_weak=False):
    """Variables de clima y recursos mencionadas, en orden de aparicion. Los patrones se aplican
    por prioridad sobre el texto completo y una coincidencia que se traslapa con otra ya aceptada
    se descarta."""
    extra = []
    if not re.search(r"(?:consum|cost|gast|\bkg\b|kilos|inyect|dosific|\bpag|euro)[a-z]*(?: [a-z]+){0,3} (?:de |del )?"
                     r"co2|co2(?: [a-z]+){0,3} (?:consum|inyect|dosific|gast|cost|pag|us[oa]r?on?\b)", t):
        extra = [("CO2air", r"\bco2\b")]            # CO2 a secas, sin consumo ni costo: concentracion
    spans, found = [], []
    for var, pat in BASE_VARS[:9] + extra + BASE_VARS[9:] + (WEAK_VARS if with_weak else []):
        for m in re.finditer(pat, t):
            if m.end() > m.start() and not any(m.start() < e and s_ < m.end() for s_, e in spans):
                spans.append((m.start(), m.end()))
                found.append((m.start(), var))
    out = []
    for _, v in sorted(found):
        if v not in out:
            out.append(v)
    return out

VOCAB = set("""
calefaccion calor calentar calentamiento calefactor termica termico electricidad electrica electrico
iluminacion luz luces lamparas lampara energia dioxido carbono mano obra labor jornales jornal personal
trabajo trabajadores costo costos costaron costo gasto gastos gastaron gastado pago pagaron pagado euros
dinero precio consumo consumos consumio consumieron consumida consumido usaron utilizaron uso cosecha
cosechas cosecharon cosecho cosechado cosechados cosechada produccion produjo produjeron producidos
producido rendimiento kilos kilogramos tomate tomates clase primera segunda comercial comercializable
total totales ingreso ingresos ventas venta vendio vendieron facturacion ganancia ganancias utilidad
beneficio neta neto horas temperatura humedad relativa rango intervalo fuera encima debajo arriba abajo
menos mayor menor maximo minimo maxima minima promedio media diario diaria semana semanas temporada ciclo
cultivo campana reto experimento compartimento compartimentos compartimiento equipo equipos invernadero
invernaderos eficiencia productividad pico punta valle nocturno nocturna diurno ayer anteayer antier
pasado pasada anterior antepasada hace dias desde hasta inicio entre durante cuanto cuantos cuanta cuantas
cual cuales quien lugar primero ultimo mejor peor acumulado acumulada suma sumo grados porcentaje
lunes martes miercoles jueves viernes sabado domingo enero febrero marzo abril mayo junio julio agosto
septiembre octubre noviembre diciembre referencia
exterior interior afuera hora tubo riel radiacion solar global deficit concentracion nivel aire agua riego
regar regaron drenaje drenado caliente frio clima valores registro registraron alcanzo
llego gano gana ganaron quedo salio tope pico estacion meteorologica viento semanal mensual
rego dreno drenaron sumaron medio ambiente
""".split())
COMMON = set("""
que fue fueron tuvo tuvieron hubo estuvo estuvieron dime dame decir necesito saber quiero quisiera podrias
puedes cada todo toda todos todas mismo misma este esta ese esa mes meses ano anos poco pocos poca pocas
alto alta altos bajo baja bajos bueno buena cosa algo cuando donde como para sobre segun tiene tienen
seis cinco cuatro tres siete ocho nueve diez kilo gramo valor valores dato datos numero porfa favor
paso pasaron pasamos llevo lleva estaba estaban fueron sera seria hubo habia queda quedaron cerro cerramos
punto puntos marco marcaron termino terminaron terminar terminada terminado acaba acabo cerrar concluyo finalizo
curso actual hoy fecha cociente cocientes utilizada utilizado utilizadas utilizados ventana ventanas medida medidas
medido luego junto juntos diferencia gramos
""".split())


# ----------------------------------------------------------------------
ABBREV = [(r"\bsem\.", "semana "), (r"\bsem\b", "semana"), (r"\bcomp\.", "compartimento "), (r"\btemp\.", "temperatura "),
          (r"\bcalef\.", "calefaccion "), (r"\belec\.", "electricidad "), (r"\bilum\.", "iluminacion "),
          (r"\bprom\.", "promedio "), (r"\bhrs\.?", "horas "), (r"\bkgs\b", "kg"), (r"\bdef\.", "deficit "),
          (r"\bh\.r\.?", "hr "), (r"\bdioxido de carbono\b", "co2"), (r"\bref\.", "referencia "), (r"\bext\.", "exterior "),
          (r"\bcl\.", "clase "), (r"\bgan\.", "ganancia "), (r"\bprod\.", "produccion "), (r"\bcuantas h\b", "cuantas horas"),
          (r"^h con\b", "horas con"), (r"\bqeu\b", "que"), (r"\bdai\b", "dia"), (r"\bmse\b", "mes")]


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def normalize(text):
    t = text.replace("CO₂", "CO2").replace("co₂", "co2").replace("²", "2").replace("€", " euros ")
    t = re.sub(r"\bM\.?O\.?(?=[\s,;:)?]|$)", "mano de obra", t)      # MO, M.O. (antes de pasar a minusculas)
    t = strip_accents(t.lower())
    t = t.replace("°c", " grados ").replace("º", "°").replace("°", " grados ")
    t = re.sub(r"[¿?¡!;\"“”()\[\]{}]", " ", t)
    t = re.sub(r"\bthe ?automators?\b", "theautomators", t)
    for a, b in ABBREV:
        t = re.sub(a, b, t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def osa(a, b):
    """Distancia de Damerau-Levenshtein restringida (transposicion de vecinas = 1)."""
    la, lb = len(a), len(b)
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[la][lb]


def _closest(tok, words, maxd, same_len=False):
    """Palabra mas cercana con ventaja estricta. same_len: en un empate gana la unica candidata de la
    misma longitud que el token (letras cambiadas o transpuestas: "mayro" -> "mayor" y no "mayo")."""
    best, ties = None, []
    for w in words:
        if abs(len(w) - len(tok)) > maxd:
            continue
        dd = osa(tok, w)
        if dd <= maxd:
            ties.append((dd, w))
    if not ties:
        return None
    ties.sort()
    if len(ties) > 1 and ties[0][0] == ties[1][0]:
        if same_len:
            eq = [w for d_, w in ties if d_ == ties[0][0] and len(w) == len(tok)]
            if len(eq) == 1:
                return eq[0]
        return None
    best = ties[0][1]
    return best


def find_comps(norm, original):
    """Compartimentos mencionados, en orden de aparicion (sin repetir)."""
    out = []
    toks = re.findall(r"[a-z0-9]+", norm)
    # "Referencia" con mayuscula a media oracion es el nombre del equipo
    cap = any(m.start() > 0 and original[:m.start()].rstrip()[-1:] not in ".¿?¡!"
              for m in re.finditer(r"\bReferencia\b", original)) or re.search(r"\bRef\b\.?", original) is not None
    for k, t in enumerate(toks):
        c = TEAM_ALIASES.get(t)
        if c is None and t == "referencia":
            prev = " ".join(toks[max(0, k - 3):k])
            if re.search(r"compartiment|compartimient|equipo|invernadero|comp\b|\bel de\b|\bla de\b", prev) or cap:
                c = "Reference"
        if c is None and len(t) >= 4 and t not in VOCAB and t not in COMMON:
            maxd = 1 if len(t) <= 6 else 2
            w = _closest(t, list(TEAM_ALIASES), maxd)
            if w is not None:
                c = TEAM_ALIASES[w]
        if c is not None and c not in out:
            out.append(c)
    if re.search(RE_EXTERIOR, norm) and EXTERIOR not in out:
        out.append(EXTERIOR)
    return out


def ambiguous_comp(norm):
    """True si el texto nombra un compartimento que no se puede resolver: una palabra a la misma distancia de dos
    equipos ("Automatos": Automatoes o TheAutomators). En ese caso no se suponen los seis."""
    for t in re.findall(r"[a-z0-9]+", norm):
        if len(t) < 4 or t in VOCAB or t in COMMON or t in TEAM_ALIASES:
            continue
        maxd = 1 if len(t) <= 6 else 2
        near = {TEAM_ALIASES[w] for w in TEAM_ALIASES if abs(len(w) - len(t)) <= maxd and osa(t, w) <= maxd}
        if len(near) >= 2:
            return True
    return False


def correct_typos(norm):
    def fix(m):
        t = m.group(0)
        if len(t) < 4 or t in VOCAB or t in COMMON or t in TEAM_ALIASES or t in MONTHS:
            return t
        w = _closest(t, VOCAB, 1 if len(t) < 8 else 2, same_len=len(t) >= 5)
        return w or t
    return re.sub(r"[a-z]+", fix, norm)


# ----------------------------------------------------------------------
# umbrales de horas
# ----------------------------------------------------------------------
NUM = r"(\d+(?:[.,]\d+)?)"
UNIT = r"(?: ?(?:grados|%|por ?ciento|c\b))?"
ART = r"(?:l| el| la| los| las| del| de)?"
ABOVE = (r"(?:por encima de|encima de|por arriba de|arriba de|mas de|mayor(?:es)? (?:a|que|de)|superior(?:es)? a|"
         r"sobre|excedio|supero|rebaso|se paso de|paso de|>)" + ART)
BELOW = (r"(?:por debajo de|debajo de|por abajo de|abajo de|menos de|menor(?:es)? (?:a|que|de)|inferior(?:es)? a|"
         r"bajo|<)" + ART)
# "fuera de [a, b]" dicho como negacion de estar dentro, o como salida del rango
NEG_IN = (r"(?:\bno (?:se )?(?:mantuvo|estuvo|quedo|permanecio|se mantuvo)(?: dentro)?|\bsin (?:mantenerse|estar|quedarse)"
          r"(?: dentro)?)")
NOT_IN = r"(?:" + NEG_IN + r"|\b(?:se )?sali[oa]n?)"
RANGE_WORD = r"(?:del?|de los|de la) (?:rango|intervalo|limites?|margen|banda|franja)(?: de| entre)?"


def _f(x):
    return float(x.replace(",", "."))


def find_thresholds(t):
    """Devuelve (tipo, thr, thr2, texto sin umbrales)."""
    pats = [
        (r"fuera (?:del?|de los|de las|de la)? ?(?:rango|intervalo|limites?|margen|banda|franja)?(?: de| entre| optimo de| "
         r"agronomico de)? ?" + NUM + UNIT + r" ?(?:a|y|-|–|al|hasta|,) ?" + NUM + UNIT, "out", 1, 2),
        (NEG_IN + r" ?(?:del?|de los|de la)? ?(?:rango|intervalo|limites?|margen|banda)?(?: de| entre)? ?" + NUM + UNIT
         + r" ?(?:a|y|-|–|al|hasta|,) ?" + NUM + UNIT, "out", 1, 2),
        (NOT_IN + " " + RANGE_WORD + " ?" + NUM + UNIT + r" ?(?:a|y|-|–|al|hasta|,) ?" + NUM + UNIT, "out", 1, 2),
        # "se salio la humedad del rango de 60 a 90", "no estuvo la HR entre 60 y 90": el sujeto entre el verbo y
        # el rango se conserva; "salio" exige la palabra rango (o intervalo, margen...), la negacion acepta "entre"
        (NOT_IN + r"((?: [a-z0-9]+){1,6}?) " + RANGE_WORD + " ?" + NUM + UNIT + r" ?(?:a|y|-|–|al|hasta|,) ?" + NUM + UNIT,
         "out_keep", 2, 3),
        (NEG_IN + r"((?: [a-z0-9]+){1,6}?) (?:entre(?: los| las)?|dentro de(?: los| las)?) ?" + NUM + UNIT
         + r" ?(?:a|y|-|–|al|hasta|,) ?" + NUM + UNIT, "out_keep", 2, 3),
        # "se salio la T interior de 17-27 grados": "salio ... de a-b" nombra el rango
        (r"\b(?:se )?sali[oa]n?((?: [a-z0-9]+){1,6}?) de " + NUM + UNIT + r" ?(?:-|–|a) ?" + NUM + UNIT, "out_keep", 2, 3),
        (BELOW + " " + NUM + UNIT + r" (?:o|u|y|ni) (?:" + ABOVE + " )?" + NUM + UNIT, "out", 1, 2),
        (ABOVE + " " + NUM + UNIT + r" (?:o|u|y|ni) (?:" + BELOW + " )?" + NUM + UNIT, "out_rev", 1, 2),
        (r"(?:fuera|afuera) (?:del?|de los)? ?(?:rango|intervalo)? ?" + NUM + UNIT + r" ?- ?" + NUM + UNIT, "out", 1, 2),
        (ABOVE + " " + NUM + UNIT, "above", 1, None),
        # "supero la temperatura los 24 grados": el sujeto entre el verbo y el umbral se conserva
        (r"\b(?:supero|rebaso|excedio|sobrepaso|se paso de|paso de)((?: [a-z0-9]+){1,5}?) (?:los |las |el |la |de )?" + NUM
         + UNIT, "above_keep", 2, None),
        (BELOW + " " + NUM + UNIT, "below", 1, None),
    ]
    for pat, kind, g1, g2 in pats:
        m = re.search(pat, t)
        if not m:
            continue
        rest = t[:m.start()] + " " + t[m.end():]
        if kind in ("out_keep", "above_keep"):
            rest = t[:m.start()] + m.group(1) + " " + t[m.end():]
            kind = kind[:-5]
        if kind == "out":
            a, b = _f(m.group(g1)), _f(m.group(g2))
            return "hours_outside", min(a, b), max(a, b), rest
        if kind == "out_rev":
            a, b = _f(m.group(g1)), _f(m.group(g2))
            return "hours_outside", min(a, b), max(a, b), rest
        if kind == "above":
            return "hours_above", _f(m.group(g1)), None, rest
        return "hours_below", _f(m.group(g1)), None, rest
    if re.search(r"fuera (?:del?|de) (?:su |el |los )?(?:rango|intervalo|limites?|margen)|fuera de rango|"
                 + NOT_IN + r" ?(?:del?|de su) (?:rango|intervalo|margen|banda)", t):
        return "hours_outside", None, None, t           # rango agronomico por defecto
    return None, None, None, t


# ----------------------------------------------------------------------
# medida y operacion
# ----------------------------------------------------------------------
RE_HEAT = r"calef|calor|calent|termic|heating|\bheat_cons\b"
RE_ELEC = r"electric|\bluz\b|luces|ilumin|lampar|\bkwh\b|focos|\bhps\b|\belec\b|\bilum\b|\belec(?:high|low|tot)\b"
RE_CO2 = r"\bco2\b|dioxido|carbon"
RE_LABOR = r"mano de obra|\blabor|jornal|personal|trabajador|\btrabajo\b|operari"
RE_COST = r"\bcost|\bgast|\bpag|\beuros?\b|dinero|precio|cuanto (?:nos |les )?salio|\beur\b"
RE_COST_STRONG = r"\bcost|\beuros?\b|dinero|precio|\bpag|\beur\b|cuanto (?:nos |les )?salio"
RE_CONS = r"consum|\buso\b|\busad|\busaron|utiliz|\bmj\b|\bkwh\b|kg de co2|kilos de co2|energia|inyect|dosific"
RE_PEAK = r"\bpico\b|\bpunta\b|07:00|7:00|7 a 23|7 a 11|diurn|tarifa alta|horario alto|horas caras"
RE_VALLE = r"\bvalle\b|fuera de (?:horas? )?pico|nocturn|23 a 7|tarifa baja"
RE_TOTAL_AB = (r"clase a (?:mas|y|\+|con) (?:la )?(?:clase )?b|\ba ?\+ ?b\b|\ba y b\b|\ba mas b\b|ambas clases|"
               r"las dos clases|primera (?:mas|y|\+|con) (?:la )?segunda|segunda (?:mas|y|\+) (?:la )?primera|"
               r"ambas calidades")
RE_PEAK_TOT = r"pico (?:mas|y|\+) valle|valle (?:mas|y|\+) pico"


# "por MJ", "por cada kWh", "kg/MJ", eficiencia: un cociente de cosecha entre energia (lo usa tambien llmparse)
RE_RATIO = (r"\bpor (?:cada )?(?:un |1 )?(?:mj|megajoule|megajulio|kwh|kilowatt)|kg ?/ ?(?:mj|kwh)|"
            r"kilos? ?/ ?(?:mj|kwh)|eficien|productividad (?:energ|por)|"
            r"\b(?:kg|kilos?)\b[^/]{0,40}/ ?(?:mj|kwh)\b")


def _prod_var(t):
    if re.search(RE_TOTAL_AB + r"|\btotal\b|toda la cosecha|cosecha completa|totales", t):
        return "ProdTot"
    if re.search(r"no comercial|clase b\b|\bsegunda\b|categoria b\b|\bcalidad b\b|\btipo b\b", t):
        return "ProdB"
    if re.search(r"clase a\b|\bprimera\b|comercializable|comercial\b|exportacion|categoria a\b|\bcalidad a\b|\btipo a\b",
                 t):
        return "ProdA"
    return "ProdTot"


def find_measure(t):
    """(op, var, var_den) o (None, ...). t: texto normalizado y corregido."""
    is_ratio = re.search(RE_RATIO, t)
    if is_ratio:
        if re.search(r"\bmj\b|megajoule|megajulio|" + RE_HEAT, t):
            den = "Heat_cons"
        elif re.search(RE_ELEC, t):
            den = "ElecTot"
        else:
            return None, None, None
        return "ratio", _prod_var(t), den
    if re.search(r"\bganancia|utilidad neta|beneficio|\bprofit\b|utilidad\b|ganaron (?:en )?neto|margen neto|"
                 r"\bgan(?:o|a|an|aron|aba|aban|ado)\b[^.?]{0,40}\bnet[oa]s?\b|\ben (?:terminos )?net[oa]s?\b|"
                 r"\b(?:resultado|saldo) neto\b", t):
        return "value", "Profit", None
    if re.search(r"ingreso|\bventas?\b|vendi|vender|facturac|facturo|facturaron|facturado|facturar", t):
        return "value", "Income", None
    has_res = [bool(re.search(r, t)) for r in (RE_HEAT, RE_ELEC, RE_CO2, RE_LABOR)]
    if re.search(r"cosech|produc|rendimiento|\bkilos? de tomate|\bkg de tomate|tomates?\b|recolect|"
                 r"\b(?:kg|kilos?)\b[^.]{0,25}\bclase [ab]\b", t) and not any(has_res[:3]):
        return "value", _prod_var(t), None
    cost = re.search(RE_COST, t) is not None
    if cost and not re.search(RE_COST_STRONG, t) and re.search(r"\b(?:mj|kwh)\b|kg de co2|kilos de co2", t):
        cost = False                       # "gasto" con unidad de energia o de masa es consumo
    if has_res[3] and cost:
        return "value", "CostLabor", None
    if has_res[0]:
        return "value", "CostHeat" if cost else "Heat_cons", None
    if has_res[1]:
        # "total" anula pico/valle (consumo total) salvo que el texto diga "en horas pico" o "en horario valle"
        explicit = r"(?:en |de )?(?:horas?|horario|tarifa) (?:pico|punta|valle)"
        tot = RE_PEAK_TOT + (r"|\btotal\b" if not re.search(explicit, t) else "")
        peak = re.search(RE_PEAK, t) and not re.search(tot, t)
        valle = re.search(RE_VALLE, t) and not re.search(tot, t)
        if cost:
            return ("value", None, None) if (peak or valle) else ("value", "CostElec", None)
        return "value", "ElecHigh" if peak else "ElecLow" if valle else "ElecTot", None
    if has_res[2]:
        return "value", "CostCO2" if cost else "CO2_cons", None
    if has_res[3]:
        return "value", "CostLabor", None
    return None, None, None


def climate_var(t):
    if re.search(r"humedad|\bhr\b|\brh\b|rhair|\bh\.r\b", t):
        return "Rhair"
    if re.search(r"temperatura|\btemp\b|\btair\b|\bt\b(?: del)? aire|\bt aire\b|grados|calor", t):
        return "Tair"
    return None


def ranking_op(t, var):
    """argmax/argmin si la pregunta pide el compartimento con el mayor/menor valor."""
    asks = re.search(r"\b(?:que|cual|cuales|quien|quienes)\b[^.]*\b(?:compartiment|compartimient|equipo|invernadero|"
                     r"comp\b|team)|\bquien\b|cual de los|cual fue el (?:equipo|compartimento)|en que (?:equipo|"
                     r"compartimento|invernadero)|ranking|clasificacion|"
                     r"^(?:el |la )?(?:compartimento|compartimiento|equipo|invernadero)s? (?:con|que|de)\b|"
                     r"\b(?:compartimento|compartimiento|equipo|invernadero) con (?:el|la) (?:mayor|menor|max|min|mas|menos)|"
                     r"\b(?:de|entre) (?:los seis|todos los|los 6) (?:compartimentos|equipos|invernaderos)\b[^.]*\b(?:cual|quien)\b",
                     t)
    if not asks:
        return None
    s = re.sub(RE_TOTAL_AB + "|" + RE_PEAK_TOT + r"|mas de \d|menos de \d", " ", t)
    s = re.sub(r"\bmas (?:baj|barat)\w*", "menor", s)
    s = re.sub(r"\bmas (?:alt|grande|car)\w*", "mayor", s)
    mx = re.search(r"\bmayor|\bmas alt|maxim|\bmax\b|mas grande|\bmas\b|primer lugar|primero\b|lider|\bgano\b|ganador|encabez|"
                   r"\bmejor", s)
    mn = re.search(r"\bmenor|\bmas baj|minim|\bmin\b|\bmenos\b|ultimo lugar|mas barat|ahorr|\bpeor", s)
    if mx and mn:
        return None
    if mx:
        good_low = var.startswith("Cost") or var in ("Heat_cons", "ElecTot", "ElecHigh", "ElecLow", "CO2_cons")
        if re.search(r"\bmejor", s) and not re.search(r"\bmayor|\bmas\b|maxim", s) and good_low:
            return "argmin"
        return "argmax"
    if mn:
        good_low = var.startswith("Cost") or var in ("Heat_cons", "ElecTot", "ElecHigh", "ElecLow", "CO2_cons")
        if re.search(r"\bpeor", s) and good_low:
            return "argmax"
        return "argmin"
    return None


def agg_kind(t):
    if re.search(r"promedi|\bmedi[ao]s?\b|\bprom\b", t):
        return "period_mean"
    if re.search(r"\bpor dia\b|\bdiari[oa]s?\b|\bal dia\b|\bcada dia\b", t) and not re.search(
            r"\btotal|\bsuma|acumulad|en conjunto", t):
        return "period_mean"
    return "period_sum"


# ----------------------------------------------------------------------
# ventanas
# ----------------------------------------------------------------------
class Calendar:
    def __init__(self, day_str):
        self.days = [date.fromisoformat(x) for x in day_str]
        self.first, self.last = self.days[0], self.days[-1]
        self.nd = len(self.days)

    def idx(self, d):
        return (d - self.first).days

    def clip(self, a, b):
        a, b = max(a, self.first), min(b, self.last)
        if a > b:
            return None
        return self.idx(a), self.idx(b)

    def year_for(self, month, year=None):
        if year is not None:
            return year + 2000 if year < 100 else year
        return 2019 if month == 12 else 2020


def _num(s):
    return NUMWORDS.get(s) or int(s)


def _month_bounds(y, m):
    a = date(y, m, 1)
    b = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    return a, b


def _monday(d):
    return d - timedelta(days=d.weekday())


def find_dates(t, cal):
    """Fechas explicitas en orden de aparicion: lista de (inicio, fin, fecha, tiene_anio)."""
    found = []
    pats = [
        (r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", "ymd"),
        (r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})\b", "dmy"),
        (r"\b(\d{1,2})(?:ro|o|°)?(?: de)? (" + MONTH_RE + r")\.?(?:,? (?:de |del )?(\d{4}))?\b", "dMy"),
        (r"\b(\d{1,2})-(" + MONTH_RE + r")\.?(?:-(\d{2,4}))?\b", "dMy"),
        (r"\b(" + MONTH_RE + r")\.? (\d{1,2})(?:,? (?:de |del )?(\d{4}))?\b", "Mdy"),
        (r"\b(\d{1,2})/(\d{1,2})\b(?![/.-]\d)", "dm"),
    ]
    used = []
    for pat, kind in pats:
        for m in re.finditer(pat, t):
            if any(m.start() < e and s < m.end() for s, e in used):
                continue
            try:
                if kind == "ymd":
                    d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                    hy = True
                elif kind == "dmy":
                    y = int(m.group(3))
                    d = date(y + 2000 if y < 100 else y, int(m.group(2)), int(m.group(1)))
                    hy = True
                elif kind == "dm":
                    mo = int(m.group(2))
                    d = date(cal.year_for(mo), mo, int(m.group(1)))
                    hy = False
                else:
                    di, mi = (2, 1) if kind == "Mdy" else (1, 2)
                    mo = MONTHS[m.group(mi)]
                    y = int(m.group(3)) if m.group(3) else None
                    d = date(cal.year_for(mo, y), mo, int(m.group(di)))
                    hy = y is not None
            except ValueError:
                continue
            used.append((m.start(), m.end()))
            found.append((m.start(), m.end(), d, hy))
    found.sort()
    return found


def find_window(t, cal, today=None):
    """(d0, d1) en indices del periodo o None. Convenciones relativas en docs/criterio_preguntas.md (seccion 4):
    "la semana que termino ayer" es la semana pasada; "en lo que va de...", "este mes", "esta semana",
    "esta temporada" y "hasta hoy" incluyen hoy; "hasta ayer" no."""
    td = date.fromisoformat(today) if today else None
    # el nombre del dia junto al numero no cambia la fecha: "del lunes 18 al domingo 24 de mayo"
    t = re.sub(r"\b(?:" + "|".join(WEEKDAYS) + r"),? (?=\d{1,2}\b)", "", t)
    t = re.sub(r"\bprimero (?=de (?:" + MONTH_RE + r")\b)", "1 ", t)
    # 1) relativas
    if td is not None:
        m = re.search(r"\b(?:anteayer|antier|antes de ayer)\b", t)
        if m:
            d = td - timedelta(days=2)
            return cal.clip(d, d)
        m = re.search(r"\bayer\b", t)
        if m and not re.search(r"hasta ayer|al dia de ayer|hasta el dia de ayer|"
                               r"(?:termino|acabo|cerro|concluyo|finalizo|terminaron) ayer", t):
            d = td - timedelta(days=1)
            return cal.clip(d, d)
        # "hoy" como dia suelto es el dia de la consulta (seccion 4, agregado antes del cuarto retenido)
        if re.search(r"\bhoy\b", t) and not re.search(r"hasta (?:el dia de )?hoy|al dia de hoy|a la fecha|en lo que va", t):
            return cal.clip(td, td)
        m = re.search(r"\bhace " + NUM_RE + r" dias?\b", t)
        if m:
            d = td - timedelta(days=_num(m.group(1)))
            return cal.clip(d, d)
        m = re.search(r"\b(?:el )?(" + "|".join(WEEKDAYS) + r") (?:pasado|anterior)\b", t)
        if m:
            back = (td.weekday() - WEEKDAYS[m.group(1)]) % 7 or 7
            d = td - timedelta(days=back)
            return cal.clip(d, d)
        n = None
        if re.search(r"\bsemana (?:pasada|anterior)\b|\bsemana que (?:termino|acabo|cerro|concluyo|finalizo)\b|"
                     r"\bsemana que acaba de (?:terminar|cerrar|concluir|pasar)\b|\bultim[oa] semana completa\b", t):
            n = 1
        elif re.search(r"\bsemana antepasada\b", t):
            n = 2
        else:
            m = re.search(r"\bhace " + NUM_RE + r" semanas?\b", t)
            if m:
                n = _num(m.group(1))
        if n:
            a = _monday(td) - timedelta(days=7 * n)
            return cal.clip(a, a + timedelta(days=6))
        n = None
        if re.search(r"\bmes (?:pasado|anterior)\b", t):
            n = 1
        elif re.search(r"\bmes antepasado\b", t):
            n = 2
        else:
            m = re.search(r"\bhace " + NUM_RE + r" mes(?:es)?\b", t)
            if m:
                n = _num(m.group(1))
        if n:
            y, mo = td.year, td.month - n
            while mo < 1:
                y, mo = y - 1, mo + 12
            return cal.clip(*_month_bounds(y, mo))
        # ventanas que terminan hoy (seccion 4): "la ultima semana" son los 7 dias hasta hoy, "el ultimo mes" los 30
        m = re.search(r"\b(?:los )?ultim[oa]s? " + NUM_RE + r" dias\b", t)
        if m:
            return cal.clip(td - timedelta(days=_num(m.group(1)) - 1), td)
        m = re.search(r"\b(?:las )?ultim[oa]s? " + NUM_RE + r" semanas\b", t)
        if m:
            return cal.clip(td - timedelta(days=7 * _num(m.group(1)) - 1), td)
        if re.search(r"\bultim[oa] semana\b(?! completa)", t):
            return cal.clip(td - timedelta(days=6), td)
        if re.search(r"\bultim[oa] mes\b", t):
            return cal.clip(td - timedelta(days=29), td)
        if re.search(r"\besta semana\b|en lo que va de (?:la|esta) semana|\bsemana en curso\b|\bsemana actual\b", t):
            return cal.clip(_monday(td), td)
        if re.search(r"\beste mes\b|en lo que va del mes|en lo que va de este mes|\bmes en curso\b|\bmes actual\b", t):
            return cal.clip(td.replace(day=1), td)
        if re.search(r"hasta ayer|hasta el dia de ayer", t):
            return cal.clip(cal.first, td - timedelta(days=1))
        if re.search(r"en lo que va de (?:la |esta )?temporada|\besta temporada\b|hasta hoy|hasta la fecha|\ba la fecha\b|"
                     r"al dia de hoy|desde que (?:empezo|inicio|arranco|comenzo) la temporada|"
                     r"desde (?:el )?(?:inicio|comienzo|arranque) de la temporada", t):
            ds_ = find_dates(t, cal)
            start = ds_[0][2] if ds_ and re.search(r"\bdesde\b", t[:ds_[0][0]]) else cal.first
            if re.search(r"\bdesde (?:el )?(?:primero|inicio|comienzo|principio) (?:del|de este) mes\b", t):
                start = td.replace(day=1)
            return cal.clip(start, td)               # "desde el 1 de marzo hasta hoy" empieza en esa fecha
    dates = find_dates(t, cal)
    # 2) rango con mes compartido: "del 9 al 15 de marzo (de 2020)"
    m = re.search(r"\b(?:del|entre el|entre|desde el|de|el)? ?(\d{1,2}) (?:al|y el|y|hasta el|a|-) (\d{1,2})(?: de)? ("
                  + MONTH_RE + r")\.?(?:,? (?:de |del )?(\d{4}))?\b", t)
    if m:
        mo = MONTHS[m.group(3)]
        y = cal.year_for(mo, int(m.group(4)) if m.group(4) else None)
        try:
            return cal.clip(date(y, mo, int(m.group(1))), date(y, mo, int(m.group(2))))
        except ValueError:
            pass
    # 3) rango con dos fechas
    if len(dates) >= 2 and re.search(r"^\W*(?:\b(?:al|y el|y|hasta el|hasta|a)\b|-|–|—|/|→)\W*$",
                                     t[dates[0][1]:dates[1][0]]):
        a, b = dates[0][2], dates[1][2]
        if not dates[0][3] and dates[1][3]:
            a = a.replace(year=cal.year_for(a.month, b.year if a.month <= b.month else b.year - 1))
        return cal.clip(min(a, b), max(a, b))
    # 4) semana por fecha de inicio o semana ISO
    m = re.search(r"\bsemana (?:iso )?(?:no\.? |numero |num\.? |#)?(\d{1,2})(?: del? (?:ano )?(\d{4}))?\b", t)
    iso = re.search(r"\b(\d{4})-?w(\d{1,2})\b", t) or re.search(r"\bw(\d{1,2})(?: del?| -)? ?(\d{4})\b", t)
    if iso and not m:                                  # semana ISO escrita 2020-W13 o W13 de 2020
        y, wk = (iso.group(1), iso.group(2)) if len(iso.group(1)) == 4 else (iso.group(2), iso.group(1))
        try:
            a = date.fromisocalendar(int(y), int(wk), 1)
            return cal.clip(a, a + timedelta(days=6))
        except ValueError:
            pass
    if m and not (dates and dates[0][0] <= m.end(1)):
        y = int(m.group(2)) if m.group(2) else 2020
        try:
            a = date.fromisocalendar(y, int(m.group(1)), 1)
            return cal.clip(a, a + timedelta(days=6))
        except ValueError:
            pass
    if dates and re.search(r"\bsemana\b", t[:dates[0][0]]):
        a = _monday(dates[0][2])
        return cal.clip(a, a + timedelta(days=6))
    # 5) un dia
    if dates:
        d = dates[0][2]
        return cal.clip(d, d)
    # 6) mes: "marzo de 2020", "03/2020", "2020-03", "mar-2020", "el mes de marzo"
    m = re.search(r"\b(\d{1,2})/(\d{4})\b", t)
    if m and 1 <= int(m.group(1)) <= 12:
        return cal.clip(*_month_bounds(int(m.group(2)), int(m.group(1))))
    m = re.search(r"\b(\d{4})[-/](\d{1,2})\b(?![-/.]\d)", t)
    if m and 1 <= int(m.group(2)) <= 12:
        return cal.clip(*_month_bounds(int(m.group(1)), int(m.group(2))))
    m = re.search(r"\b(" + MONTH_RE + r")\.?(?:[- ](?:de |del )?(\d{2,4}))?\b", t)
    if m and not (m.group(1) in ("mar", "may") and not m.group(2) and not re.search(
            r"\b(?:en|de|durante|el mes de|mes de|para) " + m.group(1) + r"\b", t)):
        mo = MONTHS[m.group(1)]
        y = cal.year_for(mo, int(m.group(2)) if m.group(2) else None)
        return cal.clip(*_month_bounds(y, mo))
    # 7) temporada
    if re.search(r"temporada|ciclo|campana|\breto\b|experimento|todo el periodo|periodo completo|desde el inicio|"
                 r"en total\b", t):
        return 0, cal.nd - 1
    return None


# ----------------------------------------------------------------------
# ultimo valor registrado: "la ultima temperatura registrada", "la temperatura actual", "ahorita", "mas reciente"
# ("la ultima semana" y "el ultimo mes" son ventanas, no esto)
LAST_RE = re.compile(r"\bultim[oa]s?\b(?! (?:\w+ )?(?:semanas?|mes|meses|dias?|temporada|quincena|horas?)\b)|"
                     r"\bactual(?:es|mente)?\b|\bahor(?:a|ita)\b|\bhorita\b|\ben este momento\b|\bmas recientes?\b|"
                     r"\bal momento\b")
# presente sin fecha ("cuanto CO2 hay", "a cuanto esta la temperatura", "como va la ganancia")
PRESENT_RE = re.compile(r"\bhay\b|\besta\b|\bestan\b|\bmarca\b|\btenemos\b|\bva\b|\blleva\b|\bllevamos\b")
# indicios de que el texto si trae una fecha (si no se pudo leer, no se supone ninguna)
DATEISH_RE = re.compile(r"\d|\b(?:" + MONTH_RE + "|" + "|".join(WEEKDAYS) + r")\b|\bayer\b|\bantier\b|\banteayer\b|"
                        r"\bsemana|\bmes\b|\bmeses\b|\btemporada\b|\bdias?\b|\bquincena|\bdesde\b|\bhasta\b|\bhoy\b")
STAT_WORDS_RE = re.compile(r"maxim|\bmax\b|minim|\bmin\b|promedi|\bmedi[ao]s?\b|mas alt|mas baj|\bmayor\b|\bmenor\b|"
                           r"\bpico\b|\btope\b|\bsuma\b|\btotal\b")
# tipos numericos que se pueden repetir en los seis compartimentos cuando la pregunta no nombra ninguno
EXPANDABLE = ("day_max", "day_min", "day_mean", "last", "week_mean", "week_sum", "period_sum", "period_mean",
              "hours_above", "hours_below", "hours_outside")


class RuleParser:
    def __init__(self, day_str):
        self.S = day_str
        self.cal = Calendar(day_str)

    def parse(self, text, today=None):
        """Devuelve (op, partes) o None; self.why explica la falla. Si la pregunta no dice la fecha, el
        compartimento o la estadistica, se supone (hoy o lo que va de la temporada, los seis compartimentos,
        el promedio del dia) y self.assumed lo dice en palabras para mostrarlo al usuario."""
        self.assumed = []
        r = self._parse(text, today)
        if r is None and self.why == "compartimento":
            if ambiguous_comp(normalize(text)):
                self.why = "compartimento_ambiguo"
                return None
            why, assumed = self.why, list(self.assumed)
            self.assumed = []
            r = self._parse(text, today, all_comps=True)
            if r is None:
                self.why, self.assumed = why, assumed
        return r

    def _today_idx(self, today):
        d = date.fromisoformat(today) if today else self.cal.last
        return min(max(self.cal.idx(d), 0), self.cal.nd - 1)

    def _default_window(self, t, bv, today, last):
        """Ventana cuando la pregunta no trae fecha: hoy para una variable de 5 min o un ultimo valor; lo que va
        de la temporada para una variable diaria o economica (costos, cosecha, ganancia)."""
        ti = self._today_idx(today)
        _, mvar, _ = find_measure(t)
        cumulative = not any(VAR[v].freq == "5min" for v in bv) and (bool(bv) or mvar is not None)
        if cumulative and not last:
            self.assumed.append("sin fecha: lo que va de la temporada (%s al %s)" % (self.S[0], self.S[ti]))
            return 0, ti
        self.assumed.append("sin fecha: hoy (%s)" % self.S[ti])
        return ti, ti

    def _parse(self, text, today=None, all_comps=False):
        self.why = None
        norm = normalize(text)
        comps = find_comps(norm, text)
        if all_comps:                                # se resuelve para uno y se repite en los seis al final
            comps = [COMPARTMENTS[0]] + [c for c in comps if c == EXTERIOR]
        r = self._parse_comps(norm, comps, today)
        if not all_comps or r is None:
            return r
        op, parts = r
        p = parts[0]
        if op != "value" or len(parts) != 1 or p.comp != COMPARTMENTS[0] or p.kind not in EXPANDABLE:
            self.why = "compartimento"
            return None
        t = correct_typos(norm)
        if re.search(r"\b(?:que|cual|quien)\b[^.?]*\b(?:compartiment|equipo|invernadero)", t):
            # "cual compartimento ha pagado menos": un ranking de los seis, no seis valores
            op = "argmin" if re.search(r"\bmen(?:os|or|o)\b|minim|mas baj|\bpeor\b", t) else "argmax"
            return op, [Part(c, p.var, p.d0, p.d1, p.kind, thr=p.thr, thr2=p.thr2) for c in COMPARTMENTS]
        self.assumed.append("sin compartimento: los seis")
        return "multi", [Part(c, p.var, p.d0, p.d1, p.kind, thr=p.thr, key=c, thr2=p.thr2) for c in COMPARTMENTS]

    def _parse_comps(self, norm, comps, today):
        t = correct_typos(norm)
        for alias in TEAM_ALIASES:
            t = re.sub(r"\b%s\b" % alias, " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        hk, thr, thr2, t_nothr = find_thresholds(t)
        bv = base_vars(t_nothr if hk else t)
        code = self._single_code(t)                  # "(PipeLow)" escrito una sola vez: esa es la variable
        if code and code in bv and len(bv) > 1:
            bv = [code]
        if hk and not any(VAR[v].freq == "5min" for v in bv):
            bv = base_vars(t)              # el umbral quitado puede llevarse el contexto de la variable ("T fuera de...")
        win = find_window(t_nothr, self.cal, today)
        last = bool(LAST_RE.search(t))
        win_default = win is None
        if win is None:
            probe = re.sub(r"\b(?:co2\w*|m2|m3|h2o)\b|\b\d+ (?=comparti|equipo|invernadero)", " ", t_nothr)
            if DATEISH_RE.search(probe):
                self.why = "ventana"
                return None
            win = self._default_window(t, bv, today, last)
        d0, d1 = win
        # sin estadistica explicita, "actual", "ultimo" o un presente sin fecha piden el ultimo valor registrado
        want_last_rank = last or (win_default and bool(PRESENT_RE.search(t)))
        want_last = want_last_rank and not STAT_WORDS_RE.search(t)
        # horas fuera de rango o sobre un umbral
        cv = next((v for v in bv if VAR[v].freq == "5min"), None) if hk else None
        if hk and cv:
            if thr is None:
                if cv not in BANDS:
                    self.why = "rango"
                    return None
                thr, thr2 = BANDS[cv]
            c = self._one_comp(comps, cv)
            if c is None:
                return None
            return "value", [Part(c, cv, d0, d1, hk, thr=thr, thr2=thr2)]
        # pregunta de varias partes (perfil, resumen semanal, maximo en cada compartimento)
        multi = self._multi(t, comps, d0, d1, code, want_last)
        if multi:
            return multi
        if EXTERIOR in comps:                        # "la temperatura mas alta afuera" es la exterior
            bv = [{"Tair": "Tout", "Rhair": "Rhout"}.get(v, v) for v in bv]
        op, var, den = find_measure(t)
        if bv and (var is None or not re.search(r"\bcost|\bgast|euro|ingreso|venta|ganancia|utilidad|cosech|produc|"
                                                 r"eficien|\bpor (?:cada )?(?:mj|kwh)", t)):
            var, op = bv[0], "value"
        if var is None:
            self.why = "lluvia" if re.search(r"\bllov|\blluvi|precipitac", t) else "medida"
            return None
        five = VAR[var].freq == "5min"
        # dia de la semana con el mayor valor
        if d1 > d0 and re.search(r"\b(?:que|cual|en que) dia\b|\bque fecha\b|\bel dia (?:con|de|en que)\b|"
                                 r"\bcual fue el dia\b|\bel dia\b[^.]{0,70}\bcon (?:el|la) (?:mayor|mas|max)", t):
            c = self._one_comp(comps, var)
            return None if c is None else ("value", [Part(c, var, d0, d1, "argmax_day")])
        # hora del maximo
        if d0 == d1 and re.search(r"\ba que hora|\bhora (?:del|de|en que|en la que|se)\b|en que momento|"
                                  r"\ba que horas\b|\bhora exacta\b|\ba que h\b", t):
            c = self._one_comp(comps, var)
            return None if c is None else ("value", [Part(c, var, d0, d1, "time_max")])
        rk = ranking_op(t, var) if op == "value" else None
        if rk is None and op == "value" and len([c for c in comps if c != EXTERIOR]) == 2 and \
                (re.search(r"\bcual\b|\bquien\b", t) or re.search(r"\b(?:%s)\b,? (?:o|u) (?:el |la |en )?(?:compartimento |"
                                                               r"equipo |invernadero )?(?:de )?(?:%s)\b" % (TEAM_RE, TEAM_RE), norm)):
            rk = ranking_op(t + " que equipo", var)
        if rk and len([c for c in comps if c != EXTERIOR]) != 1:
            who = [c for c in comps if c != EXTERIOR]
            who = who if len(who) >= 2 else COMPARTMENTS
            kind = "period_sum"
            if five and want_last_rank:
                kind = "last"
            elif five or (d0 == d1 and len(who) == 2):
                kind = "day_max" if re.search(r"maxim|\bmax\b|\btope\b|\bpico\b", t) and five else "day_mean"
            return rk, [Part(c, var, d0, d1, kind) for c in who]
        c = self._one_comp(comps, var)
        if c is None:
            return None
        if op == "ratio":
            return "ratio", [Part(c, var, d0, d1, "period_sum"), Part(c, den, d0, d1, "period_sum")]
        if five:
            if want_last:
                return "value", [Part(c, var, d1, d1, "last")]
            kind = self._stat_kind(t, d0, d1)
            if kind is None and d0 == d1:
                kind = "day_mean"
                self.assumed.append("sin estadística: el promedio del día")
            if kind is None:
                self.why = "estadistica"
                return None
            return "value", [Part(c, var, d0, d1, kind)]
        return "value", [Part(c, var, d0, d1, agg_kind(t))]

    def _one_comp(self, comps, var):
        if var in EXTERIOR_VARS:
            return EXTERIOR
        cs = [c for c in comps if c != EXTERIOR]
        if len(cs) != 1:
            self.why = "compartimento"
            return None
        return cs[0]

    @staticmethod
    def _stat_kind(t, d0, d1):
        mx = re.search(r"maxim|\bmax\b|mas alt|\btope\b|\bpico\b|mayor valor|el mas alto|lo mas alto|\bmayor\b|"
                       r"hasta (?:que|donde)|\bllego\b|\balcanzo\b", t)
        mn = re.search(r"minim|\bmin\b|mas baj|lo mas bajo|menor valor|\bpiso\b|\bmenor\b", t)
        mean = re.search(r"promedi|\bmedi[ao]s?\b|\bprom\b|en promedio", t)
        if d0 == d1:
            if mean and not (mx or mn):
                return "day_mean"
            if mx and not mn:
                return "day_max"
            if mn and not mx:
                return "day_min"
            return None
        if mean or not (mx or mn):
            return "week_mean" if d1 - d0 == 6 else "period_mean"
        if mx and not mn:
            return "period_max"
        if mn and not mx:
            return "period_min"
        return None

    @staticmethod
    def _single_code(t):
        """El codigo de variable si el texto nombra exactamente uno (Tair, PipeLow, Heat_cons...)."""
        codes = {v for v, _ in BASE_VARS if re.search(r"\b%s\b" % v.lower(), t)}
        return codes.pop() if len(codes) == 1 else None

    def _multi(self, t, comps, d0, d1, code=None, want_last=False):
        each = re.search(r"cada uno de los (?:\w+ )?(?:comparti\w*|equipos?|invernaderos?)|cada compartimento|"
                         r"cada equipo|cada invernadero|los seis (?:comparti\w*|equipos|invernaderos)|"
                         r"todos los (?:comparti\w*|equipos|invernaderos)|en los 6\b|de los 6\b|"
                         r"(?:compartimento|equipo|invernadero) por (?:compartimento|equipo|invernadero)|"
                         r"\bpor (?:compartimento|equipo|invernadero)\b", t)
        asks_which = re.search(r"\b(?:que|cual|quien)\b[^.]*\b(?:compartiment|equipo|invernadero)", t) and \
            re.search(r"\bmayor|\bmenor|\bmas\b|\bmenos\b", t) and not each
        if each and not asks_which:
            bv = [code] if code else base_vars(t)
            if len(bv) == 1 and d0 == d1:
                kind = "last" if want_last and VAR[bv[0]].freq == "5min" else self._stat_kind(t, d0, d1)
                if kind:
                    return "multi", [Part(c, bv[0], d0, d1, kind, key=c) for c in COMPARTMENTS]
        bv = base_vars(t, with_weak=True) if len(base_vars(t)) >= 2 and not code else []
        if len(bv) >= 2:
            cs = [c for c in comps if c != EXTERIOR]
            if len(cs) != 1:
                return None
            parts = []
            for v in bv:
                if VAR[v].freq == "5min":
                    k = "day_mean" if d0 == d1 else "week_mean"
                else:
                    k = "period_sum"
                parts.append(Part(cs[0], v, d0, d1, k, key=v))
            return "multi", parts
        return None

    def parse_key(self, text, today=None):
        r = self.parse(text, today)
        return None if r is None else frame_key(*normalize_frame(r[0], r[1]), self.S)


# ----------------------------------------------------------------------
# capa opcional: Qwen3-1.7B extrae el marco en JSON
# ----------------------------------------------------------------------
LLM_VARS = {
    "CostHeat": "costo de calefacción (€)", "CostElec": "costo de electricidad de iluminación (€)",
    "CostCO2": "costo de CO2 (€)", "CostLabor": "costo de mano de obra (€)",
    "Heat_cons": "consumo de energía de calefacción (MJ)", "ElecTot": "consumo total de electricidad (kWh)",
    "ElecHigh": "consumo de electricidad en horas pico (kWh)", "ElecLow": "consumo de electricidad en horas valle (kWh)",
    "CO2_cons": "consumo de CO2 (kg)", "ProdA": "cosecha clase A (kg)", "ProdB": "cosecha clase B (kg)",
    "ProdTot": "cosecha total A más B (kg)", "Income": "ingreso por venta de tomate (€)",
    "Profit": "ganancia neta (€)", "Tair": "temperatura del aire", "Rhair": "humedad relativa del aire",
}
LLM_SYSTEM = (
    "Convierte la pregunta del usuario sobre un invernadero en un objeto JSON con estos campos:\n"
    '  "op": "value" (un valor), "ratio" (kg de tomate por MJ o por kWh), "argmax" o "argmin" (qué compartimento '
    "tuvo el mayor o el menor valor);\n"
    '  "comp": compartimento, uno de ' + ", ".join(COMPARTMENTS) + ' ("*" si son los seis en un ranking);\n'
    '  "var": variable, una de: ' + "; ".join("%s = %s" % kv for kv in LLM_VARS.items()) + ";\n"
    '  "den": en "ratio", "Heat_cons" (por MJ) o "ElecTot" (por kWh); si no, null;\n'
    '  "tipo": "period_sum" (total), "period_mean" (promedio diario), "hours_outside" (horas fuera de un rango), '
    '"hours_above" (horas por encima de un umbral), "hours_below" (horas por debajo);\n'
    '  "desde", "hasta": fechas AAAA-MM-DD (inclusive). Semanas de lunes a domingo. Datos del 2019-12-16 al '
    "2020-05-29; toda la temporada es ese periodo y un mes se recorta a él. Sin año: diciembre es 2019, el resto "
    "2020. Fechas numéricas en día/mes/año. Fechas relativas respecto a la fecha de hoy;\n"
    '  "lo", "hi": umbrales de horas (en "hours_above" y "hours_below" solo "lo"); si no aplica, null.\n'
    "Un costo (euros, cuánto costó, gasto) usa las variables Cost*; un consumo (MJ, kWh, kg de CO2) usa "
    'Heat_cons, ElecTot, ElecHigh, ElecLow o CO2_cons. "ratio" es solo para kg por MJ o por kWh.\n'
    "Responde solo con el JSON en una línea."
)
LLM_EXAMPLES = [
    ("¿Cuánto se gastó en CO2 en el compartimento Digilog del 6 al 12 de enero?", None,
     {"op": "value", "comp": "Digilog", "var": "CostCO2", "den": None, "tipo": "period_sum",
      "desde": "2020-01-06", "hasta": "2020-01-12", "lo": None, "hi": None}),
    ("¿Qué equipo consumió menos energía de calefacción en febrero de 2020?", None,
     {"op": "argmin", "comp": "*", "var": "Heat_cons", "den": None, "tipo": "period_sum",
      "desde": "2020-02-01", "hasta": "2020-02-29", "lo": None, "hi": None}),
    ("horas con HR arriba de 85 en AICU ayer", "2020-02-21",
     {"op": "value", "comp": "AICU", "var": "Rhair", "den": None, "tipo": "hours_above",
      "desde": "2020-02-20", "hasta": "2020-02-20", "lo": 85, "hi": None}),
    ("¿Cuántos kg/m2 de tomate clase B cosechó AICU la semana del 13 de enero?", None,
     {"op": "value", "comp": "AICU", "var": "ProdB", "den": None, "tipo": "period_sum",
      "desde": "2020-01-13", "hasta": "2020-01-19", "lo": None, "hi": None}),
    ("kilos de tomate por cada kWh de luz en Reference en febrero", None,
     {"op": "ratio", "comp": "Reference", "var": "ProdTot", "den": "ElecTot", "tipo": "period_sum",
      "desde": "2020-02-01", "hasta": "2020-02-29", "lo": None, "hi": None}),
    ("¿Cuántas horas estuvo la temperatura fuera del rango de 18 a 25 °C en IUACAAS el 3 de enero?", None,
     {"op": "value", "comp": "IUACAAS", "var": "Tair", "den": None, "tipo": "hours_outside",
      "desde": "2020-01-03", "hasta": "2020-01-03", "lo": 18, "hi": 25}),
]
DEN_ALIASES = {"mj": "Heat_cons", "heat": "Heat_cons", "calefaccion": "Heat_cons", "kwh": "ElecTot",
               "electricidad": "ElecTot", "elec": "ElecTot"}


def llm_prompt(text, today=None):
    msgs = ["<|im_start|>system\n%s<|im_end|>\n" % LLM_SYSTEM]
    for q, td, ans in LLM_EXAMPLES:
        msgs.append("<|im_start|>user\n%sPregunta: %s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n%s"
                    "<|im_end|>\n" % ("Fecha de hoy: %s\n" % td if td else "", q, json.dumps(ans, ensure_ascii=False)))
    msgs.append("<|im_start|>user\n%sPregunta: %s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" % (
        "Fecha de hoy: %s\n" % today if today else "", text))
    return "".join(msgs)


def llm_json_to_frame(obj, day_str):
    """JSON del LLM -> (op, partes) o None."""
    try:
        idx = {d: i for i, d in enumerate(day_str)}
        op = obj["op"]
        a, b = str(obj["desde"]), str(obj["hasta"])
        a, b = max(a, day_str[0]), min(b, day_str[-1])
        d0, d1 = idx[a], idx[b]
        var, kind = obj["var"], obj.get("tipo") or "period_sum"
        if op in ("argmax", "argmin"):
            return op, [Part(c, var, d0, d1, "period_sum") for c in COMPARTMENTS]
        comp = obj["comp"]
        if comp not in COMPARTMENTS:
            return None
        if op == "ratio":
            den = obj["den"]
            den = DEN_ALIASES.get(strip_accents(str(den)).lower(), den)     # acepta la unidad en lugar del codigo
            return op, [Part(comp, var, d0, d1, "period_sum"), Part(comp, den, d0, d1, "period_sum")]
        lo = obj.get("lo")
        hi = obj.get("hi")
        if kind.startswith("hours"):
            lo = float(lo) if lo is not None else None
            hi = float(hi) if hi is not None and kind == "hours_outside" else None
            return "value", [Part(comp, var, d0, d1, kind, thr=lo, thr2=hi)]
        return "value", [Part(comp, var, d0, d1, kind)]
    except (KeyError, TypeError, ValueError):
        return None


class LLMParser:
    def __init__(self, model, day_str):
        self.M = model
        self.S = day_str

    def parse(self, text, today=None):
        out = self.M.complete(llm_prompt(text, today), temperature=0.0, max_tokens=120)
        self.raw = out["text"]
        self.latency = out["latency_s"]
        m = re.search(r"\{.*\}", out["text"], re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
        return llm_json_to_frame(obj, self.S)

    def parse_key(self, text, today=None):
        r = self.parse(text, today)
        return None if r is None else frame_key(r[0], r[1], self.S)
