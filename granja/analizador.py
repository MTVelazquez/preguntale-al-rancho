# -*- coding: utf-8 -*-
"""
Analizador por reglas de preguntas libres del dominio granja: texto en español -> marco (op, partes).

Reglas deterministas, en este orden (sección 15 de docs/diseno_granja.md):
  1. normalización (ctxopt.nlparse.normalize: minúsculas, sin acentos, abreviaturas de escritura);
  2. identificadores: lotes, estaciones de la encuesta y sectores, y grupos («los lotes con estaciones»). Una
     estación comparte nombre con algunos lotes: es estación solo si la palabra «estación» la precede o si el
     nombre no es de ningún lote. Los identificadores se quitan del texto antes de leer fechas;
  3. errores de dedo: cada palabra desconocida pasa a la única palabra del vocabulario de la granja a distancia 1
     (2 desde 8 letras), con la distancia de ctxopt.nlparse;
  4. horizonte de un pronóstico («en los 7 días siguientes», «a dos semanas»), que se quita antes de las fechas;
  5. fechas: un rango de meses («de febrero a abril de 2026»), «desde F hasta ayer» y, lo demás, con
     ctxopt.nlparse.find_window y find_dates sobre un calendario de la granja. Un mes sin año que cae dos veces
     en el periodo de datos (noviembre) es ambiguo y el analizador se abstiene;
  6. variable: patrones por prioridad sobre el texto, que consumen lo que reconocen («temperatura máxima» es la
     variable y no la estadística);
  7. familia y operación: verificación, salida de modelo, cociente, ranking, comparación entre lotes, cambio
     entre dos fechas o un valor;
  8. estadística: lo que el texto dice (promedio, máximo, total, conteo, fecha del máximo, más frecuente) y, si
     calla, lo que el esquema deja (un solo día es el valor; una variable que se suma, el total).
Si falta o es ambigua una pieza, devuelve None con la razón en `por_que`. No adivina.

Uso:
    A = Analizador.desde_motor(M)            # M = granja.seleccion.abrir()
    r = A.analizar("¿Cuánto llovió en marzo?", hoy=None)
    r.marco, r.clave, r.por_que
"""
import os
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from ctxopt.nlparse import (COMMON, MONTH_RE, MONTHS, NUMWORDS, VOCAB, WEEKDAYS, Calendar, _closest, find_dates,
                            find_window, normalize)

from . import grupo as G
from . import marco
from .catalogo import VAR, kinds
from .preguntas import CLIMA, Parte


LAMINA = r"\blamina\w*|\bmm\b|\bmilimetros\b|\bagua\b|\bcuanto se rego\b"


def es_conteo_de_riegos(var, t):
    """«Riegos» en plural o «número de riegos» es un conteo, no la lámina (sección 18)."""
    return var == "riego_mm" and re.search(r"\briegos\b|\bveces que se reg\w*", t) is not None and \
        re.search(LAMINA, t) is None


class Ambigua(Exception):
    """Fecha que el calendario no puede resolver (un mes sin año que cae dos veces)."""


def siembra(M):
    """Primera siembra del ciclo (AAAA-MM-DD): la fecha de las salidas de modelo que valen para toda la temporada
    (granja/modelos_externos.py las fecha así), o None."""
    for n in ("biomasa", "maiz", "terreno"):
        fs = sorted(r["fecha"] for (m, _), rs in M.ejecutor._por_modelo.items() if m == n for r in rs if r["fecha"])
        if fs:
            return fs[0]
    return None


class CalendarioGranja(Calendar):
    """El calendario de ctxopt.nlparse con el año de la granja: un mes sin año toma el único año en que cae
    dentro del periodo de datos. Si cae en dos años, la fecha es ambigua."""

    def __init__(self, day_str):
        super().__init__(day_str)
        self.anios = {}
        for d in self.days:
            self.anios.setdefault(d.month, set()).add(d.year)

    def year_for(self, month, year=None):
        if year is not None:
            return year + 2000 if year < 100 else year
        ys = self.anios.get(month, set())
        if len(ys) != 1:
            raise Ambigua(month)
        return next(iter(ys))


# ----------------------------------------------------------------------
# vocabulario
# ----------------------------------------------------------------------
DOMINIO = set("""
lote lotes sector sectores estacion estaciones escena escenas pasada pasadas radar satelite satelital sentinel
indice indices vegetacion normalizada mejorado ajustado borde rojo clorofila humedad estres hidrico retrodispersion
polarizacion lluvia lluvias llovio llover lluvioso lluviosos precipitacion evapotranspiracion referencia grados
crecimiento temperatura maxima minima maximo minimo radiacion solar riego riegos regado regada regaron lamina
bitacora altura planta plantas hojas collar cobertura dosel etapa fenologica suelo condicion plaga plagas enfermedad
enfermedades foliar encharcamiento encharcado acame clorosis senescencia encuesta campo captura capturas promedio
media total acumulado acumulada valor fecha cambio cambiado variacion modelo pronostico pronostico pronosticado
pronostico prediccion corte balance agua coeficiente cultivo ajustada periodo duracion confirma confirmo coincide
verificacion confirmado contradicho verificable diferencia cociente mayor menor frecuente granja semana mes dias
ndvi ndre ndmi savi cire evi gdd tmax tmin estimado estima llega alcanza espiga anotaron anoto registro registraron
cuanto cuantos cuanta cuantas cual cuales siguientes posteriores medio diaria diario frecuencia relacion entre
muestreo registro reporto reportaron imagen satelital predijo predominio predomino numero siguiente
mismo primero ultimo ultima pasado antepasado ayer anteayer hace hasta desde durante lunes martes miercoles jueves
viernes sabado domingo enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre
""".split())
CONOCIDAS = DOMINIO | COMMON | VOCAB | set(MONTHS) | set(WEEKDAYS) | set(NUMWORDS) | set("""
del los las una uno por con sin sobre segun tuvo hubo fue fueron cual que como donde cuando para entre desde hasta
dato datos dime dame quiero saber registro registrado registrada medido medida mostro dio da dan dice dicen
vio visto observo detecto detectado calcula calculo estimo estimacion esperado esperada responde estado
midio mide miden midieron medir medicion repitio repitieron llego llegaron alcanzo bajo subio siguieron siguen
invierno primavera verano otono siembra sembro sembraron semestre trimestre principios inicios comienzos mediados
finales fines caluroso calurosa calurosos calurosas aguacero aguaceros chubasco chubascos tormenta tormentas demanda
evaporativa atmosferica termicas termico energia global helada heladas fria frio
""".split())
PLACEHOLDER = ("xlotex", "xestx", "xsectorx", "xgrupox")


def conocida(w):
    """Palabra conocida, o plural de una conocida ("registros", "capturas")."""
    return w in CONOCIDAS or (w.endswith("s") and w[:-1] in CONOCIDAS) or (w.endswith("es") and w[:-2] in CONOCIDAS)


def expande(t):
    """Abreviaturas de escritura rápida en un texto normalizado: una palabra seguida de punto que es el principio
    de una sola palabra del vocabulario de la granja (o de varias que empiezan con la más corta) se escribe
    completa ("sect." -> "sector", "bal." -> "balance", "hidr." -> "hidrico"). Más "p/" (para) y "no. de"
    (número de)."""
    t = re.sub(r"\bp/ ?", "para ", t)
    t = re.sub(r"\banoche\b", "ayer", t)
    t = re.sub(r"\bahorita\b|\bahora mismo\b|\ben este momento\b|\bactualmente\b|\bal dia de hoy\b", "hoy", t)
    t = re.sub(r"(?<![a-z0-9])q(?![a-z0-9/])", "que", t)
    t = re.sub(r"(?<![a-z0-9])x(?= (?:el|la|los|las|lote|el modelo|modelo)\b)", "por", t)
    t = re.sub(r"\bno\.? de\b", "numero de", t)
    t = re.sub(r"\bnum\.? de\b", "numero de", t)

    def fix(m):
        w = m.group(1)
        if conocida(w):
            return m.group(0)
        cs = sorted((x for x in DOMINIO if x.startswith(w)), key=len)
        if cs and all(x.startswith(cs[0]) for x in cs):
            return cs[0] + " "
        if cs and len(w) >= 5:
            # varias formas de una palabra ("pronost." -> pronostico, pronosticado): su tallo común
            return os.path.commonprefix(cs) + " "
        return m.group(0)
    return re.sub(r"\s+", " ", re.sub(r"(?<![a-z0-9_])([a-z]{3,})\.", fix, t)).strip()


# palabras a las que se corrige: el vocabulario sin meses ni días de la semana. El protocolo no pone errores de dedo
# en las fechas, y corregir hacia un mes inventa una fecha ("cayó" -> "mayo")
DESTINOS = DOMINIO - set(MONTHS) - set(WEEKDAYS)


def _intercambio(w):
    """La única palabra del vocabulario de la misma longitud con las mismas letras y dos posiciones cambiadas
    (letras intercambiadas no contiguas: "mimino" -> "minimo"), o None."""
    cs = [x for x in DESTINOS if len(x) == len(w) and sorted(x) == sorted(w) and
          sum(a != b for a, b in zip(x, w)) == 2]
    return cs[0] if len(cs) == 1 else None


# ----------------------------------------------------------------------
# preguntas de varias partes (sección 18 de docs/diseno_granja.md)
# ----------------------------------------------------------------------
_EST = r"(maxim[oa]s?|max|minim[oa]s?|min|promedio|media)"
DOS_EST = re.compile(r"\b" + _EST + r"\.?\s*(?:y|e|/|,)\s*(?:el |la |los |las |su )?" + _EST + r"\b")
VALOR_FECHA = re.compile(r"\s*,?\s*\b(?:y|e) (?:en )?(?:que|cual) (?:dia|fecha)(?: fue| paso| ocurrio| se dio)?\b|"
                         r"\s*,?\s*\by cuando(?: fue| paso| ocurrio)?\b|\s*,?\s*\by (?:la|su) fecha\b|\s*,?\s*\by el dia\b")
_PER = r"(?:(?:%s)\.?(?:,? (?:de |del )?\d{4})?|la semana pasada|esta semana|(?:el )?mes pasado|este mes|" \
       r"(?:el |la )?(?:invierno|primavera|verano|otono)(?: pasad[oa]| de \d{4})?)" % MONTH_RE
DOS_PER = re.compile(r"\ben (%s) y en (%s)\b" % (_PER, _PER))
DOS_PER_COMPARA = re.compile(r"\b(?:en |de )?(%s) y (%s)(?=,? (?:para )?compar\w*|,? por separado|,? cada uno)" % (_PER, _PER))
CAMBIO_PER = re.compile(r"\b(?:de|del|desde|entre) (%s) (?:a|al|hasta|contra|frente a|vs\.?|y) (%s|esta|este)\b" %
                        (_PER, _PER))
COMPARA = r"\bcambi\w*|\bsubi\w*|\bbaj[oa]\b|\bcompar\w*|\bvari[oa]\b|\bvariaci\w*|\baument\w*|\bdisminu\w*|" \
          r"\bdiferencia\b|\bmas o menos\b|\bcrecio\b|\bcayo\b"
CONECTOR = re.compile(r"^\s*(?:,|y|e|o|u)\s*(?:cuant[oa]s? |que |el |la |los |las |del |de la |de )*\s*$")


def _mes_de(x, y):
    """«esta» después de «la semana pasada» es esta semana; «este» después de «el mes pasado», este mes."""
    if y in ("esta", "este"):
        return "esta semana" if "semana" in x else "este mes" if "mes" in x else y
    return y


def variantes(t, lotes=0):
    """Las partes que pide una pregunta: (modo, [textos]) con modo «varias» (una respuesta por parte) o «cambio»
    (el mismo dato en dos periodos, final menos inicial), o None si pide una sola cosa. t: texto normalizado.
    lotes: cuántos lotes distintos nombra (si compara dos lotes, un rango de meses es la ventana, no dos periodos)."""
    m = CAMBIO_PER.search(t)
    if m and lotes < 2 and re.search(COMPARA, t[:m.start()] + " " + t[m.end():]):
        a, b = m.group(1), _mes_de(m.group(1), m.group(2))
        return "cambio", [t[:m.start()] + "en " + a + t[m.end():], t[:m.start()] + "en " + b + t[m.end():]]
    m = DOS_PER.search(t) or DOS_PER_COMPARA.search(t)
    if m:
        a, b = m.group(1), m.group(2)
        cola = re.sub(r"^,? (?:para )?compar\w*|^,? por separado|^,? cada uno", "", t[m.end():])
        return "varias", [t[:m.start()] + "en " + a + cola, t[:m.start()] + "en " + b + cola]
    m = VALOR_FECHA.search(t)
    if m:
        base = t[:m.start()] + t[m.end():]
        return "varias", [base, "en que fecha " + base]
    m = DOS_EST.search(t)
    if m and m.group(1)[:3] != m.group(2)[:3]:
        return "varias", [t[:m.start()] + m.group(1) + t[m.end():], t[:m.start()] + m.group(2) + t[m.end():]]
    ms = sorted((m.start(), m.end(), n) for n, pat in (("ks", KS), ("etc", ETC), ("v6", V6), ("vt", VT))
                for m in re.finditer(pat, t))
    if len({n for _, _, n in ms}) == len(ms) >= 2 and all(CONECTOR.match(t[ms[k][1]:ms[k + 1][0]])
                                                         for k in range(len(ms) - 1)):
        return "varias", [t[:ms[0][0]] + t[a:b] + t[ms[-1][1]:] for a, b, _ in ms]
    sp = Analizador.spans(t)
    vs = list(dict.fromkeys(v for _, _, v in sp))
    if len(vs) >= 2 and len(sp) == len(vs) and not re.search(RATIO, t) and not re.search(VERIF, t) and all(
            CONECTOR.match(t[sp[k][1]:sp[k + 1][0]]) for k in range(len(sp) - 1)):
        out = []
        for k, (a, b, v) in enumerate(sp):
            resto = t[:sp[0][0]] + t[a:b] + t[sp[-1][1]:]
            out.append(resto)
        return "varias", out
    return None


# palabras comunes del vocabulario: en un empate pierden contra una palabra del oficio («mínmo» es «mínimo», no
# «mismo»: el error de la ciega de la sección 15 y de una paráfrasis del retenido de la sección 16)
COMUNES = set("""mismo hace hasta desde durante entre cual cuales cuanto cuantos cuanta cuantas primero ultimo ultima
pasado antepasado ayer anteayer siguiente siguientes posteriores medio""".split())


def cercana(w, maxd, same_len=False, destinos=None):
    """Como ctxopt.nlparse._closest, con una regla más para el empate: si entre las más cercanas hay una sola que no
    es una palabra común, gana esa."""
    from ctxopt.nlparse import osa
    destinos = DESTINOS if destinos is None else destinos
    ties = sorted((osa(w, x), x) for x in destinos if abs(len(x) - len(w)) <= maxd)
    ties = [(d_, x) for d_, x in ties if d_ <= maxd]
    if not ties:
        return None
    mejores = [x for d_, x in ties if d_ == ties[0][0]]
    if len(mejores) == 1:
        return mejores[0]
    oficio = [x for x in mejores if x not in COMUNES]
    if len(oficio) == 1:
        return oficio[0]
    if same_len:
        eq = [x for x in mejores if len(x) == len(w)]
        if len(eq) == 1:
            return eq[0]
    return None


def corrige(t):
    """Errores de dedo en un texto ya normalizado (ver el encabezado)."""
    def fix(m):
        w = m.group(0)
        if len(w) < 4 or conocida(w) or w in PLACEHOLDER:
            return w
        c = cercana(w, 1 if len(w) < 8 else 2, same_len=len(w) >= 5)
        if c is None and len(w) >= 5:
            c = _intercambio(w)
        return c or w
    return re.sub(r"(?<![a-z0-9_])[a-z]+(?![a-z0-9_])", fix, t)


# ----------------------------------------------------------------------
# variables: patrones por prioridad (cada coincidencia consume su texto)
# ----------------------------------------------------------------------
VARIABLES = [
    ("cire", r"\bcire\b|\bci ?re\b|\bci red ?edge\b|clorofila(?: de borde rojo)?|indice de clorofila"),
    ("ndre", r"\bndre\b|borde rojo|red ?edge"),
    ("ndmi", r"\bndmi\b|indice (?:de )?humedad(?: de la vegetacion| del follaje| de la planta)?|"
             r"humedad (?:de la vegetacion|del follaje|de las hojas)"),
    ("evi", r"\bevi\b|(?:indice de )?vegetacion mejorad[oa]|indice mejorado"),
    ("savi", r"\bsavi\b|ajustado al suelo|ajustado por (?:el )?suelo"),
    ("msi", r"\bmsi\b|indice de estres(?: hidrico)?(?: msi)?|estres hidrico (?:del )?msi"),
    ("ndvi", r"\bndvi\b|indice de vegetacion(?: de diferencia)?(?: normalizad[oa])?"),
    ("vv_db", r"\bvv\b|polarizacion (?:vertical[- ]vertical|vv)|co-?polariza\w*"),
    ("vh_db", r"\bvh\b|polarizacion (?:vertical[- ]horizontal|vh|cruzada)|cruzada"),
    ("et0", r"\bet ?[o0]\b|evapotranspiracion(?: de referencia| potencial| del pasto)?|evaporacion|"
            r"demanda (?:evaporativa|atmosferica|de evaporacion)"),
    ("gdd", r"grados[- ]?dias?(?: de crecimiento)?|\bgdd\b|unidades (?:de )?calor|\buc\b|\bgdc\b|grados acumulados|"
            r"calor acumulado|unidades termicas|tiempo termico"),
    ("tmax", r"temperatura(?:s)? (?:maxima|max\b\.?)(?:s)?(?: diaria(?:s)?| del dia)?|\btemp\.? max\w*|\bt ?max\b|"
             r"\bmaxima(?:s)? diaria(?:s)?|\btemperatura(?:s)?(?= (?:mas alt|mas elevad|mas calid|pico|tope))|"
             r"\bcaluros[oa]s?\b|\b(?:(?:la|las) maximas?|maximas)\b(?! (?:de(?:l)? )?(?:la |el |los |las )?(?:ndvi|ndre|ndmi|evi|savi|cire|msi|vv|vh|lluvia|precipitacion|et|evapo\w*|grados|gdd|radiacion|riego|lamina|altura|cobertura|hojas|temperatura|xlotex|xestx))"),
    ("tmin", r"temperatura(?:s)? (?:minima|min\b\.?)(?:s)?(?: diaria(?:s)?| del dia)?|\btemp\.? min\w*|\bt ?min\b|"
             r"\bminima(?:s)? diaria(?:s)?|\btemperatura(?:s)?(?= (?:mas baj|mas fri))|"
             r"\b(?:(?:la|las) minimas?|minimas)\b(?! (?:de(?:l)? )?(?:la |el |los |las )?(?:ndvi|ndre|ndmi|evi|savi|cire|msi|vv|vh|lluvia|precipitacion|et|evapo\w*|grados|gdd|radiacion|riego|lamina|altura|cobertura|hojas|temperatura|xlotex|xestx))"),
    ("radiacion", r"radiacion(?: solar| global)?(?: diaria)?|\brad\.?(?: solar)?\b|irradiacion|insolacion|\bmj/m2\b|"
                  r"energia solar"),
    ("lluvia", r"lluvi\w*|precipitaci\w*|llovi\w*|llover|\bllueve\b|\bpp\b|\bagua (?:que )?(?:cayo|ha caido|cae|caida)\b|"
               r"\baguaceros?\b|\bchubascos?\b|\btormentas?\b"),
    ("riego_mm", r"lamina(?: de riego| regada| aplicada)?|riego(?:s)?|regad[oa]s?|regaron|\bse rego\b|\brego\b|"
                 r"\bregar\b|agua aplicada"),
    ("cobertura", r"cobertura(?: del dosel| de dosel| vegetal| del cultivo)?|\bdosel\b|canopeo|\bfgcc\b"),
    ("altura_cm", r"altura(?: de (?:la )?planta(?:s)?| de las plantas)?|(?:que tan )?alt[oa]s? (?:estaba|estaban|"
                  r"median|media) (?:la |las )?plantas?"),
    ("n_hojas", r"(?:numero (?:de )?|cantidad de |n\.? de )?hojas(?: con collar(?: visible)?| liguladas)?"),
    ("etapa", r"etapa(?: fenologica)?|fenologi\w*|estadio(?: fenologico)?"),
    ("estres", r"estres hidrico visible|estres visible|estres hidrico"),
    ("suelo", r"condicion (?:de humedad )?del suelo|estado del suelo|humedad del suelo|\bsuelo\b"),
    ("plaga", r"plagas?|insectos?|gusanos?"),
    ("enfermedad", r"enfermedad(?:es)?(?: foliar(?:es)?)?|hongos?|roya"),
    ("encharcamiento", r"encharca\w*|charcos?|anegad\w*|inundad\w*"),
    ("acame", r"acame|acamad\w*|plantas (?:caidas|tumbadas|volcadas)"),
    ("clorosis", r"clorosis|cloroti\w*|amarillamiento"),
    ("senescencia", r"senescen\w*"),
]
RADAR = r"retrodispersion|\bradar\b|sentinel-?1|backscatter|\bsar\b"

# salidas de modelos: (nombre, patrón). Los nombres de código escritos tal cual valen siempre.
MODELO_CUE = r"\bmodelo\b|pronostic\w*|predic\w*|proyecci\w*|estim\w*|\bbalance\b"
PRONOSTICO = r"pronostic\w*|predic\w*|predij\w*|proyecci\w*|proyect\w*|\bpreve\w*|se espera|esperad[oa]"
CORTE = r"\bcort(?:e|es|ar|aron|o|ado|ada|aran)\b|\bse corto\b|\bcosecha\b|\bensilad\w*"
CORTE_VISTO = r"satelit\w*|\bvio\b|\bvisto\b|observ\w*|detect\w*|\bradar\b|\bvista\b|modelo de corte"
CORTE_GDD = r"grados[- ]?dias?|\bestim\w*|predic\w*|predij\w*|calcul\w*|\bgdd\b|unidades (?:de )?calor|" \
            r"\bpara (?:cuando|que fecha|que dia)\b|\btoca\w*|\bprogramad\w*|\bprevist\w*|\bse espera\b"
V6 = r"\bv ?6\b|sexta hoja|seis hojas"
VT = r"\bv ?t\b|espig\w*|panoja|floracion masculina|\bespiga\b"
KS = r"\bks\b|coeficiente (?:de )?estres(?: hidrico)?"
ETC = r"\betc\b|evapotranspiracion (?:del|de el) cultivo|evapotranspiracion (?:real|ajustada)|etc ajustada"
ESTRES_MODELO = r"(?:periodo|racha|ventana|episodio|tramo|lapso)s? (?:de )?estres|estres hidrico que (?:marca )?el balance|" \
                r"cuantos dias (?:duro|dura|se extendio)|duracion del (?:periodo|estres)"

# salidas de modelos con eventos: riegos que detecta el radar y alertas del NDVI
RIEGO_RADAR = r"(?=.*(?:\briego\w*|\bregad\w*|\bregaron\b|\bse rego\b))(?=.*(?:\bradar\b|sentinel-?1|\bsatelit\w*|" \
              r"\bdetect\w*|\bsar\b))"
ALERTA = r"\balertas?\b|\balertad\w*"
# toda la granja: un valor por lote, las estaciones, la última encuesta y los lotes con alerta
TABLA = r"(?<!promedio )(?<!media )\bpor lote\b|\buna tabla\b|\b(?:de|en|para|a) cada (?:uno de los )?lotes?\b|\blote (?:por|a) lote\b|\bcada lote\b|" \
        r"\bdesglos\w*|\bun valor por\b|\bpor cada lote\b|\blote x lote\b"
ESTACIONES = r"\bestaciones\b|\balguna estacion\b|\bpuntos? de muestreo\b|\bcuantas estaciones\b|" \
             r"\bninguna estacion\b|\bcada estacion\b"
CUANTOS_LOTES = r"\b(?:en )?cuant[oa]s (?:de los )?lotes\b|\bnumero de lotes\b|\bcantidad de lotes\b"
LISTA_LOTES = r"\b(?:en |de )?(?:que|cuales) lotes\b|\bcuales (?:fueron|son) los lotes\b|\blista de (?:los )?lotes\b"
ULTIMA_ENCUESTA = r"\bla ultima vez que (?:se fue|fueron|fuimos|se visito|visitaron|se muestreo|muestrearon) (?:al )?" \
                  r"(?:campo|las estaciones)\b|" \
                  r"\b(?:ultim[oa]|mas recientes?|reciente) (?:encuesta|muestreo|visita|captura|recorrido|levantamiento|" \
                  r"monitoreo|registro)s?\b|\b(?:encuesta|muestreo|visita|captura|recorrido|levantamiento|monitoreo)s? " \
                  r"(?:mas recientes?|reciente)\b"
CON_ALERTA = r"\b(?:con|tienen|tenian|tuvieron|en|que tienen|que tenian) alertas?\b|\balertad\w*|\blotes? (?:con|en) " \
             r"alerta\b"
AGG_MEDIA = r"\bpromedio (?:por|entre|de (?:todos )?los|de la granja|en la granja|del campo)\b|\ben promedio\b|" \
            r"\bpromediad[oa]s?\b|\bmedia de (?:todos )?los lotes\b"

VERIF = r"\bconfirm\w*|\bcoincid\w*|\bcorrobor\w*|\bverific\w*|\bcuadra\b|\bconcuerd\w*|\brespald\w*|\bvalid[ao]\b|" \
        r"\bcontradic\w*|\bavala\b|\bcomprueba\b|estado de verificacion"
ENCUESTA = r"\bencuesta\b|\bcaptura\w*|\banot\w*|\bvisita\w*|\bmuestreo\b|\bregistr\w* (?:en|de) campo|" \
           r"\ben (?:el )?campo\b|\bde campo\b|\bformulario\b"

# estadísticas
MEDIA = r"\bpromedi\w*|\bmedi[ao]s?\b|\bprom\b|en promedio"
MAX = r"\bmaxim[oa]s?\b|\bmax\b|\bmas alt[oa]s?\b|\bpico\b|\btope\b|\bmas grande\b|\bmayor\b|\bmas elevad[oa]\b|" \
      r"\bque tan alt[oa]\b|\bhasta donde (?:subio|llego)\b"
MIN = r"\bminim[oa]s?\b|\bmin\b|\bmas baj[oa]s?\b|\bmas fri[oa]s?\b|\bmenor\b|\bmas chic[oa]\b|\bmas pequen[oa]\b|\bque tan baj[oa]\b|" \
      r"\bhasta donde bajo\b"
SUMA = r"\btotal(?:es)?\b|\bacumulad[oa]s?\b|\bsuma\b|\bsumad[oa]\b|\bse acumul\w*|\ben conjunto\b"
_CONTABLE = r"(?:dias|veces|riegos?|capturas?|registros?|observaciones|muestras|visitas|anotaciones|eventos|aplicaciones)"
CUENTA = r"\bcuant[oa]s (?:\w+ )?" + _CONTABLE + r"\b|\ben cuant[oa]s\b|\b(?:numero|cantidad|total) de " + _CONTABLE + \
         r"\b|\bdias (?:con|de) lluvia\b|\bdias lluviosos\b|\bcuantas veces\b|\bcuantos dias (?:llovio|hubo lluvia)\b"
_VERBO_MODA = r"(?:repiti\w*|anot\w*|vio|vieron|registr\w*|report\w*|aparec\w*|observ\w*)"
MODA = r"\bmas frecuente\b|\bmas comun\b|\bpredomin\w*|\bprevalec\w*|\bmas (?:se )?" + _VERBO_MODA + r"|\b(?:se )?" + \
       _VERBO_MODA + r" mas\b|\bmayoria\b|\bmoda\b|\bmas repetid[oa]\b|\bmas veces\b|\bmas anotad[oa]\b|\bmas vist[oa]\b|" \
       r"\bmas reportad[oa]\b|\bdomin(?:o|aba|ante)\b"
FECHA = r"\ben que (?:fecha|dia|escena|pasada)\b|\bque (?:fecha|dia)\b|\bcuando\b|\bcual (?:fue )?(?:la fecha|el dia)\b|" \
        r"\bfecha (?:del|de su|de la|de el|en que|en la que)\b|\bdia (?:del|de su|en que|con)\b|\bdia mas\b"
# operaciones
RANK = r"\b(?:que|cual|en que|en cual) (?:de (?:todos |todas )?(?:los|esos|estos|las|esas|estas) )?(?:lotes?|parcelas?)\b|" \
       r"\bcual(?:es)? de (?:todos |todas )?(?:los|esos|estos|ellos|las|esas|estas|ellas)\b|" \
       r"\bque (?:lote|parcela)\b|\bcual (?:lote|parcela)\b|\bquien\b|" \
       r"\b(?:el lote|la parcela) (?:con|de|que tiene|que tuvo|que trae) (?:el |la |los |las )?(?:\w+ ){0,3}?" \
       r"(?:mayor|menor|mas|menos)\b|" \
       r"\bcual(?:es)? (?:tuvo|tuvieron|tiene|tienen|presento|registro|mostro|muestra|trae|lleva|anda|esta|" \
       r"alcanzo|marco|obtuvo|fue el que|fue el lote)\b|\b(?:cual|que) (?:es|fue|era|sera|va a ser) el lote\b|\bel lote mas\b|\ba que lote\b"
# sentido de un ranking (palabras de orden) y estadísticas que se pueden nombrar en un ranking
SUBE = r"\bmayor(?:es)?\b|\bmas alt[oa]s?\b|\bmas elevad[oa]s?\b|\bmas grande\b|\bmas\b(?! (?:baj|chic|pequen|sec))|" \
       r"\bsuperior\b|\bganador\b|\bpunter[oa]\b"
BAJA = r"\bmenor(?:es)?\b|\bmas baj[oa]s?\b|\bmenos\b|\bmas chic[oa]\b|\bmas pequen[oa]\b|\binferior\b|\bmas sec[oa]s?\b"
EST_MAX = r"\bmaxim[oa]s?\b|\bmax\b|\bpico\b|\btope\b"
EST_MIN = r"\bminim[oa]s?\b|\bmin\b"
DIFF = r"\bdiferencia\b|\bmenos\b|\bresta\b|\bcuanto mas\b|\bcuanto menos\b|\bcomparad[oa]\b|\bcontra\b|\bvs\.?\b|" \
       r"\bfrente a\b|\bsupero\b|\bsupera\b|\brestando\b"
CAMBIO = r"\bcambi\w*|\bvariaci\w*|\bvari[oó]\b|\bsubio\b|\bbajo\b|\baument\w*|\bdisminu\w*|\bcayo\b|\bpaso de\b|" \
         r"\bevoluci\w*|\bdiferencia\b|\bdelta\b|\bmovio\b|\bdiferencia\b"
RATIO = r"\bcociente\b|\bdividid[oa]\b|\brazon\b|\brelacion\b|\bproporcion\b|\bfraccion\b|\bpor cada\b|" \
        r"\blluvi\w*\b.{0,40}?(?:\bentre\b|\bsobre\b|/).{0,12}?(?:\bet ?[o0]\b|evapotranspiracion)"
GRUPO = r"(?:los )?(?:cuatro |4 )?lotes (?:centrales|con estacion(?:es)?(?: de muestreo)?|que tienen estacion(?:es)?|" \
        r"de la encuesta|con encuesta|muestreados)"


# horizonte de un pronóstico
def _n(s):
    return NUMWORDS.get(s) or {"veintiun": 21, "veintiuno": 21, "treinta": 30}.get(s) or int(s)


_NUM = r"(\d+|" + "|".join(list(NUMWORDS) + ["veintiun", "veintiuno", "treinta"]) + r")"
HORIZONTE = [
    (r"(?:en |durante |para |de )?(?:los |las )?" + _NUM + r" (?:dias|d\b\.?) ?(?:siguientes?|posteriores?|despues|tras|"
     r"luego|que siguen|que siguieron|que (?:le )?siguen|que vienen|que vinieron|"
     r"por venir|adelante|hacia adelante|a futuro|subsecuentes)", 1),
    (r"(?:a|en|dentro de|para|con horizonte de|horizonte(?: de)?) " + _NUM + r" (?:dias|d\b\.?)", 1),
    (r"(?:la |una )?(?:siguiente|proxima) semana|(?:los )?proxim[oa]s (?:siete|7) dias|la semana siguiente", 0),
    (r"(?:a|en|dentro de|para|horizonte(?: de)?) " + _NUM + r" semanas?", 7),
    (r"(?:a|en|dentro de|para) un mes", 30),
]


def horizonte(t):
    """(h, texto sin la expresión del horizonte). h en días o None."""
    for pat, mult in HORIZONTE:
        m = re.search(pat, t)
        if m:
            h = 7 if mult == 0 else 30 if mult == 30 else _n(m.group(1)) * mult
            return h, t[:m.start()] + " " + t[m.end():]
    return None, t


# ----------------------------------------------------------------------
# fechas
# ----------------------------------------------------------------------
_MES = r"(" + MONTH_RE + r")\.?"
_ANIO = r"(?:,? (?:de |del )?(\d{4}))?"
RANGO_MESES = re.compile(r"\b(?:de|desde|entre|durante|en|los meses de)? ?(?:el mes de |los meses de )?" + _MES + _ANIO +
                         r" (?:a|al|y|hasta|hasta el mes de|-|–) (?:el mes de )?" + _MES + _ANIO + r"\b")
RANGO_NUM = re.compile(r"\b(\d{1,2})/(\d{4}) (?:a|al|y|hasta|-) (\d{1,2})/(\d{4})\b")
PUNTO_REL = re.compile(r"\b(?:anteayer|antier|antes de ayer)\b|\bayer\b|\bhoy\b|\bhace " + _NUM + r" dias?\b|"
                       r"\b(?:el )?(" + "|".join(WEEKDAYS) + r") (?:pasado|anterior)\b")


def _limites_mes(y, m):
    a = date(y, m, 1)
    return a, date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)


FIN_RELATIVO = re.compile(r"\b(?:desde|de|del|entre)\s+(?:el\s+|la\s+)?(.{3,40}?)\s+(?:hasta|al|a|y)\s+(?:el\s+|la\s+)?"
                          r"(?:fin(?:al)? del? |cierre del? )?(mes (?:pasado|anterior|antepasado)|ayer|hoy|anteayer|"
                          r"dia de (?:hoy|ayer))\b")


def _mes_relativo(s, td):
    """Mes del calendario de "el mes pasado", "el mes antepasado" o "hace N meses" respecto a hoy: (año, mes)."""
    m = re.search(r"\bmes (pasado|anterior|antepasado)\b|\bhace " + _NUM + r" mes(?:es)?\b", s)
    if not m:
        return None
    k = 2 if m.group(1) == "antepasado" else 1 if m.group(1) else _n(m.group(2))
    y, mo = td.year, td.month - k
    while mo < 1:
        y, mo = y - 1, mo + 12
    return y, mo


def _inicio(s, cal, td=None):
    """Primer día de una expresión de inicio: una fecha, el primer día de un mes (con o sin año) o de un mes
    relativo ("el mes antepasado")."""
    if td is not None:
        mr = _mes_relativo(s, td)
        if mr:
            return date(mr[0], mr[1], 1)
    ds = find_dates(s, cal)
    if ds:
        return ds[0][2]
    m = re.search(r"\b(" + MONTH_RE + r")\.?(?:,? (?:de |del )?(\d{4}))?\b", s)
    if m:
        mo = MONTHS[m.group(1)]
        return date(cal.year_for(mo, int(m.group(2)) if m.group(2) else None), mo, 1)
    return None


# periodos del clima con redacción libre (sección 17 de docs/diseno_granja.md)
ESTACION_MESES = {"invierno": (12, 2), "primavera": (3, 5), "verano": (6, 8), "otono": (9, 11)}
PARTE_MES = re.compile(r"\b(principios|inicios|comienzos|inicio|comienzo|mediados|finales|fines|fin) de(?:l)? (?:mes de )?(" +
                       MONTH_RE + r")\.?(?:,? (?:de |del )?(\d{4}))?\b")
PARTE_ESTE_MES = re.compile(r"\b(principios|inicios|comienzos|mediados|finales|fines|fin) de(?:l| este)? mes\b")
ESTACION = re.compile(r"\b(?:(este|esta|en este|en esta)\s+)?(invierno|primavera|verano|otono)\b(?:\s+(pasad[oa]|anterior))?"
                      r"(?:\s+(?:de\s+|del\s+)?(\d{4})(?:\s*(?:-|/|a|y)\s*(\d{2,4}))?)?")
ANIO_VA = r"\ben lo que va del? ano\b|\beste ano\b|\bel ano en curso\b|\bel presente ano\b|\bdesde (?:el )?(?:inicio|principio|comienzo) " \
          r"del ano\b|\bdesde (?:el )?(?:1|primero) de enero\b(?! (?:de |del )?\d)|\b(?:del|en el) ano\b(?! (?:pasado|anterior))(?!\s*\d)"
ANIO_PASADO = r"\bel ano (?:pasado|anterior)\b"
ANIO_N = re.compile(r"\b(?:en|durante|todo|en todo|el ano|del ano|en el ano)\s+(\d{4})\b(?!\s*[-/]\s*\d)")
SIEMBRA = r"\bdesde (?:la siembra|que se sembr\w*|que sembr\w*|el dia de la siembra)\b|\bdespues de (?:la )?siembra\b|" \
          r"\bdesde (?:que (?:empezo|inicio|arranco|comenzo) el|el (?:inicio|comienzo|arranque|principio) del) ciclo\b"
DESDE_MES = re.compile(r"\bdesde (?:el )?(?:inicio de |principio de |comienzo de )?(?:el mes de )?(" + MONTH_RE +
                       r")\.?(?:,? (?:de |del )?(\d{4}))?\b(?! ?(?:a|al|hasta|y) )")
ULTIMOS_MESES = re.compile(r"\bultimos (\d+|" + "|".join(NUMWORDS) + r") meses\b|\bultimo (trimestre|semestre)\b")
PARTE_ANIO = re.compile(r"\b(primer|primero|segundo|tercer|tercero|cuarto) (semestre|trimestre)(?: de(?:l)? (?:ano )?(\d{4}))?\b")
ORDINAL = {"primer": 1, "primero": 1, "segundo": 2, "tercer": 3, "tercero": 3, "cuarto": 4}


def _meses_atras(td, n):
    y, m = td.year, td.month - n
    while m < 1:
        y, m = y - 1, m + 12
    ult = _limites_mes(y, m)[1].day
    return date(y, m, min(td.day, ult)) + timedelta(days=1)


def _estacion(m, cal, td):
    """Ventana de una estación del año (meteorológica: invierno dic-feb, primavera mar-may, verano jun-ago, otoño
    sep-nov). «Este invierno» es el último que ya empezó (hasta hoy). «El invierno pasado» es el anterior al que está
    en curso, o el último si hoy no cae en invierno. Con año, el invierno de 2026 es el de diciembre de 2025 a
    febrero de 2026. Sin nada, la única vez que la estación cae en el periodo de datos."""
    este, nombre, pasado, y1, y2 = m.groups()
    a_m, b_m = ESTACION_MESES[nombre]
    ys = range(cal.days[0].year - 1, cal.days[-1].year + 2)
    occ = []
    for y in ys:
        a = date(y - 1 if a_m > b_m else y, a_m, 1)
        occ.append((a, _limites_mes(y, b_m)[1], y))
    if y1:
        y = int(y1)
        if y2 and a_m > b_m:
            y = int(y2) + (2000 if int(y2) < 100 else 0)
        hit = [o for o in occ if o[2] == y]
        return hit[0][:2] if hit else None
    if este or pasado:
        if td is None:
            return None
        empezadas = [o for o in occ if o[0] <= td]
        if not empezadas:
            return None
        ult = empezadas[-1]
        if este and not pasado:
            return ult[0], min(ult[1], td)
        if ult[1] >= td:                               # la estación está en curso: «pasado» es la anterior
            return empezadas[-2][:2] if len(empezadas) > 1 else None
        return ult[:2]
    dentro = [o for o in occ if o[1] >= cal.days[0] and o[0] <= cal.days[-1]]
    if len(dentro) != 1:
        raise Ambigua(nombre)
    return dentro[0][:2]


def periodo(t, cal, td):
    """Periodos que ctxopt.nlparse no entiende o lee de más: estación del año, año, desde la siembra, últimos N meses
    y semestres o trimestres. (a, b) como fechas, o None."""
    m = ESTACION.search(t)
    if m:
        return _estacion(m, cal, td)
    if re.search(ANIO_VA, t):
        return (date(td.year, 1, 1), td) if td else None
    if re.search(ANIO_PASADO, t):
        return (date(td.year - 1, 1, 1), date(td.year - 1, 12, 31)) if td else None
    m = ANIO_N.search(t)
    if m:
        y = int(m.group(1))
        return date(y, 1, 1), date(y, 12, 31)
    if re.search(SIEMBRA, t) and getattr(cal, "siembra", None):
        return cal.siembra, td or cal.days[-1]
    m = DESDE_MES.search(t)
    if m:
        mo = MONTHS[m.group(1)]
        return date(cal.year_for(mo, int(m.group(2)) if m.group(2) else None), mo, 1), td or cal.days[-1]
    m = ULTIMOS_MESES.search(t)
    if m and td:
        n = _n(m.group(1)) if m.group(1) else {"trimestre": 3, "semestre": 6}[m.group(2)]
        return _meses_atras(td, n), td
    m = PARTE_ANIO.search(t)
    if m:
        k, cual, y = ORDINAL[m.group(1)], m.group(2), m.group(3)
        largo = 6 if cual == "semestre" else 3
        if k * largo > 12:
            return None
        ma, mb = (k - 1) * largo + 1, k * largo
        ya = int(y) if y else cal.year_for(ma)
        return date(ya, ma, 1), _limites_mes(ya, mb)[1]
    return None


def parte_de_mes(t, cal, td):
    """«A principios de junio» del 1 al 10, «a mediados» del 11 al 20 y «a finales» del 21 al último día."""
    m = PARTE_MES.search(t)
    if m:
        mo = MONTHS[m.group(2)]
        y = cal.year_for(mo, int(m.group(3)) if m.group(3) else None)
        cual = m.group(1)
    else:
        m = PARTE_ESTE_MES.search(t)
        if not m or td is None:
            return None
        y, mo, cual = td.year, td.month, m.group(1)
    ult = _limites_mes(y, mo)[1]
    if cual in ("principios", "inicios", "comienzos", "inicio", "comienzo"):
        return date(y, mo, 1), date(y, mo, 10)
    if cual == "mediados":
        return date(y, mo, 11), date(y, mo, 20)
    return date(y, mo, 21), ult


def ventana(t, cal, hoy=None):
    """(d0, d1) en índices del calendario, o None. Lanza Ambigua si un mes sin año cae dos veces."""
    td = date.fromisoformat(hoy) if hoy else None
    pm = parte_de_mes(t, cal, td)
    if pm is not None:
        return cal.clip(*pm)
    if td is not None:
        # una punta explícita y la otra relativa: "desde noviembre de 2025 hasta el mes pasado", "del 3 de mayo a ayer"
        m = FIN_RELATIVO.search(t)
        if m:
            a = _inicio(m.group(1), cal, td)
            fin = m.group(2)
            if "mes" in fin:
                b = _limites_mes(*_mes_relativo(fin, td))[1]
            else:
                b = td - timedelta(days={"ayer": 1, "anteayer": 2}.get(fin.split()[-1], 0))
            if a is not None and a <= b:
                return cal.clip(a, b)
    m = RANGO_NUM.search(t)
    if m:
        a, b = _limites_mes(int(m.group(2)), int(m.group(1)))[0], _limites_mes(int(m.group(4)), int(m.group(3)))[1]
        return cal.clip(a, b)
    m = RANGO_MESES.search(t)
    if m and not re.match(r"\s*\d", t[m.end():]) and not re.search(r"\d{1,2} (?:de )?$", t[:m.start()]):
        ma, ya, mb, yb = MONTHS[m.group(1)], m.group(2), MONTHS[m.group(3)], m.group(4)
        yb = int(yb) if yb else None
        ya = int(ya) if ya else (yb if yb and ma <= mb else (yb - 1 if yb else None))
        a = date(cal.year_for(ma, ya), ma, 1)
        b = _limites_mes(cal.year_for(mb, yb), mb)[1]
        if a <= b:
            return cal.clip(a, b)
    # un periodo con nombre (estación, año, desde la siembra...) gana a las reglas genéricas del calendario de
    # ctxopt: «en total» da todo el registro y «hasta hoy» empieza en el primer día
    pr = periodo(t, cal, td)
    if pr is not None:
        return cal.clip(*pr)
    return find_window(t, cal, hoy)


def puntos(t, cal, hoy=None):
    """Días sueltos en orden de aparición: fechas explícitas y relativas de un día (ayer, hace N días...)."""
    out = [(s, d) for s, _, d, _ in find_dates(t, cal)]
    td = date.fromisoformat(hoy) if hoy else None
    if td is not None:
        for m in PUNTO_REL.finditer(t):
            w = m.group(0)
            if re.match(r"anteayer|antier|antes de ayer", w):
                d = td - timedelta(days=2)
            elif w == "ayer":
                d = td - timedelta(days=1)
            elif w == "hoy":
                d = td
            elif w.startswith("hace"):
                d = td - timedelta(days=_n(m.group(1)))
            else:
                d = td - timedelta(days=(td.weekday() - WEEKDAYS[m.group(2)]) % 7 or 7)
            out.append((m.start(), d))
    out.sort()
    idx = []
    for _, d in out:
        c = cal.clip(d, d)
        if c is not None and c[0] not in idx:
            idx.append(c[0])
    return idx


# ----------------------------------------------------------------------
@dataclass
class Resultado:
    marco: tuple = None              # (op, partes) o None
    clave: str = None
    por_que: str = None              # razón de la abstención
    evidencia: dict = field(default_factory=dict)


def _patron_id(nombre):
    """Patrón de un identificador ("e5" -> "e-?5"; "a1-b1" -> "a-?1 [-/ ]? b-?1")."""
    def pieza(x):
        return re.sub(r"(?<=[a-z])(?=\d)", "-?", re.escape(x))
    return r"\s*[-/ ]?\s*".join(pieza(x) for x in nombre.lower().split("-"))


def _id(x):
    return re.sub(r"[-\s]", "", x)


class Analizador:
    def __init__(self, day_str, lotes, sector, estaciones, centrales, modelos=(), fichas=None, capturas=None,
                 con_dato=None, siembra=None):
        """
        day_str     fechas del calendario (texto)
        lotes       nombres de lote
        sector      {lote: sector}
        estaciones  {estación: lote}
        centrales   lotes con estaciones de encuesta
        modelos     nombres de los modelos exportados
        capturas    índices de día con capturas de la encuesta («la última encuesta»)
        con_dato    {variable o "modelo:<nombre>": lotes que la tienen} (el ranking de toda la granja compara esos)
        """
        self.capturas = sorted(capturas or [])
        self.con_dato = dict(con_dato or {})
        self._siembra = siembra
        self.S, self.cal = list(day_str), CalendarioGranja(day_str)
        self.cal.siembra = date.fromisoformat(siembra) if siembra else None       # primera siembra del ciclo
        self.lotes = list(lotes)
        self.sector = dict(sector)
        self.sectores = sorted(set(self.sector.values()))
        self.estaciones = dict(estaciones)
        self.centrales = sorted(centrales)
        self.modelos = sorted(modelos)
        self.fichas = fichas or {}
        low = {x.lower(): x for x in self.lotes}
        # un nombre admite guion o espacio entre letra y número ("E-5") y, si tiene dos piezas, espacio, barra o
        # nada en medio ("A1-B1", "A1 B1", "A1/B1")
        self._lote_re = [(re.compile(r"(?<![a-z0-9])%s(?![a-z0-9])" % _patron_id(k)), low[k])
                         for k in sorted(low, key=len, reverse=True)]
        self._est = {e.lower(): e for e in self.estaciones}
        self._sec = {s.lower(): s for s in self.sectores}
        self._est_re = "|".join(_patron_id(x) for x in sorted(self._est, key=len, reverse=True)) or "(?!x)x"
        self._sec_re = "|".join(_patron_id(x) for x in sorted(self._sec, key=len, reverse=True)) or "(?!x)x"

    @classmethod
    def desde_motor(cls, M):
        from .preguntas import Referencia
        R = Referencia(M.crudos)
        est = {e: l for l, e in zip(R.vis.lote, R.vis.estacion)}
        cent = sorted(set(R.vis.lote) & set(R.lotes))
        nombres = sorted({m for m in M.ejecutor.modelos.modelo.unique()} if hasattr(M.ejecutor.modelos, "modelo")
                         else M.catalogo_modelos)
        caps = sorted({R.idx[f] for f in set(R.vis.fecha) if f in R.idx})
        con = {v: M.ejecutor.grupos.con_dato(v) for v in VAR if VAR[v].grupo != "clima"}
        con.update({"modelo:" + n: M.ejecutor.grupos.con_dato("modelo:" + n) for n in nombres})
        return cls(R.fecha, R.lotes, R.sector, est, cent, nombres, M.catalogo_modelos, caps, con, siembra(M))

    def lotes_de(self, var):
        """Lotes que tienen la variable o el modelo. Sin el dato, todos (encuesta: los centrales)."""
        if var in self.con_dato:
            return list(self.con_dato[var])
        if var in VAR and VAR[var].grupo == "encuesta":
            return list(self.centrales)
        return list(self.lotes)

    # -- identificadores ---------------------------------------------------
    def identificadores(self, t):
        """(texto con los identificadores cambiados por marcadores, lotes, estaciones, sectores, grupo)."""
        ocupado = []
        hall = []

        def libre(a, b):
            return not any(a < e and s < b for s, e in ocupado)

        # grupo de los lotes con estaciones
        for m in re.finditer(GRUPO, t):
            ocupado.append(m.span())
            hall.append((m.start(), m.end(), "grupo", "centrales"))
        # estaciones precedidas por la palabra estación (o punto de muestreo)
        for m in re.finditer(r"\b(?:estacion(?:es)?|est\.?|punto(?: de muestreo)?|sitio)(?: de muestreo)? "
                             r"(?:numero |no\.? |#)?(%s)(?![a-z0-9])" % self._est_re, t):
            e = self._est.get(_id(m.group(1)))
            if e and libre(*m.span(1)):
                ocupado.append(m.span(1))
                hall.append((m.start(1), m.end(1), "est", e))
        # sectores: el nombre precedido por sector, zona, bloque o un artículo ("del N2", "en el S1"), y nunca tras
        # "sentinel" (S1 y S2 también nombran satélites)
        for m in re.finditer(r"(?<![a-z0-9-])(%s)(?![a-z0-9-])" % self._sec_re, t):
            s_ = self._sec.get(_id(m.group(1)))
            pre = t[max(0, m.start(1) - 14):m.start(1)]
            # en una lista («los sectores N1 y S2») el segundo nombre sigue a una «y», una «o» o una coma
            lista = any(tp == "sector" for *_, tp, _ in hall) and re.search(r"(?:,|\by|\bo|\be) $", pre)
            if s_ and libre(*m.span(1)) and (re.search(r"(?:sector(?:es)?|zona|bloque|del|el|en|lotes del|lotes de) $",
                                                        pre) or lista) and not re.search(r"sentinel[- ]?$", pre):
                ocupado.append(m.span(1))
                hall.append((m.start(1), m.end(1), "sector", s_))
        for rx, nombre in self._lote_re:
            for m in rx.finditer(t):
                if libre(*m.span()):
                    ocupado.append(m.span())
                    hall.append((m.start(), m.end(), "lote", nombre))
        # una estación sin la palabra estación: su nombre no es de ningún lote
        for m in re.finditer(r"(?<![a-z0-9])(%s)(?![a-z0-9])" % self._est_re, t):
            e = self._est.get(_id(m.group(1)))
            if e and libre(*m.span()) and e not in self.lotes:
                ocupado.append(m.span())
                hall.append((m.start(), m.end(), "est", e))
        hall.sort()
        out, k = [], 0
        for a, b, tipo, _ in hall:
            out.append(t[k:a])
            out.append({"lote": " xlotex ", "est": " xestx ", "sector": " xsectorx ", "grupo": " xgrupox "}[tipo])
            k = b
        out.append(t[k:])
        masked = re.sub(r"\s+", " ", "".join(out)).strip()
        lotes = [x for *_, tp, x in hall if tp == "lote"]
        ests = [x for *_, tp, x in hall if tp == "est"]
        secs = [x for *_, tp, x in hall if tp == "sector"]
        grupo = any(tp == "grupo" for *_, tp, _ in hall)
        return masked, lotes, ests, secs, grupo

    # -- variable ------------------------------------------------------------
    @staticmethod
    def spans(t):
        """[(inicio, fin, variable)] de las variables nombradas, sin traslapes, en orden."""
        spans, found = [], []
        for var, pat in VARIABLES:
            for m in re.finditer(pat, t):
                if m.end() > m.start() and not any(m.start() < e and s_ < m.end() for s_, e in spans):
                    spans.append(m.span())
                    found.append((m.start(), m.end(), var))
        return sorted(found)

    @staticmethod
    def variables(t):
        """[(posición, variable)] en orden de aparición, sin traslapes, y el texto sin lo que se reconoció."""
        spans, found = [], []
        for var, pat in VARIABLES:
            for m in re.finditer(pat, t):
                if m.end() > m.start() and not any(m.start() < e and s < m.end() for s, e in spans):
                    spans.append(m.span())
                    found.append((m.start(), var))
        resto = t
        for s, e in sorted(spans, reverse=True):
            resto = resto[:s] + " " + "·" * 0 + resto[e:]
        return sorted(found), re.sub(r"\s+", " ", resto)

    def modelo_codigo(self, t):
        """Nombres de modelo escritos tal cual. Un nombre con guion bajo vale solo («pronostico_ndvi_14d»,
        «balance_ks»). Uno de una palabra («biomasa», «corte») solo tras la palabra modelo y sin «de»: «el modelo
        de corte» nombra la familia, no la salida."""
        out = []
        for n in sorted(self.modelos, key=len, reverse=True):
            if "_" in n:
                p = r"(?<![a-z0-9_])%s(?![a-z0-9_])" % re.escape(n)
            else:
                p = r"\bmodelo %s(?![a-z0-9_])" % re.escape(n)
            if re.search(p, t) and not any(n in o for o in out):
                out.append(n)
        return out

    # -- análisis -------------------------------------------------------------
    def analizar(self, texto, hoy=None):
        r = Resultado()
        try:
            v = self.variantes(texto)
            r.marco = self._analizar(texto, hoy, r) if v is None else self._varias_partes(r, v, hoy, texto)
        except Ambigua:
            r.marco, r.por_que = None, "fecha ambigua: el mes cae dos veces en el periodo de datos"
        if r.marco is not None:
            op, parts = marco.normaliza(*r.marco)
            malo = marco.invalido(op, parts, lotes=self.lotes, nd=len(self.S), estaciones=self.estaciones,
                                  modelos=self.modelos or None, sectores=self.sectores)
            if malo:
                r.marco, r.por_que = None, "marco inválido: " + malo[0]
            else:
                r.marco = (op, parts)
                r.clave = marco.clave(op, parts, self.S)
        return r

    def _no(self, r, por_que):
        r.por_que = por_que
        return None

    def variantes(self, texto):
        """Las partes que pide el texto (ver `variantes`), con los lotes que nombra."""
        t = corrige(expande(normalize(texto)))
        return variantes(t, len(set(self.identificadores(t)[1])))

    def partes(self, texto, hoy=None):
        """(modo, marcos de las partes) que pide el texto según las reglas, o None si pide una sola cosa. Un marco
        es None si esa parte no se puede leer. Lo usa la comprobación de completitud del consenso."""
        v = self.variantes(texto)
        if v is None:
            return None
        out = []
        for t in v[1]:
            try:
                m = self._analizar(t, hoy, Resultado())
            except Ambigua:
                m = None
            out.append(None if m is None else marco.normaliza(*m))
        return v[0], out

    def _varias_partes(self, r, v, hoy, texto):
        """Una pregunta de varias partes: cada parte con las reglas de siempre. Si una no se puede leer, la pregunta
        entera se abstiene y dice cuál (no se contesta a medias). Si las partes piden lo mismo, es una sola."""
        modo, textos = v
        ps = []
        for t in textos:
            rv = Resultado()
            m = self._analizar(t, hoy, rv)
            if m is None:
                return self._no(r, "no puedo contestar una de las partes (%s): %s" % (t.strip(), rv.por_que))
            op, parts = marco.normaliza(*m)
            if op != "value":
                return self._no(r, "una de las partes no es un solo dato (%s)" % t.strip())
            ps.append(parts[0])
        r.evidencia["partes"] = textos
        if modo == "cambio":
            if len(set(ps)) == 1:
                return self._no(r, "los dos periodos del cambio son el mismo")
            a, b = sorted(ps, key=lambda q: q.d0)
            if (a.ent, a.var, a.kind) != (b.ent, b.var, b.kind):
                return self._no(r, "las dos partes del cambio piden datos distintos")
            return "diff", [b, a]
        ps = list(dict.fromkeys(ps))
        if len(ps) == 1:
            return self._analizar(texto, hoy, r)       # las dos partes piden lo mismo: es una sola pregunta
        return "varias", ps

    def prepara(self, texto):
        """Texto listo para las reglas: normalizado, con las abreviaturas escritas completas, los errores de dedo
        corregidos y los identificadores cambiados por marcadores. Devuelve (texto, lotes, estaciones, sectores,
        grupo). Lo comparten el analizador con modelo y las comprobaciones del consenso."""
        return self.identificadores(corrige(expande(normalize(texto))))

    def _analizar(self, texto, hoy, r):
        t, lotes, ests, secs, grupo = self.prepara(texto)
        ev = r.evidencia
        ev.update(lotes=lotes, estaciones=ests, sectores=secs, grupo=grupo, texto=t)
        # estación: define su lote
        lotes_u = list(dict.fromkeys(lotes))
        est = ests[0] if len(set(ests)) == 1 else None
        if len(set(ests)) > 1:
            return self._no(r, "más de una estación")
        if est and not lotes_u:
            lotes_u = [self.estaciones[est]]
        if est and lotes_u and self.estaciones[est] not in lotes_u:
            return self._no(r, "la estación no es de ese lote")
        codigos = self.modelo_codigo(t)
        es_pron = re.search(PRONOSTICO, t) is not None or any(c.startswith("pronostico") for c in codigos)
        h, t_fechas = horizonte(t) if es_pron else (None, t)
        win = ventana(t_fechas, self.cal, hoy)
        pts = puntos(t_fechas, self.cal, hoy)
        if win is None:
            win = self.ultima_encuesta(t_fechas, hoy)
        ev.update(ventana=win, puntos=pts, horizonte=h)
        vs, resto = self.variables(t)
        ev["variables"] = [v for _, v in vs]
        granja = not lotes_u
        if len(set(secs)) > 1:
            return self._no(r, "más de un sector")
        if re.search(VERIF, t):
            if granja:
                return self._verificacion_granja(r, t, vs, codigos, win, h, secs, grupo)
            return self._verificacion(r, t, vs, codigos, lotes_u, win, h)
        nombre = self._modelo(t, vs, codigos, h)
        if nombre == "?":
            return self._no(r, "salida de modelo ambigua")
        if nombre:
            if granja:
                return self._modelo_granja(r, t, nombre, win, h, secs, grupo, hoy)
            return self._salida_modelo(r, nombre, lotes_u, win, t)
        return self._catalogo(r, t, resto, vs, lotes_u, lotes, est, secs, grupo, win, pts)

    def ultima_encuesta(self, t, hoy):
        """«La última encuesta», «el último muestreo»: el último día con capturas hasta la fecha de consulta."""
        if not self.capturas or not re.search(ULTIMA_ENCUESTA, t):
            return None
        tope = self.S.index(hoy) if hoy in self.S else len(self.S) - 1
        ds = [d for d in self.capturas if d <= tope]
        return (ds[-1], ds[-1]) if ds else None

    def _modelo(self, t, vs, codigos, h):
        """Nombre del modelo que pide el texto, "" si no pide un modelo y "?" si es ambiguo."""
        if codigos:
            return codigos[0] if len(codigos) == 1 else "?"
        vars_ = {v for _, v in vs}
        if re.search(RIEGO_RADAR, t) and "riego_radar" in self.modelos:
            return "riego_radar"                 # los riegos que detecta el radar son la salida de un modelo
        if re.search(KS, t):
            return "balance_ks"
        if re.search(ETC, t):
            return "balance_etc"
        if (re.search(ESTRES_MODELO, t) and (re.search(r"\bbalance\b|\bmodelo\b", t) or "estres" in vars_)) or (
                re.search(r"\bestres\w*", t) and re.search(r"\bbalance\b", t)):
            return "estres"                    # el estrés que marca el balance es la salida del modelo, no la encuesta
        if re.search(PRONOSTICO, t):
            # «los lotes con alerta del NDVI»: ese índice nombra la alerta, no el pronóstico
            sin_alerta = re.sub(r"\balertas? (?:del |de(?: el)? )?(?:ndvi|ndmi)\b", "alerta", t)
            ind = [v for v in ("ndvi", "ndmi") if v in {x for _, x in self.variables(sin_alerta)[0]}]
            if len(ind) != 1 or h is None:
                return "?"
            n = "pronostico_%s_%dd" % (ind[0], h)
            return n if n in self.modelos else "?"
        if re.search(V6, t) and not re.search(VT, t):
            return "etapa_v6"
        if re.search(VT, t) and not re.search(V6, t):
            return "etapa_vt"
        if re.search(CORTE, t):
            visto, gdd = re.search(CORTE_VISTO, t) is not None, re.search(CORTE_GDD, t) is not None
            if visto == gdd:
                return "?"
            return "corte_visto" if visto else "corte"
        if re.search(ALERTA, t) and "alerta" in self.modelos:
            return "alerta"
        return ""

    def _un_dia(self, win):
        return win is not None and win[0] == win[1]

    def _salida_modelo(self, r, nombre, lotes, win, t=""):
        if len(lotes) != 1:
            return self._no(r, "una salida de modelo es de un lote")
        var = "modelo:" + nombre
        if nombre in ("riego_radar", "alerta") and win is not None and win[0] != win[1]:
            return "value", [Parte(lotes[0], var, win[0], win[1], "cuenta")]      # cuántos en la ventana
        if nombre in ("balance_ks", "balance_etc") and win is not None and win[0] != win[1]:
            st = self._una_estadistica(t)
            if st is None:
                return self._no(r, "más de una estadística")
            return "value", [Parte(lotes[0], var, win[0], win[1], st)]
        con_fecha = not marco.respuesta_fecha(nombre, self.fichas) or nombre.startswith("pronostico")
        if nombre in ("corte", "corte_visto", "etapa_v6", "etapa_vt"):
            con_fecha = False
        if con_fecha:
            if not self._un_dia(win):
                return self._no(r, "la salida del modelo pide una fecha")
            d = win[0]
        else:
            d = -1
        return "value", [Parte(lotes[0], "modelo:" + nombre, d, d, "modelo", "", marco.horizonte(nombre))]

    def _verificacion(self, r, t, vs, codigos, lotes, win, h):
        if not self._un_dia(win):
            return self._no(r, "una verificación es de un día")
        nombre = self._modelo(t, vs, codigos, h)
        if nombre == "?":
            return self._no(r, "variable de la verificación ambigua")
        if nombre:
            var = "modelo:" + nombre
        else:
            var = self._una_variable(t, vs) or self._variable_verificada(vs)
            if var is None:
                return self._no(r, "variable de la verificación ambigua o ausente")
        if var in VAR and VAR[var].grupo == "clima":
            ent = CLIMA
        elif len(lotes) == 1:
            ent = lotes[0]
        else:
            return self._no(r, "una verificación es de un lote")
        return "value", [Parte(ent, var, win[0], win[0], "verif")]

    @staticmethod
    def _variable_verificada(vs):
        """En una verificación que nombra un dato del satélite y uno de campo («el estrés que marca el NDMI»), lo
        que se verifica es el dato del satélite."""
        vars_ = list(dict.fromkeys(v for _, v in vs))
        sat = [v for v in vars_ if VAR[v].grupo in ("s2", "s1")]
        enc = [v for v in vars_ if VAR[v].grupo == "encuesta"]
        return sat[0] if len(vars_) == 2 and len(sat) == 1 and len(enc) == 1 else None

    def _una_estadistica(self, t):
        """La estadística que el texto pide de una serie (promedio por omisión), o None si pide más de una."""
        st = [k for k, pat in (("media", MEDIA), ("max", MAX), ("min", MIN)) if re.search(pat, t)]
        if len(st) > 1:
            return None
        return st[0] if st else "media"

    # -- toda la granja --------------------------------------------------------
    def _conjunto(self, secs, grupo):
        return secs[0] if secs else "centrales" if grupo else "lotes"

    def _verificacion_granja(self, r, t, vs, codigos, win, h, secs, grupo):
        nombre = self._modelo(t, vs, codigos, h)
        if nombre == "?":
            return self._no(r, "variable de la verificación ambigua")
        var = "modelo:" + nombre if nombre else (self._una_variable(t, vs) or self._variable_verificada(vs))
        if var is None:
            return self._no(r, "variable de la verificación ambigua o ausente")
        if var in VAR and VAR[var].grupo == "clima":
            if not self._un_dia(win):
                return self._no(r, "una verificación es de un día")
            return "value", [Parte(CLIMA, var, win[0], win[0], "verif")]
        a, b = win if win is not None else (0, len(self.S) - 1)          # sin fecha: todo el registro
        agg = "tabla" if re.search(TABLA, t) else "estados"
        return "value", [Parte(G.ent(agg, self._conjunto(secs, grupo)), var, a, b, "verif")]

    def _modelo_granja(self, r, t, nombre, win, h, secs, grupo, hoy):
        """La salida de un modelo resumida entre lotes (sección 16 de docs/diseno_granja.md)."""
        var = "modelo:" + nombre
        conj = self._conjunto(secs, grupo)
        tabla = re.search(TABLA, t) is not None
        if re.search(LISTA_LOTES, t) and not tabla:
            return self._no(r, "pide una lista de lotes")
        hoy_i = self.S.index(hoy) if hoy in self.S else len(self.S) - 1
        if re.search(RANK, t) and not tabla:
            return self._no(r, "un ranking de lotes por la salida de un modelo no está en el esquema")
        if nombre in G.MODELOS_FECHA and re.search(MEDIA, t):
            return self._no(r, "el promedio de fechas no está en el esquema")
        if nombre in G.MODELOS_FECHA:
            return "value", [Parte(G.ent("tabla" if tabla else "rango", conj), var, -1, -1, "modelo")]
        if marco.respuesta_fecha(nombre, self.fichas):
            return self._no(r, "ese modelo no tiene resumen de la granja")
        st = self._una_estadistica(t)
        if st is None:
            return self._no(r, "más de una estadística")
        if nombre.startswith("pronostico"):
            if win is not None and win[0] != win[1]:
                return self._no(r, "un pronóstico es de una emisión")
            d = win[0] if win is not None else hoy_i                     # sin fecha: el último hasta hoy
            if re.search(CON_ALERTA, t):
                conj = "alerta"
            return "value", [Parte(G.ent("tabla" if tabla else st, conj), var, d, d, "modelo", "",
                                   marco.horizonte(nombre))]
        if nombre in ("riego_radar", "alerta"):
            un_dia = win is None or win[0] == win[1]
            if nombre == "alerta" and un_dia and not tabla:
                d = win[0] if win is not None else hoy_i                 # los lotes con alerta a esa fecha
                return "value", [Parte(G.ent("cuantos", "alerta"), var, d, d, "modelo")]
            if win is None:
                return self._no(r, "sin ventana")
            if tabla:
                agg = "tabla"
            elif re.search(CUANTOS_LOTES, t) or (nombre == "alerta" and not re.search(
                    r"\bcuant[oa]s alertas\b|\btotal\b|\ben total\b|\bnumero de alertas\b", t)):
                agg = "cuantos"
            else:
                agg = "suma"
            return "value", [Parte(G.ent(agg, conj), var, win[0], win[1], "cuenta")]
        if nombre in ("balance_ks", "balance_etc"):
            if win is None:
                return self._no(r, "la salida del modelo pide una fecha")
            kind = "modelo" if win[0] == win[1] else st
            return "value", [Parte(G.ent("tabla" if tabla else st, conj), var, win[0], win[1], kind)]
        return self._no(r, "ese modelo no tiene resumen de la granja")

    def _una_variable(self, t, vs):
        """La única variable del catálogo nombrada (con el radar resuelto a VV o VH)."""
        vars_ = list(dict.fromkeys(v for _, v in vs))
        if not vars_ and re.search(RADAR, t):
            return None                                  # radar sin decir VV o VH
        if len(vars_) == 1:
            return vars_[0]
        # "estrés" junto a otra variable: el índice MSI o el estrés de la encuesta ya se reconocieron aparte
        return None

    # -- variables del catálogo ------------------------------------------------
    def _catalogo(self, r, t, resto, vs, lotes, lotes_raw, est, secs, grupo, win, pts):
        vars_ = list(dict.fromkeys(v for _, v in vs))
        ratio = re.search(RATIO, t) is not None and set(vars_) >= {"lluvia", "et0"}
        if ratio:
            if win is None:
                return self._no(r, "sin ventana")
            a, b = win
            return "ratio", [Parte(CLIMA, "lluvia", a, b, "suma"), Parte(CLIMA, "et0", a, b, "suma")]
        var = self._una_variable(t, vs)
        if var is None and not lotes and not est and len(vars_) >= 2 and all(
                VAR[x].grupo == "encuesta" and VAR[x].tipo == VAR[vars_[0]].tipo for x in vars_):
            return self._varias(r, t, resto, vars_, secs, grupo, win)     # dos datos de la encuesta: dos respuestas
        if var is None:
            return self._no(r, "variable ambigua o ausente (%s)" % (", ".join(vars_) or "ninguna"))
        v = VAR[var]
        stat_t = resto
        if not lotes and not est and v.grupo != "clima":
            return self._granja(r, t, resto, var, secs, grupo, win, pts)    # sin lote: toda la granja
        # ranking
        ents_rank = None
        if secs:
            if len(set(secs)) != 1:
                return self._no(r, "más de un sector")
            ents_rank = [x for x in self.lotes if self.sector[x] == secs[0]]
        elif grupo:
            ents_rank = list(self.centrales)
        elif len(lotes) >= 3:
            ents_rank = list(lotes)
        pide_lote = re.search(RANK, stat_t) is not None
        if v.grupo == "clima":
            ent = CLIMA
            if pide_lote:
                return self._no(r, "el clima es de la granja: no hay ranking de lotes")
        # ranking: lo pide el texto, o hay un grupo de lotes (sector, los centrales o tres o más) sin un lote
        # suelto ni una pareja que comparar
        if pide_lote or (ents_rank and len(lotes) not in (1, 2)):
            if v.grupo == "clima":
                return self._no(r, "el clima no tiene ranking")
            if ents_rank is None:
                ents_rank = list(lotes) if len(lotes) >= 2 else None
            if not ents_rank or len(ents_rank) < 2:
                return self._no(r, "un ranking necesita al menos dos lotes")
            if win is None:
                return self._no(r, "sin ventana")
            op, kind = self._ranking(stat_t, var, win, t)
            if op is None:
                return self._no(r, kind)
            return op, [Parte(e, var, win[0], win[1], kind) for e in ents_rank]
        if v.grupo != "clima":
            if not lotes:
                return self._no(r, "sin lote")
        # cambio de un lote entre dos fechas
        if len(lotes) == 1 and v.grupo in ("s2", "s1") and len(pts) >= 2 and (
                re.search(CAMBIO, stat_t) or not re.search(MEDIA + "|" + MAX + "|" + MIN, stat_t)):
            if len(pts) != 2:
                return self._no(r, "un cambio es entre dos fechas")
            a, b = sorted(pts)
            return "diff", [Parte(lotes[0], var, b, b, "valor"), Parte(lotes[0], var, a, a, "valor")]
        if win is None:
            return self._no(r, "sin ventana")
        kind = self._estadistica(t, stat_t, var, win, est)
        if kind is None or kind.startswith("!"):
            return self._no(r, kind[1:] if kind else "estadística ambigua")
        ent = CLIMA if v.grupo == "clima" else lotes[0]
        if v.grupo != "clima" and len(lotes) == 2:
            a, b = self._orden_diff(t, lotes_raw)
            return "diff", [Parte(a, var, win[0], win[1], kind, est or ""), Parte(b, var, win[0], win[1], kind, est or "")]
        if v.grupo != "clima" and len(lotes) > 2:
            return self._no(r, "varios lotes sin ranking")
        return "value", [Parte(ent, var, win[0], win[1], kind, est or "")]

    def _granja(self, r, t, resto, var, secs, grupo, win, pts):
        """Una variable del catálogo sin lote: ranking de toda la granja (o de un sector) si pide un lote, y si no,
        un resumen entre lotes o entre estaciones (sección 16 de docs/diseno_granja.md)."""
        v = VAR[var]
        sec = secs[0] if secs else None
        if re.search(RANK, resto):
            if sec:
                ents = [x for x in self.lotes if self.sector[x] == sec]
            elif grupo:
                ents = list(self.centrales)
            else:
                ents = self.lotes_de(var)                  # toda la granja: los lotes que tienen la variable
            if len(ents) < 2:
                return self._no(r, "un ranking necesita al menos dos lotes")
            if win is None:
                return self._no(r, "sin ventana")
            op, kind = self._ranking(resto, var, win, t)
            if op is None:
                return self._no(r, kind)
            return op, [Parte(e, var, win[0], win[1], kind) for e in ents]
        conj = self._conjunto(secs, grupo)
        tabla = re.search(TABLA, t) is not None
        if re.search(LISTA_LOTES, t) and not tabla:
            return self._no(r, "pide una lista de lotes")
        if v.grupo == "encuesta" and not tabla:
            if sec:
                return self._no(r, "la encuesta se resume entre todas las estaciones")
            conj = "estaciones"
        # cambio del resumen entre dos fechas
        if v.grupo in ("s2", "s1") and len(pts) >= 2 and re.search(CAMBIO, resto):
            if len(pts) != 2:
                return self._no(r, "un cambio es entre dos fechas")
            agg = self._una_estadistica(resto)
            if agg is None:
                return self._no(r, "más de una estadística")
            a, b = sorted(pts)
            return "diff", [Parte(G.ent(agg, conj), var, b, b, "valor"), Parte(G.ent(agg, conj), var, a, a, "valor")]
        if win is None:
            return self._no(r, "sin ventana")
        agg, kind = self._resumen(t, resto, var, win, tabla)
        if agg is None:
            return self._no(r, kind)
        return "value", [Parte(G.ent(agg, conj), var, win[0], win[1], kind)]

    def _resumen(self, t, resto, var, win, tabla):
        """(agregado entre unidades, estadística de cada unidad) o (None, razón). Una sola estadística en el texto
        vale para los dos niveles. «Promedio por lote» o «en promedio» es el agregado y la otra estadística es la
        de cada unidad. Sin estadística: el promedio entre unidades del valor de un día, del total de una variable
        que se suma o del promedio del periodo."""
        v = VAR[var]
        un_dia = win[0] == win[1]
        if v.tipo == "bool":
            return ("tabla" if tabla else "cuantos"), "cuenta"
        if v.tipo == "cat":
            if re.search(CUENTA, t) and not tabla:
                return None, "contar una categoría pide decir cuál"
            return ("tabla" if tabla else "moda"), ("valor" if un_dia else "moda")
        if re.search(FECHA, t) and not un_dia and not tabla:
            return None, "la fecha del máximo de la granja no es un solo valor"
        if (re.search(CUENTA, t) or es_conteo_de_riegos(var, t)) and "cuenta" in kinds(var):
            return ("tabla" if tabla else "cuantos" if re.search(CUANTOS_LOTES, t) else "suma"), "cuenta"
        st = [k for k, pat in (("media", MEDIA), ("max", MAX), ("min", MIN)) if re.search(pat, resto)]
        if re.search(SUMA, t) and "suma" in kinds(var):
            st.append("suma")
        if len(st) == 2 and "media" in st and re.search(AGG_MEDIA, t):
            kind = [k for k in st if k != "media"][0]
            agg = "media"
        elif len(st) > 1:
            return None, "más de una estadística"
        elif st:
            agg = kind = st[0]
        else:
            agg = "media"
            kind = "valor" if un_dia else "suma" if v.clase == "aditiva" else "media"
        if un_dia and v.grupo in ("s2", "s1", "encuesta", "riego"):
            kind = "valor" if kind != "suma" or v.grupo != "riego" else kind
        if kind not in kinds(var):
            return None, "la estadística %s no existe para %s" % (kind, var)
        return ("tabla" if tabla else agg), kind

    def _varias(self, r, t, resto, vars_, secs, grupo, win):
        """Dos o más datos de la encuesta en una pregunta de toda la granja: una respuesta por dato."""
        if win is None:
            return self._no(r, "sin ventana")
        if secs:
            return self._no(r, "la encuesta se resume entre todas las estaciones")
        partes = []
        for var in vars_:
            agg, kind = self._resumen(t, resto, var, win, False)
            if agg is None:
                return self._no(r, kind)
            partes.append(Parte(G.ent(agg, "estaciones"), var, win[0], win[1], kind))
        return "varias", partes

    def _orden_diff(self, t, lotes_raw):
        """Orden de una diferencia entre dos lotes: «A menos B» explícito manda. Si no, el orden en que se nombran.
        lotes_raw: los lotes en el orden del texto, con repeticiones (uno por marcador xlotex)."""
        m = re.search(r"xlotex\s*(?:-|menos)\s*(?:el |al |la del |lo del )?(?:lote )?xlotex", t)
        if m:
            k = t[:m.start()].count("xlotex")
            if k + 1 < len(lotes_raw) and lotes_raw[k] != lotes_raw[k + 1]:
                return lotes_raw[k], lotes_raw[k + 1]
        u = list(dict.fromkeys(lotes_raw))
        return u[0], u[1]

    def _ranking(self, t, var, win, completo=""):
        """(op, kind) de un ranking, o (None, razón). Las palabras de orden (mayor, más alto, menor, más bajo) dan
        el sentido. Las de estadística (promedio, máximo, pico, mínimo) dan la estadística. Si no hay palabra de
        orden, una sola estadística extrema da las dos cosas («el NDVI máximo»: el mayor máximo). «Riegos» en
        plural es el número de riegos (sección 18)."""
        if es_conteo_de_riegos(var, completo or t):
            up, down = re.search(SUBE, t) is not None, re.search(BAJA, t) is not None
            if up == down:
                return None, "ranking sin sentido (mayor o menor)"
            return ("argmax" if up else "argmin"), "cuenta"
        up, down = re.search(SUBE, t) is not None, re.search(BAJA, t) is not None
        mean = re.search(MEDIA, t) is not None
        n_max, n_min = len(re.findall(EST_MAX, t)), len(re.findall(EST_MIN, t))
        if up and down:
            return None, "ranking con los dos sentidos"
        if not up and not down:
            if n_max and not n_min and not mean:
                return "argmax", "valor" if win[0] == win[1] else "max"
            if n_min and not n_max and not mean:
                return "argmin", "valor" if win[0] == win[1] else "min"
            return None, "ranking sin sentido (mayor o menor)"
        op = "argmax" if up else "argmin"
        if sum((mean, n_max > 0, n_min > 0)) > 1:
            return None, "ranking con más de una estadística"
        if win[0] == win[1] and VAR[var].grupo in marco.UN_DATO_POR_DIA:
            return op, "valor"
        if mean:
            return op, "media"
        if n_max:
            return op, "max"
        if n_min:
            return op, "min"
        if re.search(SUMA, t) and VAR[var].clase == "aditiva":
            return op, "suma"
        if win[0] == win[1]:
            return op, "valor"
        if VAR[var].clase == "aditiva":
            return op, "suma"                    # una variable que se suma: el total del periodo
        return op, "media"                       # sin estadística en varios días: el promedio del periodo

    def _estadistica(self, t, resto, var, win, est):
        """Estadística de un valor, o "!razón". t: texto completo. resto: sin la variable (para que «temperatura
        máxima» no cuente como máximo)."""
        v = VAR[var]
        ks = kinds(var)
        un_dia = win[0] == win[1]
        fecha = re.search(FECHA, t) is not None
        cuenta = re.search(CUENTA, t) is not None
        moda = re.search(MODA, t) is not None
        mean = re.search(MEDIA, t) is not None
        mx = re.search(MAX, resto) is not None
        mn = re.search(MIN, resto) is not None
        suma = re.search(SUMA, t) is not None
        if v.tipo == "bool":
            if cuenta:
                return "cuenta"
            return "valor" if est and un_dia else "!sí o no de varias capturas"
        if v.tipo == "cat":
            if moda:
                return "moda"
            if est and un_dia:
                return "valor"
            return "!categoría de varias capturas sin decir la más frecuente"
        if fecha and not un_dia and (mn or re.search(r"\bmenos\b", resto)) and not mx:
            return "!la fecha del mínimo no está en el esquema"
        if fecha and (mx or re.search(r"\bmas\b", resto)) and not un_dia:
            return "fecha_max"
        if (cuenta or es_conteo_de_riegos(var, t)) and "cuenta" in ks:
            return "cuenta"
        if sum((mean, mx, mn)) > 1:
            return "!más de una estadística"
        if un_dia and v.grupo in marco.UN_DATO_POR_DIA:
            return "valor"
        if mean:
            return "media"
        if mx:
            return "max"
        if mn:
            return "min"
        if suma and "suma" in ks:
            return "suma"
        if un_dia and (est or v.grupo == "riego"):
            return "valor"
        if v.clase == "aditiva" and not un_dia:
            return "suma"
        if var == "radiacion" and not un_dia:
            return "media"           # la radiación de un periodo es su promedio diario (sección 17)
        return "!falta la estadística"
