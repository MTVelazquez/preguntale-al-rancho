# -*- coding: utf-8 -*-
"""
Consenso de los dos analizadores de preguntas libres del dominio granja, y la función de entrada única.

Política (fijada antes de medir, sección 15 de docs/diseno_granja.md). Reusa ctxopt.consensus sin editarlo:
  1. Si los dos dan el mismo marco: se usa (estado "acuerdo").
  2. Si solo uno da marco: se usa si pasa las comprobaciones de abajo ("solo_reglas" o "solo_llm"). Si no las
     pasa, el sistema se abstiene.
  3. Si dan marcos distintos ("desacuerdo"): ctxopt.consensus.by_checks con el Checker de este módulo. Si
     exactamente uno pasa las comprobaciones, gana ese. Si pasan los dos o ninguno, el sistema se abstiene: no hay
     votos con modelo en este dominio.
  4. Si ninguno da marco: el sistema se abstiene ("ninguno") y dice por qué.

Comprobaciones (Checker.reasons). Dos familias, como ctxopt/checks.py, pero con el esquema de la granja:
  validez       granja.marco.invalido: el marco respeta el esquema (un pronóstico lleva horizonte, un ranking
                compara al menos dos lotes, la estadística existe para la variable, el clima es de la granja...).
  coherencia    el marco explica lo que la pregunta dice de forma explícita. Solo va en un sentido: una palabra
                conocida que el marco no explica cuenta en su contra; nunca se castiga a un marco por entender una
                palabra que estas listas no conocen. Reglas (RULES): lote (pide un lote: ranking), fecha (pide una
                fecha en una ventana de varios días), estado (pide verificar), conteo, promedio, maximo, minimo,
                total, frecuente, sentido (ranking hacia donde dice el texto), nombrados (los lotes, la estación y
                el sector que el texto nombra están en el marco, y el marco no trae lotes que el texto no nombra si
                nombra alguno), codigo (un nombre de
                modelo escrito tal cual), modelo (una palabra que solo usa un modelo: Ks, ETc, V6, VT, periodo de
                estrés, corte visto o estimado, pronóstico con su horizonte) y variable (las variables del catálogo
                que el texto nombra están en el marco). Sección 18: partes (el marco trae todas las partes que pide
                el texto), operacion (una diferencia dicha con palabras no es un cociente) y unidad (una unidad que
                ninguna variable tiene, como kilowatts o pesos). La unidad ajena también impide contestar con acuerdo.
Requisito: ninguna comprobación rechaza un marco de referencia de diseño (experiments/granja_analizador.py lo cuenta
y la prueba lo exige en las canónicas).

Función de entrada para la app: responder(texto, hoy=None). Ver su docstring.
"""
import os
import re

from ctxopt import consensus as cc

from . import grupo as G
from . import marco
from .analizador import (AGG_MEDIA, ALERTA, CAMBIO, es_conteo_de_riegos, CON_ALERTA, CORTE, CUANTOS_LOTES, CUENTA, ESTACIONES, ESTRES_MODELO, ETC,
                         EST_MAX, EST_MIN, FECHA, KS, LISTA_LOTES, MAX, MEDIA, MIN, MODA, MODELO_CUE, PRONOSTICO, RADAR,
                         RANK, RIEGO_RADAR, SUMA, TABLA, V6, VERIF, VT, Ambigua, Analizador, horizonte, puntos, ventana)
from .catalogo import VAR
from .preguntas import CLIMA

ACUERDO, SOLO_REGLAS, SOLO_LLM, DESACUERDO, NINGUNO = "acuerdo", "solo_reglas", "solo_llm", "desacuerdo", "ninguno"
ABSTENCION = "abstencion"
RULES = ("lote", "fecha", "estado", "conteo", "promedio", "maximo", "minimo", "total", "frecuente", "sentido",
         "nombrados", "codigo", "modelo", "variable", "pide_modelo", "ambiguo", "sin_variable", "tabla", "estaciones",
         "alerta", "lista", "cambio", "resumen", "partes", "operacion", "unidad")
PIDE_MODELO = "|".join([MODELO_CUE, PRONOSTICO, KS, ETC, V6, VT, CORTE, ESTRES_MODELO, RIEGO_RADAR, ALERTA])
# un lote o una estación escritos como código que no existen en la granja (los que sí existen ya están cambiados por
# marcadores en el texto preparado): «el lote Z9», «la estación Q7», «lotes 3 y 4»
DESCONOCIDO = r"\b(?:lotes?|parcelas?|estacion(?:es)?)\s+(?:no\.?\s*|numero\s*|#\s*)?([a-z]{0,2}-?\d{1,3}[a-z]?)(?![a-z0-9])"
# lo que el esquema no tiene y que una lectura convertiría en otra cosa: un periodo vago («la temporada de lluvias»
# sería todo el registro) o lo que falta para algo («cuántos grados-día faltan para la cosecha» sería la fecha de corte)
VAGO = r"\btemporada (?:de lluvias|lluviosa|de secas|seca|de calor|de frio)\b|\bepoca (?:de lluvias|lluviosa|de secas|seca|de " \
       r"calor|de frio)\b|\bcanicula\b|\bestiaje\b"
FALTA = r"\b(?:faltan?|quedan?) (?:para|por|hasta)\b|\bcuanto falta\b"
# una unidad que ninguna variable del esquema tiene (energía, dinero, combustible, volumen, peso): con ella la pregunta
# pide otra cosa aunque nombre una variable («cuántos kilowatts gastó la bomba de riego» no es la lámina de riego)
UNIDAD_AJENA = r"\b(kilowatts?|kilovatios?|kwh|kw|megawatts?|watts?|vatios?|pesos|dolares|diesel|gasolina|combustible|" \
               r"litros|metros cubicos|m3|toneladas|kilos|kilogramos)\b"
# una diferencia dicha con palabras: no es un cociente
DIFERENCIA = r"\b(?:deficit|diferencia|faltante|excedente|exceso)\b"
# el día del mínimo (no está en el esquema) contra el del máximo
DIA_MIN = r"\bmenos\b|\bmenor(?:es)?\b|\bminim[oa]s?\b|\bmas baj[oa]s?\b|\bmas fri[oa]s?\b"
DIA_MAX = r"\bmayor(?:es)?\b|\bmaxim[oa]s?\b|\bmas (?!baj|fri|chic)[a-z]+"
SOLO_SUBE = r"\bmayor(?:es)?\b|\bmas alt[oa]s?\b|\bmas elevad[oa]s?\b|\bmas grande\b"
SOLO_BAJA = r"\bmenor(?:es)?\b|\bmas baj[oa]s?\b|\bmas chic[oa]\b"


class Checker:
    """Comprobaciones de un marco contra el esquema y contra la pregunta. Interfaz de ctxopt.consensus.by_checks:
    evidence(text, today) y reasons(key, ev)."""

    def __init__(self, reglas, rules=RULES):
        self.A, self.rules = reglas, rules

    def evidence(self, text, today=None):
        A = self.A
        t, lotes, ests, secs, grupo = A.prepara(text)
        vs, resto = A.variables(t)
        codigos = A.modelo_codigo(t)
        es_pron = re.search(PRONOSTICO, t) is not None or any(c.startswith("pronostico") for c in codigos)
        h, tf = horizonte(t) if es_pron else (None, t)
        try:
            win = ventana(tf, A.cal, today)
            pts = puntos(tf, A.cal, today)
            if win is None:
                win = A.ultima_encuesta(tf, today)
        except Ambigua:
            win, pts = None, []
        modelo = re.search(r"\bmodelo\b|\bbalance\b|" + PRONOSTICO, t) is not None or bool(codigos)
        nombre = A._modelo(t, vs, codigos, h)
        pide_modelo = re.search(PIDE_MODELO, t) is not None or bool(codigos)
        varios_dias = win is not None and win[0] != win[1]
        vars_ = list(dict.fromkeys(v for _, v in vs))
        return {
            "lotes": list(dict.fromkeys(lotes)), "estaciones": list(dict.fromkeys(ests)),
            "sectores": list(dict.fromkeys(secs)), "grupo": grupo, "codigos": codigos, "ventana": win,
            "puntos": pts, "variables": vars_, "modelo": modelo, "nombre_modelo": nombre if nombre != "?" else "",
            "modelo_ambiguo": nombre == "?", "pide_modelo": pide_modelo,
            "radar_sin_polarizacion": re.search(RADAR, t) is not None and not {"vv_db", "vh_db"} & set(vars_),
            "pide_lote": re.search(RANK, resto) is not None and re.search(VERIF, t) is None,
            "pide_fecha": varios_dias and re.search(FECHA, t) is not None,
            "pide_estado": re.search(VERIF, t) is not None,
            "dice_conteo": re.search(CUENTA, t) is not None,
            "dice_media": re.search(MEDIA, t) is not None and not modelo,
            "dice_max": re.search(MAX, resto) is not None and re.search(MIN, resto) is None,
            "dice_min": re.search(MIN, resto) is not None and re.search(MAX, resto) is None,
            "dice_total": re.search(SUMA, t) is not None,
            "dice_moda": re.search(MODA, t) is not None,
            "sube": re.search(SOLO_SUBE, resto) is not None and re.search(SOLO_BAJA, resto) is None,
            "baja": re.search(SOLO_BAJA, resto) is not None and re.search(SOLO_SUBE, resto) is None,
            # estadísticas nombradas tal cual (en un ranking dan la estadística de cada lote) y palabras de cambio
            "est_max": re.search(EST_MAX, resto) is not None, "est_min": re.search(EST_MIN, resto) is not None,
            "est_media": re.search(MEDIA, resto) is not None, "dice_cambio": re.search(CAMBIO, resto) is not None,
            "desconocido": [m.group(1) for m in re.finditer(DESCONOCIDO, t)],
            "partes": A.partes(text, today) if hasattr(A, "partes") else None,
            "riegos": es_conteo_de_riegos("riego_mm", t),
            "unidad_ajena": list(dict.fromkeys(m.group(1) for m in re.finditer(UNIDAD_AJENA, t))),
            "pide_diferencia": re.search(DIFERENCIA, t) is not None,
            "dia_del_minimo": re.search(DIA_MIN, resto) is not None and re.search(DIA_MAX, resto) is None,
            "vago": re.search(VAGO, t) is not None or re.search(FALTA, t) is not None,
            "agg_media": re.search(AGG_MEDIA, t) is not None,
            # toda la granja
            "pide_tabla": re.search(TABLA, t) is not None,
            "pide_estaciones": re.search(ESTACIONES, t) is not None,
            "con_alerta": re.search(CON_ALERTA, t) is not None,
            "dice_alerta": re.search(ALERTA, t) is not None,
            "cuantos_lotes": re.search(CUANTOS_LOTES, t) is not None,
            "pide_lista": re.search(LISTA_LOTES, t) is not None,
        }

    def reasons(self, key, ev):
        A = self.A
        op, parts = marco.desde_clave(key, A.S)
        bad = marco.invalido(op, parts, lotes=A.lotes, nd=len(A.S), estaciones=A.estaciones,
                             modelos=A.modelos or None, sectores=A.sectores)
        if bad:
            return [("validez", w) for w in bad]
        return contradicciones(op, parts, ev, A, self.rules)

    def ok(self, key, text, today=None):
        return not self.reasons(key, self.evidence(text, today))


def contradicciones(op, parts, ev, A, rules=RULES):
    out = []

    def no(rule, why):
        if rule in rules:
            out.append((rule, why))

    p = parts[0]
    tipo = marco.tipo_respuesta(op, parts, A.fichas)
    grupos = [G.lee(q.ent) for q in parts if G.es_grupo(q.ent)]
    # la estadística de cada unidad y el resumen entre unidades cuentan las dos como lo que pide el texto
    kinds = {q.kind for q in parts} | {a for a, _ in grupos}
    ents = [q.ent for q in parts if q.ent != CLIMA and not G.es_grupo(q.ent)]
    es_modelo = (p.kind in ("modelo", "verif") or p.kind in marco.KINDS_MODELO) and marco.es_modelo(p.var)
    de_la_granja = op in marco.RANKING and bool(ents) and set(ents) == set(A.lotes_de(p.var))
    if ev["pide_lote"] and tipo != "lote":
        no("lote", "la pregunta pide un lote y el marco responde %s" % tipo)
    vars_marco = {q.var for q in parts}
    if op == "varias":
        tipos = {marco.tipo_respuesta("value", [q], A.fichas) for q in parts}
        tipo_fecha = bool(tipos & {"fecha", "rango", "tabla"})
    else:
        tipo_fecha = tipo in ("fecha", "rango", "tabla")
    if ev["pide_fecha"] and not tipo_fecha and not ev["pide_estado"]:
        no("fecha", "la pregunta pide una fecha y el marco responde %s" % tipo)
    if ev["pide_estado"] and p.kind != "verif":
        no("estado", "la pregunta pide verificar y el marco no es una verificación")
    if p.kind == "verif" and not ev["pide_estado"]:
        no("estado", "el marco es una verificación y la pregunta no pide verificar")
    if tipo == "lote" and not ev["pide_lote"] and len(set(ev["lotes"])) < 3:
        no("lote", "el marco responde un lote y la pregunta no lo pide")
    if ev["dice_conteo"] and not kinds & {"cuenta", "cuantos", "estados", "rango"} and not es_modelo:
        no("conteo", "la pregunta pide un conteo y el marco no cuenta")
    un_dato = p.kind == "valor" and p.d0 == p.d1 and (p.est or grupos or (p.var in VAR and VAR[p.var].grupo in
                                                                            marco.UN_DATO_POR_DIA))
    if ev["dice_media"] and "media" not in kinds and not un_dato:
        no("promedio", "el texto dice promedio y el marco no tiene promedio")
    if op in marco.RANKING:
        # en un ranking, la estadística nombrada es la de cada lote (como en las reglas)
        if ev["est_max"] and not ev["est_min"] and "max" not in kinds and not un_dato:
            no("maximo", "el texto pide el máximo de cada lote y el ranking no")
        if ev["est_min"] and not ev["est_max"] and "min" not in kinds and not un_dato:
            no("minimo", "el texto pide el mínimo de cada lote y el ranking no")
        if ev["est_media"] and "media" not in kinds and not un_dato:
            no("promedio", "el texto pide el promedio de cada lote y el ranking no")
    if p.var in ("tmax", "tmin") and p.d0 < p.d1 and p.kind in ("media", "max", "min") and not (
            ev["dice_media"] or ev["dice_max"] or ev["dice_min"] or ev["est_media"] or ev["est_max"] or ev["est_min"]):
        # como en las reglas: la máxima o la mínima de varios días sin estadística es ambigua (sección 17.2)
        no("sin_variable", "la temperatura de varios días pide decir promedio, máximo o mínimo")
    if ev.get("riegos") and p.var == "riego_mm" and "cuenta" not in kinds:
        no("conteo", "«riegos» en plural es el número de riegos y el marco no cuenta")
    faltan = partes_que_faltan(op, parts, ev)
    if faltan:
        no("partes", faltan)
    cambio = op == "diff" and parts[0].ent == parts[-1].ent
    if cambio and not ev["dice_cambio"] and (ev["est_media"] or ev["est_max"] or ev["est_min"]):
        no("cambio", "el marco es un cambio entre dos fechas y el texto pide una estadística de la ventana")
    # en varias partes, «máxima y mínima» sin repetir «temperatura» son la temperatura máxima y la mínima
    if ev["dice_max"] and not (kinds & {"max", "fecha_max"} or op == "argmax" or p.kind in ("modelo", "verif") or
                               (op == "varias" and "tmax" in vars_marco)):
        no("maximo", "el texto dice máximo y el marco no tiene máximo")
    if ev["dice_min"] and not (kinds & {"min"} or op == "argmin" or p.kind in ("modelo", "verif") or
                               (op == "varias" and "tmin" in vars_marco)):
        no("minimo", "el texto dice mínimo y el marco no tiene mínimo")
    if "fecha_max" in kinds and ev["dia_del_minimo"]:
        no("sentido", "el marco da la fecha del máximo y el texto pide la del mínimo")
    if op == "ratio" and ev["pide_diferencia"]:
        no("operacion", "el texto pide una diferencia y el marco es un cociente")
    if ev["unidad_ajena"]:
        no("unidad", "el texto pide %s y ninguna variable del esquema tiene esa unidad" % ", ".join(ev["unidad_ajena"]))
    if ev["dice_total"] and "suma" not in kinds and not (kinds & {"cuenta", "modelo", "verif"}) and \
            not (p.d0 == p.d1 and p.kind == "valor"):
        no("total", "el texto dice total y el marco no suma")
    if ev["dice_moda"] and "moda" not in kinds:
        no("frecuente", "el texto dice lo más frecuente y el marco no lo pide")
    if op in marco.RANKING and ((ev["sube"] and op == "argmin") or (ev["baja"] and op == "argmax")):
        no("sentido", "el ranking va contra el sentido del texto")
    # identificadores
    nombrados = set(ev["lotes"]) | {A.estaciones[e] for e in ev["estaciones"]}
    if ents and not nombrados and not ev["sectores"] and not ev["grupo"] and not de_la_granja:
        no("nombrados", "el marco trae un lote y el texto no nombra ninguno")
    if de_la_granja and nombrados:
        no("nombrados", "el ranking es de toda la granja y el texto nombra un lote")
    if grupos:
        conj = grupos[0][1]
        agg = grupos[0][0]
        if nombrados:
            no("nombrados", "el marco es de toda la granja y el texto nombra un lote o una estación")
        if conj not in G.CONJUNTOS and ev["sectores"] != [conj]:
            no("nombrados", "el marco es de un sector que el texto no nombra")
        if ev["sectores"] and conj != ev["sectores"][0]:
            no("nombrados", "el texto nombra un sector y el marco no es de ese sector")
        if ev["grupo"] and conj not in ("centrales", "estaciones"):
            no("nombrados", "el texto pide los lotes con estaciones y el marco no")
        if ev["pide_tabla"] != (agg == "tabla"):
            no("tabla", "el texto pide un valor por lote y el marco no, o al revés")
        if ev["pide_estaciones"] and conj != "estaciones" and agg not in ("tabla", "estados"):
            no("estaciones", "el texto pide las estaciones y el marco es por lote")
        if ev["con_alerta"] and conj != "alerta" and p.var != "modelo:alerta":
            no("alerta", "el texto pide los lotes con alerta y el marco no")
        if conj == "alerta" and not ev["dice_alerta"]:
            no("alerta", "el marco es de los lotes con alerta y el texto no habla de alertas")
        if ev["cuantos_lotes"] and agg not in ("cuantos", "rango", "estados"):
            no("conteo", "el texto pide cuántos lotes y el marco no los cuenta")
        if ev["pide_lista"] and agg != "tabla":
            no("lista", "el texto pide una lista de lotes")
        # una estadística nombrada vale para los dos niveles (sección 16.1): el resumen entre unidades es una de las
        # que dice el texto (el total de un conteo también)
        dichas = {k for k, f in (("media", ev["dice_media"]), ("max", ev["dice_max"]), ("min", ev["dice_min"]),
                                 ("suma", ev["dice_total"])) if f}
        if agg in G.NUMERICOS and dichas and agg not in dichas and not (agg == "suma" and "cuenta" in kinds):
            no("resumen", "el resumen entre lotes no es la estadística que dice el texto")
        unidad = p.kind
        if len(dichas) == 1 and not ev["agg_media"] and unidad in G.NUMERICOS and unidad not in dichas and not un_dato:
            no("resumen", "el texto dice una sola estadística y la de cada lote es otra")
    if ents and nombrados and not nombrados <= set(ents) and not ev["sectores"] and not ev["grupo"]:
        no("nombrados", "el texto nombra un lote que el marco no trae")
    if ents and nombrados and not set(ents) <= nombrados and not ev["sectores"] and not ev["grupo"]:
        no("nombrados", "el marco trae un lote que el texto no nombra")
    if ev["estaciones"] and len(ev["estaciones"]) == 1 and p.est != ev["estaciones"][0] and p.kind != "verif":
        no("nombrados", "el texto nombra una estación que el marco no trae")
    if any(q.est and q.est not in ev["estaciones"] for q in parts):
        no("nombrados", "el marco trae una estación que el texto no nombra")
    if (ents or de_la_granja) and not grupos and ev["pide_tabla"]:
        no("tabla", "el texto pide un valor por lote y el marco no")
    if ev["sectores"] and op in marco.RANKING and len(ev["sectores"]) == 1:
        sec = {x for x in A.lotes if A.sector[x] == ev["sectores"][0]}
        if set(ents) != sec:
            no("nombrados", "el ranking no es el del sector nombrado")
    if ev["codigos"] and not any(q.var == "modelo:" + c for q in parts for c in ev["codigos"]):
        no("codigo", "el texto escribe el nombre de un modelo y el marco no lo trae")
    if ev["nombre_modelo"] and "modelo:" + ev["nombre_modelo"] not in vars_marco:
        no("modelo", "el texto pide la salida del modelo %s y el marco no la trae" % ev["nombre_modelo"])
    cat = [v for v in ev["variables"] if v in VAR]
    pt = ev.get("partes")
    if op == "varias" and pt and pt[0] == "varias" and all(pt[1]):
        # en varias partes la lectura de cada pedazo resuelve la elipsis («la radiación promedio y la máxima»: la
        # máxima es de la radiación)
        cat = list(dict.fromkeys(q.var for m in pt[1] for q in m[1] if q.var in VAR))
    en_marco = set(vars_marco)
    if p.kind == "verif" and p.var in VAR and VAR[p.var].grupo in ("s2", "s1"):
        # una verificación del satélite puede nombrar el dato de campo contra el que se compara
        en_marco |= {v for v in cat if VAR[v].grupo == "encuesta"}
    if cat and not ev["modelo"] and not marco.es_modelo(p.var) and not set(cat) <= en_marco:
        no("variable", "el texto nombra %s y el marco usa %s" % (", ".join(cat), p.var))
    # lo que el texto no dice no se adivina
    if marco.es_modelo(p.var) and not ev["pide_modelo"]:
        no("pide_modelo", "el marco es la salida de un modelo y el texto no pide ningún modelo")
    if marco.es_modelo(p.var) and ev["modelo_ambiguo"]:
        no("ambiguo", "el texto pide un modelo sin decir cuál (corte visto o estimado, pronóstico sin horizonte)")
    if ev["radar_sin_polarizacion"] and any(q.var in ("vv_db", "vh_db") for q in parts):
        no("ambiguo", "el texto pide el radar sin decir VV o VH")
    if not cat and not ev["pide_modelo"]:
        no("sin_variable", "el texto no nombra ninguna variable del esquema ni pide un modelo")
    return out


def partes_que_faltan(op, parts, ev):
    """Completitud (sección 18): las partes que pide el texto contra las que trae el marco. Las partes del texto
    salen de partir la pregunta («máximo y mínimo», «en marzo y en abril», «y qué día», «NDVI y NDMI», «de la
    semana pasada a esta» con un verbo de cambio) y leer cada pedazo con las reglas. Devuelve la razón en español
    o None si el marco las trae todas."""
    pt = ev.get("partes")
    if not pt:
        return None
    modo, marcos = pt
    pedidas = list(dict.fromkeys(None if m is None else (m[0], tuple(m[1])) for m in marcos))
    if len(pedidas) < 2:
        return None
    if modo == "cambio":
        if op != "diff" or parts[0].ent != parts[1].ent or (parts[0].d0, parts[0].d1) == (parts[1].d0, parts[1].d1):
            return "la pregunta pide comparar dos periodos y el marco trae uno"
        return None
    n = len(parts) if op == "varias" else 1
    if n < len(pedidas):
        return "la pregunta pide %d partes y el marco trae %d" % (len(pedidas), n)
    return None


# ----------------------------------------------------------------------
def combinar(checker, text, today, key_reglas, key_llm):
    """(clave del consenso o None, estado, detalle). Ver la política en el encabezado. Además, si el texto nombra un
    lote o una estación que no existen, no hay respuesta (sin lote, la pregunta se leería de toda la granja)."""
    k, estado, det = _combinar(checker, text, today, key_reglas, key_llm)
    if k is not None:
        ev = checker.evidence(text, today)
        if ev.get("desconocido"):
            return None, estado, dict(det, desconocido=True)
        if ev.get("vago"):
            return None, estado, dict(det, vago=True)
        if ev.get("unidad_ajena"):
            return None, estado, dict(det, unidad=ev["unidad_ajena"])
        op, parts = marco.desde_clave(k, checker.A.S)
        falta = partes_que_faltan(op, parts, ev)
        if falta:
            return None, estado, dict(det, incompleto=falta)    # no se contesta a medias (sección 18)
    return k, estado, det


def _combinar(checker, text, today, key_reglas, key_llm):
    if key_reglas and key_reglas == key_llm:
        return key_reglas, ACUERDO, {}
    if bool(key_reglas) != bool(key_llm):
        k = key_reglas or key_llm
        estado = SOLO_REGLAS if key_reglas else SOLO_LLM
        r = checker.reasons(k, checker.evidence(text, today))
        return (None if r else k), estado, {"contra": [x for x, _ in r]}
    if not key_reglas:
        return None, NINGUNO, {}
    k, det = cc.by_checks(checker, text, today, key_reglas, key_llm)
    det = {"contra_reglas": det["contra_reglas"], "contra_llm": det["contra_qwen3"]}
    if k is None:
        return None, DESACUERDO, det
    det["gana"] = "reglas" if k == 0 else "llm"
    return (key_reglas, key_llm)[k], DESACUERDO, det


# ----------------------------------------------------------------------
# función de entrada única (la usa la app)
# ----------------------------------------------------------------------
def _elegido():
    """El modelo del analizador que eligió la medición de diseño (results/granja/analizador.json). Se puede forzar
    con GRANJA_LLM_ANALIZADOR (qwen17, qwen4 o reglas, que deja solo las reglas)."""
    if os.environ.get("GRANJA_LLM_ANALIZADOR"):
        return os.environ["GRANJA_LLM_ANALIZADOR"]
    import json
    ruta = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "granja",
                        "analizador.json")
    try:
        with open(ruta, encoding="utf8") as f:
            return json.load(f).get("llm_elegido") or "qwen17"
    except (OSError, ValueError):
        return "qwen17"
_RUTA_LMSTUDIO = os.path.expanduser("~/.lmstudio/models/mlx-community/Qwen3-4B-Instruct-2507-4bit")
RUTA_4B = os.environ.get("QWEN4B") or (_RUTA_LMSTUDIO if os.path.isdir(_RUTA_LMSTUDIO) else
                                       "mlx-community/Qwen3-4B-Instruct-2507-4bit")
_SISTEMA = {}


def _sistema(llm_analizador=None):
    """Arma una sola vez el motor, las reglas, el analizador con modelo y el modelo que responde."""
    cual = llm_analizador or _elegido()
    if cual in _SISTEMA:
        return _SISTEMA[cual]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from ctxopt import llm
    from . import seleccion
    from .analizador_llm import AnalizadorLLM
    M = seleccion.abrir()
    A = Analizador.desde_motor(M)
    responde = _SISTEMA.get("_responde") or llm.MLXModel()
    _SISTEMA["_responde"] = responde
    if cual == "qwen17":
        P = AnalizadorLLM(responde, A, pensar=True)
    elif cual == "qwen4":
        from ctxopt.confidence import LocalModel
        P = AnalizadorLLM(LocalModel(RUTA_4B), A, pensar=False)
    else:
        P = None
    _SISTEMA[cual] = (M, A, P, responde, Checker(A))
    return _SISTEMA[cual]


def responder(texto, hoy=None, llm_analizador=None, max_tokens=120):
    """
    Responde una pregunta libre sobre la granja, de punta a punta.

    texto   la pregunta en español
    hoy     fecha de consulta AAAA-MM-DD (para «ayer», «la semana pasada»...), o None. Sin fecha, los
            analizadores usan el último día del registro, como el programa del rancho («la última encuesta», «el
            pronóstico» y «esta semana» se cuentan desde ahí). El prompt del modelo que responde lleva el `hoy` que
            se pasó.

    Una pregunta sin lote es de toda la granja (sección 16 de docs/diseno_granja.md): un ranking de los lotes con
    dato, un resumen entre lotes o entre estaciones, un valor por lote, el resumen de la salida de un modelo o el
    conteo de lotes por estado de verificación. La línea de cálculo dice qué se calculó.

    Devuelve un dict:
      marco          {"op", "partes", "clave"} del consenso, o None si el sistema se abstiene
      consenso       {"estado": acuerdo | solo_reglas | solo_llm | desacuerdo | ninguno, "responde": bool,
                      "reglas": clave o None, "llm": clave o None, "por_que_reglas", "por_que_llm", "detalle"}
      contexto       {"texto", "tokens", "B", "nivel"}: lo que eligió la DP por niveles
      respuesta_llm  {"texto", "leida"}: lo que contestó Qwen3-1.7B y lo que se leyó
      respuesta_final  la respuesta después del verificador (o None)
      verificacion   {"estado", "nivel", "manda", "texto", "partes": [evidencia por parte]}
      procedencia    {"eslabon_debil", "por_parte"}: del grafo de dependencias (granja/grafo.py)
      abstencion     razón en español si no hay respuesta, o None
      alcance        {"nivel": "lote" | "granja", "calculo": lo que se calculó (la línea de cálculo sin el valor)}
    """
    from ctxopt import llm
    from . import respuesta
    M, A, P, modelo, C = _sistema(llm_analizador)
    hy = hoy or A.S[-1]
    rr = A.analizar(texto, hy)
    rl = P.analizar(texto, hy) if P is not None else None
    k_l = rl.clave if rl is not None else None
    k, estado, det = combinar(C, texto, hy, rr.clave, k_l)
    out = {"marco": None, "consenso": {"estado": estado, "responde": k is not None, "reglas": rr.clave, "llm": k_l,
                                       "por_que_reglas": rr.por_que, "por_que_llm": rl.por_que if rl else None,
                                       "detalle": det},
           "contexto": None, "respuesta_llm": None, "respuesta_final": None, "verificacion": None,
           "procedencia": None, "abstencion": None, "alcance": None}
    if k is None and det.get("desconocido"):
        out["abstencion"] = "la pregunta nombra un lote o una estación que no existe en la granja"
        return out
    if k is None and det.get("incompleto"):
        out["abstencion"] = "no puedo contestar todas las partes de la pregunta: %s" % det["incompleto"]
        return out
    if k is None and det.get("unidad"):
        out["abstencion"] = "la pregunta pide %s y la granja no tiene datos en esa unidad" % ", ".join(det["unidad"])
        return out
    if k is None and det.get("vago"):
        out["abstencion"] = "la pregunta pide un periodo vago o lo que falta para algo, y eso no se puede calcular"
        return out
    if k is None:
        out["abstencion"] = {NINGUNO: "no entendí la pregunta: %s" % (rr.por_que or (rl.por_que if rl else "")),
                             DESACUERDO: "los dos analizadores leen cosas distintas y nada decide",
                             SOLO_REGLAS: "la única lectura no pasa las comprobaciones",
                             SOLO_LLM: "la única lectura no pasa las comprobaciones"}.get(estado, "sin marco")
        return out
    op, parts = marco.desde_clave(k, A.S)
    q = marco.pregunta(op, parts, texto, fichas=A.fichas)
    out["marco"] = {"op": op, "partes": [p.__dict__ for p in parts], "clave": k, "tipo_respuesta": q.kind}
    sel = M.select_stepped(q)
    out["contexto"] = {"texto": sel["text"], "tokens": int(sel["tokens"]), "B": sel.get("B"),
                       "nivel": sel.get("level")}
    granja = op == "varias" or any(G.es_grupo(p.ent) for p in parts) or (
        op in marco.RANKING and set(p.ent for p in parts) == set(A.lotes_de(parts[0].var)))
    lineas = [x for x in sel["text"].splitlines() if x.startswith("Cálculo")]
    out["alcance"] = {"nivel": "granja" if granja else "lote",
                      "calculo": lineas[-1].split(" = ")[0][len("Cálculo: "):] if lineas else None}
    if granja and sel.get("tool_answer") is None:
        # toda la granja sin datos en la ventana: no hay respuesta que dar (el modelo no inventa una)
        out["abstencion"] = "no hay datos para calcular eso en la ventana que pide la pregunta"
        return out
    if not sel["text"].strip() or (sel.get("tool_answer") is None and not lineas and not any(
            x.strip() and not x.startswith("#") for x in sel["text"].splitlines())):
        # un lote sin ningún dato en la ventana (por ejemplo, un día sin escena): con el contexto vacío el modelo
        # inventaría un número, así que se calla
        out["abstencion"] = "no hay datos de eso en la fecha que pide la pregunta"
        return out
    prompt = llm.build_prompt(sel["text"], q, tool=True, today=hoy)
    o = modelo.complete(prompt, temperature=0.0, seed=0, max_tokens=max_tokens)
    lotes = [str(x) for x in M.datos.lotes.lote]
    pred = respuesta.leer(o["text"], q, lotes)
    vs = M.verificaciones(q)
    fin = respuesta.final(pred, sel, vs)
    modelo.mx.clear_cache()
    out["respuesta_llm"] = {"texto": o["text"], "leida": pred}
    out["respuesta_final"] = fin["respuesta"]
    out["verificacion"] = {"estado": fin["estado"], "nivel": fin.get("nivel"), "manda": fin.get("manda"),
                           "texto": fin.get("texto"), "partes": [None if v is None else v.a_dict() for v in vs]}
    es = fin.get("eslabon_debil")
    out["procedencia"] = {"eslabon_debil": es,
                          "por_parte": [None if v is None else v.evidencia.get("procedencia") for v in vs]}
    return out
