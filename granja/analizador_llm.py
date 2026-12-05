# -*- coding: utf-8 -*-
"""
Analizador de preguntas libres del dominio granja con un modelo de lenguaje local y decodificación restringida.

Reusa la maquinaria de ctxopt.llmparse.ConstrainedLLMParser sin editarla: la búsqueda de costo uniforme sobre el
trie de tokens de los candidatos (trie_best, dentro de _choose) y la caché KV del prefijo fijo (_reuse_prefix).
Cambian el esquema, el prompt y los ejemplos. No hay LoRA: el modelo se usa tal cual.

El modelo no escribe JSON libre. El programa escribe el esqueleto
  {"tipo": ..., "variable": ..., "lotes": [...], "estacion": ..., "estadistica": ...}
y en cada campo el modelo elige, por log-probabilidad, uno de los valores que el esquema permite dado lo ya
elegido (un cambio es de una variable de Sentinel-2 o de Sentinel-1; el clima es de la granja; una estación es de
la encuesta y de su lote; la estadística es una de las que admite la variable).

Lo que no decide el modelo (lo comparte con las reglas, granja/analizador.py): las fechas (ventana, días sueltos y
horizonte de un pronóstico) y los identificadores escritos en el texto (lotes, estaciones, sectores).

Restricciones por evidencia del texto. Todas son definiciones del esquema, y experiments/granja_analizador.py
comprueba que ninguna excluye un marco de referencia de diseño:
  estación    una estación del marco es una que el texto nombra;
  lotes       un lote del marco es un lote que el texto nombra, o el de la estación que nombra. Sin lote ni
              estación nombrados solo quedan el clima de la granja y el ranking de un sector o grupo nombrado;
  ranking     necesita al menos dos lotes: un sector, los lotes con estaciones o dos lotes nombrados;
  diferencia  necesita dos lotes nombrados;
  cambio      necesita dos días sueltos en el texto;
  código      un nombre de modelo escrito tal cual («pronostico_ndvi_14d») es la variable;
  horizonte   un pronóstico con horizonte escrito en el texto es el modelo de ese horizonte.
"""
import re
import unicodedata

from ctxopt.llmparse import ConstrainedLLMParser

from . import grupo as G
from . import marco
from .analizador import (ALERTA, DOMINIO, EST_MAX, EST_MIN, MEDIA, PRONOSTICO, RANK, SUMA, TABLA, VERIF, Ambigua,
                         Analizador, Resultado, conocida, horizonte, puntos, ventana)
from .catalogo import VAR, VARIABLES, kinds
from .preguntas import CLIMA, Parte

TIPOS = ["valor", "diferencia", "cambio", "cociente", "mayor", "menor", "modelo", "verificacion"]
STAT_ES = {"valor": "valor", "media": "promedio", "max": "maximo", "min": "minimo", "suma": "total",
           "fecha_max": "fecha_del_maximo", "cuenta": "conteo", "moda": "mas_frecuente"}
ES_STAT = {v: k for k, v in STAT_ES.items()}
SIN_ESTACION = "ninguna"
GRANJA = "granja"
# toda la granja (sección 16): conjuntos que puede llevar "lotes" y resúmenes entre unidades
TODOS, ESTACIONES, CON_ALERTA = "todos", "estaciones", "con alerta"
RES_ES = {"media": "promedio", "max": "maximo", "min": "minimo", "suma": "total", "cuantos": "cuantos",
          "moda": "mas_frecuente", "tabla": "por_lote", "rango": "primera_y_ultima", "estados": "por_estado"}
ES_RES = {v: k for k, v in RES_ES.items()}


def _desc_modelo(n, fichas):
    d = (fichas.get(n) or {}).get("descripcion", n)
    return d.split(". ")[0].rstrip(".")


# otras formas comunes de nombrar una variable o un modelo (conocimiento del oficio, no frases medidas)
OTRAS = {"lluvia": "precipitación, pp, mm de lluvia, agua que cayó", "et0": "ETo, evapotranspiración de referencia, "
         "demanda evaporativa", "gdd": "unidades calor, calor acumulado", "tmax": "máxima del día, las máximas, la "
         "temperatura más alta", "tmin": "mínima del día, las mínimas, la temperatura más baja",
         "radiacion": "energía solar",
         "riego_mm": "lámina, mm regados; contar riegos es conteo", "cobertura": "dosel, canopeo",
         "altura_cm": "qué tan altas las plantas", "n_hojas": "hojas liguladas", "etapa": "estadio",
         "suelo": "humedad del suelo anotada", "estres": "estrés que se ve en campo",
         "vv_db": "radar VV, retrodispersión VV", "vh_db": "radar VH, retrodispersión VH, polarización cruzada"}
OTRAS_MODELO = {"corte": "fecha de corte calculada con grados-día", "corte_visto": "fecha de corte que vio o detectó "
                "el satélite", "estres": "días que dura un periodo o racha de estrés hídrico del balance, desde su "
                "inicio", "balance_ks": "coeficiente de estrés Ks del balance", "balance_etc": "ETc, "
                "evapotranspiración del cultivo del balance", "etapa": "etapa semanal que da el modelo"}


def sistema(lotes, estaciones, sectores, modelos, fichas):
    vs = "; ".join("%s (%s%s)" % (v.name, v.desc, ", " + OTRAS[v.name] if v.name in OTRAS else "") for v in VARIABLES)
    ms = "; ".join("%s (%s)" % (n, OTRAS_MODELO.get(n) or _desc_modelo(n, fichas)) for n in modelos)
    por_lote = {}
    for e, l in sorted(estaciones.items()):
        por_lote.setdefault(l, []).append(e)
    est = "; ".join("%s en el lote %s" % (", ".join(es), l) for l, es in sorted(por_lote.items()))
    return (
        "Traduce la pregunta sobre una granja de maíz forrajero a un objeto JSON. Campos:\n"
        "tipo: valor (un dato de un lote o de la granja), diferencia (un lote menos otro en el mismo periodo), "
        "cambio (un lote entre dos fechas: valor final menos inicial), cociente (lluvia entre ET0), mayor o menor "
        "(qué lote tuvo el mayor o el menor valor), modelo (lo que da un modelo para un lote), verificacion (si el "
        "campo confirma un dato; la respuesta es un estado).\n"
        "variable: " + vs + ". En modelo y verificacion también los modelos: " + ms + ".\n"
        "lotes: " + ", ".join(lotes) + ", o granja para el clima. En mayor o menor también sector " +
        ", ".join(sectores) + " o centrales (los lotes con estaciones). Si la pregunta no nombra ningún lote es de "
        "toda la granja: todos (todos los lotes), estaciones (todas las estaciones de la encuesta), sector X, "
        "centrales o con alerta (los lotes con alerta del NDVI).\n"
        "estacion: " + est + ", o ninguna.\n"
        "estadistica: valor (un dato de una fecha), promedio, maximo, minimo, total (suma del periodo), "
        "fecha_del_maximo, conteo (días con lluvia, riegos, capturas con sí), mas_frecuente (categoría que más se "
        "anotó), o salida y estado en modelo y verificacion. Es la de cada lote o estación.\n"
        "resumen (solo de toda la granja): cómo se juntan los lotes o las estaciones: promedio, maximo, minimo, "
        "total, cuantos (cuántos lo tienen), mas_frecuente, por_lote (un valor por lote), primera_y_ultima (las "
        "fechas de un modelo y cuántos lotes) o por_estado (cuántos lotes en cada estado de verificación)."
    )


# ejemplos del prompt: escritos para el esquema, con lotes y fechas cualquiera (no salen de las preguntas medidas)
EJEMPLOS = [
    ("¿Qué NDVI tenía el lote C2 el 3 de agosto?", ["valor", "ndvi", ["C2"], SIN_ESTACION, "valor"]),
    ("NDMI medio de G5 en septiembre", ["valor", "ndmi", ["G5"], SIN_ESTACION, "promedio"]),
    ("¿Cuánto llovió en junio?", ["valor", "lluvia", [GRANJA], SIN_ESTACION, "total"]),
    ("¿Qué día de abril cayó más agua?", ["valor", "lluvia", [GRANJA], SIN_ESTACION, "fecha_del_maximo"]),
    ("¿Cuántos días llovió en julio?", ["valor", "lluvia", [GRANJA], SIN_ESTACION, "conteo"]),
    ("La temperatura mínima más baja de octubre", ["valor", "tmin", [GRANJA], SIN_ESTACION, "minimo"]),
    ("Lluvia entre evapotranspiración de referencia en agosto", ["cociente", "lluvia", [GRANJA], SIN_ESTACION,
                                                                 "total"]),
    ("VV del radar de H4 menos el de I1 el 12 de mayo", ["diferencia", "vv_db", ["H4", "I1"], SIN_ESTACION,
                                                         "valor"]),
    ("¿Cuánto subió el EVI de D3 de la escena del 2 de junio a la del 22 de junio?",
     ["cambio", "evi", ["D3"], SIN_ESTACION, "valor"]),
    ("¿Cuál lote del sector N2 tuvo el SAVI promedio más bajo en junio?",
     ["menor", "savi", ["sector N2"], SIN_ESTACION, "promedio"]),
    ("De los lotes con estación, ¿cuál tuvo el NDRE máximo más alto en agosto?",
     ["mayor", "ndre", ["centrales"], SIN_ESTACION, "maximo"]),
    ("¿Cuántas veces se anotó enfermedad en el lote F4 en agosto?",
     ["valor", "enfermedad", ["F4"], SIN_ESTACION, "conteo"]),
    ("Altura de planta en la estación C3 el 20 de julio", ["valor", "altura_cm", ["E4"], "C3", "valor"]),
    ("Etapa que más se anotó en F3 el 2 de septiembre", ["valor", "etapa", ["F3"], SIN_ESTACION, "mas_frecuente"]),
    ("¿Cuántos mm se regaron en G3 en mayo?", ["valor", "riego_mm", ["G3"], SIN_ESTACION, "total"]),
    ("¿Cuándo llega el lote B2 a VT según el modelo?", ["modelo", "etapa_vt", ["B2"], SIN_ESTACION, "salida"]),
    ("Pronóstico de NDVI a 7 días para H2 hecho el 6 de septiembre",
     ["modelo", "pronostico_ndvi_7d", ["H2"], SIN_ESTACION, "salida"]),
    ("Ks del balance del lote F3 el 1 de agosto", ["modelo", "balance_ks", ["F3"], SIN_ESTACION, "salida"]),
    ("¿Cuántos riegos le dieron a D2 en junio?", ["valor", "riego_mm", ["D2"], SIN_ESTACION, "conteo"]),
    ("¿En qué fecha tuvo su NDRE más alto el lote B3 en octubre?", ["valor", "ndre", ["B3"], SIN_ESTACION,
                                                                    "fecha_del_maximo"]),
    ("De H1, H2 y H3, ¿cuál tuvo el VH promedio más bajo en marzo?",
     ["menor", "vh_db", ["H1", "H2", "H3"], SIN_ESTACION, "promedio"]),
    ("¿Qué día detectó el satélite el corte de A3?", ["modelo", "corte_visto", ["A3"], SIN_ESTACION, "salida"]),
    ("¿Cuántos días duró la racha de estrés que marca el balance en F4 desde el 3 de agosto?",
     ["modelo", "estres", ["F4"], SIN_ESTACION, "salida"]),
    ("¿El campo respalda el EVI que dio el satélite para C1 el 5 de agosto?",
     ["verificacion", "evi", ["C1"], SIN_ESTACION, "estado"]),
    ("¿Lo que anotaron de acame en E4 el 9 de agosto lo confirma el satélite?",
     ["verificacion", "acame", ["E4"], SIN_ESTACION, "estado"]),
    # toda la granja (sección 16)
    ("¿Cómo andaba el SAVI de los lotes en promedio durante marzo?",
     ["valor", "savi", [TODOS], SIN_ESTACION, "promedio", "promedio"]),
    ("¿En cuántas estaciones anotaron senescencia en septiembre?",
     ["valor", "senescencia", [ESTACIONES], SIN_ESTACION, "conteo", "cuantos"]),
    ("¿Qué lote tuvo el EVI más bajo en mayo?", ["menor", "evi", [TODOS], SIN_ESTACION, "promedio"]),
    ("Total de riegos que vio el radar en la granja en mayo",
     ["modelo", "riego_radar", [TODOS], SIN_ESTACION, "conteo", "total"]),
    ("¿Cuándo llegan los lotes a V6 según el modelo? La primera y la última",
     ["modelo", "etapa_v6", [TODOS], SIN_ESTACION, "salida", "primera_y_ultima"]),
    ("NDMI de cada lote en la escena del 3 de abril", ["valor", "ndmi", [TODOS], SIN_ESTACION, "valor", "por_lote"]),
    ("¿En cuántos lotes el campo respalda el NDVI de agosto?",
     ["verificacion", "ndvi", [TODOS], SIN_ESTACION, "estado", "por_estado"]),
    ("Altura media de las plantas en la captura del 9 de septiembre",
     ["valor", "altura_cm", [ESTACIONES], SIN_ESTACION, "valor", "promedio"]),
    ("¿Cuánto subió el EVI promedio de la granja de la escena del 5 de marzo a la del 10 de abril?",
     ["cambio", "evi", [TODOS], SIN_ESTACION, "valor", "promedio"]),
    ("¿Hubo plaga o clorosis en alguna estación en agosto?",
     ["valor", "clorosis+plaga", [ESTACIONES], SIN_ESTACION, "conteo", "cuantos"]),
    ("Pronóstico de NDMI a 7 días para los lotes con alerta, hecho el 7 de junio",
     ["modelo", "pronostico_ndmi_7d", [CON_ALERTA], SIN_ESTACION, "salida", "promedio"]),
    ("Ks más bajo de los lotes con balance del 1 al 6 de septiembre",
     ["modelo", "balance_ks", [TODOS], SIN_ESTACION, "minimo", "minimo"]),
    ("¿En cuántos lotes saltó alguna alerta del NDVI en abril?",
     ["modelo", "alerta", [TODOS], SIN_ESTACION, "conteo", "cuantos"]),
]


def _js(tipo, var, lotes, est, stat, resumen=None):
    return '{"tipo": "%s", "variable": "%s", "lotes": [%s], "estacion": "%s", "estadistica": "%s"%s}' % (
        tipo, var, ", ".join('"%s"' % x for x in lotes), est, stat,
        ', "resumen": "%s"' % resumen if resumen else "")


def _plano(w):
    return "".join(c for c in unicodedata.normalize("NFKD", w.lower()) if not unicodedata.combining(c))


def corrige_original(texto):
    """Errores de dedo corregidos en el texto original, sin normalizarlo (respeta acentos, mayúsculas, números e
    identificadores): cada palabra desconocida pasa a la única del vocabulario de la granja a distancia 1 (2 desde 8
    letras), como en las reglas. Es lo único de las reglas que entra al texto que ve el modelo."""
    from .analizador import cercana

    def fix(m):
        w = m.group(0)
        k = _plano(w)
        if len(k) < 4 or conocida(k) or any(c.isdigit() for c in w) or any(c.isupper() for c in w[1:]):
            return w
        c = cercana(k, 1 if len(k) < 8 else 2, same_len=len(k) >= 5, destinos=DOMINIO)
        if c is None:
            return w
        return c[0].upper() + c[1:] if w[0].isupper() else c
    return re.sub(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+(?![0-9_])", fix, texto)


class AnalizadorLLM(ConstrainedLLMParser):
    """
    model: objeto con .model, .tok y .mx de mlx-lm (ctxopt.llm.MLXModel o ctxopt.confidence.LocalModel).
    reglas: granja.analizador.Analizador (de ahí salen los identificadores y las fechas).
    pensar: True para los Qwen3 híbridos (cierra el bloque de razonamiento vacío), False para un Instruct.
    """

    def __init__(self, model, reglas, pensar=True, evidencia=True):
        super().__init__(model, reglas.S, few_shot=True)
        self.R = reglas
        self.cal = reglas.cal
        self.pensar = pensar
        self.evidencia = evidencia
        cola = "<think>\n\n</think>\n\n" if pensar else ""
        head = "<|im_start|>system\n%s<|im_end|>\n" % sistema(reglas.lotes, reglas.estaciones, reglas.sectores,
                                                             reglas.modelos, reglas.fichas)
        for q, a in EJEMPLOS:
            head += "<|im_start|>user\nPregunta: %s<|im_end|>\n<|im_start|>assistant\n%s%s<|im_end|>\n" % (
                q, cola, _js(*a))
        self.head = head
        self.cola = cola

    def prompt(self, text):
        return self.head + "<|im_start|>user\nPregunta: %s<|im_end|>\n<|im_start|>assistant\n%s" % (text, self.cola)

    # -- restricciones del esquema dada la evidencia ------------------------------
    def opciones(self, ev):
        """Valores permitidos por evidencia (ver el encabezado). ev: lo que devuelve self.evidencia_texto."""
        R = self.R
        lotes = list(dict.fromkeys(ev["lotes"] + [R.estaciones[e] for e in ev["estaciones"]]))
        tipos = list(TIPOS)
        granja = not lotes                       # sin lote ni estación: toda la granja (o un sector o el grupo)
        if self.evidencia:
            if len(lotes) == 1 and not ev["sectores"] and not ev["grupo"]:
                tipos = [x for x in tipos if x not in ("mayor", "menor")]
            if not ev["pide_lote"] and len(set(ev["lotes"])) < 3:
                tipos = [x for x in tipos if x not in ("mayor", "menor")]      # un ranking responde qué lote
            if not ev["pide_verificar"]:
                tipos = [x for x in tipos if x != "verificacion"]          # una verificación la pide el texto
            if not ev["pide_modelo"]:
                tipos = [x for x in tipos if x != "modelo"]                # la salida de un modelo la pide el texto
            if len(set(ev["lotes"])) < 2:
                tipos = [x for x in tipos if x != "diferencia"]
            if len(ev["puntos"]) < 2:
                tipos = [x for x in tipos if x != "cambio"]
            if ev["codigos"]:
                tipos = [x for x in tipos if x in ("modelo", "verificacion")]
            if len(set(ev["lotes"])) >= 2:
                # dos o más lotes nombrados: no es una pregunta de un solo lote
                tipos = [x for x in tipos if x not in ("valor", "cambio", "modelo", "verificacion")]
            win = ev["ventana"]
            if not granja and (win is None or win[0] != win[1]):
                tipos = [x for x in tipos if x != "verificacion"]          # la de un lote es de un día
            if win is None:
                tipos = [x for x in tipos if x in ("modelo", "cambio") or (granja and x == "verificacion")]
        return {"tipos": tipos, "lotes": lotes if (self.evidencia and lotes) else list(R.lotes),
                "nombrados": bool(lotes), "granja": granja}

    EVENTOS = ("riego_radar", "alerta")
    VENTANA = ("riego_radar", "alerta", "balance_ks", "balance_etc")

    def modelos_por_fecha(self, ev, nombres, granja=False):
        """Con un día en el texto, los modelos con fecha; con varios días, los que se resumen en una ventana; sin
        fecha, los que no la llevan (y, de toda la granja, el pronóstico y las alertas a la fecha de consulta)."""
        if not self.evidencia:
            return nombres
        win = ev["ventana"]
        if win is not None and win[0] != win[1]:
            out = [n for n in nombres if n in self.VENTANA]
        elif win is not None:
            out = [n for n in nombres if self._con_fecha(n)]
        else:
            out = [n for n in nombres if not self._con_fecha(n) or (granja and (n.startswith("pronostico") or
                                                                              n == "alerta"))]
        return out or nombres

    def _con_fecha(self, nombre):
        return not (nombre in ("corte", "corte_visto", "etapa_v6", "etapa_vt") or (
            marco.respuesta_fecha(nombre, self.R.fichas) and not nombre.startswith("pronostico")))

    def evidencia_texto(self, text, hoy):
        R = self.R
        t, lotes, ests, secs, grupo = R.prepara(text)
        codigos = R.modelo_codigo(t)
        es_pron = re.search(PRONOSTICO, t) is not None or any(c.startswith("pronostico") for c in codigos)
        h, tf = horizonte(t) if es_pron else (None, t)
        win = ventana(tf, self.cal, hoy)
        if win is None:
            win = R.ultima_encuesta(tf, hoy)
        vs, resto = R.variables(t)
        verif = re.search(VERIF, t) is not None
        from .consenso import PIDE_MODELO
        return {"pide_lote": re.search(RANK, resto) is not None and not verif, "pide_verificar": verif,
                "pide_modelo": re.search(PIDE_MODELO, t) is not None or bool(codigos),
                "estadistica_dicha": any(re.search(x, resto) for x in (MEDIA, EST_MAX, EST_MIN, SUMA)),
                "pide_tabla": re.search(TABLA, t) is not None,
                "lotes": lotes, "estaciones": list(dict.fromkeys(ests)), "sectores": list(dict.fromkeys(secs)),
                "grupo": grupo, "codigos": codigos, "horizonte": h, "ventana": win,
                "puntos": puntos(tf, self.cal, hoy), "variables": list(dict.fromkeys(v for _, v in vs)),
                "dice_alerta": re.search(ALERTA, t) is not None,
                "hoy": R.S.index(hoy) if hoy in R.S else len(R.S) - 1}

    # -- análisis ---------------------------------------------------------------
    def analizar(self, text, hoy=None):
        r = Resultado()
        try:
            r.marco = self._parse(text, hoy, r)
        except Ambigua:
            r.marco, r.por_que = None, "fecha ambigua: el mes cae dos veces en el periodo de datos"
        if r.marco is not None:
            op, parts = marco.normaliza(*r.marco)
            R = self.R
            malo = marco.invalido(op, parts, lotes=R.lotes, nd=len(R.S), estaciones=R.estaciones,
                                  modelos=R.modelos or None, sectores=R.sectores)
            if malo:
                r.marco, r.por_que = None, "marco inválido: " + malo[0]
            else:
                r.marco, r.clave = (op, parts), marco.clave(op, parts, R.S)
        self.mx.clear_cache()
        return r

    def _grupos(self, ev, var, tipo):
        """Conjuntos que puede llevar "lotes" en una pregunta de toda la granja."""
        if ev["sectores"]:
            return ["sector %s" % x for x in ev["sectores"]]
        enc = var in VAR and VAR[var].grupo == "encuesta"
        if enc and tipo == "valor" and self.evidencia:
            # la encuesta se resume entre estaciones; un valor por lote es de los lotes con estaciones
            return ([TODOS, "centrales"] if ev["grupo"] else [TODOS]) if ev["pide_tabla"] else [ESTACIONES]
        if ev["grupo"]:
            return ["centrales"] + ([ESTACIONES] if enc else [])
        out = [ESTACIONES, TODOS] if enc and tipo == "valor" else [TODOS]
        if tipo == "modelo" and ev["dice_alerta"] and var.startswith("pronostico"):
            out.append(CON_ALERTA)
        return out

    def _resumenes(self, var, tipo, stat, ev=None):
        """Resúmenes posibles entre unidades dado lo ya elegido. Un valor por lote solo si el texto lo pide."""
        out = self._resumenes_esquema(var, tipo, stat)
        if ev is None or not self.evidencia:
            return out
        tabla = [x for x in out if x == "por_lote"]
        return (tabla or out) if ev["pide_tabla"] else ([x for x in out if x != "por_lote"] or out)

    def _resumenes_esquema(self, var, tipo, stat):
        if tipo == "verificacion":
            return ["por_estado", "por_lote"]
        if tipo == "cambio":
            return ["promedio", "maximo", "minimo"]
        if tipo == "modelo":
            if var in G.MODELOS_FECHA:
                return ["primera_y_ultima", "por_lote"]
            if stat == "conteo":
                return ["total", "cuantos", "por_lote"]
            if var == "alerta":
                return ["cuantos"]
            return ["promedio", "maximo", "minimo", "por_lote"]
        v = VAR[var]
        if v.tipo == "bool":
            return ["cuantos", "por_lote"]
        if v.tipo == "cat":
            return ["mas_frecuente", "por_lote"]
        out = ["promedio", "maximo", "minimo", "total", "por_lote"]
        return out + (["cuantos"] if stat == "conteo" else [])

    def _parse(self, text, hoy, r):
        R = self.R
        ev = self.evidencia_texto(text, hoy)
        r.evidencia = ev
        op_ = self.opciones(ev)
        if not op_["tipos"]:
            r.por_que = "el texto no deja ninguna lectura del esquema (sin lote, sin fecha o sin grupo)"
            return None
        granja = op_["granja"]
        ids = self._encode(self.prompt(corrige_original(text)))
        self._last_lp = None
        c = self._reuse_prefix(ids)
        self._feed(ids[c:])
        self.gen = '{"tipo": "'
        self.gen_ids = self._encode(self.gen)
        self._feed(self.gen_ids)
        tipo = self._choose("", ['%s", "variable": "' % x for x in op_["tipos"]]).split('"')[0]
        # variable
        win = ev["ventana"]
        if tipo == "cociente":
            cands = ["lluvia"]
        elif tipo == "cambio":
            cands = [v.name for v in VARIABLES if v.grupo in ("s2", "s1")]
        elif tipo in ("diferencia", "mayor", "menor"):
            cands = [v.name for v in VARIABLES if v.tipo == "num" and v.grupo != "clima"]
        elif tipo == "modelo":
            cands = self.modelos_por_fecha(ev, list(R.modelos), granja)
        elif tipo == "verificacion":
            cands = [v.name for v in VARIABLES] + ["modelo:%s" % n for n in R.modelos]
        else:
            cands = [v.name for v in VARIABLES]
        if self.evidencia and granja and tipo in ("valor", "verificacion") and (win is None or win[0] == win[1]) \
                and tipo == "verificacion":
            pass
        if self.evidencia and not op_["nombrados"] and not granja and tipo in ("valor", "verificacion"):
            cands = [x for x in cands if x in VAR and VAR[x].grupo == "clima"]
        if tipo == "valor" and granja and self.evidencia:
            enc = [x for x in ev["variables"] if VAR[x].grupo == "encuesta"]
            if len(enc) >= 2 and len(enc) == len(ev["variables"]) and len({VAR[x].tipo for x in enc}) == 1:
                cands = ["+".join(sorted(enc))]                      # dos datos de la encuesta: una respuesta por dato
        if ev["codigos"] and self.evidencia:
            pref = "" if tipo == "modelo" else "modelo:"
            cands = [pref + n for n in ev["codigos"]]
        if tipo in ("modelo", "verificacion") and ev["horizonte"] is not None and self.evidencia:
            # el horizonte escrito decide entre los pronósticos (el nombre del modelo lo lleva)
            cands = [x for x in cands if not x.split(":")[-1].startswith("pronostico")
                     or marco.horizonte(x.split(":")[-1]) == ev["horizonte"]]
        var = self._choose("", ['%s", "lotes": [' % x for x in cands]).split('"')[0]
        varias = "+" in var
        clima = var in VAR and VAR[var].grupo == "clima"
        # lotes
        lotes = None
        if tipo == "cociente" or (clima and tipo in ("valor", "verificacion")):
            lotes = [GRANJA]
            self._choose("", ['"%s"], "estacion": "' % GRANJA])
        elif tipo == "diferencia":
            pool = op_["lotes"]
            a = self._choose("", ['"%s", ' % x for x in pool])
            a = a.split('"')[1]
            b = self._choose("", ['"%s"], "estacion": "' % x for x in pool if x != a] or
                             ['"%s"], "estacion": "' % x for x in R.lotes if x != a])
            lotes = [a, b.split('"')[1]]
        elif tipo in ("mayor", "menor"):
            grupos = ["sector %s" % s_ for s_ in (ev["sectores"] or R.sectores)] + ["centrales"]
            if self.evidencia and (ev["sectores"] or ev["grupo"]):
                grupos = ["sector %s" % s_ for s_ in ev["sectores"]] + (["centrales"] if ev["grupo"] else [])
            elif self.evidencia and len(op_["lotes"]) >= 2 and op_["nombrados"]:
                grupos = []                       # el texto nombra los lotes: el ranking es entre ellos
            elif self.evidencia and granja:
                grupos = [TODOS]                  # sin lote: toda la granja
            lista = op_["lotes"] if len(op_["lotes"]) >= 2 and op_["nombrados"] else []
            cands = ['"%s"], "estacion": "' % g for g in grupos] + ['"%s", ' % x for x in lista]
            first = self._choose("", cands)
            if first.endswith('"estacion": "'):
                lotes = [first.split('"')[1]]
            else:
                lotes = [first.split('"')[1]]
                while True:
                    free = [x for x in lista if x not in lotes]
                    cands = []
                    if len(lotes) >= 1:
                        # cierra con el último lote nombrado que falta (un lote nombrado es del marco)
                        cands += ['"%s"], "estacion": "' % x for x in free if len(free) == 1 or not self.evidencia]
                    if len(free) > 1:
                        cands += ['"%s", ' % x for x in free]
                    if not cands:
                        break
                    c = self._choose("", cands)
                    lotes.append(c.split('"')[1])
                    if c.endswith('"estacion": "'):
                        break
        elif granja and self.evidencia:
            gs = self._grupos(ev, var.split("+")[0], tipo)
            lotes = [self._choose("", ['"%s"], "estacion": "' % x for x in gs]).split('"')[1]]
        else:
            lotes = [self._choose("", ['"%s"], "estacion": "' % x for x in op_["lotes"]]).split('"')[1]]
        grupo = lotes[0] in (TODOS, ESTACIONES, CON_ALERTA, "centrales") or lotes[0].startswith("sector ")
        grupo = grupo and tipo not in ("mayor", "menor")
        # estación: solo en la encuesta, solo de un valor de un lote, y solo las del lote
        ests = [SIN_ESTACION]
        if tipo == "valor" and not grupo and var in VAR and VAR[var].grupo == "encuesta":
            ests += sorted(e for e, l in R.estaciones.items() if l == lotes[0] and (
                e in ev["estaciones"] or not self.evidencia))          # una estación del marco es una que el texto nombra
        cola = '", "estadistica": "'
        est = self._choose("", [e + cola for e in ests])[:-len(cola)]
        # estadística (la de cada lote o estación)
        un_dia = win is not None and win[0] == win[1]
        v0 = var.split("+")[0]
        if tipo == "modelo":
            if grupo and v0 in self.EVENTOS and not un_dia and win is not None:
                stats = ["conteo"]
            elif grupo and v0 in self.VENTANA and win is not None and not un_dia:
                stats = ["promedio", "maximo", "minimo"]
            elif not grupo and v0 in self.EVENTOS and win is not None and not un_dia:
                stats = ["conteo"]
            elif not grupo and v0 in ("balance_ks", "balance_etc") and win is not None and not un_dia:
                stats = ["promedio", "maximo", "minimo"]
            else:
                stats = ["salida"]
        elif tipo == "verificacion":
            stats = ["estado"]
        elif tipo == "cociente":
            stats = ["total"]
        elif tipo == "cambio":
            stats = ["valor"]
        else:
            ks = list(kinds(v0))
            if tipo in ("diferencia", "mayor", "menor"):
                ks = [k for k in ks if k not in ("fecha_max", "moda", "cuenta")]
            if grupo:
                ks = [k for k in ks if k != "fecha_max" and (k != "valor" or un_dia)]
            if tipo in ("mayor", "menor") and self.evidencia and not ev["estadistica_dicha"]:
                # un ranking sin estadística: el valor de un día o el promedio del periodo (como las reglas)
                ks = [k for k in ks if k == ("valor" if un_dia else "media")] or ks
            if win is not None and not un_dia and VAR[v0].grupo in marco.UN_DATO_POR_DIA:
                ks = [k for k in ks if k != "valor"]
            if un_dia:
                ks = [k for k in ks if k != "fecha_max"]
            stats = [STAT_ES[k] for k in ks]
        if grupo:
            stat = self._choose("", [x + '", "resumen": "' for x in stats])[:-len('", "resumen": "')]
            res = self._choose("", [x + '"}' for x in self._resumenes(v0, tipo, stat, ev)])[:-2]
        else:
            stat = self._choose("", [x + '"}' for x in stats])[:-2]
            res = None
        r.evidencia["json"] = self.gen
        return self._marco(r, tipo, var, lotes, est, stat, ev, res)

    def _marco(self, r, tipo, var, lotes, est, stat, ev, res=None):
        R = self.R
        win, pts = ev["ventana"], ev["puntos"]
        est = "" if est == SIN_ESTACION else est

        def no(x):
            r.por_que = x
            return None
        if res is not None:
            return self._marco_granja(r, tipo, var, lotes[0], stat, ev, res)
        if tipo == "cambio":
            if len(pts) != 2:
                return no("un cambio es entre dos fechas")
            a, b = sorted(pts)
            return "diff", [Parte(lotes[0], var, b, b, "valor"), Parte(lotes[0], var, a, a, "valor")]
        if tipo == "modelo" or (tipo == "verificacion" and var.startswith("modelo:")):
            nombre = var.split(":")[-1]
            if tipo == "verificacion":
                if win is None or win[0] != win[1]:
                    return no("una verificación es de un día")
                return "value", [Parte(lotes[0], "modelo:" + nombre, win[0], win[0], "verif")]
            if stat != "salida":
                if win is None:
                    return no("sin ventana")
                return "value", [Parte(lotes[0], "modelo:" + nombre, win[0], win[1],
                                       "cuenta" if stat == "conteo" else ES_STAT[stat])]
            sin_fecha = nombre in ("corte", "corte_visto", "etapa_v6", "etapa_vt") or (
                marco.respuesta_fecha(nombre, R.fichas) and not nombre.startswith("pronostico"))
            if sin_fecha:
                d = -1
            elif win is None or win[0] != win[1]:
                return no("la salida del modelo pide una fecha")
            else:
                d = win[0]
            return "value", [Parte(lotes[0], "modelo:" + nombre, d, d, "modelo", "", marco.horizonte(nombre))]
        if win is None:
            return no("sin ventana")
        a, b = win
        ent = CLIMA if lotes == [GRANJA] else lotes[0]
        if tipo == "verificacion":
            if a != b:
                return no("una verificación es de un día")
            return "value", [Parte(ent, var, a, a, "verif")]
        if tipo == "cociente":
            return "ratio", [Parte(CLIMA, "lluvia", a, b, "suma"), Parte(CLIMA, "et0", a, b, "suma")]
        kind = ES_STAT[stat]
        if tipo == "diferencia":
            return "diff", [Parte(lotes[0], var, a, b, kind), Parte(lotes[1], var, a, b, kind)]
        if tipo in ("mayor", "menor"):
            ents = []
            for g in lotes:
                if g.startswith("sector "):
                    ents += [x for x in R.lotes if R.sector[x] == g.split(" ", 1)[1]]
                elif g == "centrales":
                    ents += list(R.centrales)
                elif g == TODOS:
                    ents += R.lotes_de(var)
                else:
                    ents.append(g)
            ents = list(dict.fromkeys(ents))
            return ("argmax" if tipo == "mayor" else "argmin"), [Parte(e, var, a, b, kind) for e in ents]
        return "value", [Parte(ent, var, a, b, kind, est)]

    def _marco_granja(self, r, tipo, var, lote, stat, ev, res):
        """Marco de toda la granja con lo que eligió el modelo (sección 16)."""
        R = self.R
        win, pts = ev["ventana"], ev["puntos"]
        conj = {TODOS: "lotes", ESTACIONES: "estaciones", CON_ALERTA: "alerta"}.get(
            lote, lote.split(" ", 1)[1] if lote.startswith("sector ") else lote)
        agg = ES_RES[res]

        def no(x):
            r.por_que = x
            return None
        if tipo == "cambio":
            if len(pts) != 2:
                return no("un cambio es entre dos fechas")
            a, b = sorted(pts)
            return "diff", [Parte(G.ent(agg, conj), var, b, b, "valor"), Parte(G.ent(agg, conj), var, a, a, "valor")]
        if tipo == "verificacion":
            a, b = win if win is not None else (0, len(R.S) - 1)
            v = var if var.startswith("modelo:") else var
            return "value", [Parte(G.ent(agg, conj), v, a, b, "verif")]
        if tipo == "modelo":
            n = var
            vm = "modelo:" + n
            if n in G.MODELOS_FECHA:
                return "value", [Parte(G.ent(agg, conj), vm, -1, -1, "modelo")]
            if stat == "salida":
                if win is not None and win[0] != win[1]:
                    return no("una salida de modelo es de un día")
                d = win[0] if win is not None else ev["hoy"]
                if n == "alerta":
                    return "value", [Parte(G.ent("cuantos", "alerta"), vm, d, d, "modelo")]
                return "value", [Parte(G.ent(agg, conj), vm, d, d, "modelo", "", marco.horizonte(n))]
            if win is None:
                return no("sin ventana")
            kind = "cuenta" if stat == "conteo" else ES_STAT[stat]
            return "value", [Parte(G.ent(agg, conj), vm, win[0], win[1], kind)]
        if win is None:
            return no("sin ventana")
        kind = ES_STAT[stat]
        if "+" in var:
            return "varias", [Parte(G.ent(agg, conj), v, win[0], win[1], kind) for v in var.split("+")]
        return "value", [Parte(G.ent(agg, conj), var, win[0], win[1], kind)]


def alcanzable(P, text, hoy, ref):
    """True si las restricciones por evidencia dejan elegir el marco de referencia ref = (op, partes). Sin modelo:
    solo mira los conjuntos permitidos (tipo, lotes o conjunto, código de modelo y horizonte)."""
    ev = P.evidencia_texto(text, hoy)
    op_ = P.opciones(ev)
    op, parts = ref
    p = parts[0]
    grupo = op == "varias" or G.es_grupo(p.ent)
    if p.kind == "verif":
        tipo = "verificacion"
    elif p.kind == "modelo" or marco.es_modelo(p.var):
        tipo = "modelo"
    elif op == "diff":
        tipo = "cambio" if p.ent == parts[1].ent else "diferencia"
    else:
        tipo = {"value": "valor", "varias": "valor", "ratio": "cociente", "argmax": "mayor", "argmin": "menor"}[op]
    if tipo not in op_["tipos"]:
        return False
    if marco.es_modelo(p.var) and tipo == "modelo":
        n = marco.nombre_modelo(p.var)
        if n not in P.modelos_por_fecha(ev, list(P.R.modelos), op_["granja"]):
            return False
    if op == "varias" and not all(G.es_grupo(q.ent) for q in parts):
        return False                     # el modelo no escribe varias partes de un lote o del clima (sección 18)
    if grupo:
        if not op_["granja"]:
            return False
        conj = G.lee(p.ent)[1]
        v0 = marco.nombre_modelo(p.var) if marco.es_modelo(p.var) and tipo == "modelo" else p.var
        etiqueta = {"lotes": TODOS, "estaciones": ESTACIONES, "alerta": CON_ALERTA, "centrales": "centrales"}.get(
            conj, "sector %s" % conj)
        if conj == "alerta" and n == "alerta":
            return True
        if etiqueta not in P._grupos(ev, v0, tipo):
            return False
        if op == "varias":
            enc = sorted(x for x in ev["variables"] if VAR[x].grupo == "encuesta")
            return enc == sorted(q.var for q in parts) and len(enc) == len(ev["variables"])
    else:
        ents = {q.ent for q in parts} - {CLIMA}
        if tipo in ("mayor", "menor"):
            if ev["sectores"] or ev["grupo"]:
                return True
            if op_["granja"]:
                return ents == set(P.R.lotes_de(p.var))
            return ents <= set(op_["lotes"])
        if not ents <= set(op_["lotes"]):
            return False
        if tipo in ("valor", "verificacion") and not op_["nombrados"] and not (p.var in VAR and
                                                                              VAR[p.var].grupo == "clima"):
            return False
    if marco.es_modelo(p.var):
        n = marco.nombre_modelo(p.var)
        if ev["codigos"] and n not in ev["codigos"]:
            return False
        if ev["horizonte"] is not None and n.startswith("pronostico") and marco.horizonte(n) != ev["horizonte"]:
            return False
    elif ev["codigos"]:
        return False
    return True


class SinModelo:
    """Lo mínimo para armar AnalizadorLLM sin cargar un modelo: sirve para `alcanzable` y para las pruebas (no se
    puede llamar a analizar)."""
    model, mx = None, None

    class tok:
        @staticmethod
        def encode(s, add_special_tokens=False):
            return list(s.encode())
