# -*- coding: utf-8 -*-
"""
Esquema del marco del dominio granja y su forma canónica de texto (sección 15 de docs/diseno_granja.md).

Un marco es lo que ya usa granja/preguntas.py: una operación y sus partes.

  op      value (una parte), diff (primera menos segunda), ratio (primera entre segunda), argmax y argmin (lote con
          el mayor o el menor valor entre las partes)
  Parte   (ent, var, d0, d1, kind, est, h): entidad ("clima" o un lote), variable del catálogo o "modelo:<nombre>",
          ventana en índices de día, estadística, estación de la encuesta y horizonte en días

`clave(op, parts, S)` escribe el marco como una cadena, con las fechas como texto. `normaliza` lleva marcos
equivalentes a una sola forma, así que dos marcos que piden lo mismo dan la misma clave:

  1. Una variable con a lo más un dato por día (Sentinel-2, Sentinel-1, clima) en un solo día: el promedio, el
     máximo, el mínimo y el total de ese día son el valor del día (`valor`).
  2. Una estación de la encuesta en un solo día tiene una captura: promedio, máximo, mínimo y moda son el valor.
  3. El horizonte de un modelo sale de su nombre (pronostico_ndvi_7d lleva 7). Una verificación no lleva
     horizonte ni estación.
  4. Un ranking no depende del orden de sus lotes: se ordenan.
  5. Una salida de modelo sin fecha lleva la ventana (-1, -1).

`invalido(op, parts)` lista por qué un marco no respeta el esquema. Son las comprobaciones de validez del consenso
(granja/consenso.py) y vienen del esquema, no de frases. Ninguna rechaza un marco de referencia (lo comprueba
tests/tests_granja_analizador.py con las preguntas de diseño).
"""
import re

from . import grupo as G
from .catalogo import VAR, kinds
from .preguntas import CLIMA, MODELOS, FORMATO, Parte, Pregunta

OPS = ("value", "diff", "ratio", "argmax", "argmin", "varias")
KINDS = ("valor", "media", "max", "min", "suma", "fecha_max", "cuenta", "moda", "modelo", "verif")
UN_DATO_POR_DIA = ("s2", "s1", "clima")
RANKING = ("argmax", "argmin")


def horizonte(nombre):
    """Horizonte en días que trae el nombre de un modelo (pronostico_ndvi_14d da 14), o None."""
    m = re.search(r"_(\d+)d$", nombre)
    return int(m.group(1)) if m else None


def es_modelo(var):
    return var.startswith("modelo:")


def nombre_modelo(var):
    return var.split(":", 1)[1]


def normaliza_parte(p):
    k, est, h = p.kind, p.est, p.h
    if G.es_grupo(p.ent) and p.var in VAR and VAR[p.var].grupo == "encuesta" and G.lee(p.ent)[1] == "centrales":
        p = Parte(G.ent(G.lee(p.ent)[0], "lotes"), p.var, p.d0, p.d1, k, est, h)   # los lotes con la encuesta
    if G.es_grupo(p.ent) and p.var in VAR and p.d0 == p.d1 and p.d0 >= 0 and G.lee(p.ent)[1] == "estaciones":
        # una estación tiene una captura por día: su promedio, máximo, mínimo y moda son el valor; un sí o no de
        # ese día cuenta lo mismo que el número de capturas con sí
        if k in ("media", "max", "min", "moda"):
            k = "valor"
        if VAR[p.var].tipo == "bool" and k == "valor" and G.lee(p.ent)[0] == "cuantos":
            k = "cuenta"
    if k == "verif":
        est, h = "", None
    elif es_modelo(p.var):
        h = horizonte(nombre_modelo(p.var))
        if k in ("media", "max", "min") and p.d0 == p.d1 and p.d0 >= 0 and nombre_modelo(p.var) in DIARIOS:
            k = "modelo"                 # un modelo diario en un día: su promedio, máximo y mínimo son la salida
    elif p.var in VAR and p.d0 == p.d1 and p.d0 >= 0:
        v = VAR[p.var]
        if v.grupo in UN_DATO_POR_DIA and k in ("media", "max", "min", "suma"):
            k = "valor"
        elif v.grupo == "encuesta" and est and k in ("media", "max", "min", "moda"):
            k = "valor"
    return Parte(p.ent, p.var, p.d0, p.d1, k, est, h)


def normaliza(op, parts):
    ps = [normaliza_parte(p) for p in parts]
    if op in RANKING:
        ps = sorted(ps, key=lambda p: p.ent)
    if op == "varias":
        ps = sorted(ps, key=lambda p: (p.var, p.ent, p.kind, p.d0, p.d1))
    return op, ps


def _ventana_corta(S, d0, d1):
    if d0 < 0:
        return "-"
    a, b = S[d0], S[d1]
    if d0 == d1:
        return a
    if a[8:] == "01" and a[:7] == b[:7] and (d1 + 1 >= len(S) or S[d1 + 1][:7] != b[:7]):
        return a[:7]
    return "%s/%s" % (a, b)


def etiquetas(parts, S):
    """Llave de cada parte en una respuesta de varias partes: lo que cambia entre ellas (variable, resumen,
    estadística, ventana o lote)."""
    def campos(q):
        agg = G.lee(q.ent)[0] if G.es_grupo(q.ent) else ""
        lote = "" if G.es_grupo(q.ent) or q.ent == CLIMA else q.ent
        return [q.var.split(":")[-1], agg, q.kind, _ventana_corta(S, q.d0, q.d1), lote]
    cs = [campos(q) for q in parts]
    cambian = [i for i in range(5) if len({c[i] for c in cs}) > 1]
    out = [" ".join(c[i] for i in cambian) or "parte %d" % k for k, c in enumerate(cs)]
    if len(set(out)) != len(out):
        out = ["%s %d" % (x, k + 1) for k, x in enumerate(out)]
    return out


def _dia(S, d):
    return "-" if d is None or d < 0 else S[d]


def clave(op, parts, S):
    """Forma canónica de texto de un marco. S: fechas del calendario (texto AAAA-MM-DD). Una variable de modelo se
    escribe "modelo=<nombre>" para que los dos puntos separen solo los campos."""
    op, ps = normaliza(op, parts)
    return "%s|%s" % (op, ";".join("%s:%s:%s:%s:%s:%s:%s" % (p.ent, p.var.replace(":", "="), _dia(S, p.d0),
                                                            _dia(S, p.d1), p.kind, p.est or "-",
                                                            "-" if p.h is None else p.h) for p in ps))


def desde_clave(k, S):
    """Cadena canónica -> (op, partes)."""
    idx = {d: i for i, d in enumerate(S)}
    op, resto = k.split("|", 1)
    ps = []
    for x in resto.split(";"):
        ent, var, a, b, kind, est, h = x.split(":")
        ps.append(Parte(ent, var.replace("=", ":"), -1 if a == "-" else idx[a], -1 if b == "-" else idx[b], kind,
                        "" if est == "-" else est, None if h == "-" else int(h)))
    return op, ps


def clave_pregunta(q, S):
    return clave(q.op, q.parts, S)


# ----------------------------------------------------------------------
# tipo de respuesta y pregunta para la selección
# ----------------------------------------------------------------------
def respuesta_fecha(nombre, fichas=None):
    """True si la salida del modelo es una fecha."""
    if nombre in MODELOS:
        return MODELOS[nombre].dec is None
    f = (fichas or {}).get(nombre) or {}
    return f.get("unidad") == "fecha"


def tipo_respuesta(op, parts, fichas=None):
    """num, fecha, lote, cat, estado, tabla, rango, estados o varias: el kind de una Pregunta (preguntas.FORMATO)."""
    if op in RANKING:
        return "lote"
    if op in ("diff", "ratio"):
        return "num"
    if op == "varias":
        return "varias"
    p = parts[0]
    if G.es_grupo(p.ent):
        return G.tipo(G.lee(p.ent)[0], p.var)
    if p.kind == "verif":
        return "estado"
    if p.kind == "fecha_max":
        return "fecha"
    if p.kind == "modelo":
        return "fecha" if respuesta_fecha(nombre_modelo(p.var), fichas) else "num"
    if es_modelo(p.var):
        return "num"                     # una estadística de la salida de un modelo en una ventana
    v = VAR[p.var]
    if v.tipo in ("cat", "bool") and p.kind in ("valor", "moda"):
        return "cat"
    return "num"


FAMILIA = {"verif": "verificacion"}


def familia(op, parts):
    """Familia aproximada de un marco (para agrupar cifras; no decide nada)."""
    p = parts[0]
    if op == "varias" or G.es_grupo(p.ent):
        return "granja"
    if p.kind == "verif":
        return "verificacion"
    if p.kind == "modelo" or es_modelo(p.var):
        n = nombre_modelo(p.var)
        return MODELOS[n].familia if n in MODELOS and p.kind == "modelo" else "modelo"
    if op in RANKING:
        return "ranking"
    if op == "diff":
        return "cambio" if p.ent == parts[1].ent else "comparacion"
    g = VAR[p.var].grupo
    return {"s2": "indice", "s1": "radar", "clima": "clima", "riego": "riego", "encuesta": "campo"}[g]


def pregunta(op, parts, texto, qid="libre", fichas=None):
    """Pregunta sin respuesta de referencia, para seleccionar el contexto y leer la respuesta del modelo."""
    kind = tipo_respuesta(op, parts, fichas)
    assert kind in FORMATO
    return Pregunta(qid, familia(op, parts), op, list(parts), texto, kind, None)


# ----------------------------------------------------------------------
# validez del esquema
# ----------------------------------------------------------------------
def invalido(op, parts, lotes=None, nd=None, modelos=None, estaciones=None, sectores=None):
    """
    Razones por las que el marco no respeta el esquema (lista vacía si es válido). Opcionales:
      lotes        nombres de lote válidos
      nd           número de días del calendario
      modelos      nombres de modelo conocidos
      estaciones   {estación: lote}
      sectores     nombres de sector (conjuntos de una parte de grupo)
    """
    out = []
    if op not in OPS:
        return ["operación desconocida"]
    if not parts:
        return ["sin partes"]
    if op == "varias":
        # varias respuestas en una pregunta (sección 18): cada parte es una pregunta de un valor por sí sola
        if not 2 <= len(parts) <= 4 or len(set(parts)) != len(parts):
            return ["varias respuestas son de dos a cuatro partes distintas"]
        for q in parts:
            if q.kind == "verif":
                return ["varias respuestas no llevan verificaciones"]
            bad = invalido("value", [q], lotes, nd, modelos, estaciones, sectores)
            if bad:
                return bad
        return []
    grupos = [G.es_grupo(p.ent) for p in parts]
    if any(grupos):
        return invalido_grupo(op, parts, nd, modelos, sectores)
    for p in parts:
        if p.kind not in KINDS:
            out.append("estadística desconocida")
            continue
        if p.ent != CLIMA and lotes is not None and p.ent not in lotes:
            out.append("lote desconocido")
        if es_modelo(p.var):
            n = nombre_modelo(p.var)
            if modelos is not None and n not in modelos:
                out.append("modelo desconocido")
            if p.ent == CLIMA:
                out.append("un modelo es de un lote")
            if p.kind not in ("modelo", "verif") and (p.kind not in KINDS_MODELO or p.d0 < 0 or p.d0 > p.d1 or
                                                       respuesta_fecha(n)):
                out.append("la salida de un modelo se pide tal cual, o con una estadística en una ventana")
            if p.kind == "modelo" and n.startswith("pronostico") and p.h is None:
                out.append("un pronóstico necesita horizonte")
            if p.kind == "modelo" and p.d0 != p.d1:
                out.append("la salida de un modelo es de una fecha o de ninguna")
            if p.kind in KINDS_MODELO and len(parts) != 1:
                out.append("una estadística de un modelo es una sola parte")
        else:
            if p.var not in VAR:
                out.append("variable desconocida")
                continue
            v = VAR[p.var]
            if (v.grupo == "clima") != (p.ent == CLIMA):
                out.append("el clima es de la granja y lo demás de un lote")
            if p.kind == "modelo":
                out.append("una variable del catálogo no es salida de modelo")
            elif p.kind != "verif" and p.kind not in kinds(p.var):
                out.append("la estadística %s no existe para %s" % (p.kind, p.var))
            if p.est and v.grupo != "encuesta":
                out.append("solo la encuesta tiene estaciones")
            if p.est and estaciones is not None and estaciones.get(p.est) != p.ent:
                out.append("la estación no es de ese lote")
            if p.d0 < 0 or p.d1 < 0:
                out.append("un dato del catálogo lleva fechas")
            if p.kind == "valor" and v.grupo in UN_DATO_POR_DIA and p.d0 != p.d1:
                out.append("el valor de una escena, pasada o día es de un solo día")
            if p.kind in ("fecha_max",) and p.d0 == p.d1:
                out.append("la fecha del máximo pide más de un día")
        if p.d0 > p.d1 or (nd is not None and p.d1 >= nd):
            out.append("ventana fuera del calendario o al revés")
        if p.kind == "verif" and (p.d0 != p.d1 or p.d0 < 0):
            out.append("una verificación es de un día")
    if out:
        return out
    p = parts[0]
    misma = all((q.d0, q.d1, q.var, q.kind, q.est) == (p.d0, p.d1, p.var, p.kind, p.est) for q in parts)
    if p.kind in ("verif", "modelo") and (op != "value" or len(parts) != 1):
        out.append("una verificación o una salida de modelo es una sola parte")
    if op == "value":
        if len(parts) != 1:
            out.append("un valor es una sola parte")
    elif op == "ratio":
        if len(parts) != 2 or [q.var for q in parts] != ["lluvia", "et0"] or any(q.kind != "suma" for q in parts) \
                or (p.d0, p.d1) != (parts[1].d0, parts[1].d1):
            out.append("el cociente es lluvia entre ET0, totales de la misma ventana")
    elif op == "diff":
        if len(parts) != 2:
            out.append("una diferencia son dos partes")
        else:
            q = parts[1]
            if p.var != q.var or p.kind != q.kind:
                out.append("una diferencia compara la misma variable y estadística")
            elif p.ent == q.ent and (p.d0 != p.d1 or q.d0 != q.d1):
                # cambio entre dos periodos (sección 18): misma estadística, periodos sin traslape, final menos inicial
                if p.kind not in ("media", "max", "min", "suma", "cuenta") or p.d0 <= q.d1:
                    out.append("un cambio entre periodos compara la misma estadística, final menos inicial")
            elif p.ent == q.ent:
                if p.kind != "valor" or p.d0 == q.d0 or VAR[p.var].grupo not in ("s2", "s1"):
                    out.append("un cambio es el valor de un lote en dos escenas o pasadas distintas")
                elif p.d0 < q.d0:
                    out.append("un cambio es el valor final menos el inicial")
            elif (p.d0, p.d1) != (q.d0, q.d1) or p.ent == CLIMA or q.ent == CLIMA:
                out.append("una comparación es entre dos lotes en la misma ventana")
            if VAR[p.var].tipo != "num" or p.kind in ("fecha_max", "moda"):
                out.append("una diferencia es de números")
    elif op in RANKING:
        ents = [q.ent for q in parts]
        if len(parts) < 2 or len(set(ents)) != len(ents) or CLIMA in ents:
            out.append("un ranking compara al menos dos lotes distintos")
        if not misma:
            out.append("un ranking compara la misma variable, ventana y estadística")
        if VAR[p.var].tipo != "num" or p.kind in ("fecha_max", "moda") or (p.kind == "cuenta" and p.var != "riego_mm"):
            out.append("un ranking compara números")
    return out


# ----------------------------------------------------------------------
# validez de las partes de grupo (toda la granja, granja/grupo.py)
# ----------------------------------------------------------------------
KINDS_MODELO = ("media", "max", "min", "suma", "cuenta")       # estadísticas de un modelo en una ventana
DIARIOS = ("balance_ks", "balance_etc")                       # modelos con una salida por día


def _parte_grupo(p, nd, modelos, sectores):
    out = []
    agg, conj = G.lee(p.ent)
    if agg not in G.AGREGADOS:
        out.append("agregado desconocido")
    if conj not in G.CONJUNTOS and (sectores is not None and conj not in sectores):
        out.append("conjunto desconocido")
    if p.est or p.h not in (None, horizonte(nombre_modelo(p.var)) if es_modelo(p.var) else None):
        out.append("una parte de grupo no lleva estación")
    if p.d0 > p.d1 or (nd is not None and p.d1 >= nd) or (p.d0 < 0 and p.d1 >= 0):
        out.append("ventana fuera del calendario o al revés")
    if agg == "estados" and p.kind != "verif":
        out.append("el conteo por estado es de una verificación")
    if p.kind == "verif":
        if agg not in ("estados", "tabla"):
            out.append("una verificación de la granja se cuenta por estado")
        if p.d0 < 0:
            out.append("una verificación lleva fechas")
        if conj == "estaciones":
            out.append("una verificación de la granja es por lote")
        if not es_modelo(p.var) and p.var not in VAR:
            out.append("variable desconocida")
        elif not es_modelo(p.var) and VAR[p.var].grupo == "clima":
            out.append("el clima ya es de la granja")
        return out
    if es_modelo(p.var):
        n = nombre_modelo(p.var)
        if modelos is not None and n not in modelos:
            out.append("modelo desconocido")
        fecha = respuesta_fecha(n)
        if conj == "estaciones":
            out.append("las estaciones son de la encuesta")
        if p.kind == "modelo":
            if p.d0 != p.d1:
                out.append("la salida de un modelo es de una fecha o de ninguna")
            if n.startswith("pronostico") and p.d0 < 0:
                out.append("un pronóstico necesita fecha")
            if fecha and agg not in ("rango", "tabla"):
                out.append("una fecha de modelo se resume con la primera y la última")
            if fecha and p.d0 >= 0:
                out.append("ese modelo da una fecha por lote: no lleva fecha")
            if not fecha and agg == "rango":
                out.append("el rango es de los modelos que dan una fecha")
            if conj == "alerta" and p.d0 < 0:
                out.append("los lotes con alerta dependen de un día")
        elif p.kind in KINDS_MODELO:
            if p.d0 < 0 or p.d0 > p.d1:
                out.append("una estadística de un modelo pide una ventana")
            if fecha:
                out.append("una fecha de modelo no se promedia")
            if agg in ("rango", "moda", "estados"):
                out.append("ese agregado no aplica a una estadística")
        else:
            out.append("la salida de un modelo se pide tal cual, o con una estadística en una ventana")
        return out
    if p.var not in VAR:
        return out + ["variable desconocida"]
    v = VAR[p.var]
    if v.grupo == "clima":
        out.append("el clima ya es de la granja")
        return out
    if p.kind not in kinds(p.var):
        out.append("la estadística %s no existe para %s" % (p.kind, p.var))
    if p.d0 < 0:
        out.append("un dato del catálogo lleva fechas")
    if p.kind == "valor" and v.grupo in UN_DATO_POR_DIA and p.d0 != p.d1:
        out.append("el valor de una escena, pasada o día es de un solo día")
    if p.kind == "fecha_max" and (p.d0 == p.d1 or agg != "tabla"):
        out.append("la fecha del máximo de la granja va en una tabla de varios días")
    if (v.grupo == "encuesta") != (conj == "estaciones") and not (v.grupo == "encuesta" and agg == "tabla" and
                                                                  conj in ("lotes", "centrales")):
        out.append("la encuesta se junta por estación y lo demás por lote")
    if conj == "alerta":
        out.append("los lotes con alerta son para salidas de modelos")
    if agg == "rango":
        out.append("el rango es de los modelos que dan una fecha")
    cat = v.tipo == "cat" and p.kind in ("valor", "moda")
    if v.tipo == "cat" and agg not in ("moda", "tabla"):
        out.append("una categoría se junta con la más frecuente o en una tabla")
    if agg == "moda" and not cat:
        out.append("la más frecuente es de una categoría")
    if v.tipo == "bool" and agg not in ("cuantos", "tabla"):
        out.append("un sí o no se junta contando las unidades con sí")
    if v.tipo == "bool" and agg == "cuantos" and p.kind not in ("cuenta", "valor"):
        out.append("un sí o no se cuenta")
    if agg == "cuantos" and v.tipo != "bool" and p.kind != "cuenta":
        out.append("cuántas unidades es de un conteo o de un sí")
    if agg in G.NUMERICOS and (v.tipo != "num" and p.kind != "cuenta" or p.kind in ("fecha_max", "moda")):
        out.append("un promedio, máximo, mínimo o total es de números")
    return out


def invalido_grupo(op, parts, nd=None, modelos=None, sectores=None):
    out = []
    if not all(G.es_grupo(p.ent) for p in parts):
        return ["una parte de grupo no se mezcla con partes de un lote"]
    for p in parts:
        out += _parte_grupo(p, nd, modelos, sectores)
    if out:
        return out
    p = parts[0]
    if op == "value":
        if len(parts) != 1:
            out.append("un valor es una sola parte")
    elif op == "varias":
        if len(parts) < 2 or len({q.var for q in parts}) != len(parts):
            out.append("varias respuestas son de variables distintas")
        if any((q.ent, q.d0, q.d1, q.kind) != (p.ent, p.d0, p.d1, p.kind) for q in parts):
            out.append("varias respuestas comparten conjunto, ventana y estadística")
        if any(es_modelo(q.var) or q.kind == "verif" for q in parts):
            out.append("varias respuestas son de variables del catálogo")
    elif op == "diff":
        q = parts[1] if len(parts) == 2 else None
        if q is None:
            out.append("una diferencia son dos partes")
        elif (p.ent, p.var, p.kind) != (q.ent, q.var, q.kind) or p.d0 <= q.d1 or p.kind in ("verif",):
            out.append("un cambio de la granja es el mismo resumen en dos fechas o periodos, final menos inicial")
        elif G.lee(p.ent)[0] not in G.NUMERICOS + ("cuantos",):
            out.append("un cambio de la granja es de un número")
    else:
        out.append("esa operación no admite partes de grupo")
    return out
