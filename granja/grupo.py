# -*- coding: utf-8 -*-
"""
Preguntas de toda la granja: partes de grupo (sección 16 de docs/diseno_granja.md).

Una parte de grupo es una Parte (granja/preguntas.py) cuya entidad es "<agregado>@<conjunto>". La estadística de
la parte (kind) es la de cada unidad del conjunto, con la misma semántica que en una parte de un lote. El agregado
junta los valores de las unidades.

  conjunto   lotes        todos los lotes que tienen la variable (o el modelo) en el registro
             <sector>     los lotes de ese sector que tienen la variable (N1, N2, S1, S2)
             centrales    los lotes con estaciones de la encuesta
             estaciones   todas las estaciones de la encuesta (solo variables de la encuesta)
             alerta       los lotes con alerta del NDVI en la última fecha con alertas hasta el día de la parte
  agregado   media        promedio de los valores de las unidades
             max, min     el mayor o el menor, y en qué unidad
             suma         el total (así se juntan los conteos: riegos, alertas)
             cuantos      cuántas unidades tienen el dato: un conteo mayor que cero, un «sí» o una salida
             moda         la categoría más frecuente entre las unidades (en un empate no hay respuesta)
             tabla        un valor por unidad
             rango        primera y última fecha entre las unidades y cuántas la tienen (modelos que dan una fecha)
             estados      cuántas unidades hay en cada estado de verificación (kind verif)

Reglas de la semántica (fijadas antes de medir):
  1. Una unidad sin dato en la ventana no cuenta. Si ninguna tiene dato, no hay respuesta.
  2. Satélite en un día (Sentinel-2 o Sentinel-1, kind valor): se usa la escena válida más cercana a ese día con
     datos de la mitad o más de las unidades, a lo más DIAS_ESCENA días. En un empate, la anterior. La línea de
     cálculo dice qué escena se usó.
  3. Pronóstico en un día: la última emisión hasta ese día, la misma para todas las unidades.
  4. Alerta: el conjunto son los lotes con alerta en la última fecha con alertas hasta el día de la parte.

Este módulo es el camino de la herramienta (el árbol y la exportación de modelos). La referencia es otro camino,
con pandas sobre las tablas de origen (granja/preguntas_granja.py).
"""
import re

import numpy as np

from ctxopt.tools import _num

from .catalogo import VAR

AGREGADOS = ("media", "max", "min", "suma", "cuantos", "moda", "tabla", "rango", "estados")
CONJUNTOS = ("lotes", "estaciones", "centrales", "alerta")
NUMERICOS = ("media", "max", "min", "suma")
DIAS_ESCENA = 7
SATELITE = ("s2", "s1")
MODELOS_FECHA = ("corte", "corte_visto", "etapa_v6", "etapa_vt")


def es_grupo(ent):
    return isinstance(ent, str) and "@" in ent


def lee(ent):
    """(agregado, conjunto) de la entidad de una parte de grupo."""
    a, c = ent.split("@", 1)
    return a, c


def ent(agregado, conjunto):
    return "%s@%s" % (agregado, conjunto)


def es_modelo(var):
    return var.startswith("modelo:")


def nombre_modelo(var):
    return var.split(":", 1)[1]


def horizonte(nombre):
    m = re.search(r"_(\d+)d$", nombre)
    return int(m.group(1)) if m else None


def es_pronostico(var):
    return es_modelo(var) and nombre_modelo(var).startswith("pronostico")


def tipo(agregado, var):
    """Tipo de respuesta de una parte de grupo: num, cat, tabla, rango o estados."""
    if agregado in ("tabla", "rango", "estados"):
        return agregado
    if agregado == "moda":
        return "cat"
    return "num"


# ----------------------------------------------------------------------
# palabras de las líneas de cálculo
# ----------------------------------------------------------------------
def _plural(n, uno, varios):
    return "%d %s" % (n, uno if n == 1 else varios)


def frase_unidades(conj, n, extra=""):
    """«los 24 lotes», «las 12 estaciones», «los 6 lotes del sector N2», «los 5 lotes con alerta el ...»."""
    if conj == "estaciones":
        return "la estación" if n == 1 else "las %d estaciones" % n
    base = "el lote" if n == 1 else "los %d lotes" % n
    if conj == "lotes":
        return base
    if conj == "centrales":
        return base + " con estaciones"
    if conj == "alerta":
        return base + " con alerta del NDVI" + (" el %s" % extra if extra else "")
    return base + " del sector %s" % conj


def nombre_unidad(u):
    """Nombre de una unidad en la línea: el lote, o «estación A1 (E3)»."""
    return u[0] if not u[1] else "%s (%s)" % (u[1], u[0])


def valor_txt(x, unidad=""):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    s = _num(x)
    return s + (" " + unidad if unidad and unidad not in ("índice", "fracción") else "")


def mostrado(x, cuenta=False):
    """El valor con el redondeo de la línea: número, o texto tal cual."""
    if x is None or isinstance(x, str):
        return x
    return float(round(x)) if cuenta else float(_num(x))


# ----------------------------------------------------------------------
# cálculo en el camino de la herramienta
# ----------------------------------------------------------------------
class Calculo:
    """Valores de una parte de grupo con las hojas del árbol y la exportación de modelos (Ejecutor)."""

    def __init__(self, ejecutor):
        self.ej = ejecutor
        self.tr = ejecutor.tr

    # -- conjuntos ---------------------------------------------------------
    def lotes(self):
        return [e for e in self.tr.ents if e != "clima"]

    def con_dato(self, var):
        """Lotes que tienen la variable o el modelo en todo el registro."""
        if es_modelo(var):
            n = nombre_modelo(var)
            return sorted({lote for (m, lote) in self.ej._por_modelo if m == n})
        return [e for e in self.lotes() if len(self.tr.hojas(e, var))]

    def fecha_alertas(self, d):
        """Última fecha con alertas hasta el día d (texto), o None."""
        fs = sorted({r["fecha"] for (m, _), rs in self.ej._por_modelo.items() if m == "alerta" for r in rs})
        hoy = self.tr.day_str[d] if d is not None and d >= 0 else None
        fs = [f for f in fs if hoy is None or f <= hoy]
        return fs[-1] if fs else None

    def unidades(self, p):
        """Unidades del conjunto de la parte: lista de (lote, estación). Y un texto extra (fecha de alertas)."""
        agg, conj = lee(p.ent)
        var = p.var
        if conj == "estaciones":
            ests = sorted(self.tr.est_lote.items(), key=lambda x: (x[1], x[0]))
            hay = set(self.con_dato(var)) if not es_modelo(var) else set()
            return [(lote, e) for e, lote in ests if lote in hay], ""
        base = self.con_dato(var)
        if conj == "lotes":
            return [(x, "") for x in base], ""
        if conj == "centrales":
            cent = set(self.tr.est_lote.values())
            return [(x, "") for x in base if x in cent], ""
        if conj == "alerta":
            f = self.fecha_alertas(p.d0)
            con = {lote for (m, lote), rs in self.ej._por_modelo.items() if m == "alerta"
                   for r in rs if r["fecha"] == f} if f else set()
            return [(x, "") for x in base if x in con], f or ""
        sec = getattr(self.ej, "sector", None) or {}
        return [(x, "") for x in base if sec.get(x) == conj], ""

    # -- día de la escena y de la emisión ------------------------------------
    def escena(self, p, us):
        """Día (índice) de la escena válida más cercana a p.d0 con datos de la mitad o más de las unidades."""
        tr = self.tr
        cuenta = {}
        for lote, _ in us:
            for d in set(int(x) for x in tr.d0[tr.hojas(lote, p.var)]):
                cuenta[d] = cuenta.get(d, 0) + 1
        mitad = (len(us) + 1) // 2
        cands = [d for d, k in cuenta.items() if k >= mitad and abs(d - p.d0) <= DIAS_ESCENA]
        if not cands:
            return None
        return min(cands, key=lambda d: (abs(d - p.d0), d))

    def emision(self, p, us):
        """Última fecha de emisión de un pronóstico hasta p.d0 (texto), entre las unidades."""
        n, hoy = nombre_modelo(p.var), self.tr.day_str[p.d0]
        fs = {r["fecha"] for lote, _ in us for r in self.ej._por_modelo.get((n, lote), []) if r["fecha"] <= hoy}
        return max(fs) if fs else None

    # -- valor de una unidad ---------------------------------------------------
    def filas_modelo(self, n, lote, a=None, b=None, h=None):
        rs = self.ej._por_modelo.get((n, lote), [])
        return [r for r in rs if (a is None or a <= r["fecha"] <= b) and (h is None or r["horizonte_dias"] == h)]

    def valor_modelo(self, p, lote, emision=None):
        n = nombre_modelo(p.var)
        S = self.tr.day_str
        h = horizonte(n)
        if p.kind == "modelo":
            if p.d0 < 0:
                rs = self.filas_modelo(n, lote)
            elif emision is not None:
                rs = self.filas_modelo(n, lote, emision, emision, h)
            else:
                rs = self.filas_modelo(n, lote, S[p.d0], S[p.d0], h)
            return rs[0]["valor"] if len(rs) == 1 else None
        rs = self.filas_modelo(n, lote, S[p.d0], S[p.d1], h)
        if p.kind == "cuenta":
            return float(len(rs))
        xs = [r["valor"] for r in rs if isinstance(r["valor"], float)]
        if not xs:
            return None
        return float({"media": np.mean, "max": np.max, "min": np.min, "suma": np.sum}[p.kind](xs))

    def valor(self, p, u, dia=None, emision=None):
        """Valor de la unidad u = (lote, estación) para la parte p (su kind), o None."""
        from .preguntas import Parte
        lote, est = u
        if p.kind == "verif":
            r = self.ej.verificacion(Parte(lote, p.var, p.d0, p.d1, "verif", est))
            return None if r is None else r.estado
        if es_modelo(p.var):
            return self.valor_modelo(p, lote, emision)
        d0, d1 = (dia, dia) if dia is not None else (p.d0, p.d1)
        return self.ej.parte(Parte(lote, p.var, d0, d1, p.kind, est))

    # -- la parte completa --------------------------------------------------------
    def calcula(self, p):
        """
        Devuelve un dict: valor (la respuesta de la parte o None), por_unidad [(unidad, valor)], unidades, dia
        (escena usada), emision (pronóstico), fecha_alertas, donde (unidad del máximo o del mínimo), con_dato.
        """
        agg, conj = lee(p.ent)
        us, extra = self.unidades(p)
        out = {"valor": None, "por_unidad": [], "unidades": us, "dia": None, "emision": None,
               "fecha_alertas": extra or None, "donde": None, "con_dato": 0}
        if not us:
            return out
        if agg == "cuantos" and conj == "alerta":
            out["valor"], out["con_dato"] = float(len(us)), len(us)      # cuántos lotes tienen alerta ese día
            return out
        dia = emision = None
        if not es_modelo(p.var) and p.var in VAR and VAR[p.var].grupo in SATELITE and p.kind == "valor":
            dia = self.escena(p, us)
            if dia is None:
                return out
            out["dia"] = dia
        if es_pronostico(p.var) and p.kind == "modelo" and p.d0 >= 0:
            emision = self.emision(p, us)
            if emision is None:
                return out
            out["emision"] = emision
        vals = [(u, self.valor(p, u, dia, emision)) for u in us]
        vals = [(u, x) for u, x in vals if x is not None]
        out["por_unidad"], out["con_dato"] = vals, len(vals)
        if not vals:
            return out
        out["valor"], out["donde"] = agrega(agg, vals, p)
        return out


def presente(x):
    """¿La unidad tiene el dato? Un número mayor que cero, un «sí» o cualquier otra salida."""
    if isinstance(x, (int, float)):
        return x > 0
    return x not in (None, "", "no")


def agrega(agg, vals, p):
    """(valor, unidad del máximo o del mínimo) con vals = [(unidad, valor)] de las unidades con dato."""
    nums = [(u, x) for u, x in vals if isinstance(x, (int, float))]
    if agg in NUMERICOS:
        if not nums:
            return None, None
        xs = [x for _, x in nums]
        if agg == "media":
            return float(np.mean(xs)), None
        if agg == "suma":
            return float(np.sum(xs)), None
        k = int(np.argmax(xs) if agg == "max" else np.argmin(xs))
        return float(xs[k]), nums[k][0]
    if agg == "cuantos":
        return float(sum(presente(x) for _, x in vals)), None
    if agg == "moda":
        cs = {}
        for _, x in vals:
            if isinstance(x, str):
                cs[x] = cs.get(x, 0) + 1
        if not cs:
            return None, None
        orden = sorted(cs.items(), key=lambda kv: -kv[1])
        if len(orden) > 1 and orden[0][1] == orden[1][1]:
            return None, None
        return orden[0][0], None
    if agg == "tabla":
        return {nombre_unidad(u): x for u, x in vals}, None
    if agg == "rango":
        fs = sorted(str(x)[:10] for _, x in vals if isinstance(x, str) and re.match(r"\d{4}-\d\d-\d\d", str(x)))
        if not fs:
            return None, None
        return {"primera": fs[0], "ultima": fs[-1], "lotes": float(len(fs))}, None
    if agg == "estados":
        cs = {}
        for _, x in vals:
            cs[x] = cs.get(x, 0) + 1
        return {k: float(v) for k, v in sorted(cs.items())}, None
    raise ValueError(agg)


def mostrado_parte(p, x):
    """Respuesta de la parte con el redondeo de la línea (para el verificador)."""
    agg, _ = lee(p.ent)
    cuenta = agg == "cuantos" or p.kind == "cuenta"
    if isinstance(x, dict):
        if agg in ("rango", "estados"):
            return {k: (v if isinstance(v, str) else float(round(v))) for k, v in x.items()}
        return {k: mostrado(v, cuenta) for k, v in x.items()}
    return mostrado(x, cuenta)
