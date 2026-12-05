# -*- coding: utf-8 -*-
"""
Catálogo de variables del dominio granja (v11).

Cada variable trae su unidad, su frecuencia (escena, pasada, día o captura), su fuente y su grupo. El catálogo
no guarda datos: los veredictos de campo se leen al vuelo de `resultados/conjunto/validacion.csv` (bajo
GRANJA_DIR) y, si existe, de `results/granja/veredictos_fotos.json`.

Veredicto de una variable:
  confirmada      al menos una pareja campo-producto donde aparece se confirmó;
  no_confirmada   tiene parejas y ninguna se confirmó;
  sin_pareja      no aparece en ninguna pareja.
Para decidir una verificación concreta se usa la pareja (`pareja(campo, producto, pares)`), no el resumen.

Formato mínimo de `results/granja/veredictos_fotos.json` (lo escribe granja/estudio_fotos.py): parejas como
objetos JSON con estas tres llaves, en una lista o en cualquier nivel del archivo (se buscan en todo el JSON):
  "campo"     nombre de lo que se midió en la foto o en la encuesta (por ejemplo "verdor_foto" o "altura_cm");
  "producto"  nombre del producto con el que se compara, igual al del catálogo o al de validacion.csv ("ndvi");
  "confirma"  true o false.
Opcionales: "n" (parejas de datos), "medida" o "dentro_del_dia" (el estadístico que decide) y "nota" o
"prueba_que_decide". Lo demás se ignora.

Regla de calidad de Sentinel-2 (la usan datos.py y las referencias): una escena vale si `bandera` es falsa y
`frac_valida` es al menos FRAC_MIN.
"""
import json
import os
from collections import namedtuple

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOTOS_JSON = os.path.join(RAIZ, "results", "granja", "veredictos_fotos.json")
FRAC_MIN = 0.8

CONFIRMADA, NO_CONFIRMADA, SIN_PAREJA = "confirmada", "no_confirmada", "sin_pareja"

# name: código en el árbol y en las preguntas. nombre: frase con artículo para el texto canónico.
# col: columna de la tabla de origen (y nombre en validacion.csv). clase: aditiva (se suma) o intensiva.
# cats: etiquetas que se muestran, en el orden del código numérico. cods: el mismo orden con el código de texto
# de la encuesta original.
Var = namedtuple("Var", "name desc nombre unit freq fuente grupo tipo dec clase col cats cods")

_S2 = "Sentinel-2, serie por lote"
_S1 = "Sentinel-1, serie por lote"
_CL = "clima diario combinado (estación y reanálisis)"
_RG = "bitácora de riegos"
_EN = "encuesta de campo"
_SN = ("no", "sí")
_SN_COD = ("no", "si")


def _num(name, desc, nombre, unit, freq, fuente, grupo, dec, clase, col=None):
    return Var(name, desc, nombre, unit, freq, fuente, grupo, "num", dec, clase, col or name, None, None)


def _cat(name, desc, nombre, col, cats, cods):
    return Var(name, desc, nombre, "categoría", "captura", _EN, "encuesta", "cat", 0, None, col, cats, cods)


def _bool(name, desc, nombre, col):
    return Var(name, desc, nombre, "sí o no", "captura", _EN, "encuesta", "bool", 0, None, col, _SN, _SN_COD)


VARIABLES = [
    _num("ndvi", "índice de vegetación NDVI", "el NDVI", "índice", "escena", _S2, "s2", 3, "intensiva"),
    _num("ndre", "índice de borde rojo NDRE", "el NDRE", "índice", "escena", _S2, "s2", 3, "intensiva"),
    _num("ndmi", "índice de humedad NDMI", "el NDMI", "índice", "escena", _S2, "s2", 3, "intensiva"),
    _num("evi", "índice de vegetación mejorado EVI", "el EVI", "índice", "escena", _S2, "s2", 3, "intensiva"),
    _num("savi", "índice de vegetación ajustado al suelo SAVI", "el SAVI", "índice", "escena", _S2, "s2", 3,
         "intensiva"),
    _num("cire", "índice de clorofila de borde rojo CIre", "el índice CIre", "índice", "escena", _S2, "s2", 2,
         "intensiva"),
    _num("msi", "índice de estrés hídrico MSI", "el índice MSI", "índice", "escena", _S2, "s2", 3, "intensiva"),
    _num("vv_db", "retrodispersión del radar en VV", "la retrodispersión VV del radar", "dB", "pasada", _S1,
         "s1", 2, "intensiva"),
    _num("vh_db", "retrodispersión del radar en VH", "la retrodispersión VH del radar", "dB", "pasada", _S1,
         "s1", 2, "intensiva"),
    _num("lluvia", "lluvia del día", "la lluvia", "mm", "día", _CL, "clima", 1, "aditiva"),
    _num("et0", "evapotranspiración de referencia ET0 (Penman-Monteith)",
         "la evapotranspiración de referencia ET0", "mm", "día", _CL, "clima", 2, "aditiva", "et0_pm"),
    _num("gdd", "grados-día de crecimiento", "los grados-día de crecimiento", "°C·día", "día", _CL, "clima", 2,
         "aditiva", "gdd_horario"),
    _num("tmax", "temperatura máxima del día", "la temperatura máxima diaria", "°C", "día", _CL, "clima", 1,
         "intensiva"),
    _num("tmin", "temperatura mínima del día", "la temperatura mínima diaria", "°C", "día", _CL, "clima", 1,
         "intensiva"),
    _num("radiacion", "radiación solar del día", "la radiación solar diaria", "MJ/m²", "día", _CL, "clima", 1,
         "intensiva", "radiacion_mj_m2"),
    _num("riego_mm", "lámina de riego medida", "la lámina de riego", "mm", "día", _RG, "riego", 1, "aditiva",
         "lamina_mm_reportada"),
    _num("altura_cm", "altura de planta", "la altura de planta", "cm", "captura", _EN, "encuesta", 0,
         "intensiva"),
    _num("n_hojas", "hojas con collar visible", "el número de hojas con collar", "hojas", "captura", _EN,
         "encuesta", 0, "intensiva", "n_hojas_collar"),
    _num("cobertura", "cobertura del dosel en foto cenital", "la cobertura del dosel", "fracción", "captura",
         _EN, "encuesta", 2, "intensiva", "fgcc_canopeo"),
    _cat("etapa", "etapa fenológica", "la etapa fenológica", "etapa_fenologica",
         ("V3-V6", "V7-V12", "VT", "R1-R6"), ("V3_V6", "V7_V12", "VT", "R1_R6")),
    _cat("suelo", "condición del suelo", "la condición del suelo", "condicion_suelo",
         ("encharcado", "húmedo", "ligeramente húmedo", "seco superficial", "muy seco"),
         ("encharcado", "humedo", "lig_humedo", "seco_superficial", "muy_seco")),
    _cat("estres", "estrés hídrico visible", "el estrés hídrico visible", "estres_hidrico",
         ("no visible", "leve", "moderado"), ("no_visible", "leve", "moderado")),
    _bool("plaga", "presencia de plaga", "plaga", "plagas"),
    _bool("enfermedad", "enfermedad foliar", "enfermedad foliar", "enfermedad_foliar"),
    _bool("encharcamiento", "encharcamiento", "encharcamiento", "encharcamiento"),
    _bool("acame", "acame", "acame", "acame"),
    _bool("clorosis", "clorosis por falta de nitrógeno", "clorosis", "clorosis_n"),
    _bool("senescencia", "senescencia de hojas", "senescencia", "senescencia"),
]
VAR = {v.name: v for v in VARIABLES}
VAR_INDEX = {v.name: i for i, v in enumerate(VARIABLES)}
GRUPOS = ("clima", "s2", "s1", "riego", "encuesta")

# palabra de la hoja y del resumen del mes por grupo
HOJA = {"s2": "escena", "s1": "pasada", "clima": "día", "riego": "riego", "encuesta": "captura"}
HOJAS = {"s2": "escenas", "s1": "pasadas", "clima": "días", "riego": "riegos", "encuesta": "capturas"}

# conteo: registros con valor mayor que cero (días con lluvia, riegos, capturas con "sí")
CUENTA = {"lluvia": "días con lluvia", "riego_mm": "riegos"}

# productos de validacion.csv que se derivan de una variable del catálogo
ALIAS_PRODUCTO = {"lluvia": ("lluvia_3d", "lluvia_7d")}


def de_grupo(grupo):
    return [v for v in VARIABLES if v.grupo == grupo]


def kinds(var):
    """Estadísticas que admite una variable."""
    v = VAR[var]
    if v.tipo == "cat":
        return ("valor", "moda")
    if v.tipo == "bool":
        return ("valor", "cuenta")
    k = ("valor", "media", "max", "min", "fecha_max")
    if v.clase == "aditiva":
        k += ("suma",)
    if var in CUENTA:
        k += ("cuenta",)
    return k


# ----------------------------------------------------------------------
# veredictos de campo
# ----------------------------------------------------------------------
def _bool_de(x):
    return x if isinstance(x, bool) else str(x).strip().lower() in ("true", "1", "sí", "si")


def parejas_validacion(validacion):
    """Parejas de validacion.csv (DataFrame) como lista de dict. Sin la tabla, lista vacía."""
    out = []
    if validacion is None:
        return out
    for r in validacion.to_dict("records"):
        medida = r.get("dentro_del_dia")
        out.append({"campo": str(r["campo"]), "producto": str(r["producto"]), "confirma": _bool_de(r["confirma"]),
                    "n": int(r["n"]) if r.get("n") == r.get("n") and r.get("n") is not None else None,
                    "medida": float(medida) if medida == medida and medida is not None else None,
                    "prueba": r.get("prueba_que_decide"), "fuente": "validacion"})
    return out


def parejas_fotos(ruta=None):
    """Parejas del estudio de fotos (formato en el docstring del módulo). Si el archivo no existe, lista vacía."""
    ruta = ruta or FOTOS_JSON
    if not os.path.exists(ruta):
        return []
    with open(ruta, encoding="utf8") as f:
        raw = json.load(f)
    out, pila = [], [raw]
    while pila:                                    # recorre todo el JSON en el orden del archivo
        r = pila.pop(0)
        if isinstance(r, list):
            pila = list(r) + pila
        elif isinstance(r, dict) and {"campo", "producto", "confirma"} <= set(r):
            out.append({"campo": str(r["campo"]), "producto": str(r["producto"]),
                        "confirma": _bool_de(r["confirma"]), "n": r.get("n"),
                        "medida": r.get("medida", r.get("dentro_del_dia")),
                        "prueba": r.get("nota", r.get("prueba_que_decide")), "fuente": "fotos"})
        elif isinstance(r, dict):
            pila = list(r.values()) + pila
    return out


def parejas(validacion=None, fotos_json=None):
    """Todas las parejas campo-producto conocidas: validacion.csv más el estudio de fotos si existe."""
    return parejas_validacion(validacion) + parejas_fotos(fotos_json)


def _nombres(v):
    return {v.name, v.col} | set(ALIAS_PRODUCTO.get(v.name, ()))


def parejas_de(var, pares):
    """Parejas donde aparece la variable, como producto (satélite, clima) o como dato de campo (encuesta)."""
    v = VAR[var]
    lado = "campo" if v.grupo == "encuesta" else "producto"
    return [p for p in pares if p[lado] in _nombres(v)]


def veredicto(var, pares):
    ps = parejas_de(var, pares)
    if not ps:
        return SIN_PAREJA
    return CONFIRMADA if any(p["confirma"] for p in ps) else NO_CONFIRMADA


def pareja(campo, producto, pares):
    """Veredicto de una pareja concreta (nombres del catálogo o de la tabla): True, False o None si no existe."""
    a = _nombres(VAR[campo]) if campo in VAR else {campo}
    b = _nombres(VAR[producto]) if producto in VAR else {producto}
    hits = [p["confirma"] for p in pares if p["campo"] in a and p["producto"] in b]
    return None if not hits else any(hits)


def catalogo(validacion=None, fotos_json=None):
    """Lista de variables (dict) con unidad, frecuencia, fuente, parejas de campo y veredicto."""
    pares = parejas(validacion, fotos_json)
    out = []
    for v in VARIABLES:
        ps = parejas_de(v.name, pares)
        out.append({"variable": v.name, "descripcion": v.desc, "unidad": v.unit, "frecuencia": v.freq,
                    "fuente": v.fuente, "grupo": v.grupo, "tipo": v.tipo, "estadisticas": list(kinds(v.name)),
                    "parejas": ps, "veredicto": veredicto(v.name, pares)})
    return out


def resumen(cat):
    """Conteo de variables por veredicto (agregado, sin datos)."""
    out = {CONFIRMADA: 0, NO_CONFIRMADA: 0, SIN_PAREJA: 0}
    for c in cat:
        out[c["veredicto"]] += 1
    return out


# ----------------------------------------------------------------------
# texto de ventanas (lo comparten las preguntas canónicas y las líneas de cálculo)
# ----------------------------------------------------------------------
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
         "noviembre", "diciembre"]


def meses_calendario(day_str):
    """Meses del calendario como [(aaaa-mm, primer índice de día, último índice de día)]."""
    out = []
    for i, s in enumerate(day_str):
        if out and out[-1][0] == s[:7]:
            out[-1][2] = i
        else:
            out.append([s[:7], i, i])
    return [tuple(x) for x in out]


def ventana_texto(day_str, d0, d1):
    """Frase canónica de una ventana: un día, uno o varios meses completos, o un rango de fechas."""
    if d0 == d1:
        return "el %s" % day_str[d0]
    a, b = day_str[d0], day_str[d1]
    ini = {m[1] for m in meses_calendario(day_str)}
    fin = {m[2] for m in meses_calendario(day_str)}
    if d0 in ini and d1 in fin:
        ma, mb = MESES[int(a[5:7]) - 1], MESES[int(b[5:7]) - 1]
        if a[:7] == b[:7]:
            return "durante %s de %s" % (ma, a[:4])
        if a[:4] == b[:4]:
            return "de %s a %s de %s" % (ma, mb, a[:4])
        return "de %s de %s a %s de %s" % (ma, a[:4], mb, b[:4])
    return "del %s al %s" % (a, b)
